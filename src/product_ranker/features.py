"""Turn a query and a product's text into numbers the models can use.

Example: does the title contain many words from the query? That fraction is one
feature. A feature is simply a number describing an aspect of the match.

Features.fit learns which words to track from training data. transform creates
a table: one row per query/product pair, one column per feature. For example,
shape (5,9) means five pairs with nine numbers each. models.py reads this table.

TF-IDF converts words into weighted numbers: common words usually matter less
than distinctive ones. Cosine similarity compares the direction of two such
number lists. An optional pretrained encoder also compares text meaning; its
weights are not trained here. row_pair connects dataset rows to this same code.
"""

import hashlib
import re
from collections import Counter, OrderedDict
from pathlib import Path

from .contracts import UNSUPPORTED_CONTROL_CHARACTERS, Candidate

# This name identifies the meaning/order of our features. Change it if
# those rules change, so old model files cannot silently use new column meanings.
FEATURE_VERSION = "interactions-v1"


# Column order below matches the list built in transform(). Python counts
# positions from 0. If enabled, semantic_cosine becomes the tenth column, index 9.
FEATURE_NAMES = [
    "title_cosine",
    "body_cosine",
    "title_coverage",
    "body_coverage",
    "phrase",
    "brand_match",
    "query_length",
    "title_length",
    "missing_body",
]


def tokens(value: str) -> set[str]:
    """Return the distinct words/numbers found in a text string.

    Ignore letter case, then find word-character groups. set removes repetition:
    "red red jacket" becomes {"red", "jacket"}. The order of a set does not matter
    for counting overlap. This simple function does not understand sentence meaning.
    """

    # Regex r"\w+" means one or more word characters (letters/digits/underscore).
    # findall returns matches; set keeps unique matches; casefold ignores letter case.
    return set(re.findall(r"\w+", value.casefold()))


def product_text(c: Candidate, mode: str = "rich") -> tuple[str, str]:
    """Choose the title and extra text that will describe a product to the model.

    c is a Candidate. mode="title" uses only its title; "rich" adds brand/body.
    Return (title, body), a two-item tuple. Keep text lengths manageable without
    editing c itself. Use this same text-building rule during training and
    prediction.
    """

    # c.title reads a field of the Candidate object. [:2048] takes at most the
    # first 2048 characters; for example, "jacket"[:3] is "jac".
    title = c.title[:2048]
    # Add field labels only when there is actual content. f"brand: {value}"
    # inserts value into a string; " ".join(parts) joins text pieces with spaces.
    parts = []
    if mode == "rich":
        if c.brand.strip():
            parts.append(f"brand: {c.brand[:256]}")
        if c.body.strip():
            parts.append(f"body: {c.body[:6000]}")
    body = " ".join(parts)
    return title, body


class LocalEncoder:
    """Load a saved text model and remember recent text-to-number results.

    An encoder turns text into a list of numbers that can reflect meaning. Its
    saved weights must already exist in a trusted local folder. We do not download
    or train them here. The cache remembers recent results so repeated text does
    not need the same calculation again. It keeps at most 4096 entries after a call.
    """

    def __init__(self, path: Path):
        """Load the trusted local model and record which model files it uses.

        path is its folder. __init__ runs when LocalEncoder(path) creates an object;
        self stores this object's path, model and cache. Check the folder and
        combine
        its file fingerprints into a model ID. Loading reads files and uses memory;
        missing files/packages or loading errors are passed to the caller.
        """

        from sentence_transformers import SentenceTransformer

        self.path = path.resolve(strict=True)
        if not self.path.is_dir():
            raise ValueError("encoder must be a local directory")
        # Build one model fingerprint from sorted filenames and their fingerprints.
        # encode() here converts a STRING to bytes for hashing; it is unrelated to the
        # model text-embedding encode() method.
        digest = hashlib.sha256()
        for file in sorted(self.path.rglob("*")):
            if file.is_file():
                from .data import file_hash

                digest.update(str(file.relative_to(self.path)).encode())
                digest.update(file_hash(file).encode())
        self.generation = digest.hexdigest()
        # Use files on this machine only, on CPU. Do not run downloaded custom code
        # or choose arbitrary remote model names. The folder still has to be trusted.
        self.model = SentenceTransformer(
            str(self.path),
            local_files_only=True,
            trust_remote_code=False,
            device="cpu",
            token=False,
            model_kwargs={"use_safetensors": True},
        )
        self.cache = OrderedDict()

    def encode(self, texts: list[str]):
        """Get one list of numbers per input text, keeping the same order.

        texts is a list of strings. Return a NumPy table with shape (N,D): N texts,
        D numbers describing each text. Calculate only texts missing from the cache,
        then collect results in the requested order. The model weights stay
        unchanged.
        Reject NaN/infinity results. Large current batches still need temporary
        memory.
        """

        import numpy as np

        # Read this as "take texts not already remembered, removing duplicates".
        # dict.fromkeys keeps the first occurrence order; list gets those unique keys.
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            vectors = self.model.encode(
                missing, batch_size=32, normalize_embeddings=True, show_progress_bar=False
            )
            # zip pairs each text with its calculated number list. strict=True checks
            # that both lists have equal lengths. Save each pair in the cache
            # dictionary.
            for value, vector in zip(missing, vectors, strict=True):
                self.cache[value] = vector
        # Gather rows in the ORIGINAL requested order, including repeated texts.
        # np.asarray turns the list of number lists into a NumPy table.
        result = np.asarray([self.cache[t] for t in texts])
        for value in texts:
            self.cache.move_to_end(value)
        # Requested items were moved to the end above. Remove the oldest entries
        # from the beginning (last=False) until at most 4096 remain. Gather current
        # results
        # BEFORE removal, so a large batch can still receive all its answers.
        while len(self.cache) > 4096:
            self.cache.popitem(last=False)
        if not np.isfinite(result).all():
            raise ValueError("encoder returned nonfinite features")
        return result


class Features:
    """Hold the word-to-number rules used for both training and prediction.

    Create this object, call fit with TRAINING pairs, then transform any split.
    Saving/loading must keep the same word positions, weights and feature order.
    Otherwise a model could read the wrong meaning from a column of numbers.
    """

    def __init__(
        self,
        *,
        max_features: int = 20000,
        text_mode: str = "rich",
        semantic_path: str | None = None,
        semantic_text_mode: str = "rich",
    ):
        """Choose feature settings; do not learn the training vocabulary yet.

        max_features limits the tracked words/word-pairs. text_mode chooses
        title/rich.
        semantic_path optionally points to a trusted saved encoder folder.
        semantic_text_mode controls which product text the encoder sees. It can
        use titles alone while the lexical features still use the other fields.
        self.vectorizer will turn words into weighted number lists. self.names
        records
        the meaning of each final feature column. Bad text_mode raises ValueError.
        """

        from sklearn.feature_extraction.text import TfidfVectorizer

        if text_mode not in {"title", "rich"} or semantic_text_mode not in {"title", "rich"}:
            raise ValueError("invalid text_mode")
        self.text_mode = text_mode
        self.semantic_text_mode = semantic_text_mode
        # ngram_range=(1,2) tracks single words AND two-word phrases. sublinear_tf
        # reduces the effect of repeating a word many times. max_features caps
        # vocabulary.
        # This creates the tool; fit() below teaches it which words/weights to use.
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.encoder = LocalEncoder(Path(semantic_path)) if semantic_path else None
        self.names = FEATURE_NAMES + (["semantic_cosine"] if self.encoder else [])

    def fit(self, pairs: list[tuple[str, Candidate]]):
        """Learn the tracked words and word weights from training pairs only.

        Each pair is (query string, Candidate). Put query, title and body into one
        shared word space so their numbers can be compared. Return self, allowing
        Features(...).fit(pairs) on one line. This updates the word rules, not the
        pretrained encoder. Do not learn these rules again on validation/test text.
        """

        # At larger sizes, building the uncapped sparse word matrix can exceed
        # laptop memory. The streamed count path learns the same word rules.
        if len(pairs) >= 150_000:
            self._fit_vocabulary_from_counts(pairs)
            return self
        documents = []
        for query, candidate in pairs:
            title, body = product_text(candidate, self.text_mode)
            # extend adds three whole strings to documents. append would add one tuple
            # instead. We need separate text documents in one shared word vocabulary.
            documents.extend((query, title, body))
        self.vectorizer.set_params(vocabulary=None).fit(documents)
        return self

    def _fit_vocabulary_from_counts(self, pairs: list[tuple[str, Candidate]]) -> None:
        """Learn TF-IDF from word counts without storing a row for every document.

        The analyzer produces the same words and bigrams as the ordinary fit.
        Keep two numbers per term: its total occurrences and the number of
        documents containing it. Those are enough to fit this vectorizer.
        """
        import numpy as np

        analyze = self.vectorizer.build_analyzer()
        statistics: dict[str, list[int]] = {}
        for query, candidate in pairs:
            title, body = product_text(candidate, self.text_mode)
            for document in (query, title, body):
                # Counter yields each distinct term once, even if the term comes
                # up several times in this document. The second count is per document.
                for term, count in Counter(analyze(document)).items():
                    totals = statistics.setdefault(term, [0, 0])
                    totals[0] += count
                    totals[1] += 1
        if not statistics:
            raise ValueError("empty vocabulary")

        # CountVectorizer sorts terms alphabetically before applying its term
        # frequency cap. Match that ordering and the same argsort tie rule.
        terms = sorted(statistics)
        limit = self.vectorizer.max_features
        if len(terms) > limit:
            negative_counts = np.fromiter((-statistics[term][0] for term in terms), dtype=float)
            keep = sorted(negative_counts.argsort()[:limit])
            terms = [terms[i] for i in keep]
        document_counts = np.fromiter((statistics[term][1] for term in terms), dtype=float)
        vocabulary = {term: i for i, term in enumerate(terms)}
        # An empty product body is still one document, just like the normal fit.
        idf = np.log((3 * len(pairs) + 1) / (document_counts + 1)) + 1
        self._restore_vocabulary(vocabulary, idf)

    def _restore_vocabulary(self, vocabulary: dict, idf) -> None:
        """Set up sklearn with known positions and replace its temporary IDF."""
        self.vectorizer.set_params(vocabulary=vocabulary)
        self.vectorizer.fit(["initialization"])
        self.vectorizer.idf_ = idf

    def transform(self, pairs: list[tuple[str, Candidate]]):
        """Calculate match features for a nonempty list of query/product pairs.

        Return a table with one row per pair. Column meanings match self.names.
        Use the already learned word rules; do not learn new ones from these inputs.
        Read the numbered comments for text conversion, similarity, word overlap and
        optional meaning similarity. The encoder cache may grow; weights are not
        trained.
        """

        import numpy as np

        # 1. A list comprehension reads "take q from each (q, product) pair".
        # The _ says we do not need the second value for this particular list.
        queries = [q for q, _ in pairs]
        # product_text returns (title,body) for every product. The * unpacks those
        # pairs into zip: [(t1,b1),(t2,b2)] becomes titles=(t1,t2), bodies=(b1,b2).
        titles, bodies = zip(*(product_text(c, self.text_mode) for _, c in pairs), strict=True)
        # Each word-number table has N pair rows and V word/phrase columns.
        # We later reduce these many word columns to nine short match-summary columns.
        qv, tv, bv = (self.vectorizer.transform(values) for values in (queries, titles, bodies))
        # 2. qv/tv/bv are query/title/body word-number tables. Compare corresponding
        # rows: multiply matching columns, then sum across columns (axis=1). Because
        # these rows have unit length, this dot product is cosine similarity. ravel
        # turns a one-column result into a simple one-dimensional array.
        title_cos = np.asarray(qv.multiply(tv).sum(axis=1)).ravel()
        body_cos = np.asarray(qv.multiply(bv).sum(axis=1)).ravel()
        rows = []
        for i, (query, c) in enumerate(pairs):
            qt, tt, bt = tokens(query), tokens(titles[i]), tokens(bodies[i])
            # 3. Build one feature row. qt, tt and bt are unique query/title/body words.
            # & finds shared words. len(qt & tt)/len(qt) asks what fraction of query
            # words
            # appear in the title; max(1,...) avoids dividing by zero. True/False
            # becomes
            # 1.0/0.0 for phrase/brand/missing-text checks. Length caps prevent huge
            # counts.
            rows.append(
                [
                    title_cos[i],
                    body_cos[i],
                    len(qt & tt) / max(1, len(qt)),
                    len(qt & bt) / max(1, len(qt)),
                    float(query.casefold() in titles[i].casefold()),
                    float(
                        self.text_mode == "rich"
                        and bool(c.brand)
                        and c.brand.casefold() in query.casefold()
                    ),
                    min(len(qt), 100),
                    min(len(tt), 500),
                    float(self.text_mode == "rich" and not c.body.strip()),
                ]
            )
        result = np.asarray(rows, dtype=float)
        # 4. If a meaning model is enabled, encode queries/products too. Each row
        # is a unit-length list of numbers. einsum("ij,ij->i") multiplies matching
        # numbers
        # and adds them for each row: one cosine per pair, not all possible pairings.
        # column_stack attaches that new column to the existing feature table.
        if self.encoder:
            qe = self.encoder.encode(queries)
            pe = self.encoder.encode(
                [self.semantic_product_text(t, b) for t, b in zip(titles, bodies, strict=True)]
            )
            result = np.column_stack([result, np.einsum("ij,ij->i", qe, pe)])
        # 5. Reject invalid numbers before a model tries to use them. The caller
        # can then report failure or return original product order.
        if not np.isfinite(result).all():
            raise ValueError("nonfinite features")
        return result

    def semantic_product_text(self, title: str, body: str) -> str:
        """Serialize bounded product text for the encoder in training and timing."""
        return title if self.semantic_text_mode == "title" else title + " " + body

    def transform_batches(self, pairs: list[tuple[str, Candidate]], *, batch_size: int = 8192):
        """Build the same feature table in smaller pieces during offline experiments.

        The sparse word tables are temporary. Keeping one chunk at a time limits
        their peak memory while preserving the order used by the labels.
        """
        import numpy as np

        if len(pairs) <= batch_size:
            return self.transform(pairs)
        return np.concatenate(
            [
                self.transform(pairs[start : start + batch_size])
                for start in range(0, len(pairs), batch_size)
            ]
        )

    def to_dict(self) -> dict:
        """Collect the settings and learned word rules in a saveable dictionary.

        Call after fit (or after loading). .tolist() changes a NumPy array into
        normal
        Python lists for JSON. Include the feature order and encoder file ID, so
        loading
        can detect mismatches. This reads object state; it does not change it.
        """

        return {
            "schema": FEATURE_VERSION,
            "max_features": self.vectorizer.max_features,
            "text_mode": self.text_mode,
            "semantic_text_mode": self.semantic_text_mode,
            "names": self.names,
            # Some scikit-learn versions store positions as NumPy integers.
            # JSON can save ordinary Python integers, so convert each position.
            "vocabulary": {
                word: int(position) for word, position in self.vectorizer.vocabulary_.items()
            },
            "idf": self.vectorizer.idf_.tolist(),
            "encoder_generation": self.encoder.generation if self.encoder else None,
        }

    @classmethod
    def from_dict(cls, value: dict, semantic_path: str | None = None):
        """Rebuild the same feature rules from saved data.

        value is the saved dictionary. semantic_path must supply the matching local
        encoder if one was used. Check the rule version, column names, word
        positions
        and stored word weights. Return a Features object ready to transform new
        pairs.

        A brief initialization below sets up sklearn's internal objects; its
        temporary
        word weights are immediately replaced by the SAVED training weights. It does
        not create new training examples or reported experiment results.
        """

        import numpy as np

        if value["schema"] != FEATURE_VERSION:
            raise ValueError("incompatible feature schema")
        instance = cls(
            max_features=value["max_features"],
            text_mode=value["text_mode"],
            semantic_path=semantic_path,
            semantic_text_mode=value.get("semantic_text_mode", "rich"),
        )
        if value["encoder_generation"] != (
            instance.encoder.generation if instance.encoder else None
        ):
            raise ValueError("encoder generation mismatch")
        if value["names"] != instance.names:
            raise ValueError("feature name mismatch")
        # vocab maps words to column positions; idf stores one learned weight for
        # each word position. Both must describe exactly the same columns.
        vocab, idf = value["vocabulary"], np.asarray(value["idf"], dtype=float)
        if (
            sorted(vocab.values()) != list(range(len(vocab)))
            or len(idf) != len(vocab)
            or not np.isfinite(idf).all()
        ):
            raise ValueError("invalid TF-IDF artifact")
        instance._restore_vocabulary(vocab, idf)
        return instance


def row_pair(row: dict) -> tuple[str, Candidate]:
    """Take the model input out of one combined dataset row.

    Return (query text, Candidate). Keep product text within size limits and
    replace unsupported control characters with spaces. Keep the original ID
    and query. Known relevance labels stay outside the model's inputs.
    """

    # The raw dataset rows stay intact. Clean only the bounded copy used for
    # training and the benchmark demo. A space keeps nearby words separate.
    title = row["product_title"][:4096]
    body = (row["product_bullet_point"] + " " + row["product_description"])[:32768]
    brand = row["product_brand"][:1024]
    return row["query"], Candidate(
        str(row["product_id"]),
        UNSUPPORTED_CONTROL_CHARACTERS.sub(" ", title),
        UNSUPPORTED_CONTROL_CHARACTERS.sub(" ", body),
        UNSUPPORTED_CONTROL_CHARACTERS.sub(" ", brand),
    )
