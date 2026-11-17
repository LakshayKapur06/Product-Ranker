"""Describe the data entering and leaving the product-ordering code.

A "candidate" is one product the calling app has already found. This file
checks those products, asks a model for scores, and puts higher scores first.
The calling app still owns price, stock, permissions, and cart actions.

Read Candidate -> Scorer -> RankResult -> rank. cli.py calls rank from the
terminal. integration.py applies its answer to the app's original records.

Python basics used here:
* A class describes a kind of object. self means the particular object in use.
* name: str and -> str are type hints: expected input and output types.
* str means text, int a whole number, float a decimal number, and bool True/False.
* None means "no value available". It is different from the number zero.
* A docstring is the explanation inside triple quotes under a def or class.
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Protocol

# ASCII control codes under 32 are rejected, except tabs and line breaks.
UNSUPPORTED_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def text(value: object, name: str, limit: int, *, empty: bool = False) -> str:
    """Check that a value really is text of an allowed length.

    value: the value to check. name: its field name, used in error messages.
    limit: maximum number of characters. empty=True allows blank text.
    Return the original text when valid; raise ValueError when it is invalid.

    Python tip: the * in the function header makes empty a named-only argument,
    such as empty=True. .strip() removes surrounding spaces from a temporary
    copy so we can recognize blank text; the returned value is not stripped.
    """

    # Read "or" as "any of these is wrong". isinstance checks the type; len
    # counts characters. "not empty" means blank content is not allowed here.
    # or stops at the first True check, so len() is used only after the type is valid.
    if not isinstance(value, str) or len(value) > limit or (not empty and not value.strip()):
        raise ValueError(f"invalid {name}")
    # search finds the first disallowed character, such as NUL. The compiled
    # rule can scan long product text without a Python loop per character.
    if UNSUPPORTED_CONTROL_CHARACTERS.search(value):
        raise ValueError(f"invalid control character in {name}")
    return value


@dataclass(frozen=True)
class Candidate:
    """Store the few product fields the model needs.

    Example: Candidate(id="p1", title="Hiking jacket", brand="Example brand").
    This is a syntax example, not a real shop item. id lets us identify the product;
    title/body/brand provide words to compare with the shopping request.

    @dataclass writes the usual object-creation code for these fields for us.
    frozen=True prevents normal changes such as candidate.title = "new title".
    body and brand default to empty strings when the caller leaves them out.
    """

    id: str
    title: str
    body: str = ""
    brand: str = ""

    def __post_init__(self):
        """Check the fields automatically after a Candidate is created.

        self.id means "the id stored on this Candidate object". Calling text() for
        each field reuses the same checks. An ID must have content; product text may
        be empty. A bad field stops object creation by raising ValueError.
        """

        text(self.id, "candidate id", 256)
        text(self.title, "title", 4096, empty=True)
        text(self.body, "body", 32768, empty=True)
        text(self.brand, "brand", 1024, empty=True)

    @classmethod
    def from_dict(cls, value: object) -> "Candidate":
        """Build a Candidate from a dictionary, such as decoded JSON.

        Require id/title and refuse extra fields. The calling app should keep fields
        such as stock and price; the ranking model does not get to replace them.
        The input dictionary is left unchanged.

        Python tips: @classmethod passes the class as cls instead of an object as
        self.
        cls(**value) expands dictionary entries into named arguments. For example,
        Candidate(**{"id": "p1", "title": "Jacket"}) is the same as
        Candidate(id="p1", title="Jacket").
        The quoted "Candidate" in the return hint names this class while it is
        still being defined; the returned value is an object, not a text string.
        """

        # Mapping means a dictionary-like object. set(value) collects its keys.
        # A - B keeps entries in A that are not in B, so this finds unknown field names.
        if not isinstance(value, Mapping) or set(value) - {"id", "title", "body", "brand"}:
            raise ValueError("invalid candidate schema")
        # For sets, A <= B asks "are all items in A also in B?". Both required keys
        # must be present, even though the text in title may be empty.
        if not {"id", "title"} <= set(value):
            raise ValueError("candidate requires id and title")
        return cls(**value)


class Scorer(Protocol):
    """State what we expect from anything used to score products.

    It needs version, feature_version, and a score() method. A real implementation
    is BundleScorer in artifacts.py. Tests use small pretend scorers.
    Protocol lets type-checking tools describe this expected shape; a working
    scorer does not have to inherit from this class.
    """

    version: str
    feature_version: str

    def score(self, query: str, candidates: Sequence[Candidate]) -> Sequence[float]:
        """Give back one number for each product, in the original product order.

        A larger score means "show this product earlier for this request". It does
        not prove the product is suitable or available. The ... below means the
        interface only describes the method; the real scorer must supply its code.
        """
        ...


@dataclass(frozen=True)
class RankedItem:
    """Store one product ID and the score used to order it.

    float | None means "a decimal number OR no score". When scoring cannot run,
    score is None. We return IDs rather than creating new price/stock records.
    """

    id: str
    score: float | None


@dataclass(frozen=True)
class RankResult:
    """Store the answer to one ordering request.

    request_id identifies the request; catalogue_revision identifies the product
    data version. The app checks both before using an answer that arrived late.
    status says ok or fallback (use original order). items stores the ordered IDs.
    Model/feature versions identify successful scoring; reason explains fallback.
    elapsed_ms is time inside rank(), not the earlier model load.

    Python tip: tuple[RankedItem, ...] means a tuple containing any number of
    RankedItem objects. A tuple is an ordered collection that is not edited in
    place.
    """

    request_id: str
    catalogue_revision: str
    status: str
    items: tuple[RankedItem, ...]
    model_version: str | None
    feature_version: str | None
    elapsed_ms: float
    reason: str | None = None

    def to_dict(self) -> dict:
        """Turn this answer object into a dictionary that can be written as JSON.

        asdict also converts the RankedItem objects inside it. The answer includes
        IDs
        and scores, but not a copy of the query or the full original product
        records.
        """

        return asdict(self)


def rank(
    query: str,
    candidates: Sequence[Candidate],
    request_id: str,
    catalogue_revision: str,
    scorer: Scorer | None = None,
) -> RankResult:
    """Put the supplied products in score order, or keep their original order.

    query: shopping request text. candidates: a list/tuple of up to 100 products.
    request_id/catalogue_revision: labels used to match this answer to the app.
    scorer: the object supplying scores, or None when no model is ready.

    First check inputs. Then ask for scores and put larger scores first. Equal
    scores keep their original order. An empty product list returns empty success.
    If scoring fails, return original order with None scores and status fallback.
    Invalid input raises an error instead of being passed on to the model.

    No product is added, removed, or edited. The calling app must still check that
    the request/data version is current; see integration.apply_result().
    """
    # Step 1: start the timer and check the request before trying model work.
    # perf_counter measures elapsed time without being affected by clock corrections.
    started = perf_counter()
    text(query, "query", 2048)
    text(request_id, "request_id", 256)
    text(catalogue_revision, "catalogue_revision", 256)
    if not isinstance(candidates, (list, tuple)) or len(candidates) > 100:
        raise ValueError("candidates must be a list/tuple of at most 100 items")
    if any(not isinstance(c, Candidate) for c in candidates):
        raise ValueError("expected Candidate instances")
    # {c.id for c in candidates} is a set comprehension: take the ID from every
    # product and keep distinct IDs only. A smaller set means some IDs were repeated.
    if len({c.id for c in candidates}) != len(candidates):
        raise ValueError("duplicate candidate IDs")
    # Step 2: prepare an answer with original order and no scores. We can return
    # this if the model is unavailable. The expression creates one RankedItem per
    # product.
    items = tuple(RankedItem(c.id, None) for c in candidates)
    status, reason, version, features = "ok", None, None, None
    # A nonempty list/tuple counts as true in an if. With no candidates, skip
    # scoring and return the empty successful answer.
    if candidates:
        # Step 3: try the model. If an ordinary error occurs in this block, execution
        # jumps to except below; the original-order answer is still available.
        try:
            if scorer is None:
                raise RuntimeError("no scorer configured")
            # A list comprehension builds a new list: call score(), then convert each
            # returned value v to a decimal number. Scores must stay in candidate order.
            scores = [float(v) for v in scorer.score(query, candidates)]
            # We need exactly one ordinary number per product. all(...) checks every
            # score. isfinite rejects infinity and NaN (an invalid/undefined numeric
            # result).
            if len(scores) != len(candidates) or not all(math.isfinite(v) for v in scores):
                raise ValueError("invalid scores")
            version = text(scorer.version, "model version", 256)
            features = text(scorer.feature_version, "feature version", 256)
            # Indices start at 0. For scores [0.2, 0.9], the desired index order is [1,
            # 0].
            # range creates the indices. key tells sorted what to compare; lambda i is a
            # small
            # unnamed function. The minus sign puts larger scores first. Ties keep input
            # order.
            order = sorted(range(len(scores)), key=lambda i: -scores[i])
            # Use each sorted position i to take the ID and its matching score together.
            # We change the order of the answer, not the original product objects.
            items = tuple(RankedItem(candidates[i].id, scores[i]) for i in order)
        # Step 4: on scoring failure, say fallback and keep scores unavailable.
        # Do not display private request text, internal paths, or a made-up success.
        except Exception:
            status, reason, version, features = "fallback", "scoring_unavailable", None, None
    # Step 5: package the answer. Subtract start time from current time and
    # multiply by 1000 to convert seconds into milliseconds.
    return RankResult(
        request_id,
        catalogue_revision,
        status,
        items,
        version,
        features,
        (perf_counter() - started) * 1000,
        reason,
    )
