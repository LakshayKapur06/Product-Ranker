"""Apply a ranking answer to the calling app's original product records.

The model returns IDs and scores, not fresh price/stock information. This file
uses those IDs to rearrange the original records without changing their fields.
Use it after contracts.rank(). It is not a live VoiceCart connection.
"""

from .contracts import RankResult


def apply_result(
    original: list[dict],
    result: RankResult,
    *,
    request_id: str,
    catalogue_revision: str,
    cancelled: bool = False,
) -> list[dict]:
    """Return the original records in the accepted new order.

    original: app dictionaries, each with a unique id.
    result: answer from rank(). request_id/catalogue_revision: what the app expects
    NOW, not values blindly copied from the answer. cancelled: whether to ignore it.

    Ignore late, cancelled, fallback, or invalid answers and keep original order.
    For a valid answer, return a new list containing the same record objects.
    This neither stops a running calculation nor changes prices/cart contents.
    """
    # Step 1: check whether this answer still belongs to the active request.
    # A copied old answer must not rearrange a newer product list.
    if (
        cancelled
        or result.request_id != request_id
        or result.catalogue_revision != catalogue_revision
        or result.status == "fallback"
    ):
        return list(original)
    # Step 2: take the proposed IDs. A list comprehension means "make a list
    # using this expression for each item".
    ids = [item.id for item in result.items]
    # Build an ID -> original record dictionary for quick lookup. This is a
    # dictionary comprehension: each ID becomes a key and its full record the value.
    originals = {item["id"]: item for item in original}
    if len(originals) != len(original):
        raise ValueError("duplicate original IDs")
    # Step 3: require exactly the same IDs, without duplicates or omissions.
    # The model may change order only; it cannot invent another product.
    if (
        result.status != "ok"
        or len(ids) != len(original)
        or len(set(ids)) != len(ids)
        or set(ids) != set(originals)
    ):
        return list(original)
    # Step 4: look up each original record in the accepted order. id_ is just
    # a variable name; its trailing underscore avoids using Python's built-in name id.
    return [originals[id_] for id_ in ids]
