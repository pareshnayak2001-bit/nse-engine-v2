"""Point-in-time filters for historical research."""

from collections.abc import Iterable
from datetime import datetime

from nse_engine.domain.fundamentals import FundamentalObservation


def observations_available_as_of(
    observations: Iterable[FundamentalObservation],
    as_of: datetime,
) -> list[FundamentalObservation]:
    """Return only observations publicly available at the supplied timestamp.

    Retrieval timestamps are retained for provenance and latency analysis.
    They do not replace the original publication timestamp when reconstructing
    what the market could know at a historical decision time.
    """
    if not isinstance(as_of, datetime):
        raise TypeError("as_of must be a datetime")
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")

    visible = [item for item in observations if item.published_at <= as_of]
    return sorted(
        visible,
        key=lambda item: (
            item.symbol,
            item.metric,
            item.period_end,
            item.published_at,
        ),
    )
