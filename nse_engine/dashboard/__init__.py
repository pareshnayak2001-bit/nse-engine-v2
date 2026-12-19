"""NSE Engine V2 Dashboard - Research views, rankings and performance attribution.

Provides comprehensive research views, stock rankings, performance attribution
and visualization interfaces for the NSE Engine V2 platform.
"""

from .rankings import RankingsEngine, StockRanking

__all__ = ["RankingsEngine", "StockRanking"]
