"""
Hedge Fund Tracking Agent
Tracks institutional 13F filings from SEC EDGAR to follow smart money.
"""

from .sec_edgar_client import SECEdgarClient
from .fund_registry import HEDGE_FUND_REGISTRY, get_fund_by_name, search_funds
from .portfolio_analyzer import PortfolioAnalyzer
from .smart_money import SmartMoneyAnalyzer

__all__ = [
    "SECEdgarClient",
    "HEDGE_FUND_REGISTRY",
    "get_fund_by_name",
    "search_funds",
    "PortfolioAnalyzer",
    "SmartMoneyAnalyzer",
]
