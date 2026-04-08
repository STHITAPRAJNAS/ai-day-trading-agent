"""
Portfolio Analyzer: Compares hedge fund holdings across quarters
to identify new positions, increases, decreases, and exits.

This mirrors what Perplexity Deep Research does when analyzing
hedge fund 13F filings - tracking changes quarter over quarter.
"""

import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

from .sec_edgar_client import HoldingEntry, FilingMetadata

logger = logging.getLogger(__name__)


@dataclass
class PositionChange:
    """Represents a change in a position between two quarters."""
    issuer_name: str
    cusip: str
    ticker: str = ""

    # Current quarter
    current_shares: int = 0
    current_value_thousands: int = 0

    # Prior quarter
    prior_shares: int = 0
    prior_value_thousands: int = 0

    # Change metrics
    shares_change: int = 0
    shares_change_pct: float = 0.0
    value_change_thousands: int = 0

    # Classification
    action: str = ""  # "new", "added", "trimmed", "exited", "unchanged"

    @property
    def current_value_millions(self) -> float:
        return self.current_value_thousands / 1000

    @property
    def prior_value_millions(self) -> float:
        return self.prior_value_thousands / 1000

    def to_dict(self) -> Dict:
        return {
            "issuer_name": self.issuer_name,
            "cusip": self.cusip,
            "ticker": self.ticker,
            "action": self.action,
            "current_shares": self.current_shares,
            "current_value_millions": round(self.current_value_millions, 2),
            "prior_shares": self.prior_shares,
            "prior_value_millions": round(self.prior_value_millions, 2),
            "shares_change": self.shares_change,
            "shares_change_pct": round(self.shares_change_pct, 1),
            "value_change_millions": round(self.value_change_thousands / 1000, 2),
        }


@dataclass
class PortfolioSnapshot:
    """A snapshot of a fund's portfolio at a point in time."""
    fund_name: str
    cik: str
    report_period: str
    filing_date: str
    total_value_millions: float
    total_holdings: int
    top_holdings: List[Dict] = field(default_factory=list)
    sector_breakdown: Dict[str, float] = field(default_factory=dict)
    concentration_top10_pct: float = 0.0
    new_positions: List[Dict] = field(default_factory=list)
    exited_positions: List[Dict] = field(default_factory=list)
    increased_positions: List[Dict] = field(default_factory=list)
    decreased_positions: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "fund_name": self.fund_name,
            "cik": self.cik,
            "report_period": self.report_period,
            "filing_date": self.filing_date,
            "total_value_millions": round(self.total_value_millions, 2),
            "total_holdings": self.total_holdings,
            "concentration_top10_pct": round(self.concentration_top10_pct, 1),
            "top_holdings": self.top_holdings[:10],
            "new_positions": self.new_positions[:10],
            "exited_positions": self.exited_positions[:10],
            "increased_positions": self.increased_positions[:10],
            "decreased_positions": self.decreased_positions[:10],
        }


class PortfolioAnalyzer:
    """
    Analyzes hedge fund portfolios from 13F filings.

    Computes quarter-over-quarter changes, identifies conviction
    positions, and builds portfolio statistics.
    """

    def analyze_filing(self, filing: FilingMetadata,
                       prior_filing: Optional[FilingMetadata] = None) -> PortfolioSnapshot:
        """
        Analyze a single 13F filing, optionally comparing to prior quarter.

        Args:
            filing: Current quarter's filing
            prior_filing: Prior quarter's filing for comparison

        Returns:
            PortfolioSnapshot with all analysis
        """
        holdings = filing.holdings
        total_value = filing.total_value_thousands

        if total_value == 0:
            total_value = sum(h.value_thousands for h in holdings)

        # Build top holdings list
        top_holdings = []
        cumulative = 0
        for h in holdings[:20]:
            pct_of_portfolio = (h.value_thousands / total_value * 100) if total_value > 0 else 0
            cumulative += pct_of_portfolio
            top_holdings.append({
                "rank": len(top_holdings) + 1,
                "issuer_name": h.issuer_name,
                "cusip": h.cusip,
                "shares": h.shares,
                "value_millions": round(h.value_millions, 2),
                "pct_of_portfolio": round(pct_of_portfolio, 2),
                "put_call": h.put_call,
            })

        # Concentration: top 10 holdings as % of portfolio
        top10_value = sum(h.value_thousands for h in holdings[:10])
        concentration_top10 = (top10_value / total_value * 100) if total_value > 0 else 0

        # Quarter-over-quarter changes
        new_positions = []
        exited_positions = []
        increased_positions = []
        decreased_positions = []

        if prior_filing and prior_filing.holdings:
            changes = self.compare_filings(filing, prior_filing)

            for change in changes:
                change_dict = change.to_dict()
                if change.action == "new":
                    new_positions.append(change_dict)
                elif change.action == "exited":
                    exited_positions.append(change_dict)
                elif change.action == "added":
                    increased_positions.append(change_dict)
                elif change.action == "trimmed":
                    decreased_positions.append(change_dict)

            # Sort by impact (value change magnitude)
            new_positions.sort(key=lambda x: x["current_value_millions"], reverse=True)
            exited_positions.sort(key=lambda x: x["prior_value_millions"], reverse=True)
            increased_positions.sort(key=lambda x: abs(x["shares_change_pct"]), reverse=True)
            decreased_positions.sort(key=lambda x: abs(x["shares_change_pct"]), reverse=True)

        return PortfolioSnapshot(
            fund_name=filing.fund_name,
            cik=filing.cik,
            report_period=filing.report_period,
            filing_date=filing.filing_date,
            total_value_millions=total_value / 1000,
            total_holdings=len(holdings),
            top_holdings=top_holdings,
            concentration_top10_pct=concentration_top10,
            new_positions=new_positions,
            exited_positions=exited_positions,
            increased_positions=increased_positions,
            decreased_positions=decreased_positions,
        )

    def compare_filings(self, current: FilingMetadata,
                        prior: FilingMetadata) -> List[PositionChange]:
        """
        Compare two consecutive 13F filings to identify all position changes.

        Returns list of PositionChange objects classified as:
        - new: Position not held in prior quarter
        - added: Position increased by >5% in shares
        - trimmed: Position decreased by >5% in shares
        - exited: Position fully sold
        - unchanged: Position within ±5% of prior
        """
        # Index holdings by CUSIP (more reliable than name)
        def index_by_cusip(holdings: List[HoldingEntry]) -> Dict[str, HoldingEntry]:
            index = {}
            for h in holdings:
                # Only track common stock (no options)
                if not h.put_call:
                    key = h.cusip if h.cusip else h.issuer_name.upper()
                    if key not in index:
                        index[key] = h
                    else:
                        # Aggregate duplicate entries (split share classes)
                        existing = index[key]
                        index[key] = HoldingEntry(
                            issuer_name=existing.issuer_name,
                            cusip=existing.cusip,
                            value_thousands=existing.value_thousands + h.value_thousands,
                            shares=existing.shares + h.shares,
                            filing_date=existing.filing_date,
                            report_period=existing.report_period,
                        )
            return index

        current_idx = index_by_cusip(current.holdings)
        prior_idx = index_by_cusip(prior.holdings)

        all_keys = set(current_idx.keys()) | set(prior_idx.keys())
        changes = []

        for key in all_keys:
            curr = current_idx.get(key)
            prev = prior_idx.get(key)

            if curr and not prev:
                # New position
                action = "new"
                change = PositionChange(
                    issuer_name=curr.issuer_name,
                    cusip=curr.cusip,
                    current_shares=curr.shares,
                    current_value_thousands=curr.value_thousands,
                    shares_change=curr.shares,
                    shares_change_pct=100.0,
                    value_change_thousands=curr.value_thousands,
                    action=action,
                )
            elif prev and not curr:
                # Exited position
                action = "exited"
                change = PositionChange(
                    issuer_name=prev.issuer_name,
                    cusip=prev.cusip,
                    prior_shares=prev.shares,
                    prior_value_thousands=prev.value_thousands,
                    shares_change=-prev.shares,
                    shares_change_pct=-100.0,
                    value_change_thousands=-prev.value_thousands,
                    action=action,
                )
            else:
                # Position exists in both quarters
                shares_change = curr.shares - prev.shares
                pct_change = (shares_change / prev.shares * 100) if prev.shares > 0 else 0
                value_change = curr.value_thousands - prev.value_thousands

                if pct_change > 5:
                    action = "added"
                elif pct_change < -5:
                    action = "trimmed"
                else:
                    action = "unchanged"

                change = PositionChange(
                    issuer_name=curr.issuer_name,
                    cusip=curr.cusip,
                    current_shares=curr.shares,
                    current_value_thousands=curr.value_thousands,
                    prior_shares=prev.shares,
                    prior_value_thousands=prev.value_thousands,
                    shares_change=shares_change,
                    shares_change_pct=pct_change,
                    value_change_thousands=value_change,
                    action=action,
                )

            changes.append(change)

        return changes

    def get_top_holdings_summary(self, holdings: List[HoldingEntry],
                                  top_n: int = 20) -> List[Dict]:
        """Get top N holdings with portfolio weight calculation."""
        total_value = sum(h.value_thousands for h in holdings)
        if total_value == 0:
            return []

        results = []
        for i, h in enumerate(holdings[:top_n]):
            results.append({
                "rank": i + 1,
                "issuer_name": h.issuer_name,
                "cusip": h.cusip,
                "value_millions": round(h.value_millions, 2),
                "shares": h.shares,
                "weight_pct": round(h.value_thousands / total_value * 100, 2),
            })

        return results

    def build_conviction_portfolio(self, filings: List[FilingMetadata],
                                    top_n: int = 20) -> List[Dict]:
        """
        Build a portfolio from the fund's highest-conviction positions.

        Uses the most recent filing and weights positions by portfolio percentage.

        Returns normalized portfolio allocations summing to 100%.
        """
        if not filings:
            return []

        latest = filings[0]
        holdings = latest.holdings

        if not holdings:
            return []

        # Filter to equity positions only (exclude options)
        equities = [h for h in holdings if not h.put_call]
        top = equities[:top_n]

        total_value = sum(h.value_thousands for h in top)
        if total_value == 0:
            return []

        portfolio = []
        for h in top:
            portfolio.append({
                "issuer_name": h.issuer_name,
                "cusip": h.cusip,
                "value_millions": round(h.value_millions, 2),
                "shares": h.shares,
                "weight_pct": round(h.value_thousands / total_value * 100, 2),
                "report_period": latest.report_period,
            })

        return portfolio
