"""
Smart Money Analyzer: Identifies stocks where multiple top hedge funds
have high-conviction positions or are making coordinated moves.

This is the core "edge" feature - finding consensus positions across
multiple elite institutional investors, similar to what Perplexity
Deep Research surfaces when analyzing 13F filings.
"""

import logging
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

from .sec_edgar_client import HoldingEntry, FilingMetadata
from .fund_registry import HEDGE_FUND_REGISTRY

logger = logging.getLogger(__name__)


@dataclass
class SmartMoneySignal:
    """
    A stock with significant hedge fund consensus ownership.
    Indicates conviction among elite institutional investors.
    """
    issuer_name: str
    cusip: str
    ticker: str = ""

    # Ownership metrics
    num_funds_holding: int = 0
    fund_names: List[str] = field(default_factory=list)
    total_value_millions: float = 0.0
    total_shares: int = 0

    # Trend signals (across funds that filed in both periods)
    funds_buying: List[str] = field(default_factory=list)     # New + increased
    funds_selling: List[str] = field(default_factory=list)    # Exited + decreased
    funds_holding_steady: List[str] = field(default_factory=list)

    # Conviction score (0-100)
    conviction_score: float = 0.0
    trend: str = ""  # "accumulating", "distributing", "steady", "mixed"

    def to_dict(self) -> Dict:
        return {
            "issuer_name": self.issuer_name,
            "cusip": self.cusip,
            "ticker": self.ticker,
            "num_funds_holding": self.num_funds_holding,
            "fund_names": self.fund_names,
            "total_value_millions": round(self.total_value_millions, 2),
            "total_shares": self.total_shares,
            "funds_buying": self.funds_buying,
            "funds_selling": self.funds_selling,
            "funds_holding_steady": self.funds_holding_steady,
            "conviction_score": round(self.conviction_score, 1),
            "trend": self.trend,
        }


@dataclass
class SmartMoneyPortfolio:
    """
    A portfolio built from smart money consensus positions.
    Aggregates the highest-conviction stocks across top hedge funds.
    """
    strategy: str
    description: str
    num_funds_analyzed: int
    report_period: str

    positions: List[Dict] = field(default_factory=list)
    total_tracked_aum_millions: float = 0.0
    top_sectors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "strategy": self.strategy,
            "description": self.description,
            "num_funds_analyzed": self.num_funds_analyzed,
            "report_period": self.report_period,
            "total_tracked_aum_millions": round(self.total_tracked_aum_millions, 2),
            "num_positions": len(self.positions),
            "positions": self.positions,
        }


class SmartMoneyAnalyzer:
    """
    Analyzes 13F filings across multiple hedge funds to identify
    consensus positions and build smart money portfolios.
    """

    def find_consensus_positions(
        self,
        fund_filings: Dict[str, List[FilingMetadata]],
        min_funds: int = 3,
        min_value_millions: float = 100.0,
        top_n: int = 50,
    ) -> List[SmartMoneySignal]:
        """
        Find stocks held by multiple top hedge funds.

        Args:
            fund_filings: Dict mapping fund_key -> list of FilingMetadata
            min_funds: Minimum number of funds to be considered "consensus"
            min_value_millions: Minimum aggregate value across all funds
            top_n: Return top N signals by conviction score

        Returns:
            List of SmartMoneySignal objects sorted by conviction score
        """
        # Aggregate holdings by CUSIP across all funds
        # Structure: cusip -> { fund_key: HoldingEntry }
        holdings_by_stock: Dict[str, Dict[str, HoldingEntry]] = defaultdict(dict)
        fund_names_by_key: Dict[str, str] = {}

        for fund_key, filings in fund_filings.items():
            if not filings:
                continue

            latest_filing = filings[0]
            fund_names_by_key[fund_key] = latest_filing.fund_name

            for holding in latest_filing.holdings:
                if holding.put_call:  # Skip options
                    continue
                key = holding.cusip if holding.cusip else holding.issuer_name.upper()
                holdings_by_stock[key][fund_key] = holding

        signals = []

        for cusip_key, fund_holdings in holdings_by_stock.items():
            if len(fund_holdings) < min_funds:
                continue

            total_value = sum(h.value_thousands for h in fund_holdings.values()) / 1000
            if total_value < min_value_millions:
                continue

            total_shares = sum(h.shares for h in fund_holdings.values())

            # Get representative holding for name
            sample = next(iter(fund_holdings.values()))
            issuer_name = sample.issuer_name

            fund_names = [
                fund_names_by_key.get(fk, fk)
                for fk in fund_holdings.keys()
            ]

            # Compute conviction score based on:
            # - Number of funds holding (more = higher conviction)
            # - Total AUM committed
            # - Concentration (avg weight in each fund's portfolio)
            num_funds = len(fund_holdings)
            conviction = self._compute_conviction_score(
                num_funds=num_funds,
                total_value_millions=total_value,
                fund_holdings=fund_holdings,
                fund_filings=fund_filings,
            )

            signal = SmartMoneySignal(
                issuer_name=issuer_name,
                cusip=cusip_key if len(cusip_key) == 9 else "",
                num_funds_holding=num_funds,
                fund_names=fund_names,
                total_value_millions=total_value,
                total_shares=total_shares,
                conviction_score=conviction,
            )
            signals.append(signal)

        # Sort by conviction score
        signals.sort(key=lambda s: s.conviction_score, reverse=True)
        return signals[:top_n]

    def find_accumulation_signals(
        self,
        fund_filings: Dict[str, List[FilingMetadata]],
        min_funds_buying: int = 2,
    ) -> List[SmartMoneySignal]:
        """
        Find stocks where multiple funds are simultaneously accumulating.

        Requires at least 2 quarters of data per fund to detect changes.
        """
        # Track who is buying what
        buyers_by_stock: Dict[str, List[str]] = defaultdict(list)
        sellers_by_stock: Dict[str, List[str]] = defaultdict(list)
        holders_by_stock: Dict[str, List[str]] = defaultdict(list)
        holding_details: Dict[str, HoldingEntry] = {}
        fund_names_by_key: Dict[str, str] = {}

        for fund_key, filings in fund_filings.items():
            if len(filings) < 2:
                continue  # Need prior quarter for comparison

            current = filings[0]
            prior = filings[1]
            fund_names_by_key[fund_key] = current.fund_name

            current_idx = {
                (h.cusip or h.issuer_name.upper()): h
                for h in current.holdings if not h.put_call
            }
            prior_idx = {
                (h.cusip or h.issuer_name.upper()): h
                for h in prior.holdings if not h.put_call
            }

            all_keys = set(current_idx.keys()) | set(prior_idx.keys())

            for key in all_keys:
                curr = current_idx.get(key)
                prev = prior_idx.get(key)

                if curr:
                    holding_details[key] = curr

                if curr and not prev:
                    buyers_by_stock[key].append(fund_key)
                elif prev and not curr:
                    sellers_by_stock[key].append(fund_key)
                elif curr and prev:
                    pct_change = ((curr.shares - prev.shares) / prev.shares * 100
                                  if prev.shares > 0 else 0)
                    if pct_change > 5:
                        buyers_by_stock[key].append(fund_key)
                    elif pct_change < -5:
                        sellers_by_stock[key].append(fund_key)
                    else:
                        holders_by_stock[key].append(fund_key)

        # Find stocks with coordinated accumulation
        signals = []
        for key, buyers in buyers_by_stock.items():
            if len(buyers) < min_funds_buying:
                continue

            holding = holding_details.get(key)
            if not holding:
                continue

            sellers = sellers_by_stock.get(key, [])
            holders = holders_by_stock.get(key, [])

            # Determine trend
            if len(buyers) > len(sellers) + len(holders):
                trend = "accumulating"
            elif len(sellers) > len(buyers) + len(holders):
                trend = "distributing"
            elif abs(len(buyers) - len(sellers)) <= 1:
                trend = "mixed"
            else:
                trend = "steady"

            conviction = min(100, len(buyers) * 20 + len(holders) * 5)

            signal = SmartMoneySignal(
                issuer_name=holding.issuer_name,
                cusip=holding.cusip,
                num_funds_holding=len(buyers) + len(holders),
                fund_names=[fund_names_by_key.get(f, f) for f in buyers + holders],
                funds_buying=[fund_names_by_key.get(f, f) for f in buyers],
                funds_selling=[fund_names_by_key.get(f, f) for f in sellers],
                funds_holding_steady=[fund_names_by_key.get(f, f) for f in holders],
                conviction_score=conviction,
                trend=trend,
            )
            signals.append(signal)

        signals.sort(key=lambda s: (s.conviction_score, s.num_funds_holding), reverse=True)
        return signals[:30]

    def build_smart_money_portfolio(
        self,
        fund_filings: Dict[str, List[FilingMetadata]],
        strategy: str = "consensus",
        top_n: int = 25,
    ) -> SmartMoneyPortfolio:
        """
        Build a portfolio based on smart money consensus.

        Strategies:
        - "consensus": Stocks held by the most funds with highest conviction
        - "accumulation": Stocks being actively bought by multiple funds
        - "concentration": Highest-conviction single-fund positions

        Returns a normalized portfolio with weights.
        """
        report_periods = []
        for filings in fund_filings.values():
            if filings:
                report_periods.append(filings[0].report_period)

        report_period = max(report_periods) if report_periods else "Unknown"
        num_funds = sum(1 for f in fund_filings.values() if f)

        if strategy == "consensus":
            signals = self.find_consensus_positions(fund_filings, min_funds=2, top_n=top_n)
            description = f"Stocks held by {num_funds}+ top hedge funds with highest aggregate conviction"
        elif strategy == "accumulation":
            signals = self.find_accumulation_signals(fund_filings, min_funds_buying=2)
            signals = signals[:top_n]
            description = f"Stocks being actively accumulated by multiple top hedge funds"
        else:
            signals = self.find_consensus_positions(fund_filings, min_funds=1, top_n=top_n)
            description = f"High-conviction positions from tracked hedge funds"

        if not signals:
            return SmartMoneyPortfolio(
                strategy=strategy,
                description=description,
                num_funds_analyzed=num_funds,
                report_period=report_period,
                positions=[],
            )

        # Normalize weights by conviction score
        total_conviction = sum(s.conviction_score for s in signals)
        positions = []
        total_aum = 0

        for signal in signals:
            weight = (signal.conviction_score / total_conviction * 100) if total_conviction > 0 else 0
            total_aum += signal.total_value_millions
            positions.append({
                "rank": len(positions) + 1,
                "issuer_name": signal.issuer_name,
                "cusip": signal.cusip,
                "num_funds": signal.num_funds_holding,
                "fund_names": signal.fund_names[:5],  # top 5 fund names
                "total_value_millions": round(signal.total_value_millions, 2),
                "weight_pct": round(weight, 2),
                "conviction_score": round(signal.conviction_score, 1),
                "trend": signal.trend,
                "funds_buying": signal.funds_buying,
                "funds_selling": signal.funds_selling,
            })

        return SmartMoneyPortfolio(
            strategy=strategy,
            description=description,
            num_funds_analyzed=num_funds,
            report_period=report_period,
            positions=positions,
            total_tracked_aum_millions=total_aum,
        )

    def _compute_conviction_score(
        self,
        num_funds: int,
        total_value_millions: float,
        fund_holdings: Dict[str, HoldingEntry],
        fund_filings: Dict[str, List[FilingMetadata]],
    ) -> float:
        """
        Score conviction based on breadth and depth of holdings.

        Score components:
        - Breadth: How many funds hold it (0-40 pts)
        - Size: Total value across funds (0-30 pts)
        - Concentration: Average portfolio weight (0-30 pts)
        """
        # Breadth component
        breadth_score = min(40, num_funds * 8)

        # Size component (log scale)
        import math
        size_score = min(30, math.log10(max(total_value_millions, 1)) * 10)

        # Concentration component: avg weight in each fund's portfolio
        concentration_scores = []
        for fund_key, holding in fund_holdings.items():
            filings = fund_filings.get(fund_key, [])
            if filings:
                latest = filings[0]
                total_fund_value = sum(h.value_thousands for h in latest.holdings)
                if total_fund_value > 0:
                    weight = holding.value_thousands / total_fund_value * 100
                    concentration_scores.append(weight)

        avg_concentration = (sum(concentration_scores) / len(concentration_scores)
                             if concentration_scores else 0)
        concentration_score = min(30, avg_concentration * 3)

        return breadth_score + size_score + concentration_score
