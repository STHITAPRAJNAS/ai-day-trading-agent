#!/usr/bin/env python3
"""
Hedge Fund Tracking Agent Demo
================================

Demonstrates the hedge fund tracking capabilities that mirror what
Perplexity Computer does for institutional investor research:

1. Fetches LIVE 13F filings from SEC EDGAR
2. Shows what top hedge funds are buying and selling
3. Identifies "smart money" consensus positions
4. Builds portfolios based on hedge fund conviction

Run with:
    python run_hedge_fund_demo.py

Or with a specific mode:
    python run_hedge_fund_demo.py --mode holdings --fund "renaissance_technologies"
    python run_hedge_fund_demo.py --mode compare --fund "citadel_advisors"
    python run_hedge_fund_demo.py --mode smart_money
    python run_hedge_fund_demo.py --mode portfolio
    python run_hedge_fund_demo.py --mode agent --query "What is Renaissance Technologies buying?"
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from typing import Optional

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
# Silence noisy HTTP loggers
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("requests").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


def print_section(title: str, char: str = "═"):
    width = 70
    print(f"\n{'':=<{width}}")
    print(f"  {title}")
    print(f"{'':=<{width}}\n")


def print_json(data: dict | str, max_items: int = 20):
    """Pretty print JSON data with optional truncation."""
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            print(data)
            return

    # Truncate long lists
    if isinstance(data, dict):
        for key, val in data.items():
            if isinstance(val, list) and len(val) > max_items:
                data[key] = val[:max_items] + [f"... and {len(val) - max_items} more"]

    print(json.dumps(data, indent=2))


def demo_list_funds():
    """Show all tracked hedge funds."""
    from src.hedge_fund.fund_registry import HEDGE_FUND_REGISTRY, search_funds

    print_section("Tracked Hedge Funds (SEC EDGAR 13F Filers)")

    funds = list(HEDGE_FUND_REGISTRY.values())
    print(f"{'Fund Name':<35} {'Strategy':<25} {'Approx AUM':>12}")
    print("-" * 75)
    for fund in sorted(funds, key=lambda x: x["aum_approx_bn"], reverse=True):
        print(f"{fund['name']:<35} {fund['strategy']:<25} ${fund['aum_approx_bn']:>8}B")

    print(f"\nTotal: {len(funds)} funds tracked")
    print("\nAll funds file 13F reports with the SEC quarterly.")
    print("Data is fetched live from: https://data.sec.gov/")


def demo_fund_holdings(fund_name: str = "renaissance_technologies"):
    """Fetch and display a fund's latest 13F holdings."""
    from src.hedge_fund.sec_edgar_client import SECEdgarClient
    from src.hedge_fund.fund_registry import get_fund_by_name
    from src.hedge_fund.portfolio_analyzer import PortfolioAnalyzer

    fund = get_fund_by_name(fund_name)
    if not fund:
        print(f"Fund not found: {fund_name}")
        return

    print_section(f"Live 13F Holdings: {fund['name']}")
    print(f"Strategy: {fund['strategy']}")
    print(f"Focus: {fund['focus']}")
    print(f"CIK: {fund['cik']}")
    print(f"\nFetching live data from SEC EDGAR...")

    client = SECEdgarClient()
    analyzer = PortfolioAnalyzer()

    filings = client.get_fund_portfolio(
        cik=fund["cik"],
        fund_name=fund["name"],
        num_quarters=2,
    )

    if not filings:
        print("❌ No 13F filings found. This fund may not file 13F.")
        return

    latest = filings[0]
    prior = filings[1] if len(filings) > 1 else None

    print(f"\n📋 Filing: {latest.filing_date} (Period: {latest.report_period})")
    print(f"💰 Total Portfolio Value: ${latest.total_value_thousands/1e6:.1f}M")
    print(f"📊 Total Holdings: {latest.total_holdings}")

    snapshot = analyzer.analyze_filing(latest, prior)

    print(f"\n{'─' * 65}")
    print(f"{'Rank':<5} {'Company':<35} {'Value ($M)':>10} {'Weight':>8}")
    print(f"{'─' * 65}")
    for h in snapshot.top_holdings[:15]:
        print(f"{h['rank']:<5} {h['issuer_name'][:34]:<35} {h['value_millions']:>10.1f} {h['pct_of_portfolio']:>7.1f}%")

    print(f"\nTop 10 concentration: {snapshot.concentration_top10_pct:.1f}% of portfolio")

    if prior:
        print(f"\n{'─' * 65}")
        print(f"Changes vs {prior.report_period}")
        print(f"{'─' * 65}")

        if snapshot.new_positions:
            print(f"\n🟢 NEW POSITIONS ({len(snapshot.new_positions)}):")
            for p in snapshot.new_positions[:5]:
                print(f"   {p['issuer_name'][:40]:<40} ${p['current_value_millions']:>8.1f}M")

        if snapshot.exited_positions:
            print(f"\n🔴 EXITED POSITIONS ({len(snapshot.exited_positions)}):")
            for p in snapshot.exited_positions[:5]:
                print(f"   {p['issuer_name'][:40]:<40} ${p['prior_value_millions']:>8.1f}M")

        if snapshot.increased_positions:
            print(f"\n⬆️  INCREASED ({len(snapshot.increased_positions)}):")
            for p in snapshot.increased_positions[:5]:
                print(f"   {p['issuer_name'][:35]:<35} {p['shares_change_pct']:>+7.1f}%  ${p['current_value_millions']:>8.1f}M")

        if snapshot.decreased_positions:
            print(f"\n⬇️  TRIMMED ({len(snapshot.decreased_positions)}):")
            for p in snapshot.decreased_positions[:5]:
                print(f"   {p['issuer_name'][:35]:<35} {p['shares_change_pct']:>+7.1f}%  ${p['current_value_millions']:>8.1f}M")


def demo_smart_money(fund_keys: Optional[str] = None):
    """Find smart money consensus positions across multiple funds."""
    from src.hedge_fund.sec_edgar_client import SECEdgarClient
    from src.hedge_fund.fund_registry import HEDGE_FUND_REGISTRY
    from src.hedge_fund.smart_money import SmartMoneyAnalyzer

    print_section("Smart Money Consensus Positions")
    print("Finding stocks where multiple top hedge funds have high-conviction positions...")
    print("(Fetching live 13F data from SEC EDGAR for multiple funds)\n")

    # Use a smaller curated set for the demo (faster)
    demo_keys = [
        "renaissance_technologies",
        "citadel_advisors",
        "two_sigma",
        "viking_global",
        "coatue",
    ]

    if fund_keys:
        demo_keys = [k.strip() for k in fund_keys.split(",")]

    client = SECEdgarClient()
    analyzer = SmartMoneyAnalyzer()
    fund_filings = {}

    for fund_key in demo_keys:
        if fund_key not in HEDGE_FUND_REGISTRY:
            continue
        fund_info = HEDGE_FUND_REGISTRY[fund_key]
        print(f"  Fetching {fund_info['name']}...")
        try:
            filings = client.get_fund_portfolio(
                cik=fund_info["cik"],
                fund_name=fund_info["name"],
                num_quarters=2,
            )
            if filings:
                fund_filings[fund_key] = filings
                print(f"  ✓ {fund_info['name']}: {filings[0].total_holdings} holdings, "
                      f"${filings[0].total_value_thousands/1e6:.0f}M AUM reported")
        except Exception as e:
            print(f"  ✗ {fund_info['name']}: {e}")

    if not fund_filings:
        print("❌ Could not fetch data for any fund.")
        return

    print(f"\n📊 Analyzing {len(fund_filings)} funds for consensus positions...\n")

    portfolio = analyzer.build_smart_money_portfolio(
        fund_filings=fund_filings,
        strategy="consensus",
        top_n=25,
    )

    print(f"Strategy: {portfolio.strategy}")
    print(f"Period: {portfolio.report_period}")
    print(f"Funds analyzed: {portfolio.num_funds_analyzed}")
    print(f"Total tracked AUM: ${portfolio.total_tracked_aum_millions:.0f}M")

    print(f"\n{'─' * 70}")
    print(f"{'#':<4} {'Company':<35} {'Funds':>6} {'Value ($M)':>12} {'Score':>7}")
    print(f"{'─' * 70}")

    for p in portfolio.positions[:20]:
        print(
            f"{p['rank']:<4} {p['issuer_name'][:34]:<35} {p['num_funds']:>6} "
            f"{p['total_value_millions']:>12.1f} {p['conviction_score']:>7.1f}"
        )

    print(f"\n💡 Interpretation: Higher conviction score = more funds holding with larger allocations")
    print(f"   These are the stocks that multiple elite hedge funds are betting on simultaneously.")


def demo_portfolio_builder(strategy: str = "consensus"):
    """Build a portfolio from hedge fund data."""
    from src.hedge_fund.sec_edgar_client import SECEdgarClient
    from src.hedge_fund.fund_registry import HEDGE_FUND_REGISTRY
    from src.hedge_fund.smart_money import SmartMoneyAnalyzer

    print_section(f"Hedge Fund Portfolio Builder (Strategy: {strategy})")
    print("Building an investable portfolio based on smart money activity...")

    demo_keys = [
        "renaissance_technologies", "citadel_advisors", "two_sigma",
        "viking_global", "coatue",
    ]

    client = SECEdgarClient()
    analyzer = SmartMoneyAnalyzer()
    fund_filings = {}

    for fund_key in demo_keys:
        if fund_key not in HEDGE_FUND_REGISTRY:
            continue
        fund_info = HEDGE_FUND_REGISTRY[fund_key]
        print(f"  Loading {fund_info['short_name']}...")
        try:
            filings = client.get_fund_portfolio(
                cik=fund_info["cik"],
                fund_name=fund_info["name"],
                num_quarters=2,
            )
            if filings:
                fund_filings[fund_key] = filings
        except Exception as e:
            print(f"  ✗ {fund_info['name']}: {e}")

    portfolio = analyzer.build_smart_money_portfolio(
        fund_filings=fund_filings,
        strategy=strategy,
        top_n=20,
    )

    print(f"\n📈 SMART MONEY PORTFOLIO ({strategy.upper()})")
    print(f"   Period: {portfolio.report_period}")
    print(f"   Positions: {len(portfolio.positions)}")
    print(f"   Description: {portfolio.description}")

    print(f"\n{'─' * 70}")
    print(f"{'#':<4} {'Company':<35} {'Weight':>8} {'# Funds':>8} {'Trend':>12}")
    print(f"{'─' * 70}")

    for p in portfolio.positions[:20]:
        trend_icon = {"accumulating": "🟢", "distributing": "🔴", "mixed": "🟡", "": "⚪"}.get(p.get("trend", ""), "⚪")
        print(
            f"{p['rank']:<4} {p['issuer_name'][:34]:<35} "
            f"{p['weight_pct']:>7.1f}% {p['num_funds']:>8} "
            f"{trend_icon} {p.get('trend', 'N/A'):>10}"
        )

    print(f"\n⚠️  DISCLAIMER: Based on 13F filings which lag by 45-135 days.")
    print(f"   This is for educational/research purposes only, not investment advice.")


async def demo_agent(query: str = "What are Renaissance Technologies top holdings?"):
    """Run the hedge fund agent with a natural language query."""
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    from src.agents.hedge_fund_agent import create_hedge_fund_agent

    print_section("Hedge Fund Tracking Agent (Perplexity-style Deep Research)")
    print(f"Query: {query}\n")
    print("Initializing agent with SEC EDGAR tools...\n")

    agent = create_hedge_fund_agent()
    session_service = InMemorySessionService()

    session = await session_service.create_session(
        app_name="HedgeFundTracker",
        user_id="demo_user",
        session_id="demo_session",
    )

    runner = Runner(
        agent=agent,
        app_name="HedgeFundTracker",
        session_service=session_service,
    )

    print("Agent response:\n")
    print("─" * 70)

    async for event in runner.run_async(
        user_id="demo_user",
        session_id="demo_session",
        new_message=types.Content(
            role="user",
            parts=[types.Part(text=query)],
        ),
    ):
        if hasattr(event, "content") and event.content:
            for part in event.content.parts:
                if hasattr(part, "text") and part.text:
                    print(part.text, end="", flush=True)

    print("\n" + "─" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Hedge Fund Tracking Agent Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode",
        choices=["list", "holdings", "compare", "smart_money", "portfolio", "agent"],
        default="list",
        help="Demo mode to run (default: list)",
    )
    parser.add_argument(
        "--fund",
        default="renaissance_technologies",
        help="Fund key or name for holdings/compare modes",
    )
    parser.add_argument(
        "--funds",
        default="",
        help="Comma-separated fund keys for smart_money mode",
    )
    parser.add_argument(
        "--strategy",
        choices=["consensus", "accumulation", "clone_top"],
        default="consensus",
        help="Portfolio strategy (default: consensus)",
    )
    parser.add_argument(
        "--query",
        default="What are the top smart money stocks that multiple hedge funds are buying right now?",
        help="Natural language query for agent mode",
    )

    args = parser.parse_args()

    if args.mode == "list":
        demo_list_funds()

    elif args.mode == "holdings":
        demo_fund_holdings(fund_name=args.fund)

    elif args.mode == "compare":
        demo_fund_holdings(fund_name=args.fund)

    elif args.mode == "smart_money":
        demo_smart_money(fund_keys=args.funds or None)

    elif args.mode == "portfolio":
        demo_portfolio_builder(strategy=args.strategy)

    elif args.mode == "agent":
        asyncio.run(demo_agent(query=args.query))

    else:
        # Default: show all demos sequentially
        demo_list_funds()


if __name__ == "__main__":
    main()
