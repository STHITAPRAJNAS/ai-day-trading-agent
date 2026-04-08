"""
Hedge Fund Tracking Agent using Google ADK.

This agent replicates what Perplexity Computer does for hedge fund research:
- Fetches real SEC EDGAR 13F filings from institutional investors
- Tracks portfolio changes quarter over quarter
- Identifies "smart money" consensus positions
- Builds portfolios based on hedge fund conviction
- Answers natural language questions about hedge fund activity

The agent has tools that mirror Perplexity's deep research capabilities:
fetching live data, parsing filings, synthesizing across multiple funds,
and generating actionable portfolio insights.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from google.adk.agents import LlmAgent
from google.adk.tools import FunctionTool

from ..hedge_fund.sec_edgar_client import SECEdgarClient
from ..hedge_fund.fund_registry import (
    HEDGE_FUND_REGISTRY,
    get_fund_by_name,
    search_funds,
)
from ..hedge_fund.portfolio_analyzer import PortfolioAnalyzer
from ..hedge_fund.smart_money import SmartMoneyAnalyzer

logger = logging.getLogger(__name__)

# Initialize shared clients
_edgar_client = SECEdgarClient()
_portfolio_analyzer = PortfolioAnalyzer()
_smart_money = SmartMoneyAnalyzer()


# ─────────────────────────────────────────────
# Tool functions (called by the ADK agent)
# ─────────────────────────────────────────────

def list_tracked_funds(strategy_filter: str = "") -> str:
    """
    List all tracked hedge funds in the registry.

    Args:
        strategy_filter: Optional filter by strategy type
                         (e.g. "quant", "activist", "value", "long/short")

    Returns:
        JSON string with fund list including name, strategy, and approx AUM.
    """
    funds = search_funds(strategy=strategy_filter)
    result = []
    for f in funds:
        result.append({
            "key": f["key"],
            "name": f["name"],
            "short_name": f["short_name"],
            "strategy": f["strategy"],
            "focus": f["focus"],
            "aum_approx_bn": f["aum_approx_bn"],
        })
    return json.dumps({"funds": result, "total": len(result)}, indent=2)


def get_fund_holdings(fund_name: str, num_quarters: int = 1) -> str:
    """
    Fetch the latest 13F holdings for a hedge fund from SEC EDGAR.

    This fetches LIVE data directly from SEC EDGAR, showing exactly
    what the fund reported holding in their most recent quarterly filing.

    Args:
        fund_name: Fund name or key (e.g. "Renaissance Technologies",
                   "citadel", "two_sigma", "bridgewater")
        num_quarters: Number of quarters to fetch (1-4, default 1)

    Returns:
        JSON with top holdings, total portfolio value, and filing metadata.
    """
    fund = get_fund_by_name(fund_name)
    if not fund:
        return json.dumps({"error": f"Fund '{fund_name}' not found. Use list_tracked_funds() to see available funds."})

    cik = fund["cik"]
    logger.info(f"Fetching holdings for {fund['name']} (CIK: {cik})")

    try:
        filings = _edgar_client.get_fund_portfolio(
            cik=cik,
            fund_name=fund["name"],
            num_quarters=min(num_quarters, 4),
        )

        if not filings:
            return json.dumps({"error": f"No 13F filings found for {fund['name']}. The fund may not file 13F."})

        latest = filings[0]
        prior = filings[1] if len(filings) > 1 else None

        snapshot = _portfolio_analyzer.analyze_filing(latest, prior)
        result = snapshot.to_dict()
        result["fund_info"] = {
            "name": fund["name"],
            "strategy": fund["strategy"],
            "focus": fund["focus"],
            "cik": cik,
        }
        return json.dumps(result, indent=2)

    except Exception as e:
        logger.error(f"Error fetching holdings for {fund_name}: {e}")
        return json.dumps({"error": str(e)})


def compare_fund_quarters(fund_name: str) -> str:
    """
    Compare a hedge fund's current quarter holdings to the prior quarter.

    Shows exactly what they bought, sold, increased, and decreased -
    the same analysis Perplexity Computer surfaces from 13F filings.

    Args:
        fund_name: Fund name or key (e.g. "Renaissance Technologies", "citadel")

    Returns:
        JSON with new positions, exits, increases, and decreases.
    """
    fund = get_fund_by_name(fund_name)
    if not fund:
        return json.dumps({"error": f"Fund '{fund_name}' not found."})

    try:
        filings = _edgar_client.get_fund_portfolio(
            cik=fund["cik"],
            fund_name=fund["name"],
            num_quarters=2,
        )

        if len(filings) < 2:
            return json.dumps({
                "warning": "Only one quarter available - cannot compare. Showing latest holdings.",
                "latest_holdings": _portfolio_analyzer.get_top_holdings_summary(filings[0].holdings)
                if filings else [],
            })

        current, prior = filings[0], filings[1]
        snapshot = _portfolio_analyzer.analyze_filing(current, prior)

        return json.dumps({
            "fund": fund["name"],
            "current_period": current.report_period,
            "prior_period": prior.report_period,
            "portfolio_value_millions": snapshot.total_value_millions,
            "total_holdings": snapshot.total_holdings,
            "new_positions": snapshot.new_positions[:15],
            "exited_positions": snapshot.exited_positions[:15],
            "increased_positions": snapshot.increased_positions[:10],
            "decreased_positions": snapshot.decreased_positions[:10],
            "top_10_holdings": snapshot.top_holdings[:10],
        }, indent=2)

    except Exception as e:
        logger.error(f"Error comparing quarters for {fund_name}: {e}")
        return json.dumps({"error": str(e)})


def find_smart_money_stocks(
    fund_keys: str = "",
    min_funds: int = 3,
    strategy: str = "consensus",
) -> str:
    """
    Find stocks where multiple top hedge funds have high-conviction positions.

    This is the "smart money" signal - stocks owned by many elite funds
    simultaneously, weighted by how much of each fund's portfolio it represents.

    Args:
        fund_keys: Comma-separated fund keys to analyze (empty = use all)
                   Example: "renaissance_technologies,citadel_advisors,two_sigma"
        min_funds: Minimum number of funds required to flag as consensus (default 3)
        strategy: Analysis strategy:
                  "consensus" - stocks held by most funds
                  "accumulation" - stocks being actively bought

    Returns:
        JSON with ranked smart money signals and portfolio weights.
    """
    # Determine which funds to use
    if fund_keys:
        keys = [k.strip() for k in fund_keys.split(",")]
        funds_to_use = {k: HEDGE_FUND_REGISTRY[k] for k in keys if k in HEDGE_FUND_REGISTRY}
    else:
        # Use a curated set of 10 well-known funds for speed
        default_keys = [
            "renaissance_technologies", "citadel_advisors", "two_sigma",
            "viking_global", "coatue", "tiger_global", "lone_pine",
            "appaloosa", "pershing_square", "third_point",
        ]
        funds_to_use = {k: HEDGE_FUND_REGISTRY[k] for k in default_keys if k in HEDGE_FUND_REGISTRY}

    if not funds_to_use:
        return json.dumps({"error": "No valid fund keys provided."})

    # Fetch filings for each fund
    logger.info(f"Fetching filings for {len(funds_to_use)} funds...")
    fund_filings = {}

    for fund_key, fund_info in funds_to_use.items():
        try:
            filings = _edgar_client.get_fund_portfolio(
                cik=fund_info["cik"],
                fund_name=fund_info["name"],
                num_quarters=2,
            )
            if filings:
                fund_filings[fund_key] = filings
                logger.info(f"  ✓ {fund_info['name']}: {filings[0].total_holdings} holdings")
        except Exception as e:
            logger.warning(f"  ✗ {fund_info['name']}: {e}")

    if not fund_filings:
        return json.dumps({"error": "Could not fetch filings for any fund."})

    # Run smart money analysis
    portfolio = _smart_money.build_smart_money_portfolio(
        fund_filings=fund_filings,
        strategy=strategy,
        top_n=30,
    )

    return json.dumps({
        "strategy": portfolio.strategy,
        "description": portfolio.description,
        "funds_analyzed": list(fund_filings.keys()),
        "num_funds_with_data": len(fund_filings),
        "report_period": portfolio.report_period,
        "total_tracked_aum_millions": portfolio.total_tracked_aum_millions,
        "smart_money_positions": portfolio.positions[:25],
    }, indent=2)


def get_stock_fund_ownership(stock_name: str, fund_keys: str = "") -> str:
    """
    Find which tracked hedge funds own a specific stock.

    Args:
        stock_name: Stock name or CUSIP to search for
                    (e.g. "Apple", "NVDA", "NVIDIA", "Microsoft")
        fund_keys: Comma-separated fund keys to search (empty = search all tracked funds)

    Returns:
        JSON showing which funds hold this stock and their position details.
    """
    if fund_keys:
        keys = [k.strip() for k in fund_keys.split(",")]
        funds_to_search = {k: HEDGE_FUND_REGISTRY[k] for k in keys if k in HEDGE_FUND_REGISTRY}
    else:
        funds_to_search = HEDGE_FUND_REGISTRY

    stock_lower = stock_name.lower()
    ownership = []

    for fund_key, fund_info in funds_to_search.items():
        try:
            filings = _edgar_client.get_fund_portfolio(
                cik=fund_info["cik"],
                fund_name=fund_info["name"],
                num_quarters=1,
            )

            if not filings:
                continue

            latest = filings[0]
            for holding in latest.holdings:
                if (stock_lower in holding.issuer_name.lower() or
                        stock_lower == holding.cusip.lower()):

                    total_value = sum(h.value_thousands for h in latest.holdings)
                    weight = (holding.value_thousands / total_value * 100) if total_value > 0 else 0

                    ownership.append({
                        "fund_name": fund_info["name"],
                        "fund_key": fund_key,
                        "strategy": fund_info["strategy"],
                        "holding": {
                            "issuer_name": holding.issuer_name,
                            "value_millions": round(holding.value_millions, 2),
                            "shares": holding.shares,
                            "portfolio_weight_pct": round(weight, 2),
                            "report_period": holding.report_period,
                        },
                    })
                    break

        except Exception as e:
            logger.warning(f"Error checking {fund_info['name']} for {stock_name}: {e}")

    ownership.sort(key=lambda x: x["holding"]["value_millions"], reverse=True)

    return json.dumps({
        "stock_searched": stock_name,
        "funds_holding": len(ownership),
        "ownership": ownership,
        "summary": f"{len(ownership)} tracked hedge funds hold {stock_name}",
    }, indent=2)


def build_hedge_fund_portfolio(
    strategy: str = "consensus",
    fund_keys: str = "",
    top_n: int = 20,
) -> str:
    """
    Build an investable portfolio based on hedge fund activity.

    Constructs a diversified portfolio by aggregating positions from
    multiple top hedge funds, weighted by conviction signals from
    their 13F SEC filings.

    Args:
        strategy: Portfolio construction approach:
                  "consensus" - stocks held by most funds (default)
                  "accumulation" - stocks being bought by multiple funds
                  "clone_top" - clone the top fund's highest-conviction positions
        fund_keys: Comma-separated fund keys (empty = curated default set)
        top_n: Number of positions in the output portfolio (default 20)

    Returns:
        JSON with a ranked, weighted portfolio of positions.
    """
    if strategy == "clone_top":
        # Clone the single top fund's portfolio (e.g. Renaissance)
        fund = get_fund_by_name("renaissance_technologies")
        try:
            filings = _edgar_client.get_fund_portfolio(
                cik=fund["cik"],
                fund_name=fund["name"],
                num_quarters=1,
            )
            if filings:
                portfolio = _portfolio_analyzer.build_conviction_portfolio(filings, top_n=top_n)
                return json.dumps({
                    "strategy": "clone_top",
                    "description": f"Top {top_n} positions from {fund['name']} (highest conviction by portfolio weight)",
                    "fund": fund["name"],
                    "report_period": filings[0].report_period,
                    "portfolio": portfolio,
                }, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # For consensus and accumulation strategies, use multi-fund analysis
    return find_smart_money_stocks(
        fund_keys=fund_keys,
        min_funds=2,
        strategy=strategy,
    )


def search_fund_by_name(query: str) -> str:
    """
    Search for a hedge fund by name, strategy, or investment focus.

    Args:
        query: Search query (e.g. "tech growth", "activist", "quant")

    Returns:
        JSON with matching funds and their details.
    """
    results = search_funds(query=query)
    if not results:
        # Try broader search
        results = search_funds(strategy=query)

    return json.dumps({
        "query": query,
        "results": results,
        "count": len(results),
    }, indent=2)


def get_filing_summary(fund_name: str) -> str:
    """
    Get a high-level summary of a fund's most recent 13F filing.

    Shows the filing date, total AUM reported, top positions,
    and key statistics without pulling full holdings.

    Args:
        fund_name: Fund name or key

    Returns:
        JSON summary of the most recent 13F filing.
    """
    fund = get_fund_by_name(fund_name)
    if not fund:
        return json.dumps({"error": f"Fund '{fund_name}' not found."})

    try:
        filing_list = _edgar_client.get_13f_filing_list(fund["cik"], num_quarters=1)

        if not filing_list:
            return json.dumps({"error": f"No 13F filings found for {fund['name']}."})

        latest = filing_list[0]

        # Fetch just enough to get the total
        filings = _edgar_client.get_fund_portfolio(
            cik=fund["cik"],
            fund_name=fund["name"],
            num_quarters=1,
        )

        if filings:
            f = filings[0]
            return json.dumps({
                "fund": fund["name"],
                "strategy": fund["strategy"],
                "cik": fund["cik"],
                "latest_filing": {
                    "filing_date": f.filing_date,
                    "report_period": f.report_period,
                    "form_type": f.form_type,
                    "total_portfolio_value_millions": round(f.total_value_thousands / 1000, 2),
                    "total_holdings": f.total_holdings,
                    "accession_number": f.accession_number,
                },
                "top_5_holdings": _portfolio_analyzer.get_top_holdings_summary(f.holdings, top_n=5),
            }, indent=2)

        return json.dumps(latest, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})


# ─────────────────────────────────────────────
# Build the Google ADK Agent
# ─────────────────────────────────────────────

HEDGE_FUND_SYSTEM_PROMPT = """You are a sophisticated hedge fund research agent with access to live SEC EDGAR 13F filing data.

You work exactly like Perplexity Computer does for hedge fund research - you fetch real data, analyze it, and synthesize insights.

Your capabilities:
1. **Track Real Holdings**: Fetch live 13F filings from SEC EDGAR for 20+ top hedge funds
2. **Compare Quarters**: Show exactly what each fund bought, sold, added, and trimmed
3. **Smart Money Signals**: Identify stocks where multiple elite funds are accumulating simultaneously
4. **Portfolio Building**: Construct investable portfolios based on hedge fund conviction
5. **Fund Deep Dives**: Analyze any tracked fund's strategy, portfolio concentration, and changes

Available hedge funds include:
- Quant funds: Renaissance Technologies, Two Sigma, D.E. Shaw, Citadel
- Long/Short: Viking Global, Coatue, Tiger Global, Lone Pine
- Activist: Pershing Square, Elliott, Third Point, Jana Partners
- Value: Appaloosa, Baupost, Greenlight, Duquesne (Druckenmiller)
- Macro: Soros Fund Management

When asked to research hedge funds:
1. Always use the tools to fetch REAL data from SEC EDGAR
2. Present holdings with portfolio weight percentages
3. Highlight key changes (new positions and exits are most significant)
4. Identify patterns and themes across the portfolio
5. Build actionable insights from the data

Important context:
- 13F filings are filed quarterly (within 45 days of quarter end)
- They show long equity positions only (no shorts, no bonds, no non-US)
- Options (puts/calls) ARE reported separately
- Filing lag means data is always ~45-135 days old
- This is public information required by SEC for institutions with $100M+ AUM

Always acknowledge the filing lag when presenting data and note that positions may have changed since the report date.
"""


def create_hedge_fund_agent(model: str = "gemini-2.0-flash") -> LlmAgent:
    """
    Create and return the configured Hedge Fund Tracking Agent.

    This agent uses Google ADK with function tools to fetch and analyze
    real SEC EDGAR 13F filings, mirroring Perplexity Computer's ability
    to research hedge fund portfolios.
    """
    tools = [
        FunctionTool(list_tracked_funds),
        FunctionTool(get_fund_holdings),
        FunctionTool(compare_fund_quarters),
        FunctionTool(find_smart_money_stocks),
        FunctionTool(get_stock_fund_ownership),
        FunctionTool(build_hedge_fund_portfolio),
        FunctionTool(search_fund_by_name),
        FunctionTool(get_filing_summary),
    ]

    agent = LlmAgent(
        name="HedgeFundTrackingAgent",
        model=model,
        description=(
            "Tracks institutional 13F filings from top hedge funds via SEC EDGAR. "
            "Identifies smart money positions, quarter-over-quarter changes, and "
            "builds portfolios based on elite fund conviction. "
            "Works like Perplexity Computer for hedge fund research."
        ),
        instruction=HEDGE_FUND_SYSTEM_PROMPT,
        tools=tools,
    )

    return agent
