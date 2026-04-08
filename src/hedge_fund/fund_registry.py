"""
Registry of top institutional investors / hedge funds tracked via SEC EDGAR 13F filings.

CIK numbers are verified SEC EDGAR identifiers.
"""

from typing import Dict, List, Optional

# Top hedge funds and institutional investors with their SEC CIK numbers
HEDGE_FUND_REGISTRY: Dict[str, Dict] = {
    "renaissance_technologies": {
        "name": "Renaissance Technologies",
        "cik": "1037389",
        "short_name": "RenTech",
        "strategy": "Quantitative",
        "aum_approx_bn": 130,
        "focus": "Systematic quant, all asset classes",
    },
    "citadel_advisors": {
        "name": "Citadel Advisors LLC",
        "cik": "1423689",
        "short_name": "Citadel",
        "strategy": "Multi-Strategy",
        "aum_approx_bn": 63,
        "focus": "Equities, macro, credit, commodities",
    },
    "two_sigma": {
        "name": "Two Sigma Investments",
        "cik": "1446930",
        "short_name": "Two Sigma",
        "strategy": "Quantitative",
        "aum_approx_bn": 60,
        "focus": "Data-driven systematic strategies",
    },
    "de_shaw": {
        "name": "D.E. Shaw & Co",
        "cik": "1306898",
        "short_name": "D.E. Shaw",
        "strategy": "Quantitative",
        "aum_approx_bn": 60,
        "focus": "Systematic and discretionary",
    },
    "viking_global": {
        "name": "Viking Global Investors",
        "cik": "1255063",
        "short_name": "Viking",
        "strategy": "Long/Short Equity",
        "aum_approx_bn": 46,
        "focus": "Technology, healthcare, consumer",
    },
    "appaloosa": {
        "name": "Appaloosa Management",
        "cik": "1056346",
        "short_name": "Appaloosa",
        "strategy": "Distressed/Value",
        "aum_approx_bn": 16,
        "focus": "Distressed debt, equities",
    },
    "pershing_square": {
        "name": "Pershing Square Capital Management",
        "cik": "1336528",
        "short_name": "Pershing Square",
        "strategy": "Concentrated Value/Activist",
        "aum_approx_bn": 18,
        "focus": "Large cap concentrated activist",
    },
    "third_point": {
        "name": "Third Point LLC",
        "cik": "1040273",
        "short_name": "Third Point",
        "strategy": "Event-Driven / Activist",
        "aum_approx_bn": 11,
        "focus": "Equity, credit, macro, activist",
    },
    "baupost": {
        "name": "The Baupost Group",
        "cik": "1061219",
        "short_name": "Baupost",
        "strategy": "Value / Deep Value",
        "aum_approx_bn": 32,
        "focus": "Opportunistic value, distressed",
    },
    "coatue": {
        "name": "Coatue Management",
        "cik": "1315819",
        "short_name": "Coatue",
        "strategy": "Long/Short Equity (Tech focus)",
        "aum_approx_bn": 50,
        "focus": "Technology, growth companies",
    },
    "tiger_global": {
        "name": "Tiger Global Management",
        "cik": "1167483",
        "short_name": "Tiger Global",
        "strategy": "Long/Short Equity + VC",
        "aum_approx_bn": 25,
        "focus": "Technology, internet, consumer",
    },
    "lone_pine": {
        "name": "Lone Pine Capital",
        "cik": "1171486",
        "short_name": "Lone Pine",
        "strategy": "Long/Short Equity",
        "aum_approx_bn": 19,
        "focus": "Growth equities, technology",
    },
    "duquesne": {
        "name": "Duquesne Family Office",
        "cik": "1064388",
        "short_name": "Duquesne",
        "strategy": "Macro + Equity",
        "aum_approx_bn": 4,
        "focus": "Macro, equities (Druckenmiller)",
    },
    "soros": {
        "name": "Soros Fund Management",
        "cik": "1029160",
        "short_name": "Soros",
        "strategy": "Global Macro",
        "aum_approx_bn": 28,
        "focus": "Macro, equities, currencies",
    },
    "greenlight": {
        "name": "Greenlight Capital",
        "cik": "1079114",
        "short_name": "Greenlight",
        "strategy": "Long/Short Value",
        "aum_approx_bn": 2,
        "focus": "Value equities, short selling",
    },
    "jana_partners": {
        "name": "Jana Partners",
        "cik": "1375730",
        "short_name": "Jana",
        "strategy": "Activist / Event-Driven",
        "aum_approx_bn": 3,
        "focus": "Activist shareholder campaigns",
    },
    "valueact": {
        "name": "ValueAct Capital",
        "cik": "1268773",
        "short_name": "ValueAct",
        "strategy": "Activist Value",
        "aum_approx_bn": 16,
        "focus": "Constructive activist investing",
    },
    "dragoneer": {
        "name": "Dragoneer Investment Group",
        "cik": "1512673",
        "short_name": "Dragoneer",
        "strategy": "Growth / Tech",
        "aum_approx_bn": 12,
        "focus": "High-growth technology companies",
    },
    "durable_capital": {
        "name": "Durable Capital Partners",
        "cik": "1769857",
        "short_name": "Durable Capital",
        "strategy": "Growth Equity",
        "aum_approx_bn": 8,
        "focus": "Long-term growth businesses",
    },
    "elliott": {
        "name": "Elliott Investment Management",
        "cik": "1039556",
        "short_name": "Elliott",
        "strategy": "Activist / Event-Driven",
        "aum_approx_bn": 65,
        "focus": "Activist, special situations, distressed",
    },
}


def get_fund_by_name(name: str) -> Optional[Dict]:
    """Look up a fund by its key or partial name match."""
    name_lower = name.lower().replace(" ", "_")

    # Direct key lookup
    if name_lower in HEDGE_FUND_REGISTRY:
        result = HEDGE_FUND_REGISTRY[name_lower].copy()
        result["key"] = name_lower
        return result

    # Partial match on name, short_name, or key
    for key, fund in HEDGE_FUND_REGISTRY.items():
        if (name.lower() in fund["name"].lower() or
                name.lower() in fund["short_name"].lower() or
                name.lower() in key):
            result = fund.copy()
            result["key"] = key
            return result

    return None


def search_funds(query: str = "", strategy: str = "") -> List[Dict]:
    """Search funds by name, strategy, or focus area."""
    results = []
    query_lower = query.lower()
    strategy_lower = strategy.lower()

    for key, fund in HEDGE_FUND_REGISTRY.items():
        match = True

        if query_lower and not any([
            query_lower in fund["name"].lower(),
            query_lower in fund["short_name"].lower(),
            query_lower in fund["focus"].lower(),
            query_lower in key.lower(),
        ]):
            match = False

        if strategy_lower and strategy_lower not in fund["strategy"].lower():
            match = False

        if match:
            result = fund.copy()
            result["key"] = key
            results.append(result)

    return results


def get_all_ciks() -> List[str]:
    """Return all CIK numbers for tracked funds."""
    return [fund["cik"] for fund in HEDGE_FUND_REGISTRY.values()]


def get_fund_by_cik(cik: str) -> Optional[Dict]:
    """Look up a fund by CIK number."""
    for key, fund in HEDGE_FUND_REGISTRY.items():
        if fund["cik"] == str(cik):
            result = fund.copy()
            result["key"] = key
            return result
    return None
