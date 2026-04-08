"""
SEC EDGAR API Client for fetching 13F institutional holdings filings.

SEC EDGAR is the US Securities and Exchange Commission's Electronic Data
Gathering, Analysis, and Retrieval system. 13F filings are quarterly
disclosures of equity holdings by institutional investment managers
with >= $100M in assets under management.

Rate limit: max 10 requests/second per SEC fair-use policy.
User-Agent header required by SEC with contact info.
"""

import re
import time
import logging
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, field

import requests

logger = logging.getLogger(__name__)

# SEC EDGAR endpoints
EDGAR_DATA_URL = "https://data.sec.gov"
EDGAR_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data"
EDGAR_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"

# SEC requires a descriptive User-Agent with contact info
SEC_USER_AGENT = "HedgeFundTracker/1.0 contact@hedgefundtracker.com"

# Rate limiting: 10 req/sec max
_REQUEST_INTERVAL = 0.11  # 110ms between requests


@dataclass
class HoldingEntry:
    """A single equity holding from a 13F filing."""
    issuer_name: str
    ticker: str = ""
    cusip: str = ""
    title_of_class: str = ""
    value_thousands: int = 0          # Market value in thousands USD
    shares: int = 0                    # Number of shares
    share_type: str = "SH"             # SH=shares, PRN=principal
    investment_discretion: str = "SOLE"
    put_call: str = ""                 # "" = common, "Put" or "Call" for options
    filing_date: str = ""
    report_period: str = ""

    @property
    def value_usd(self) -> float:
        return self.value_thousands * 1000

    @property
    def value_millions(self) -> float:
        return self.value_thousands / 1000

    def to_dict(self) -> Dict:
        return {
            "issuer_name": self.issuer_name,
            "ticker": self.ticker,
            "cusip": self.cusip,
            "title_of_class": self.title_of_class,
            "value_thousands": self.value_thousands,
            "value_millions": round(self.value_millions, 2),
            "shares": self.shares,
            "share_type": self.share_type,
            "investment_discretion": self.investment_discretion,
            "put_call": self.put_call,
            "filing_date": self.filing_date,
            "report_period": self.report_period,
        }


@dataclass
class FilingMetadata:
    """Metadata for a 13F-HR filing."""
    cik: str
    fund_name: str
    accession_number: str
    filing_date: str
    report_period: str
    form_type: str = "13F-HR"
    total_value_thousands: int = 0
    total_holdings: int = 0
    holdings: List[HoldingEntry] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "cik": self.cik,
            "fund_name": self.fund_name,
            "accession_number": self.accession_number,
            "filing_date": self.filing_date,
            "report_period": self.report_period,
            "form_type": self.form_type,
            "total_value_millions": round(self.total_value_thousands / 1000, 2),
            "total_holdings": self.total_holdings,
        }


class SECEdgarClient:
    """
    Client for the SEC EDGAR API.

    Fetches 13F institutional holdings filings for hedge funds and
    parses them into structured data for analysis.
    """

    def __init__(self, user_agent: str = SEC_USER_AGENT):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
            "Accept": "application/json, text/html, application/xml",
        })
        self._last_request_time = 0.0

    def _rate_limit(self):
        """Enforce SEC rate limit of max 10 requests/second."""
        elapsed = time.time() - self._last_request_time
        if elapsed < _REQUEST_INTERVAL:
            time.sleep(_REQUEST_INTERVAL - elapsed)
        self._last_request_time = time.time()

    def _get(self, url: str, **kwargs) -> requests.Response:
        """Make a rate-limited GET request."""
        self._rate_limit()
        try:
            resp = self.session.get(url, timeout=30, **kwargs)
            resp.raise_for_status()
            return resp
        except requests.RequestException as e:
            logger.error(f"EDGAR request failed: {url} -> {e}")
            raise

    def get_submissions(self, cik: str) -> Dict:
        """
        Get all filings metadata for a given CIK.

        Returns the EDGAR submissions JSON which includes entity info
        and a list of all recent filings.
        """
        cik_padded = str(cik).zfill(10)
        url = f"{EDGAR_DATA_URL}/submissions/CIK{cik_padded}.json"
        logger.info(f"Fetching submissions for CIK {cik}")
        resp = self._get(url)
        return resp.json()

    def get_13f_filing_list(self, cik: str, num_quarters: int = 4) -> List[Dict]:
        """
        Get the most recent 13F-HR filings for a given CIK.

        Returns list of dicts with: accession_number, filing_date,
        report_date, primary_document.
        """
        submissions = self.get_submissions(cik)
        recent = submissions.get("filings", {}).get("recent", {})

        forms = recent.get("form", [])
        accessions = recent.get("accessionNumber", [])
        filing_dates = recent.get("filingDate", [])
        report_dates = recent.get("reportDate", [])
        primary_docs = recent.get("primaryDocument", [])

        filings = []
        for i, form in enumerate(forms):
            if form in ("13F-HR", "13F-HR/A") and len(filings) < num_quarters:
                filings.append({
                    "form_type": form,
                    "accession_number": accessions[i] if i < len(accessions) else "",
                    "filing_date": filing_dates[i] if i < len(filing_dates) else "",
                    "report_date": report_dates[i] if i < len(report_dates) else "",
                    "primary_document": primary_docs[i] if i < len(primary_docs) else "",
                    "cik": cik,
                    "fund_name": submissions.get("name", "Unknown"),
                })

        logger.info(f"Found {len(filings)} 13F filings for CIK {cik}")
        return filings

    def _find_infotable_filename(self, cik: str, accession_nodash: str) -> Optional[str]:
        """
        Find the information table XML filename in a filing.

        Tries the EDGAR filing index to find the infotable XML document.
        """
        # Try the JSON index endpoint
        accession_with_dashes = f"{accession_nodash[:10]}-{accession_nodash[10:12]}-{accession_nodash[12:]}"
        index_url = f"{EDGAR_ARCHIVE_URL}/{cik}/{accession_nodash}/{accession_with_dashes}-index.json"

        try:
            self._rate_limit()
            resp = self.session.get(index_url, timeout=15)
            if resp.status_code == 200:
                index_data = resp.json()
                for item in index_data.get("directory", {}).get("item", []):
                    fname = item.get("name", "").lower()
                    if (fname.endswith(".xml") and
                            ("infotable" in fname or "information" in fname or "13f" in fname)):
                        return item["name"]
        except Exception:
            pass

        # Fall back to common filename patterns
        common_names = [
            "form13fInfoTable.xml",
            "infotable.xml",
            "13fInfoTable.xml",
            "informationTable.xml",
        ]
        for name in common_names:
            url = f"{EDGAR_ARCHIVE_URL}/{cik}/{accession_nodash}/{name}"
            try:
                self._rate_limit()
                resp = self.session.head(url, timeout=10)
                if resp.status_code == 200:
                    return name
            except Exception:
                continue

        return None

    def _fetch_xml_text(self, cik: str, accession_nodash: str, filename: str) -> Optional[str]:
        """Download the raw XML text of a filing document."""
        url = f"{EDGAR_ARCHIVE_URL}/{cik}/{accession_nodash}/{filename}"
        try:
            resp = self._get(url)
            return resp.text
        except Exception as e:
            logger.error(f"Failed to fetch XML {url}: {e}")
            return None

    def _parse_infotable_xml(self, xml_text: str, filing_date: str = "", report_period: str = "") -> List[HoldingEntry]:
        """
        Parse the 13F information table XML into HoldingEntry objects.

        Handles both namespaced and non-namespaced XML formats.
        """
        holdings = []

        # Strip common XML namespaces for easier parsing
        xml_clean = re.sub(r'\s+xmlns(?::\w+)?="[^"]*"', "", xml_text)
        xml_clean = re.sub(r'<(\w+):(\w+)', r'<\2', xml_clean)
        xml_clean = re.sub(r'</(\w+):(\w+)', r'</\2', xml_clean)

        try:
            root = ET.fromstring(xml_clean)
        except ET.ParseError as e:
            logger.error(f"XML parse error: {e}")
            return holdings

        # Find all infoTable elements (case-insensitive via search)
        info_tables = (
            root.findall(".//infoTable") or
            root.findall(".//InfoTable") or
            root.findall(".//infotable")
        )

        for entry in info_tables:
            def get_text(tag_names, default=""):
                for tag in tag_names:
                    el = entry.find(tag)
                    if el is not None and el.text:
                        return el.text.strip()
                return default

            def get_int(tag_names, default=0):
                val = get_text(tag_names, str(default))
                try:
                    return int(val.replace(",", ""))
                except (ValueError, AttributeError):
                    return default

            issuer = get_text(["nameOfIssuer", "NameOfIssuer", "nameofissuer"])
            cusip = get_text(["cusip", "CUSIP"])
            title = get_text(["titleOfClass", "TitleOfClass", "titleofclass"])
            value = get_int(["value", "Value"])
            shares = get_int(["sshPrnamt", "SshPrnamt", "SSHPRNAMT"])
            share_type = get_text(["sshPrnamtType", "SshPrnamtType"], "SH")
            discretion = get_text(["investmentDiscretion", "InvestmentDiscretion"], "SOLE")
            put_call = get_text(["putCall", "PutCall", "put_call"])

            if issuer and value > 0:
                holdings.append(HoldingEntry(
                    issuer_name=issuer,
                    cusip=cusip,
                    title_of_class=title,
                    value_thousands=value,
                    shares=shares,
                    share_type=share_type,
                    investment_discretion=discretion,
                    put_call=put_call,
                    filing_date=filing_date,
                    report_period=report_period,
                ))

        logger.info(f"Parsed {len(holdings)} holdings from 13F XML")
        return holdings

    def get_holdings(self, cik: str, accession_number: str,
                     filing_date: str = "", report_period: str = "") -> List[HoldingEntry]:
        """
        Fetch and parse all holdings from a specific 13F filing.

        Args:
            cik: The fund's SEC CIK number
            accession_number: The filing accession number (e.g. "0001037389-24-000001")
            filing_date: Filing date string for metadata
            report_period: Report period string for metadata

        Returns:
            List of HoldingEntry objects sorted by value descending
        """
        accession_nodash = accession_number.replace("-", "")

        # Find the infotable filename
        filename = self._find_infotable_filename(cik, accession_nodash)
        if not filename:
            logger.warning(f"Could not find infotable XML for {cik}/{accession_number}")
            return []

        # Fetch the XML
        xml_text = self._fetch_xml_text(cik, accession_nodash, filename)
        if not xml_text:
            return []

        # Parse holdings
        holdings = self._parse_infotable_xml(xml_text, filing_date, report_period)

        # Sort by value descending
        holdings.sort(key=lambda h: h.value_thousands, reverse=True)
        return holdings

    def get_fund_portfolio(self, cik: str, fund_name: str = "",
                           num_quarters: int = 2) -> List[FilingMetadata]:
        """
        Fetch the complete portfolio history for a fund.

        Retrieves the most recent N quarters of 13F filings and
        returns them as FilingMetadata objects with full holdings.

        Args:
            cik: The fund's SEC CIK number
            fund_name: Human-readable name (for display)
            num_quarters: Number of quarters to fetch (default 2 = current + prior)

        Returns:
            List of FilingMetadata objects, most recent first
        """
        filings_meta = self.get_13f_filing_list(cik, num_quarters)

        if not filings_meta:
            logger.warning(f"No 13F filings found for CIK {cik}")
            return []

        if not fund_name and filings_meta:
            fund_name = filings_meta[0].get("fund_name", "Unknown")

        results = []
        for meta in filings_meta:
            logger.info(f"Fetching holdings for {fund_name} - {meta['filing_date']}")
            holdings = self.get_holdings(
                cik=cik,
                accession_number=meta["accession_number"],
                filing_date=meta["filing_date"],
                report_period=meta["report_date"],
            )

            total_value = sum(h.value_thousands for h in holdings)

            filing = FilingMetadata(
                cik=cik,
                fund_name=fund_name,
                accession_number=meta["accession_number"],
                filing_date=meta["filing_date"],
                report_period=meta["report_date"],
                form_type=meta["form_type"],
                total_value_thousands=total_value,
                total_holdings=len(holdings),
                holdings=holdings,
            )
            results.append(filing)

        return results

    def search_company(self, name: str) -> List[Dict]:
        """
        Search EDGAR for a company by name to find its CIK.
        Returns list of matching entities with CIK and name.
        """
        url = f"{EDGAR_SEARCH_URL}?q=%22{requests.utils.quote(name)}%22&forms=13F-HR"
        try:
            resp = self._get(url)
            data = resp.json()
            hits = data.get("hits", {}).get("hits", [])
            results = []
            seen_ciks = set()
            for hit in hits[:10]:
                source = hit.get("_source", {})
                entity_id = source.get("entity_id", "")
                entity_name = source.get("display_names", [])
                if entity_id and entity_id not in seen_ciks:
                    seen_ciks.add(entity_id)
                    results.append({
                        "cik": entity_id,
                        "name": entity_name[0] if entity_name else source.get("file_date", ""),
                    })
            return results
        except Exception as e:
            logger.error(f"EDGAR search failed: {e}")
            return []
