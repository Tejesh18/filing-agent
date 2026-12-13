"""The tools the agent can call. Each returns JSON text the model can read, and never raises:
a failed call comes back as {"error": ...} so the agent can recover (retry, try another concept, or say it can't tell).
"""
from __future__ import annotations

import ast
import json
import operator

from langchain_core.tools import tool

from . import sec

# Common names -> the us-gaap concepts companies actually report (they vary by company).
CONCEPTS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "net income": ["NetIncomeLoss"],
    "operating income": ["OperatingIncomeLoss"],
    "total assets": ["Assets"],
    "total liabilities": ["Liabilities"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "r&d": ["ResearchAndDevelopmentExpense"],
    "eps": ["EarningsPerShareDiluted"],
    "long-term debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "shareholders equity": ["StockholdersEquity"],
}


def _ok(obj) -> str:
    return json.dumps(obj, default=str)


@tool
def find_company(name_or_ticker: str) -> str:
    """Look up a public company's SEC CIK number by ticker (e.g. 'AAPL') or name (e.g. 'Apple')."""
    try:
        hit = sec.cik_for(name_or_ticker)
    except Exception as e:  # noqa: BLE001
        return _ok({"error": f"lookup failed: {e.__class__.__name__}"})
    return _ok({"cik": hit[0], "name": hit[1]} if hit else {"error": f"no SEC registrant matches '{name_or_ticker}'"})


@tool
def get_financial_metric(cik: str, metric: str, fiscal_year: int) -> str:
    """One annual number from a company's 10-K XBRL data.
    metric: one of revenue, net income, operating income, total assets, total liabilities, cash, r&d, eps,
    long-term debt, shareholders equity. Returns value, unit, period end and the source filing's accession number."""
    concepts = CONCEPTS.get(metric.lower().strip())
    if not concepts:
        return _ok({"error": f"unknown metric '{metric}'", "known": sorted(CONCEPTS)})
    for concept in concepts:  # companies report the same idea under different tags: try each
        try:
            v = sec.annual_value(cik, concept, int(fiscal_year))
        except Exception as e:  # noqa: BLE001
            return _ok({"error": f"SEC request failed: {e.__class__.__name__}"})
        if v:
            return _ok(v)
    return _ok({"error": f"no annual {metric} reported for fiscal {fiscal_year}", "tried": concepts})


@tool
def list_filings(cik: str, form: str = "10-K", limit: int = 3) -> str:
    """The company's most recent filings of one type (10-K, 10-Q, 8-K), newest first, with document URLs."""
    try:
        return _ok(sec.filings(cik, form, int(limit)))
    except Exception as e:  # noqa: BLE001
        return _ok({"error": f"SEC request failed: {e.__class__.__name__}"})


@tool
def search_filing(url: str, query: str) -> str:
    """Search the text of one filing (a URL from list_filings) and return the 3 most relevant passages.
    Use it for qualitative questions: risk factors, segments, strategy, legal proceedings."""
    if not url.startswith("https://www.sec.gov/"):
        return _ok({"error": "only sec.gov filing URLs are allowed"})  # the agent can't be steered to fetch arbitrary sites
    try:
        passages = sec.search_text(sec.filing_text(url), query)
    except Exception as e:  # noqa: BLE001
        return _ok({"error": f"could not read the filing: {e.__class__.__name__}"})
    return _ok({"url": url, "passages": passages} if passages else {"error": "no passage matches that query"})


def _metric(cik: str, metric: str, year: int):
    for concept in CONCEPTS.get(metric.lower().strip(), []):
        v = sec.annual_value(cik, concept, int(year))
        if v:
            return v
    return None


@tool
def financial_ratio(cik: str, kind: str, fiscal_year: int, metric: str = "net income") -> str:
    """Compute a ratio exactly from XBRL data, so you never do this math yourself.
    kind="margin": metric / revenue for fiscal_year (metric: net income or operating income), as a percent.
    kind="growth": percent change of metric (e.g. revenue) from fiscal_year-1 to fiscal_year.
    Returns the result plus both inputs with their source filings."""
    kind = kind.lower().strip()
    try:
        if kind == "margin":
            num, den = _metric(cik, metric, fiscal_year), _metric(cik, "revenue", fiscal_year)
            if not (num and den):
                return _ok({"error": f"missing {metric if not num else 'revenue'} for fiscal {fiscal_year}"})
            pct = num["value"] / den["value"] * 100
            return _ok({"kind": "margin", "metric": metric, "fiscal_year": fiscal_year, "percent": round(pct, 2),
                        "numerator": num, "denominator": den})
        if kind == "growth":
            new, old = _metric(cik, metric, fiscal_year), _metric(cik, metric, int(fiscal_year) - 1)
            if not (new and old):
                return _ok({"error": f"missing {metric} for fiscal {fiscal_year if not new else int(fiscal_year) - 1}"})
            pct = (new["value"] - old["value"]) / old["value"] * 100
            return _ok({"kind": "growth", "metric": metric, "from": int(fiscal_year) - 1, "to": fiscal_year,
                        "percent": round(pct, 2), "current": new, "previous": old})
    except Exception as e:  # noqa: BLE001
        return _ok({"error": f"SEC request failed: {e.__class__.__name__}"})
    return _ok({"error": "kind must be 'margin' or 'growth'"})


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only numbers and + - * / ** are allowed")


@tool
def calculator(expression: str) -> str:
    """Exact arithmetic for ratios and growth rates, e.g. '(391035 - 383285) / 383285 * 100'.
    Always use this instead of doing math in your head."""
    try:
        return _ok({"result": _eval(ast.parse(expression, mode="eval"))})  # safe: no eval() of arbitrary code
    except Exception as e:  # noqa: BLE001
        return _ok({"error": f"bad expression: {e}"})


TOOLS = [find_company, get_financial_metric, financial_ratio, list_filings, search_filing, calculator]
