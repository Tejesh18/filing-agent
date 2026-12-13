"""Thin client for SEC EDGAR's free JSON APIs (no key needed).

    company_tickers.json      ticker / name -> CIK
    submissions/CIK*.json      a company's filings (10-K, 10-Q, 8-K ...)
    xbrl/companyconcept/...    one reported number (e.g. Revenues) across every filing

SEC asks automated clients to send a descriptive User-Agent and stay under 10 requests a second.
Responses are cached on disk so the agent (and the evals) don't refetch the same data.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import httpx

CACHE = Path(os.environ.get("FILING_AGENT_CACHE", Path(__file__).resolve().parents[2] / "data" / "cache"))
UA = os.environ.get("SEC_USER_AGENT", "filing-agent/0.1 personal research project")
_last = [0.0]


def _get(url: str, as_json: bool = True):
    """GET with a disk cache, a polite pace and retries on 429/5xx."""
    CACHE.mkdir(parents=True, exist_ok=True)
    key = CACHE / (hashlib.sha1(url.encode()).hexdigest() + (".json" if as_json else ".html"))
    if key.exists():
        text = key.read_text()
        return json.loads(text) if as_json else text
    for attempt in range(4):
        wait = 0.15 - (time.time() - _last[0])  # stay well under SEC's 10 requests/second
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        r = httpx.get(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip, deflate"}, timeout=30,
                      follow_redirects=True)
        if r.status_code == 200:
            key.write_text(r.text)
            return r.json() if as_json else r.text
        if r.status_code in (429, 500, 502, 503):
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
    raise RuntimeError(f"SEC kept refusing {url}")


def cik_for(query: str) -> tuple[str, str] | None:
    """(10-digit CIK, company name) for a ticker or company name; None if nothing matches."""
    data = _get("https://www.sec.gov/files/company_tickers.json")
    q = query.strip().lower()
    rows = list(data.values())
    for row in rows:  # exact ticker first
        if row["ticker"].lower() == q:
            return f"{row['cik_str']:010d}", row["title"]
    for row in rows:  # then name prefix
        if row["title"].lower().startswith(q):
            return f"{row['cik_str']:010d}", row["title"]
    for row in rows:  # then name contains
        if q in row["title"].lower():
            return f"{row['cik_str']:010d}", row["title"]
    return None


def filings(cik: str, form: str = "10-K", limit: int = 5) -> list[dict]:
    """Most recent filings of one form type, newest first, with a link to the main document."""
    sub = _get(f"https://data.sec.gov/submissions/CIK{cik}.json")
    recent = sub["filings"]["recent"]
    out = []
    for i, f in enumerate(recent["form"]):
        if f != form:
            continue
        acc = recent["accessionNumber"][i]
        doc = recent["primaryDocument"][i]
        out.append({"form": f, "filed": recent["filingDate"][i], "period": recent["reportDate"][i], "accession": acc,
                    "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{doc}"})
        if len(out) >= limit:
            break
    return out


def annual_value(cik: str, concept: str, fiscal_year: int) -> dict | None:
    """One annual (10-K, full fiscal year) value of a us-gaap concept, with the filing it came from."""
    try:
        data = _get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/us-gaap/{concept}.json")
    except httpx.HTTPStatusError:
        return None
    best = None
    for unit, facts in data.get("units", {}).items():
        for f in facts:
            if f.get("form") != "10-K" or f.get("fp") != "FY" or f.get("fy") is None:
                continue
            # the full-year value for fiscal_year: its period ends in that fiscal year and spans ~a year
            if f.get("start") and f.get("end"):
                days = (time.mktime(time.strptime(f["end"], "%Y-%m-%d")) -
                        time.mktime(time.strptime(f["start"], "%Y-%m-%d"))) / 86400
                if not 350 <= days <= 380:
                    continue
            if int(f["end"][:4]) != fiscal_year and not (f["end"][5:7] in ("01", "02", "03") and int(f["end"][:4]) == fiscal_year + 1):
                continue
            cand = {"concept": concept, "value": f["val"], "unit": unit, "period_end": f["end"], "accession": f["accn"],
                    "filed": f["filed"], "form": f["form"],
                    # the filing's real index page: cite this, never a constructed link
                    "source_url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{f['accn'].replace('-', '')}/",
                    "display": _display(f["val"], unit)}
            if best is None or cand["filed"] > best["filed"]:  # latest restatement wins
                best = cand
    return best


def _display(value: float, unit: str) -> str:
    """Human-readable value, so the model never has to scale units itself ($6,197,000,000 -> $6.20 billion)."""
    if unit != "USD":
        return f"{value} {unit}"
    a = abs(value)
    if a >= 1e9:
        return f"${value / 1e9:,.2f} billion"
    if a >= 1e6:
        return f"${value / 1e6:,.2f} million"
    return f"${value:,.2f}"


def filing_text(url: str) -> str:
    """Plain text of a filing document (HTML stripped)."""
    html = _get(url, as_json=False)
    html = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
    html = re.sub(r"(?is)<ix:header>.*?</ix:header>", " ", html)  # inline-XBRL metadata: tags, not prose
    html = re.sub(r"(?is)<div[^>]*display:\s*none[^>]*>.*?</div>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    import html as _html
    text = _html.unescape(text).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text)


def search_text(text: str, query: str, k: int = 3, window: int = 700) -> list[str]:
    """The k passages that share the most words with the query (a small BM25-free keyword ranker)."""
    words = [w for w in re.findall(r"[a-z]{3,}", query.lower()) if w not in {"the", "and", "for", "what", "how", "does"}]
    if not words:
        return []
    chunks = [text[i:i + window] for i in range(0, len(text), window // 2)]
    scored = sorted(((sum(c.lower().count(w) for w in words), i, c) for i, c in enumerate(chunks)), reverse=True)
    return [c for s, _, c in scored[:k] if s > 0]
