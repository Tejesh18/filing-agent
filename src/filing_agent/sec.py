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
_last = [0.0]


class SecBlocked(RuntimeError):
    """SEC refused the request: it requires a User-Agent with your name and a contact email."""


def _ua() -> str:
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in ua:
        raise SecBlocked('SEC requires a contact in the User-Agent. Set SEC_USER_AGENT="Your Name you@example.com" '
                         "(in .env or your shell).")
    return ua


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
        r = httpx.get(url, headers={"User-Agent": _ua(), "Accept-Encoding": "gzip, deflate"}, timeout=30,
                      follow_redirects=True)
        if "Undeclared Automated Tool" in r.text[:2000]:  # SEC's block page comes back as 200 or 403
            raise SecBlocked("SEC blocked the request as an undeclared automated tool. Set SEC_USER_AGENT to your "
                             'name and a real contact email, e.g. "Jane Doe jane@example.com".')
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


# 8-K item numbers -> what they mean (Form 8-K General Instructions)
ITEMS = {
    "1.01": "Entry into a Material Definitive Agreement", "1.02": "Termination of a Material Definitive Agreement",
    "1.03": "Bankruptcy or Receivership", "1.05": "Material Cybersecurity Incidents",
    "2.01": "Completion of Acquisition or Disposition of Assets", "2.02": "Results of Operations and Financial Condition",
    "2.03": "Creation of a Direct Financial Obligation", "2.05": "Costs Associated with Exit or Disposal Activities",
    "2.06": "Material Impairments", "3.01": "Notice of Delisting or Failure to Satisfy a Listing Rule",
    "3.02": "Unregistered Sales of Equity Securities", "4.01": "Changes in Registrant's Certifying Accountant",
    "4.02": "Non-Reliance on Previously Issued Financial Statements", "5.01": "Changes in Control of Registrant",
    "5.02": "Departure or Appointment of Directors or Officers", "5.03": "Amendments to Articles or Bylaws",
    "5.07": "Submission of Matters to a Vote of Security Holders", "7.01": "Regulation FD Disclosure",
    "8.01": "Other Events", "9.01": "Financial Statements and Exhibits",
}


def _items(raw: str) -> list[str]:
    return [f"{i} {ITEMS.get(i, '')}".strip() for i in (raw or "").split(",") if i]


def filings(cik: str, form: str = "10-K", limit: int = 5, item: str = "") -> list[dict]:
    """Most recent filings of one form type, newest first, with a link to the main document.
    For 8-Ks each filing lists its items (e.g. "1.05 Material Cybersecurity Incidents"); item= keeps only those."""
    sub = _get(f"https://data.sec.gov/submissions/CIK{cik}.json")
    recent = sub["filings"]["recent"]
    out = []
    for i, f in enumerate(recent["form"]):
        if f != form:
            continue
        raw = (recent.get("items") or [""] * len(recent["form"]))[i]
        if item and item not in raw.split(","):
            continue
        acc = recent["accessionNumber"][i]
        doc = recent["primaryDocument"][i]
        row = {"form": f, "filed": recent["filingDate"][i], "period": recent["reportDate"][i], "accession": acc,
               "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{doc}"}
        if raw:
            row["items"] = _items(raw)
        out.append(row)
        if len(out) >= limit:
            break
    return out


def search_all(query: str, forms: str = "8-K", start: str = "", end: str = "", item: str = "") -> list[dict]:
    """EDGAR full-text search across every company (filings since 2001). Dates are YYYY-MM-DD.
    item= keeps only filings that report that 8-K item (e.g. "1.05"). Amendments and exhibits are left out."""
    from urllib.parse import urlencode
    params = {"q": f'"{query}"' if " " in query and not query.startswith('"') else query, "forms": forms}
    if start or end:
        params.update(dateRange="custom", startdt=start or "2001-01-01", enddt=end or time.strftime("%Y-%m-%d"))
    out, seen = [], set()
    for page in range(0, 1000, 100):
        try:
            data = _get("https://efts.sec.gov/LATEST/search-index?" + urlencode({**params, "from": page}))
        except RuntimeError:
            if not page:
                raise
            break  # SEC's search stops serving deep pages of very broad queries: keep what we have
        hits = data.get("hits", {}).get("hits", [])
        for h in hits:
            src = h["_source"]
            acc, _, doc = h["_id"].partition(":")
            if src.get("form") != forms.split(",")[0] or acc in seen:
                continue  # 8-K/A amendments and duplicate exhibits of the same filing
            if item and item not in (src.get("items") or []):
                continue
            seen.add(acc)
            cik = int(src["ciks"][0])
            out.append({"company": re.sub(r"\s+\(CIK.*", "", src["display_names"][0]).strip(), "cik": f"{cik:010d}",
                        "filed": src["file_date"], "accession": acc, "items": _items(",".join(src.get("items") or [])),
                        "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"})
        if len(hits) < 100:
            break
    return sorted(out, key=lambda r: r["filed"], reverse=True)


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
