"""Every material cybersecurity incident disclosed on Form 8-K (Item 1.05), read by the agent's model.

Since 18 Dec 2023, SEC rules require a company to file an 8-K under Item 1.05 within four business days of deciding
a cyber incident is material. This finds every such filing with EDGAR full-text search, has the model read the
Item 1.05 section, and keeps a fact only if the model's supporting quote is found word for word in the filing.

    uv run python -m filing_agent.cyber              # build data/cyber_8k.json and docs/index.html
    uv run python -m filing_agent.cyber --limit 5    # try it on the newest five
    uv run python -m filing_agent.cyber --redate     # recount filing delays without re-reading
"""
from __future__ import annotations

import datetime as dt
import html
import json
import re
import sys
from pathlib import Path

from . import load_env, sec

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "data" / "cyber_8k.json"
OUT_HTML = ROOT / "docs" / "cyber" / "index.html"
RULE_START = "2023-12-18"

PROMPT = """Below is the Item 1.05 section of a company's Form 8-K about a cybersecurity incident.
Return ONLY a JSON object with these keys. For every key give {"value": ..., "quote": "..."} where quote is copied
character for character from the text (one sentence or less) and supports the value. If the text does not say,
use {"value": "not stated", "quote": ""}. Never guess.

- "incident_date": when the incident happened or began, as written (e.g. "December 24, 2026")
- "discovered_date": when the company detected or discovered it, as written
- "what_happened": one plain sentence in your own words: what the attacker did or took
- "data_taken": "yes" if the company says data was accessed or taken, "no" if it says none was, else "not stated"
- "customer_data": "yes" / "no" / "not stated": customer, user or patient data affected
- "ransomware": "yes" if ransomware or encryption of systems is mentioned, else "not stated"
- "operations_disrupted": "yes" / "no" / "not stated"
- "law_enforcement": "yes" if law enforcement was notified or is involved, else "not stated"

TEXT:
"""

MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                       "september", "october", "november", "december"], 1)}


def item_section(text: str) -> str:
    """The Item 1.05 part of an 8-K, up to the next item or the signature block."""
    i = text.find("Item 1.05")
    if i < 0:
        i = text.lower().find("cybersecurity incident")
        if i < 0:
            return text[:6000]
    rest = text[i + 9:]
    m = re.search(r"Item \d\.\d\d|SIGNATURES?\b", rest)
    return text[i:i + 9 + (m.start() if m else 6000)][:8000]


def _norm(s: str) -> str:
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s.replace("\u2013", "-").replace("\u2014", "-")).strip().lower()


def parse_date(s: str, filed: str) -> dt.date | None:
    """A date written in prose ("December 24, 2026", "on or about March 3") -> date; year defaults to the filing's."""
    m = re.search(r"(january|february|march|april|may|june|july|august|september|october|november|december)"
                  r"\s+(\d{1,2})(?!\d)(?:st|nd|rd|th)?(?:,?\s*(\d{4}))?", s.lower())
    if not m:
        return None
    year = int(m.group(3) or filed[:4])
    try:
        d = dt.date(year, MONTHS[m.group(1)], int(m.group(2)))
    except ValueError:
        return None
    f = dt.date.fromisoformat(filed)
    return d.replace(year=year - 1) if d > f and not m.group(3) else d


def business_days(a: dt.date, b: dt.date) -> int:
    """Weekdays after a, up to and including b (federal holidays are not removed)."""
    n, d = 0, a
    while d < b:
        d += dt.timedelta(days=1)
        n += d.weekday() < 5
    return n


def extract(section: str, llm) -> dict:
    from langchain_core.messages import HumanMessage
    reply = llm.invoke([HumanMessage(PROMPT + section)]).content
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        raw = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        raw = {}
    text, facts = _norm(section), {}
    for key in ("incident_date", "discovered_date", "what_happened", "data_taken", "customer_data", "ransomware",
                "operations_disrupted", "law_enforcement"):
        v = raw.get(key) if isinstance(raw.get(key), dict) else {}
        value, quote = str(v.get("value", "not stated")).strip(), str(v.get("quote", "")).strip()
        ok = len(quote) >= 8 and _norm(quote) in text
        facts[key] = {"value": value if ok else "not stated", "quote": quote if ok else ""}
    if facts["ransomware"]["value"] == "not stated" and "ransomware" in text:  # cheap cross-check the model missed
        s = next(x for x in re.split(r"(?<=[.;])\s+", section) if "ransomware" in x.lower())
        facts["ransomware"] = {"value": "yes", "quote": s.strip()[:300]}
    return facts


_FOUND = re.compile(r"\b(detected|discovered|identified|learned|became aware|was notified|were notified|was alerted)\b", re.I)
_ON_DATE = re.compile(r"\b(?:On|on|In|in)\s+((?:January|February|March|April|May|June|July|August|September|October|"
                      r"November|December)\s+\d{1,2}(?:st|nd|rd|th)?,?\s*\d{4})")


def discovery_fallback(section: str) -> dict | None:
    """The first sentence that dates when the company found the incident ("On January 12, 2024, Microsoft detected").

    Only sentences where the date and a discovery verb appear together count; "determined ... material" is the
    materiality decision, not discovery, so it is not a discovery verb. The quote is the sentence itself."""
    for sent in re.split(r"(?<=[.;])\s+", section):
        m = _ON_DATE.search(sent)
        if m and _FOUND.search(sent[m.end():m.end() + 160]):
            return {"value": m.group(1), "quote": sent.strip()[:300]}
    return None


_FOLLOW_UP = re.compile(r"as (?:previously|initially) (?:reported|disclosed|announced)|"
                        r"previously (?:reported|disclosed) (?:in|on) (?:a|its|the) (?:current report|form 8-k)", re.I)


def is_follow_up(section: str) -> bool:
    """An update to an incident the company already reported (its delay would measure the update, not the report)."""
    return bool(_FOLLOW_UP.search(section[:600]))


def dates_for(facts: dict, section: str, filed: str) -> tuple[dt.date | None, str]:
    """The start date the filing delay is counted from, and what it is: the discovery date, else the incident date.

    An incident date is when the attack began, which can be months before discovery (Microsoft: "late November
    2023", detected January 12), so delays counted from it are labeled and kept out of the median."""
    if section and is_follow_up(section):
        return None, "follow-up"
    if facts["discovered_date"]["value"] == "not stated":
        fb = discovery_fallback(section)
        if fb:
            facts["discovered_date"] = fb
    d = parse_date(facts["discovered_date"]["value"], filed)
    if d:
        return d, "discovered"
    d = parse_date(facts["incident_date"]["value"], filed)
    return (d, "incident") if d else (None, "")


def find_filings(start: str = RULE_START, end: str = "") -> list[dict]:
    rows = {}
    for q in ("Material Cybersecurity Incidents", "Item 1.05", "cybersecurity incident", "ransomware", "threat actor"):
        for r in sec.search_all(q, "8-K", start, end, item="1.05"):
            rows.setdefault(r["accession"], r)
    return sorted(rows.values(), key=lambda r: r["filed"], reverse=True)


def build(limit: int | None = None) -> list[dict]:
    from .graph import make_model
    old = {r["accession"]: r for r in json.loads(OUT_JSON.read_text())} if OUT_JSON.exists() else {}
    llm, out = None, []
    filings = find_filings()
    for n, f in enumerate(filings[:limit] if limit else filings, 1):
        if f["accession"] in old:  # already read: filings don't change
            out.append(old[f["accession"]])
            continue
        llm = llm or make_model()
        try:
            section = item_section(sec.filing_text(f["url"]))
            facts = extract(section, llm)
        except Exception as e:  # noqa: BLE001 - one bad filing never stops the run
            print(f"  skip {f['company']}: {e.__class__.__name__}: {e}", file=sys.stderr)
            continue
        start, basis = dates_for(facts, section, f["filed"])
        row = with_delay({**f, "facts": facts}, start, basis)
        out.append(row)
        print(f"{n:>3}/{len(filings)} {f['filed']} {f['company'][:40]:<40} "
              f"{row['business_days_to_file'] if start else '?':>4} bd  {facts['what_happened']['value'][:60]}", flush=True)
        OUT_JSON.parent.mkdir(exist_ok=True)
        OUT_JSON.write_text(json.dumps(sorted(out, key=lambda r: r["filed"], reverse=True), indent=1))
    out.sort(key=lambda r: r["filed"], reverse=True)
    OUT_JSON.write_text(json.dumps(out, indent=1))
    return out


def with_delay(row: dict, start: dt.date | None, basis: str) -> dict:
    filed = dt.date.fromisoformat(row["filed"])
    row.update({"delay_from": basis or None,
                "days_to_file": (filed - start).days if start else None,
                "business_days_to_file": business_days(start, filed) if start else None})
    return row


def redate() -> list[dict]:
    """Recount delays for rows already read (no model call): applies the discovery fallback and the labels."""
    rows = json.loads(OUT_JSON.read_text())
    for r in rows:
        section = item_section(sec.filing_text(r["url"]))
        start, basis = dates_for(r["facts"], section, r["filed"])
        with_delay(r, start, basis)
    OUT_JSON.write_text(json.dumps(rows, indent=1))
    return rows


def summary(rows: list[dict]) -> dict:
    bd = sorted(r["business_days_to_file"] for r in rows
                if r.get("business_days_to_file") is not None and r.get("delay_from") == "discovered")
    count = lambda k, v: sum(r["facts"][k]["value"].lower() == v for r in rows)  # noqa: E731
    return {"filings": len(rows), "with_dates": len(bd), "median_business_days": bd[len(bd) // 2] if bd else None,
            "ransomware": count("ransomware", "yes"), "customer_data_yes": count("customer_data", "yes"),
            "customer_data_no": count("customer_data", "no"), "disrupted": count("operations_disrupted", "yes")}


def page(rows: list[dict]) -> str:
    """A plain, readable HTML table: every cell that states a fact links its exact quote."""
    s, e = summary(rows), html.escape

    def cell(f: dict) -> str:
        v = e(f["value"])
        return f'<span title="{e(f["quote"])}">{v}</span>' if f["quote"] else f'<span class="ns">{v}</span>'

    def delay(r: dict) -> str:
        n = r.get("business_days_to_file")
        if r.get("delay_from") == "follow-up":
            return '<span class="ns">update to an earlier 8-K</span>'
        if n is None:
            return '<span class="ns">–</span>'
        q = e(r["facts"]["discovered_date" if r.get("delay_from") == "discovered" else "incident_date"]["quote"])
        tag = "" if r.get("delay_from") == "discovered" else ' <span class="ns">(from attack start)</span>'
        return f'<span title="{q}">{n}</span>{tag}'

    trs = "\n".join(
        f"<tr><td>{r['filed']}</td><td><a href=\"{e(r['url'])}\">{e(r['company'])}</a></td>"
        f"<td>{delay(r)}</td>"
        f"<td>{cell(r['facts']['what_happened'])}</td><td>{cell(r['facts']['ransomware'])}</td>"
        f"<td>{cell(r['facts']['customer_data'])}</td><td>{cell(r['facts']['operations_disrupted'])}</td></tr>"
        for r in rows)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Material cybersecurity incidents filed with the SEC (Form 8-K, Item 1.05)</title>
<style>
body{{font:15px/1.5 -apple-system,system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#222}}
table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{border-bottom:1px solid #ddd;padding:6px 8px;
text-align:left;vertical-align:top}} th{{background:#f6f6f6}} span[title]{{border-bottom:1px dotted #888;cursor:help}}
.ns{{color:#999}} code{{background:#f3f3f3;padding:1px 4px}}
</style></head><body>
<h1>Material cybersecurity incidents filed with the SEC</h1>
<p>Since 18 December 2023, a public company that decides a cyber incident is material must file a Form 8-K under
Item 1.05 within four business days. This page lists every one EDGAR full-text search finds
({s['filings']} filings, newest first). Each was read by
<a href="https://github.com/Tejesh18/filing-agent">filing-agent</a>, running Qwen3-8B locally. A fact is kept only
if the model's supporting quote appears word for word in the filing; hover a value to see the quote. Grey means
the filing doesn't say.</p>
<p>Of the {s['with_dates']} filings that say when the company discovered the incident, the median time from
discovery to filing was <b>{s['median_business_days']} business days</b>. {s['ransomware']} mention ransomware;
{s['customer_data_yes']} say customer or user data was affected and {s['customer_data_no']} say it was not.
{s['disrupted']} report disrupted operations.</p>
<p>Business days count weekdays from the discovery date to the filing date, without removing holidays. Where a
filing gives only the date the attack began, the count is marked "from attack start" and left out of the median. Amendments
(8-K/A) are not included. Updated {dt.date.today():%d %B %Y}. Data: <a href="cyber_8k.json">cyber_8k.json</a>.</p>
<table><tr><th>Filed</th><th>Company</th><th>Business days to file</th><th>What happened</th><th>Ransomware</th>
<th>Customer data</th><th>Operations disrupted</th></tr>
{trs}
</table></body></html>
"""


def main() -> None:
    load_env()
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    rows = redate() if "--redate" in sys.argv else build(limit)
    # docs/index.html is the site itself (static); it reads docs/cyber_8k.json, so only the data is refreshed
    OUT_HTML.parent.mkdir(exist_ok=True)
    (OUT_HTML.parent / "cyber_8k.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(summary(rows)))


if __name__ == "__main__":
    main()
