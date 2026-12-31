"""Score the wire's write-ups against filings whose right answer we checked by hand.

    uv run python evals/wire_eval.py

For each case: is the category right, does the headline name the real event (headline_any), does it avoid words
the filing doesn't support (headline_none), how many facts survived the quote check, and how many model quotes
were dropped. Cases are looked up by company name in the last few days of EDGAR's feed (or by accession).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from filing_agent import load_env, wire

CASES = Path(__file__).with_name("wire_cases.json")


def main() -> int:
    load_env()
    cases = json.loads(CASES.read_text())
    feed = wire.feed(8)
    llm = wire.model()
    rows, passed = [], 0
    for c in cases:
        f = next((x for x in feed if x["accession"] == c["accession"] or x["company"].lower() == c["company"].lower()), None)
        if not f:
            print(f"?  {c['company']}: not in the feed window, skipped")
            continue
        it = wire.make_item(wire.ensure_items(f), llm)
        h = (it or {}).get("headline", "")
        low = h.lower()
        checks = {"category": bool(it) and it["category"] == c["category"],
                  "names the event": any(w.lower() in low for w in c["headline_any"]),
                  "no overclaim": not any(w.lower() in low for w in c["headline_none"]),
                  "2+ facts": bool(it) and len(it["facts"]) >= 2}
        ok = all(checks.values())
        passed += ok
        a = (it or {}).get("audit", {})
        rows.append({"company": c["company"], "headline": h, **checks, "quotes": a.get("quotes"), "dropped": a.get("dropped")})
        print(f"{'✓' if ok else '✗'}  {c['company'][:28]:<28} {h[:70]:<70} " +
              " ".join(k for k, v in checks.items() if not v))
    print(f"\n{passed}/{len(rows)} cases pass")
    Path(__file__).with_name("wire_results.json").write_text(json.dumps(rows, indent=1))
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
