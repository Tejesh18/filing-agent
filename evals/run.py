"""Runs the agent on every case in evals/cases.jsonl and scores it.

    uv run python evals/run.py            # all cases
    uv run python evals/run.py AAPL MSFT  # only cases whose id starts with these

Scores per case:
  correct    numbers within tolerance of the SEC XBRL ground truth (citation cases: quotes a sec.gov filing)
  cited      the answer cites an accession number or a sec.gov URL
  tools/tok  how many tool calls and tokens it took (cost and efficiency)
Results go to evals/results/<timestamp>.jsonl and a summary table is printed, so versions can be compared.
"""
import datetime as dt
import json
import re
import sys
import time
from pathlib import Path

from filing_agent import load_env
from filing_agent.graph import ask, build

HERE = Path(__file__).parent
NUM = re.compile(r"-?\$?\s?(\d[\d,]*(?:\.\d+)?)\s*(trillion|billion|million|thousand|%|percent)?", re.I)
SCALE = {"trillion": 1e12, "billion": 1e9, "million": 1e6, "thousand": 1e3}


def numbers(text: str) -> list[float]:
    out = []
    for m in NUM.finditer(text):
        v = float(m.group(1).replace(",", ""))
        unit = (m.group(2) or "").lower()
        out.append(v * SCALE.get(unit, 1))
    return out


JSON_BLOB = re.compile(r"\{[^{}]*\}")
REAL_LINK = re.compile(r"https://www\.sec\.gov/Archives/edgar/data/\d+/\d{18}/")


def score(case: dict, answer: str, quotes: list | None = None) -> bool:
    """Strict: pasted tool output doesn't count as an answer, and only real EDGAR archive links count as citations.
    event cases (8-K questions): cite that exact filing, state every required fact, and every quote must be verified
    word for word against the filing."""
    answer = JSON_BLOB.sub(" ", answer)
    if case["kind"] == "event":
        low = answer.lower()
        return (case["accession"].replace("-", "") in answer.replace("-", "")
                and all(any(t.lower() in low for t in group) for group in case["must"])
                and bool(quotes) and all(q["verified"] for q in quotes))
    if case["kind"] == "citation":
        return bool(REAL_LINK.search(answer)) and ('"' in answer or "“" in answer)
    exp, tol = case["expected"], case["tolerance"]
    if case["kind"] == "percent":
        return any(abs(v - exp) <= tol for v in numbers(answer))
    return any(abs(v - exp) <= abs(exp) * tol for v in numbers(answer))


def main() -> None:
    load_env()
    prefixes = sys.argv[1:]
    cases = [json.loads(l) for l in (HERE / "cases.jsonl").read_text().splitlines() if l.strip()]
    cases = [c for c in cases if not prefixes or any(c["id"].startswith(p) for p in prefixes)]
    graph = build()
    rows = []
    for c in cases:
        t0 = time.time()
        try:
            r = ask(c["question"], graph)
            ans, calls, tok, quotes = r["answer"], r["tool_calls"], r["tokens"], r.get("quotes", [])
        except Exception as e:  # noqa: BLE001 - one failure never stops the run
            ans, calls, tok, quotes = f"ERROR: {e.__class__.__name__}: {e}", [], 0, []
        row = {"id": c["id"], "kind": c["kind"], "correct": score(c, ans, quotes), "quotes": quotes,
               "cited": bool(REAL_LINK.search(ans)), "tool_calls": len(calls),
               "tokens": tok, "seconds": round(time.time() - t0, 1), "answer": ans}
        rows.append(row)
        print(f"{'✅' if row['correct'] else '❌'} {c['id']:<14} tools={row['tool_calls']:<2} {row['seconds']:>5}s  {ans[:90]!r}",
              flush=True)
    out = HERE / "results" / f"{dt.datetime.now():%Y%m%d-%H%M%S}.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    n = len(rows) or 1
    print(f"\naccuracy {sum(r['correct'] for r in rows)}/{len(rows)} ({100 * sum(r['correct'] for r in rows) / n:.0f}%) · "
          f"cited {100 * sum(r['cited'] for r in rows) / n:.0f}% · "
          f"avg tools {sum(r['tool_calls'] for r in rows) / n:.1f} · avg tokens {sum(r['tokens'] for r in rows) / n:.0f} · "
          f"avg {sum(r['seconds'] for r in rows) / n:.1f}s  -> {out}")


if __name__ == "__main__":
    main()
