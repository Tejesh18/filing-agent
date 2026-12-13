"""Builds evals/cases.jsonl: questions with answers taken straight from SEC XBRL data (the ground truth).

    uv run python evals/build_truth.py
"""
import json
from pathlib import Path

from filing_agent import sec

COMPANIES = [("AAPL", "Apple"), ("MSFT", "Microsoft"), ("NVDA", "NVIDIA"), ("JPM", "JPMorgan Chase"), ("CRM", "Salesforce")]
YEAR = 2025
CONCEPT = {"revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
           "net income": ["NetIncomeLoss"]}


def value(cik, metric, year):
    for c in CONCEPT[metric]:
        v = sec.annual_value(cik, c, year)
        if v:
            return v["value"]
    return None


cases = []
for ticker, name in COMPANIES:
    cik, _ = sec.cik_for(ticker)
    rev, rev_prev, ni = value(cik, "revenue", YEAR), value(cik, "revenue", YEAR - 1), value(cik, "net income", YEAR)
    if ni:
        cases.append({"id": f"{ticker}-ni", "question": f"What was {name}'s net income in fiscal {YEAR}?",
                      "kind": "number", "expected": ni, "tolerance": 0.01})
    if rev:
        cases.append({"id": f"{ticker}-rev", "question": f"What was {name}'s total revenue in fiscal {YEAR}?",
                      "kind": "number", "expected": rev, "tolerance": 0.01})
    if rev and rev_prev:
        cases.append({"id": f"{ticker}-growth", "question": f"By what percent did {name}'s revenue grow from fiscal {YEAR - 1} to fiscal {YEAR}?",
                      "kind": "percent", "expected": round((rev - rev_prev) / rev_prev * 100, 2), "tolerance": 0.3})
    if rev and ni:
        cases.append({"id": f"{ticker}-margin", "question": f"What was {name}'s net profit margin in fiscal {YEAR}?",
                      "kind": "percent", "expected": round(ni / rev * 100, 2), "tolerance": 0.3})
    cases.append({"id": f"{ticker}-risk", "question": f"What does {name}'s latest 10-K say is a key risk to its business? Quote it.",
                  "kind": "citation", "expected": None})
out = Path(__file__).parent / "cases.jsonl"
out.write_text("".join(json.dumps(c) + "\n" for c in cases))
print(f"{len(cases)} cases -> {out}")
