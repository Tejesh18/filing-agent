"""Fast checks that don't call an LLM."""
import json

from evals.run import numbers, score
from filing_agent.tools import calculator, search_filing


def test_calculator_is_exact_and_safe():
    assert json.loads(calculator.invoke({"expression": "(391035 - 383285) / 383285 * 100"}))["result"] > 2.02
    assert "error" in json.loads(calculator.invoke({"expression": "__import__('os').system('ls')"}))


def test_search_filing_only_reads_sec_gov():
    assert "error" in json.loads(search_filing.invoke({"url": "https://evil.example.com/x", "query": "risk"}))


def test_number_parsing_and_scoring():
    assert 416.161e9 in numbers("Apple's revenue was $416.161 billion")
    case = {"kind": "number", "expected": 416161000000, "tolerance": 0.01}
    assert score(case, "Revenue was $416.2 billion (accession 0000320193-26-000026).")
    assert not score(case, "Revenue was $391 billion.")
