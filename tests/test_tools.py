"""Fast checks that don't call an LLM."""
import json

from evals.run import numbers, score
from filing_agent.tools import calculator, financial_ratio, search_filing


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


def test_financial_ratio_matches_sec_data():
    r = json.loads(financial_ratio.invoke({"cik": "0000320193", "kind": "margin", "fiscal_year": 2025}))
    assert abs(r["percent"] - 26.92) < 0.01
    g = json.loads(financial_ratio.invoke({"cik": "0000320193", "kind": "growth", "fiscal_year": 2025, "metric": "revenue"}))
    assert abs(g["percent"] - 6.43) < 0.01


def test_8k_items_get_their_names():
    from filing_agent.sec import _items
    assert _items("1.05,9.01") == ["1.05 Material Cybersecurity Incidents", "9.01 Financial Statements and Exhibits"]


def test_quotes_are_checked_word_for_word(monkeypatch):
    from langchain_core.messages import AIMessage
    from filing_agent import graph
    text = "The attacker exploited a vulnerability involving an employee credential to obtain copies of code."
    monkeypatch.setattr(graph.sec, "filing_text", lambda url: text)
    msgs = [AIMessage(content="", tool_calls=[{"name": "search_filing", "id": "1",
                                               "args": {"url": "https://www.sec.gov/x.htm", "query": "attacker"}}])]
    ok = graph.check_quotes('It says the attacker "exploited a vulnerability involving an employee credential".', msgs)
    assert ok == [{"quote": "exploited a vulnerability involving an employee credential", "verified": True}]
    # curly quotes, an ellipsis and different spacing still count; a paraphrase does not
    assert graph.check_quotes('\u201cThe attacker exploited ... copies of  code\u201d', msgs)[0]["verified"]
    assert not graph.check_quotes('"the attacker stole the model weights"', msgs)[0]["verified"]


def test_sec_requires_a_contact_user_agent(monkeypatch):
    import pytest
    from filing_agent import sec
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(sec.SecBlocked):
        sec._ua()


def test_cyber_dates_and_business_days():
    import datetime as dt
    from filing_agent.cyber import business_days, item_section, parse_date
    d = parse_date("On December 24 and 25, 2026, Google experienced", "2026-12-29")
    assert d == dt.date(2026, 12, 24)
    assert business_days(d, dt.date(2026, 12, 29)) == 3  # Fri 25, Mon 28, Tue 29 (holidays not removed)
    assert parse_date("on or about December 30", "2027-01-04") == dt.date(2026, 12, 30)  # no year: before filing
    assert item_section("x Item 1.05. Incident text. Item 9.01 Exhibits").startswith("Item 1.05. Incident text.")


def test_discovery_date_fallback_and_basis():
    from filing_agent.cyber import dates_for, discovery_fallback
    msft = ("Item 1.05 Material Cybersecurity Incidents. On January 12, 2024, Microsoft Corporation detected that a "
            "nation-state associated threat actor had gained access to a very small percentage of corporate email "
            "accounts. Beginning in late November 2023, the threat actor used a password spray attack.")
    fb = discovery_fallback(msft)
    assert fb["value"] == "January 12, 2024" and fb["quote"].startswith("On January 12, 2024")
    facts = {"discovered_date": {"value": "not stated", "quote": ""},
             "incident_date": {"value": "late November 2023", "quote": "beginning in late November 2023"}}
    d, basis = dates_for(facts, msft, "2024-01-19")
    assert (str(d), basis) == ("2024-01-12", "discovered")
    # "determined ... material" is the materiality decision, never the discovery date
    assert discovery_fallback("On March 3, 2025, the Company determined the incident was material.") is None
    # only an attack-start date: counted, but labeled
    facts = {"discovered_date": {"value": "not stated", "quote": ""},
             "incident_date": {"value": "December 24 and 25, 2026", "quote": "x"}}
    assert dates_for(facts, "", "2026-12-29")[1] == "incident"


def test_month_year_dates_and_follow_ups():
    from filing_agent.cyber import is_follow_up, parse_date
    assert parse_date("July 2026", "2026-07-31") is None  # no day given: never invent July 20
    assert str(parse_date("July 4, 2026", "2026-07-31")) == "2026-07-04"
    assert is_follow_up("Item 1.05 As previously disclosed in a Current Report on Form 8-K filed on August 26, 2026, ...")
    assert not is_follow_up("Item 1.05 On June 8, 2026, the Company became aware of a cybersecurity incident.")
