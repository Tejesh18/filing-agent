from filing_agent import wire

BODY = """Item 5.02 Departure of Directors or Certain Officers.
On December 29, 2026, Jane Roe notified the Board that she will resign as Chief Financial Officer of the Company,
effective January 15, 2027. The Board appointed John Doe, the Company's Controller, as interim Chief Financial Officer.
Item 9.01 Financial Statements and Exhibits."""


def test_leadership_only_counts_ceo_or_cfo_leaving():
    assert wire.leadership_matters(BODY)
    assert not wire.leadership_matters("On May 1, the Board appointed Ann Lee as a director and member of the Audit Committee.")
    assert not wire.leadership_matters("The Compensation Committee approved the 2027 bonus plan for the Chief Executive Officer.")


def test_snap_keeps_verbatim_and_close_paraphrases_only():
    exact = "The Board appointed John Doe, the Company's Controller, as interim Chief Financial Officer."
    assert wire.snap(exact, BODY) == exact
    # the model dropped a few words: the filing's own sentence comes back instead
    close = "Jane Roe told the Board she will resign as Chief Financial Officer of the Company effective January 15"
    assert wire.snap(close, BODY).startswith("On December 29, 2026, Jane Roe notified the Board")
    # an invented sentence matches nothing
    assert wire.snap("The company suffered a ransomware attack affecting customer data.", BODY) == ""


def test_item_text_stops_at_next_item():
    t = wire.item_text(BODY, "5.02")
    assert t.startswith("Item 5.02") and "interim Chief Financial Officer" in t and "9.01" not in t


def test_score_weights_events_by_company_size(monkeypatch):
    sizes = {"1": (40, "BIG"), "2": (9000, "")}
    monkeypatch.setattr(wire, "size", lambda cik: sizes[cik])
    big_cyber = {"cik": "1", "items": ["1.05", "9.01"]}
    small_cyber = {"cik": "2", "items": ["1.05"]}
    routine = {"cik": "1", "items": ["5.07", "9.01"]}
    assert wire.score(big_cyber) == 16
    assert wire.score(small_cyber) == 9
    assert wire.score(routine) == 0


def test_headlines_cannot_overclaim():
    body = "Google experienced a cyber intrusion into a standalone cloud testing environment hosting Gemini models."
    assert wire.overclaims("Alphabet Cyber Incident: Gemini Models Compromised", body) == ["Compromised"]
    assert wire.overclaims("Alphabet reports cyber intrusion in Gemini test environment", body) == []


def test_item_text_ignores_cross_references():
    text = ("Item 1.01 Entry into a Material Definitive Agreement. On Dec 1 the Company signed a merger agreement. "
            "Item 2.01 Completion of Acquisition. The information set forth in Item 1.01 is incorporated by reference. "
            "The Company completed the acquisition of Acme for $2.1 billion. SIGNATURES")
    t = wire.item_text(text, "2.01", others=("1.01", "2.01"))
    assert "$2.1 billion" in t


def test_stale_bankruptcy_headline():
    body = "On October 21, 2026, the Company filed voluntary petitions under chapter 11. On December 30, 2026, the Bankruptcy Court entered an order (the \u201cConfirmation Order\u201d) confirming the Plan."
    assert wire.stale("Getty Images Files for Bankruptcy; Chapter 11 Plan Confirmed", body)
    assert not wire.stale("Getty Images' Chapter 11 plan confirmed; exit expected in January", body)
    assert not wire.stale("Acme files for Chapter 11", "On December 30, 2026, the Company filed voluntary petitions under chapter 11.")
