import json
import re

import pytest

from pitrag.evidence import Ledger, close, validate_citations, verify_ledger
from pitrag.finance.numbers import numbers

ALIASES = {
    "GOOGL": "alphabet|google", "BKNG": "booking holdings|priceline", "WMT": "walmart|wal-mart", "XOM": "exxon",
    "BAC": "bank of america|bofa", "C": "citigroup|citi", "PFE": "pfizer", "GE": "general electric",
    "BA": "boeing", "MSFT": "microsoft",
}


def name_pattern(ticker: str) -> re.Pattern:
    """Aliases any case, ticker exact case; a one-letter ticker only as "NYSE: C" or "$C"."""
    t = re.escape(ticker)
    sym = rf"(?:(?:NYSE|NASDAQ|Nasdaq):\s*|\$){t}\b" if len(ticker) == 1 else rf"\b{t}\b"
    return re.compile(rf"(?i:\b(?:{ALIASES.get(ticker, re.escape(ticker.lower()))})\b)|{sym}")


def item(chunk_id, text, **kw):
    return {"chunk_id": chunk_id, "text": text, "ticker": "AAPL", "numbers": numbers(text), "conflicts": [], **kw}


def test_numbers_only_from_sentences_about_the_company():
    text = "General Motors EPS of $2.10. General Electric EPS of $0.85."
    assert [n["value"] for n in numbers(text, name_pattern("GE"))] == [0.85]
    assert [n["value"] for n in numbers("Citi EPS of $1.10. Series C EPS of $3.", name_pattern("C"))] == [1.10]


REAL = [
    ("MSFT", "Microsoft Q3 EPS $0.95 Beats $0.85 Est., Sales $26.8B Beats $25.77B Est.", [0.95, 26.8]),
    ("BAC", "Bank of America Q2 EPS $0.46 vs $0.43 Est., Sales $22.8B vs $21.8B Est.", [0.46, 22.8]),
    ("BAC", "Bank of America earned 46 cents per share in the second quarter on revenue of $22.8 billion "
            "versus expectations for 43 cents per share and $21.8 billion.", [0.46, 22.8]),
    ("BKNG", "Booking Holdings Q1 EPS $3.90 Up From $(5.26) YoY -Reuters1", [3.90]),
    ("GOOGL", "Wall Street expects Alphabet to earn $10.56 per share on revenue of $37.34 billion.", []),
    ("WMT", "(NYSE: WMT ) is estimated to report its quarterly earnings at $1.46 per share on revenue of "
            "$130.96 billion.", []),
    ("C", "In the same quarter last year, Citigroup announced EPS of $0.5 on revenue of $19.77 billion.", []),
    ("C", "Citigroup reported quarterly earnings of $2.85 per share, exceeding analysts’ estimates of $1.96 per share.", [2.85]),
    ("BA", "Boeing said it earned $3.58 per share in the quarter on revenue of $25.146 billion, which was better "
           "than the $3.52 per share and $24.6 billion analysts were expecting.", [3.58, 25.146]),
    ("PFE", "Pfizer Inc (NYSE: PFE ) is one of the world's largest pharmaceutical firms, with annual sales of over "
            "$50 billion.", []),
    ("PFE", "Pfizer (NYSE: PFE) saw a drop in both earnings and sales after Q2.", []),
    ("WMT", "Walmart raised its quarterly dividend from $0.54 to $0.55 per share and also reported a $20 billion "
            "buyback plan.", []),
    ("WMT", "Wal-Mart International net sales were $32.7 billion.", []),
    ("GE", "Here's a look at General Electric's past performance: Quarter Q4 2021 Q3 2021 Q2 2021 Q1 2021 EPS "
           "Estimate 0.87 0.43 0.32 0.08 EPS Actual 0.92 0.57 0.40 0.24", []),
    ("XOM", "Exxon Mobil Reports Q1 EPS $0.43 vs. $0.31 Est.", [0.43]),
]


@pytest.mark.parametrize("ticker,text,reported", REAL)
def test_only_reported_figures_count_on_real_sentences(ticker, text, reported):
    got = numbers(text, name_pattern(ticker))
    assert [n["value"] for n in got if n["metric"] in ("eps", "revenue")] == reported


def test_citations_must_point_at_retrieved_text():
    got = [item("a2#0", "Apple EPS $1.20 beats")]
    cid = "a2#0"
    checks = validate_citations([
        {"text": "Apple EPS was $1.20.", "cites": [cid], "quote": "Apple EPS $1.20 beats"},
        {"text": "Apple EPS was $1.20.", "cites": ["f1#h"]},
        {"text": "Apple EPS was $1.20.", "cites": [cid], "quote": "Apple doubled its dividend"},
        {"text": "Apple EPS was $1.35.", "cites": [cid]},
        {"text": "Apple did well.", "cites": []},
    ], got)
    assert [c["valid"] for c in checks] == [True, False, False, False, False]


def test_ledger_detects_tampering(tmp_path):
    led = Ledger(tmp_path / "ledger.jsonl")
    for q in ("Apple EPS", "Apple iPhone", "Apple supplier"):
        led.append({"query": q, "results": [q]})
    path = tmp_path / "ledger.jsonl"
    assert verify_ledger(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[1])
    rec["results"] = []
    path.write_text("\n".join([lines[0], json.dumps(rec, sort_keys=True), lines[2]]) + "\n", encoding="utf-8")
    assert not verify_ledger(path)
    path.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")
    assert not verify_ledger(path)


def test_ledger_extend_chains_and_close_tolerance(tmp_path):
    led = Ledger(tmp_path / "l.jsonl")
    led.append({"a": 1})
    led.extend([{"a": 2}, {"a": 3}])
    assert verify_ledger(tmp_path / "l.jsonl")
    assert close(1.00, 1.01) and not close(1.00, 1.10)


def test_flag_conflicts_flags_reported_not_estimates():
    from pitrag.evidence import flag_conflicts
    a = {"chunk_id": "a", "ticker": "AAPL", "conflicts": [], "numbers": [{"metric": "eps", "value": 1.20, "unit": ""}]}
    b = {"chunk_id": "b", "ticker": "AAPL", "conflicts": [], "numbers": [{"metric": "eps", "value": 1.50, "unit": ""}]}
    e = {"chunk_id": "e", "ticker": "AAPL", "conflicts": [], "numbers": [{"metric": "eps_estimate", "value": 9.0, "unit": ""}]}
    e2 = {"chunk_id": "e2", "ticker": "AAPL", "conflicts": [], "numbers": [{"metric": "eps_estimate", "value": 10.0, "unit": ""}]}
    flag_conflicts([a, b, e, e2])
    assert a["conflicts"] == [] and e["conflicts"] == [] and e2["conflicts"] == []
    assert [c["other_chunk_id"] for c in b["conflicts"]] == ["a"]


def test_confidence_zero_for_injection_and_verified_bonus():
    from pitrag.evidence import confidence
    flags = {"suspicious_instruction": False, "hindsight": False, "template": False, "edited": False}
    base = {"source_class": "wire", "cluster_size": 1, "conflicts": [], "flags": flags}
    assert confidence({**base, "flags": {**flags, "suspicious_instruction": True}}) == 0.0
    assert (confidence({**base, "verification": {"status": "verified"}})
            > confidence({**base, "verification": {"status": "not_checked"}}))
