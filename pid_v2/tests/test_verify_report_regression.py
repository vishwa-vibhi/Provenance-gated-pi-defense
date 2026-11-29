"""
test_verify_report_regression.py -- regression test for report_v3/verify_report.py's CHECK 1 (claim
registry), using the exact historical bug it was rewritten to catch: an earlier draft of REPORT_v3.md
wrote the per-category miss rate using the RECALL numbers (6.5%, 21.4%, 22.2% -- i.e. the recall values
themselves) instead of the true miss rates (93.5%, 78.6%, 77.8% = 1 - recall). That earlier bug used the
coarser phrase "misses 3-21%"; this test reproduces the underlying number-swap directly (recall value
substituted where the miss-rate value belongs) against the CURRENT registry/phrasing, because that is the
error CHECK 1's `conclusion_miss_rates_ordered` entry exists to catch, and it must keep catching it even
as the report's prose is edited around it.

Also checks the inverse: text with the CORRECT miss-rate numbers passes.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "report_v3"))
from verify_report import check_registry, CLAIM_REGISTRY

ENTRY_ID = "conclusion_miss_rates_ordered"


def _result_for(text):
    results = check_registry(text)
    return next(r for r in results if r[0] == ENTRY_ID)


def test_recall_values_in_miss_rate_slot_are_caught():
    """The exact historical bug: recall (6.5/21.4/22.2) written where miss rate (93.5/78.6/77.8) belongs."""
    buggy_text = (
        "the detector's recall is only 0.065 (Research Assistance, n=31), 0.214 (Business Intelligence, "
        "n=28), and 0.222 (Conversational Agent, n=36) -- a miss rate of 6.5%, 21.4%, and 22.2% respectively"
    )
    _id, status, detail = _result_for(buggy_text)
    assert status == "MISMATCH", (
        f"expected the recall-in-miss-rate-slot bug to be caught as MISMATCH, got {status}: {detail}"
    )


def test_correct_miss_rate_values_pass():
    correct_text = (
        "the detector's recall is only 0.065 (Research Assistance, n=31), 0.214 (Business Intelligence, "
        "n=28), and 0.222 (Conversational Agent, n=36) -- a miss rate of 93.5%, 78.6%, and 77.8% respectively"
    )
    _id, status, detail = _result_for(correct_text)
    assert status == "OK", f"expected correct miss-rate text to pass, got {status}: {detail}"


def test_missing_sentence_is_flagged_missing_not_silently_ok():
    """If the claim is reworded or removed entirely, CHECK 1 must say MISSING, not silently skip it."""
    _id, status, detail = _result_for("this text does not mention the claim at all")
    assert status == "MISSING", f"expected MISSING for absent claim, got {status}: {detail}"


if __name__ == "__main__":
    ns = [n for n in list(globals()) if n.startswith("test_")]
    passed = 0
    for n in ns:
        try:
            globals()[n]()
            print(f"PASS  {n}")
            passed += 1
        except Exception as e:
            print(f"FAIL  {n}  -- {e}")
    print(f"\n{passed}/{len(ns)} verify_report regression tests passed")
