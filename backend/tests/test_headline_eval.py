"""Offline evaluation of the headline matcher on a snapshot of REAL feed headlines (no network).

The snapshot (tests/fixtures/eval_headlines.json) was captured from the trusted outlets' public feeds;
altered variants are derived mechanically. The safety property is zero false approvals.
"""
import asyncio

import pytest

from scripts.evaluate_headlines import FIXTURE, build_cases, evaluate, snapshot_rows


@pytest.mark.skipif(not FIXTURE.exists(), reason="headline snapshot not present")
def test_real_headline_snapshot_has_no_false_approvals():
    rows, today = snapshot_rows()
    report = asyncio.run(evaluate(rows, build_cases(rows), today))
    assert report["cases"] >= 150
    assert report["false_approvals"] == 0, report["false_approval_cases"]
    assert report["altered_detected"] >= 0.95 * report["altered_total"]  # changed details are named; none is approved
    assert report["approved_recall"] >= 0.95, report["missed_approvals"]
    assert report["by_kind"]["fact_check"]["fact_check"] == report["by_kind"]["fact_check"]["cases"]
    assert report["by_kind"]["unrelated"]["approved"] == 0
