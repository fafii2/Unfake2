"""Tests derived from docs/verdict-rules.md for Phase F code rule table, independence, staleness, and budgets."""
import asyncio
import json
import time
from datetime import date
from unittest.mock import AsyncMock

import httpx
import pytest

from config import settings
from services import evaluator
from services.budget import GeminiCallBudget
from services.claim_understanding import deterministic_understand


def _make_ev(idx, url, title, snippet, pub_date="2026-11-10", tier=None, publisher=None):
    from services.retrieval import source_tier_for_url
    from urllib.parse import urlparse

    return {
        "id": idx,
        "title": title,
        "source_url": url,
        "publisher": publisher or (urlparse(url).hostname or ""),
        "published_date": pub_date,
        "source_tier": tier or source_tier_for_url(url),
        "snippet": snippet,
        "source_type": "web_search",
        "relevance": "contextual",
    }


def test_wire_story_on_three_domains_counts_once(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    claim = "Governor Reyes resigned in Batangas on November 10, 2026."
    wire_snippet = "BATANGAS (PNA) — Governor Reyes resigned from office on November 10, 2026 after a special session."
    ev = [
        _make_ev("S1", "https://rappler.com/wire-1", "Governor Reyes resigns in Batangas", wire_snippet),
        _make_ev("S2", "https://philstar.com/wire-1", "Governor Reyes resigns in Batangas", wire_snippet),
        _make_ev("S3", "https://manilatimes.net/wire-1", "Governor Reyes resigns in Batangas", wire_snippet),
    ]
    mock_res = evaluator.Assessment.model_validate({
        "verdict": "supported",
        "explanation": "Three outlets published the report.",
        "raw_confidence": 0.9,
        "citations": [
            {"evidence_id": "S1", "relevance": "supporting", "quote": wire_snippet},
            {"evidence_id": "S2", "relevance": "supporting", "quote": wire_snippet},
            {"evidence_id": "S3", "relevance": "supporting", "quote": wire_snippet},
        ],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_res))
    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
    b = GeminiCallBudget(max_calls=2)
    b.try_consume()
    res = asyncio.run(evaluator.evaluate_claim(claim, ev, budget=b, understanding=u, as_of_date=date(2026, 11, 30)))
    # One wire story on three domains is one source: reported by a trusted outlet, not "supported".
    assert res["verdict"] == "insufficient_evidence" or res["verdict"] == "reported"
    assert res["verdict"] != "supported"
    assert res["independent_support_count"] == 1


def test_same_publisher_group_and_tsek_coalition_count_once(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    claim = "DepEd distributed free school kits in Malolos on November 8, 2026."
    s1 = "DepEd distributed free school kits in Malolos on November 8, 2026 for learners."
    s2 = "Cebu Daily News reported DepEd distributed free school kits in Malolos on November 8, 2026."
    ev = [
        _make_ev("S1", "https://inquirer.net/malolos-1", "DepEd kits in Malolos", s1, tier="national_news"),
        _make_ev("S2", "https://cebudailynews.inquirer.net/malolos-1", "Malolos school kits", s2, tier="national_news"),
    ]
    mock_res = evaluator.Assessment.model_validate({
        "verdict": "supported",
        "explanation": "Two domains reported the kits.",
        "raw_confidence": 0.85,
        "citations": [
            {"evidence_id": "S1", "relevance": "supporting", "quote": s1},
            {"evidence_id": "S2", "relevance": "supporting", "quote": s2},
        ],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_res))
    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
    b = GeminiCallBudget(max_calls=2)
    b.try_consume()
    res = asyncio.run(evaluator.evaluate_claim(claim, ev, budget=b, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res["verdict"] == "reported"
    assert res["independent_support_count"] == 1

    # Tsek.ph + partner VERA Files covering same shared debunk counts once as independent
    from services.verdict_rules import count_independent_sources
    shared_fc = [
        _make_ev("S1", "https://verafiles.org/fc-1", "No cash aid from DSWD in Makati", "VERA Files via Tsek.ph debunked the Makati payout.", tier="fact_checker"),
        _make_ev("S2", "https://tsek.ph/fc-1", "No cash aid from DSWD in Makati", "VERA Files via Tsek.ph debunked the Makati payout.", tier="fact_checker"),
    ]
    assert count_independent_sources(shared_fc) == 1

    # Publisher group (philstar.com + bworldonline.com) counts once even with completely disjoint text
    disjoint_group = [
        _make_ev("S1", "https://philstar.com/a", "Palace announces new transport board", "Transport officials gathered in Manila.", tier="national_news"),
        _make_ev("S2", "https://bworldonline.com/b", "Economic briefing covers Q4 inflation", "Finance secretaries presented fiscal targets.", tier="national_news"),
    ]
    assert count_independent_sources(disjoint_group) == 1


def test_stale_and_missing_published_date_cannot_support_or_refute_present_status(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    claim = "President Ferdinand Marcos Jr. is dead"
    # Stale >30 days old article for person_status cannot establish alive/contradicted
    stale_ev = [
        _make_ev(
            "S1",
            "https://pna.gov.ph/old-briefing",
            "President Ferdinand Marcos Jr. holds briefing",
            "President Ferdinand Marcos Jr. led a briefing in Manila.",
            pub_date="2026-09-01",
            tier="official_lgu",
        ),
        _make_ev(
            "S2",
            "https://rappler.com/old-briefing",
            "Ferdinand Marcos Jr. speaks in Manila",
            "President Ferdinand Marcos Jr. spoke at a forum.",
            pub_date="2026-09-02",
            tier="national_news",
        ),
    ]
    mock_res = evaluator.Assessment.model_validate({
        "verdict": "contradicted",
        "explanation": "He spoke at an event.",
        "raw_confidence": 0.8,
        "citations": [
            {"evidence_id": "S1", "relevance": "contradicting", "quote": stale_ev[0]["snippet"]},
            {"evidence_id": "S2", "relevance": "contradicting", "quote": stale_ev[1]["snippet"]},
        ],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_res))
    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
    b = GeminiCallBudget(max_calls=2)
    b.try_consume()
    res = asyncio.run(evaluator.evaluate_claim(claim, stale_ev, budget=b, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res["verdict"] == "insufficient_evidence"

    # Missing published_date with no date in the article text makes support weak -> insufficient_evidence
    # (an article whose own text dates the event to the recent past is accepted; see test_accuracy_fixes).
    event_claim = "DOH launched a vaccination drive in Iloilo City on November 10, 2026."
    undated = [
        _make_ev("S1", "https://doh.gov.ph/vax", "DOH Iloilo vaccination", "DOH launched a vaccination drive in Iloilo City.", pub_date=None, tier="official_lgu"),
    ]
    mock_sup = evaluator.Assessment.model_validate({
        "verdict": "supported",
        "explanation": "DOH launched it.",
        "raw_confidence": 0.9,
        "citations": [{"evidence_id": "S1", "relevance": "supporting", "quote": undated[0]["snippet"]}],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_sup))
    u2 = deterministic_understand(event_claim, as_of_date=date(2026, 11, 30))
    b2 = GeminiCallBudget(max_calls=2)
    b2.try_consume()
    res2 = asyncio.run(evaluator.evaluate_claim(event_claim, undated, budget=b2, understanding=u2, as_of_date=date(2026, 11, 30)))
    assert res2["verdict"] == "insufficient_evidence"


def test_surname_only_policy_requires_two_independent_recent_sources_and_uses_officeholders_config(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    assert "marcos" in settings.OFFICEHOLDERS["entries"]

    claim = "Marcos patay na"
    # Single ordinary recent-activity source (not a direct fact-check) stays insufficient_evidence
    one_activity = [
        _make_ev(
            "S1",
            "https://pna.gov.ph/marcos-briefing",
            "President Marcos leads cabinet briefing",
            "President Ferdinand Marcos Jr. is alive and led a cabinet briefing on November 29, 2026.",
            pub_date="2026-11-29",
            tier="official_lgu",
        )
    ]
    mock_one = evaluator.Assessment.model_validate({
        "verdict": "contradicted",
        "explanation": "Recent briefing contradicts claim.",
        "raw_confidence": 0.9,
        "citations": [{"evidence_id": "S1", "relevance": "contradicting", "quote": one_activity[0]["snippet"]}],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_one))
    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
    b1 = GeminiCallBudget(max_calls=2)
    b1.try_consume()
    res_one = asyncio.run(evaluator.evaluate_claim(claim, one_activity, budget=b1, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res_one["verdict"] == "insufficient_evidence"

    # Two independent recent-activity sources refute -> contradicted
    two_sources = one_activity + [
        _make_ev(
            "S2",
            "https://rappler.com/marcos-briefing",
            "Ferdinand Marcos Jr. speaks at palace event",
            "President Ferdinand Marcos Jr. spoke publicly in Malacanang on November 29, 2026.",
            pub_date="2026-11-29",
            tier="national_news",
        )
    ]
    mock_two = evaluator.Assessment.model_validate({
        "verdict": "contradicted",
        "explanation": "Two independent sources confirm he is active.",
        "raw_confidence": 0.95,
        "citations": [
            {"evidence_id": "S1", "relevance": "contradicting", "quote": two_sources[0]["snippet"]},
            {"evidence_id": "S2", "relevance": "contradicting", "quote": two_sources[1]["snippet"]},
        ],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_two))
    b2 = GeminiCallBudget(max_calls=2)
    b2.try_consume()
    res_two = asyncio.run(evaluator.evaluate_claim(claim, two_sources, budget=b2, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res_two["verdict"] == "contradicted"

    # Direct rating of the same claim as false by a fact_checker naming the full subject counts on its own
    one_factcheck = [
        _make_ev(
            "S1",
            "https://verafiles.org/marcos-hoax",
            "FACT CHECK: Marcos death posts false",
            "VERA Files confirmed posts claiming Marcos died are false; President Ferdinand Marcos Jr. appeared publicly on November 29, 2026.",
            pub_date="2026-11-29",
            tier="fact_checker",
        )
    ]
    mock_fc = evaluator.Assessment.model_validate({
        "verdict": "contradicted",
        "explanation": "Fact check debunks claim.",
        "raw_confidence": 0.95,
        "citations": [{"evidence_id": "S1", "relevance": "contradicting", "quote": one_factcheck[0]["snippet"]}],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_fc))
    b3 = GeminiCallBudget(max_calls=2)
    b3.try_consume()
    res_fc = asyncio.run(evaluator.evaluate_claim(claim, one_factcheck, budget=b3, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res_fc["verdict"] == "contradicted"
    assert "Ferdinand Marcos Jr." in res_fc["explanation"]
    assert "contradicted, assuming ferdinand marcos jr." in res_fc["explanation"].lower()
    assert "deceased namesake" in res_fc["explanation"].lower()


def test_fact_checker_precedence_over_lower_tier_news_and_peer_mixed(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    claim = "DSWD gave ₱10,000 cash aid in Makati on November 20, 2026."
    fc = _make_ev("S1", "https://verafiles.org/no-10k", "No DSWD ₱10,000 cash aid", "VERA Files debunked DSWD ₱10,000 cash aid in Makati on November 20, 2026.", pub_date="2026-11-20", tier="fact_checker")
    n1 = _make_ev("S2", "https://inquirer.net/makati-aid", "Posts claim ₱10,000 DSWD aid", "DSWD gave ₱10,000 cash aid in Makati on November 20, 2026.", pub_date="2026-11-20", tier="national_news")
    n2 = _make_ev("S3", "https://rappler.com/makati-aid", "Report on ₱10,000 DSWD aid", "DSWD gave ₱10,000 cash aid in Makati on November 20, 2026.", pub_date="2026-11-20", tier="national_news")

    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))

    # Top-tier vs <=1 lower-tier source -> top-tier wins (contradicted)
    mock_one_lower = evaluator.Assessment.model_validate({
        "verdict": "mixed",
        "explanation": "Sources conflict.",
        "raw_confidence": 0.6,
        "citations": [
            {"evidence_id": "S1", "relevance": "contradicting", "quote": fc["snippet"]},
            {"evidence_id": "S2", "relevance": "supporting", "quote": n1["snippet"]},
        ],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_one_lower))
    b0 = GeminiCallBudget(max_calls=2)
    b0.try_consume()
    res0 = asyncio.run(evaluator.evaluate_claim(claim, [fc, n1], budget=b0, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res0["verdict"] == "contradicted"

    # Reverse: 1 top-tier support vs <=1 lower-tier contradict -> supported
    off = _make_ev("S2", "https://dswd.gov.ph/makati-aid", "DSWD Makati aid", "DSWD gave ₱10,000 cash aid in Makati on November 20, 2026.", pub_date="2026-11-20", tier="official_lgu")
    n_con = _make_ev("S3", "https://rappler.com/no-makati-aid", "No DSWD Makati aid", "DSWD did not give ₱10,000 cash aid in Makati on November 20, 2026.", pub_date="2026-11-20", tier="national_news")
    mock_rev = evaluator.Assessment.model_validate({
        "verdict": "mixed",
        "explanation": "Official vs single outlet.",
        "raw_confidence": 0.6,
        "citations": [
            {"evidence_id": "S2", "relevance": "supporting", "quote": off["snippet"]},
            {"evidence_id": "S3", "relevance": "contradicting", "quote": n_con["snippet"]},
        ],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_rev))
    b_rev = GeminiCallBudget(max_calls=2)
    b_rev.try_consume()
    res_rev = asyncio.run(evaluator.evaluate_claim(claim, [off, n_con], budget=b_rev, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res_rev["verdict"] == "supported"

    # Top-tier vs >=2 independent lower-tier sources -> mixed
    mock_mixed = evaluator.Assessment.model_validate({
        "verdict": "mixed",
        "explanation": "Sources conflict.",
        "raw_confidence": 0.6,
        "citations": [
            {"evidence_id": "S1", "relevance": "contradicting", "quote": fc["snippet"]},
            {"evidence_id": "S2", "relevance": "supporting", "quote": n1["snippet"]},
            {"evidence_id": "S3", "relevance": "supporting", "quote": n2["snippet"]},
        ],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_mixed))
    b1 = GeminiCallBudget(max_calls=2)
    b1.try_consume()
    res1 = asyncio.run(evaluator.evaluate_claim(claim, [fc, n1, n2], budget=b1, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res1["verdict"] == "mixed"

    # When both sides have top-tier sources -> mixed
    mock_peer = evaluator.Assessment.model_validate({
        "verdict": "mixed",
        "explanation": "Top-tier sources conflict.",
        "raw_confidence": 0.6,
        "citations": [
            {"evidence_id": "S1", "relevance": "contradicting", "quote": fc["snippet"]},
            {"evidence_id": "S2", "relevance": "supporting", "quote": off["snippet"]},
        ],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_peer))
    b2 = GeminiCallBudget(max_calls=2)
    b2.try_consume()
    res2 = asyncio.run(evaluator.evaluate_claim(claim, [fc, off], budget=b2, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res2["verdict"] == "mixed"


def test_quote_missing_place_or_date_anchor_cannot_support(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    claim = "DOH launched a vaccination drive in Iloilo City on November 10, 2026."
    ev = [
        _make_ev(
            "S1",
            "https://doh.gov.ph/iloilo-vax",
            "DOH vaccination drive in Iloilo City",
            "Health workers participated in the regional campaign. The Department of Health launched a vaccination drive in Iloilo City on November 10, 2026.",
            pub_date="2026-11-10",
            tier="official_lgu",
        )
    ]
    # Quote is verbatim in snippet, but contains NEITHER Iloilo NOR Nov 10 / 2026!
    mock_res = evaluator.Assessment.model_validate({
        "verdict": "supported",
        "explanation": "Health workers participated.",
        "raw_confidence": 0.9,
        "citations": [{"evidence_id": "S1", "relevance": "supporting", "quote": "Health workers participated in the regional campaign."}],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_res))
    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
    b = GeminiCallBudget(max_calls=2)
    b.try_consume()
    res = asyncio.run(evaluator.evaluate_claim(claim, ev, budget=b, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res["verdict"] == "insufficient_evidence"

    # Filipino month name matches YYYY-MM / YYYY-MM-DD resolved date in quote anchor check
    from services.verdict_rules import quote_contains_claim_anchor
    u_fil = deterministic_understand("Naglabas ng ayuda ang DSWD sa Quezon City noong Nobyembre 2026.", as_of_date=date(2026, 11, 30))
    assert quote_contains_claim_anchor("Naglabas ng ayuda ang DSWD sa Quezon City noong Nobyembre 18, 2026.", u_fil) is True


def test_tune_single_non_official_and_model_disagreement_logged(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    evaluator.reset_validation_rejection_counters()
    claim = "Bus operators in Batangas proposed a ₱5 fare hike on November 10, 2026."
    ev = [
        _make_ev(
            "S1",
            "https://gmanetwork.com/batangas-fare",
            "Bus operators propose fare hike in Batangas",
            "Bus operators in Batangas proposed a ₱5 fare hike on November 10, 2026, awaiting LTFRB review.",
            pub_date="2026-11-10",
            tier="national_news",
        )
    ]
    mock_res = evaluator.Assessment.model_validate({
        "verdict": "supported",
        "explanation": "Operators proposed a fare hike.",
        "raw_confidence": 0.85,
        "citations": [{"evidence_id": "S1", "relevance": "supporting", "quote": ev[0]["snippet"]}],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_res))
    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
    b = GeminiCallBudget(max_calls=2)
    b.try_consume()
    res = asyncio.run(evaluator.evaluate_claim(claim, ev, budget=b, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res["verdict"] == "reported"
    assert "single_trusted_outlet_reported" in res["rule_reasons"]
    assert evaluator.get_validation_rejection_counters()["model_rule_disagreement"] >= 1


def test_budget_exhausted_on_validation_failure_returns_provider_error_with_stage_counted(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    evaluator.reset_validation_rejection_counters()
    claim = "Comelec opened voter registration in Manila on October 1, 2026."
    ev = [
        _make_ev(
            "S1",
            "https://pna.gov.ph/comelec-manila",
            "Comelec opens voter registration in Manila",
            "Comelec opened voter registration in Manila on October 1, 2026.",
            pub_date="2026-10-01",
            tier="official_lgu",
        )
    ]
    bad = evaluator.Assessment.model_validate({
        "verdict": "supported",
        "explanation": "Comelec opened registration.",
        "raw_confidence": 0.9,
        "citations": [{"evidence_id": "S1", "relevance": "supporting", "quote": "Fabricated quote not in snippet"}],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=bad))
    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
    b = GeminiCallBudget(max_calls=2)
    b.try_consume()  # Simulate Phase B spending call 1/2
    res = asyncio.run(evaluator.evaluate_claim(claim, ev, budget=b, understanding=u, as_of_date=date(2026, 11, 30)))
    assert b.used == 2
    assert res["verdict"] == "unavailable"
    assert res["explanation"] == "Couldn't complete verification. Try again."
    assert res["evaluation_method"] == "provider_error"
    assert evaluator.get_validation_rejection_counters()["verbatim_quote"] == 1


def test_deadline_guard_skips_llm_when_remaining_time_low(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    fake_eval = AsyncMock(side_effect=AssertionError("Must not call Gemini when deadline is nearly exhausted"))
    monkeypatch.setattr(evaluator, "model_assessment", fake_eval)

    claim = "Comelec opened voter registration in Manila on October 1, 2026."
    ev = [
        _make_ev(
            "S1",
            "https://pna.gov.ph/comelec-manila",
            "Comelec opens voter registration in Manila",
            "Comelec opened voter registration in Manila on October 1, 2026.",
            pub_date="2026-10-01",
            tier="state_media",
        )
    ]
    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
    tight_deadline = time.monotonic() + 0.5
    res = asyncio.run(
        evaluator.evaluate_claim(claim, ev, understanding=u, as_of_date=date(2026, 11, 30), deadline_monotonic=tight_deadline)
    )
    assert res["verdict"] == "unavailable"
    assert res["explanation"] == "Couldn't complete verification. Try again."
    assert any("time budget" in w.lower() for w in res["warnings"])
    assert not fake_eval.called


def test_staleness_three_cases_and_debunk_exemption(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")

    # Case 2: Explicit present-tense ("ngayon") uses 7-day window (8 days -> stale, 6 days -> fresh)
    present_claim = "Nagbibigay ngayon ang DOH ng libreng bakuna sa Iloilo City."
    ev_8d = [
        _make_ev("S1", "https://doh.gov.ph/vax-old", "DOH Iloilo vaccination", "DOH gave free vaccines in Iloilo City.", pub_date="2026-11-22", tier="official_lgu")
    ]
    ev_6d = [
        _make_ev("S1", "https://doh.gov.ph/vax-new", "DOH Iloilo vaccination", "DOH gave free vaccines in Iloilo City.", pub_date="2026-11-24", tier="official_lgu")
    ]
    u_pres = deterministic_understand(present_claim, as_of_date=date(2026, 11, 30))
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=evaluator.Assessment.model_validate({
        "verdict": "supported",
        "explanation": "DOH launched vaccination.",
        "raw_confidence": 0.9,
        "citations": [{"evidence_id": "S1", "relevance": "supporting", "quote": ev_8d[0]["snippet"]}],
    })))
    b1 = GeminiCallBudget(max_calls=2); b1.try_consume()
    assert asyncio.run(evaluator.evaluate_claim(present_claim, ev_8d, budget=b1, understanding=u_pres, as_of_date=date(2026, 11, 30)))["verdict"] == "insufficient_evidence"

    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=evaluator.Assessment.model_validate({
        "verdict": "supported",
        "explanation": "DOH launched vaccination.",
        "raw_confidence": 0.9,
        "citations": [{"evidence_id": "S1", "relevance": "supporting", "quote": ev_6d[0]["snippet"]}],
    })))
    b2 = GeminiCallBudget(max_calls=2); b2.try_consume()
    res_fresh = asyncio.run(evaluator.evaluate_claim(present_claim, ev_6d, budget=b2, understanding=u_pres, as_of_date=date(2026, 11, 30)))
    assert res_fresh["verdict"] == "supported"
    assert "based on reports up to 2026-11-24" in res_fresh["explanation"].lower()

    # Case 3: Undated event uses 60-day window (61 days -> stale, 59 days -> fresh)
    undated_claim = "Naglabas ang DOH ng bakuna sa Iloilo City."
    u_undated = deterministic_understand(undated_claim, as_of_date=date(2026, 11, 30))
    ev_61d = [_make_ev("S1", "https://doh.gov.ph/u61", "DOH Iloilo", "Naglabas ang DOH ng bakuna sa Iloilo City.", pub_date="2026-09-30", tier="official_lgu")]
    ev_59d = [_make_ev("S1", "https://doh.gov.ph/u59", "DOH Iloilo", "Naglabas ang DOH ng bakuna sa Iloilo City.", pub_date="2026-10-02", tier="official_lgu")]
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=evaluator.Assessment.model_validate({
        "verdict": "supported", "explanation": "DOH issued vaccines.", "raw_confidence": 0.9,
        "citations": [{"evidence_id": "S1", "relevance": "supporting", "quote": ev_61d[0]["snippet"]}],
    })))
    b3 = GeminiCallBudget(max_calls=2); b3.try_consume()
    assert asyncio.run(evaluator.evaluate_claim(undated_claim, ev_61d, budget=b3, understanding=u_undated, as_of_date=date(2026, 11, 30)))["verdict"] == "insufficient_evidence"

    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=evaluator.Assessment.model_validate({
        "verdict": "supported", "explanation": "DOH issued vaccines.", "raw_confidence": 0.9,
        "citations": [{"evidence_id": "S1", "relevance": "supporting", "quote": ev_59d[0]["snippet"]}],
    })))
    b4 = GeminiCallBudget(max_calls=2); b4.try_consume()
    assert asyncio.run(evaluator.evaluate_claim(undated_claim, ev_59d, budget=b4, understanding=u_undated, as_of_date=date(2026, 11, 30)))["verdict"] == "supported"

    # Debunk exemption: 2022-05-29 Tallano gold fact-check passes on 2026-11-30 with required message, and newer support -> mixed
    tallano_claim = "The BSP stores 400,000 tons of Tallano gold owned by Ferdinand Marcos Sr."
    u_tallano = deterministic_understand(tallano_claim, as_of_date=date(2026, 11, 30))
    fc_tallano = _make_ev(
        "S1",
        "https://verafiles.org/articles/tallano-2022",
        "No tons of Tallano gold allegedly owned by Marcoses in BSP storage",
        "VERA Files rated false claims that 400,000 tons of Tallano gold owned by Ferdinand Marcos Sr. are stored at the BSP.",
        pub_date="2022-05-29",
        tier="fact_checker",
        publisher="VERA Files",
    )
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=evaluator.Assessment.model_validate({
        "verdict": "contradicted", "explanation": "BSP denied Tallano gold.", "raw_confidence": 0.95,
        "citations": [{"evidence_id": "S1", "relevance": "contradicting", "quote": fc_tallano["snippet"]}],
    })))
    b5 = GeminiCallBudget(max_calls=2); b5.try_consume()
    res_t = asyncio.run(evaluator.evaluate_claim(tallano_claim, [fc_tallano], budget=b5, understanding=u_tallano, as_of_date=date(2026, 11, 30)))
    assert res_t["verdict"] == "contradicted"
    assert "rated false by VERA Files on 2022-05-29" in res_t["explanation"]

    # Newer qualifying official support alongside exempt debunk -> mixed
    bsp_newer = _make_ev("S2", "https://bsp.gov.ph/gold-claim", "BSP gold statement", "BSP stores 400,000 tons of Tallano gold owned by Ferdinand Marcos Sr.", pub_date="2026-11-28", tier="official_lgu")
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=evaluator.Assessment.model_validate({
        "verdict": "mixed", "explanation": "Conflicting claims.", "raw_confidence": 0.6,
        "citations": [
            {"evidence_id": "S1", "relevance": "contradicting", "quote": fc_tallano["snippet"]},
            {"evidence_id": "S2", "relevance": "supporting", "quote": bsp_newer["snippet"]},
        ],
    })))
    b6 = GeminiCallBudget(max_calls=2); b6.try_consume()
    assert asyncio.run(evaluator.evaluate_claim(tallano_claim, [fc_tallano, bsp_newer], budget=b6, understanding=u_tallano, as_of_date=date(2026, 11, 30)))["verdict"] == "mixed"


def test_independence_excludes_claim_text_logs_reasons_and_checks_all_groups():
    from services.verdict_rules import count_independent_sources, get_independence_merge_log, reset_independence_merge_log

    # Claim text alone repeated by two independent outlets must NOT falsely merge them
    claim = "Commission on Elections opened special satellite registration centers across Manila yesterday morning"
    art_a = _make_ev(
        "S1",
        "https://rappler.com/a",
        "Manila registration opens",
        f'"{claim}" according to field organizers inspecting district desks in Ermita.',
        tier="national_news",
    )
    art_b = _make_ev(
        "S2",
        "https://gmanetwork.com/b",
        "Youth voters line up",
        f'"{claim}" while student volunteers assisted senior citizens at barangay halls.',
        tier="national_news",
    )
    reset_independence_merge_log()
    assert count_independent_sources([art_a, art_b], claim_text=claim) == 2

    # Regression check across ALL multi-domain groups configured in sources.json
    for d1, d2 in [
        ("inquirer.net", "cebudailynews.inquirer.net"),
        ("philstar.com", "bworldonline.com"),
        ("pna.gov.ph", "pia.gov.ph"),
        ("pia.gov.ph", "pco.gov.ph"),
    ]:
        e1 = _make_ev("S1", f"https://{d1}/story-alpha", "First unrelated title", "Alpha finance briefing report.")
        e2 = _make_ev("S2", f"https://{d2}/story-beta", "Second unrelated title", "Beta weather bureau advisory.")
        assert count_independent_sources([e1, e2]) == 1
    log = get_independence_merge_log()
    assert log and all(entry["reason"] == "publisher_group" for entry in log[-4:])
    assert all("alpha" not in json.dumps(entry).lower() for entry in log)


def test_state_media_coi_and_high_stakes_opposite_polarity_downgrade(monkeypatch):
    from services.retrieval import source_tier_for_url

    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    evaluator.reset_validation_rejection_counters()

    # pna/pia/pco are state_media (standard tier), never satisfy high-stakes official_lgu requirement
    for domain in ("pna.gov.ph", "pia.gov.ph", "pco.gov.ph"):
        assert source_tier_for_url(f"https://{domain}/news/1") == "state_media"

    hs_claim = "Governor Lim resigned in Laguna on November 28, 2026."
    u_hs = deterministic_understand(hs_claim, as_of_date=date(2026, 11, 30))
    state_ev = [
        _make_ev("S1", "https://pna.gov.ph/lim", "Gov Lim resigns", "Governor Lim resigned in Laguna on November 28, 2026.", pub_date="2026-11-28"),
        _make_ev("S2", "https://pia.gov.ph/lim", "Gov Lim steps down", "Governor Lim resigned in Laguna on November 28, 2026.", pub_date="2026-11-28"),
    ]
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=evaluator.Assessment.model_validate({
        "verdict": "supported", "explanation": "State media reported resignation.", "raw_confidence": 0.9,
        "citations": [
            {"evidence_id": "S1", "relevance": "supporting", "quote": state_ev[0]["snippet"]},
            {"evidence_id": "S2", "relevance": "supporting", "quote": state_ev[1]["snippet"]},
        ],
    })))
    b_sm = GeminiCallBudget(max_calls=2); b_sm.try_consume()
    res_sm = asyncio.run(evaluator.evaluate_claim(hs_claim, state_ev, budget=b_sm, understanding=u_hs, as_of_date=date(2026, 11, 30)))
    assert res_sm["verdict"] == "insufficient_evidence"

    # Conflict of interest: agency official source alone cannot clear/praise same office's conduct/performance
    coi_claim = "Comelec manipulated the automated election results in Manila on May 12, 2025."
    u_coi = deterministic_understand(coi_claim, as_of_date=date(2026, 11, 30))
    comelec_only = [
        _make_ev("S1", "https://comelec.gov.ph/statement", "Comelec denies vote manipulation", "Comelec did not manipulate election results in Manila on May 12, 2025.", pub_date="2025-05-13", tier="official_lgu")
    ]
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=evaluator.Assessment.model_validate({
        "verdict": "contradicted", "explanation": "Comelec denied manipulation.", "raw_confidence": 0.9,
        "citations": [{"evidence_id": "S1", "relevance": "contradicting", "quote": comelec_only[0]["snippet"]}],
    })))
    b_coi = GeminiCallBudget(max_calls=2); b_coi.try_consume()
    res_coi = asyncio.run(evaluator.evaluate_claim(coi_claim, comelec_only, budget=b_coi, understanding=u_coi, as_of_date=date(2026, 11, 30)))
    assert res_coi["verdict"] == "insufficient_evidence"
    assert any("conflict_of_interest" in r for r in res_coi["rule_reasons"])

    # High-stakes opposite polarity: model says contradicted while code computes supported -> downgrade to insufficient_evidence
    hs_opp_claim = "A strong earthquake struck Cebu City on November 20, 2026."
    u_opp = deterministic_understand(hs_opp_claim, as_of_date=date(2026, 11, 30))
    fc_opp = _make_ev("S1", "https://verafiles.org/no-quake", "No quake in Cebu", "VERA Files rated false reports of a strong earthquake in Cebu City on November 20, 2026.", pub_date="2026-11-21", tier="fact_checker")
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=evaluator.Assessment.model_validate({
        "verdict": "contradicted", "explanation": "No quake reported.", "raw_confidence": 0.9,
        "citations": [{"evidence_id": "S1", "relevance": "contradicting", "quote": fc_opp["snippet"]}],
    })))
    monkeypatch.setattr(evaluator, "apply_verdict_rule_table", lambda **kw: {
        "verdict": "supported",
        "independent_support_count": 1,
        "independent_contradict_count": 0,
        "qualifying_support_ids": ["S1"],
        "qualifying_contradict_ids": [],
        "rule_reasons": [],
        "high_stakes": True,
        "max_published_date": "2026-11-21",
        "debunk_notes": [],
    })
    b_opp = GeminiCallBudget(max_calls=2); b_opp.try_consume()
    res_opp = asyncio.run(evaluator.evaluate_claim(hs_opp_claim, [fc_opp], budget=b_opp, understanding=u_opp, as_of_date=date(2026, 11, 30)))
    assert res_opp["verdict"] == "insufficient_evidence"
    assert evaluator.get_validation_rejection_counters()["high_stakes_polarity_downgrade"] == 1


def test_single_source_closest_matches_and_open_domain_quote_verification(monkeypatch):
    from services import budget

    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    budget.reset_validation_rejection_counters()

    # Non-high-stakes single national_news dated match stays insufficient_evidence, populates closest_matches & counter
    non_hs_claim = "DPWH opened a new bypass bridge in Iloilo City on November 29, 2026."
    u_non_hs = deterministic_understand(non_hs_claim, as_of_date=date(2026, 11, 30))
    single_art = _make_ev(
        "S1",
        "https://www.philstar.com/nation/2026/11/29/12345/dpwh-iloilo-bridge",
        "DPWH opens Iloilo City bypass bridge",
        "DPWH opened a new bypass bridge in Iloilo City on November 29, 2026.",
        pub_date="2026-11-29",
        tier="national_news",
        publisher="Philstar",
    )
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=evaluator.Assessment.model_validate({
        "verdict": "supported",
        "explanation": "Philstar reported the bypass bridge opening.",
        "raw_confidence": 0.9,
        "citations": [{"evidence_id": "S1", "relevance": "supporting", "quote": single_art["snippet"]}],
    })))
    b1 = GeminiCallBudget(max_calls=2); b1.try_consume()
    res_single = asyncio.run(evaluator.evaluate_claim(non_hs_claim, [single_art], budget=b1, understanding=u_non_hs, as_of_date=date(2026, 11, 30)))
    assert res_single["verdict"] == "reported"
    assert res_single["would_support_if_single_source"] is True
    assert budget.get_validation_rejection_counters()["would_support_if_single_source"] == 1
    assert len(res_single["closest_matches"]) == 1
    cm = res_single["closest_matches"][0]
    assert cm["publisher"] == "Philstar"
    assert cm["published_date"] == "2026-11-29"
    assert "single_independent_source" in cm["why_not_qualifying"]
    assert "reported by philstar (2026-11-29)" in res_single["explanation"].lower()
    assert "not yet independently confirmed" in res_single["explanation"].lower()
    assert "treat with caution" not in res_single["explanation"].lower()

    # Open-domain single national_news high-stakes headline matches slots cleanly but stays insufficient_evidence
    od_claim = "Midwife slain, nurse injured in gun attacks in Central Mindanao"
    u_od = deterministic_understand(od_claim, as_of_date=date(2026, 11, 30))
    philstar_od = _make_ev(
        "S1",
        "https://www.philstar.com/nation/2026/11/30/2573700/midwife-slain",
        "Midwife slain, nurse injured in Central Mindanao gun attacks",
        "COTABATO CITY — A midwife was slain and a nurse was injured in separate gun attacks in Central Mindanao.",
        pub_date="2026-11-30",
        tier="national_news",
        publisher="Philstar",
    )
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=evaluator.Assessment.model_validate({
        "verdict": "supported",
        "explanation": "Philstar reported the incident.",
        "raw_confidence": 0.9,
        "citations": [{"evidence_id": "S1", "relevance": "supporting", "quote": philstar_od["snippet"]}],
    })))
    b2 = GeminiCallBudget(max_calls=2); b2.try_consume()
    res_od = asyncio.run(evaluator.evaluate_claim(od_claim, [philstar_od], budget=b2, understanding=u_od, as_of_date=date(2026, 11, 30)))
    assert res_od["verdict"] == "reported"
    assert res_od["would_support_if_single_source"] is True
    assert res_od["closest_matches"][0]["why_not_qualifying"] == ["single_independent_source"]
    assert set(res_od["closest_matches"][0]["matched_anchors"]) >= {"where", "what", "subject"}

    # High-stakes single national_news claim stays insufficient_evidence AND would_support_if_single_source=False
    hs_single = "Governor Reyes arrested in Batangas City on November 29, 2026."
    u_hs_s = deterministic_understand(hs_single, as_of_date=date(2026, 11, 30))
    art_hs = _make_ev(
        "S1",
        "https://www.philstar.com/nation/2026/11/29/999/gov-reyes",
        "Governor Reyes arrested in Batangas City",
        "Governor Reyes was arrested in Batangas City on November 29, 2026.",
        pub_date="2026-11-29",
        tier="national_news",
        publisher="Philstar",
    )
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=evaluator.Assessment.model_validate({
        "verdict": "supported",
        "explanation": "Philstar reported arrest.",
        "raw_confidence": 0.9,
        "citations": [{"evidence_id": "S1", "relevance": "supporting", "quote": art_hs["snippet"]}],
    })))
    b3 = GeminiCallBudget(max_calls=2); b3.try_consume()
    res_hs = asyncio.run(evaluator.evaluate_claim(hs_single, [art_hs], budget=b3, understanding=u_hs_s, as_of_date=date(2026, 11, 30)))
    assert res_hs["verdict"] == "reported"
    assert "treat with caution" in res_hs["explanation"].lower()
    assert res_hs["would_support_if_single_source"] is False



def test_single_outlet_reported_guards(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    claim = "DPWH opened a new bypass bridge in Iloilo City on November 29, 2026."
    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
    good = _make_ev("S1", "https://www.philstar.com/nation/2026/11/29/1/bridge", "DPWH opens Iloilo City bypass bridge",
                    "DPWH opened a new bypass bridge in Iloilo City on November 29, 2026.",
                    pub_date="2026-11-29", tier="national_news", publisher="Philstar")
    blog = _make_ev("S1", "https://someblog.example.com/bridge", "DPWH opens Iloilo City bypass bridge",
                    "DPWH opened a new bypass bridge in Iloilo City on November 29, 2026.",
                    pub_date="2026-11-29", tier="unknown", publisher="Some Blog")

    def run(ev, verdict="supported", relevance="supporting"):
        monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=evaluator.Assessment.model_validate({
            "verdict": verdict, "explanation": "x", "raw_confidence": 0.9,
            "citations": [{"evidence_id": "S1", "relevance": relevance, "quote": ev[0]["snippet"]}],
        })))
        b = GeminiCallBudget(max_calls=2); b.try_consume()
        return asyncio.run(evaluator.evaluate_claim(claim, ev, budget=b, understanding=u, as_of_date=date(2026, 11, 30)))

    assert run([good])["verdict"] == "reported"
    assert run([blog])["verdict"] != "reported"
    # No supporting article at all -> never reported
    assert run([good], verdict="insufficient_evidence", relevance="contextual")["verdict"] != "reported"
