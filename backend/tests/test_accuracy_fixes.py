"""Regression tests for the real-claim accuracy fixes (see .claude/plans/implementation-plan.md).

Covers: person aliases (VP Sara), titles as non-required entities, contradicting details kept as
'conflict', Tagalog 'may' not parsed as a month, directional place containment, publisher-diverse
evidence selection, the 3-call Gemini budget, and substantive quote grounding.
"""
import asyncio
from datetime import date
from unittest.mock import AsyncMock

from config import settings
from services import evaluator
from services.budget import GeminiCallBudget
from services.claim_understanding import ClaimType, deterministic_understand, resolve_temporal_expression
from services.entities import agencies_in, entity_matches, is_title, person_tokens, resolve_person
from services.gazetteer import compare_places, compare_places_with_fallback
from services.retrieval import score_relevance, select_diverse
from services.slot_comparison import (
    _compare_subjects,
    check_open_domain_anchors,
    compare_article_slots,
    deterministic_extract_article_slots,
)

TODAY = date(2026, 11, 30)


def _ev(idx, url, title, snippet, pub="2026-11-29", tier=None):
    from urllib.parse import urlparse
    from services.retrieval import source_tier_for_url

    return {
        "id": idx, "title": title, "source_url": url, "publisher": urlparse(url).hostname,
        "published_date": pub, "source_tier": tier or source_tier_for_url(url), "snippet": snippet,
        "source_type": "web_search", "relevance": "contextual",
    }


# ---------- entities ----------

def test_known_person_aliases_resolve_to_one_identity():
    for text in ["VP Sara", "Vice President Sara Duterte", "Sara Duterte", "Inday Sara", "VP Duterte"]:
        assert resolve_person(text)[0] == "sara_duterte", text
    assert resolve_person("Rodrigo Duterte")[0] == "rodrigo_duterte"
    assert resolve_person("PBBM")[0] == "ferdinand_marcos_jr"
    assert resolve_person("Sara Geronimo") is None


def test_titles_and_agencies():
    assert is_title("VP") and is_title("Sen.") and is_title("pangulong")
    assert not is_title("Sara")
    assert person_tokens("Vice President Sara Duterte Jr.") == {"sara", "duterte"}
    assert agencies_in("The Department of Health said") == {"doh"}
    assert agencies_in("who said that") == set()  # lowercase 'who' is not the WHO
    assert entity_matches("DOH", "The Department of Health confirmed the cases")
    assert not entity_matches("DOH", "DepEd confirmed the class suspension")


# ---------- subject comparison (the reported VP Sara bug) ----------

def _person_u(claim):
    u = deterministic_understand(claim, as_of_date=TODAY)
    return u.model_copy(update={"claim_type": ClaimType.PERSON_STATUS})


def test_vp_sara_matches_full_name_but_not_other_duterte():
    u = _person_u("VP Sara haharap sa impeachment")
    assert u.subject_person_id == "sara_duterte"
    for art in ["Sara Duterte", "VP Sara Duterte", "Vice President Sara Duterte", "VP Sara"]:
        assert _compare_subjects(u, {"subject": art}) == "match", art
    assert _compare_subjects(u, {"subject": "Rodrigo Duterte"}) == "mismatch"


def test_unknown_given_name_is_partial_not_mismatch():
    u = _person_u("Si Maria ay pumanaw na")
    u = u.model_copy(update={"subject": "Maria", "subject_person_id": "", "subject_canonical": ""})
    assert _compare_subjects(u, {"subject": "Maria Santos"}) in {"partial", "match"}


def test_gma_headline_is_kept_for_vp_sara_claim():
    claim = "VP Sara haharap sa impeachment"
    u = deterministic_understand(claim, as_of_date=TODAY)
    art = _ev("S1", "https://www.gmanetwork.com/news/sara", "Sara Duterte, haharap bilang testigo sa kaniyang impeachment trial",
              "Vice President Sara Duterte will personally testify at her impeachment trial in the Senate.")
    od = check_open_domain_anchors(claim, u, art)
    assert od["what"] == "match"
    comp = compare_article_slots(art, deterministic_extract_article_slots(art, TODAY), u, claim_text=claim, as_of_date=TODAY)
    assert comp["mismatch_slots"] == []
    assert comp["subject"] == "match"


# ---------- contradicting details are kept ----------

def test_opposite_outcome_and_number_become_conflict_not_discard():
    claim = "The Senate approved the rice tariff bill"
    u = deterministic_understand(claim, as_of_date=TODAY)
    art = _ev("S1", "https://www.rappler.com/x", "Senate rejected the rice tariff bill",
              "The Senate rejected the rice tariff bill on Monday.")
    comp = compare_article_slots(art, deterministic_extract_article_slots(art, TODAY), u, claim_text=claim, as_of_date=TODAY)
    assert comp["event_type"] == "conflict"
    assert comp["mismatch_slots"] == []

    claim2 = "NFA rice now costs 20 pesos per kilo in Manila"
    u2 = deterministic_understand(claim2, as_of_date=TODAY)
    art2 = _ev("S2", "https://www.philstar.com/y", "NFA rice price in Manila",
               "NFA rice now costs 45 pesos per kilo in Manila, the DA said.")
    comp2 = compare_article_slots(art2, deterministic_extract_article_slots(art2, TODAY), u2, claim_text=claim2, as_of_date=TODAY)
    assert comp2["event_type"] == "conflict"
    assert comp2["conflict_reason"] == "conflicting_number"


def test_opposite_outcome_on_unrelated_story_is_not_a_conflict():
    claim = "The Senate approved the rice tariff bill"
    u = deterministic_understand(claim, as_of_date=TODAY)
    art = _ev("S1", "https://www.rappler.com/z", "Court rejected bail plea", "A Manila court rejected the bail plea of a suspect.")
    od = check_open_domain_anchors(claim, u, art)
    assert od["what"] != "conflict"


def test_conflicting_articles_yield_contradicted(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    claim = "The Senate approved the rice tariff bill"
    q1 = "The Senate rejected the rice tariff bill on Monday."
    q2 = "Senators rejected the rice tariff bill in a vote on Monday."
    ev = [
        _ev("S1", "https://www.rappler.com/a", "Senate rejects rice tariff bill", q1),
        _ev("S2", "https://www.gmanetwork.com/b", "Rice tariff bill rejected by senators", q2 + " The measure now returns to committee."),
    ]
    mock = evaluator.Assessment.model_validate({
        "verdict": "contradicted", "explanation": "Both outlets report the bill was rejected.", "raw_confidence": 0.8,
        "citations": [
            {"evidence_id": "S1", "relevance": "contradicting", "quote": q1},
            {"evidence_id": "S2", "relevance": "contradicting", "quote": q2},
        ],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock))
    u = deterministic_understand(claim, as_of_date=TODAY)
    res = asyncio.run(evaluator.evaluate_claim(claim, ev, budget=GeminiCallBudget(3), understanding=u, as_of_date=TODAY))
    assert res["discarded"] == []
    assert res["verdict"] == "contradicted"


def test_multi_outlet_support_for_vp_sara_claim(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    claim = "VP Sara haharap sa impeachment"
    q1 = "Vice President Sara Duterte will face the impeachment court to refute the allegations."
    q2 = "VP Sara Duterte haharap sa impeachment trial sa Senado bilang testigo."
    ev = [
        _ev("S1", "https://www.manilatimes.net/a", "Duterte to face impeachment court", q1, pub="2026-11-30"),
        _ev("S2", "https://www.philstar.com/b", "VP Sara, haharap sa impeachment", q2, pub="2026-11-29"),
    ]
    mock = evaluator.Assessment.model_validate({
        "verdict": "supported", "explanation": "Two outlets report she will face the trial.", "raw_confidence": 0.8,
        "citations": [
            {"evidence_id": "S1", "relevance": "supporting", "quote": q1},
            {"evidence_id": "S2", "relevance": "supporting", "quote": q2},
        ],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock))
    u = deterministic_understand(claim, as_of_date=TODAY)
    res = asyncio.run(evaluator.evaluate_claim(claim, ev, budget=GeminiCallBudget(3), understanding=u, as_of_date=TODAY))
    assert res["discarded"] == []
    assert res["verdict"] == "supported"
    assert res["independent_support_count"] == 2


# ---------- dates and places ----------

def test_tagalog_may_is_not_a_month():
    assert resolve_temporal_expression("May 3 patay sa sunog sa Tondo", TODAY)[1] is None
    assert resolve_temporal_expression("May 3, 2026 fire in Tondo", TODAY)[1] == "2026-05-03"
    assert resolve_temporal_expression("noong May 3 may sunog", TODAY)[1] == "2026-05-03"
    assert resolve_temporal_expression("Mayo 3 sunog", TODAY)[1] == "2026-05-03"
    assert resolve_temporal_expression("Set. 5, 2026 rally", TODAY)[1] == "2026-09-05"
    assert resolve_temporal_expression("set 5 na", TODAY)[1] is None


def test_article_inside_claim_area_counts_as_place_match():
    assert compare_places("Cavite", "Bacoor")["status"] == "match"
    assert compare_places("Bacoor", "Cavite")["status"] == "contained"
    assert compare_places_with_fallback("Central Mindanao", "Cotabato City")["status"] == "match"


# ---------- selection ----------

def test_selection_caps_one_publisher_and_keeps_fact_checker():
    items = [_ev(f"P{i}", f"https://www.philstar.com/{i}", f"Story {i}", "text") for i in range(6)]
    items += [_ev(f"G{i}", f"https://www.gmanetwork.com/{i}", f"GMA {i}", "text") for i in range(3)]
    items += [_ev("V1", "https://verafiles.org/1", "Vera", "text"), _ev("A1", "https://news.abs-cbn.com/1", "ABS", "text")]
    for rank, it in enumerate(items):
        it["relevance_score"] = 10 - rank * 0.1
    picked = select_diverse(items, 5, max_per_group=2)
    hosts = [it["publisher"] for it in picked]
    assert len(picked) == 5
    assert hosts.count("www.philstar.com") <= 2
    assert "verafiles.org" in hosts


def test_relevance_prefers_matching_title_and_person():
    claim = "VP Sara haharap sa impeachment"
    u = deterministic_understand(claim, as_of_date=TODAY)
    good = _ev("S1", "https://www.gmanetwork.com/a", "Sara Duterte haharap sa impeachment", "Vice President Sara Duterte")
    weak = _ev("S2", "https://www.gmanetwork.com/b", "Rice prices rise", "Prices of rice rose in Manila.")
    assert score_relevance(good, claim, u, TODAY) > score_relevance(weak, claim, u, TODAY)


# ---------- LLM stage ----------

def test_three_call_budget_allows_validation_retry(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    ev = [_ev("S1", "https://www.rappler.com/a", "Title", "The fictional counter is twelve in this report.")]
    calls = []

    async def fake_model(claim, evidence, validation_feedback=None):
        calls.append(validation_feedback)
        quote = "a" if len(calls) == 1 else "The fictional counter is twelve in this report."
        return evaluator.Assessment.model_validate({
            "verdict": "insufficient_evidence", "explanation": "Only one report.", "raw_confidence": 0.5,
            "citations": [{"evidence_id": "S1", "relevance": "contextual", "quote": quote}],
        })

    monkeypatch.setattr(evaluator, "model_assessment", fake_model)
    budget = GeminiCallBudget(3)
    budget.try_consume()  # spent by claim understanding
    res = asyncio.run(evaluator.evaluate_claim("The counter is twelve", ev, budget=budget))
    assert len(calls) == 2
    assert "verbatim_quote" in calls[1]
    assert res["verdict"] == "insufficient_evidence"
    assert res["evaluation_method"] == "gemini"


def test_trivial_quotes_are_not_grounding():
    from services.evaluator import ValidationStageError, validate_assessment

    ev = [_ev("S1", "https://www.rappler.com/a", "Title", "A long article about something else entirely.")]
    bad = evaluator.Assessment.model_validate({
        "verdict": "supported", "explanation": "x", "raw_confidence": 0.5,
        "citations": [{"evidence_id": "S1", "relevance": "supporting", "quote": "a"}],
    })
    try:
        validate_assessment(bad, ev)
        raise AssertionError("expected rejection")
    except ValidationStageError as exc:
        assert exc.stage == "verbatim_quote"


# ---------- pasted news paragraphs ----------

def test_upcoming_partial_date_stays_in_the_future():
    upcoming = deterministic_understand("Personal na haharap si Vice President Sara Duterte sa impeachment trial sa Disyembre 4", TODAY)
    assert upcoming.resolved_date == "2026-12-04"
    assert deterministic_understand("DOH will open a clinic in Cebu on Dec 15", TODAY).resolved_date == "2026-12-15"
    # Past-tense claims and dates far ahead still resolve to the last occurrence.
    assert deterministic_understand("DOH launched clinic in Cebu Dec 15", TODAY).resolved_date == "2025-12-15"
    assert deterministic_understand("Rally sa Hunyo 5 sa Maynila", TODAY).resolved_date == "2026-06-05"


def test_upcoming_date_does_not_restrict_search_to_last_year():
    from services.retrieval import _tavily_time_params

    u = deterministic_understand("Haharap si VP Sara sa impeachment trial sa Disyembre 4", TODAY)
    assert _tavily_time_params(u, TODAY) == {}


def test_news_dateline_is_not_the_claim_place():
    from services.preprocessor import normalize_claim

    text = normalize_claim("MANILA, Philippines — Personal na haharap si Vice President Sara Duterte sa impeachment trial.")
    assert text.startswith("Personal na haharap")
    assert normalize_claim("BACOOR, Cavite (PNA) — Free rice was distributed.") == "Free rice was distributed."
    assert normalize_claim("COTABATO CITY — Gunmen shot dead a midwife.") == "Gunmen shot dead a midwife."
    assert normalize_claim("DOH - 5 new cases confirmed today") == "DOH - 5 new cases confirmed today"
    u = deterministic_understand(text, TODAY)
    assert u.slots.where == ""  # "sa Senate/impeachment" is an institution, not a place


def test_shared_quoted_statement_does_not_merge_independent_outlets():
    from services.verdict_rules import are_sources_dependent

    statement = '"The Vice President will personally appear before the impeachment court to refute all the allegations against her," the manifestation read.'
    a = _ev("S1", "https://www.gmanetwork.com/a", "Sara Duterte to testify at impeachment trial", "In a filing on Saturday, her lawyers said: " + statement)
    b = _ev("S2", "https://www.philstar.com/b", "VP Sara to face impeachment court on Dec. 4", "The defense team submitted a manifestation. " + statement)
    assert are_sources_dependent(a, b, claim_text="VP Sara haharap sa impeachment")[0] is False
    # Copied unquoted prose is still treated as one source.
    prose = "The defense panel said the Vice President would answer every allegation in person before the senator-judges next week."
    c = _ev("S3", "https://www.gmanetwork.com/c", "Defense plan", prose)
    d = _ev("S4", "https://www.philstar.com/d", "Defense strategy", prose)
    assert are_sources_dependent(c, d, claim_text="VP Sara haharap sa impeachment")[0] is True


def test_article_naming_the_claim_date_is_not_a_date_mismatch():
    claim = "Haharap si VP Sara sa impeachment trial sa Disyembre 4"
    u = deterministic_understand(claim, TODAY)
    art = _ev("S1", "https://news.abs-cbn.com/a", "Palace weighs in on Sara Duterte testifying",
              "Malacanang on November 29 said it hopes the Vice President's appearance on Dec. 4 will not be drama.", pub="2026-11-30")
    comp = compare_article_slots(art, deterministic_extract_article_slots(art, TODAY), u, claim_text=claim, as_of_date=TODAY)
    assert comp["date"] == "match"
    assert "date" not in comp["mismatch_slots"]


def test_high_stakes_follows_policy_not_model_flag():
    assert deterministic_understand("Haharap si VP Sara sa impeachment trial", TODAY).is_high_stakes is False
    assert deterministic_understand("Sara Duterte was arrested by the PNP", TODAY).is_high_stakes is True


def test_anchor_query_is_english_leaning_and_dated():
    from services.claim_understanding import build_anchor_query
    from services.preprocessor import normalize_claim

    claim = normalize_claim("MANILA, Philippines — Personal na haharap si Vice President Sara Duterte sa kanyang "
                            "impeachment trial sa Disyembre 4 matapos magsumite ang kanyang legal team.")
    query = build_anchor_query(claim, deterministic_understand(claim, TODAY))
    assert query.startswith("Sara Duterte")
    assert "impeachment" in query and "December 4" in query and "testify" in query
    assert "haharap" not in query and "MANILA" not in query


def test_repeated_same_stance_citation_is_merged(monkeypatch):
    import httpx
    import json as _json

    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    body = {
        "verdict": "supported", "explanation": "Reported.", "raw_confidence": 0.7, "article_slots": [],
        "citations": [
            {"evidence_id": "S1", "relevance": "supporting", "quote": "Sara Duterte will testify on December 4."},
            {"evidence_id": "S1", "relevance": "supporting", "quote": "the Vice President will take the witness stand"},
        ],
    }
    orig = httpx.AsyncClient

    def respond(request):
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": _json.dumps(body)}]}}]})

    monkeypatch.setattr(evaluator.httpx, "AsyncClient", lambda **kw: orig(transport=httpx.MockTransport(respond), **kw))
    ev = [_ev("S1", "https://www.gmanetwork.com/a", "Sara to testify",
              "Sara Duterte will testify on December 4. Sources said the Vice President will take the witness stand.")]
    assessment = asyncio.run(evaluator.model_assessment("Sara Duterte will testify on December 4", ev))
    assert [c.evidence_id for c in assessment.citations] == ["S1"]
    evaluator.validate_assessment(assessment, ev)
