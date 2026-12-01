"""Everyday claims: Taglish, typos, short text. Interpretation, search queries, grounded matching, kind-specific time rules."""
import asyncio
from datetime import date
from unittest.mock import AsyncMock

from config import settings
from services import evaluator
from services.budget import GeminiCallBudget
from services.claim_interpretation import (
    classify_kind,
    deterministic_canonical,
    ground_canonical,
    normalize_informal,
)
from services.claim_understanding import (
    ClaimType,
    GeminiClaimSchema,
    _merge_gemini_and_deterministic,
    deterministic_understand,
    finish_interpretation,
)

TODAY = date(2026, 12, 1)


def _ev(idx, url, title, snippet, pub="2026-11-30", tier=None):
    from urllib.parse import urlparse
    from services.retrieval import source_tier_for_url

    return {"id": idx, "title": title, "source_url": url, "publisher": urlparse(url).hostname, "published_date": pub,
            "source_tier": tier or source_tier_for_url(url), "snippet": snippet, "source_type": "web_search",
            "relevance": "contextual"}


# ---------- normalization, kinds, grounding ----------

def test_informal_text_is_normalized_without_changing_meaning():
    assert normalize_informal("no classes tommorow in cavite") == "no classes tomorrow in cavite"
    assert normalize_informal("Duterte naka kulong sa hague") == "Duterte nakulong sa hague"
    assert normalize_informal("Duterte nakakulong pa rin") == "Duterte nakulong pa rin"
    assert normalize_informal("wlang pasok bukas") == "walang pasok bukas"
    assert normalize_informal("Marcos nag resign na daw") == "Marcos nag-resign na daw"
    assert normalize_informal("sooo true tmrw") == "soo true tomorrow"
    assert normalize_informal("The Senate approved the bill.") == "The Senate approved the bill."  # untouched


def test_claim_kinds():
    assert classify_kind("no classes tomorrow in cavite", "event", resolved_date="2026-12-02") == "scheduled_announcement"
    assert classify_kind("walang pasok bukas sa Cavite", "event") == "scheduled_announcement"
    assert classify_kind("Duterte nakulong sa hague", "person_status", is_present_tense=True) == "ongoing_state"
    assert classify_kind("Marcos patay na", "person_status", is_present_tense=True) == "person_status"
    assert classify_kind("DOH is giving free vaccines now in Iloilo City", "event", is_present_tense=True) == "event"
    assert classify_kind("Rice is still P45 per kilo", "event", is_present_tense=True) == "ongoing_state"
    assert classify_kind("inflation was 3.2% in October", "statistic") == "statistic"


def test_canonical_rewrite_must_not_add_people_places_numbers_or_flip_meaning():
    original = "Duterte nakulong sa hague"
    assert ground_canonical("Former President Rodrigo Duterte is imprisoned in The Hague", original)
    assert not ground_canonical("Rodrigo Duterte is imprisoned in Manila", original)      # invented place
    assert not ground_canonical("Rodrigo Duterte is imprisoned for 5 years in The Hague", original)  # invented number
    assert not ground_canonical("Ferdinand Marcos is imprisoned in The Hague", original)  # invented person
    assert not ground_canonical("Rodrigo Duterte is not imprisoned in The Hague", original)  # flipped polarity
    assert not ground_canonical("x" * 301, original)
    # "no classes" -> "classes are suspended" changes the words but not the meaning
    assert ground_canonical("Classes are suspended in Cavite on December 2, 2026", "no classes tomorrow in cavite",
                            kind="scheduled_announcement")


def test_deterministic_interpretation_of_the_two_reported_claims():
    u = deterministic_understand(normalize_informal("no classes tommorow in cavite"), TODAY)
    assert u.claim_kind == "scheduled_announcement" and u.resolved_date == "2026-12-02"
    assert u.canonical_claim == "Classes are suspended in cavite on December 2, 2026" or "Classes are suspended" in u.canonical_claim
    assert any("class suspension" in q.lower() for q in u.queries) and len(u.queries) <= 3

    d = deterministic_understand(normalize_informal("Duterte naka kulong sa hague"), TODAY)
    assert d.claim_type == ClaimType.PERSON_STATUS and d.claim_kind == "ongoing_state"


def test_model_rewrite_is_accepted_when_grounded_and_dropped_when_not():
    text = "Duterte nakulong sa hague"
    base = deterministic_understand(text, TODAY)
    good = finish_interpretation(base, text, hint_canonical="Former President Rodrigo Duterte is imprisoned in The Hague",
                                 hint_kind="ongoing_state", hint_terms=["Duterte", "ICC detention", "The Hague"])
    assert good.canonical_source == "gemini" and good.claim_kind == "ongoing_state"
    assert good.key_terms[:2] == ["Duterte", "ICC detention"]
    assert any("imprisoned in The Hague" in q for q in good.queries) and len(good.queries) <= 3
    # a bare surname is settled by the interpretation ("Rodrigo"), as an assumption the user can edit
    assert good.subject_person_id == "rodrigo_duterte" and good.subject_ambiguous is False
    assert any(a.field == "subject" and "Edit 'Checked as'" in a.note for a in good.assumptions)

    bad = finish_interpretation(base, text, hint_canonical="Sara Duterte was arrested in Davao City for 9 years")
    assert bad.canonical_source != "gemini" and "Davao" not in bad.canonical_claim


def test_user_interpretation_override_is_used_and_marked():
    u = deterministic_understand("Duterte nakulong sa hague", TODAY)
    fixed = finish_interpretation(u, "Duterte nakulong sa hague", override="Sara Duterte is imprisoned in The Hague")
    assert fixed.canonical_source == "user" and fixed.canonical_claim == "Sara Duterte is imprisoned in The Hague"


def test_gemini_schema_accepts_old_and_new_payloads():
    old = {"claim_type": "event", "slots": {}, "queries": ["x y"]}
    assert GeminiClaimSchema.model_validate(old).claim_kind == "event"
    new = {**old, "canonical_claim": "Classes are suspended in Cavite", "claim_kind": "scheduled_announcement", "key_terms": ["class suspension"]}
    parsed = GeminiClaimSchema.model_validate(new)
    merged = _merge_gemini_and_deterministic(parsed, "no classes tomorrow in cavite", TODAY)
    assert merged.claim_kind == "scheduled_announcement" and merged.canonical_source == "gemini"


# ---------- grounded "same claim" confirmations ----------

def _assessment(citations, matches, verdict="supported"):
    return evaluator.Assessment.model_validate({"verdict": verdict, "explanation": "Reports confirm it.",
                                                "raw_confidence": 0.8, "citations": citations, "claim_matches": matches})


def _run(claim, understanding, evidence, assessment, monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=assessment))
    budget = GeminiCallBudget(3)
    budget.try_consume()
    return asyncio.run(evaluator.evaluate_claim(claim, evidence, budget=budget, understanding=understanding, as_of_date=TODAY))


def _detention_case():
    claim = "Duterte nakulong sa hague"
    u = finish_interpretation(deterministic_understand(claim, TODAY), claim,
                              hint_canonical="Former President Rodrigo Duterte is imprisoned in The Hague", hint_kind="ongoing_state")
    q1 = "Former President Rodrigo Duterte remains in ICC detention in The Hague as his trial begins."
    q2 = "Rodrigo Duterte is held at the ICC detention center in The Hague while awaiting the verdict."
    ev = [_ev("S1", "https://www.rappler.com/world/a", "Duterte in ICC jail", q1, pub="2026-11-20"),
          _ev("S2", "https://newsinfo.inquirer.net/2349/b", "Duterte faces ICC trial", q2, pub="2026-11-30")]
    cites = [{"evidence_id": "S1", "relevance": "supporting", "quote": q1}, {"evidence_id": "S2", "relevance": "supporting", "quote": q2}]
    return claim, u, ev, cites, q1, q2


def test_validated_model_confirmation_turns_unknown_into_match_for_taglish_claim(monkeypatch):
    claim, u, ev, cites, q1, q2 = _detention_case()
    plain = _run(claim, u, ev, _assessment(cites, []), monkeypatch)
    assert plain["verdict"] == "insufficient_evidence"  # words alone cannot connect "nakulong" with "detention"

    matches = [
        {"evidence_id": "S1", "same_subject": "yes", "subject_span": "Rodrigo Duterte", "same_event": "yes",
         "event_span": "remains in ICC detention", "same_place": "yes", "place_span": "The Hague"},
        {"evidence_id": "S2", "same_subject": "yes", "subject_span": "Rodrigo Duterte", "same_event": "yes",
         "event_span": "held at the ICC detention center", "same_place": "yes", "place_span": "in The Hague"},
    ]
    confirmed = _run(claim, u, ev, _assessment(cites, matches), monkeypatch)
    assert confirmed["verdict"] == "supported" and confirmed["independent_support_count"] == 2


def test_ungrounded_model_confirmation_is_ignored(monkeypatch):
    claim, u, ev, cites, q1, q2 = _detention_case()
    matches = [{"evidence_id": "S1", "same_event": "yes", "event_span": "is serving a life sentence", "same_place": "yes",
                "place_span": "The Hague"},
               {"evidence_id": "S2", "same_event": "yes", "event_span": "is serving a life sentence"}]
    result = _run(claim, u, ev, _assessment(cites, matches), monkeypatch)
    assert result["verdict"] == "insufficient_evidence"
    assert result["claim_matches"]["S1"]["event"] == "unclear" and result["claim_matches"]["S1"]["place"] == "yes"


def test_model_confirmation_never_overrides_a_code_detected_mismatch(monkeypatch):
    claim = "Duterte nakulong sa hague"
    u = finish_interpretation(deterministic_understand(claim, TODAY), claim,
                              hint_canonical="Rodrigo Duterte is imprisoned in The Hague", hint_kind="ongoing_state")
    q = "Sara Duterte remains in Davao City where she attended a Senate hearing in person."
    ev = [_ev("S1", "https://www.rappler.com/a", "Sara Duterte in Senate", q, pub="2026-11-30")]
    cites = [{"evidence_id": "S1", "relevance": "supporting", "quote": q}]
    matches = [{"evidence_id": "S1", "same_subject": "yes", "subject_span": "Sara Duterte", "same_event": "yes",
                "event_span": "remains in Davao City"}]
    result = _run(claim, u, ev, _assessment(cites, matches), monkeypatch)
    assert result["verdict"] != "supported"


# ---------- kind-specific time rules ----------

def test_ongoing_state_reports_stay_valid_for_30_days_not_7(monkeypatch):
    claim, u, ev, cites, q1, q2 = _detention_case()
    matches = [{"evidence_id": i, "same_subject": "yes", "subject_span": "Rodrigo Duterte", "same_event": "yes",
                "event_span": span, "same_place": "yes", "place_span": "The Hague"}
               for i, span in (("S1", "remains in ICC detention"), ("S2", "held at the ICC detention center"))]
    fresh = _run(claim, u, ev, _assessment(cites, matches), monkeypatch)
    assert fresh["verdict"] == "supported"  # S1 is 11 days old: fine for an ongoing state
    ev[0]["published_date"] = "2026-10-01"  # 61 days old
    ev[1]["published_date"] = "2026-10-02"
    stale = _run(claim, u, ev, _assessment(cites, matches), monkeypatch)
    assert stale["verdict"] == "insufficient_evidence"


def test_scheduled_announcement_window_around_the_target_date():
    from services.verdict_rules import is_article_stale

    claim = "no classes tomorrow in cavite"
    u = deterministic_understand(claim, TODAY)
    assert u.claim_kind == "scheduled_announcement" and u.resolved_date == "2026-12-02"
    for published, stale in [("2026-12-01", False), ("2026-11-30", False), ("2026-12-02", False), ("2026-12-03", False),
                             ("2026-12-05", True), ("2026-11-10", True)]:
        assert is_article_stale(_ev("S1", "https://www.gmanetwork.com/a", "t", "s", pub=published), u, as_of_date=TODAY,
                                claim_text=claim)[0] is stale, published


# ---------- search relevance and the API ----------

def test_class_announcement_search_drops_off_topic_cavite_news():
    from services.retrieval import _filter_low_anchor_overlap

    claim = "no classes tomorrow in cavite"
    u = deterministic_understand(claim, TODAY)
    items = [
        _ev("S1", "https://www.gmanetwork.com/a", "Class suspensions on Wednesday, December 2, 2026", "Walang pasok in Cavite and Laguna"),
        _ev("S2", "https://www.manilatimes.net/b", "Cavite shooting leaves two dead", "Police said the Cavite suspects fled."),
    ]
    kept, dropped = _filter_low_anchor_overlap(claim, items, u)
    assert [i["id"] for i in kept] == ["S1"]
    assert dropped[0]["reason"] == "off_topic_for_announcement"


def test_api_reports_how_it_read_the_claim_and_explains_a_missing_announcement(client):
    data = client.post("/api/v1/verify", json={"claim": "no classes tommorow in cavite", "input_type": "text"}).json()
    assert data["status"] == "completed"
    assert data["claim_kind"] == "scheduled_announcement"
    assert data["interpreted_claim"].startswith("Classes are suspended in")
    assert data["interpretation_source"] == "deterministic"
    assert data["verdict"] == "insufficient_evidence"
    assert "No announcement matching" in data["explanation"] and "official pages" in data["explanation"]


def test_api_interpretation_override_round_trip(client):
    data = client.post("/api/v1/verify", json={"claim": "Duterte nakulong sa hague", "input_type": "text",
                                              "claim_interpretation_override": "Rodrigo Duterte is imprisoned in The Hague"}).json()
    assert data["interpreted_claim"] == "Rodrigo Duterte is imprisoned in The Hague"
    assert data["interpretation_source"] == "user"
    assert client.post("/api/v1/verify", json={"claim": "Duterte nakulong sa hague", "input_type": "text",
                                              "claim_interpretation_override": "x" * 301}).status_code == 422


def test_roundup_with_a_dateline_only_snippet_is_always_read_in_full_for_announcements():
    from services.retrieval import _needs_full_text, _token_hit

    u = deterministic_understand("class suspension in manila december 1", TODAY)
    roundup = _ev("S1", "https://newsinfo.inquirer.net/1", "WALANG PASOK: Class suspensions on Tuesday, Dec. 1",
                  "MANILA, Philippines — Classes are suspended in parts of the country on Tuesday, December 1.")
    assert _needs_full_text(roundup, u)  # the dateline "MANILA" must not count as the per-city list
    ordinary = _ev("S2", "https://www.philstar.com/2", "Heat index hits 3 areas", "Manila December 1 heat index.")
    assert not _needs_full_text(ordinary, u)
    assert _token_hit("suspension", "class suspensions on tuesday") and _token_hit("classes", "no class today")
    assert not _token_hit("suspension", "suspect arrested")


def test_alias_expansion_in_the_rewrite_is_not_an_invented_person():
    assert ground_canonical("The PNP assures security for Vice President Sara Duterte", "pnp nag assure ng security para kay vp sara")
    assert not ground_canonical("The PNP assures security for Vice President Imee Marcos", "pnp nag assure ng security para kay vp sara")
