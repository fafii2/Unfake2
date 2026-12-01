"""Tests for Phase E: PSA PSGC gazetteer, grounded slot extraction, slot comparison, and pre-evaluator filtering."""
import asyncio
import json
from datetime import date
from unittest.mock import AsyncMock
import httpx
import pytest

from config import settings
from services import evaluator
from services.claim_understanding import deterministic_understand, understand_claim


def test_gazetteer_normalizes_bacoor_aliases_hierarchy_and_ambiguous_san_jose():
    from services.gazetteer import compare_places, resolve_place

    p1 = resolve_place("Bacoor")
    p2 = resolve_place("Bacoor City")
    p3 = resolve_place("Bacoor, Cavite")
    assert p1["status"] == "resolved"
    assert p1["code"] == p2["code"] == p3["code"]
    assert compare_places("Bacoor", "Bacoor, Cavite")["status"] == "match"

    # Broader article place (Cavite province) vs narrower claim (Bacoor) -> contained (weak), not match
    contained = compare_places("Bacoor", "Cavite")
    assert contained["status"] == "contained"

    # Same-level different places -> mismatch
    assert compare_places("Laguna", "Pampanga")["status"] == "mismatch"
    assert compare_places("Davao City", "Cebu City")["status"] == "mismatch"

    # Shared municipality name without province -> ambiguous -> unknown
    sj = resolve_place("San Jose")
    assert sj["status"] == "ambiguous"
    assert compare_places("San Jose", "San Jose, Occidental Mindoro")["status"] == "unknown"
    assert compare_places("San Jose, Occidental Mindoro", "San Jose, Occidental Mindoro")["status"] == "match"
    assert compare_places("San Jose, Occidental Mindoro", "San Jose, Nueva Ecija")["status"] == "mismatch"


def test_gazetteer_followups_aliases_accents_and_barangay_only():
    from services.gazetteer import compare_places, resolve_place

    assert resolve_place("Naga City")["status"] == "ambiguous"
    assert compare_places("Naga City", "Naga City, Camarines Sur")["status"] == "unknown"
    assert compare_places("Metro Manila", "NCR")["status"] == "match"
    assert compare_places("QC", "Quezon City")["status"] == "match"
    assert compare_places("GenSan", "General Santos")["status"] == "match"
    assert compare_places("CDO", "Cagayan de Oro")["status"] == "match"
    assert compare_places("City of Bacoor", "Bacoor")["status"] == "match"
    assert compare_places("Parañaque", "Paranaque")["status"] == "match"
    assert compare_places("Las Piñas", "Las Pinas")["status"] == "match"
    assert compare_places("Dasmariñas", "Dasmarinas")["status"] == "match"

    # Barangay-only claims must resolve to unknown
    for brgy in ("Barangay Bagong Silang", "Brgy. San Antonio", "Brgy. San Jose", "Bgy. Poblacion"):
        assert resolve_place(brgy)["status"] == "unknown"


def test_hallucinated_slot_span_becomes_unknown(monkeypatch):
    from services.budget import GeminiCallBudget
    from services.slot_comparison import extract_article_slots_batch

    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake-gemini")
    article = {
        "id": "S1",
        "title": "Community health check in Iloilo",
        "publisher": "pna.gov.ph",
        "source_url": "https://pna.gov.ph/test-1",
        "published_date": "2026-11-10",
        "snippet": "Local officials held a public health checkup on November 10, 2026.",
    }

    # Gemini hallucinates "Bacoor, Cavite" and "free rice" which do NOT appear in the article text
    def respond(request):
        body = {
            "articles": [
                {
                    "evidence_id": "S1",
                    "place": "Bacoor, Cavite",
                    "place_span": "Bacoor, Cavite",
                    "event_date": "2026-11-10",
                    "event_date_span": "November 10, 2026",
                    "date_kind": "happened",
                    "event_type": "distribution:rice",
                    "event_type_span": "free rice distribution",
                    "subject": "",
                    "subject_span": "",
                }
            ]
        }
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(body)}]}}]})

    orig = httpx.AsyncClient
    monkeypatch.setattr(
        "services.slot_comparison.httpx.AsyncClient",
        lambda **kwargs: orig(transport=httpx.MockTransport(respond), **kwargs),
    )

    u = asyncio.run(understand_claim("Free rice in Bacoor on November 10, 2026", as_of_date=date(2026, 11, 30)))
    extracted = asyncio.run(
        extract_article_slots_batch([article], u, budget=GeminiCallBudget(max_calls=2), as_of_date=date(2026, 11, 30))
    )
    slots = extracted["S1"]
    assert slots["place"] == "unknown"
    assert slots["event_type"] == "unknown"
    assert slots["event_date"] == "2026-11-10"  # span "November 10, 2026" is verbatim in snippet!


def test_wrong_place_wrong_year_wrong_event_all_discarded_zero_gemini_eval_calls(monkeypatch):
    from services.slot_comparison import filter_articles_by_slots

    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake-gemini")
    fake_eval = AsyncMock(side_effect=AssertionError("Evaluator Gemini must not be called when all articles are discarded"))
    monkeypatch.setattr(evaluator, "model_assessment", fake_eval)

    cases = [
        (
            "Nagpamigay ng libreng binhi sa Laguna kahapon.",
            [{
                "id": "S1",
                "title": "Libreng binhi ipinamigay sa Pampanga",
                "publisher": "gmanetwork.com",
                "source_url": "https://gmanetwork.com/pampanga-binhi",
                "published_date": "2026-11-29",
                "source_tier": "national_news",
                "snippet": "Nagpamigay ng libreng binhi sa San Fernando, Pampanga noong Nobyembre 29, 2026.",
            }],
            "place",
        ),
        (
            "Nakatakda ang libreng sakay sa Cebu City sa buong buwan ng Nobyembre.",
            [{
                "id": "S1",
                "title": "Libreng sakay program operates in Cebu City in November 2023",
                "publisher": "pna.gov.ph",
                "source_url": "https://pna.gov.ph/cebu-2023",
                "published_date": "2023-11-08",
                "source_tier": "official_lgu",
                "snippet": "Nakatakda ang libreng sakay sa Cebu City sa buong buwan ng Nobyembre 2023.",
            }],
            "date",
        ),
        (
            "Bacoor Cavite nagbigay ng libreng laptop sa Nov 14, 2026",
            [{
                "id": "S1",
                "title": "Bacoor Cavite conducts community vaccination drive on Nov 14, 2026",
                "publisher": "gmanetwork.com",
                "source_url": "https://gmanetwork.com/bacoor-vax",
                "published_date": "2026-11-14",
                "source_tier": "national_news",
                "snippet": "Bacoor, Cavite held a flu vaccination drive on November 14, 2026.",
            }],
            "event_type",
        ),
    ]

    from services.budget import GeminiCallBudget
    for claim, ev, expected_reason_slot in cases:
        u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
        b1 = GeminiCallBudget(max_calls=2)
        b1.try_consume()
        filtered = asyncio.run(filter_articles_by_slots(ev, u, budget=b1, as_of_date=date(2026, 11, 30)))
        assert filtered["kept"] == []
        assert len(filtered["discarded"]) == 1
        assert expected_reason_slot in filtered["discarded"][0]["mismatch_slots"]

        b2 = GeminiCallBudget(max_calls=2)
        b2.try_consume()
        res = asyncio.run(evaluator.evaluate_claim(claim, ev, budget=b2, understanding=u, as_of_date=date(2026, 11, 30)))
        assert res["verdict"] == "insufficient_evidence"
        assert len(res["discarded"]) == 1
        assert not fake_eval.called


def test_comelec_october_2026_false_contradiction_regression(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake-gemini")
    fake_eval = AsyncMock(side_effect=AssertionError("Irrelevant old Comelec article must be discarded before Gemini"))
    monkeypatch.setattr(evaluator, "model_assessment", fake_eval)

    claim = "Comelec opened voter registration in Manila on October 1, 2026."
    unrelated_comelec = [{
        "id": "S1",
        "title": "Comelec ends voter registration for 2025 elections in Cebu City",
        "publisher": "rappler.com",
        "source_url": "https://rappler.com/comelec-2025-cebu",
        "published_date": "2024-09-30",
        "source_tier": "national_news",
        "snippet": "Comelec closed voter registration in Cebu City on September 30, 2024 ahead of the 2025 polls.",
    }]
    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
    from services.budget import GeminiCallBudget
    b = GeminiCallBudget(max_calls=2)
    b.try_consume()
    res = asyncio.run(evaluator.evaluate_claim(claim, unrelated_comelec, budget=b, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res["verdict"] == "insufficient_evidence"
    assert res["discarded"]
    assert not fake_eval.called


def test_broader_place_contained_cannot_support_claim_alone(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake-gemini")
    claim = "Libreng bigas sa Bacoor noong Nov 14, 2026."
    cavite_only = [{
        "id": "S1",
        "title": "Cavite provincial relief distributes free rice on Nov 14, 2026",
        "publisher": "pna.gov.ph",
        "source_url": "https://pna.gov.ph/cavite-rice-nov-14",
        "published_date": "2026-11-14",
        "source_tier": "official_lgu",
        "snippet": "The provincial government of Cavite distributed free rice across several towns on November 14, 2026.",
    }]
    mock_supported = evaluator.Assessment.model_validate({
        "verdict": "supported",
        "explanation": "Cavite distributed free rice on November 14, 2026.",
        "raw_confidence": 0.8,
        "citations": [{"evidence_id": "S1", "relevance": "supporting", "quote": cavite_only[0]["snippet"]}],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_supported))

    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
    from services.budget import GeminiCallBudget
    b = GeminiCallBudget(max_calls=2)
    b.try_consume()
    res = asyncio.run(evaluator.evaluate_claim(claim, cavite_only, budget=b, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res["slot_comparisons"]["S1"]["place"] == "contained"
    assert res["verdict"] == "insufficient_evidence"


def test_announced_vs_happened_distinguished_and_cannot_falsely_support(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake-gemini")
    claim = "LTFRB implemented a ₱5 bus fare hike in Batangas on November 10, 2026."
    proposed_only = [{
        "id": "S1",
        "title": "Bus operators propose fare hike in Batangas",
        "publisher": "pna.gov.ph",
        "source_url": "https://pna.gov.ph/batangas-fare-proposal",
        "published_date": "2026-11-10",
        "source_tier": "official_lgu",
        "snippet": "Provincial bus operators proposed a ₱5 fare hike in Batangas on November 10, 2026, awaiting LTFRB review.",
    }]
    mock_supported = evaluator.Assessment.model_validate({
        "verdict": "supported",
        "explanation": "Operators proposed a fare hike.",
        "raw_confidence": 0.7,
        "citations": [{"evidence_id": "S1", "relevance": "supporting", "quote": proposed_only[0]["snippet"]}],
    })
    monkeypatch.setattr(evaluator, "model_assessment", AsyncMock(return_value=mock_supported))

    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
    from services.budget import GeminiCallBudget
    b = GeminiCallBudget(max_calls=2)
    b.try_consume()
    res = asyncio.run(evaluator.evaluate_claim(claim, proposed_only, budget=b, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res["slot_comparisons"]["S1"]["date_kind_match"] == "announced_vs_happened"
    assert res["verdict"] == "insufficient_evidence"


def test_surname_only_person_status_ignores_article_about_different_person(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake-gemini")
    fake_eval = AsyncMock(side_effect=AssertionError("Article about Imee Marcos must be discarded for Marcos patay na"))
    monkeypatch.setattr(evaluator, "model_assessment", fake_eval)

    claim = "Marcos patay na"
    other_marcos = [{
        "id": "S1",
        "title": "Senator Imee Marcos speaks at Senate hearing on Nov 29, 2026",
        "publisher": "pna.gov.ph",
        "source_url": "https://pna.gov.ph/imee-marcos-nov-29",
        "published_date": "2026-11-29",
        "source_tier": "official_lgu",
        "snippet": "Senator Imee Marcos attended a Senate committee hearing on November 29, 2026.",
    }]
    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
    from services.budget import GeminiCallBudget
    b = GeminiCallBudget(max_calls=2)
    b.try_consume()
    res = asyncio.run(evaluator.evaluate_claim(claim, other_marcos, budget=b, understanding=u, as_of_date=date(2026, 11, 30)))
    assert res["verdict"] == "insufficient_evidence"
    assert res["discarded"]
    assert not fake_eval.called


def test_date_ranges_and_recurring_programs_no_three_day_bleed():
    from services.slot_comparison import compare_article_slots, deterministic_extract_article_slots

    # Explicit range "Nov 10 to 14, 2026": inside matches, 1 day outside (Nov 15) MUST mismatch!
    range_art = {
        "id": "S1",
        "title": "Free medical mission in Cebu City from Nov 10 to 14, 2026",
        "publisher": "doh.gov.ph",
        "source_url": "https://doh.gov.ph/cebu-mission",
        "published_date": "2026-11-10",
        "snippet": "DOH holds a free medical mission in Cebu City from Nov 10 to 14, 2026.",
    }
    ext_range = deterministic_extract_article_slots(range_art, as_of_date=date(2026, 11, 30))
    u_inside = deterministic_understand("DOH held a free medical mission in Cebu City on November 12, 2026.", as_of_date=date(2026, 11, 30))
    u_outside = deterministic_understand("DOH held a free medical mission in Cebu City on November 15, 2026.", as_of_date=date(2026, 11, 30))
    assert compare_article_slots(range_art, ext_range, u_inside, as_of_date=date(2026, 11, 30))["date"] == "match"
    assert compare_article_slots(range_art, ext_range, u_outside, as_of_date=date(2026, 11, 30))["date"] == "mismatch"

    # Upper-bounded "hanggang Nov 30, 2026"
    until_art = {
        "id": "S2",
        "title": "Comelec voter registration extended hanggang Nov 30, 2026",
        "publisher": "comelec.gov.ph",
        "source_url": "https://comelec.gov.ph/ext",
        "published_date": "2026-11-20",
        "snippet": "Comelec voter registration runs in Manila hanggang Nov 30, 2026.",
    }
    ext_until = deterministic_extract_article_slots(until_art, as_of_date=date(2026, 11, 30))
    u_before = deterministic_understand("Comelec held voter registration in Manila on November 28, 2026.", as_of_date=date(2026, 11, 30))
    u_after = deterministic_understand("Comelec held voter registration in Manila on December 2, 2026.", as_of_date=date(2026, 11, 30))
    assert compare_article_slots(until_art, ext_until, u_before, as_of_date=date(2026, 11, 30))["date"] == "match"
    assert compare_article_slots(until_art, ext_until, u_after, as_of_date=date(2026, 11, 30))["date"] == "mismatch"

    # Recurring weekday schedule "every Saturday from June 7 to 28, 2025": Saturday matches, Sunday mismatches!
    recur_art = {
        "id": "S3",
        "title": "DSWD Saturday cash aid in June 2025",
        "publisher": "dswd.gov.ph",
        "source_url": "https://dswd.gov.ph/sched",
        "published_date": "2025-06-05",
        "snippet": "DSWD conducts student cash aid every Saturday from June 7 to 28, 2025.",
    }
    ext_recur = deterministic_extract_article_slots(recur_art, as_of_date=date(2026, 11, 30))
    u_sat = deterministic_understand("DSWD gave student cash aid on June 14, 2025.", as_of_date=date(2026, 11, 30))
    u_sun = deterministic_understand("DSWD gave student cash aid on June 15, 2025.", as_of_date=date(2026, 11, 30))
    assert compare_article_slots(recur_art, ext_recur, u_sat, as_of_date=date(2026, 11, 30))["date"] == "match"
    assert compare_article_slots(recur_art, ext_recur, u_sun, as_of_date=date(2026, 11, 30))["date"] == "mismatch"


def test_categorical_slots_use_enum_in_gemini_schema_and_count_off_taxonomy():
    from services.slot_comparison import (
        BatchArticleSlotsSchema,
        EventTypeEnum,
        ExtractedArticleSlot,
        _validate_extracted_slot,
    )

    schema = BatchArticleSlotsSchema.model_json_schema()
    slot_def = schema["$defs"]["ProviderExtractedArticleSlot"]["properties"] if "ProviderExtractedArticleSlot" in schema.get("$defs", {}) else schema["$defs"]["ExtractedArticleSlot"]["properties"]
    assert "$ref" in slot_def["event_type"] or "enum" in slot_def["event_type"]
    eval_schema = evaluator.ProviderAssessment.model_json_schema()
    assert "$defs" in eval_schema and "EventTypeEnum" in eval_schema["$defs"]
    assert "distribution:rice" in eval_schema["$defs"]["EventTypeEnum"]["enum"]
    assert "unknown" in eval_schema["$defs"]["EventTypeEnum"]["enum"]

    evaluator.reset_validation_rejection_counters()
    art = {
        "id": "S1",
        "title": "Local health mission in Cebu City",
        "snippet": "Community health mission held in Cebu City.",
    }
    raw_slot = ExtractedArticleSlot(
        evidence_id="S1",
        event_type="unrecognized:custom_label",
        event_type_span="health mission",
    )
    validated = _validate_extracted_slot(raw_slot, art, date(2026, 11, 30))
    assert validated["event_type"] in {e.value for e in EventTypeEnum}
    assert evaluator.get_validation_rejection_counters()["off_taxonomy_event_type"] == 1


def test_informal_regions_foreign_places_and_open_domain_anchors():
    from datetime import date
    from services.claim_understanding import deterministic_understand
    from services.gazetteer import compare_places_with_fallback
    from services.slot_comparison import compare_article_slots, deterministic_extract_article_slots

    # Priority 2: Informal regions & foreign places
    assert compare_places_with_fallback("Central Mindanao", "Central Mindanao")["status"] == "match"
    assert compare_places_with_fallback("Central Mindanao", "Central Luzon")["status"] in {"unknown", "mismatch"}
    assert compare_places_with_fallback("Central Mindanao", "Central Luzon")["status"] != "match"
    assert compare_places_with_fallback("Central Mindanao", "Cotabato City")["status"] in {"match", "contained"}
    assert compare_places_with_fallback("The Hague", "The Hague, Netherlands")["status"] in {"match", "contained"}
    assert compare_places_with_fallback("The Hague", "Manila")["status"] == "unknown"
    # Ambiguous place name must stay ambiguous (no fallback override)
    ambig = compare_places_with_fallback("San Jose", "unknown", article_text="Incident happened in San Jose.")
    assert ambig["claim"]["status"] == "ambiguous"
    assert ambig["status"] == "unknown"

    # Priority 3: Open-domain anchors on non-template headline
    claim = "Midwife slain, nurse injured in gun attacks in Central Mindanao"
    u = deterministic_understand(claim, as_of_date=date(2026, 11, 30))
    good_art = {
        "id": "S1",
        "title": "Midwife slain, nurse injured in Central Mindanao gun attacks",
        "publisher": "philstar.com",
        "source_url": "https://www.philstar.com/nation/2026/11/30/2573700/midwife-slain-nurse-injured-central-mindanao-gun-attacks",
        "published_date": "2026-11-30",
        "snippet": "COTABATO CITY — A midwife was slain and a nurse was injured in separate gun attacks in Central Mindanao.",
    }
    ext_good = deterministic_extract_article_slots(good_art, as_of_date=date(2026, 11, 30))
    comp_good = compare_article_slots(good_art, ext_good, u, claim_text=claim, as_of_date=date(2026, 11, 30))
    assert comp_good["place"] == "match"
    assert comp_good["event_type"] == "match"
    assert comp_good["subject"] == "match"
    assert comp_good["mismatch_slots"] == []

    # Opposite outcome on the same story is a contradiction candidate ("conflict"), kept for evaluation
    opp_art = {
        "id": "S2",
        "title": "Midwife unharmed after gun attack in Central Mindanao",
        "publisher": "rappler.com",
        "source_url": "https://www.rappler.com/nation/2026/11/30/midwife-unharmed",
        "published_date": "2026-11-30",
        "snippet": "A midwife escaped unharmed while police checked the Central Mindanao report.",
    }
    ext_opp = deterministic_extract_article_slots(opp_art, as_of_date=date(2026, 11, 30))
    comp_opp = compare_article_slots(opp_art, ext_opp, u, claim_text=claim, as_of_date=date(2026, 11, 30))
    assert comp_opp["event_type"] == "conflict"
    assert comp_opp["conflict_reason"] == "opposite_outcome"
    assert "event_type" not in comp_opp["mismatch_slots"]
    assert "conflicting_detail" in comp_opp["blocking_reasons"]

    # Compound multi-place claim matches when both places appear in article lead (even if body mentions another city later)
    lead_art = {
        "id": "S3",
        "title": "Midwife slain, nurse injured in Central Mindanao gun attacks",
        "publisher": "philstar.com",
        "source_url": "https://www.philstar.com/nation/2026/11/30/2573700/midwife-slain-nurse-injured-central-mindanao-gun-attacks",
        "published_date": "2026-11-30",
        "snippet": (
            "COTABATO CITY — Gunmen shot dead a midwife and seriously wounded a nurse in separate attacks "
            "late Saturday, November 28, in Tacurong City and in Cotabato City. "
            + ("Background paragraph text about medical services. " * 12)
            + "Earlier she worked in Isulan, Sultan Kudarat province."
        ),
    }
    ext_lead = deterministic_extract_article_slots(lead_art, as_of_date=date(2026, 11, 30))
    assert ext_lead["place"].lower() in {"cotabato city", "tacurong city"}
    multi_cmp = compare_places_with_fallback("Tacurong City and Cotabato City", ext_lead["place"], article_text=lead_art["snippet"])
    assert multi_cmp["status"] == "match"
    partial_cmp = compare_places_with_fallback("Tacurong City, Cotabato City, and Marawi City", ext_lead["place"], article_text=lead_art["snippet"])
    assert partial_cmp["status"] == "contained"

    # PERSON_STATUS outside the 23 event templates (e.g. impeachment) uses open-domain what + strict subject
    imp_claim = "Sara Duterte haharap sa impeachment"
    u_imp = deterministic_understand(imp_claim, as_of_date=date(2026, 11, 30))
    imp_art = {
        "id": "S4",
        "title": "VP Sara Duterte says she will face impeachment trial",
        "publisher": "newsinfo.inquirer.net",
        "source_url": "https://newsinfo.inquirer.net/2349303/sara-duterte-impeachment",
        "published_date": "2026-11-30",
        "snippet": "Vice President Sara Duterte confirmed she is ready to face the Senate impeachment trial.",
    }
    ext_imp = deterministic_extract_article_slots(imp_art, as_of_date=date(2026, 11, 30))
    comp_imp = compare_article_slots(imp_art, ext_imp, u_imp, claim_text=imp_claim, as_of_date=date(2026, 11, 30))
    assert comp_imp["event_type"] == "match"
    assert comp_imp["subject"] == "match"
    assert comp_imp["weak_evidence"] is False



