"""Tests for Phase B: claim understanding, date resolution, ambiguity, and query synthesis."""
import asyncio
import json
from datetime import date
import httpx
import pytest

from config import settings
from services import retrieval


def test_deterministic_understanding_extracts_slots_and_queries():
    from services.claim_understanding import ClaimType, understand_claim

    result = asyncio.run(
        understand_claim(
            "Libreng bigas sa Bacoor Cavite Nov 14",
            as_of_date=date(2026, 11, 30),
        )
    )
    assert result.method == "deterministic"
    assert result.claim_type == ClaimType.EVENT
    assert "Bacoor" in result.slots.where
    assert result.resolved_date == "2026-11-14"
    assert 2 <= len(result.queries) <= 3
    assert all(1 <= len(q) <= 400 for q in result.queries)
    assert any("Bacoor" in q for q in result.queries)
    assert any("2026" in q or "Nov" in q for q in result.queries)


def test_partial_and_relative_dates_resolve_against_as_of_date():
    from services.claim_understanding import understand_claim

    as_of = date(2026, 11, 30)

    nov14 = asyncio.run(understand_claim("Libreng bigas sa Bacoor Nov 14", as_of_date=as_of))
    assert nov14.resolved_date == "2026-11-14"
    assert any(a.field == "when" and a.resolved == "2026-11-14" for a in nov14.assumptions)

    dec15 = asyncio.run(understand_claim("DOH launched clinic in Cebu Dec 15", as_of_date=as_of))
    assert dec15.resolved_date == "2025-12-15"

    yesterday = asyncio.run(understand_claim("Nagpamigay ng binhi sa Laguna kahapon", as_of_date=as_of))
    assert yesterday.resolved_date == "2026-11-29"
    assert any(a.field == "when" and a.resolved == "2026-11-29" for a in yesterday.assumptions)


def test_which_marcos_ambiguity_recorded_and_disambiguated():
    from services.claim_understanding import ClaimType, understand_claim

    ambiguous = asyncio.run(understand_claim("Marcos patay na", as_of_date=date(2026, 11, 30)))
    assert ambiguous.claim_type == ClaimType.PERSON_STATUS
    assert ambiguous.subject_ambiguous is True
    assert ambiguous.is_high_stakes is True
    subject_assumptions = [a for a in ambiguous.assumptions if a.field == "subject"]
    assert subject_assumptions
    assert subject_assumptions[0].ambiguous is True
    assert any("Ferdinand Marcos Jr." in c for c in subject_assumptions[0].candidates)
    assert any("Ferdinand Marcos Sr." in c for c in subject_assumptions[0].candidates)
    assert len(ambiguous.opposite_queries) >= 1
    assert all(len(q) <= 400 for q in ambiguous.queries + ambiguous.opposite_queries)

    explicit = asyncio.run(understand_claim("President Ferdinand Marcos Jr. patay na", as_of_date=date(2026, 11, 30)))
    assert explicit.claim_type == ClaimType.PERSON_STATUS
    assert explicit.subject_ambiguous is False


def test_overlength_claim_synthesizes_queries_under_400_chars_for_tavily(monkeypatch):
    from services.claim_understanding import understand_claim

    long_claim = (
        "Forwarded from a neighborhood chat with lots of filler text. " * 30
        + "DOH launched a vaccination drive in Iloilo City on November 10, 2026. "
        + "Additional repeated reminder text about clinics and forms. " * 25
    )
    assert len(long_claim) > 1500

    understanding = asyncio.run(understand_claim(long_claim, as_of_date=date(2026, 11, 30)))
    assert 2 <= len(understanding.queries) <= 3
    assert all(1 <= len(q) <= 400 for q in understanding.queries)
    assert any("Iloilo" in q for q in understanding.queries)

    monkeypatch.setattr(settings, "SEARCH_API_KEY", "fake-tavily")
    sent_queries = []

    def respond(request):
        body = json.loads(request.content)
        sent_queries.append(body["query"])
        assert len(body["query"]) <= 400
        return httpx.Response(200, json={"results": []})

    orig = httpx.AsyncClient
    monkeypatch.setattr(
        retrieval.httpx,
        "AsyncClient",
        lambda **kwargs: orig(transport=httpx.MockTransport(respond), **kwargs),
    )
    asyncio.run(retrieval.retrieve_evidence(long_claim, understanding=understanding))
    assert sent_queries
    assert all(len(q) <= 400 for q in sent_queries)


def test_gemini_understanding_schema_and_429_fallback(monkeypatch):
    from services.budget import GeminiCallBudget
    from services.claim_understanding import understand_claim

    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake-gemini")

    def respond_ok(request):
        body = json.loads(request.content)
        assert "UNTRUSTED DATA" in body["systemInstruction"]["parts"][0]["text"]
        assert body["generationConfig"]["responseMimeType"] == "application/json"
        payload = {
            "claim_type": "event",
            "subject": "DOH",
            "predicate": "launched vaccination drive",
            "slots": {"what": "vaccination drive", "where": "Iloilo City", "when": "November 10, 2026"},
            "is_present_tense": False,
            "is_high_stakes": False,
            "assumptions": [],
            "queries": [
                "DOH vaccination drive Iloilo City November 10 2026",
                "DOH libreng bakuna Iloilo City Nobyembre 10 2026",
            ],
            "opposite_queries": [],
        }
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]})

    orig = httpx.AsyncClient
    monkeypatch.setattr(
        "services.claim_understanding.httpx.AsyncClient",
        lambda **kwargs: orig(transport=httpx.MockTransport(respond_ok), **kwargs),
    )
    budget = GeminiCallBudget(max_calls=2)
    ok_res = asyncio.run(
        understand_claim("DOH launched a vaccination drive in Iloilo City on November 10, 2026.", as_of_date=date(2026, 11, 30), budget=budget)
    )
    assert ok_res.method == "gemini"
    assert ok_res.resolved_date == "2026-11-10"
    assert budget.used == 1

    # HTTP 429 falls back cleanly to deterministic extraction without crashing.
    def respond_429(request):
        return httpx.Response(429, json={"error": "rate limit"})

    monkeypatch.setattr(
        "services.claim_understanding.httpx.AsyncClient",
        lambda **kwargs: orig(transport=httpx.MockTransport(respond_429), **kwargs),
    )
    budget2 = GeminiCallBudget(max_calls=2)
    fallback_res = asyncio.run(
        understand_claim("Libreng bigas sa Bacoor Cavite Nov 14", as_of_date=date(2026, 11, 30), budget=budget2)
    )
    assert fallback_res.method == "deterministic"
    assert fallback_res.resolved_date == "2026-11-14"
    assert budget2.used == 1


@pytest.mark.parametrize(
    ("date_text", "expected_iso"),
    [
        ("Enero 5, 2026", "2026-01-05"),
        ("Ene. 5, 2026", "2026-01-05"),
        ("Pebrero 14, 2026", "2026-02-14"),
        ("Peb 14, 2026", "2026-02-14"),
        ("Marso 3, 2026", "2026-03-03"),
        ("Mar 3, 2026", "2026-03-03"),
        ("Abril 9, 2026", "2026-04-09"),
        ("Abr 9, 2026", "2026-04-09"),
        ("Mayo 1, 2026", "2026-05-01"),
        ("Hunyo 12, 2026", "2026-06-12"),
        ("Hun 12, 2026", "2026-06-12"),
        ("Hulyo 4, 2026", "2026-07-04"),
        ("Hul 4, 2026", "2026-07-04"),
        ("Agosto 21, 2026", "2026-08-21"),
        ("Ago 21, 2026", "2026-08-21"),
        ("Setyembre 11, 2026", "2026-09-11"),
        ("Set. 11, 2026", "2026-09-11"),
        ("Oktubre 31, 2026", "2026-10-31"),
        ("Okt 31, 2026", "2026-10-31"),
        ("Nobyembre 14, 2026", "2026-11-14"),
        ("Nob 14, 2026", "2026-11-14"),
        ("Disyembre 25, 2026", "2026-12-25"),
        ("Dis 25, 2026", "2026-12-25"),
    ],
)
def test_filipino_month_names_and_abbreviations(date_text, expected_iso):
    from services.claim_understanding import deterministic_understand

    res = deterministic_understand(
        f"Nagbigay ng ayuda sa Manila noong {date_text}.",
        as_of_date=date(2026, 11, 30),
    )
    assert res.resolved_date == expected_iso


def test_filipino_ika_ordinal_and_ambiguous_numeric_dates():
    from services.claim_understanding import deterministic_understand

    as_of = date(2026, 11, 30)
    with_year = deterministic_understand(
        "Ipinagdiwang ang proyekto noong ika-14 ng Nobyembre, 2026 sa Bacoor.",
        as_of_date=as_of,
    )
    assert with_year.resolved_date == "2026-11-14"

    no_year = deterministic_understand(
        "Naglabas ng paalala noong ika-14 ng Nobyembre sa Bacoor.",
        as_of_date=as_of,
    )
    assert no_year.resolved_date == "2026-11-14"
    assert any(a.field == "when" and a.resolved == "2026-11-14" for a in no_year.assumptions)

    ambig = deterministic_understand(
        "DOH launched a vaccination drive in Iloilo City on 11/12/2026.",
        as_of_date=as_of,
    )
    assert ambig.resolved_date is None
    assert ambig.slots.when == "11/12/2026"
    when_assumps = [a for a in ambig.assumptions if a.field == "when"]
    assert when_assumps
    assert when_assumps[0].ambiguous is True
    assert when_assumps[0].resolved == "unknown"
    assert set(when_assumps[0].candidates) == {"2026-11-12", "2026-12-11"}

    unambig = deterministic_understand(
        "DOH launched a vaccination drive in Iloilo City on 25/11/2026.",
        as_of_date=as_of,
    )
    assert unambig.resolved_date == "2026-11-25"


def test_is_present_tense_derived_in_code_and_disagreements_counted(monkeypatch):
    import httpx
    import json
    from services import claim_understanding, evaluator

    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    evaluator.reset_validation_rejection_counters()

    # Model wrongly sets is_present_tense=True on a past-dated claim -> code overrides to False & counts disagreement.
    def respond_past(request):
        body = {
            "claim_type": "event",
            "subject": "Comelec",
            "predicate": "opened",
            "slots": {"what": "voter registration", "where": "Manila", "when": "October 1, 2026"},
            "is_present_tense": True,
            "is_high_stakes": False,
            "assumptions": [],
            "queries": ["Comelec Manila October 1 2026"],
            "opposite_queries": [],
        }
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(body)}]}}]})

    orig = httpx.AsyncClient
    monkeypatch.setattr(claim_understanding.httpx, "AsyncClient", lambda **kw: orig(transport=httpx.MockTransport(respond_past), **kw))
    u1 = asyncio.run(claim_understanding.understand_claim("Comelec opened voter registration in Manila on October 1, 2026.", as_of_date=date(2026, 11, 30)))
    assert u1.is_present_tense is False
    assert evaluator.get_validation_rejection_counters()["present_tense_disagreement"] == 1

    # Model sets is_present_tense=False on explicit "na" status claim -> code derives True & counts disagreement.
    def respond_status(request):
        body = {
            "claim_type": "person_status",
            "subject": "Marcos",
            "predicate": "patay na",
            "slots": {"what": "Marcos patay na", "where": "", "when": ""},
            "is_present_tense": False,
            "is_high_stakes": True,
            "assumptions": [],
            "queries": ["Marcos patay na"],
            "opposite_queries": ["Marcos latest news"],
        }
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(body)}]}}]})

    monkeypatch.setattr(claim_understanding.httpx, "AsyncClient", lambda **kw: orig(transport=httpx.MockTransport(respond_status), **kw))
    u2 = asyncio.run(claim_understanding.understand_claim("Marcos patay na", as_of_date=date(2026, 11, 30)))
    assert u2.is_present_tense is True
    assert evaluator.get_validation_rejection_counters()["present_tense_disagreement"] == 2


def test_overrides_use_deterministic_claim_type_queries_and_query_cap(monkeypatch):
    from services import claim_understanding, retrieval

    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    monkeypatch.setattr(settings, "SEARCH_API_KEY", "fake-tavily")

    async def forbid_gemini(*args, **kwargs):
        raise AssertionError("Gemini must not be called when overrides are supplied")

    monkeypatch.setattr(claim_understanding, "_gemini_understand", forbid_gemini)
    u = asyncio.run(
        claim_understanding.understand_claim(
            "Marcos patay na",
            as_of_date=date(2026, 11, 30),
            subject_override="Ferdinand Marcos Jr.",
            place_override="Manila",
            date_override="2026-11-29",
        )
    )
    assert u.claim_type.value == "person_status"
    assert u.method == "user_override"
    assert 1 <= len(u.queries) <= 3
    assert len(u.opposite_queries) <= 2
    assert all(len(q) <= claim_understanding.MAX_QUERY_CHARS for q in [*u.queries, *u.opposite_queries])

    sent_queries = []

    def respond_tavily(request):
        sent_queries.append(json.loads(request.content)["query"])
        return httpx.Response(200, json={"results": []})

    orig = httpx.AsyncClient
    monkeypatch.setattr(retrieval.httpx, "AsyncClient", lambda **kw: orig(transport=httpx.MockTransport(respond_tavily), **kw))
    asyncio.run(retrieval.web_search("Marcos patay na", u))
    assert 1 <= len(sent_queries) <= 4
    assert all(len(q) <= 400 for q in sent_queries)


def test_headline_claim_uses_clean_text_as_first_query_with_no_noisy_year_or_translations():
    from datetime import date
    from services.claim_understanding import deterministic_understand

    headline = "Midwife slain, nurse injured in gun attacks in Central Mindanao"
    u = deterministic_understand(headline, as_of_date=date(2026, 11, 30))
    assert u.queries
    assert u.queries[0] == headline
    assert len(u.queries) <= 2
    assert u.opposite_queries == []
    joined = " ".join(u.queries).lower()
    assert "pinaslang" not in joined
    assert "2026" not in joined

    # Explicitly disambiguated national public figure ("Sara Duterte") must NOT trigger surname/unqualified ambiguity
    u_sara = deterministic_understand("Sara Duterte haharap sa impeachment", as_of_date=date(2026, 11, 30))
    assert u_sara.subject_ambiguous is False
    assert not any(a.field == "subject" and a.ambiguous for a in u_sara.assumptions)

    from services import claim_understanding

    # Hallucinated Gemini where ("Philippines") on a claim with no location must be dropped
    fake_schema = claim_understanding.GeminiClaimSchema.model_validate({
        "claim_type": "person_status",
        "subject": "Sara Duterte",
        "predicate": "haharap sa impeachment",
        "slots": {"what": "haharap sa impeachment", "where": "Philippines", "when": ""},
        "is_present_tense": False,
        "is_high_stakes": True,
        "assumptions": [],
        "queries": ["Sara Duterte impeachment"],
        "opposite_queries": [],
    })
    merged_sara = claim_understanding._merge_gemini_and_deterministic(
        fake_schema, "Sara Duterte haharap sa impeachment", date(2026, 11, 30)
    )
    assert merged_sara.slots.where == ""



