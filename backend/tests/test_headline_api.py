"""Headline match through the HTTP API: early return, fallbacks, schema, page-context validation."""
from datetime import date, timedelta

import pytest

from api.schemas import VerifyRequest
from config import settings
from db.headlines import get_headline_index

CLAIM = "Senate approves P20 rice subsidy for poor families"


def _seed(*rows):
    get_headline_index().upsert(list(rows))


def _row(title, url, published=None, summary=""):
    from services.retrieval import source_tier_for_url
    from services.verdict_rules import publisher_group_for_url
    from urllib.parse import urlparse

    return {
        "id": url[-12:], "url": url, "canonical_url": url, "publisher": urlparse(url).hostname.removeprefix("www."),
        "publisher_group": publisher_group_for_url(url), "source_tier": source_tier_for_url(url), "title": title,
        "summary": summary, "published_at": published or date.today().isoformat(), "section": "",
        "is_fact_check": False, "fc_rating": "",
    }


@pytest.fixture
def forbid_pipeline(monkeypatch):
    """A decisive headline match must not touch understanding, retrieval or evaluation."""
    async def boom(*args, **kwargs):
        raise AssertionError("normal pipeline must not run")

    for name in ("understand_claim", "retrieve_evidence", "evaluate_claim"):
        monkeypatch.setattr(f"api.router.{name}", boom)


def test_decisive_match_returns_early_with_reported_verdict(client, forbid_pipeline):
    _seed(_row(CLAIM, "https://www.philstar.com/nation/2026/11/30/3/rice-subsidy"))
    data = client.post("/api/v1/verify", json={"claim": CLAIM, "input_type": "text"}).json()
    assert data["status"] == "completed"
    assert data["verdict"] == "reported"
    assert data["evaluation_method"] == "headline_match_index"
    assert data["confidence"] is None
    match = data["headline_match"]
    assert match["kind"] == "exact" and match["publisher"] == "philstar.com" and match["via"] == "index"
    assert data["evidence"][0]["id"] == "S1" and data["evidence"][0]["relevance"] == "supporting"
    assert "headline_match_ms" in data["timings"]


def test_config_can_show_single_match_as_supported(client, forbid_pipeline, monkeypatch):
    monkeypatch.setattr(settings, "HEADLINE_MATCH_VERDICT", "supported")
    _seed(_row(CLAIM, "https://www.philstar.com/nation/2026/11/30/3/rice-subsidy"))
    assert client.post("/api/v1/verify", json={"claim": CLAIM, "input_type": "text"}).json()["verdict"] == "supported"


def test_altered_headline_is_contradicted_with_both_values(client, forbid_pipeline):
    _seed(_row(CLAIM, "https://www.philstar.com/nation/2026/11/30/3/rice-subsidy"))
    data = client.post("/api/v1/verify", json={
        "claim": "Senate approves P45 rice subsidy for poor families", "input_type": "text"}).json()
    assert data["verdict"] == "contradicted"
    assert data["headline_match"]["kind"] == "altered"
    assert data["headline_match"]["differences"] == [
        {"field": "number", "claim_value": "45", "published_value": "20"}]


def test_overrides_skip_the_headline_stage(client, monkeypatch):
    _seed(_row(CLAIM, "https://www.philstar.com/nation/2026/11/30/3/rice-subsidy"))
    seen = {}

    async def fake_match(*args, **kwargs):
        seen["called"] = True

    monkeypatch.setattr("api.router.headline_match.match_claim", fake_match)
    client.post("/api/v1/verify", json={"claim": CLAIM, "input_type": "text", "place_override": "Manila"})
    assert "called" not in seen


def test_non_decisive_candidates_join_the_normal_evidence(client, monkeypatch):
    # 5 content words match 3 of 5 -> related but not a match: passed on as extra evidence
    _seed(_row("Senate rice subsidy debate continues for poor families in Manila", "https://www.gmanetwork.com/news/1/story/"))
    captured = {}

    async def fake_retrieve(claim, understanding, deadline, extract_budget, extra_evidence=None):
        captured["extra"] = extra_evidence
        return {"evidence": [], "warnings": [], "discarded": []}

    monkeypatch.setattr("api.router.retrieve_evidence", fake_retrieve)
    data = client.post("/api/v1/verify", json={"claim": CLAIM, "input_type": "text"}).json()
    assert data["status"] == "completed" and data["verdict"] == "insufficient_evidence"
    assert captured["extra"] and captured["extra"][0]["match_method"] == "headline_index"


def test_empty_index_and_no_keys_falls_back_to_normal_pipeline(client):
    data = client.post("/api/v1/verify", json={"claim": CLAIM, "input_type": "text"}).json()
    assert data["status"] == "completed" and data.get("headline_match") is None
    assert data["verdict"] == "insufficient_evidence"


def test_stage_timeout_falls_back_to_normal_pipeline(client, monkeypatch):
    import asyncio

    async def slow(*args, **kwargs):
        await asyncio.sleep(5)

    monkeypatch.setattr("api.router.headline_match.match_claim", slow)
    monkeypatch.setattr(settings, "HEADLINE_STAGE_TIMEOUT_SECONDS", 0.05)
    data = client.post("/api/v1/verify", json={"claim": CLAIM, "input_type": "text"}).json()
    assert data["status"] == "completed" and data.get("headline_match") is None


def test_page_context_is_dropped_for_untrusted_hosts_not_rejected():
    ok = VerifyRequest(claim=CLAIM, input_type="text", page_context={
        "url": "https://www.philstar.com/nation/2026/11/30/3/x", "title": "T\x00itle", "selection_in_article": True})
    assert ok.page_context.selection_in_article is True and ok.page_context.title == "T itle"
    bad = VerifyRequest(claim=CLAIM, input_type="text", page_context={"url": "https://evil.example.com/x", "selection_in_article": True})
    assert bad.page_context is None
    userinfo = VerifyRequest(claim=CLAIM, input_type="text", page_context={"url": "https://user@www.philstar.com/x"})
    assert userinfo.page_context is None
    assert VerifyRequest(claim=CLAIM, input_type="text").page_context is None


def test_page_context_selection_inside_article_matches_via_page(client, forbid_pipeline):
    data = client.post("/api/v1/verify", json={
        "claim": "Prosecutors said cross examination will be rigorous for the witness",
        "input_type": "text",
        "page_context": {"url": "https://www.philstar.com/headlines/2026/11/30/9/page", "title": "Sara to testify",
                         "published_time": date.today().isoformat(), "selection_in_article": True},
    }).json()
    assert data["evaluation_method"] == "headline_match_page"
    assert data["headline_match"]["via"] == "page"


def test_health_lists_headline_index(client):
    _seed(_row(CLAIM, "https://www.philstar.com/nation/2026/11/30/3/rice-subsidy"))
    index = client.get("/api/v1/health").json()["headline_index"]
    assert index["total"] == 1 and index["by_publisher"] == {"philstar.com": 1} and index["enabled"] is False


def test_reported_verdict_is_never_archivable():
    from db.models import EvidenceRecord

    with pytest.raises(ValueError):
        EvidenceRecord(claim_text="x" * 10, verdict="reported", title="t", publisher="p",
                       source_url="https://www.philstar.com/x", published_date=date.today(),
                       retrieved_date=date.today(), snippet="s", original_rating="r")
