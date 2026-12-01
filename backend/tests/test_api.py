"""
Tests for POST /api/v1/verify endpoint.

These tests verify the API contract, input validation,
and response structure — not the verification logic itself
(which is stubbed in Milestone 1).
"""

import pytest


class TestVerifyEndpoint:
    """Tests for the /api/v1/verify endpoint."""

    # ── Successful requests ──────────────────────────────────────────

    def test_verify_valid_text_claim(self, client):
        """A valid text claim should return a 200 with the correct structure."""
        response = client.post("/api/v1/verify", json={
            "claim": "The Philippines has over 7,000 islands.",
            "input_type": "text",
        })

        assert response.status_code == 200
        data = response.json()

        # Check required fields
        assert data["status"] == "completed"
        assert data["verdict"] == "insufficient_evidence"
        assert "explanation" in data
        assert "[STUB]" not in data["explanation"]
        assert data['evidence'] == []
        assert data["original_claim"] == "The Philippines has over 7,000 islands."
        assert data["processing_time_ms"] >= 0
        assert isinstance(data["evidence"], list)

    def test_verify_valid_image_ocr_claim(self, client):
        """An image_ocr claim should also be accepted."""
        response = client.post("/api/v1/verify", json={
            "claim": "Text extracted from an image via OCR.",
            "input_type": "image_ocr",
        })

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"

    def test_verify_returns_triage_result(self, client):
        """The response should include triage information."""
        response = client.post("/api/v1/verify", json={
            "claim": "President Marcos signed Republic Act 11954 in July 2023.",
            "input_type": "text",
        })

        data = response.json()
        assert "triage" in data
        assert data["triage"]["is_verifiable"] is True
        assert data["triage"]["category"] == "FACTUAL_ASSERTION"
        assert isinstance(data["triage"]["reason"], str)

    def test_verify_returns_evidence_list_for_factual_claim(self, client):
        """The response should include an evidence array for verifiable claims."""
        response = client.post("/api/v1/verify", json={
            "claim": "The BSP stores 400,000 tons of Tallano gold owned by Ferdinand Marcos Sr.",
            "input_type": "text",
        })

        data = response.json()
        assert isinstance(data["evidence"], list)
        assert len(data["evidence"]) >= 1

        evidence = data["evidence"][0]
        assert "title" in evidence
        assert "source_url" in evidence
        assert "publisher" in evidence
        assert "snippet" in evidence
        assert "relevance" in evidence
        assert "source_type" in evidence
        assert data['verdict'] == 'contradicted'
        assert evidence['publisher'] == 'VERA Files'
        assert evidence['source_url'].startswith('https://verafiles.org/')

    def test_verify_rejects_opinion_with_triage_status(self, client):
        """Subjective opinions should return status: triage_rejected with verdict: None."""
        response = client.post("/api/v1/verify", json={
            "claim": "In my opinion, adobo is the best dish in the Philippines.",
            "input_type": "text",
        })

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "triage_rejected"
        assert data["verdict"] is None
        assert data["evidence"] == []
        assert data["triage"]["is_verifiable"] is False
        assert data["triage"]["category"] == "OPINION"
        assert "opinion" in data["explanation"].lower()

    def test_verify_rejects_question_with_triage_status(self, client):
        """Questions should return status: triage_rejected."""
        response = client.post("/api/v1/verify", json={
            "claim": "Bakit ba ang mahal ng presyo ng sibuyas ngayon?",
            "input_type": "text",
        })

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "triage_rejected"
        assert data["verdict"] is None
        assert data["triage"]["is_verifiable"] is False
        assert data["triage"]["category"] == "QUESTION"

    def test_verify_preserves_original_claim(self, client):
        """The response should echo back the original claim (stripped)."""
        claim = "  Marcos declared martial law in 1972.  "
        response = client.post("/api/v1/verify", json={
            "claim": claim,
            "input_type": "text",
        })

        data = response.json()
        assert data["original_claim"] == claim.strip()

    # ── Input validation errors ──────────────────────────────────────

    def test_verify_rejects_empty_claim(self, client):
        """An empty claim string should return 422."""
        response = client.post("/api/v1/verify", json={
            "claim": "",
            "input_type": "text",
        })

        assert response.status_code == 422

    def test_verify_rejects_whitespace_only_claim(self, client):
        """A whitespace-only claim should return 422."""
        response = client.post("/api/v1/verify", json={
            "claim": "   \n\t  ",
            "input_type": "text",
        })

        assert response.status_code == 422

    def test_verify_rejects_missing_claim(self, client):
        """A request without a claim field should return 422."""
        response = client.post("/api/v1/verify", json={
            "input_type": "text",
        })

        assert response.status_code == 422

    def test_verify_rejects_missing_input_type(self, client):
        """A request without an input_type should return 422."""
        response = client.post("/api/v1/verify", json={
            "claim": "Some claim.",
        })

        assert response.status_code == 422

    def test_verify_rejects_invalid_input_type(self, client):
        """An unrecognized input_type should return 422."""
        response = client.post("/api/v1/verify", json={
            "claim": "Some claim.",
            "input_type": "video",
        })

        assert response.status_code == 422

    def test_verify_rejects_claim_too_long(self, client):
        """A claim exceeding 5000 characters should return 422."""
        long_claim = "x" * 5001
        response = client.post("/api/v1/verify", json={
            "claim": long_claim,
            "input_type": "text",
        })

        assert response.status_code == 422

    def test_verify_accepts_claim_at_max_length(self, client):
        """A claim of exactly 5000 characters should be accepted."""
        max_claim = "x" * 5000
        response = client.post("/api/v1/verify", json={
            "claim": max_claim,
            "input_type": "text",
        })

        assert response.status_code == 200

    # ── Edge cases ───────────────────────────────────────────────────

    def test_verify_handles_unicode(self, client):
        """Unicode text (Filipino/Tagalog) should be accepted."""
        response = client.post("/api/v1/verify", json={
            "claim": "Ang Pilipinas ay may mahigit 7,000 na mga isla.",
            "input_type": "text",
        })

        assert response.status_code == 200
        data = response.json()
        assert "Pilipinas" in data["original_claim"]

    def test_verify_handles_special_characters(self, client):
        """Claims with special characters should be accepted."""
        response = client.post("/api/v1/verify", json={
            "claim": 'He said: "The budget is ₱3.5 billion" — fact or fiction?',
            "input_type": "text",
        })

        assert response.status_code == 200


class TestHealthCheck:
    """Tests for the root health check endpoint."""

    def test_root_returns_status(self, client):
        """The root endpoint should confirm the service is running."""
        response = client.get("/")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "running"
        assert data["service"] == "unfake-api"


class TestPhaseGExplainabilityAndOverrides:
    """Tests for additive explainability fields and assumption overrides."""

    def test_response_includes_phase_g_fields(self, client):
        response = client.post("/api/v1/verify", json={
            "claim": "Libreng bigas sa Bacoor Cavite 11/12/2026",
            "input_type": "text",
        })
        assert response.status_code == 200
        data = response.json()
        assert set(data["slot_outcomes"].keys()) == {"what", "where", "when", "subject"}
        for slot in data["slot_outcomes"].values():
            assert slot["status"] in {"match", "mismatch", "contained", "unknown", "partial"}
        assert isinstance(data["searched_queries"], list)
        assert isinstance(data["missing_slots"], list)
        assert data["discarded_summary"]["count"] >= 0
        assert isinstance(data["discarded_summary"]["reasons"], list)
        assert any(a["field"] == "when" and a["ambiguous"] is True for a in data["assumptions"])

    def test_overrides_validation_skips_gemini_understanding_and_marks_user_specified(self, client, monkeypatch):
        from config import settings
        from services import claim_understanding, evaluator

        bad = client.post("/api/v1/verify", json={
            "claim": "Libreng bigas sa Bacoor Cavite Nov 14",
            "input_type": "text",
            "date_override": "11/12/2026",
        })
        assert bad.status_code == 422

        too_long = client.post("/api/v1/verify", json={
            "claim": "Libreng bigas sa Bacoor Cavite Nov 14",
            "input_type": "text",
            "place_override": "x" * 201,
        })
        assert too_long.status_code == 422

        monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake-gemini")

        async def fail_understand(*args, **kwargs):
            raise AssertionError("Gemini understanding must be skipped when user overrides are supplied")

        monkeypatch.setattr(claim_understanding, "_gemini_understand", fail_understand)

        async def fake_eval(*args, **kwargs):
            return {
                "verdict": "insufficient_evidence",
                "explanation": "Evaluated with overrides.",
                "confidence": None,
                "confidence_kind": "unavailable",
                "evidence": [],
                "evaluation_method": "gemini",
                "warnings": [],
                "discarded": [],
                "slot_comparisons": {},
                "evidence_spans": {},
            }

        monkeypatch.setattr("api.router.evaluate_claim", fake_eval)

        ok = client.post("/api/v1/verify", json={
            "claim": "Marcos patay na",
            "input_type": "text",
            "subject_override": "Ferdinand Marcos Jr. <script>alert(1)</script>",
            "place_override": "Quezon City",
            "date_override": "2026-11-29",
        })
        assert ok.status_code == 200
        body = ok.json()
        assert body["slot_outcomes"]["where"]["user_specified"] is True
        assert body["slot_outcomes"]["when"]["user_specified"] is True
        assert body["slot_outcomes"]["subject"]["user_specified"] is True
        assert any(
            a["field"] == "where" and a["user_specified"] is True and "gazetteer" in a["note"].lower()
            for a in body["assumptions"]
        )
        assert any(
            a["field"] == "when" and a["user_specified"] is True and a["resolved"] == "2026-11-29"
            for a in body["assumptions"]
        )

        # Unresolved free-text place override is marked free text
        free_res = client.post("/api/v1/verify", json={
            "claim": "Marcos patay na",
            "input_type": "text",
            "place_override": "Sitio Maligaya Hall",
        })
        assert free_res.status_code == 200
        free_body = free_res.json()
        assert any(
            a["field"] == "where" and a["user_specified"] is True and "free text" in a["note"].lower()
            for a in free_body["assumptions"]
        )

        # Health endpoint exposes live_pubdate_coverage and open-domain verify returns closest_matches + non-not_applicable subject
        health = client.get("/api/v1/health").json()
        assert "live_pubdate_coverage" in health

        monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
        monkeypatch.setattr("api.router.retrieve_evidence", lambda *a, **kw: _async_val({"evidence": [], "discarded": [], "warnings": []}))
        res_od = client.post("/api/v1/verify", json={
            "claim": "Midwife slain, nurse injured in gun attacks in Central Mindanao",
            "input_type": "text",
        })
        assert res_od.status_code == 200
        od_body = res_od.json()
        assert "closest_matches" in od_body
        assert od_body["slot_outcomes"]["subject"]["status"] != "not_applicable"


async def _async_val(val):
    return val


def test_verify_does_not_surface_archive_search_notices(client):
    """The wording-vs-semantic archive note is developer detail, not part of the user's result."""
    data = client.post('/api/v1/verify', json={'claim': 'The BSP stores gold in Manila.', 'input_type': 'text'}).json()
    text = ' '.join(data.get('warnings', []))
    assert 'wording matches' not in text and 'semantic matching' not in text.lower()
