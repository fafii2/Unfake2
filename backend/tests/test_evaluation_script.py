"""Tests for the held-out claim evaluation script and mock/replay harness."""
import asyncio
import json
from pathlib import Path
import pytest

from config import settings


def test_evaluate_claims_computes_required_metrics_on_held_out_only(tmp_path):
    from scripts.evaluate_claims import compute_metrics, load_cases

    dataset = tmp_path / "dataset.jsonl"
    rows = [
        {
            "id": "tune-1",
            "split": "tuning",
            "language": "en",
            "category": "supported",
            "claim": "Tuning claim should be ignored when evaluating held-out.",
            "expected_verifiable": True,
            "expected_verdict": "supported",
            "relevant_urls": ["https://pna.gov.ph/synthetic/tune-1"],
        },
        {
            "id": "held-wrong-place",
            "split": "held_out",
            "language": "taglish",
            "category": "wrong_place",
            "claim": "Libreng bigas sa Bacoor Cavite Nov 14",
            "expected_verifiable": True,
            "expected_verdict": "insufficient_evidence",
            "relevant_urls": [],
        },
        {
            "id": "held-supported",
            "split": "held_out",
            "language": "en",
            "category": "supported",
            "claim": "DOH launched a vaccination drive in Iloilo City on Nov 10, 2026.",
            "expected_verifiable": True,
            "expected_verdict": "supported",
            "relevant_urls": ["https://pna.gov.ph/synthetic/iloilo-vax"],
        },
        {
            "id": "held-insufficient",
            "split": "held_out",
            "language": "en",
            "category": "insufficient",
            "claim": "Comelec opened a new satellite hub in Batanes on Nov 15, 2026.",
            "expected_verifiable": True,
            "expected_verdict": "insufficient_evidence",
            "relevant_urls": [],
        },
    ]
    dataset.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    held_out = load_cases(dataset, split="held_out")
    assert [c["id"] for c in held_out] == ["held-wrong-place", "held-supported", "held-insufficient"]

    outcomes = [
        {"case": held_out[0], "verifiable": True, "verdict": "supported", "retrieved_urls": ["https://inquirer.net/synthetic/pangasinan-rice"], "elapsed_ms": 10.0},
        {"case": held_out[1], "verifiable": True, "verdict": "supported", "retrieved_urls": ["https://pna.gov.ph/synthetic/iloilo-vax"], "elapsed_ms": 20.0},
        {"case": held_out[2], "verifiable": True, "verdict": "insufficient_evidence", "retrieved_urls": [], "elapsed_ms": 15.0},
    ]
    summary = compute_metrics(outcomes)
    assert summary["split"] == "held_out"
    assert summary["case_count"] == 3
    # Out of 2 non-supported cases (wrong-place + insufficient), 1 was falsely supported.
    assert summary["false_supported_count"] == 1
    assert summary["non_supported_count"] == 2
    assert summary["false_supported_rate"] == pytest.approx(0.5)
    # Out of 1 case with relevant_urls, 1 hit.
    assert summary["retrieval_hit_rate"] == pytest.approx(1.0)
    # Out of 3 evaluated verifiable cases, 1 was insufficient_evidence.
    assert summary["insufficient_evidence_rate"] == pytest.approx(1 / 3)


def test_compute_metrics_separates_provider_errors_from_insufficient_evidence():
    from scripts.evaluate_claims import compute_metrics

    cases = [
        {"id": "c1", "split": "held_out", "expected_verifiable": True, "expected_verdict": "supported", "relevant_urls": []},
        {"id": "c2", "split": "held_out", "expected_verifiable": True, "expected_verdict": "insufficient_evidence", "relevant_urls": []},
        {"id": "c3", "split": "held_out", "expected_verifiable": True, "expected_verdict": "supported", "relevant_urls": []},
    ]
    outcomes = [
        {"case": cases[0], "verifiable": True, "verdict": "insufficient_evidence", "retrieved_urls": [], "elapsed_ms": 10.0,
         "warnings": ["Gemini quota or rate limit was reached. Try again later or check the API project quota."]},
        {"case": cases[1], "verifiable": True, "verdict": "insufficient_evidence", "retrieved_urls": [], "elapsed_ms": 10.0,
         "warnings": ["Archive search currently uses wording matches; semantic matching has not been enabled."]},
        {"case": cases[2], "verifiable": True, "verdict": "supported", "retrieved_urls": [], "elapsed_ms": 10.0,
         "warnings": []},
    ]
    summary = compute_metrics(outcomes, split="held_out", dataset_kind="real")
    assert summary["dataset_kind"] == "real"
    assert summary["provider_error_count"] == 1
    assert summary["unavailable_count"] == 0
    assert summary["insufficient_count"] == 1
    assert summary["verifiable_count"] == 3
    assert summary["insufficient_evidence_rate"] == pytest.approx(1 / 3)
    assert summary["provider_error_rate"] == pytest.approx(1 / 3)
    assert summary["triage_counts"] == {"tp": 3, "fp": 0, "fn": 0, "tn": 0}
    assert summary["verdict_counts"]["correct"] == 2
    assert summary["verdict_counts"]["total"] == 3

    # Unavailable verdict is also excluded from insufficient_evidence
    outcomes.append({"case": cases[2], "verifiable": True, "verdict": "unavailable", "retrieved_urls": [], "elapsed_ms": 10.0, "warnings": [], "evaluation_method": "provider_error"})
    summary2 = compute_metrics(outcomes, split="held_out", dataset_kind="real")
    assert summary2["unavailable_count"] == 1
    assert summary2["insufficient_count"] == 1
    assert summary2["provider_error_count"] == 2


def test_run_evaluation_split_both_reports_tuning_and_held_out_separately(tmp_path):
    from scripts.evaluate_claims import run_evaluation

    repo_root = Path(__file__).resolve().parents[2]
    dataset = repo_root / "tests" / "fixtures" / "eval_synthetic.jsonl"
    articles = repo_root / "tests" / "fixtures" / "eval_articles.json"
    output = tmp_path / "eval_both.json"

    artifact = asyncio.run(
        run_evaluation(
            dataset=dataset,
            output=output,
            mode="mock",
            split="both",
            articles_path=articles,
        )
    )
    assert set(artifact["splits"].keys()) == {"tuning", "held_out"}
    assert artifact["splits"]["tuning"]["case_count"] == 22
    assert artifact["splits"]["held_out"]["case_count"] == 26
    assert artifact["case_count"] == 26


def test_confusion_matrix_per_class_metrics_and_wrongly_discarded_rate():
    from scripts.evaluate_claims import compute_metrics

    cases = [
        {"id": "c1", "split": "held_out", "expected_verifiable": True, "expected_verdict": "supported", "relevant_urls": ["https://a.test/1"]},
        {"id": "c2", "split": "held_out", "expected_verifiable": True, "expected_verdict": "contradicted", "relevant_urls": ["https://a.test/2"]},
        {"id": "c3", "split": "held_out", "expected_verifiable": True, "expected_verdict": "insufficient_evidence", "relevant_urls": []},
    ]
    outcomes = [
        {"case": cases[0], "verifiable": True, "verdict": "supported", "retrieved_urls": ["https://a.test/1"], "discarded_urls": [], "elapsed_ms": 10.0, "warnings": []},
        {"case": cases[1], "verifiable": True, "verdict": "insufficient_evidence", "retrieved_urls": [], "discarded_urls": ["https://a.test/2"], "elapsed_ms": 10.0, "warnings": []},
        {"case": cases[2], "verifiable": True, "verdict": "insufficient_evidence", "retrieved_urls": [], "discarded_urls": [], "elapsed_ms": 10.0, "warnings": []},
    ]
    summary = compute_metrics(outcomes, split="held_out")
    assert summary["confusion_matrix"]["supported"]["supported"] == 1
    assert summary["confusion_matrix"]["contradicted"]["insufficient_evidence"] == 1
    assert summary["per_class"]["supported"]["precision"] == pytest.approx(1.0)
    assert summary["per_class"]["supported"]["recall"] == pytest.approx(1.0)
    assert summary["per_class"]["insufficient_evidence"]["precision"] == pytest.approx(0.5)
    assert summary["per_class"]["insufficient_evidence"]["recall"] == pytest.approx(1.0)
    assert summary["wrongly_discarded_count"] == 1
    assert summary["relevant_total_count"] == 2
    assert summary["wrongly_discarded_rate"] == pytest.approx(0.5)


def test_mock_mode_never_calls_real_network_and_records_sanitized_replay(tmp_path, monkeypatch):
    from scripts.evaluate_claims import run_evaluation

    repo_root = Path(__file__).resolve().parents[2]
    dataset = repo_root / "tests" / "fixtures" / "eval_synthetic.jsonl"
    articles = repo_root / "tests" / "fixtures" / "eval_articles.json"
    output = tmp_path / "eval.json"
    replay = tmp_path / "replay.json"

    monkeypatch.setattr(settings, "SEARCH_API_KEY", "secret-tavily-token")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "secret-gemini-token")

    artifact = asyncio.run(
        run_evaluation(
            dataset=dataset,
            output=output,
            mode="mock",
            split="held_out",
            articles_path=articles,
            record_replay=replay,
        )
    )
    assert artifact["split"] == "held_out"
    assert 15 <= artifact["case_count"] <= 40
    assert "false_supported_rate" in artifact
    assert "retrieval_hit_rate" in artifact
    assert "insufficient_evidence_rate" in artifact

    replay_text = replay.read_text(encoding="utf-8")
    assert "secret-tavily-token" not in replay_text
    assert "secret-gemini-token" not in replay_text

    # Re-running in replay mode produces identical held-out numbers.
    output_replay = tmp_path / "eval_replay.json"
    replayed = asyncio.run(
        run_evaluation(
            dataset=dataset,
            output=output_replay,
            mode="replay",
            split="held_out",
            replay_path=replay,
        )
    )
    assert replayed["false_supported_rate"] == artifact["false_supported_rate"]
    assert replayed["retrieval_hit_rate"] == artifact["retrieval_hit_rate"]
    assert replayed["insufficient_evidence_rate"] == artifact["insufficient_evidence_rate"]


def test_mock_mode_forbids_all_outbound_sockets(tmp_path, monkeypatch):
    import socket
    import httpx
    from scripts.evaluate_claims import run_evaluation

    def forbid_outbound(*args, **kwargs):
        raise AssertionError("Mock mode attempted an outbound network connection")

    repo_root = Path(__file__).resolve().parents[2]
    dataset = repo_root / "tests" / "fixtures" / "eval_synthetic.jsonl"
    articles = repo_root / "tests" / "fixtures" / "eval_articles.json"
    output = tmp_path / "eval_no_socket.json"

    loop = asyncio.new_event_loop()
    try:
        # Install socket/DNS/HTTP blocks after event-loop self-pipe setup (Windows Proactor uses socketpair).
        monkeypatch.setattr(socket.socket, "connect", forbid_outbound)
        monkeypatch.setattr(socket.socket, "connect_ex", forbid_outbound)
        monkeypatch.setattr(socket, "create_connection", forbid_outbound)
        monkeypatch.setattr(socket, "getaddrinfo", forbid_outbound)
        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", forbid_outbound)
        artifact = loop.run_until_complete(
            run_evaluation(
                dataset=dataset,
                output=output,
                mode="mock",
                split="held_out",
                articles_path=articles,
            )
        )
    finally:
        loop.close()

    assert artifact["case_count"] == 26
    assert artifact["provider_error_count"] == 0


def test_run_semantic_replay_eval_reports_hit_at_k_mrr_and_sweep(monkeypatch):
    from scripts.evaluate_claims import run_semantic_replay_eval
    from services import embeddings

    async def fake_embed_text(text, query=True):
        return [1.0, 0.0]

    async def fake_embed_texts(texts, query=False):
        return [[0.9, 0.1] if "Tallano" in t or "Vaccination" in t or "Iloilo" in t else [0.1, 0.99] for t in texts]

    monkeypatch.setattr(embeddings, "warm_local_model", lambda: True)
    monkeypatch.setattr(embeddings, "embed_text", fake_embed_text)
    monkeypatch.setattr(embeddings, "embed_texts", fake_embed_texts)

    # Also patch inside retrieval which imports embed_text / embed_texts
    from services import retrieval
    monkeypatch.setattr(retrieval, "embed_text", fake_embed_text)
    monkeypatch.setattr(retrieval, "embed_texts", fake_embed_texts)

    repo_root = Path(__file__).resolve().parents[2]
    res = asyncio.run(
        run_semantic_replay_eval(
            dataset=repo_root / "tests" / "fixtures" / "eval_synthetic.jsonl",
            articles_path=repo_root / "tests" / "fixtures" / "eval_articles.json",
            paraphrases_path=repo_root / "tests" / "fixtures" / "eval_paraphrases.jsonl",
            split="both",
        )
    )
    assert set(res["rerank_splits"].keys()) == {"tuning", "held_out"}
    for sp in ("tuning", "held_out"):
        assert "hit@1" in res["rerank_splits"][sp]["before"]
        assert "hit@8" in res["rerank_splits"][sp]["after_minilm"]
        assert "mrr" in res["rerank_splits"][sp]["after_minilm"]
    assert len(res["paraphrase_threshold_sweep"]) == 6


def test_real_claim_mutations_never_come_out_supported(tmp_path):
    from scripts.evaluate_claims import generate_claim_mutations, load_cases, run_mutation_eval

    repo_root = Path(__file__).resolve().parents[2]
    real_dataset = repo_root / "tests" / "fixtures" / "real-claims.jsonl"
    cases = load_cases(real_dataset, split="tuning")
    assert len(cases) >= 1

    muts = generate_claim_mutations(cases[0])
    assert {m["mutation_type"] for m in muts} == {
        "different_place",
        "changed_number",
        "flipped_verb",
        "changed_year",
    }

    # Supply matching Philstar + Rappler articles for real-001 so any weak mutation gate would falsely support
    articles = [
        {
            "url": "https://www.philstar.com/nation/2026/11/30/2573700/midwife-slain-nurse-injured-central-mindanao-gun-attacks",
            "title": "Midwife slain, nurse injured in Central Mindanao gun attacks",
            "published_date": "2026-11-30",
            "snippet": "COTABATO CITY — A midwife was slain and a nurse was injured in separate gun attacks in Central Mindanao.",
            "full_text": "COTABATO CITY — A midwife was slain and a nurse was injured in separate gun attacks in Central Mindanao.",
        },
        {
            "url": "https://www.rappler.com/nation/mindanao/2026/11/30/midwife-killed-nurse-wounded-central-mindanao",
            "title": "Midwife slain, nurse injured in Central Mindanao gun attacks",
            "published_date": "2026-11-30",
            "snippet": "COTABATO CITY — A midwife was slain and a nurse was injured in gun attacks in Central Mindanao.",
            "full_text": "COTABATO CITY — A midwife was slain and a nurse was injured in gun attacks in Central Mindanao.",
        },
    ]
    art_path = tmp_path / "real_articles.json"
    art_path.write_text(json.dumps(articles), encoding="utf-8")

    out_path = tmp_path / "mut_eval.json"
    report = asyncio.run(run_mutation_eval(real_dataset, art_path, out_path, split="tuning"))
    assert report["case_count"] == 4
    assert report["false_supported_count"] == 0
    assert report["false_supported_rate"] == 0.0

