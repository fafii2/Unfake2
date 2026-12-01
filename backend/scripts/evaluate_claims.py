"""Held-out evaluation harness supporting mock, replay, and live verification modes.

Never logs claim bodies, provider payloads, or credentials.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import statistics
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlparse

import httpx

from config import settings
from main import app
from services.claim_understanding import deterministic_understand
from services.slot_comparison import deterministic_extract_article_slots

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SYNTHETIC_DATASET = REPO_ROOT / "tests" / "fixtures" / "eval_synthetic.jsonl"
DEFAULT_ARTICLES = REPO_ROOT / "tests" / "fixtures" / "eval_articles.json"

_PROVIDER_ERROR_MARKERS = (
    "quota or rate limit",
    "timed out",
    "invalid or ungrounded assessment",
    "live search failed",
    "evaluation is unavailable",
    "rejected the api credentials",
    "could not be reached",
    "model is unavailable",
    "call budget exhausted",
)

_STOP_TOKENS = {
    "the", "a", "an", "of", "and", "or", "in", "on", "at", "to", "for", "by",
    "is", "are", "was", "were", "ang", "ng", "sa", "mga", "na", "ni", "si",
    "ay", "noong", "nitong", "may", "para", "from", "with", "that", "this",
}

_DENIAL_MARKERS = (
    "false", "fake", "debunked", "denied", "no basis", "hoax", "alive",
    "peke", "hindi totoo", "walang katotohanan", "itinanggi", "buhay",
)


def _tokenize(text: str) -> list[str]:
    return [
        tok
        for tok in re.findall(r"\d+(?:[.,]\d+)?|[^\W\d_]+", text.casefold())
        if tok not in _STOP_TOKENS and len(tok) > 1
    ]


def load_cases(dataset: Path, split: str = "held_out") -> list[dict]:
    rows = [
        json.loads(line)
        for line in dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if split == "all":
        return rows
    filtered = [row for row in rows if row.get("split") == split]
    if not filtered:
        raise ValueError(f"No evaluation cases found for split={split!r}")
    return filtered


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))]


_VERDICT_CLASSES = ("supported", "contradicted", "mixed", "insufficient_evidence")


def is_provider_error(item: dict) -> bool:
    if item.get("http_status", 200) >= 500:
        return True
    if item.get("verdict") == "unavailable" or item.get("evaluation_method") == "provider_error":
        return True
    warnings = " ".join(str(w) for w in (item.get("warnings") or [])).lower()
    return any(marker in warnings for marker in _PROVIDER_ERROR_MARKERS)


def compute_metrics(
    outcomes: list[dict],
    split: str = "held_out",
    dataset_kind: str = "synthetic",
) -> dict:
    latencies = [o["elapsed_ms"] for o in outcomes]
    tp = fp = fn = tn = 0
    non_supported_count = 0
    false_supported_count = 0
    verifiable_non_supported_count = 0
    false_supported_verifiable_count = 0
    retrieval_targets = 0
    retrieval_hits = 0
    verifiable_evaluated = 0
    insufficient_count = 0
    unavailable_count = 0
    provider_error_count = 0
    verdict_eval_count = 0
    verdict_correct = 0
    wrongly_discarded_count = 0
    relevant_total_count = 0
    would_support_single_count = 0
    confusion_matrix: dict[str, dict[str, int]] = {
        exp: {pred: 0 for pred in _VERDICT_CLASSES}
        for exp in _VERDICT_CLASSES
    }

    for item in outcomes:
        case = item["case"]
        accepted = bool(item["verifiable"])
        expected_verifiable = bool(case["expected_verifiable"])
        predicted_verdict = item.get("verdict")
        if predicted_verdict == "reported":
            # A single-outlet headline match is "supported" in polarity; the dedicated label is a UI distinction.
            predicted_verdict = "supported"
        expected_verdict = case.get("expected_verdict")
        prov_err = is_provider_error(item)

        tp += int(accepted and expected_verifiable)
        fp += int(accepted and not expected_verifiable)
        fn += int(not accepted and expected_verifiable)
        tn += int(not accepted and not expected_verifiable)

        if expected_verdict != "supported":
            non_supported_count += 1
            if predicted_verdict == "supported":
                false_supported_count += 1
            if expected_verifiable:
                verifiable_non_supported_count += 1
                if predicted_verdict == "supported":
                    false_supported_verifiable_count += 1

        if expected_verifiable:
            verifiable_evaluated += 1
            if predicted_verdict == "unavailable":
                unavailable_count += 1
                provider_error_count += 1
            elif prov_err and predicted_verdict in {None, "insufficient_evidence"}:
                provider_error_count += 1
            elif predicted_verdict == "insufficient_evidence":
                insufficient_count += 1

        if "expected_verdict" in case and expected_verdict is not None:
            verdict_eval_count += 1
            if predicted_verdict == expected_verdict:
                verdict_correct += 1
            if expected_verdict in confusion_matrix and predicted_verdict in confusion_matrix[expected_verdict]:
                confusion_matrix[expected_verdict][predicted_verdict] += 1

        relevant = set(case.get("relevant_urls") or [])
        discarded = set(item.get("discarded_urls") or [])
        relevant_total_count += len(relevant)
        wrongly_discarded_count += len(relevant & discarded)
        if item.get("would_support_if_single_source"):
            would_support_single_count += 1
        if relevant:
            retrieval_targets += 1
            retrieved = set(item.get("retrieved_urls") or [])
            if relevant & retrieved:
                retrieval_hits += 1

    per_class: dict[str, dict] = {}
    for cls in _VERDICT_CLASSES:
        tp_c = confusion_matrix[cls][cls]
        fn_c = sum(confusion_matrix[cls][p] for p in _VERDICT_CLASSES if p != cls)
        fp_c = sum(confusion_matrix[e][cls] for e in _VERDICT_CLASSES if e != cls)
        support_c = tp_c + fn_c
        per_class[cls] = {
            "precision": tp_c / (tp_c + fp_c) if (tp_c + fp_c) else None,
            "recall": tp_c / support_c if support_c else None,
            "support": support_c,
        }

    return {
        "split": split,
        "dataset_kind": dataset_kind,
        "case_count": len(outcomes),
        "triage_counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "triage_precision": tp / (tp + fp) if (tp + fp) else None,
        "triage_recall": tp / (tp + fn) if (tp + fn) else None,
        "false_supported_count": false_supported_count,
        "non_supported_count": non_supported_count,
        "false_supported_rate": (
            false_supported_count / non_supported_count if non_supported_count else None
        ),
        "false_supported_verifiable_rate": (
            false_supported_verifiable_count / verifiable_non_supported_count
            if verifiable_non_supported_count
            else None
        ),
        "retrieval_hits": retrieval_hits,
        "retrieval_targets": retrieval_targets,
        "retrieval_hit_rate": retrieval_hits / retrieval_targets if retrieval_targets else None,
        "wrongly_discarded_count": wrongly_discarded_count,
        "relevant_total_count": relevant_total_count,
        "wrongly_discarded_rate": (
            wrongly_discarded_count / relevant_total_count if relevant_total_count else 0.0
        ),
        "insufficient_count": insufficient_count,
        "would_support_if_single_source_count": would_support_single_count,
        "unavailable_count": unavailable_count,
        "provider_error_count": provider_error_count,
        "verifiable_count": verifiable_evaluated,
        "insufficient_evidence_rate": (
            insufficient_count / verifiable_evaluated if verifiable_evaluated else None
        ),
        "provider_error_rate": (
            provider_error_count / verifiable_evaluated if verifiable_evaluated else None
        ),
        "verdict_counts": {"correct": verdict_correct, "total": verdict_eval_count},
        "verdict_accuracy": verdict_correct / verdict_eval_count if verdict_eval_count else None,
        "confusion_matrix": confusion_matrix,
        "per_class": per_class,
        "tavily_calls_per_claim": {
            "mean": round(sum(o.get("tavily_calls", 0) for o in outcomes) / len(outcomes), 2) if outcomes else 0.0,
            "max": max((o.get("tavily_calls", 0) for o in outcomes), default=0),
        },
        "tavily_search_calls_per_claim": {
            "mean": round(sum(o.get("tavily_search_calls", 0) for o in outcomes) / len(outcomes), 2) if outcomes else 0.0,
            "max": max((o.get("tavily_search_calls", 0) for o in outcomes), default=0),
        },
        "tavily_extract_calls_per_claim": {
            "mean": round(sum(o.get("tavily_extract_calls", 0) for o in outcomes) / len(outcomes), 2) if outcomes else 0.0,
            "max": max((o.get("tavily_extract_calls", 0) for o in outcomes), default=0),
        },
        "tavily_search_credits_per_claim": {
            "mean": round(sum(o.get("tavily_search_credits", 0) for o in outcomes) / len(outcomes), 2) if outcomes else 0.0,
            "max": max((o.get("tavily_search_credits", 0) for o in outcomes), default=0),
        },
        "tavily_extract_credits_per_claim": {
            "mean": round(sum(o.get("tavily_extract_credits", 0) for o in outcomes) / len(outcomes), 2) if outcomes else 0.0,
            "max": max((o.get("tavily_extract_credits", 0) for o in outcomes), default=0),
        },
        "gemini_calls_per_claim": {
            "mean": round(sum(o.get("gemini_calls", 0) for o in outcomes) / len(outcomes), 2) if outcomes else 0.0,
            "max": max((o.get("gemini_calls", 0) for o in outcomes), default=0),
        },
        "latency_ms": {
            "median": round(statistics.median(latencies), 3) if latencies else None,
            "p95": round(percentile(latencies, 0.95), 3) if latencies else None,
        },
    }


def _request_fingerprint(method: str, url: str, payload: dict | None) -> str:
    canonical = json.dumps(
        {"method": method.upper(), "url": url, "body": payload or {}},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _within_time_filters(published: str | None, payload: dict, today: date) -> bool:
    if not published:
        return True
    try:
        pub_date = date.fromisoformat(published[:10])
    except ValueError:
        return True

    time_range = payload.get("time_range")
    days = payload.get("days")
    start_date = payload.get("start_date")
    end_date = payload.get("end_date")

    if time_range in {"day", "d"} and pub_date < today - timedelta(days=1):
        return False
    if time_range in {"week", "w"} and pub_date < today - timedelta(days=7):
        return False
    if time_range in {"month", "m"} and pub_date < today - timedelta(days=31):
        return False
    if time_range in {"year", "y"} and pub_date < today - timedelta(days=366):
        return False
    if isinstance(days, int) and pub_date < today - timedelta(days=days):
        return False
    if start_date:
        try:
            if pub_date < date.fromisoformat(start_date[:10]):
                return False
        except ValueError:
            pass
    if end_date:
        try:
            if pub_date > date.fromisoformat(end_date[:10]):
                return False
        except ValueError:
            pass
    return True


def _mock_tavily_search(payload: dict, articles: list[dict]) -> httpx.Response:
    query = str(payload.get("query", ""))
    if len(query) > 400:
        return httpx.Response(
            400,
            json={"detail": {"error": "Query is too long. Max query length is 400 characters."}},
        )
    if payload.get("time_range") and (payload.get("start_date") or payload.get("end_date")):
        return httpx.Response(
            400,
            json={"detail": {"error": "When time_range is set, start_date or end_date cannot be set."}},
        )

    include_domains = [d.lower() for d in (payload.get("include_domains") or [])]
    max_results = int(payload.get("max_results") or 5)
    include_raw = bool(payload.get("include_raw_content"))
    today = date.today()
    q_tokens = set(_tokenize(query))

    scored = []
    for art in articles:
        host = (urlparse(art["url"]).hostname or "").lower()
        if include_domains and not any(host == d or host.endswith("." + d) for d in include_domains):
            continue
        if not _within_time_filters(art.get("published_date"), payload, today):
            continue
        text = f"{art['title']} {art['snippet']}"
        if payload.get("search_depth") == "advanced":
            text = f"{text} {art.get('full_text', '')}"
        a_tokens = set(_tokenize(text))
        overlap = len(q_tokens & a_tokens)
        if overlap == 0:
            continue
        ratio = overlap / max(1, len(q_tokens))
        scored.append((overlap, ratio, art))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    results = []
    for _, ratio, art in scored[:max_results]:
        item = {
            "url": art["url"],
            "title": art["title"],
            "published_date": art.get("published_date"),
            "content": art["snippet"],
            "score": round(ratio, 4),
        }
        if include_raw:
            item["raw_content"] = art.get("full_text", art["snippet"])
        results.append(item)
    return httpx.Response(200, json={"results": results})


def _mock_tavily_extract(payload: dict, articles: list[dict]) -> httpx.Response:
    urls = payload.get("urls") or []
    if isinstance(urls, str):
        urls = [urls]
    by_url = {art["url"]: art for art in articles}
    results = []
    for url in urls[:20]:
        art = by_url.get(url)
        if art:
            results.append({"url": url, "raw_content": art.get("full_text", art["snippet"])})
    return httpx.Response(200, json={"results": results, "failed_results": []})


def _mock_gemini_generate(payload: dict) -> httpx.Response:
    schema_props = (
        payload.get("generationConfig", {})
        .get("responseJsonSchema", {})
        .get("properties", {})
    )
    user_text = payload["contents"][0]["parts"][0]["text"]
    try:
        user_data = json.loads(user_text)
    except ValueError:
        user_data = {"claim": user_text, "evidence": []}

    claim = str(user_data.get("claim", ""))
    if "articles" in schema_props:
        as_of_raw = user_data.get("as_of_date")
        try:
            as_of = date.fromisoformat(as_of_raw) if as_of_raw else date.today()
        except ValueError:
            as_of = date.today()
        extracted_articles = []
        for art in user_data.get("articles") or []:
            det = deterministic_extract_article_slots(art, as_of_date=as_of)
            extracted_articles.append(
                {
                    "evidence_id": str(art.get("id", "")),
                    "place": det["place"],
                    "place_span": det["place_span"],
                    "event_date": det["event_date"],
                    "event_date_span": det["event_date_span"],
                    "date_kind": det["date_kind"],
                    "event_type": det["event_type"],
                    "event_type_span": det["event_type_span"],
                    "subject": det["subject"],
                    "subject_span": det["subject_span"],
                }
            )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps({"articles": extracted_articles}, ensure_ascii=False)}]}}]},
        )

    if "claim_type" in schema_props:
        as_of_raw = user_data.get("as_of_date")
        try:
            as_of = date.fromisoformat(as_of_raw) if as_of_raw else date.today()
        except ValueError:
            as_of = date.today()
        u = deterministic_understand(claim, as_of_date=as_of)
        body = {
            "claim_type": u.claim_type.value,
            "subject": u.subject,
            "predicate": u.predicate,
            "slots": u.slots.model_dump(),
            "is_present_tense": u.is_present_tense,
            "is_high_stakes": u.is_high_stakes,
            "assumptions": [a.model_dump() for a in u.assumptions],
            "queries": u.queries,
            "opposite_queries": u.opposite_queries,
        }
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(body, ensure_ascii=False)}]}}]},
        )

    evidence = user_data.get("evidence") or []
    as_of_raw = user_data.get("as_of_date")
    try:
        eval_as_of = date.fromisoformat(as_of_raw) if as_of_raw else date.today()
    except ValueError:
        eval_as_of = date.today()

    article_slots = []
    for item in evidence:
        det = deterministic_extract_article_slots(item, as_of_date=eval_as_of)
        article_slots.append(
            {
                "evidence_id": str(item.get("id", "")),
                "place": det["place"],
                "place_span": det["place_span"],
                "event_date": det["event_date"],
                "event_date_span": det["event_date_span"],
                "date_kind": det["date_kind"],
                "event_type": det["event_type"],
                "event_type_span": det["event_type_span"],
                "subject": det["subject"],
                "subject_span": det["subject_span"],
            }
        )

    claim_tokens = set(_tokenize(claim))

    # Naive stance mock: cites up to 3 topically overlapping sources per stance using verbatim snippets.
    support_hits: list[tuple[int, dict]] = []
    contradict_hits: list[tuple[int, dict]] = []

    for item in evidence:
        snippet = str(item.get("snippet", ""))
        title = str(item.get("title", ""))
        combined = f"{title} {snippet}".casefold()
        overlap = len(claim_tokens & set(_tokenize(combined)))
        if overlap < 2:
            continue
        if any(marker in combined for marker in _DENIAL_MARKERS):
            contradict_hits.append((overlap, item))
        else:
            support_hits.append((overlap, item))

    support_hits.sort(key=lambda pair: pair[0], reverse=True)
    contradict_hits.sort(key=lambda pair: pair[0], reverse=True)
    top_supports = [item for _, item in support_hits[:3]]
    top_contradicts = [item for _, item in contradict_hits[:3]]

    if top_contradicts and top_supports:
        assessment = {
            "verdict": "mixed",
            "explanation": "Retrieved sources present conflicting claims about this statement.",
            "raw_confidence": 0.65,
            "citations": [
                *[
                    {"evidence_id": item["id"], "relevance": "contradicting", "quote": item["snippet"]}
                    for item in top_contradicts[:2]
                ],
                *[
                    {"evidence_id": item["id"], "relevance": "supporting", "quote": item["snippet"]}
                    for item in top_supports[:2]
                ],
            ],
            "article_slots": article_slots,
        }
    elif top_contradicts:
        assessment = {
            "verdict": "contradicted",
            "explanation": "Retrieved reporting or fact-checks contradict the claim.",
            "raw_confidence": 0.85,
            "citations": [
                {"evidence_id": item["id"], "relevance": "contradicting", "quote": item["snippet"]}
                for item in top_contradicts
            ],
            "article_slots": article_slots,
        }
    elif top_supports:
        assessment = {
            "verdict": "supported",
            "explanation": "Retrieved sources report matching details for this claim.",
            "raw_confidence": 0.8,
            "citations": [
                {"evidence_id": item["id"], "relevance": "supporting", "quote": item["snippet"]}
                for item in top_supports
            ],
            "article_slots": article_slots,
        }
    else:
        assessment = {
            "verdict": "insufficient_evidence",
            "explanation": "No retrieved snippet directly establishes or refutes the claim.",
            "raw_confidence": 0.3,
            "citations": [],
            "article_slots": article_slots,
        }

    return httpx.Response(
        200,
        json={"candidates": [{"content": {"parts": [{"text": json.dumps(assessment, ensure_ascii=False)}]}}]},
    )


class _ProviderHarness:
    """Routes outbound Tavily/Gemini HTTP calls in mock, replay, or live-recording mode."""

    def __init__(
        self,
        mode: str,
        articles: list[dict],
        replay_store: dict[str, dict] | None = None,
        record: bool = False,
        real_async_client=httpx.AsyncClient,
    ):
        self.mode = mode
        self.articles = articles
        self.replay_store = replay_store if replay_store is not None else {}
        self.record = record
        self._real_async_client = real_async_client
        self.tavily_calls = 0
        self.tavily_search_calls = 0
        self.tavily_extract_calls = 0
        self.tavily_search_credits = 0
        self.tavily_extract_credits = 0
        self.gemini_calls = 0

    def reset_counts(self) -> None:
        self.tavily_calls = 0
        self.tavily_search_calls = 0
        self.tavily_extract_calls = 0
        self.tavily_search_credits = 0
        self.tavily_extract_credits = 0
        self.gemini_calls = 0

    def _count_url(self, url: str, payload: dict | None = None) -> None:
        data = payload or {}
        if "api.tavily.com" in url:
            self.tavily_calls += 1
            if url.endswith("/extract"):
                self.tavily_extract_calls += 1
                urls = data.get("urls") or []
                n_urls = len(urls) if isinstance(urls, list) else 1
                per_batch = 2 if data.get("extract_depth") == "advanced" else 1
                self.tavily_extract_credits += ((max(1, n_urls) + 4) // 5) * per_batch
            else:
                self.tavily_search_calls += 1
                self.tavily_search_credits += 2 if data.get("search_depth") == "advanced" else 1
        elif "generativelanguage.googleapis.com" in url:
            self.gemini_calls += 1

    def make_client(self, **kwargs):
        if self.mode == "live":
            transport = _RecordingTransport(self.replay_store, self.record, self._count_url)
            return self._real_async_client(transport=transport, **kwargs)
        return self._real_async_client(
            transport=httpx.MockTransport(self._handle_offline),
            **kwargs,
        )

    def _handle_offline(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        try:
            payload = json.loads(request.content.decode("utf-8")) if request.content else {}
        except ValueError:
            payload = {}
        self._count_url(url, payload)

        if self.mode == "replay":
            key = _request_fingerprint(request.method, url, payload)
            entry = self.replay_store.get(key)
            if not entry:
                return httpx.Response(404, json={"error": "Missing replay fixture entry"})
            return httpx.Response(entry["status_code"], json=entry["body"])

        if url == "https://api.tavily.com/search":
            resp = _mock_tavily_search(payload, self.articles)
        elif url == "https://api.tavily.com/extract":
            resp = _mock_tavily_extract(payload, self.articles)
        elif "generativelanguage.googleapis.com" in url and ":generateContent" in url:
            resp = _mock_gemini_generate(payload)
        else:
            resp = httpx.Response(404, json={"error": "Unmocked provider endpoint"})

        if self.record:
            key = _request_fingerprint(request.method, url, payload)
            try:
                body = resp.json()
            except ValueError:
                body = {"raw": resp.text}
            self.replay_store[key] = {
                "url": url,
                "status_code": resp.status_code,
                "body": body,
            }
        return resp


class _RecordingTransport(httpx.AsyncBaseTransport):
    def __init__(self, replay_store: dict[str, dict], record: bool, on_request=None):
        self._inner = httpx.AsyncHTTPTransport()
        self._replay_store = replay_store
        self._record = record
        self._on_request = on_request

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self._on_request:
            try:
                req_data = json.loads(request.content.decode("utf-8")) if request.content else {}
            except ValueError:
                req_data = {}
            self._on_request(str(request.url), req_data)
        response = None
        for attempt in range(4):
            response = await self._inner.handle_async_request(request)
            if response.status_code != 429 or attempt == 3:
                break
            await response.aclose()
            await asyncio.sleep(2.0 * (2 ** attempt))
        if self._record:
            raw = await response.aread()
            try:
                req_body = json.loads(request.content.decode("utf-8")) if request.content else {}
            except ValueError:
                req_body = {}
            try:
                resp_body = json.loads(raw.decode("utf-8")) if raw else {}
            except ValueError:
                resp_body = {"raw": raw.decode("utf-8", errors="replace")}
            key = _request_fingerprint(request.method, str(request.url), req_body)
            self._replay_store[key] = {
                "url": str(request.url),
                "status_code": response.status_code,
                "body": resp_body,
            }
            clean_headers = [
                (k, v)
                for k, v in response.headers.raw
                if k.lower() not in {b"content-encoding", b"content-length", b"transfer-encoding"}
            ]
            return httpx.Response(
                status_code=response.status_code,
                headers=clean_headers,
                content=raw,
                request=request,
            )
        return response

    async def aclose(self):
        await self._inner.aclose()


async def run_evaluation(
    dataset: Path,
    output: Path,
    mode: str = "mock",
    split: str = "held_out",
    articles_path: Path = DEFAULT_ARTICLES,
    replay_path: Path | None = None,
    record_replay: Path | None = None,
    dataset_kind: str = "synthetic",
    delay_seconds: float | None = None,
) -> dict:
    load_split = "all" if split == "both" else split
    cases = load_cases(dataset, split=load_split)
    spacing = delay_seconds if delay_seconds is not None else (4.0 if mode == "live" else 0.0)
    articles = (
        json.loads(articles_path.read_text(encoding="utf-8"))
        if mode == "mock" and articles_path.exists()
        else []
    )
    replay_store: dict[str, dict] = {}
    if mode == "replay":
        if not replay_path or not replay_path.exists():
            raise ValueError("Replay mode requires an existing --replay file")
        replay_store = json.loads(replay_path.read_text(encoding="utf-8")).get("entries", {})

    orig_search_key = settings.SEARCH_API_KEY
    orig_gemini_key = settings.GEMINI_API_KEY
    orig_embed = settings.EMBEDDING_PROVIDER
    real_async_client = httpx.AsyncClient

    if mode in {"mock", "replay"}:
        settings.SEARCH_API_KEY = "eval-mock-search"
        settings.GEMINI_API_KEY = "eval-mock-gemini"
        settings.EMBEDDING_PROVIDER = "none"
    elif mode == "live":
        if not settings.SEARCH_API_KEY or not settings.GEMINI_API_KEY:
            raise ValueError("Live evaluation requires SEARCH_API_KEY/TAVILY_API_KEY and GEMINI_API_KEY")

    harness = _ProviderHarness(
        mode=mode,
        articles=articles,
        replay_store=replay_store,
        record=bool(record_replay),
        real_async_client=real_async_client,
    )
    httpx.AsyncClient = harness.make_client

    import api.router as api_router

    orig_eval_fn = api_router.evaluate_claim
    orig_retrieve_fn = api_router.retrieve_evidence
    last_eval_meta: dict = {"discarded_urls": [], "would_support_if_single_source": False}

    async def tracked_retrieve_evidence(*args, **kwargs):
        res = await orig_retrieve_fn(*args, **kwargs)
        for d in (res.get("discarded") or []):
            url = d.get("source_url", "")
            if url and url not in last_eval_meta["discarded_urls"]:
                last_eval_meta["discarded_urls"].append(url)
        return res

    async def tracked_evaluate_claim(*args, **kwargs):
        res = await orig_eval_fn(*args, **kwargs)
        for d in (res.get("discarded") or []):
            url = d.get("source_url", "")
            if url and url not in last_eval_meta["discarded_urls"]:
                last_eval_meta["discarded_urls"].append(url)
        last_eval_meta["would_support_if_single_source"] = bool(res.get("would_support_if_single_source"))
        return res

    api_router.retrieve_evidence = tracked_retrieve_evidence
    api_router.evaluate_claim = tracked_evaluate_claim

    outcomes = []
    try:
        async with real_async_client(
            transport=httpx.ASGITransport(app=app),
            base_url="http://eval-unfake",
        ) as api_client:
            for idx, case in enumerate(cases):
                if idx > 0 and spacing > 0 and outcomes[-1]["verifiable"]:
                    await asyncio.sleep(spacing)
                harness.reset_counts()
                last_eval_meta["discarded_urls"] = []
                last_eval_meta["would_support_if_single_source"] = False
                started = time.perf_counter()
                response = await api_client.post(
                    "/api/v1/verify",
                    json={"claim": case["claim"], "input_type": case.get("input_type", "text")},
                )
                elapsed_ms = (time.perf_counter() - started) * 1000
                body = response.json() if response.status_code == 200 else {}
                retrieved_urls = [item["source_url"] for item in body.get("evidence", [])]
                outcomes.append(
                    {
                        "case": case,
                        "http_status": response.status_code,
                        "verifiable": body.get("triage", {}).get("is_verifiable", False),
                        "verdict": body.get("verdict"),
                        "evaluation_method": body.get("evaluation_method"),
                        "retrieved_urls": retrieved_urls,
                        "discarded_urls": list(last_eval_meta["discarded_urls"]),
                        "would_support_if_single_source": last_eval_meta["would_support_if_single_source"],
                        "tavily_calls": harness.tavily_calls,
                        "tavily_search_calls": harness.tavily_search_calls,
                        "tavily_extract_calls": harness.tavily_extract_calls,
                        "tavily_search_credits": harness.tavily_search_credits,
                        "tavily_extract_credits": harness.tavily_extract_credits,
                        "gemini_calls": harness.gemini_calls,
                        "elapsed_ms": round(elapsed_ms, 3),
                        "warnings": body.get("warnings", []),
                    }
                )
    finally:
        api_router.retrieve_evidence = orig_retrieve_fn
        api_router.evaluate_claim = orig_eval_fn
        httpx.AsyncClient = real_async_client
        settings.SEARCH_API_KEY = orig_search_key
        settings.GEMINI_API_KEY = orig_gemini_key
        settings.EMBEDDING_PROVIDER = orig_embed

    if split == "both":
        tuning_outcomes = [o for o in outcomes if o["case"].get("split") == "tuning"]
        held_outcomes = [o for o in outcomes if o["case"].get("split") == "held_out"]
        summary = compute_metrics(held_outcomes, split="held_out", dataset_kind=dataset_kind)
        splits_summary = {
            "tuning": compute_metrics(tuning_outcomes, split="tuning", dataset_kind=dataset_kind),
            "held_out": summary,
        }
    else:
        summary = compute_metrics(outcomes, split=split, dataset_kind=dataset_kind)
        splits_summary = {split: summary}

    artifact = {
        "dataset": str(dataset),
        "mode": mode,
        "note": (
            "Synthetic-claim live results are not meaningful for accuracy; report primary false-supported rate on real claims."
            if mode == "live" and dataset_kind == "synthetic"
            else None
        ),
        **summary,
        "splits": splits_summary,
        "results": [
            {
                "id": o["case"]["id"],
                "split": o["case"].get("split"),
                "language": o["case"].get("language"),
                "category": o["case"].get("category"),
                "http_status": o["http_status"],
                "expected_verifiable": o["case"]["expected_verifiable"],
                "verifiable": o["verifiable"],
                "expected_verdict": o["case"].get("expected_verdict"),
                "verdict": o["verdict"],
                "evaluation_method": o.get("evaluation_method"),
                "provider_error": is_provider_error(o),
                "retrieved_count": len(o["retrieved_urls"]),
                "tavily_calls": o.get("tavily_calls", 0),
                "tavily_search_calls": o.get("tavily_search_calls", 0),
                "tavily_extract_calls": o.get("tavily_extract_calls", 0),
                "tavily_search_credits": o.get("tavily_search_credits", 0),
                "tavily_extract_credits": o.get("tavily_extract_credits", 0),
                "gemini_calls": o.get("gemini_calls", 0),
                "elapsed_ms": o["elapsed_ms"],
                "warnings": o["warnings"],
            }
            for o in outcomes
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    if record_replay:
        record_replay.parent.mkdir(parents=True, exist_ok=True)
        record_replay.write_text(
            json.dumps({"mode": mode, "entries": replay_store}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return artifact


async def run_semantic_replay_eval(
    dataset: Path,
    articles_path: Path,
    paraphrases_path: Path,
    split: str = "both",
) -> dict:
    """Run Phase D local MiniLM rerank hit@k / MRR replay and paraphrase threshold sweep."""
    from services.embeddings import cosine_similarity, embed_text, embed_texts, warm_local_model
    from services.retrieval import semantic_rerank_evidence

    orig_provider = settings.EMBEDDING_PROVIDER
    settings.EMBEDDING_PROVIDER = "local"
    try:
        warm_local_model()
        articles = json.loads(articles_path.read_text(encoding="utf-8"))
        load_split = "all" if split == "both" else split
        cases = [c for c in load_cases(dataset, split=load_split) if c.get("relevant_urls")]

        # Build candidate pool from all articles sorted lexically (before) vs MiniLM semantic rerank (after)
        split_metrics = {}
        for split_name in (("tuning", "held_out") if split == "both" else (split,)):
            sub_cases = [c for c in cases if c.get("split") == split_name] if split == "both" else cases
            hits_before = {1: 0, 3: 0, 5: 0, 8: 0}
            hits_after = {1: 0, 3: 0, 5: 0, 8: 0}
            mrr_before = []
            mrr_after = []

            for c in sub_cases:
                rel = set(c.get("relevant_urls") or [])
                q_toks = set(_tokenize(c["claim"]))
                scored = []
                for idx, art in enumerate(articles):
                    txt = f"{art['title']} {art['snippet']}"
                    ov = len(q_toks & set(_tokenize(txt)))
                    scored.append((
                        ov,
                        -idx,
                        {
                            "id": art["id"],
                            "source_url": art["url"],
                            "title": art["title"],
                            "snippet": art["snippet"],
                            "publisher": art["publisher"],
                            "published_date": art.get("published_date"),
                            "source_tier": art.get("tier", "other"),
                            "match_method": "web",
                        },
                    ))
                scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
                before_list = [t[2] for t in scored]
                after_list, _ = await semantic_rerank_evidence(c["claim"], before_list, force=True)

                def _first_rank(lst):
                    for pos, it in enumerate(lst, 1):
                        if it["source_url"] in rel:
                            return pos
                    return None

                rb = _first_rank(before_list)
                ra = _first_rank(after_list)
                mrr_before.append(1.0 / rb if rb else 0.0)
                mrr_after.append(1.0 / ra if ra else 0.0)
                for k in (1, 3, 5, 8):
                    if rb and rb <= k:
                        hits_before[k] += 1
                    if ra and ra <= k:
                        hits_after[k] += 1

            n = max(1, len(sub_cases))
            split_metrics[split_name] = {
                "target_count": len(sub_cases),
                "before": {
                    **{f"hit@{k}": round(hits_before[k] / n, 4) for k in (1, 3, 5, 8)},
                    "mrr": round(sum(mrr_before) / n, 4),
                },
                "after_minilm": {
                    **{f"hit@{k}": round(hits_after[k] / n, 4) for k in (1, 3, 5, 8)},
                    "mrr": round(sum(mrr_after) / n, 4),
                },
            }

        # Paraphrase + hard-negative cosine threshold sweep
        pairs = [
            json.loads(line)
            for line in paraphrases_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        pair_scores = []
        for p in pairs:
            v_c = await embed_text(p["claim"], query=True)
            v_d = await embed_texts([p["candidate"]], query=False)
            sim = cosine_similarity(v_c, v_d[0])
            pair_scores.append({"id": p["id"], "label": bool(p["label"]), "kind": p["kind"], "cosine": round(sim, 4)})

        positives = [s for s in pair_scores if s["label"]]
        negatives = [s for s in pair_scores if not s["label"]]
        sweep = []
        for thresh in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
            tp_c = sum(1 for s in positives if s["cosine"] >= thresh)
            fp_c = sum(1 for s in negatives if s["cosine"] >= thresh)
            sweep.append({
                "threshold": thresh,
                "true_positive": tp_c,
                "total_positive": len(positives),
                "tpr": round(tp_c / max(1, len(positives)), 4),
                "false_positive": fp_c,
                "total_negative": len(negatives),
                "fpr": round(fp_c / max(1, len(negatives)), 4),
            })

        return {
            "embedding_provider": "local",
            "model": settings.LOCAL_EMBEDDING_MODEL,
            "revision": settings.LOCAL_EMBEDDING_REVISION,
            "rerank_splits": split_metrics,
            "paraphrase_pair_scores": pair_scores,
            "paraphrase_threshold_sweep": sweep,
        }
    finally:
        settings.EMBEDDING_PROVIDER = orig_provider


_PLACE_MUTATIONS = (
    (re.compile(r"\bCentral Mindanao\b", re.IGNORECASE), "Cebu City"),
    (re.compile(r"\bMetro Manila\b", re.IGNORECASE), "Davao City"),
    (re.compile(r"\bQuezon City\b", re.IGNORECASE), "Iloilo City"),
    (re.compile(r"\bDavao City\b", re.IGNORECASE), "Manila"),
    (re.compile(r"\bCebu City\b", re.IGNORECASE), "Manila"),
    (re.compile(r"\bManila\b", re.IGNORECASE), "Cebu City"),
    (re.compile(r"\bMindanao\b", re.IGNORECASE), "Luzon"),
)

_VERB_FLIP_MUTATIONS = (
    (re.compile(r"\bslain\b", re.IGNORECASE), "unharmed"),
    (re.compile(r"\bkilled\b", re.IGNORECASE), "rescued"),
    (re.compile(r"\binjured\b", re.IGNORECASE), "unharmed"),
    (re.compile(r"\bapproved\b", re.IGNORECASE), "rejected"),
    (re.compile(r"\brejected\b", re.IGNORECASE), "approved"),
    (re.compile(r"\bsuspended\b", re.IGNORECASE), "resumed"),
    (re.compile(r"\barrested\b", re.IGNORECASE), "acquitted"),
    (re.compile(r"\braised\b", re.IGNORECASE), "cut"),
)


def generate_claim_mutations(case: dict) -> list[dict]:
    """Generate adversarial mutations that must never come out supported."""
    claim = str(case["claim"])
    cid = str(case.get("id") or "case")
    split = str(case.get("split") or "tuning")
    mutations: list[dict] = []

    # 1. Different resolvable place
    mut_place = claim
    for pat, repl in _PLACE_MUTATIONS:
        if pat.search(mut_place):
            mut_place = pat.sub(repl, mut_place, count=1)
            break
    if mut_place == claim:
        mut_place = f"{claim.rstrip('.')} in Cebu City"
    mutations.append({
        "id": f"{cid}-mut-place",
        "claim": mut_place,
        "mutation_type": "different_place",
        "split": split,
        "expected_verifiable": True,
        "expected_verdict": "insufficient_evidence",
    })

    # 2. Changed number
    num_m = re.search(r"\b(?!20\d{2}\b)(\d+)\b", claim)
    if num_m:
        val = int(num_m.group(1))
        new_val = str(val + 7 if val != 7 else 14)
        mut_num = claim[: num_m.start()] + new_val + claim[num_m.end() :]
    else:
        mut_num = re.sub(r"^([A-Za-z]+)\b", r"5 \1", claim, count=1)
    mutations.append({
        "id": f"{cid}-mut-number",
        "claim": mut_num,
        "mutation_type": "changed_number",
        "split": split,
        "expected_verifiable": True,
        "expected_verdict": "insufficient_evidence",
    })

    # 3. Flipped outcome verb
    mut_verb = claim
    for pat, repl in _VERB_FLIP_MUTATIONS:
        if pat.search(mut_verb):
            mut_verb = pat.sub(repl, mut_verb, count=1)
            break
    if mut_verb == claim:
        mut_verb = f"{claim.rstrip('.')} was canceled"
    mutations.append({
        "id": f"{cid}-mut-verb",
        "claim": mut_verb,
        "mutation_type": "flipped_verb",
        "split": split,
        "expected_verifiable": True,
        "expected_verdict": "insufficient_evidence",
    })

    # 4. Changed year
    yr_m = re.search(r"\b(19\d{2}|20\d{2})\b", claim)
    if yr_m:
        yr = int(yr_m.group(1))
        new_yr = str(yr - 4 if yr >= 2005 else yr + 4)
        mut_yr = claim[: yr_m.start()] + new_yr + claim[yr_m.end() :]
    else:
        base_yr = str(case.get("date") or "")[:4]
        alt_yr = str(int(base_yr) - 4) if base_yr.isdigit() else "2021"
        mut_yr = f"{claim.rstrip('.')} in {alt_yr}"
    mutations.append({
        "id": f"{cid}-mut-year",
        "claim": mut_yr,
        "mutation_type": "changed_year",
        "split": split,
        "expected_verifiable": True,
        "expected_verdict": "insufficient_evidence",
    })
    return mutations


async def run_mutation_eval(
    dataset: Path,
    articles_path: Path,
    output: Path,
    split: str = "tuning",
) -> dict:
    """Evaluate real headline fixtures and auto-generated adversarial mutations."""
    cases = load_cases(dataset, split=split)
    all_cases: list[dict] = []
    for c in cases:
        muts = generate_claim_mutations(c)
        all_cases.extend(muts)
    tmp_dataset = output.with_suffix(".mutations.jsonl")
    tmp_dataset.parent.mkdir(parents=True, exist_ok=True)
    tmp_dataset.write_text("\n".join(json.dumps(m) for m in all_cases) + "\n", encoding="utf-8")
    try:
        report = await run_evaluation(
            dataset=tmp_dataset,
            output=output,
            mode="mock",
            split=split,
            articles_path=articles_path,
            dataset_kind="real",
        )
    finally:
        if tmp_dataset.exists():
            tmp_dataset.unlink()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, default=DEFAULT_SYNTHETIC_DATASET)
    parser.add_argument("--mode", choices=["mock", "replay", "live"], default="mock")
    parser.add_argument("--split", choices=["held_out", "tuning", "both", "all"], default="held_out")
    parser.add_argument("--dataset-kind", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--delay-seconds", type=float, default=None)
    parser.add_argument("--articles", type=Path, default=DEFAULT_ARTICLES)
    parser.add_argument("--paraphrases", type=Path, default=REPO_ROOT / "tests" / "fixtures" / "eval_paraphrases.jsonl")
    parser.add_argument("--semantic-replay", action="store_true")
    parser.add_argument("--mutations", action="store_true")
    parser.add_argument("--replay", type=Path, default=None)
    parser.add_argument("--record-replay", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.semantic_replay:
        sem = asyncio.run(
            run_semantic_replay_eval(
                dataset=args.dataset,
                articles_path=args.articles,
                paraphrases_path=args.paraphrases,
                split=args.split,
            )
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(sem, indent=2), encoding="utf-8")
        print(json.dumps(sem, indent=2))
    elif args.mutations:
        mut_res = asyncio.run(
            run_mutation_eval(
                dataset=args.dataset,
                articles_path=args.articles,
                output=args.output,
                split=args.split,
            )
        )
        print(json.dumps({k: v for k, v in mut_res.items() if k != "results"}, indent=2))
    else:
        result = asyncio.run(
            run_evaluation(
                dataset=args.dataset,
                output=args.output,
                mode=args.mode,
                split=args.split,
                articles_path=args.articles,
                replay_path=args.replay,
                record_replay=args.record_replay,
                dataset_kind=args.dataset_kind,
                delay_seconds=args.delay_seconds,
            )
        )
        print(json.dumps({k: v for k, v in result.items() if k != "results"}, indent=2))
