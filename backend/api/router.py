"""
API route definitions.

All routes are mounted under /api/v1 by main.py.
"""

import time
from datetime import datetime
import asyncio
import uuid

from fastapi import APIRouter, HTTPException

from api.schemas import (
    AssumptionItem,
    ClosestMatchItem,
    DiscardedSummary,
    ErrorResponse,
    EvidenceItem,
    EvidenceRelevance,
    EvidenceSourceType,
    EvidenceSpanSummary,
    InputType,
    SlotOutcomeItem,
    TriageResult,
    Verdict,
    VerifyRequest,
    VerifyResponse,
    VerifyStatus,
)
from services import headline_match
from services.claim_interpretation import normalize_informal
from services.preprocessor import normalize_claim
from services.triage import triage_claim
from services.budget import ExtractBudget, GeminiCallBudget, get_live_pubdate_counters
from services.claim_understanding import ClaimType, understand_claim
from services.retrieval import retrieve_evidence
from services.evaluator import evaluate_claim, get_validation_rejection_counters
from config import settings
from version import APP_VERSION, build_info
from scripts.check_providers import check as check_providers

router = APIRouter()
_readiness = None
_readiness_lock = asyncio.Lock()
_jobs = {}
_job_tasks = set()


@router.post('/verifications', status_code=202)
async def start_verification(request: VerifyRequest):
    """Keep browser requests short while live providers finish asynchronously."""
    now = time.monotonic()
    for key, job in list(_jobs.items()):
        if now - job['created'] > 600 and job['status'] != 'pending':
            del _jobs[key]
    if len(_jobs) >= 32:
        finished = [key for key, job in _jobs.items() if job['status'] != 'pending']
        if finished:
            del _jobs[finished[0]]
        else:
            raise HTTPException(status_code=429, detail='UnFake is busy. Please try again shortly.')
    identifier = uuid.uuid4().hex
    _jobs[identifier] = {'status': 'pending', 'created': now}

    async def run():
        try:
            result = await _verify_claim(request, timeout=75)
            _jobs[identifier].update(status='completed', result=result.model_dump(mode='json'))
        except HTTPException as exc:
            _jobs[identifier].update(status='error', error=str(exc.detail))
        except Exception:
            _jobs[identifier].update(status='error', error='Verification could not be completed. Please try again.')

    task = asyncio.create_task(run())
    _job_tasks.add(task)
    task.add_done_callback(_job_tasks.discard)
    return {'id': identifier, 'status': 'pending'}


@router.get('/verifications/{identifier}')
async def verification_status(identifier: str):
    job = _jobs.get(identifier)
    if not job or time.monotonic() - job['created'] > 600:
        raise HTTPException(status_code=404, detail='This verification expired or the backend restarted. Please try again.')
    return {'id': identifier, **{key: value for key, value in job.items() if key != 'created'}}


def _headline_index_status() -> dict:
    from db.headlines import get_headline_index
    from services.feeds import FEED_STATUS

    try:
        stats = get_headline_index().stats()
    except Exception:
        stats = {'total': 0, 'newest_published': None, 'by_publisher': {}}
    return {**stats, 'enabled': settings.FEEDS_ENABLED, 'last_refresh_at': FEED_STATUS.get('last_refresh_at'),
            'failed_feeds': sum(1 for v in FEED_STATUS.get('feeds', {}).values() if isinstance(v, str))}


@router.get('/health')
async def health():
    return {'service': 'unfake-api', 'version': APP_VERSION, 'status': 'running', 'build': build_info(),
            'live_search_configured': bool(settings.SEARCH_API_KEY),
            'evaluation_configured': bool(settings.GEMINI_API_KEY),
            'evaluation_model': settings.LLM_MODEL if settings.GEMINI_API_KEY else None,
            'embedding_provider': settings.EMBEDDING_PROVIDER,
            'validation_rejections': get_validation_rejection_counters(),
            'live_pubdate_coverage': get_live_pubdate_counters(),
            'live_check': _readiness,
            'headline_index': _headline_index_status()}


@router.post('/readiness')
async def readiness():
    """Explicitly test live providers; reuse the result for five minutes."""
    global _readiness
    async with _readiness_lock:
        if _readiness and time.time() - _readiness['checked_at'] < 300:
            return _readiness
        checks = await check_providers()
        _readiness = {
            'ready': all(item['status'] == 'ok' for item in checks.values()),
            'checked_at': time.time(), 'checks': checks,
        }
        return _readiness


@router.post(
    "/verify",
    response_model=VerifyResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        504: {"model": ErrorResponse, "description": "Processing timeout"},
        500: {"model": ErrorResponse, "description": "Internal error"},
    },
    summary="Verify a claim",
    description="Submit a factual claim for evidence-based verification.",
)
async def verify_claim(request: VerifyRequest) -> VerifyResponse:
    return await _verify_claim(request, timeout=settings.VERIFY_TIMEOUT_SECONDS)


_STATUS_RANK = {"match": 5, "contained": 4, "partial": 3, "mismatch": 2, "conflict": 2, "unknown": 1}
_PUBLIC_STATUS = {"conflict": "mismatch"}


def _aggregate_slot_status(
    comp_key: str,
    claim_value: str,
    evaluated: dict,
    discarded: list[dict],
    mismatch_key: str,
) -> str:
    if not claim_value:
        return "unknown"
    comps = evaluated.get("slot_comparisons") or {}
    evidence = evaluated.get("evidence") or []
    qualifying_ids = list(evaluated.get("qualifying_ids") or [])
    cited_ids = [
        item.get("id")
        for item in evidence
        if item.get("id") and item.get("relevance") in {"supporting", "contradicting"}
    ]
    # Report slot status from evidence that actually counted toward the verdict when there is any.
    pool_ids = qualifying_ids or cited_ids or [item.get("id") for item in evidence if item.get("id")]
    best_status = None
    best_rank = 0
    for eid in pool_ids:
        raw_status = (comps.get(eid) or {}).get(comp_key)
        if raw_status == "not_applicable" or not raw_status:
            continue
        rank = _STATUS_RANK.get(raw_status, 0)
        if rank > best_rank:
            best_rank = rank
            best_status = raw_status
    if best_status:
        return _PUBLIC_STATUS.get(best_status, best_status)
    if discarded and any(mismatch_key in (d.get("mismatch_slots") or []) for d in discarded):
        return "mismatch"
    if not evidence:
        return "unknown"
    # Check across all kept comparisons if any exist
    for comp in comps.values():
        raw_status = comp.get(comp_key)
        if raw_status and raw_status != "not_applicable":
            rank = _STATUS_RANK.get(raw_status, 0)
            if rank > best_rank:
                best_rank = rank
                best_status = raw_status
    return _PUBLIC_STATUS.get(best_status or "unknown", best_status or "unknown")


def _build_phase_g_fields(understanding, evaluated: dict, retrieval_discarded: list[dict] | None = None) -> dict:
    discarded = [*(retrieval_discarded or []), *(evaluated.get("discarded") or [])]
    overridden = {
        a.field for a in (understanding.assumptions or []) if getattr(a, "user_specified", False)
    }

    what_val = (understanding.slots.what or "").strip()
    where_val = (understanding.slots.where or "").strip()
    when_val = (understanding.resolved_date or understanding.slots.when or "").strip()
    subj_val = (understanding.subject or "").strip()

    what_status = _aggregate_slot_status("event_type", what_val, evaluated, discarded, "event_type")
    where_status = _aggregate_slot_status("place", where_val, evaluated, discarded, "place")
    when_status = _aggregate_slot_status("date", when_val, evaluated, discarded, "date")
    subj_status = _aggregate_slot_status("subject", subj_val, evaluated, discarded, "subject")
    if subj_status == "unknown" and subj_val and understanding.claim_type != ClaimType.PERSON_STATUS:
        subj_norm = subj_val.casefold()
        ev_text = " ".join(
            f"{item.get('title', '')} {item.get('snippet', '')}".casefold()
            for item in (evaluated.get("evidence") or [])
        )
        if ev_text and subj_norm in ev_text:
            subj_status = "match"

    assumptions_by_field = {a.field: a for a in (understanding.assumptions or [])}
    slot_outcomes = {
        "what": SlotOutcomeItem(
            slot="what",
            claim_value=what_val[:300],
            status=what_status,
            user_specified=False,
        ),
        "where": SlotOutcomeItem(
            slot="where",
            claim_value=where_val[:200],
            status=where_status,
            user_specified="where" in overridden,
            note=(assumptions_by_field["where"].note if "where" in assumptions_by_field else ""),
        ),
        "when": SlotOutcomeItem(
            slot="when",
            claim_value=when_val[:100],
            status=when_status,
            user_specified="when" in overridden,
            note=(assumptions_by_field["when"].note if "when" in assumptions_by_field else ""),
        ),
        "subject": SlotOutcomeItem(
            slot="subject",
            claim_value=subj_val[:200],
            status=subj_status,
            user_specified="subject" in overridden,
            note=(assumptions_by_field["subject"].note if "subject" in assumptions_by_field else ""),
        ),
    }

    missing_slots: list[str] = []
    if not where_val or where_status in {"unknown", "mismatch"}:
        missing_slots.append("where")
    if (not understanding.resolved_date and not when_val) or when_status in {"unknown", "mismatch"}:
        missing_slots.append("when")
    if (not subj_val) or understanding.subject_ambiguous or subj_status in {"unknown", "partial", "mismatch"}:
        missing_slots.append("subject")
    if not what_val or what_status == "mismatch":
        missing_slots.append("what")

    searched_queries = list(
        dict.fromkeys([*(understanding.queries or []), *(understanding.opposite_queries or [])])
    )[:6]

    discard_reasons: list[str] = []
    for item in discarded:
        reason = str(item.get("reason") or "").strip()
        if reason and reason not in discard_reasons:
            discard_reasons.append(reason[:120])

    kept_ids = {item.get("id") for item in (evaluated.get("evidence") or []) if item.get("id")}
    spans_map = evaluated.get("evidence_spans") or {}
    ordered_span_ids = [eid for eid in spans_map if eid in kept_ids] + [
        eid for eid in spans_map if eid not in kept_ids
    ]
    evidence_spans: list[EvidenceSpanSummary] = []
    for eid in ordered_span_ids[: settings.MAX_EVIDENCE]:
        sp = spans_map.get(eid) or {}
        evidence_spans.append(
            EvidenceSpanSummary(
                evidence_id=str(eid),
                place=str((sp.get("place") or {}).get("value") or "unknown")[:200],
                place_span=str((sp.get("place") or {}).get("span") or "")[:250],
                event_date=str((sp.get("event_date") or {}).get("value") or "unknown")[:64],
                event_date_span=str((sp.get("event_date") or {}).get("span") or "")[:120],
                event_type=str((sp.get("event_type") or {}).get("value") or "unknown")[:80],
                subject=str((sp.get("subject") or {}).get("value") or "unknown")[:200],
            )
        )

    return {
        "slot_outcomes": slot_outcomes,
        "assumptions": [
            AssumptionItem(**a.model_dump()) for a in (understanding.assumptions or [])
        ],
        "searched_queries": searched_queries,
        "missing_slots": missing_slots,
        "discarded_summary": DiscardedSummary(
            count=len(discarded),
            reasons=discard_reasons[:10],
        ),
        "evidence_spans": evidence_spans,
        "closest_matches": [
            ClosestMatchItem(**cm) for cm in (evaluated.get("closest_matches") or [])[:3]
        ],
    }


async def _verify_claim(request: VerifyRequest, timeout: float) -> VerifyResponse:
    """
    Verify a factual claim against available evidence.

    Pipeline:
      1. Preprocess & normalize raw claim text
      2. Triage claim: filter out opinions, questions, casual slang
      3. If non-verifiable: return immediately (status: triage_rejected)
      4. If verifiable: coordinate evidence retrieval & RAG evaluation
    """
    start_time = time.perf_counter()

    # ── Step 1: Preprocessing & Normalization ────────────────────────
    normalized = normalize_claim(request.claim)
    if not normalized:
        raise HTTPException(
            status_code=422,
            detail="Claim text contains only formatting noise or invalid characters.",
        )

    # ── Step 2: Rule-Based Claim Triage ──────────────────────────────
    triage_result = triage_claim(normalized)

    # ── Step 3: Early Exit if Non-Verifiable ──────────────────────────
    if not triage_result["is_verifiable"]:
        processing_time = int((time.perf_counter() - start_time) * 1000)
        return VerifyResponse(
            status=VerifyStatus.TRIAGE_REJECTED,
            verdict=None,
            explanation=(
                f"This text was not submitted for verification because it appears to be a "
                f"{triage_result['category'].replace('_', ' ').lower()} rather than an empirical factual claim. "
                f"{triage_result['reason']}"
            ),
            confidence=None,
            triage=TriageResult(
                is_verifiable=False,
                category=triage_result["category"],
                reason=triage_result["reason"],
            ),
            evidence=[],
            original_claim=request.claim,
            input_type=request.input_type,
            processing_time_ms=processing_time,
        )

    # Typos and spacing ("tommorow", "naka kulong") are fixed after triage so every later stage sees clean text.
    normalized = normalize_informal(normalized)
    timings = {'preprocess_triage_ms': round((time.perf_counter() - start_time) * 1000, 3)}
    deadline_monotonic = time.monotonic() + timeout
    # 1 understanding + 1 evaluation + 1 validation retry (the headline judge adds its own call when used).
    budget = GeminiCallBudget(max_calls=int((settings.VERDICT_POLICY or {}).get("gemini_max_calls", 3)))

    # ── Step 4: Headline match — "did a trusted outlet publish this?" ────
    extra_evidence: list[dict] = []
    refining = any((request.subject_override, request.place_override, request.date_override,
                    request.claim_interpretation_override))
    if not refining:
        matched_at = time.perf_counter()
        try:
            decision = await asyncio.wait_for(
                headline_match.match_claim(
                    normalized, page_context=request.page_context, budget=budget,
                    deadline_monotonic=deadline_monotonic,
                ),
                timeout=settings.HEADLINE_STAGE_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            decision = headline_match.MatchDecision()
        timings['headline_match_ms'] = round((time.perf_counter() - matched_at) * 1000, 3)
        if decision.decisive and decision.best is not None:
            payload = headline_match.build_payload(decision)
            return VerifyResponse(
                status=VerifyStatus.COMPLETED, verdict=payload['verdict'], explanation=payload['explanation'],
                confidence=None, confidence_kind='unavailable',
                evaluation_method=f'headline_match_{decision.via or "index"}',
                triage=TriageResult(**triage_result),
                evidence=[EvidenceItem(**item) for item in payload['evidence']],
                warnings=payload['warnings'], timings=timings, original_claim=request.claim,
                input_type=request.input_type, headline_match=payload['headline_match'],
                processing_time_ms=int((time.perf_counter() - start_time) * 1000),
            )
        extra_evidence = headline_match.to_evidence(decision)

    async def run_pipeline():
        extract_budget = ExtractBudget(max_calls=settings.MAX_EXTRACT_CALLS_PER_CLAIM)
        understood_at = time.perf_counter()
        understanding = await understand_claim(
            normalized,
            budget=budget,
            subject_override=request.subject_override,
            place_override=request.place_override,
            date_override=request.date_override,
            interpretation_override=request.claim_interpretation_override,
        )
        timings['understanding_ms'] = round((time.perf_counter() - understood_at) * 1000, 3)
        retrieved_at = time.perf_counter()
        retrieved = await retrieve_evidence(
            normalized, understanding, deadline_monotonic, extract_budget, extra_evidence=extra_evidence
        )
        timings['retrieval_ms'] = round((time.perf_counter() - retrieved_at) * 1000, 3)
        evaluated_at = time.perf_counter()
        evaluated = await evaluate_claim(
            normalized,
            retrieved['evidence'],
            budget=budget,
            understanding=understanding,
            deadline_monotonic=deadline_monotonic,
            extract_budget=extract_budget,
        )
        timings['evaluation_ms'] = round((time.perf_counter() - evaluated_at) * 1000, 3)
        timings.update(evaluated.get('timings') or {})
        phase_g = _build_phase_g_fields(understanding, evaluated, retrieval_discarded=retrieved.get('discarded'))
        explanation = evaluated['explanation']
        if understanding.claim_kind == 'scheduled_announcement' and evaluated['verdict'] == 'insufficient_evidence':
            stamp = datetime.now().strftime('%b %d, %I:%M %p').replace(' 0', ' ')
            explanation = (
                f'No announcement matching \u201c{understanding.canonical_claim or normalized}\u201d was found in the news '
                f'and official sources searched as of {stamp}. Announcements like this usually come from the local '
                'government, DepEd or the school/office itself, so check their official pages. Not finding one does '
                'not mean it is untrue.'
            )
        phase_g.update(
            interpreted_claim=understanding.canonical_claim,
            claim_kind=understanding.claim_kind,
            interpretation_source=understanding.canonical_source,
        )
        return VerifyResponse(
            status=VerifyStatus.COMPLETED, verdict=evaluated['verdict'],
            explanation=explanation, confidence=evaluated['confidence'],
            confidence_kind=evaluated['confidence_kind'], evaluation_method=evaluated['evaluation_method'],
            triage=TriageResult(**triage_result),
            evidence=[EvidenceItem(**item) for item in evaluated['evidence']],
            warnings=retrieved['warnings'] + evaluated['warnings'], timings=timings,
            original_claim=request.claim,
            input_type=request.input_type,
            processing_time_ms=int((time.perf_counter() - start_time) * 1000),
            **phase_g)

    try:
        return await asyncio.wait_for(run_pipeline(), timeout=timeout)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail='Verification timed out. Please try again.')
