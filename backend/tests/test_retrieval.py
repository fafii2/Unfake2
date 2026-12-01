import asyncio
import json
from unittest.mock import AsyncMock
import httpx
import pytest
from config import settings
from db.database import Archive, load_records
from services import retrieval


def test_import_is_idempotent_and_search_preserves_numbers(tmp_path):
    archive = Archive(tmp_path / 'archive.db')
    records = load_records(settings.ARCHIVE_SEED)
    assert archive.import_records(records) == 4
    archive.import_records(records)
    assert len(archive.records()) == 4
    assert archive.search(records[0].claim_text)[0]['match_method'] == 'exact'
    assert archive.search('The Philippines has over 7,000 islands.') == []
    assert archive.search('The hospital budget was announced in 2049.') == []
    assert archive.search(records[0].aliases[0])[0]['match_method'] == 'exact'


def test_vectors_are_model_bound_and_invalidate_on_content_change(tmp_path):
    archive = Archive(tmp_path / 'archive.db')
    records = load_records(settings.ARCHIVE_SEED)
    archive.import_records(records)
    identifier = archive.records()[0]['id']
    archive.set_vector(identifier, 'test-model', [1.0, 0.0])
    assert archive.search('unrelated wording', [1,0], 'test-model')[0]['match_method'] == 'vector'
    assert not archive.search('unrelated wording', [1,0], 'other-model')
    archive.import_records(records)
    assert next(row for row in archive.records() if row['id'] == identifier)['embedding'] is not None
    changed = next(record for record in records if record.claim_text == json.loads(next(row for row in archive.records() if row['id'] == identifier)['document'])['claim_text'])
    changed.snippet = 'A revised reviewed summary.'
    archive.import_records([changed])
    assert next(row for row in archive.records() if row['id'] == identifier)['embedding'] is None


def test_dual_streams_run_concurrently_and_deduplicate(monkeypatch):
    async def run():
        archive_started, web_started = asyncio.Event(), asyncio.Event()
        item = {'id': 'one', 'source_url': 'https://verafiles.org/a'}
        async def archive(claim):
            archive_started.set()
            await asyncio.wait_for(web_started.wait(), 0.5)
            return [item], []
        async def web(claim):
            web_started.set()
            await asyncio.wait_for(archive_started.wait(), 0.5)
            return [{**item, 'id': 'web-one'}], []
        monkeypatch.setattr(retrieval, 'archive_search', archive)
        monkeypatch.setattr(retrieval, 'web_search', web)
        result = await retrieval.retrieve_evidence('claim')
        assert len(result['evidence']) == 1
        assert result['warnings'] == []
    asyncio.run(run())


def test_provider_failure_retains_archive(monkeypatch):
    monkeypatch.setattr(retrieval, 'web_search', AsyncMock(side_effect=httpx.ReadTimeout('timeout')))
    result = asyncio.run(retrieval.retrieve_evidence('Tallano gold at BSP'))
    assert result['evidence']
    assert any('failed' in warning for warning in result['warnings'])


@pytest.mark.parametrize('url', ['javascript:alert(1)', 'https://verafiles.org.evil.test/a', 'https://user@verafiles.org/a', 'file:///etc/passwd'])
def test_source_allowlist_rejects_unsafe_urls(url):
    assert not retrieval.allowed_source(url)


def test_search_adapter_request_and_result_filtering(monkeypatch):
    monkeypatch.setattr(settings, 'SEARCH_API_KEY', 'fake-test-key')
    def respond(request):
        assert request.url == 'https://api.tavily.com/search'
        assert request.headers['Authorization'] == 'Bearer fake-test-key'
        assert json.loads(request.content)['include_answer'] is False
        return httpx.Response(200, json={'results': [
            {'url':'https://verafiles.org/articles/a', 'title':'Real result', 'content':'Retrieved text.'},
            {'url':'https://evil.test', 'content':'Untrusted domain'},
        ]})
    factory = httpx.AsyncClient
    monkeypatch.setattr(retrieval.httpx, 'AsyncClient', lambda **kwargs: factory(transport=httpx.MockTransport(respond), **kwargs))
    items, warnings = asyncio.run(retrieval.web_search('claim'))
    assert len(items) == 1 and items[0]['snippet'] == 'Retrieved text.'
    assert warnings == []


def test_sources_config_loads_tiers_citations_and_regional_lgu_domains():
    assert 'sunstar.com.ph' in settings.SEARCH_DOMAINS
    assert 'bacoor.gov.ph' in settings.SEARCH_DOMAINS
    assert retrieval.source_tier_for_url('https://verafiles.org/articles/a') == 'fact_checker'
    assert retrieval.source_tier_for_url('https://tsek.ph/a') == 'fact_checker'
    assert retrieval.source_tier_for_url('https://pna.gov.ph/articles/1') == 'state_media'
    assert retrieval.source_tier_for_url('https://pia.gov.ph/articles/1') == 'state_media'
    assert retrieval.source_tier_for_url('https://pco.gov.ph/articles/1') == 'state_media'
    assert retrieval.source_tier_for_url('https://bacoor.gov.ph/news/1') == 'official_lgu'
    assert retrieval.source_tier_for_url('https://inquirer.net/123') == 'national_news'
    assert retrieval.source_tier_for_url('https://sunstar.com.ph/cebu/1') == 'other'

    sources_raw = json.loads(settings.SOURCES_PATH.read_text(encoding='utf-8'))
    groups = set((sources_raw.get('publisher_groups') or {}).values())
    citations = sources_raw.get('publisher_group_citations') or {}
    assert groups and groups.issubset(set(citations.keys()))
    for grp in groups:
        assert str(citations[grp].get('citation_url', '')).startswith('https://')
        assert str(citations[grp].get('citation_date', '')) >= '2026-01-01'


def test_canonical_url_and_title_publisher_dedup():
    u1 = retrieval.canonicalize_url('https://inquirer.net/news/story/amp/?utm_source=fb#top')
    u2 = retrieval.canonicalize_url('https://inquirer.net/news/story/')
    assert u1 == u2

    items = [
        {'id': 'a', 'source_url': 'https://inquirer.net/news/story/amp', 'title': 'Rice Aid Launch!', 'publisher': 'inquirer.net', 'snippet': 'One'},
        {'id': 'b', 'source_url': 'https://inquirer.net/news/story?utm_medium=social', 'title': 'Rice Aid Launch!', 'publisher': 'inquirer.net', 'snippet': 'Two'},
        {'id': 'c', 'source_url': 'https://inquirer.net/mirror/story-2', 'title': 'Rice Aid Launch', 'publisher': 'inquirer.net', 'snippet': 'Three'},
        {'id': 'd', 'source_url': 'https://philstar.com/news/story-2', 'title': 'Rice Aid Launch', 'publisher': 'philstar.com', 'snippet': 'Four'},
    ]
    deduped = retrieval.deduplicate_evidence(items)
    assert [d['id'] for d in deduped] == ['a', 'd']


def test_parallel_multi_query_retrieval_with_time_filter(monkeypatch):
    from datetime import date
    from services.claim_understanding import understand_claim

    monkeypatch.setattr(settings, 'SEARCH_API_KEY', 'fake-test-key')
    seen_payloads = []

    def respond(request):
        body = json.loads(request.content)
        seen_payloads.append(body)
        assert not (body.get('time_range') and (body.get('start_date') or body.get('end_date')))
        q = body['query'].lower()
        if 'latest news' in q or 'buhay' in q:
            return httpx.Response(200, json={'results': [
                {'url': 'https://pna.gov.ph/articles/1', 'title': 'Marcos leads meeting', 'published_date': '2026-11-29', 'content': 'President Marcos led a briefing on Nov 29, 2026.'},
            ]})
        return httpx.Response(200, json={'results': [
            {'url': 'https://verafiles.org/articles/check/amp', 'title': 'Fact check Marcos', 'published_date': '2026-11-29', 'content': 'VERA Files debunked death posts.'},
        ]})

    orig = httpx.AsyncClient
    monkeypatch.setattr(retrieval.httpx, 'AsyncClient', lambda **kwargs: orig(transport=httpx.MockTransport(respond), **kwargs))
    understanding = asyncio.run(understand_claim('Marcos patay na', as_of_date=date(2026, 11, 30)))
    result = asyncio.run(retrieval.retrieve_evidence('Marcos patay na', understanding))

    assert len(seen_payloads) >= 3
    assert any(p.get('time_range') == 'month' for p in seen_payloads)
    tiers = {item['source_url']: item['source_tier'] for item in result['evidence']}
    assert tiers['https://verafiles.org/articles/check/amp'] == 'fact_checker'
    assert tiers['https://pna.gov.ph/articles/1'] == 'state_media'


def test_tavily_date_filter_uses_start_end_for_dated_claims_and_time_range_for_present_tense(monkeypatch):
    from datetime import date
    from services.claim_understanding import understand_claim

    monkeypatch.setattr(settings, 'SEARCH_API_KEY', 'fake-test-key')
    seen_payloads = []

    def respond(request):
        seen_payloads.append(json.loads(request.content))
        return httpx.Response(200, json={'results': []})

    orig = httpx.AsyncClient
    monkeypatch.setattr(retrieval.httpx, 'AsyncClient', lambda **kwargs: orig(transport=httpx.MockTransport(respond), **kwargs))

    dated = asyncio.run(understand_claim('Comelec opened voter registration in Manila on October 1, 2026.', as_of_date=date(2026, 11, 30)))
    asyncio.run(retrieval.retrieve_evidence('Comelec opened voter registration in Manila on October 1, 2026.', dated))
    assert seen_payloads
    for p in seen_payloads:
        assert 'time_range' not in p
        assert p.get('start_date') == '2026-09-17'
        assert p.get('end_date') == '2026-10-31'

    seen_payloads.clear()
    recent = asyncio.run(understand_claim('A midwife was shot dead in Tacurong City on November 28, 2026.', as_of_date=date(2026, 11, 30)))
    asyncio.run(retrieval.retrieve_evidence('A midwife was shot dead in Tacurong City on November 28, 2026.', recent))
    assert seen_payloads
    assert all('start_date' not in p and 'end_date' not in p for p in seen_payloads)

    seen_payloads.clear()
    present = asyncio.run(understand_claim('Marcos patay na', as_of_date=date(2026, 11, 30)))
    asyncio.run(retrieval.retrieve_evidence('Marcos patay na', present))
    assert seen_payloads
    assert all(p.get('time_range') == 'month' and 'start_date' not in p and 'end_date' not in p for p in seen_payloads)


def test_extract_enriches_snippets_lacking_place_or_date_and_handles_timeout(monkeypatch):
    from datetime import date
    from services.claim_understanding import understand_claim

    monkeypatch.setattr(settings, 'SEARCH_API_KEY', 'fake-test-key')
    extract_calls = []
    long_full_text = ('Background paragraph. ' * 220) + 'The project in Naga City began on November 12, 2026.'

    def respond(request):
        if str(request.url) == 'https://api.tavily.com/search':
            return httpx.Response(200, json={'results': [
                {'url': 'https://pna.gov.ph/naga-1', 'title': 'DPWH bridge repair', 'published_date': '2026-11-12', 'content': 'DPWH began a P2 billion bridge project.'},
            ]})
        if str(request.url) == 'https://api.tavily.com/extract':
            extract_calls.append(json.loads(request.content))
            return httpx.Response(200, json={'results': [
                {'url': 'https://pna.gov.ph/naga-1', 'raw_content': long_full_text},
            ]})
        return httpx.Response(404)

    orig = httpx.AsyncClient
    monkeypatch.setattr(retrieval.httpx, 'AsyncClient', lambda **kwargs: orig(transport=httpx.MockTransport(respond), **kwargs))
    understanding = asyncio.run(
        understand_claim('DPWH began a P2 billion bridge project in Naga City on November 12, 2026.', as_of_date=date(2026, 11, 30))
    )
    result = asyncio.run(retrieval.retrieve_evidence('DPWH began a P2 billion bridge project in Naga City on November 12, 2026.', understanding))
    assert extract_calls
    assert 'Naga City' in result['evidence'][0]['snippet']
    assert len(result['evidence'][0]['snippet']) > 3500

    # Timeout during /extract degrades gracefully without crashing retrieval.
    def respond_timeout(request):
        if str(request.url) == 'https://api.tavily.com/search':
            return httpx.Response(200, json={'results': [
                {'url': 'https://pna.gov.ph/naga-1', 'title': 'DPWH bridge repair', 'published_date': '2026-11-12', 'content': 'DPWH began a P2 billion bridge project.'},
            ]})
        raise httpx.ReadTimeout('extract timeout')

    monkeypatch.setattr(retrieval.httpx, 'AsyncClient', lambda **kwargs: orig(transport=httpx.MockTransport(respond_timeout), **kwargs))
    timed_out = asyncio.run(retrieval.retrieve_evidence('DPWH began a P2 billion bridge project in Naga City on November 12, 2026.', understanding))
    assert len(timed_out['evidence']) == 1
    assert any('extract' in w.lower() for w in timed_out['warnings'])


def test_per_claim_extract_cap_limits_extract_calls(monkeypatch):
    from datetime import date
    from services.budget import ExtractBudget
    from services.claim_understanding import understand_claim
    from services.evaluator import evaluate_claim

    monkeypatch.setattr(settings, 'SEARCH_API_KEY', 'fake-test-key')
    monkeypatch.setattr(settings, 'GEMINI_API_KEY', '')
    extract_calls = []

    def respond(request):
        url = str(request.url)
        if url == 'https://api.tavily.com/search':
            return httpx.Response(200, json={'results': [
                {'url': f'https://pna.gov.ph/naga-{i}', 'title': f'DPWH bridge {i}', 'published_date': '2026-11-12', 'content': 'DPWH began a P2 billion bridge project.'}
                for i in range(1, 5)
            ]})
        if url == 'https://api.tavily.com/extract':
            body = json.loads(request.content)
            extract_calls.append(body)
            return httpx.Response(200, json={'results': [
                {'url': u, 'raw_content': 'The project in Naga City, Camarines Sur began on November 12, 2026.'}
                for u in body.get('urls', [])
            ]})
        return httpx.Response(404)

    orig = httpx.AsyncClient
    monkeypatch.setattr(retrieval.httpx, 'AsyncClient', lambda **kwargs: orig(transport=httpx.MockTransport(respond), **kwargs))
    understanding = asyncio.run(
        understand_claim('DPWH began a P2 billion bridge project in Naga City on November 12, 2026.', as_of_date=date(2026, 11, 30))
    )

    # With ExtractBudget(max_calls=1), retrieval + pre-eval enrichment share at most 1 /extract call.
    budget = ExtractBudget(max_calls=1)
    retrieved = asyncio.run(retrieval.retrieve_evidence('DPWH began a P2 billion bridge project in Naga City on November 12, 2026.', understanding, None, budget))
    asyncio.run(evaluate_claim('DPWH began a P2 billion bridge project in Naga City on November 12, 2026.', retrieved['evidence'], understanding=understanding, extract_budget=budget))
    assert len(extract_calls) == 1

    # With cap 0, /extract is never called.
    extract_calls.clear()
    zero_budget = ExtractBudget(max_calls=0)
    retrieved_zero = asyncio.run(retrieval.retrieve_evidence('DPWH began a P2 billion bridge project in Naga City on November 12, 2026.', understanding, None, zero_budget))
    assert len(extract_calls) == 0
    assert any('extract cap' in w.lower() for w in retrieved_zero['warnings'])


def test_tagalog_stemmer_matches_inflected_archive_records(tmp_path):
    from datetime import date
    from db.database import stem_tagalog
    from db.models import EvidenceRecord

    assert stem_tagalog('nagbabakuna') == 'bakuna'
    assert stem_tagalog('pumanaw') == 'panaw'
    assert stem_tagalog('pinatay') == 'patay'
    assert stem_tagalog('kabahayan') == 'bahay'
    assert stem_tagalog('islands') == 'islands'

    archive = Archive(tmp_path / 'tagalog.db')
    archive.import_records([
        EvidenceRecord(
            claim_text='Nagbabakuna ang DOH sa Barangay Uno ngayong linggo.',
            verdict='supported',
            title='DOH nagbibigay ng libreng bakuna sa barangay',
            publisher='PNA',
            source_url='https://pna.gov.ph/vax-uno',
            published_date=date(2026, 11, 20),
            retrieved_date=date(2026, 11, 21),
            snippet='Opisyal na nagbabakuna ang DOH sa Barangay Uno.',
            aliases=[],
            original_rating='True',
        )
    ])
    hits = archive.search('Libreng bakuna ng DOH sa Barangay Uno')
    assert len(hits) == 1
    assert hits[0]['match_method'] == 'keyword'


def test_semantic_rerank_orders_top_snippets_for_relevance_only(monkeypatch):
    monkeypatch.setattr(settings, 'EMBEDDING_PROVIDER', 'local')

    async def fake_embed_text(text, query=True):
        return [1.0, 0.0]

    async def fake_embed_texts(texts, query=False):
        out = []
        for t in texts:
            if 'Exact Match' in t:
                out.append([0.1, 0.99])
            elif 'Highly Relevant' in t:
                out.append([0.95, 0.05])
            else:
                out.append([0.2, 0.8])
        return out

    monkeypatch.setattr(retrieval, 'embed_text', fake_embed_text)
    monkeypatch.setattr(retrieval, 'embed_texts', fake_embed_texts)

    items = [
        {'id': 'w1', 'title': 'Noise', 'snippet': 'Low overlap text', 'source_url': 'https://pna.gov.ph/1', 'match_method': 'web'},
        {'id': 'w2', 'title': 'Highly Relevant', 'snippet': 'Matches claim topic closely', 'source_url': 'https://pna.gov.ph/2', 'match_method': 'web'},
        {'id': 'a1', 'title': 'Exact Match', 'snippet': 'Exact archive hit', 'source_url': 'https://verafiles.org/1', 'match_method': 'exact'},
    ]
    reranked, warnings = asyncio.run(retrieval.semantic_rerank_evidence('relevant claim', items, top_k=10, force=True))
    assert warnings == []
    # Exact archive hit stays first; remaining items ordered by semantic similarity
    assert [it['id'] for it in reranked] == ['a1', 'w2', 'w1']
    assert reranked[1]['semantic_score'] > reranked[2]['semantic_score']

    # Graceful fallback when embedder raises ImportError
    async def broken_embed(text, query=True):
        raise ImportError('sentence_transformers missing')

    monkeypatch.setattr(retrieval, 'embed_text', broken_embed)
    fallback_items, fallback_warnings = asyncio.run(retrieval.semantic_rerank_evidence('relevant claim', items, force=True))
    assert [it['id'] for it in fallback_items] == ['w1', 'w2', 'a1']
    assert any('unavailable' in w.lower() for w in fallback_warnings)


def test_ensure_archive_vectors_reembeds_when_model_signature_changes(tmp_path, monkeypatch):
    archive = Archive(tmp_path / 'vectors.db')
    records = load_records(settings.ARCHIVE_SEED)
    archive.import_records(records)

    monkeypatch.setattr(settings, 'EMBEDDING_PROVIDER', 'local')
    monkeypatch.setattr(settings, 'LOCAL_EMBEDDING_MODEL', 'model-v1')
    monkeypatch.setattr(settings, 'LOCAL_EMBEDDING_REVISION', None)

    async def fake_embed_texts(texts, query=False):
        return [[0.5, 0.5] for _ in texts]

    monkeypatch.setattr(retrieval, 'embed_texts', fake_embed_texts)
    updated, warning = asyncio.run(retrieval.ensure_archive_vectors(archive))
    assert warning is None
    assert updated == len(records)
    assert all(row['embedding_model'] == 'local:model-v1' for row in archive.records())

    # Switching model signature invalidates and re-embeds all seed records
    monkeypatch.setattr(settings, 'LOCAL_EMBEDDING_MODEL', 'model-v2')
    updated_v2, warning_v2 = asyncio.run(retrieval.ensure_archive_vectors(archive))
    assert warning_v2 is None
    assert updated_v2 == len(records)
    assert all(row['embedding_model'] == 'local:model-v2' for row in archive.records())


def test_startup_lifespan_warms_local_model_and_reembeds(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import main as app_main

    warmed = []
    monkeypatch.setattr(settings, 'EMBEDDING_PROVIDER', 'local')
    monkeypatch.setattr(settings, 'ARCHIVE_PATH', tmp_path / 'startup.db')
    monkeypatch.setattr(app_main, 'warm_local_model', lambda: warmed.append(True) or True)

    async def fake_embed_texts(texts, query=False):
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(retrieval, 'embed_texts', fake_embed_texts)
    with TestClient(app_main.app) as client:
        resp = client.get('/api/v1/health')
        assert resp.status_code == 200
    assert warmed == [True]
    arch = Archive(settings.ARCHIVE_PATH)
    assert len(arch.records()) == 4
    assert all(row['embedding'] for row in arch.records())


def test_semantic_rerank_scores_all_candidates_including_position_12(monkeypatch):
    monkeypatch.setattr(settings, 'EMBEDDING_PROVIDER', 'local')
    monkeypatch.setattr(settings, 'RERANK_ENABLED', True)
    monkeypatch.setattr(settings, 'MAX_EVIDENCE', 8)

    async def fake_archive_search(claim):
        return [], []

    items_14 = [
        {
            'id': f'web-{i}',
            'source_url': f'https://rappler.com/item-{i}',
            'title': f'Background story {i}',
            'publisher': 'rappler.com',
            'published_date': '2026-11-28',
            'source_tier': 'national_news',
            'snippet': 'TARGET RELEVANT EXACT MATCH' if i == 11 else f'Generic claim filler snippet {i}',
            'source_type': 'web_search',
            'relevance': 'contextual',
            'match_method': 'web',
        }
        for i in range(14)
    ]

    async def fake_web_search(claim, understanding=None, deadline_monotonic=None, extract_budget=None):
        return items_14, []

    async def fake_embed_text(text, query=True):
        return [1.0, 0.0]

    async def fake_embed_texts(texts, query=False):
        return [[1.0, 0.0] if 'TARGET RELEVANT EXACT MATCH' in t else [0.1, 0.99] for t in texts]

    monkeypatch.setattr(retrieval, 'archive_search', fake_archive_search)
    monkeypatch.setattr(retrieval, 'web_search', fake_web_search)
    monkeypatch.setattr(retrieval, 'embed_text', fake_embed_text)
    monkeypatch.setattr(retrieval, 'embed_texts', fake_embed_texts)

    out = asyncio.run(retrieval.retrieve_evidence('Target claim query'))
    urls = [it['source_url'] for it in out['evidence']]
    assert len(urls) == 8
    assert urls[0] == 'https://rappler.com/item-11'


def test_tagalog_stemmer_avoids_false_conflations_and_zero_false_matches(tmp_path):
    from datetime import date
    from db.database import stem_tagalog
    from db.models import EvidenceRecord

    # Root words where affix-like letters are part of the root must NOT falsely conflate
    assert stem_tagalog('kailangan') != stem_tagalog('ilang')
    assert stem_tagalog('maganda') != stem_tagalog('anda')
    assert stem_tagalog('palawan') != stem_tagalog('palaw')
    assert stem_tagalog('bulacan') != stem_tagalog('bulac')
    assert stem_tagalog('pangasinan') != stem_tagalog('pangasin')
    assert stem_tagalog('cagayan') != stem_tagalog('cagay')
    assert stem_tagalog('rumors') != stem_tagalog('rors')
    assert stem_tagalog('humane') != stem_tagalog('hane')
    assert stem_tagalog('suman') != stem_tagalog('sum')
    assert stem_tagalog('binay') != stem_tagalog('bay')

    # Hard negative archive records must produce 0 false matches
    arch = Archive(tmp_path / 'false_match.db')
    arch.import_records([
        EvidenceRecord(
            claim_text='Nagpamigay ng binhi sa Palawan at Bulacan kahapon.',
            verdict='supported',
            title='Palawan at Bulacan binhi distribution',
            publisher='PNA',
            source_url='https://pna.gov.ph/palawan-bulacan',
            published_date=date(2026, 11, 20),
            retrieved_date=date(2026, 11, 20),
            snippet='Palawan and Bulacan received farm inputs.',
            aliases=[],
            original_rating='True',
        ),
        EvidenceRecord(
            claim_text='Kailangan ng tulong medikal sa Cagayan.',
            verdict='supported',
            title='Cagayan medical assistance update',
            publisher='PNA',
            source_url='https://pna.gov.ph/cagayan-med',
            published_date=date(2026, 11, 20),
            retrieved_date=date(2026, 11, 20),
            snippet='Medical assistance in Cagayan.',
            aliases=[],
            original_rating='True',
        ),
    ])
    for neg_query in ('ilang palaw sa bulac', 'rumors about rors and hane', 'sum of anda in cagay'):
        assert arch.search(neg_query) == []


def test_archive_optional_fields_and_phase_h_ttl_and_never_caches_unavailable(tmp_path):
    from datetime import date
    from pydantic import ValidationError
    from db.models import EvidenceRecord

    # Seed records stay untouched and default optional fields cleanly
    seed = load_records(settings.ARCHIVE_SEED)
    assert len(seed) == 4
    assert seed[0].time_sensitive is None
    assert seed[0].review_after is None

    # 'unavailable' results can never be archived or cached
    with pytest.raises(ValidationError):
        EvidenceRecord(
            claim_text='Comelec opened registration in Manila.',
            verdict='unavailable',
            title='Unavailable',
            publisher='None',
            source_url='https://pna.gov.ph/none',
            published_date=date(2026, 11, 29),
            retrieved_date=date(2026, 11, 29),
            snippet="Couldn't complete verification. Try again.",
            aliases=[],
            original_rating='Unavailable',
        )

    arch = Archive(tmp_path / 'phase_h.db')
    assert arch.cache_verification(
        claim_text='Marcos patay na',
        verdict='unavailable',
        claim_type='person_status',
        source_url='https://verafiles.org/temp',
        title='Temp',
        publisher='VERA Files',
        snippet="Couldn't complete verification. Try again.",
        as_of_date=date(2026, 11, 30),
    ) is False
    assert arch.records() == []

    # person_status verdicts are not permanently cached (excluded when policy disables caching or expired after TTL)
    assert arch.cache_verification(
        claim_text='Governor Reyes resigned in Batangas',
        verdict='supported',
        claim_type='person_status',
        source_url='https://doh.gov.ph/reyes',
        title='Gov Reyes resigned',
        publisher='Official',
        snippet='Governor Reyes resigned.',
        as_of_date=date(2026, 11, 1),
    ) is False
    assert arch.records() == []

    # Even if imported explicitly with short TTL, expired person_status records are never served past TTL
    rec = EvidenceRecord(
        claim_text='Mayor Dela Vega resigned',
        verdict='supported',
        title='Mayor Dela Vega resigned',
        publisher='Rappler',
        source_url='https://rappler.com/mayor-resigned',
        published_date=date(2026, 11, 1),
        retrieved_date=date(2026, 11, 1),
        snippet='Mayor Dela Vega resigned on November 1, 2026.',
        aliases=[],
        original_rating='True',
        time_sensitive=True,
        review_after=date(2026, 11, 8),
    )
    arch.import_records([rec])
    assert len(arch.search('Mayor Dela Vega resigned', as_of_date=date(2026, 11, 5))) == 1
    assert arch.search('Mayor Dela Vega resigned', as_of_date=date(2026, 11, 30)) == []


def test_live_pubdate_extraction_url_text_fallbacks_and_counters(monkeypatch):
    from datetime import date
    from services import budget, retrieval

    budget.reset_live_pubdate_counters()
    today = date(2026, 11, 30)

    # 1. Tavily ISO metadata
    d1, src1 = retrieval.extract_published_date(
        'https://philstar.com/nation/story', raw_tavily_date='2026-11-29T10:15:00Z', as_of_date=today
    )
    assert (d1, src1) == ('2026-11-29', 'tavily')

    # 2. URL pattern /YYYY/MM/DD/
    d2, src2 = retrieval.extract_published_date(
        'https://www.philstar.com/nation/2026/11/30/2573700/midwife-slain-nurse-injured-central-mindanao-gun-attacks',
        raw_tavily_date=None,
        as_of_date=today,
    )
    assert (d2, src2) == ('2026-11-30', 'url_pattern')

    # 3. Title/snippet fallback
    d3, src3 = retrieval.extract_published_date(
        'https://rappler.com/nation/article',
        raw_tavily_date=None,
        snippet='COTABATO CITY — Published on November 29, 2026 after separate attacks.',
        as_of_date=today,
    )
    assert (d3, src3) == ('2026-11-29', 'text')

    # 4. Rejects pre-2000 and future dates (no fabrication)
    assert retrieval.extract_published_date('https://rappler.com/1998/05/01/old', as_of_date=today) == (None, None)
    assert retrieval.extract_published_date('https://rappler.com/2027/01/15/future', as_of_date=today) == (None, None)

    # 5. Live Tavily topic routing ('news' primary vs 'general' gov/fc follow-up) & pubdate counters
    seen_payloads = []
    monkeypatch.setattr(settings, 'SEARCH_API_KEY', 'fake-tavily')

    def respond_tavily(request):
        body = json.loads(request.content)
        seen_payloads.append(body)
        return httpx.Response(200, json={
            'results': [
                {
                    'url': 'https://www.philstar.com/nation/2026/11/30/2573700/midwife-slain',
                    'title': 'Midwife slain, nurse injured in gun attacks',
                    'content': 'Midwife slain, nurse injured in Central Mindanao gun attacks.',
                    'published_date': None,
                },
                {
                    'url': 'https://newsinfo.inquirer.net/story',
                    'title': 'Related headline',
                    'content': 'Published November 30, 2026.',
                    'published_date': '2026-11-30',
                },
            ]
        })

    orig = httpx.AsyncClient
    monkeypatch.setattr(retrieval.httpx, 'AsyncClient', lambda **kw: orig(transport=httpx.MockTransport(respond_tavily), **kw))
    from services.claim_understanding import deterministic_understand
    u = deterministic_understand('Midwife slain, nurse injured in gun attacks in Central Mindanao', as_of_date=today)
    items, _warnings = asyncio.run(retrieval.web_search('Midwife slain, nurse injured in gun attacks in Central Mindanao', u))
    assert seen_payloads[0]['topic'] == 'news'
    assert seen_payloads[0]['include_published_date'] is True
    assert any(p['topic'] == 'general' for p in seen_payloads[1:])
    assert any(it.get('pub_date_source') == 'url_pattern' for it in items)
    counters = budget.get_live_pubdate_counters()
    assert counters['philstar.com']['total'] >= 1
    assert counters['philstar.com']['with_date'] >= 1


def test_low_anchor_overlap_drops_noise_before_cap(monkeypatch):
    monkeypatch.setattr(settings, 'EMBEDDING_PROVIDER', 'none')
    monkeypatch.setattr(settings, 'MAX_EVIDENCE', 2)

    async def fake_archive_search(claim):
        return [], []

    items = [
        {
            'id': 'w-noise-1',
            'source_url': 'https://www.philstar.com/lifestyle/taal-vista',
            'title': 'Taal Vista Hotel holiday buffet in Tagaytay',
            'publisher': 'philstar.com',
            'published_date': '2026-11-29',
            'source_tier': 'national_news',
            'snippet': 'Weekend dining deals in Tagaytay this December.',
            'source_type': 'web_search',
            'relevance': 'contextual',
        },
        {
            'id': 'w-noise-2',
            'source_url': 'https://www.gmanetwork.com/malabon-fire',
            'title': 'Pasay and Malabon traffic advisory',
            'publisher': 'gmanetwork.com',
            'published_date': '2026-11-29',
            'source_tier': 'national_news',
            'snippet': 'Road closures in Pasay and Malabon tonight.',
            'source_type': 'web_search',
            'relevance': 'contextual',
        },
        {
            'id': 'w-hit',
            'source_url': 'https://www.philstar.com/nation/2026/11/30/2573700/midwife-slain',
            'title': 'Midwife slain, nurse injured in Central Mindanao gun attacks',
            'publisher': 'philstar.com',
            'published_date': '2026-11-30',
            'source_tier': 'national_news',
            'snippet': 'COTABATO CITY — A midwife was slain and a nurse injured in gun attacks in Central Mindanao.',
            'source_type': 'web_search',
            'relevance': 'contextual',
        },
    ]

    async def fake_web_search(claim, understanding=None, deadline_monotonic=None, extract_budget=None):
        return items, []

    monkeypatch.setattr(retrieval, 'archive_search', fake_archive_search)
    monkeypatch.setattr(retrieval, 'web_search', fake_web_search)

    out = asyncio.run(retrieval.retrieve_evidence('Midwife slain, nurse injured in gun attacks in Central Mindanao'))
    assert [it['archive_id'] for it in out['evidence']] == ['w-hit']
    assert {d['id']: d['reason'] for d in out['discarded']} == {
        'w-noise-1': 'low_anchor_overlap',
        'w-noise-2': 'low_anchor_overlap',
    }

