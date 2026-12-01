import json
from pathlib import Path
import pytest
from services.preprocessor import normalize_claim
from services.triage import triage_claim

CASES = json.loads((Path(__file__).resolve().parents[2] / 'tests/fixtures/claims.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize('case', CASES)
def test_shared_browser_backend_claim_contract(case):
    normalized = normalize_claim(case['input'])
    assert normalized == case['normalized']
    assert triage_claim(normalized)['category'] == case['category']


def test_extension_trusted_domains_match_backend_sources():
    import json
    import re
    from config import settings

    text = (Path(__file__).resolve().parents[2] / 'extension/shared/trusted-domains.js').read_text(encoding='utf-8')
    domains = json.loads(re.search(r'globalThis\.UnFakeTrusted = (\[.*?\]);', text, re.S).group(1))
    assert domains == list(settings.SEARCH_DOMAINS)
    assert 'philstar.com' in domains and 'facebook.com' not in domains
