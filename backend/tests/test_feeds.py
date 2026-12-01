"""Headline feeds and the local headline index (all offline)."""
import asyncio
from datetime import date

import httpx
import pytest

from config import settings
from db.headlines import HeadlineIndex
from services import feeds

TODAY = date(2026, 11, 30)

RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Test</title>
<item><title>House prosecutors: No special treatment for VP Sara on witness stand | Philstar.com</title>
<link>https://www.philstar.com/headlines/2026/11/30/2573697/no-special-treatment?utm_source=x</link>
<description>House prosecutors said Vice President Sara Duterte will receive no special treatment&amp;nbsp;Friday.</description>
<pubDate>Mon, 30 Nov 2026 18:17:00 +0800</pubDate></item>
<item><title><![CDATA[VERA FILES FACT CHECK: NO impeachment raps filed vs Duterte]]></title>
<link>https://verafiles.org/articles/no-impeachment-raps</link>
<description><![CDATA[<p>The claim is <b>false</b>.</p>]]></description>
<pubDate>Sun, 29 Nov 2026 10:00:00 +0000</pubDate></item>
<item><title>Opinion piece on rice</title>
<link>https://www.philstar.com/opinion/2026/11/30/999/rice</link>
<pubDate>Mon, 30 Nov 2026 01:00:00 +0800</pubDate></item>
<item><title>Untrusted site headline</title><link>https://evil.example.com/story</link></item>
<item><title>No link item</title></item>
</channel></rss>"""

ATOM = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>t</title>
<entry><title>Rappler Atom headline about rice prices</title>
<link rel="self" href="https://www.rappler.com/feed/self"/>
<link rel="alternate" href="https://www.rappler.com/business/rice-prices-fall"/>
<summary>Prices fell.</summary><updated>2026-11-29T08:30:00Z</updated></entry>
</feed>"""

BOMB = """<?xml version="1.0"?>
<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;&lol;">]>
<rss version="2.0"><channel><item><title>&lol2;</title><link>https://www.philstar.com/x</link></item></channel></rss>"""


def _rows(xml, publisher="philstar.com"):
    return [r for r in (feeds.normalize_item(raw, publisher, TODAY) for raw in feeds.parse_feed(xml.encode())) if r]


def test_rss_items_are_cleaned_and_untrusted_links_dropped():
    rows = _rows(RSS)
    assert [r["publisher"] for r in rows] == ["philstar.com", "verafiles.org", "philstar.com"]
    first = rows[0]
    assert first["title"] == "House prosecutors: No special treatment for VP Sara on witness stand"  # suffix removed
    assert "utm_source" not in first["canonical_url"]
    assert first["published_at"] == "2026-11-30"
    assert "&nbsp;" not in first["summary"] and "<" not in first["summary"]
    assert first["publisher_group"] == "group:philstar_group" or first["publisher_group"].startswith("philstar")


def test_fact_check_rating_and_opinion_section_detected():
    rows = _rows(RSS)
    vera = rows[1]
    assert vera["is_fact_check"] is True and vera["fc_rating"] == "false"
    opinion = rows[2]
    assert feeds.is_excluded_section(opinion["section"])
    assert not feeds.is_excluded_section(rows[0]["section"])


def test_atom_prefers_alternate_link_and_parses_dates():
    rows = _rows(ATOM, "rappler.com")
    assert rows[0]["url"].endswith("/business/rice-prices-fall")
    assert rows[0]["published_at"] == "2026-11-29"


def test_future_dates_are_dropped():
    assert feeds._parse_date("Mon, 30 Nov 2026 18:17:00 +0800", TODAY) == "2026-11-30"
    assert feeds._parse_date("Fri, 01 Jan 2027 00:00:00 +0000", TODAY) is None
    assert feeds._parse_date("garbage", TODAY) is None


def test_clean_title_strips_chained_outlet_suffixes():
    assert feeds.clean_title("Rice prices fall | Philstar.com | Pilipino Star Ngayon") == "Rice prices fall"
    assert feeds.clean_title("Sara to testify - GMA News Online") == "Sara to testify"
    assert feeds.clean_title("Tom &amp; Jerry &#8217;s story") == "Tom & Jerry ’s story"


def test_entity_declarations_are_rejected_before_parsing():
    with pytest.raises(ValueError):
        feeds.parse_feed(BOMB.encode())


def test_index_upsert_dedup_search_prune(tmp_path):
    index = HeadlineIndex(tmp_path / "h.sqlite3")
    index.initialize()
    index.initialize()  # idempotent
    with index.connection() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    rows = _rows(RSS)
    assert index.upsert(rows) == 3
    assert index.upsert(rows) == 3  # same canonical URLs: refreshed, not duplicated
    assert index.stats()["total"] == 3
    hits = index.search("VP Sara special treatment witness stand")
    assert hits and hits[0]["publisher"] == "philstar.com"
    assert index.search("") == []
    assert index.get_by_canonical_url(rows[0]["canonical_url"])["title"].startswith("House prosecutors")
    assert index.prune(retention_days=180) == 0
    assert index.prune(retention_days=-1) == 3
    assert index.stats()["total"] == 0


def test_index_tagalog_stem_variant_matches(tmp_path):
    index = HeadlineIndex(tmp_path / "h.sqlite3")
    row = {
        "id": "a1", "url": "https://www.philstar.com/a", "canonical_url": "https://www.philstar.com/a",
        "publisher": "philstar.com", "publisher_group": "g", "source_tier": "national_news",
        "title": "Magbabakuna ang DOH sa Iloilo", "summary": "", "published_at": "2026-11-29",
    }
    index.upsert([row])
    assert index.search("bakuna DOH Iloilo")


def test_refresh_all_never_raises_and_reports_errors(tmp_path):
    index = HeadlineIndex(tmp_path / "h.sqlite3")

    def respond(request):
        if "ok" in request.url.path:
            return httpx.Response(200, content=RSS.encode())
        if "bomb" in request.url.path:
            return httpx.Response(200, content=BOMB.encode())
        return httpx.Response(500)

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    feed_list = [
        {"publisher": "philstar.com", "url": "https://www.philstar.com/ok"},
        {"publisher": "philstar.com", "url": "https://www.philstar.com/bomb"},
        {"publisher": "philstar.com", "url": "https://www.philstar.com/down"},
    ]

    async def run():
        try:
            return await feeds.refresh_all(index, feed_list, client=client)
        finally:
            await client.aclose()

    result = asyncio.run(run())
    assert result["https://www.philstar.com/ok"] == 3
    assert result["https://www.philstar.com/bomb"] == "error:ValueError"
    assert result["https://www.philstar.com/down"] == "error:HTTPStatusError"
    assert index.stats()["total"] == 3
    assert feeds.FEED_STATUS["last_refresh_at"]


def test_oversize_feed_is_rejected(monkeypatch):
    monkeypatch.setattr(settings, "FEED_MAX_BYTES", 100)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=RSS.encode())))

    async def run():
        try:
            return await feeds.fetch_feed(client, {"publisher": "philstar.com", "url": "https://www.philstar.com/big"})
        finally:
            await client.aclose()

    with pytest.raises(ValueError):
        asyncio.run(run())


def test_load_feeds_skips_disabled_and_empty(tmp_path):
    path = tmp_path / "feeds.json"
    path.write_text(
        '{"feeds": [{"publisher": "a", "url": "https://a/x", "enabled": true},'
        ' {"publisher": "b", "url": "", "enabled": true}, {"publisher": "c", "url": "https://c", "enabled": false}]}',
        encoding="utf-8",
    )
    assert [f["publisher"] for f in feeds.load_feeds(path)] == ["a"]
    assert feeds.load_feeds(tmp_path / "missing.json") == []
    assert len(feeds.load_feeds()) >= 8  # the shipped feed list


def test_health_reports_build_and_headline_index(client):
    data = client.get("/api/v1/health").json()
    assert data["build"]["version"] == data["version"]
    assert data["build"]["started_at"]
