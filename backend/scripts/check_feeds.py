"""Check the configured news feeds without writing anything.

Run from backend: python -m scripts.check_feeds
Fetches each enabled feed in data/feeds.json once and prints status, item count and newest date.
"""
import asyncio

import httpx

from config import settings
from services.feeds import USER_AGENT, fetch_feed, load_feeds


async def check() -> int:
    feeds = load_feeds()
    failures = 0
    async with httpx.AsyncClient(
        timeout=settings.FEED_TIMEOUT_SECONDS, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    ) as client:
        for feed in feeds:
            try:
                items = await fetch_feed(client, feed)
                dates = sorted(i["published_at"] for i in items if i["published_at"])
                newest = dates[-1] if dates else "no dates"
                print(f"OK    {feed['publisher']:20} items={len(items):3} newest={newest}  {feed['url']}")
            except Exception as exc:  # report every failure, keep going
                failures += 1
                print(f"FAIL  {feed['publisher']:20} {type(exc).__name__}  {feed['url']}")
    print(f"{len(feeds) - failures}/{len(feeds)} feeds usable")
    return failures


if __name__ == "__main__":
    raise SystemExit(1 if asyncio.run(check()) else 0)
