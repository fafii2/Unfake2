"""Local index of published headlines (from trusted outlets' RSS feeds), searchable with FTS5.

Lives in the same SQLite file as the evidence archive but in its own tables. Versioned with
PRAGMA user_version (0 = archive only, 1 = headline index present); never alters archive tables.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sqlite3

from db.database import _fts_content, _token_variants, _tokenize, _STOPWORDS

SCHEMA_VERSION = 1


def get_headline_index() -> "HeadlineIndex":
    """Index in the configured archive database (path read at call time so tests can redirect it)."""
    from config import settings

    return HeadlineIndex(settings.ARCHIVE_PATH)


class HeadlineIndex:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    @contextmanager
    def connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connection() as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            try:
                conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.DatabaseError:
                pass
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS headlines (
                    id TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    canonical_url TEXT NOT NULL UNIQUE,
                    publisher TEXT NOT NULL,
                    publisher_group TEXT NOT NULL,
                    source_tier TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    published_at TEXT,
                    fetched_at TEXT NOT NULL,
                    section TEXT NOT NULL DEFAULT '',
                    is_fact_check INTEGER NOT NULL DEFAULT 0,
                    fc_rating TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS headlines_published ON headlines(published_at);
                CREATE VIRTUAL TABLE IF NOT EXISTS headlines_fts USING fts5(id UNINDEXED, content);
            """)
            if version < SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def upsert(self, items: list[dict]) -> int:
        """Insert or refresh headlines by canonical URL. Returns the number of rows written."""
        if not items:
            return 0
        self.initialize()
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        written = 0
        with self.connection() as conn:
            for item in items:
                canonical = str(item.get("canonical_url") or "")
                title = str(item.get("title") or "").strip()
                if not canonical or not title:
                    continue
                identifier = str(item["id"])
                conn.execute(
                    """INSERT INTO headlines(id,url,canonical_url,publisher,publisher_group,source_tier,title,
                        summary,published_at,fetched_at,section,is_fact_check,fc_rating)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(canonical_url) DO UPDATE SET url=excluded.url, title=excluded.title,
                        summary=excluded.summary, published_at=COALESCE(excluded.published_at, published_at),
                        fetched_at=excluded.fetched_at, section=excluded.section,
                        is_fact_check=excluded.is_fact_check, fc_rating=excluded.fc_rating""",
                    (identifier, item["url"], canonical, item["publisher"], item.get("publisher_group", ""),
                     item.get("source_tier", "other"), title, str(item.get("summary") or "")[:1000],
                     item.get("published_at"), now, str(item.get("section") or ""),
                     int(bool(item.get("is_fact_check"))), str(item.get("fc_rating") or "")),
                )
                row = conn.execute("SELECT id FROM headlines WHERE canonical_url=?", (canonical,)).fetchone()
                row_id = row["id"]
                conn.execute("DELETE FROM headlines_fts WHERE id=?", (row_id,))
                conn.execute(
                    "INSERT INTO headlines_fts(id, content) VALUES(?,?)",
                    (row_id, _fts_content(f"{title} {item.get('summary') or ''}")),
                )
                written += 1
        return written

    def prune(self, retention_days: int) -> int:
        """Delete rows fetched more than retention_days ago. Returns the number removed."""
        self.initialize()
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat(timespec="seconds")
        with self.connection() as conn:
            ids = [r["id"] for r in conn.execute("SELECT id FROM headlines WHERE fetched_at < ?", (cutoff,))]
            for row_id in ids:
                conn.execute("DELETE FROM headlines_fts WHERE id=?", (row_id,))
                conn.execute("DELETE FROM headlines WHERE id=?", (row_id,))
        return len(ids)

    def search(self, text: str, limit: int = 20, since: date | None = None) -> list[dict]:
        """FTS5 OR-search over title+summary tokens and Tagalog stems; best BM25 first."""
        self.initialize()
        tokens = [t for t in dict.fromkeys(_tokenize(text)) if t not in _STOPWORDS][:40]
        if not tokens:
            return []
        terms = [t.replace('"', "") for t in _token_variants(tokens) if t]
        query = " OR ".join(f'"{t}"' for t in terms if t)
        sql = """SELECT h.*, bm25(headlines_fts) AS rank FROM headlines_fts
                 JOIN headlines h ON h.id = headlines_fts.id
                 WHERE headlines_fts MATCH ?"""
        params: list = [query]
        if since is not None:
            sql += " AND (h.published_at IS NULL OR h.published_at >= ? OR h.is_fact_check = 1)"  # debunks stay relevant for years
            params.append(since.isoformat())
        sql += " ORDER BY rank LIMIT ?"
        params.append(max(1, int(limit)))
        with self.connection() as conn:
            return [dict(row) for row in conn.execute(sql, params)]

    def get_by_canonical_url(self, canonical_url: str) -> dict | None:
        self.initialize()
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM headlines WHERE canonical_url=?", (canonical_url,)).fetchone()
            return dict(row) if row else None

    def stats(self) -> dict:
        self.initialize()
        with self.connection() as conn:
            total = conn.execute("SELECT COUNT(*) FROM headlines").fetchone()[0]
            newest = conn.execute("SELECT MAX(published_at) FROM headlines").fetchone()[0]
            per_publisher = {
                r["publisher"]: r["n"]
                for r in conn.execute("SELECT publisher, COUNT(*) AS n FROM headlines GROUP BY publisher")
            }
        return {"total": total, "newest_published": newest, "by_publisher": per_publisher}
