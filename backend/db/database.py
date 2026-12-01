"""SQLite archive with FTS5, guarded Tagalog stemming, TTL freshness, and dense vectors."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date, timedelta
import json
import math
from pathlib import Path
import re
import sqlite3

from config import settings
from db.models import EvidenceRecord, claim_key, source_id
from services.embeddings import cosine_similarity

_TOKEN_RE = re.compile(r"\d+(?:[,.]\d+)*(?:%)?|[^\W\d_]+")
_VOWELS = set("aeiou")
_TAGALOG_PREFIXES = (
    "nakapag",
    "makapag",
    "pinagpa",
    "nagpapa",
    "magpapa",
    "pinag",
    "nagpa",
    "magpa",
    "pagpa",
    "nagka",
    "magka",
    "pagka",
    "naki",
    "maki",
    "ipag",
    "naka",
    "maka",
    "nag",
    "mag",
    "pag",
)
_STOPWORDS = frozenset({
    "the", "a", "an", "of", "and", "to", "in", "is", "are", "has", "have",
    "ang", "ng", "sa", "mga", "ay", "na", "si", "at",
})
# Words where Tagalog affix-like substrings are part of the root or proper place/person name.
_PROTECTED_STEM_WORDS = frozenset({
    "kailangan", "maganda", "magandang", "mahalaga", "kapayapaan", "katotohanan",
    "palawan", "bulacan", "pangasinan", "cagayan", "batanes", "malacanang", "malacañang",
    "manila", "davao", "bacoor", "laguna", "cavite", "pampanga", "tarlac", "makati",
    "pasig", "batangas", "iloilo", "malolos", "cebu", "quezon", "mindoro", "ecija",
    "magazine", "magnet", "magnitude", "rumors", "rumor", "humane", "human", "humans",
    "humor", "number", "summer", "suman", "binay", "marcos", "duterte", "aquino",
    "reyes", "santos", "villanueva", "delavega", "pinoy", "ministro",
})


def stem_tagalog(token: str) -> str:
    """Light Tagalog affix stemmer guarded against root false conflations."""
    word = str(token or "").casefold()
    if len(word) < 5 or not word.isalpha() or word in _PROTECTED_STEM_WORDS:
        return word

    had_ka_prefix = False
    for pref in _TAGALOG_PREFIXES:
        if word.startswith(pref) and len(word) - len(pref) >= 4:
            word = word[len(pref):]
            break
    else:
        if word.startswith("ka") and word.endswith(("han", "an")) and len(word) >= 8:
            word = word[2:]
            had_ka_prefix = True

    for suf in ("han", "hin", "an", "in"):
        if word.endswith(suf):
            min_len = 7 if suf in ("an", "in") else 6
            if len(word) < min_len:
                continue
            stem_candidate = word[:-len(suf)]
            if len(stem_candidate) < 4:
                continue
            if suf in ("an", "in") and stem_candidate[-1] in _VOWELS:
                continue
            word = stem_candidate
            break

    # Strip Tagalog infixes (-um-, -in-) after initial consonant only on plausible Tagalog roots.
    if len(word) >= 6 and word[0] not in _VOWELS and word[1:3] in ("um", "in"):
        candidate = word[0] + word[3:]
        if (
            len(candidate) >= 4
            and (candidate[1] in _VOWELS or had_ka_prefix)
            and not (word[1:3] == "um" and candidate.endswith(("s", "e")))
        ):
            word = candidate

    # Strip CV reduplication (e.g. babakuna -> bakuna, bibigay -> bigay).
    if len(word) >= 6 and word[0] not in _VOWELS and word[1] in _VOWELS and word[:2] == word[2:4]:
        candidate = word[2:]
        if len(candidate) >= 4:
            word = candidate

    return word


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text or "").casefold())


def _fts_content(text: str) -> str:
    tokens = _tokenize(text)
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        stem = stem_tagalog(tok)
        if stem != tok:
            expanded.append(stem)
    return " ".join(expanded)


def _token_variants(tokens: list[str]) -> set[str]:
    out: set[str] = set()
    for tok in tokens:
        out.add(tok)
        out.add(stem_tagalog(tok))
    return out


def _is_record_expired(doc: dict, today: date) -> bool:
    review_raw = doc.get("review_after")
    if review_raw:
        try:
            if today > date.fromisoformat(str(review_raw)[:10]):
                return True
        except ValueError:
            pass
    if doc.get("time_sensitive"):
        ttl_days = int((settings.VERDICT_POLICY or {}).get("archive_person_status_ttl_days", 7))
        ref_raw = doc.get("retrieved_date") or doc.get("published_date")
        if ref_raw:
            try:
                ref_d = date.fromisoformat(str(ref_raw)[:10])
                if (today - ref_d).days > ttl_days:
                    return True
            except ValueError:
                pass
    return False


class Archive:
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

    def initialize(self):
        with self.connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS evidence (
                    id TEXT PRIMARY KEY, source_url TEXT NOT NULL, claim_key TEXT NOT NULL,
                    document TEXT NOT NULL, embedding TEXT, embedding_model TEXT
                );
                CREATE INDEX IF NOT EXISTS evidence_claim_key ON evidence(claim_key);
                CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts USING fts5(id UNINDEXED, content);
            """)

    def import_records(self, records: list[EvidenceRecord]) -> int:
        self.initialize()
        imported = 0
        with self.connection() as conn:
            for record in records:
                if str(record.verdict.value if hasattr(record.verdict, "value") else record.verdict) == "unavailable":
                    continue
                url = str(record.source_url)
                identifier = source_id(url + "|" + claim_key(record.claim_text))
                document = record.model_dump(mode="json")
                serialized = json.dumps(document, ensure_ascii=False)
                old = conn.execute("SELECT document FROM evidence WHERE id=?", (identifier,)).fetchone()
                keep_vector = old and old["document"] == serialized
                conn.execute(
                    """INSERT INTO evidence(id, source_url, claim_key, document) VALUES(?,?,?,?)
                    ON CONFLICT(id) DO UPDATE SET document=excluded.document""",
                    (identifier, url, claim_key(record.claim_text), serialized),
                )
                if not keep_vector:
                    conn.execute("UPDATE evidence SET embedding=NULL, embedding_model=NULL WHERE id=?", (identifier,))
                conn.execute("DELETE FROM evidence_fts WHERE id=?", (identifier,))
                text = " ".join([record.claim_text, *record.aliases, record.title, record.snippet])
                conn.execute("INSERT INTO evidence_fts(id,content) VALUES(?,?)", (identifier, _fts_content(text)))
                imported += 1
        return imported

    def cache_verification(
        self,
        *,
        claim_text: str,
        verdict: str,
        claim_type: str,
        source_url: str,
        title: str,
        publisher: str,
        snippet: str,
        published_date: date | None = None,
        as_of_date: date | None = None,
    ) -> bool:
        """Archive a verified result only when Phase H policy allows caching (never unavailable or uncached person_status)."""
        if str(verdict or "").lower() == "unavailable":
            return False
        policy = settings.VERDICT_POLICY or {}
        if claim_type == "person_status" and not policy.get("archive_cache_person_status", False):
            return False
        today = as_of_date or date.today()
        pub_d = published_date or today
        time_sensitive = claim_type in {"person_status", "statistic"}
        ttl_days = (
            int(policy.get("archive_person_status_ttl_days", 7))
            if claim_type == "person_status"
            else int(policy.get("debunk_exemption_max_days", 1825))
        )
        record = EvidenceRecord(
            claim_text=claim_text,
            verdict=verdict,
            title=title,
            publisher=publisher,
            source_url=source_url,
            published_date=pub_d,
            retrieved_date=today,
            snippet=snippet,
            aliases=[],
            original_rating=str(verdict),
            time_sensitive=time_sensitive,
            review_after=today + timedelta(days=ttl_days),
        )
        return self.import_records([record]) == 1

    def records(self) -> list[dict]:
        self.initialize()
        with self.connection() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM evidence ORDER BY id")]

    def records_needing_vectors(self, model: str) -> list[dict]:
        """Return archive rows that have no embedding or were embedded with a different model signature."""
        return [
            row
            for row in self.records()
            if not row.get("embedding") or row.get("embedding_model") != model
        ]

    def set_vector(self, identifier: str, model: str, vector: list[float]):
        if not vector or not all(math.isfinite(x) for x in vector):
            raise ValueError("Embedding must contain finite values")
        with self.connection() as conn:
            conn.execute(
                "UPDATE evidence SET embedding=?, embedding_model=? WHERE id=?",
                (json.dumps(vector), model, identifier),
            )

    def search(
        self,
        claim: str,
        vector: list[float] | None = None,
        model: str = "",
        limit: int = 8,
        as_of_date: date | None = None,
    ) -> list[dict]:
        self.initialize()
        today = as_of_date or date.today()
        tokens = list(dict.fromkeys(_tokenize(claim)))[:40]
        candidates = {}
        with self.connection() as conn:
            if tokens:
                fts_terms = list(_token_variants(tokens))
                query = " OR ".join('"' + token.replace('"', "") + '"' for token in fts_terms)
                rows = conn.execute(
                    """SELECT e.*, bm25(evidence_fts) AS rank FROM evidence_fts
                    JOIN evidence e ON e.id=evidence_fts.id WHERE evidence_fts MATCH ? ORDER BY rank LIMIT 30""",
                    (query,),
                )
                query_tokens = [tok for tok in tokens if tok not in _STOPWORDS]
                for row in rows:
                    doc = json.loads(row["document"])
                    if doc.get("verdict") == "unavailable" or _is_record_expired(doc, today):
                        continue
                    doc_tokens = [
                        tok
                        for tok in _tokenize(" ".join([doc["claim_text"], *doc["aliases"], doc["title"]]))
                        if tok not in _STOPWORDS
                    ]
                    doc_variants = _token_variants(doc_tokens)
                    matched = sum(
                        1
                        for qtok in query_tokens
                        if qtok in doc_variants or stem_tagalog(qtok) in doc_variants
                    )
                    overlap = matched / max(1, len(query_tokens))
                    if overlap >= 0.3 and matched >= min(2, len(query_tokens)):
                        candidates[row["id"]] = (dict(row), overlap, "keyword")
            for row in conn.execute("SELECT * FROM evidence"):
                doc = json.loads(row["document"])
                if doc.get("verdict") == "unavailable" or _is_record_expired(doc, today):
                    continue
                exact = claim_key(claim) in {claim_key(doc["claim_text"]), *(claim_key(x) for x in doc["aliases"])}
                if exact:
                    candidates[row["id"]] = (dict(row), 1.0, "exact")
                elif vector and row["embedding_model"] == model and row["embedding"]:
                    stored = json.loads(row["embedding"])
                    if len(stored) != len(vector):
                        continue
                    score = cosine_similarity(stored, vector)
                    if score >= 0.6 and score > candidates.get(row["id"], ({}, 0, ""))[1]:
                        candidates[row["id"]] = (dict(row), score, "vector")
        results = []
        for row, score, method in sorted(candidates.values(), key=lambda item: item[1], reverse=True)[:limit]:
            doc = json.loads(row["document"])
            results.append({
                **doc,
                "id": row["id"],
                "score": score,
                "match_method": method,
                "source_type": "local_archive",
                "relevance": "contextual",
            })
        return results


def load_records(path: str | Path) -> list[EvidenceRecord]:
    return [EvidenceRecord.model_validate(item) for item in json.loads(Path(path).read_text(encoding="utf-8"))]
