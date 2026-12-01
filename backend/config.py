"""
Application configuration.

Loads settings from environment variables (via .env file).
All configurable values should be accessed through the `settings` singleton.
"""

import json
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

_DEFAULT_SOURCE_TIERS: dict[str, list[str]] = {
    "official_lgu": ["gov.ph"],
    "fact_checker": ["verafiles.org", "tsek.ph", "factcheck.afp.com"],
    "state_media": ["pna.gov.ph", "pia.gov.ph", "pco.gov.ph"],
    "national_news": ["rappler.com", "gmanetwork.com", "inquirer.net", "philstar.com"],
    "other": [],
}


def _load_sources_config(path: Path) -> tuple[dict[str, list[str]], dict[str, str], dict]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            tiers = {
                str(tier): [str(d).strip().lower() for d in domains if str(d).strip()]
                for tier, domains in data.items()
                if tier in {"official_lgu", "fact_checker", "state_media", "national_news", "other"} and isinstance(domains, list)
            }
            groups = {
                str(k).strip().lower(): str(v).strip()
                for k, v in (data.get("publisher_groups") or {}).items()
                if str(k).strip() and str(v).strip()
            }
            tsek = data.get("tsek_coalition") or {}
            return tiers, groups, tsek if isinstance(tsek, dict) else {}
    return {tier: list(domains) for tier, domains in _DEFAULT_SOURCE_TIERS.items()}, {}, {}


def _load_json_config(path: Path, default: dict) -> dict:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return default


class Settings:
    """Application settings loaded from environment variables."""

    def __init__(self):
        self.HOST: str = os.getenv("HOST", "0.0.0.0")
        self.PORT: int = int(os.getenv("PORT", "8001"))
        self.DEBUG: bool = os.getenv("DEBUG", "true").lower() == "true"

        # CORS origins — comma-separated list
        origins_str = os.getenv("ALLOWED_ORIGINS", "")
        self.ALLOWED_ORIGINS: list[str] = [
            origin.strip()
            for origin in origins_str.split(",")
            if origin.strip()
        ]

        # Optional live search and evidence evaluation credentials.
        self.SEARCH_API_KEY: str | None = os.getenv("SEARCH_API_KEY")
        self.SEARCH_ENGINE_ID: str | None = os.getenv("SEARCH_ENGINE_ID")
        self.LLM_API_KEY: str | None = os.getenv("LLM_API_KEY")
        self.LLM_MODEL: str | None = os.getenv("LLM_MODEL")
        self.GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or self.LLM_API_KEY
        self.LLM_MODEL = self.LLM_MODEL or "gemini-3.5-flash-lite"
        self.SEARCH_API_KEY = os.getenv("TAVILY_API_KEY") or self.SEARCH_API_KEY
        self.ARCHIVE_PATH = Path(os.getenv("ARCHIVE_PATH", str(BASE_DIR / "data" / "archive.sqlite3")))
        self.ARCHIVE_SEED = BASE_DIR / "data" / "archive.json"
        self.EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "gemini" if self.GEMINI_API_KEY else "none")
        self.EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
        self.LOCAL_EMBEDDING_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        self.LOCAL_EMBEDDING_REVISION: str | None = os.getenv("LOCAL_EMBEDDING_REVISION", "e8f8c211226b894fcb81acc59f3b34ba3efd5f42") or None
        self.RERANK_ENABLED: bool = os.getenv("RERANK_ENABLED", "false").lower() == "true"
        self.RERANK_TOP_K: int = int(os.getenv("RERANK_TOP_K", "10"))
        self.PROVIDER_TIMEOUT_SECONDS = float(os.getenv("PROVIDER_TIMEOUT_SECONDS", "20"))
        self.EXTRACT_TIMEOUT_SECONDS = float(os.getenv("EXTRACT_TIMEOUT_SECONDS", "8"))
        self.VERIFY_TIMEOUT_SECONDS = float(os.getenv("VERIFY_TIMEOUT_SECONDS", "25"))
        self.CALIBRATION_PATH = Path(os.getenv("CALIBRATION_PATH", str(BASE_DIR / "data" / "calibration.json")))
        self.SOURCES_PATH = Path(os.getenv("SOURCES_PATH", str(BASE_DIR / "data" / "sources.json")))
        self.OFFICEHOLDERS_PATH = Path(os.getenv("OFFICEHOLDERS_PATH", str(BASE_DIR / "data" / "officeholders.json")))
        self.INFORMAL_REGIONS_PATH = Path(os.getenv("INFORMAL_REGIONS_PATH", str(BASE_DIR / "data" / "ph_informal_regions.json")))
        self.POLICY_PATH = Path(os.getenv("POLICY_PATH", str(BASE_DIR / "data" / "verdict_policy.json")))
        self.QUERY_TEMPLATES_PATH = Path(os.getenv("QUERY_TEMPLATES_PATH", str(BASE_DIR / "data" / "query_templates.json")))
        self.MAX_EVIDENCE = int(os.getenv("MAX_EVIDENCE", "10"))
        self.SEARCH_MAX_RESULTS = int(os.getenv("SEARCH_MAX_RESULTS", "8"))
        # Headline index (RSS feeds of trusted outlets) and headline matching.
        self.FEEDS_ENABLED: bool = os.getenv("FEEDS_ENABLED", "true").lower() == "true"
        self.FEEDS_PATH = Path(os.getenv("FEEDS_PATH", str(BASE_DIR / "data" / "feeds.json")))
        self.FEED_REFRESH_MINUTES = float(os.getenv("FEED_REFRESH_MINUTES", "15"))
        self.FEED_TIMEOUT_SECONDS = float(os.getenv("FEED_TIMEOUT_SECONDS", "10"))
        self.FEED_MAX_BYTES = int(os.getenv("FEED_MAX_BYTES", "2000000"))
        self.HEADLINE_RETENTION_DAYS = int(os.getenv("HEADLINE_RETENTION_DAYS", "180"))
        self.HEADLINE_STAGE_TIMEOUT_SECONDS = float(os.getenv("HEADLINE_STAGE_TIMEOUT_SECONDS", "4"))
        # "reported" shows a dedicated badge for a single-outlet match; "supported" maps it to Supported.
        self.HEADLINE_MATCH_VERDICT: str = os.getenv("HEADLINE_MATCH_VERDICT", "reported").lower()
        self.SOURCE_TIERS, self.PUBLISHER_GROUPS, self.TSEK_COALITION = _load_sources_config(self.SOURCES_PATH)
        self.OFFICEHOLDERS = _load_json_config(self.OFFICEHOLDERS_PATH, {"entries": {}})
        self.VERDICT_POLICY = _load_json_config(
            self.POLICY_PATH,
            {
                "staleness_days_by_claim_type": {
                    "person_status": 7,
                    "present_event": 7,
                    "event": 60,
                    "policy": 365,
                    "statistic": 180,
                    "quote": 365,
                },
                "debunk_exemption_max_days": 1825,
                "archive_person_status_ttl_days": 7,
                "archive_cache_person_status": False,
                "high_stakes": {"categories": [], "event_prefixes": [], "keywords": []},
                "time_budget": {"min_extract_seconds": 12.0, "min_eval_seconds": 3.0, "max_extract_calls_per_claim": 1},
            },
        )
        self.MAX_EXTRACT_CALLS_PER_CLAIM = int(
            os.getenv(
                "MAX_EXTRACT_CALLS_PER_CLAIM",
                str((self.VERDICT_POLICY.get("time_budget") or {}).get("max_extract_calls_per_claim", 1)),
            )
        )
        self.DOMAIN_TIER_MAP: dict[str, str] = {}
        ordered_domains: list[str] = []
        for tier, domains in self.SOURCE_TIERS.items():
            for domain in domains:
                self.DOMAIN_TIER_MAP[domain] = tier
                if domain not in ordered_domains:
                    ordered_domains.append(domain)
        self.SEARCH_DOMAINS = ordered_domains


settings = Settings()
