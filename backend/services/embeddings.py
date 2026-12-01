"""Embedding adapters. Cloud requests require configuration; local inference is optional."""
from __future__ import annotations

import asyncio
import logging
import math
from functools import lru_cache
import os
from pathlib import Path
import httpx
from config import settings

logger = logging.getLogger("unfake")


def _local_snapshot_cached() -> bool:
    """Return True when the pinned local embedding snapshot is already in the local Hugging Face cache."""
    model_id = str(settings.LOCAL_EMBEDDING_MODEL or "")
    if not model_id:
        return False
    p = Path(model_id)
    if p.exists():
        return True
    hub_dir = Path(os.path.expanduser("~")) / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}"
    rev = getattr(settings, "LOCAL_EMBEDDING_REVISION", None)
    if rev:
        return (hub_dir / "snapshots" / str(rev)).exists()
    return (hub_dir / "snapshots").exists() and any((hub_dir / "snapshots").iterdir())


def model_signature() -> str:
    if settings.EMBEDDING_PROVIDER == "local":
        rev = f"@{settings.LOCAL_EMBEDDING_REVISION}" if getattr(settings, "LOCAL_EMBEDDING_REVISION", None) else ""
        return f"{settings.EMBEDDING_PROVIDER}:{settings.LOCAL_EMBEDDING_MODEL}{rev}"
    return f"{settings.EMBEDDING_PROVIDER}:{settings.EMBEDDING_MODEL}"


@lru_cache(maxsize=1)
def local_model():
    from sentence_transformers import SentenceTransformer

    kwargs: dict = {
        "trust_remote_code": False,
        "model_kwargs": {"use_safetensors": True},
    }
    rev = getattr(settings, "LOCAL_EMBEDDING_REVISION", None)
    if rev:
        kwargs["revision"] = rev
    if _local_snapshot_cached():
        kwargs["local_files_only"] = True
    return SentenceTransformer(settings.LOCAL_EMBEDDING_MODEL, **kwargs)


def warm_local_model() -> bool:
    """Warm the local embedding model at startup without crashing when optional deps are absent."""
    if settings.EMBEDDING_PROVIDER != "local":
        return False
    try:
        local_model()
        return True
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.warning("Local embedding warmup skipped (%s); falling back to wording search.", type(exc).__name__)
        return False


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length finite numeric vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    denom = math.sqrt(sum(x * x for x in vec_a) * sum(y * y for y in vec_b))
    if not denom:
        return 0.0
    return sum(a * b for a, b in zip(vec_a, vec_b)) / denom


def _validate_vector(vector: object) -> list[float]:
    if not isinstance(vector, list) or not vector or not all(isinstance(x, (float, int)) and math.isfinite(x) for x in vector):
        raise ValueError("Invalid embedding response")
    return [float(x) for x in vector]


async def embed_text(text: str, query: bool = True) -> list[float] | None:
    if settings.EMBEDDING_PROVIDER == "none":
        return None
    if settings.EMBEDDING_PROVIDER == "local":
        vector = await asyncio.to_thread(lambda: local_model().encode(text, normalize_embeddings=True).tolist())
    elif settings.EMBEDDING_PROVIDER == "gemini" and settings.GEMINI_API_KEY:
        async with httpx.AsyncClient(timeout=settings.PROVIDER_TIMEOUT_SECONDS) as client:
            response = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{settings.EMBEDDING_MODEL}:embedContent",
                headers={"x-goog-api-key": settings.GEMINI_API_KEY},
                json={
                    "content": {"parts": [{"text": text}]},
                    "taskType": "RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT",
                },
            )
            response.raise_for_status()
            vector = response.json()["embedding"]["values"]
    else:
        raise ValueError("Embedding provider is unavailable or not configured")
    return _validate_vector(vector)


async def embed_texts(texts: list[str], query: bool = False) -> list[list[float]] | None:
    """Embed a batch of texts using the configured provider, or return None when disabled."""
    if settings.EMBEDDING_PROVIDER == "none":
        return None
    if not texts:
        return []
    if settings.EMBEDDING_PROVIDER == "local":
        vectors = await asyncio.to_thread(
            lambda: local_model().encode(texts, normalize_embeddings=True).tolist()
        )
        return [_validate_vector(vec) for vec in vectors]
    if settings.EMBEDDING_PROVIDER == "gemini" and settings.GEMINI_API_KEY:
        task_type = "RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT"
        requests_payload = [
            {
                "model": f"models/{settings.EMBEDDING_MODEL}",
                "content": {"parts": [{"text": t}]},
                "taskType": task_type,
            }
            for t in texts
        ]
        async with httpx.AsyncClient(timeout=settings.PROVIDER_TIMEOUT_SECONDS) as client:
            response = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{settings.EMBEDDING_MODEL}:batchEmbedContents",
                headers={"x-goog-api-key": settings.GEMINI_API_KEY},
                json={"requests": requests_payload},
            )
            response.raise_for_status()
            raw_list = response.json().get("embeddings", [])
        if len(raw_list) != len(texts):
            raise ValueError("Mismatched batch embedding count")
        return [_validate_vector(item.get("values")) for item in raw_list]
    raise ValueError("Embedding provider is unavailable or not configured")
