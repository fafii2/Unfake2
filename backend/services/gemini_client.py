"""Single Gemini generateContent JSON client shared by claim understanding, slot extraction and evaluation."""
from __future__ import annotations

import asyncio
import json

import httpx

from config import settings

_RETRYABLE_STATUS = (500, 502, 503, 504)


async def generate_json(system: str, payload: dict, schema: dict, *, timeout: float | None = None) -> str:
    """POST a structured-output request and return the concatenated non-thought text.

    Retries once on transient 5xx responses. Raises httpx errors for the caller to classify.
    """
    async with httpx.AsyncClient(timeout=timeout or settings.PROVIDER_TIMEOUT_SECONDS) as client:
        for attempt in range(2):
            response = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{settings.LLM_MODEL}:generateContent",
                headers={"x-goog-api-key": settings.GEMINI_API_KEY},
                json={
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": json.dumps(payload, ensure_ascii=False)}]}],
                    "generationConfig": {
                        "temperature": 0,
                        "responseMimeType": "application/json",
                        "responseJsonSchema": schema,
                    },
                },
            )
            if response.status_code not in _RETRYABLE_STATUS or attempt:
                break
            await asyncio.sleep(0.5)
        response.raise_for_status()
        body = response.json()
    return "".join(
        part.get("text", "")
        for part in body["candidates"][0]["content"]["parts"]
        if not part.get("thought")
    )
