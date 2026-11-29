"""Small Gemini REST client (httpx). Streaming for the interviewer, JSON mode for batch turns and scoring.

- The key goes in the `x-goog-api-key` header, never in the URL, and is never printed or saved.
- Every HTTP request is counted in the Budget first.
- HTTP 429 / 5xx: wait 20s, 40s, 60s, then give up. A daily-quota 429 stops at once (retrying wastes budget).
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

import httpx

from .budget import Budget
from .config import ROOT

API = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
BACKOFF_S = (20, 40, 60)
RETRY_STATUS = {429, 500, 502, 503, 504}


class GeminiError(RuntimeError):
    pass


class DailyLimit(GeminiError):
    pass


class RateLimited(GeminiError):
    pass


def load_key(env_file: Optional[Path] = None) -> str:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"].strip()
    path = Path(env_file) if env_file else ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise GeminiError("No GEMINI_API_KEY in the environment or in .env")


def _short_error(status: int, body: str) -> str:
    try:
        msg = json.loads(body).get("error", {}).get("message", "")
    except (ValueError, AttributeError):
        msg = body
    return f"HTTP {status}: {msg[:300]}"


def _is_daily(body: str) -> bool:
    return "PerDay" in body or "per day" in body.lower()


def _texts(chunk: dict) -> List[str]:
    out = []
    for cand in chunk.get("candidates", []) or []:
        for part in (cand.get("content") or {}).get("parts", []) or []:
            if "text" in part and not part.get("thought"):
                out.append(part["text"])
    return out


class GeminiClient:
    def __init__(
        self,
        key: str,
        budget: Budget,
        model: str = DEFAULT_MODEL,
        transport: Optional[httpx.BaseTransport] = None,
        async_transport: Optional[httpx.AsyncBaseTransport] = None,
        sleep: Callable[[float], None] = time.sleep,
        asleep: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        self._key = key
        self.budget = budget
        self.model = model
        self._transport = transport
        self._async_transport = async_transport
        self._sleep = sleep
        self._asleep = asleep

    def _headers(self) -> Dict[str, str]:
        return {"x-goog-api-key": self._key, "Content-Type": "application/json"}

    @staticmethod
    def body(system: str, contents: List[dict], max_tokens: int, thinking: Optional[str],
             schema: Optional[dict] = None) -> dict:
        gen: Dict[str, Any] = {"maxOutputTokens": max_tokens}
        if thinking:
            gen["thinkingConfig"] = {"thinkingLevel": thinking}
        if schema is not None:
            gen["responseMimeType"] = "application/json"
            gen["responseSchema"] = schema
        return {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents, "generationConfig": gen}

    # ---------- one-shot (JSON) ----------
    def generate(self, system: str, contents: List[dict], *, purpose: str, schema: Optional[dict] = None,
                 thinking: Optional[str] = "low", max_tokens: int = 8192) -> Tuple[str, dict]:
        url = f"{API}/{self.model}:generateContent"
        payload = self.body(system, contents, max_tokens, thinking, schema)
        retries = 0
        with httpx.Client(transport=self._transport, timeout=120) as http:
            for attempt in range(len(BACKOFF_S) + 1):
                n = self.budget.take(purpose)
                t0 = time.perf_counter()
                try:
                    r = http.post(url, headers=self._headers(), json=payload)
                except httpx.HTTPError as e:
                    self.budget.note(n, "network_error")
                    raise GeminiError(f"network error: {type(e).__name__}") from None
                ms = round((time.perf_counter() - t0) * 1000)
                if r.status_code == 200:
                    data = r.json()
                    usage = data.get("usageMetadata", {})
                    self.budget.note(n, "ok", {"ms": ms})
                    text = "".join(_texts(data))
                    return text, {"usage": usage, "ms": ms, "retries": retries}
                self.budget.note(n, f"http_{r.status_code}")
                if r.status_code == 429 and _is_daily(r.text):
                    raise DailyLimit(_short_error(r.status_code, r.text))
                if r.status_code in RETRY_STATUS and attempt < len(BACKOFF_S):
                    retries += 1
                    self._sleep(BACKOFF_S[attempt])
                    continue
                if r.status_code == 429:
                    raise RateLimited(_short_error(r.status_code, r.text))
                raise GeminiError(_short_error(r.status_code, r.text))
        raise GeminiError("unreachable")

    def generate_json(self, system: str, contents: List[dict], *, purpose: str, schema: dict,
                      thinking: Optional[str] = "low", max_tokens: int = 8192) -> Tuple[dict, dict]:
        text, meta = self.generate(system, contents, purpose=purpose, schema=schema, thinking=thinking,
                                   max_tokens=max_tokens)
        try:
            return json.loads(text), meta
        except ValueError:
            raise GeminiError(f"model did not return valid JSON ({len(text)} chars)") from None

    # ---------- streaming ----------
    async def astream(self, system: str, contents: List[dict], *, purpose: str, thinking: Optional[str] = "minimal",
                      max_tokens: int = 1024) -> AsyncIterator[Tuple[str, Any]]:
        """Yields ("text", str) for each chunk, then ("meta", dict) with timings and usage."""
        url = f"{API}/{self.model}:streamGenerateContent?alt=sse"
        payload = self.body(system, contents, max_tokens, thinking)
        retries = 0
        async with httpx.AsyncClient(transport=self._async_transport, timeout=60) as http:
            for attempt in range(len(BACKOFF_S) + 1):
                n = self.budget.take(purpose)
                t0 = time.perf_counter()
                first_ms = None
                usage: dict = {}
                async with http.stream("POST", url, headers=self._headers(), json=payload) as r:
                    if r.status_code != 200:
                        body = (await r.aread()).decode("utf-8", "replace")
                        self.budget.note(n, f"http_{r.status_code}")
                        if r.status_code == 429 and _is_daily(body):
                            raise DailyLimit(_short_error(r.status_code, body))
                        if r.status_code in RETRY_STATUS and attempt < len(BACKOFF_S):
                            retries += 1
                            await self._asleep(BACKOFF_S[attempt])
                            continue
                        if r.status_code == 429:
                            raise RateLimited(_short_error(r.status_code, body))
                        raise GeminiError(_short_error(r.status_code, body))
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        chunk = json.loads(line[5:].strip())
                        if chunk.get("usageMetadata"):
                            usage = chunk["usageMetadata"]
                        for t in _texts(chunk):
                            if first_ms is None:
                                first_ms = (time.perf_counter() - t0) * 1000
                            yield ("text", t)
                total_ms = (time.perf_counter() - t0) * 1000
                self.budget.note(n, "ok", {"ms": round(total_ms)})
                yield ("meta", {"first_token_ms": first_ms, "model_total_ms": total_ms, "usage": usage,
                                "retries": retries})
                return
