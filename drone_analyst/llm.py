"""Small, dependency-free Gemini client with honest error handling.

Design goals
- Diagnose failures correctly: a busy server (503) is not a bad API key.
- Retry transient errors with backoff, then move on to a backup model.
- Never put the API key in a URL, a log line or an error message.
- Fully testable: the HTTP call is an injectable `transport`.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

DEFAULT_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODELS = ("gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-flash-lite")

# status codes worth retrying on the same model
TRANSIENT = {429, 500, 502, 503, 504}

Transport = Callable[[str, dict, dict, float], "tuple[int, dict]"]


@dataclass
class LLMResult:
    ok: bool
    text: str = ""
    model: str = ""
    error: str = ""                 # plain-English cause, safe to show to the user
    attempts: int = 0
    tried: list[str] = field(default_factory=list)   # "model: reason" for every failed model

    @property
    def used_backup(self) -> bool:
        return self.ok and bool(self.tried)


def image_part(data: bytes, mime: str = "image/jpeg") -> dict:
    return {"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode("ascii")}}


def text_part(text: str) -> dict:
    return {"text": text}


def _urllib_transport(url: str, headers: dict, body: dict, timeout: float):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            payload = json.loads(e.read().decode("utf-8"))
        except Exception:
            payload = {}
        return e.code, payload


class GeminiClient:
    def __init__(
        self,
        api_key: Optional[str],
        models: Sequence[str] = DEFAULT_MODELS,
        transport: Optional[Transport] = None,
        retries_per_model: int = 2,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = 60.0,
    ):
        self.api_key = (api_key or "").strip()
        self.models = [m.strip() for m in models if m and m.strip()]
        self._transport = transport or _urllib_transport
        self.retries = retries_per_model
        self._sleep = sleep
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.api_key) and bool(self.models)

    # ------------------------------------------------------------------ public
    def generate(
        self,
        parts: list[dict],
        system: Optional[str] = None,
        json_mode: bool = False,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> LLMResult:
        if not self.configured:
            return LLMResult(False, error="No Gemini API key configured.")

        body: dict = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_output_tokens},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"

        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        tried: list[str] = []
        attempts = 0

        for model in self.models:
            base = os.environ.get("GEMINI_API_BASE", DEFAULT_BASE).rstrip("/")
            url = f"{base}/{model}:generateContent"
            reason = ""
            for attempt in range(self.retries + 1):
                attempts += 1
                try:
                    status, payload = self._transport(url, headers, body, self.timeout)
                except Exception as exc:  # network down, DNS, timeout
                    status, payload = 0, {"_exc": f"{type(exc).__name__}"}

                if status == 200:
                    text, why = _extract_text(payload)
                    if text:
                        return LLMResult(True, text, model, attempts=attempts, tried=tried)
                    reason = why
                    break                      # blocked or empty: another attempt will not help

                if status in (401, 403) or _is_bad_key(status, payload):
                    # Wrong key will fail on every model; stop immediately and say so.
                    return LLMResult(False, error="The Gemini API key was rejected. Check that it is correct and enabled.",
                                     attempts=attempts, tried=tried)
                if status == 404:
                    reason = "model not available for this key"
                    break
                if status == 0 or status in TRANSIENT:
                    reason = _transient_reason(status, payload)
                    if attempt < self.retries:
                        self._sleep(min(2 ** attempt, 8))
                        continue
                    break
                reason = f"HTTP {status}: {_api_message(payload)}"
                break

            # Error text can come from the server; make sure the key can never appear in it.
            tried.append(f"{model}: {reason}".replace(self.api_key, "***"))

        return LLMResult(False, error="All Gemini models failed. " + "; ".join(tried), attempts=attempts, tried=tried)

    def ask_text(self, prompt: str, system: Optional[str] = None, **kw) -> LLMResult:
        return self.generate([text_part(prompt)], system=system, **kw)

    def test_connection(self) -> LLMResult:
        return self.ask_text("Reply with the single word: ok", max_output_tokens=64)


# ---------------------------------------------------------------------- helpers
def _extract_text(payload: dict) -> "tuple[str, str]":
    cands = payload.get("candidates") or []
    if not cands:
        block = (payload.get("promptFeedback") or {}).get("blockReason")
        return "", f"response blocked ({block})" if block else "empty response"
    parts = ((cands[0].get("content") or {}).get("parts")) or []
    text = "".join(p.get("text", "") for p in parts).strip()
    if text:
        return text, ""
    return "", f"no text returned (finish reason: {cands[0].get('finishReason', 'unknown')})"


def _api_message(payload: dict) -> str:
    err = payload.get("error") or {}
    return str(err.get("message") or err.get("status") or "unknown error")[:160]


def _is_bad_key(status: int, payload: dict) -> bool:
    err = payload.get("error") or {}
    blob = f"{err.get('status', '')} {err.get('message', '')}".lower()
    return status == 400 and ("api key not valid" in blob or "api_key_invalid" in blob)


def _transient_reason(status: int, payload: dict) -> str:
    if status == 0:
        return f"network error ({payload.get('_exc', 'unknown')})"
    if status == 429:
        return "rate limited (quota or too many requests)"
    return f"server busy (HTTP {status})"


def describe(result: LLMResult) -> str:
    """One honest line for the sidebar."""
    if result.ok and not result.tried:
        return f"Connected ({result.model})"
    if result.ok:
        return f"Connected via backup model {result.model} ({result.tried[0]})"
    return result.error
