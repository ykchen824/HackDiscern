"""Zero-dependency async OpenAI-compatible HTTP client for offline Teacher models (e.g. GPT-6.2 Sol)."""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any


def _parse_key_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in re.split(r"[,;\n]+", raw) if part.strip()]


def _dedup_keys(items: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        k = (item or "").strip()
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return tuple(out)


def _endpoint_url(base_url: str) -> str:
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    return cleaned if cleaned.endswith("/chat/completions") else f"{cleaned}/chat/completions"


def _endpoint_host(base_url: str) -> str:
    try:
        return urllib.parse.urlparse(base_url).netloc or base_url
    except Exception:  # noqa: BLE001
        return base_url


@dataclass(frozen=True)
class TeacherEndpoint:
    """Single OpenAI-compatible teacher endpoint credential tuple."""

    base_url: str
    api_key: str
    model: str = "gpt-6.2-sol"


def _parse_endpoints_env(raw: str | None, default_model: str) -> list[TeacherEndpoint]:
    text = (raw or "").strip()
    if not text:
        return []
    parsed: list[TeacherEndpoint] = []
    if text.startswith("["):
        try:
            items = json.loads(text)
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    url = str(item.get("base_url") or "").strip().rstrip("/")
                    key = str(item.get("api_key") or "").strip()
                    model = str(item.get("model") or default_model).strip()
                    if url and key:
                        parsed.append(TeacherEndpoint(base_url=url, api_key=key, model=model))
                return parsed
        except json.JSONDecodeError:
            pass
    for entry in re.split(r"[;\n]+", text):
        entry = entry.strip()
        if not entry:
            continue
        parts = [p.strip() for p in entry.split("|")]
        if len(parts) >= 2 and parts[0] and parts[1]:
            model = parts[2] if len(parts) >= 3 and parts[2] else default_model
            parsed.append(TeacherEndpoint(base_url=parts[0].rstrip("/"), api_key=parts[1], model=model))
    return parsed


@dataclass(frozen=True)
class TeacherConfig:
    """Connection config for one or more external OpenAI-compatible teacher endpoints."""

    base_url: str
    api_key: str
    model: str = "gpt-6.2-sol"
    timeout_sec: float = 120.0
    max_retries: int = 6
    api_keys: tuple[str, ...] = ()
    endpoints: tuple[TeacherEndpoint, ...] = ()

    def resolved_api_keys(self) -> tuple[str, ...]:
        """Return non-empty, order-preserving deduplicated API keys."""
        if self.endpoints:
            return _dedup_keys([ep.api_key for ep in self.endpoints])
        return _dedup_keys((self.api_key, *self.api_keys))

    def resolved_endpoints(self) -> tuple[TeacherEndpoint, ...]:
        """Return normalized, order-preserving deduplicated `(base_url, api_key, model)` endpoints."""
        raw: list[TeacherEndpoint] = []
        if self.endpoints:
            raw.extend(self.endpoints)
        elif self.base_url:
            for k in self.resolved_api_keys():
                raw.append(TeacherEndpoint(base_url=self.base_url.rstrip("/"), api_key=k, model=self.model))
        seen: set[tuple[str, str, str]] = set()
        out: list[TeacherEndpoint] = []
        for ep in raw:
            url = (ep.base_url or "").strip().rstrip("/")
            key = (ep.api_key or "").strip()
            model = (ep.model or self.model).strip()
            if not url or not key:
                continue
            ident = (url, key, model)
            if ident in seen:
                continue
            seen.add(ident)
            out.append(TeacherEndpoint(base_url=url, api_key=key, model=model))
        return tuple(out)

    @classmethod
    def from_env(
        cls,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        api_keys: list[str] | tuple[str, ...] | None = None,
    ) -> "TeacherConfig":
        resolved_model = (model or os.environ.get("TEACHER_MODEL") or "gpt-6.2-sol").strip()

        # Explicit CLI override for base_url or api_key bypasses TEACHER_ENDPOINTS pool
        if base_url or api_key:
            resolved_url = (base_url or os.environ.get("TEACHER_BASE_URL") or "").strip().rstrip("/")
            env_single = (api_key or os.environ.get("TEACHER_API_KEY") or "").strip()
            pool = _dedup_keys([env_single, *list(api_keys or ())])
            if not resolved_url:
                raise ValueError("Missing TEACHER_BASE_URL (set in .env or pass --teacher-base-url).")
            if not pool:
                raise ValueError(
                    "Missing TEACHER_API_KEY / TEACHER_API_KEYS (set in .env or pass --teacher-api-key)."
                )
            return cls(
                base_url=resolved_url,
                api_key=pool[0],
                model=resolved_model,
                api_keys=pool,
            )

        env_endpoints = _parse_endpoints_env(os.environ.get("TEACHER_ENDPOINTS"), resolved_model)
        resolved_url = (os.environ.get("TEACHER_BASE_URL") or "").strip().rstrip("/")
        env_single = (os.environ.get("TEACHER_API_KEY") or "").strip()
        env_multi = _parse_key_list(os.environ.get("TEACHER_API_KEYS"))
        key_pool = _dedup_keys([env_single, *env_multi, *list(api_keys or ())])

        combined: list[TeacherEndpoint] = list(env_endpoints)
        if not env_endpoints and resolved_url and key_pool:
            for k in key_pool:
                combined.append(TeacherEndpoint(base_url=resolved_url, api_key=k, model=resolved_model))

        seen: set[tuple[str, str, str]] = set()
        deduped_eps: list[TeacherEndpoint] = []
        for ep in combined:
            ident = (ep.base_url.rstrip("/"), ep.api_key.strip(), ep.model.strip())
            if ident[0] and ident[1] and ident not in seen:
                seen.add(ident)
                deduped_eps.append(TeacherEndpoint(base_url=ident[0], api_key=ident[1], model=ident[2]))

        if not deduped_eps:
            if not resolved_url:
                raise ValueError("Missing TEACHER_BASE_URL / TEACHER_ENDPOINTS (set in .env).")
            raise ValueError("Missing TEACHER_API_KEY / TEACHER_API_KEYS / TEACHER_ENDPOINTS (set in .env).")

        first = deduped_eps[0]
        return cls(
            base_url=first.base_url,
            api_key=first.api_key,
            model=first.model,
            api_keys=_dedup_keys([ep.api_key for ep in deduped_eps]),
            endpoints=tuple(deduped_eps),
        )


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Robustly extract the outermost JSON object from a teacher completion."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def _is_daily_quota_error(err_body: str) -> bool:
    low = (err_body or "").lower()
    return any(
        tok in low
        for tok in ("额度已用完", "daily", "quota", "insufficient_quota", "0 点重置")
    )


class OpenAICompatibleTeacherClient:
    """Async chat-completions client using stdlib `urllib.request` with multi-endpoint rotation."""

    def __init__(self, config: TeacherConfig, max_concurrency: int = 8) -> None:
        self.config = config
        self._endpoints: tuple[TeacherEndpoint, ...] = config.resolved_endpoints()
        if not self._endpoints:
            raise ValueError("TeacherConfig has no endpoints or API keys configured.")
        self._api_keys: tuple[str, ...] = tuple(ep.api_key for ep in self._endpoints)
        self._ep_idx = 0
        self._cooldown_until: dict[int, float] = {}
        self._gate = asyncio.Semaphore(max(1, max_concurrency))

    @property
    def num_keys(self) -> int:
        return len(self._endpoints)

    @property
    def num_endpoints(self) -> int:
        return len(self._endpoints)

    def _select_endpoint_index(self, exclude: set[int] | None = None) -> int:
        n = len(self._endpoints)
        if n == 1:
            return 0
        now = time.monotonic()
        excluded = exclude or set()

        for offset in range(n):
            idx = (self._ep_idx + offset) % n
            if idx in excluded:
                continue
            if self._cooldown_until.get(idx, 0.0) <= now:
                self._ep_idx = (idx + 1) % n
                return idx

        for offset in range(n):
            idx = (self._ep_idx + offset) % n
            if self._cooldown_until.get(idx, 0.0) <= now:
                self._ep_idx = (idx + 1) % n
                return idx

        best = min(range(n), key=lambda i: self._cooldown_until.get(i, 0.0))
        self._ep_idx = (best + 1) % n
        return best

    def _post_sync(self, endpoint_url: str, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            endpoint_url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "HackDiscern/2.0",
            },
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    async def chat_completion_async(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 2048,
        json_mode: bool = True,
    ) -> str:
        """Send one chat completion request with multi-endpoint rotation and exponential backoff."""
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        dropped_response_format = False
        swapped_max_completion_tokens = False
        dropped_temperature = False
        auth_failed_eps: set[int] = set()
        exclude_next: set[int] = set()
        n_eps = len(self._endpoints)

        async with self._gate:
            last_exc: Exception | None = None
            attempt = 0
            while attempt < self.config.max_retries:
                ep_idx = self._select_endpoint_index(exclude=exclude_next)
                ep = self._endpoints[ep_idx]
                ep_url = _endpoint_url(ep.base_url)
                ep_tag = f"ep#{ep_idx + 1}/{n_eps}@{_endpoint_host(ep.base_url)}"
                payload["model"] = ep.model
                exclude_next = set()
                try:
                    data = await asyncio.to_thread(self._post_sync, ep_url, payload, ep.api_key)
                    choices = data.get("choices") or []
                    if not choices:
                        raise RuntimeError(f"Teacher API ({ep_tag}) returned empty `choices`.")
                    return str(choices[0].get("message", {}).get("content") or "")
                except urllib.error.HTTPError as exc:
                    err_body = ""
                    try:
                        err_body = exc.read().decode("utf-8", errors="replace")[:500]
                    except Exception:  # noqa: BLE001
                        err_body = ""
                    detail = f"Teacher HTTP {exc.code} ({ep_tag}): {exc.reason}"
                    if err_body:
                        detail = f"{detail} | body={err_body}"
                    last_exc = RuntimeError(detail)

                    if exc.code in {400, 422}:
                        body_lower = err_body.lower()
                        retried_compat = False
                        if (
                            not swapped_max_completion_tokens
                            and "max_tokens" in payload
                            and "max_completion_tokens" in body_lower
                        ):
                            payload["max_completion_tokens"] = payload.pop("max_tokens")
                            swapped_max_completion_tokens = True
                            retried_compat = True
                        elif (
                            not dropped_temperature
                            and "temperature" in payload
                            and "temperature" in body_lower
                        ):
                            payload.pop("temperature", None)
                            dropped_temperature = True
                            retried_compat = True
                        elif json_mode and not dropped_response_format and "response_format" in payload:
                            payload.pop("response_format", None)
                            dropped_response_format = True
                            json_mode = False
                            retried_compat = True
                        if retried_compat:
                            continue

                    if exc.code in {401, 403}:
                        self._cooldown_until[ep_idx] = time.monotonic() + 300.0
                        auth_failed_eps.add(ep_idx)
                        exclude_next.add(ep_idx)
                        if len(auth_failed_eps) < n_eps:
                            attempt += 1
                            continue
                        raise last_exc from exc

                    if exc.code == 429:
                        cooldown_sec = 3600.0 if _is_daily_quota_error(err_body) else 30.0
                        self._cooldown_until[ep_idx] = time.monotonic() + cooldown_sec
                        exclude_next.add(ep_idx)
                        attempt += 1
                        if n_eps > 1 and attempt < self.config.max_retries:
                            await asyncio.sleep(random.uniform(0.1, 0.35))
                            continue

                    if exc.code not in {408, 429, 500, 502, 503, 504}:
                        raise last_exc from exc
                    exclude_next.add(ep_idx)
                except Exception as exc:  # noqa: BLE001
                    last_exc = RuntimeError(f"Teacher error ({ep_tag}): {exc}")
                    exclude_next.add(ep_idx)
                delay = min(60.0, 2.0 * (2**attempt)) + random.uniform(0.0, 1.0)
                attempt += 1
                await asyncio.sleep(delay)
            raise RuntimeError(f"Teacher API failed after {self.config.max_retries} retries: {last_exc}")
