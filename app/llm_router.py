"""Streaming LLM router with automatic fallback.

Behaviour
- Tries targets in order (e.g. Groq model A -> Groq model B -> Gemini).
- "Busy" is handled three ways: provider error (429/5xx/overloaded), a request
  that is too large for the tier's tokens-per-minute limit, and a provider that
  simply hangs (no first token within FIRST_TOKEN_TIMEOUT).
- A target that just failed is put on a cooldown, so the next visitor is not
  made to wait on a model that is known to be busy.
- Fallback is only possible before the first token reaches the browser. After
  that the answer is committed; a mid-stream failure raises StreamInterrupted.
- SDK-level retries are disabled (max_retries=0). Otherwise the Groq SDK
  silently retries with backoff and delays the switch to the next model.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterator

logger = logging.getLogger("portfolio_assistant.router")


@dataclass(frozen=True)
class Target:
    provider: str  # "groq" | "gemini"
    model: str

    def label(self) -> str:
        return f"{self.provider}:{self.model}"


class StreamInterrupted(RuntimeError):
    """Raised when a provider fails after tokens were already sent."""


class AllProvidersFailed(RuntimeError):
    pass


class _Finish:
    def __init__(self, reason: str | None):
        self.reason = (reason or "stop").lower()


def parse_chain(spec: str) -> list[Target]:
    """'groq:openai/gpt-oss-120b, gemini:gemini-2.5-flash' -> [Target, ...]"""
    targets = []
    for item in spec.split(","):
        item = item.strip()
        if ":" not in item:
            continue
        provider, model = item.split(":", 1)
        provider, model = provider.strip().lower(), model.strip()
        if provider in {"groq", "gemini"} and model:
            targets.append(Target(provider, model))
    return targets


def classify_error(exc: Exception) -> tuple[float, str]:
    """Return (cooldown_seconds, kind). Every error falls through to the next
    target; this only decides how long the failing one is skipped."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    message = str(exc).lower()

    retry_after = None
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is not None:
        try:
            retry_after = float(headers.get("retry-after"))
        except (TypeError, ValueError):
            retry_after = None

    if status in (401, 403):
        return 600.0, "auth"  # wrong or revoked key: do not hammer it
    if status in (400, 404) and "token" not in message:
        return 600.0, "config"  # usually a wrong model name or unsupported parameter
    if status == 413 or "too large" in message or "tokens per minute" in message:
        return min(retry_after or 60.0, 120.0), "too_large"
    if status == 429 or "rate limit" in message or "quota" in message or "resource_exhausted" in message:
        return min(retry_after or 30.0, 120.0), "rate_limited"
    if isinstance(exc, TimeoutError) or "timeout" in message or "timed out" in message:
        return 20.0, "timeout"
    return min(retry_after or 20.0, 120.0), "unavailable"


def _iterate_with_timeouts(gen: Iterator[Any], first_timeout: float, next_timeout: float):
    """Run a blocking provider iterator in a thread so a hung provider cannot
    block the request forever."""
    q: queue.Queue = queue.Queue()
    stop = threading.Event()

    def worker() -> None:
        try:
            for item in gen:
                if stop.is_set():
                    break
                q.put(("item", item))
            q.put(("end", None))
        except Exception as exc:  # noqa: BLE001 - forwarded to the consumer
            q.put(("error", exc))
        finally:
            close = getattr(gen, "close", None)
            if close:
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass

    threading.Thread(target=worker, daemon=True).start()
    first = True
    try:
        while True:
            try:
                kind, value = q.get(timeout=first_timeout if first else next_timeout)
            except queue.Empty:
                raise TimeoutError("provider produced no data in time") from None
            first = False
            if kind == "item":
                yield value
            elif kind == "end":
                return
            else:
                raise value
    finally:
        stop.set()


class ModelRouter:
    def __init__(self, targets: list[Target], groq_api_key: str, gemini_api_key: str,
                 request_timeout: float = 20.0, first_token_timeout: float = 10.0,
                 token_timeout: float = 30.0, retry_wait_max: float = 6.0):
        self.groq_api_key = groq_api_key
        self.gemini_api_key = gemini_api_key
        self.targets = [
            t for t in targets
            if (t.provider == "groq" and groq_api_key) or (t.provider == "gemini" and gemini_api_key)
        ]
        self.request_timeout = request_timeout
        self.first_token_timeout = first_token_timeout
        self.token_timeout = token_timeout
        self.retry_wait_max = retry_wait_max
        self._cooldown_until: dict[Target, float] = {}
        self._lock = threading.Lock()
        self._groq = None
        self._gemini = None
        self._client_lock = threading.Lock()

    # ---- state -----------------------------------------------------------
    @property
    def configured(self) -> bool:
        return bool(self.targets)

    def _ordered(self) -> list[Target]:
        now = time.time()
        with self._lock:
            ready = [t for t in self.targets if self._cooldown_until.get(t, 0) <= now]
            cooling = sorted(
                (t for t in self.targets if self._cooldown_until.get(t, 0) > now),
                key=lambda t: self._cooldown_until[t],
            )
        # Cooling targets stay as a last resort: a stale cooldown must never
        # turn into "no answer at all".
        return ready + cooling

    def _mark_failed(self, target: Target, seconds: float) -> None:
        with self._lock:
            self._cooldown_until[target] = time.time() + seconds

    def _mark_ok(self, target: Target) -> None:
        with self._lock:
            self._cooldown_until.pop(target, None)

    def status(self) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            return [
                {"target": t.label(), "cooling_for_s": max(0, round(self._cooldown_until.get(t, 0) - now))}
                for t in self.targets
            ]

    # ---- provider clients ------------------------------------------------
    def _groq_client(self):
        with self._client_lock:
            if self._groq is None:
                from groq import Groq
                self._groq = Groq(api_key=self.groq_api_key, timeout=self.request_timeout, max_retries=0)
            return self._groq

    def _gemini_client(self):
        with self._client_lock:
            if self._gemini is None:
                from google import genai
                from google.genai import types
                self._gemini = genai.Client(
                    api_key=self.gemini_api_key,
                    http_options=types.HttpOptions(
                        api_version="v1beta", timeout=int(self.request_timeout * 1000)
                    ),
                )
            return self._gemini

    # ---- provider streams ------------------------------------------------
    def _open(self, target: Target, system: str, messages: list[dict[str, str]],
              max_tokens: int, temperature: float) -> Iterator[Any]:
        if target.provider == "groq":
            return self._stream_groq(target.model, system, messages, max_tokens, temperature)
        return self._stream_gemini(target.model, system, messages, max_tokens, temperature)

    @staticmethod
    def _groq_kwarg_variants(model: str, base: dict[str, Any], temperature: float) -> list[dict[str, Any]]:
        """Most specific parameters first. A 400 on one variant (a parameter the model does not
        accept) moves on to the next, so a parameter mismatch never takes a model out of service."""
        if model.startswith("qwen/"):
            # Instruct (non-thinking) mode: hidden reasoning would eat the token budget.
            sampling = {"temperature": 0.7, "top_p": 0.8}
            return [
                {**base, **sampling, "reasoning_effort": "none", "reasoning_format": "hidden"},
                {**base, **sampling, "reasoning_effort": "none"},
                {**base, **sampling},
            ]
        if model.startswith("openai/gpt-oss-"):
            sampling = {"temperature": temperature}
            return [
                {**base, **sampling, "reasoning_effort": "low", "include_reasoning": False},
                {**base, **sampling, "reasoning_effort": "low"},
                {**base, **sampling},
            ]
        return [{**base, "temperature": temperature}]

    def _stream_groq(self, model: str, system: str, messages, max_tokens: int, temperature: float):
        base = {
            "model": model,
            "messages": [{"role": "system", "content": system}, *messages],
            "max_completion_tokens": max_tokens,
            "stream": True,
        }
        variants = self._groq_kwarg_variants(model, base, temperature)
        stream = None
        for index, kwargs in enumerate(variants):
            try:
                stream = self._groq_client().chat.completions.create(**kwargs)
                break
            except Exception as exc:  # noqa: BLE001
                if getattr(exc, "status_code", None) == 400 and index < len(variants) - 1:
                    logger.warning("Groq rejected parameters for %s (%s); retrying with fewer", model, exc)
                    continue
                raise

        for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            text = choice.delta.content
            if text:
                yield text
            if getattr(choice, "finish_reason", None):
                yield _Finish(choice.finish_reason)

    def _stream_gemini(self, model: str, system: str, messages, max_tokens: int, temperature: float):
        from google.genai import types

        contents = [
            types.Content(
                role="model" if m["role"] == "assistant" else "user",
                parts=[types.Part.from_text(text=m["content"])],
            )
            for m in messages
        ]
        config = types.GenerateContentConfig(
            system_instruction=system, temperature=temperature, max_output_tokens=max_tokens
        )
        for chunk in self._gemini_client().models.generate_content_stream(
            model=model, contents=contents, config=config
        ):
            text = getattr(chunk, "text", None)
            if text:
                yield text
            candidates = getattr(chunk, "candidates", None) or []
            reason = getattr(candidates[0], "finish_reason", None) if candidates else None
            if reason is not None:
                yield _Finish(getattr(reason, "name", str(reason)))

    # ---- public API ------------------------------------------------------
    def stream(self, system: str, messages: list[dict[str, str]], max_tokens: int,
               temperature: float = 0.7) -> Iterator[dict[str, Any]]:
        """Yields {"provider": ...}, then {"token": ...}..., then {"finish": reason}."""
        if not self.targets:
            raise AllProvidersFailed("No chat provider is configured.")

        failures: list[str] = []
        for attempt in (1, 2):
            waits: list[float] = []
            for target in self._ordered():
                started = time.perf_counter()
                events = _iterate_with_timeouts(
                    self._open(target, system, messages, max_tokens, temperature),
                    self.first_token_timeout, self.token_timeout,
                )
                try:
                    first = next(events, None)
                    if first is None or isinstance(first, _Finish):
                        raise RuntimeError("empty response")
                except Exception as exc:  # noqa: BLE001 - any pre-token failure triggers fallback
                    cooldown, kind = classify_error(exc)
                    self._mark_failed(target, cooldown)
                    failures.append(f"{target.label()}={kind}({type(exc).__name__})")
                    if kind in {"rate_limited", "too_large"}:
                        waits.append(cooldown)
                    logger.warning("Fallback: %s failed before first token (%s, %s: %s); cooling %ss",
                                   target.label(), kind, type(exc).__name__, str(exc)[:200], int(cooldown))
                    continue

                self._mark_ok(target)
                logger.info("First token: %s ttft_ms=%s", target.label(),
                            round((time.perf_counter() - started) * 1000))
                yield {"provider": target.provider}
                yield {"token": first}

                finish = "stop"
                try:
                    for item in events:
                        if isinstance(item, _Finish):
                            finish = item.reason
                        elif item:
                            yield {"token": item}
                except Exception as exc:  # noqa: BLE001
                    cooldown, kind = classify_error(exc)
                    self._mark_failed(target, cooldown)
                    logger.error("Stream interrupted on %s (%s)", target.label(), kind)
                    raise StreamInterrupted(kind) from exc
                yield {"finish": finish}
                return

            # Everything was only rate limited, and a window opens within a few seconds
            # (per-minute limits): wait once and try again instead of showing an error.
            if attempt == 1 and waits and len(waits) == len(self.targets) and min(waits) <= self.retry_wait_max:
                logger.warning("All targets rate limited; retrying once in %.1fs", min(waits))
                time.sleep(min(waits))
                with self._lock:
                    self._cooldown_until.clear()
                continue
            break

        raise AllProvidersFailed("; ".join(failures) or "no targets available")
