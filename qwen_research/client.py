"""Bounded OpenAI-compatible HTTP client for the contest Qwen endpoint only."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .contracts import ContractError, finite_number, json_text
from .journal import Redactor


class LLMError(RuntimeError):
    pass


class LLMBudgetExceeded(LLMError):
    pass


class APIError(LLMError):
    def __init__(self, status: Optional[int], retry_after: float = 0, *, budget_exceeded: bool = False):
        # Never include the response body, URL or authorization header in exceptions.
        self.status = status
        self.retry_after = retry_after
        self.budget_exceeded = budget_exceeded
        self.code = "daily_budget_exceeded" if budget_exceeded else "http_error" if status else "connection_error"
        super().__init__("Qwen daily budget exceeded; reset at 03:00 MSK" if budget_exceeded
                         else f"Qwen HTTP error {status}" if status else "Qwen connection failed")

    @property
    def retryable(self) -> bool:
        return not self.budget_exceeded and (self.status is None or self.status == 429
                                             or self.status in {500, 502, 503, 504})


@dataclass(frozen=True)
class QwenConfig:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    timeout_s: float = 90
    max_requests: int = 24
    max_attempts: int = 3
    max_output_tokens: int = 8192
    max_prompt_chars: int = 18000
    temperature: float = 0.6
    top_p: float = 0.95

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None, **overrides) -> "QwenConfig":
        env = os.environ if env is None else env
        required = ("OPENAI_API_KEY", "OPENAI_BASE_URL")
        if any(not env.get(name, "").strip() for name in required):
            raise ContractError("Set OPENAI_API_KEY and OPENAI_BASE_URL")
        model = env.get("OPENAI_MODEL", "").strip() or "qwen/qwen3.8-27b"
        return cls(api_key=env[required[0]], base_url=env[required[1]], model=model, **overrides)

    def __post_init__(self) -> None:
        if not self.api_key.strip() or "\n" in self.api_key or "\r" in self.api_key:
            raise ContractError("api_key must be non-empty and single-line")
        try:
            parsed = urlsplit(self.base_url)
        except ValueError:
            raise ContractError("base_url is not a valid API root") from None
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username
                or parsed.password or parsed.query or parsed.fragment):
            raise ContractError("base_url must be the supplied API root without credentials or query")
        if parsed.path.rstrip("/").endswith("/chat/completions"):
            raise ContractError("base_url must be the API root, not /chat/completions")
        if self.model.rsplit("/", 1)[-1].lower() != "qwen3.8-27b":
            raise ContractError("Only the contest model Qwen3.8-27B is allowed")
        for name in ("max_requests", "max_attempts", "max_output_tokens", "max_prompt_chars"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ContractError(f"{name} must be a positive integer")
        if self.max_prompt_chars < 4000:
            raise ContractError("max_prompt_chars must be at least 4000")
        if finite_number(self.timeout_s, "timeout_s") <= 0:
            raise ContractError("timeout_s must be positive")
        if not 0 < finite_number(self.temperature, "temperature") <= 2:
            raise ContractError("temperature must be in (0, 2]")
        if not 0 < finite_number(self.top_p, "top_p") <= 1:
            raise ContractError("top_p must be in (0, 1]")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise APIError(code)


def http_transport(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout_s: float) -> Dict[str, Any]:
    request = Request(url, data=json_text(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with build_opener(NoRedirect()).open(request, timeout=timeout_s) as response:
            raw = response.read(2_000_001)
            if len(raw) > 2_000_000:
                raise LLMError("Qwen response exceeds size limit")
            value = json.loads(raw.decode("utf-8"))
            if not isinstance(value, dict):
                raise LLMError("Qwen response must be an object")
            return value
    except HTTPError as exc:
        try:
            retry_after = min(60.0, max(0.0, float(exc.headers.get("Retry-After", "0"))))
        except (ValueError, TypeError):
            retry_after = 0.0
        try:
            # Inspect only a bounded marker; never propagate the response body.
            body = exc.read(65536).decode("utf-8", errors="replace").casefold()
            exhausted = "budget has been exceeded" in body
        finally:
            exc.close()
        raise APIError(exc.code, retry_after, budget_exceeded=exhausted) from None
    except (URLError, TimeoutError, OSError):
        raise APIError(None) from None
    except (UnicodeError, ValueError):
        raise LLMError("Qwen returned invalid HTTP JSON") from None


def requests_transport(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout_s: float) -> Dict[str, Any]:
    """Primary transport using requests from the organizers' requirements list."""
    try:
        import requests
    except ImportError:
        raise LLMError("Install the provided requests dependency in the local environment") from None
    try:
        with requests.post(url, data=json_text(payload).encode("utf-8"), headers=headers,
                           timeout=(min(10., timeout_s), timeout_s), allow_redirects=False,
                           stream=True) as response:
            limit = 2_000_000 if 200 <= response.status_code < 300 else 65536
            raw = bytearray()
            for chunk in response.iter_content(8192):
                raw.extend(chunk)
                if len(raw) > limit:
                    if 200 <= response.status_code < 300:
                        raise LLMError("Qwen response exceeds size limit")
                    break
            if not 200 <= response.status_code < 300:
                body = bytes(raw[:65536]).decode("utf-8", errors="replace").casefold()
                try:
                    retry_after = min(60., max(0., float(response.headers.get("Retry-After", "0"))))
                except (ValueError, TypeError):
                    retry_after = 0.
                raise APIError(response.status_code, retry_after,
                               budget_exceeded="budget has been exceeded" in body)
            value = json.loads(bytes(raw).decode("utf-8"))
            if not isinstance(value, dict):
                raise LLMError("Qwen response must be an object")
            return value
    except requests.RequestException:
        raise APIError(None) from None
    except (UnicodeError, ValueError):
        raise LLMError("Qwen returned invalid HTTP JSON") from None


class QwenClient:
    def __init__(self, config: QwenConfig, *, transport: Callable = requests_transport,
                 clock: Callable = time.monotonic, sleep: Callable = time.sleep):
        self.config = config
        self.transport = transport
        self.clock = clock
        self.sleep = sleep
        self.requests_used = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.usage_responses = 0
        self.reported_cost = 0.0
        self.cost_reports = 0
        self.redactor = Redactor([config.api_key])

    def _absorb_usage(self, value: Dict[str, Any]) -> None:
        """Count reported usage even when the answer is subsequently rejected."""
        usage = value.get("usage")
        if isinstance(usage, dict):
            self.usage_responses += 1
            for key, attribute in (("prompt_tokens", "prompt_tokens"),
                                   ("completion_tokens", "completion_tokens")):
                count = usage.get(key, 0)
                if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                    setattr(self, attribute, getattr(self, attribute) + count)
            cost = usage.get("cost")
            if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                import math
                if math.isfinite(cost) and cost >= 0:
                    self.reported_cost += cost
                    self.cost_reports += 1

    def complete(self, messages: Sequence[Mapping[str, str]], *, deadline: float) -> str:
        if sum(len(m["content"]) for m in messages) > self.config.max_prompt_chars:
            raise LLMBudgetExceeded("Prompt character budget exceeded")
        payload = {"model": self.config.model, "messages": list(messages), "stream": False,
                   "max_tokens": self.config.max_output_tokens,
                   "temperature": self.config.temperature, "top_p": self.config.top_p}
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        length_escalated = False
        for attempt in range(self.config.max_attempts):
            remaining = deadline - self.clock()
            if remaining <= 0 or self.requests_used >= self.config.max_requests:
                raise LLMBudgetExceeded("Qwen request or time budget exhausted")
            self.requests_used += 1
            try:
                value = self.transport(url, {"Content-Type": "application/json",
                                            "Authorization": "Bearer " + self.config.api_key},
                                       payload, min(self.config.timeout_s, remaining))
            except APIError as exc:
                if not exc.retryable or attempt + 1 >= self.config.max_attempts:
                    raise
                delay = max(exc.retry_after, min(2.0 ** attempt, 8.0))
                if self.requests_used >= self.config.max_requests or self.clock() + delay >= deadline:
                    raise LLMBudgetExceeded("No budget left for retry") from None
                self.sleep(delay)
                continue
            self._absorb_usage(value)
            if self.clock() >= deadline:
                raise LLMBudgetExceeded("Qwen answer arrived after research deadline")
            try:
                choice = value["choices"][0]
                if choice.get("finish_reason") == "length":
                    # A truncated answer used to end the whole research loop
                    # with a fatal error. One bounded escalation (doubled
                    # max_tokens, at most 16384) keeps the search alive on
                    # long-reasoning responses; a second truncation stays fatal.
                    if (not length_escalated and payload["max_tokens"] < 16384
                            and self.requests_used < self.config.max_requests
                            and deadline - self.clock() > 0):
                        length_escalated = True
                        payload = dict(payload, max_tokens=min(16384, payload["max_tokens"] * 2))
                        self.requests_used += 1
                        value = self.transport(
                            url, {"Content-Type": "application/json",
                                  "Authorization": "Bearer " + self.config.api_key},
                            payload, min(self.config.timeout_s, deadline - self.clock()))
                        self._absorb_usage(value)
                        choice = value["choices"][0]
                    if choice.get("finish_reason") == "length":
                        raise LLMError("Qwen answer was truncated")
                content = choice["message"]["content"]
                if isinstance(content, list):
                    content = "".join(part.get("text", "") for part in content
                                      if isinstance(part, dict) and part.get("type") == "text")
                if not isinstance(content, str) or not content.strip():
                    raise LLMError("Qwen returned no final text")
                return self.redactor.clean(content)
            except (KeyError, IndexError, TypeError, AttributeError):
                raise LLMError("Malformed Qwen completion envelope") from None
        raise LLMError("Qwen attempts exhausted")

    def usage(self) -> Dict[str, Any]:
        return {"requests": self.requests_used, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "usage_responses": self.usage_responses,
                "provider_reported_cost": self.reported_cost if self.cost_reports else None,
                "cost_reports": self.cost_reports, "cost_currency": "unspecified_by_proxy"}
