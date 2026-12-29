"""Model providers.

Three kinds:

- ``MockProvider``: deterministic, offline, no key. Two profiles: ``good`` answers
  the way the case's reference answer does, ``degraded`` answers badly on purpose
  (drops words, ignores keywords). It is for testing the harness and for demos,
  not for measuring a real model.
- ``CallableProvider``: wrap any function ``prompt -> str``, which is how you plug
  in a local model, a fine-tune, or your own agent.
- ``OpenAICompatibleProvider``: any OpenAI-compatible ``/chat/completions``
  endpoint (OpenAI, Groq, Together, Ollama, vLLM, ...) using urllib. Reads the key
  from an environment variable you name; never hard-code it.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from .metrics import estimate_cost


class ProviderError(RuntimeError):
    pass


class Provider:
    """Base class: a named thing that turns a prompt into text."""

    kind = "base"

    def __init__(self, name: str, model: str = "", price_in_per_1k: float = 0.0, price_out_per_1k: float = 0.0):
        self.name = name
        self.model = model or name
        self.price_in_per_1k = price_in_per_1k
        self.price_out_per_1k = price_out_per_1k

    def complete(self, prompt: str, case=None) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "model": self.model,
            "price_in_per_1k": self.price_in_per_1k,
            "price_out_per_1k": self.price_out_per_1k,
        }

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name} model={self.model}>"


class MockProvider(Provider):
    """Deterministic offline provider for pipeline tests and demos.

    Profiles:
      - ``good``: returns the case's ``metadata.mock.good`` if present, otherwise the
        case's expected answer, otherwise a sentence built from the keywords.
      - ``degraded``: returns ``metadata.mock.degraded`` if present, otherwise a
        cut-down version of the good answer that drops roughly half its words and
        never mentions the last keyword.
    """

    kind = "mock"

    def __init__(self, profile: str = "good", name: Optional[str] = None, delay_ms: float = 0.0):
        if profile not in ("good", "degraded"):
            raise ProviderError(f"unknown mock profile: {profile!r} (use 'good' or 'degraded')")
        super().__init__(name=name or f"mock-{profile}", model=f"mock-{profile}")
        self.profile = profile
        self.delay_ms = float(delay_ms)
        self.calls = 0

    def _good_answer(self, case) -> str:
        if case is None:
            return "mock answer"
        scripted = ((case.metadata or {}).get("mock") or {}).get("good")
        if scripted:
            return str(scripted)
        if case.expected:
            return case.expected
        if case.keywords:
            return "This answer covers " + ", ".join(case.keywords) + "."
        return "mock answer"

    def _degraded_answer(self, case) -> str:
        if case is None:
            return "answer"
        scripted = ((case.metadata or {}).get("mock") or {}).get("degraded")
        if scripted:
            return str(scripted)
        good = self._good_answer(case)
        words = good.split()
        kept = words[: max(3, len(words) // 2)]
        answer = " ".join(kept).rstrip(".,;:") + "."
        if case.keywords:
            last = case.keywords[-1]
            answer = re.sub(re.escape(last), "", answer, flags=re.IGNORECASE).strip()
        return answer

    def complete(self, prompt: str, case=None) -> str:
        self.calls += 1
        if self.delay_ms:
            time.sleep(self.delay_ms / 1000)
        return self._good_answer(case) if self.profile == "good" else self._degraded_answer(case)


class CallableProvider(Provider):
    """Wrap ``fn(prompt) -> str`` (or ``fn(prompt, case) -> str``)."""

    kind = "callable"

    def __init__(self, fn: Callable[..., str], name: str = "callable", model: str = "", **pricing):
        super().__init__(name=name, model=model or name, **pricing)
        self._fn = fn
        self._takes_case = _accepts_two_positional(fn)

    def complete(self, prompt: str, case=None) -> str:
        try:
            if self._takes_case:
                return str(self._fn(prompt, case))
            return str(self._fn(prompt))
        except Exception as exc:
            raise ProviderError(f"{self.name} failed: {type(exc).__name__}: {exc}") from exc


def _accepts_two_positional(fn: Callable) -> bool:
    code = getattr(fn, "__code__", None)
    return bool(code and code.co_argcount >= 2)


class OpenAICompatibleProvider(Provider):
    """Calls ``{base_url}/chat/completions`` with urllib. Key comes from an env var."""

    kind = "openai-compatible"

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        name: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        price_in_per_1k: float = 0.0,
        price_out_per_1k: float = 0.0,
        timeout: float = 60.0,
    ):
        super().__init__(
            name=name or f"{model}",
            model=model,
            price_in_per_1k=price_in_per_1k,
            price_out_per_1k=price_out_per_1k,
        )
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def _api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise ProviderError(f"{self.api_key_env} is not set; cannot call {self.model}")
        return key

    def complete(self, prompt: str, case=None) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key()}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise ProviderError(f"HTTP {exc.code} from {self.base_url}: {detail}")
        except urllib.error.URLError as exc:
            raise ProviderError(f"request to {self.base_url} failed: {exc.reason}")
        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ProviderError(f"unexpected response shape: {str(payload)[:300]}")


def build_provider(spec: str) -> Provider:
    """Build a provider from a CLI spec.

    ``mock:good``, ``mock:degraded``, ``mock:good@120`` (120ms simulated latency),
    ``openai:gpt-4o-mini``, ``openai:llama-3.1-8b-instant@https://api.groq.com/openai/v1``.
    """
    if not spec:
        raise ProviderError("empty provider spec")
    kind, _, rest = spec.partition(":")
    kind = kind.lower()

    if kind == "mock":
        profile, _, delay = rest.partition("@")
        return MockProvider(profile=profile or "good", delay_ms=float(delay) if delay else 0.0)

    if kind == "openai":
        model, _, base_url = rest.partition("@")
        if not model:
            raise ProviderError("openai provider needs a model, e.g. openai:gpt-4o-mini")
        return OpenAICompatibleProvider(model=model, base_url=base_url or "https://api.openai.com/v1")

    raise ProviderError(f"unknown provider kind: {kind!r} (use mock or openai)")
