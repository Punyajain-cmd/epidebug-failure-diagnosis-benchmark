"""Lightweight LLM client used by the diagnostic engine and chat loop.

Credentials are read only from the environment (or constructor args for tests).
Never hardcode secrets.

Env vars
--------
OPENAI_API_KEY         OpenAI (preferred when both keys exist)
ANTHROPIC_API_KEY      optional Anthropic
EPIDEBUG_MODEL         default ``gpt-4o-mini``; Anthropic-only default is
                       ``claude-3-5-haiku-latest``
EPIDEBUG_LLM_PROVIDER  optional ``openai`` or ``anthropic``
OPENAI_BASE_URL        optional OpenAI-compatible endpoint (vLLM, SGLang,
                       llama.cpp). https is allowed; http only on loopback.
                       A rejected URL disables the OpenAI route (fail closed).
EPIDEBUG_OPENAI_BASE_URL  same, used when OPENAI_BASE_URL is unset
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.parse
from typing import Any

from epidebug import limits


DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_ANTHROPIC_MODEL = "claude-3-5-haiku-latest"
# Not a credential. Local OpenAI-compatible servers often ignore the key.
LOCAL_PLACEHOLDER_KEY = "local-no-key"
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


_log = logging.getLogger("epidebug.llm")


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _base_url_allowed(url: str) -> bool:
    """Fail closed: https anywhere, http only on loopback, no secrets in the URL."""
    parsed = urllib.parse.urlparse((url or "").strip())
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        return False
    host = (parsed.hostname or "").lower()
    if not host or host in {"0.0.0.0", "169.254.169.254"}:
        return False
    if parsed.scheme == "http":
        return host in _LOOPBACK
    if parsed.scheme == "https":
        return True
    return False


def _resolve_base_url() -> tuple[str | None, bool]:
    raw = _env("OPENAI_BASE_URL") or _env("EPIDEBUG_OPENAI_BASE_URL")
    if not raw:
        return None, False
    if _base_url_allowed(raw):
        return raw.rstrip("/"), False
    _log.warning("OpenAI-compatible base URL rejected by host policy")
    return None, True


def _looks_like_openai_model(model: str) -> bool:
    low = model.lower()
    return (
        low.startswith("gpt-")
        or low.startswith("o1")
        or low.startswith("o3")
        or low.startswith("o4")
    )


def _looks_like_anthropic_model(model: str) -> bool:
    return model.lower().startswith("claude")


def _parse_json_object(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if not raw:
        return None
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group())
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


class EngineLLM:
    """Route completions through OpenAI or Anthropic when a key is present."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        anthropic_api_key: str | None = None,
        provider: str | None = None,
    ):
        self.openai_key = (api_key if api_key is not None else _env("OPENAI_API_KEY"))
        self.anthropic_key = (
            anthropic_api_key if anthropic_api_key is not None else _env("ANTHROPIC_API_KEY")
        )
        self.base_url, self.base_url_rejected = _resolve_base_url()
        self.local_endpoint = False
        if self.base_url and not self.base_url_rejected and not self.openai_key:
            host = (urllib.parse.urlparse(self.base_url).hostname or "").lower()
            if host in _LOOPBACK:
                self.openai_key = LOCAL_PLACEHOLDER_KEY
                self.local_endpoint = True
        self.provider = self._resolve_provider(provider)
        requested = (model or _env("EPIDEBUG_MODEL") or "").strip()
        self.model = requested or self._default_model()
        if self.provider == "anthropic" and requested and _looks_like_openai_model(requested):
            self.model = DEFAULT_ANTHROPIC_MODEL
        if self.provider == "openai" and requested and _looks_like_anthropic_model(requested):
            self.model = DEFAULT_OPENAI_MODEL

    def _resolve_provider(self, provider: str | None) -> str:
        pref = (provider or _env("EPIDEBUG_LLM_PROVIDER")).lower()
        if self.base_url_rejected:
            # Do not send a configured key to the default host after a rejected URL.
            if pref == "anthropic" and self.anthropic_key:
                return "anthropic"
            if not pref and not self.openai_key and self.anthropic_key:
                return "anthropic"
            return "none"
        if pref == "openai" and self.openai_key:
            return "openai"
        if pref == "anthropic" and self.anthropic_key:
            return "anthropic"
        if self.openai_key:
            return "openai"
        if self.anthropic_key:
            return "anthropic"
        return "none"

    def _default_model(self) -> str:
        if self.provider == "anthropic":
            return DEFAULT_ANTHROPIC_MODEL
        return DEFAULT_OPENAI_MODEL

    @property
    def api_key(self) -> str:
        """Active provider key (kept for older callers)."""
        if self.provider == "anthropic":
            return self.anthropic_key
        return self.openai_key

    @property
    def available(self) -> bool:
        # A configured key is not enough: a rejected base URL must not call out.
        return self.provider != "none"

    def complete_json(
        self,
        prompt: str,
        system: str,
        max_tokens: int | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any] | None:
        if not self.available:
            return None
        text = self.complete(
            system=system,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens or 1200,
            timeout=timeout,
        )
        return _parse_json_object(text or "")

    def complete_chat_json(
        self,
        messages: list[dict[str, str]],
        system: str,
    ) -> dict[str, Any] | None:
        if not self.available:
            return None
        text = self.complete(system=system, messages=messages)
        return _parse_json_object(text or "")

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, str]],
        max_tokens: int = 1200,
        temperature: float = 0.2,
        timeout: float | None = None,
    ) -> str | None:
        if not self.available:
            return None
        self._timeout = timeout if timeout is not None else limits.LLM_HTTP_TIMEOUT_S
        chat = _to_provider_messages(messages)
        if not chat:
            return None
        if self.provider == "anthropic":
            return self._complete_anthropic(
                system=system,
                messages=chat,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        return self._complete_openai(
            system=system,
            messages=chat,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def _complete_openai(
        self,
        *,
        system: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> str | None:
        try:
            from openai import OpenAI
        except ImportError:
            return None
        if not self.openai_key:
            return None
        try:
            kwargs: dict[str, Any] = {
                "api_key": self.openai_key,
                "timeout": getattr(self, "_timeout", limits.LLM_HTTP_TIMEOUT_S),
                "max_retries": 0,
            }
            if self.base_url:
                kwargs["base_url"] = self.base_url
            client = OpenAI(**kwargs)
            payload = []
            if system:
                payload.append({"role": "system", "content": system})
            payload.extend(messages)
            response = client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=payload,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            _log.warning("LLM completion failed: %s", type(exc).__name__)
            return None

    def _complete_anthropic(
        self,
        *,
        system: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> str | None:
        try:
            from anthropic import Anthropic
        except ImportError:
            return None
        if not self.anthropic_key:
            return None
        try:
            client = Anthropic(
                api_key=self.anthropic_key,
                timeout=getattr(self, "_timeout", limits.LLM_HTTP_TIMEOUT_S),
                max_retries=0,
            )
            response = client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system or "You are an epistemic debugging assistant.",
                messages=messages,
                temperature=temperature,
            )
            chunks = []
            for block in response.content or []:
                text = getattr(block, "text", None)
                if text:
                    chunks.append(text)
            return "".join(chunks)
        except Exception as exc:
            _log.warning("LLM completion failed: %s", type(exc).__name__)
            return None


def _strip_roles(text: str) -> str:
    """Untrusted text -> normalised, role markers removed, ``<``/``>`` escaped."""
    from epidebug.untrusted import clean

    return clean(text or "")


def _to_provider_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep user/assistant turns; fold system-tool notes into user content."""
    out: list[dict[str, str]] = []
    for item in messages:
        role = (item.get("role") or "user").strip()
        content = (item.get("content") or "").strip()
        if not content:
            continue
        if role in {"system-tool", "tool", "system"}:
            role = "user"
            content = "<engine_note>\n" + _strip_roles(content) + "\n</engine_note>"
        elif role == "user":
            content = _strip_roles(content)
        if role not in {"user", "assistant"}:
            role = "user"
        if out and out[-1]["role"] == role:
            out[-1]["content"] = out[-1]["content"] + "\n\n" + content
        else:
            out.append({"role": role, "content": content})
    if out and out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": "(continue)"})
    return out
