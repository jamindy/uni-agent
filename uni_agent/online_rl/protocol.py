"""Pluggable client session protocol for the online-RL OpenAI proxy.

A black-box agent talks to the proxy as an OpenAI-compatible endpoint. Control
fields (session id, trainable vs skip, episode end) are agent-specific and are
stripped before the request is forwarded to the inference backend.
"""

from __future__ import annotations

from typing import Any, Protocol

_TRUE_STRINGS = {"1", "true", "yes", "on"}

# Keys commonly used as session-control fields; always safe to strip.
_DEFAULT_EXTRA_KEYS = frozenset({"session_id", "session_done", "turn_type"})


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in _TRUE_STRINGS


class ClientProtocol(Protocol):
    """Parse session-control fields from an inbound chat-completions request."""

    extra_body_keys: frozenset[str]

    def parse_session_id(self, header_value: str | None, body: dict[str, Any]) -> str: ...

    def parse_turn_type(self, header_value: str | None, body: dict[str, Any]) -> str: ...

    def is_trainable(self, turn_type: str) -> bool: ...

    def is_session_done(self, header_value: str | None, body: dict[str, Any]) -> bool: ...

    def strip_non_standard_keys(self, body: dict[str, Any]) -> dict[str, Any]: ...


class DefaultClientProtocol:
    """All turns are trainable; session id defaults to ``\"default\"``."""

    extra_body_keys: frozenset[str] = _DEFAULT_EXTRA_KEYS

    def parse_session_id(self, header_value: str | None, body: dict[str, Any]) -> str:
        return header_value or body.get("session_id") or "default"

    def parse_turn_type(self, header_value: str | None, body: dict[str, Any]) -> str:
        raw = header_value or body.get("turn_type") or "main"
        return str(raw).strip().lower()

    def is_trainable(self, turn_type: str) -> bool:
        return True

    def is_session_done(self, header_value: str | None, body: dict[str, Any]) -> bool:
        if header_value and _truthy(header_value):
            return True
        return _truthy(body.get("session_done", ""))

    def strip_non_standard_keys(self, body: dict[str, Any]) -> dict[str, Any]:
        skip = self.extra_body_keys
        return {k: v for k, v in body.items() if k not in skip}
