"""Per-request LLM spend hook for internal self-check calls (H1).

The web layer pushes a hook that charges the per-IP window and the daily
circuit breaker. The engine calls :func:`llm_call_allowed` immediately
before every verifier or reviser completion. With no hook (offline tests,
CLI) calls are allowed and make no network charge.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Callable

BudgetHook = Callable[[], bool]

_hook: ContextVar[BudgetHook | None] = ContextVar("epidebug_llm_budget", default=None)


def push_budget(hook: BudgetHook) -> Token:
    return _hook.set(hook)


def reset_budget(token: Token) -> None:
    _hook.reset(token)


def llm_call_allowed() -> bool:
    """Return False when this completion must not be sent.

    A missing hook means there is no HTTP budget (offline / unit tests).
    """
    hook = _hook.get()
    if hook is None:
        return True
    return bool(hook())
