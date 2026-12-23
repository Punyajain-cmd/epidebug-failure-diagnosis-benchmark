"""Single source of truth for input-size caps.

Request-side caps (enforced with HTTP 413 in web/app.py) and prompt-side caps
(applied when evidence is delimited into LLM prompts, epidebug/engine/
evidence_prompt.py) live here so the two layers cannot drift apart. Prompt
caps are always <= the matching request caps: anything accepted at the edge
is truncated, never silently dropped, on the way into a prompt.
"""

from __future__ import annotations

# --- request (HTTP) caps -------------------------------------------------
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_BYTES = 20 * 1024 * 1024
MAX_FILES_PER_REQUEST = 12
MAX_MESSAGE_CHARS = 4000          # chat turn
MAX_INFO_CHARS = 4000             # add-info, follow-up intervention/outcome
MAX_TITLE_CHARS = 200
MAX_DOMAIN_CHARS = 80
MAX_REASON_CHARS = 500            # hypothesis rejection reason
MAX_CAPTION_CHARS = 500
MAX_BUNDLE_FIELD_CHARS = 20000    # each free-text field of a bundle
MAX_SESSION_MESSAGES = 60
MAX_PDF_PAGES = 200

# --- prompt caps (evidence delimiting) ----------------------------------
PROMPT_TITLE_CHARS = MAX_TITLE_CHARS
PROMPT_DOMAIN_CHARS = MAX_DOMAIN_CHARS
PROMPT_FIELD_CHARS = 2000
PROMPT_LIST_ITEM_CHARS = 1000
PROMPT_LIST_TOTAL_CHARS = 3000
PROMPT_NOTE_CHARS = 1500
PROMPT_FOLLOWUP_CHARS = 1000
PROMPT_FILENAME_CHARS = 120
PROMPT_FILE_CHARS = 1500
PROMPT_CHAT_TURN_CHARS = MAX_MESSAGE_CHARS
PROMPT_EVIDENCE_TOTAL_CHARS = 8000
PROMPT_CHAT_DUMP_CHARS = 6000

# --- autonomous self-check (server-side, never client-overridable) -------
# Live API default is one revision round. The hard cap is two. Callers,
# request bodies, and EPIDEBUG_SELF_CORRECTION_ROUNDS cannot raise it.
MAX_SELF_CORRECTION_ROUNDS = 2
DEFAULT_SELF_CORRECTION_ROUNDS = 1
SELF_CORRECTION_WALL_CLOCK_S = 12.0
PROMPT_DRAFT_CHARS = 1200
PROMPT_CRITIQUE_CHARS = 800
VERIFIER_MAX_TOKENS = 256
REVISER_MAX_TOKENS = 640
LLM_HTTP_TIMEOUT_S = 15.0

assert PROMPT_CHAT_TURN_CHARS <= MAX_MESSAGE_CHARS
assert PROMPT_FIELD_CHARS <= MAX_BUNDLE_FIELD_CHARS
assert DEFAULT_SELF_CORRECTION_ROUNDS <= MAX_SELF_CORRECTION_ROUNDS <= 2
assert PROMPT_DRAFT_CHARS <= PROMPT_EVIDENCE_TOTAL_CHARS
assert PROMPT_CRITIQUE_CHARS <= PROMPT_DRAFT_CHARS
assert VERIFIER_MAX_TOKENS <= 400
assert REVISER_MAX_TOKENS <= 800


def clamp_self_correction_rounds(value: int | None = None) -> int:
    """Return a round count in ``[0, MAX_SELF_CORRECTION_ROUNDS]``.

    ``None`` reads ``EPIDEBUG_SELF_CORRECTION_ROUNDS`` (default 1). Values
    above the hard cap are clamped down. This is the only knob; HTTP
    clients cannot raise it.
    """
    import os

    if value is None:
        raw = (os.environ.get("EPIDEBUG_SELF_CORRECTION_ROUNDS") or "").strip()
        if not raw:
            value = DEFAULT_SELF_CORRECTION_ROUNDS
        else:
            try:
                value = int(raw)
            except ValueError:
                value = DEFAULT_SELF_CORRECTION_ROUNDS
    try:
        rounds = int(value)
    except (TypeError, ValueError):
        rounds = DEFAULT_SELF_CORRECTION_ROUNDS
    if rounds < 0:
        return 0
    if rounds > MAX_SELF_CORRECTION_ROUNDS:
        return MAX_SELF_CORRECTION_ROUNDS
    return rounds
