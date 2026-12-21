"""Nemotron Cascade 3 chat-template & thinking dialect helpers.

Nemotron Cascade 3's official chat_template.jinja uses:
  - <|im_start|>role\\n...<|im_end|>\\n framing
  - <think>\\n...\\n</think> reasoning blocks (controlled by `enable_thinking`, default True;
    plus `truncate_history_thinking`, default True)
  - <tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>
    tool calls — already identical to Strata's native OutputParser format!
"""
from __future__ import annotations

_DEFAULT_ON = True
_OFF_WORDS = frozenset({"none", "off", "no_think", "disabled", "false", "0", "no", "minimal"})


def set_default(word) -> None:
    global _DEFAULT_ON
    _DEFAULT_ON = str(word or "on").strip().lower() not in _OFF_WORDS


def default_on() -> bool:
    return _DEFAULT_ON


def wants_thinking(kwargs: dict | None) -> bool:
    kwargs = kwargs or {}
    en = kwargs.get("enable_thinking")
    if isinstance(en, bool):
        return en
    if en is not None:
        return str(en).strip().lower() not in _OFF_WORDS
    for key in ("reasoning_effort", "thinking_mode"):
        val = kwargs.get(key)
        if val is None or val == "":
            continue
        if val is False or val == 0:
            return False
        if val is True:
            return True
        return str(val).strip().lower() not in _OFF_WORDS
    return _DEFAULT_ON


def template_kwargs(kwargs: dict | None) -> dict:
    """Normalize serve render kwargs to what Nemotron Cascade 3's chat_template.jinja expects."""
    out = dict(kwargs or {})
    out["enable_thinking"] = wants_thinking(out)
    out.setdefault("truncate_history_thinking", True)
    out.pop("reasoning_effort", None)
    out.pop("thinking_mode", None)
    return out
