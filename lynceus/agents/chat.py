"""Chat calls that tolerate the output of open-weight models.

A local model served by llama.cpp usually returns well-formed tool calls, but not always.
An answer can carry reasoning text, wrap its JSON in a code fence, write a tool call as text
instead of returning it as a structured call, or send arguments that are not valid JSON.
complete() turns every reply into the same shape, clean text plus a list of ToolCall, so the
agent loops can answer each problem instead of failing on it.

repair=False (the no_repair ablation) switches the repairs off: arguments must then be a
strict JSON object, and complete() counts a tool call written as text in Reply.text_calls
instead of parsing it, so the agent loop can record it as a failure. Each ToolCall says
whether the layer had to repair it.
"""
from __future__ import annotations

import ast
import json
import re
import time
from dataclasses import dataclass

ELIDED = "[earlier tool result removed to fit the context window]"
_CLIP = "\n[{n} more characters cut; ask for a narrower window or fewer fields]"
_RESERVED_TOKENS = 8192   # room left in the context window for the model's answer
_CHARS_PER_TOKEN = 2.5    # conservative for JSON-heavy text with timestamps and IDs


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict | None
    error: str | None = None
    repaired: bool = False  # accepted only after the chat layer fixed the call


@dataclass
class Reply:
    content: str
    tool_calls: list[ToolCall]
    text_calls: int = 0  # tool calls written as text that were not parsed (repair off)
    truncated: bool = False  # the reply stopped at the answer limit (finish_reason "length")


_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"^```[\w-]*[ \t]*\n?(.*?)\n?```$", re.S)
_TOOL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|\Z)", re.S)
_FUNC = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*(?:</function>|\Z)", re.S)
_PARAM = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)


def strip_reasoning(text: str | None) -> str:
    """Remove <think> blocks, a reasoning tail whose opening tag the template consumed, and
    an unfinished reasoning block."""
    if not text:
        return ""
    text = _THINK.sub("", text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    return text.strip()


def unfence(text: str) -> str:
    m = _FENCE.match(text.strip())
    return m.group(1).strip() if m else text.strip()


def strict_arguments(raw: str | dict | None) -> tuple[dict | None, str | None]:
    """Tool-call arguments that are already a JSON object, without any repair."""
    if raw is None or raw == "":
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    try:
        value = json.loads(str(raw))
    except (json.JSONDecodeError, RecursionError):
        return None, f"arguments were not valid JSON: {str(raw)[:200]}"
    if isinstance(value, dict):
        return value, None
    return None, f"arguments must be a JSON object, not {type(value).__name__}"


def parse_arguments(raw: str | dict | None) -> tuple[dict | None, str | None]:
    """Tool-call arguments as a dict, or (None, what was wrong with them)."""
    if raw is None or raw == "":
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    s = unfence(str(raw))
    for candidate in (s, re.sub(r",\s*([}\]])", r"\1", s)):
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, RecursionError):
            continue
        if isinstance(value, dict):
            return value, None
        return None, f"arguments must be a JSON object, not {type(value).__name__}"
    try:  # a Python-style dict with single quotes
        value = ast.literal_eval(s)
        if isinstance(value, dict):
            return value, None
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        pass
    return None, f"arguments were not valid JSON: {s[:200]}"


def _value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def parse_text_tool_calls(text: str, offered: bool = True) -> tuple[str, list[ToolCall]]:
    """Tool calls the model wrote as text, in either Qwen format: a JSON object inside
    <tool_call>, or <function=NAME> with <parameter=KEY> blocks. Returns the text without
    the calls, and the calls.

    offered says whether the request sent the tools through the API. The server then parses
    tool calls itself, so a call recovered from the text counts as repaired. When the tools are
    described in the prompt instead, text is the expected channel, and a call counts as
    repaired only when its arguments needed a fix."""
    calls: list[ToolCall] = []

    def from_block(block: str) -> ToolCall:
        cid = f"text-call-{len(calls) + 1}"
        m = _FUNC.search(block)
        if m:
            return ToolCall(cid, m.group(1), {k: _value(v) for k, v in _PARAM.findall(m.group(2))},
                            repaired=offered)
        obj, err = parse_arguments(block)
        if obj is not None and obj.get("name"):
            raw = obj.get("arguments", obj.get("parameters"))
            args, aerr = parse_arguments(raw)
            fixed = strict_arguments(block)[1] is not None or strict_arguments(raw)[1] is not None
            return ToolCall(cid, str(obj["name"]), args, aerr,
                            repaired=aerr is None and (offered or fixed))
        return ToolCall(cid, "", None, err or "the tool call names no tool")

    for block in _TOOL_BLOCK.findall(text):
        calls.append(from_block(block))
    rest = _TOOL_BLOCK.sub("", text)
    if not calls:
        for m in _FUNC.finditer(rest):
            calls.append(from_block(m.group(0)))
        rest = _FUNC.sub("", rest)
    return rest.strip(), calls


def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + _CLIP.format(n=len(text) - limit)


def _size(m: dict) -> int:
    n = len(m.get("content") or "")
    if m.get("tool_calls"):
        n += len(json.dumps(m["tool_calls"]))
    return n


def fit_messages(messages: list[dict], budget_chars: int) -> list[dict]:
    """Replace the oldest tool results with a short note until the conversation fits. The
    results of the latest round and every non-tool message stay as they are."""
    total = sum(_size(m) for m in messages)
    if total <= budget_chars:
        return messages
    last_assistant = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=-1)
    out = [dict(m) for m in messages]
    for i, m in enumerate(out[:last_assistant]):
        if total <= budget_chars:
            break
        if m["role"] == "tool" and m["content"] != ELIDED:
            total -= len(m["content"]) - len(ELIDED)
            out[i]["content"] = ELIDED
    return out


def _transient_errors() -> tuple:
    import openai
    return (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)


def _context_error() -> type:
    import openai
    return openai.BadRequestError


def complete(client, cfg, messages: list[dict], tools: list[dict] | None,
             retries: int = 3, backoff: float = 2.0, repair: bool = True,
             fresh: bool = False) -> Reply:
    """One chat completion with the role's sampling settings, normalized into a Reply.

    tools=None sends no tools field. With repair=False, arguments that are not a strict JSON
    object come back as errors and tool calls written as text are counted, not parsed.
    fresh=True asks llama-server to compute the whole prompt instead of reusing the cache of an
    earlier request: llama.cpp does not promise bit-identical logits across batch sizes, so a
    conversation that starts fresh repeats exactly whatever the server served before it."""
    budget = None
    if cfg.context_tokens:
        budget = int((cfg.context_tokens - _RESERVED_TOKENS) * _CHARS_PER_TOKEN)
        messages = fit_messages(messages, budget)
    kw: dict = {"model": cfg.model, "messages": messages}
    if tools:
        kw["tools"] = tools
    for name in ("temperature", "top_p", "presence_penalty", "seed", "max_tokens",
                 "reasoning_effort"):
        value = getattr(cfg, name, None)
        if value is not None:
            kw[name] = value
    if getattr(cfg, "extra_body", None) or fresh:
        kw["extra_body"] = {**(getattr(cfg, "extra_body", None) or {}),
                            **({"cache_prompt": False} if fresh else {})}
    transient, too_long = _transient_errors(), _context_error()
    shrunk = False
    attempt = 0
    while True:
        try:
            resp = client.chat.completions.create(**kw)
            break
        except transient:
            attempt += 1
            if attempt >= retries:
                raise
            time.sleep(backoff * attempt)
        except too_long as e:  # the server's tokenizer counted more than the estimate
            if shrunk or not budget or "context" not in str(e).lower():
                raise
            kw["messages"] = fit_messages(kw["messages"], budget // 2)
            shrunk = True
    msg = resp.choices[0].message
    content = strip_reasoning(getattr(msg, "content", None))
    calls = []
    for c in getattr(msg, "tool_calls", None) or []:
        args, err = strict_arguments(c.function.arguments)
        fixed = False
        if err and repair:
            args, err = parse_arguments(c.function.arguments)
            fixed = err is None
        calls.append(ToolCall(c.id or f"call-{len(calls) + 1}", c.function.name, args, err, fixed))
    text_calls = 0
    if not calls and ("<tool_call>" in content or "<function=" in content):
        if repair:
            content, calls = parse_text_tool_calls(content, offered=bool(tools))
        else:
            text_calls = max(len(_TOOL_BLOCK.findall(content)), len(_FUNC.findall(content)), 1)
    finish = getattr(resp.choices[0], "finish_reason", None)
    return Reply(content, calls, text_calls, truncated=finish == "length")
