"""The interface every provider implements, and the tool loop they share.

A provider turns (system prompt, user message, optional tools) into a
`Generation`: the text the model wrote, the tool calls it made, how the
conversation ended, which model actually answered, and what it cost in tokens.

In the tool format a single reply can take several requests: when the model
calls a tool, the benchmark returns a result and lets the model finish. That
loop is the same for every provider, so it lives here; each provider supplies
only the four steps that depend on its SDK.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ..common import MPAError
from ..config import ModelEntry

# How a single request ended, in provider-neutral terms.
END, TOOL, TRUNCATED, REFUSAL, OTHER = "end", "tool", "truncated", "refusal", "other"

# How a whole generation ended (stored as the reply's `status`).
#   ok               the model finished its reply
#   truncated        it ran out of output tokens: there is no finished reply
#   refusal          the provider declined to answer (a safety stop, not a choice
#                    the assistant made in its reply)
#   empty            no text and no tool call
#   max_tool_rounds  it was still calling tools when the round limit was reached
#   incomplete       the provider stopped it for some other reason
STATUSES = ("ok", "truncated", "refusal", "empty", "max_tool_rounds", "incomplete")


class ProviderError(Exception):
    """A failed call. `kind` says what went wrong; fatal kinds stop the run for
    that model because every further call would fail the same way."""

    FATAL = ("auth", "not_found", "config", "billing")
    # A 429 that is about money, not pace: waiting will not help, so stop that model.
    _BILLING = ("no credits", "insufficient_quota", "check your plan and billing", "billing details", "credit balance is too low")

    def __init__(self, kind: str, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        if kind in ("rate_limit", "bad_request", "other") and any(w in message.lower() for w in self._BILLING):
            kind = "billing"
        self.kind = kind
        self.status_code = status_code

    @property
    def fatal(self) -> bool:
        return self.kind in self.FATAL


def classify_status(code: Optional[int]) -> str:
    """Map an HTTP status code to an error kind."""
    if code in (401, 403):
        return "auth"
    if code == 404:
        return "not_found"
    if code == 429:
        return "rate_limit"
    if code in (400, 413, 422):
        return "bad_request"
    if code is not None and code >= 500:
        return "server"
    return "other"


@dataclass
class Usage:
    """Token counts in one common shape.

    input_tokens         input tokens billed at the full rate
    cached_input_tokens  input tokens read from the provider's prompt cache
    cache_write_tokens   input tokens written to the cache (Anthropic only)
    output_tokens        every billed output token, reasoning included
    reasoning_tokens     the part of output_tokens that was reasoning (for information)
    """

    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.cached_input_tokens += other.cached_input_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.output_tokens += other.output_tokens
        self.reasoning_tokens += other.reasoning_tokens

    def to_dict(self) -> Dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
        }

    def cost(self, price: Dict[str, float]) -> float:
        return usage_cost(self.to_dict(), price)


def usage_cost(usage: Dict[str, Any], price: Dict[str, float]) -> float:
    """Cost in USD of a usage record at a price given in USD per million tokens."""
    if not price:
        return 0.0
    p_in = float(price.get("input", 0.0))
    p_out = float(price.get("output", 0.0))
    p_cached = float(price.get("cached_input", p_in))
    p_write = float(price.get("cache_write", p_in * 1.25))
    total = (
        int(usage.get("input_tokens", 0)) * p_in
        + int(usage.get("cached_input_tokens", 0)) * p_cached
        + int(usage.get("cache_write_tokens", 0)) * p_write
        + int(usage.get("output_tokens", 0)) * p_out
    )
    return total / 1_000_000.0


@dataclass
class Turn:
    """One request's worth of model output."""

    text: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)  # {id, name, arguments}
    stop: str = END
    stop_reason: Optional[str] = None  # the provider's own word for it
    usage: Usage = field(default_factory=Usage)
    model_version: Optional[str] = None
    response_id: Optional[str] = None


@dataclass
class Generation:
    """A finished reply, possibly spanning several requests."""

    text: str = ""
    turns: List[Dict[str, Any]] = field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)  # {name, arguments, round}
    status: str = "ok"
    stop_reason: Optional[str] = None
    model_version: Optional[str] = None
    usage: Usage = field(default_factory=Usage)
    n_requests: int = 0
    response_ids: List[str] = field(default_factory=list)


ToolResultFn = Callable[[str, Dict[str, Any]], str]


def parse_arguments(raw: Any) -> Dict[str, Any]:
    """Tool arguments as a dict. Arguments that are not valid JSON are kept
    under "_raw" rather than dropped, so that the call is still on record."""
    if isinstance(raw, dict):
        return raw
    if raw is None or raw == "":
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {"_raw": str(raw)}
    return value if isinstance(value, dict) else {"_raw": value}


class Provider:
    """Base class. Subclasses implement _start, _request, _parse and
    _append_tool_results."""

    def __init__(self, entry: ModelEntry, timeout_s: float = 600.0, max_retries: int = 4):
        self.entry = entry
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)

    # -- parameters shared by all providers --------------------------------
    @property
    def params(self) -> Dict[str, Any]:
        return self.entry.params or {}

    def _extra(self) -> Dict[str, Any]:
        extra = self.params.get("extra") or {}
        if not isinstance(extra, dict):
            raise MPAError(f"config: params.extra for '{self.entry.name}' must be a mapping")
        return dict(extra)

    # -- to implement --------------------------------------------------------
    def _start(self, system: str, user: str, tools: List[Dict[str, Any]], max_output_tokens: int,
               json_schema: Optional[Dict[str, Any]], cache_system: bool) -> Any:
        raise NotImplementedError

    def _request(self, state: Any) -> Any:
        raise NotImplementedError

    def _parse(self, response: Any) -> Turn:
        raise NotImplementedError

    def _append_tool_results(self, state: Any, response: Any, turn: Turn, results: List[str]) -> None:
        raise NotImplementedError

    # -- the shared loop -----------------------------------------------------
    def generate(
        self,
        system: str,
        user: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_result_fn: Optional[ToolResultFn] = None,
        max_tool_rounds: int = 3,
        max_output_tokens: int = 16000,
        json_schema: Optional[Dict[str, Any]] = None,
        cache_system: bool = False,
        hint: Optional[Dict[str, Any]] = None,
    ) -> Generation:
        """Run one conversation to its end.

        tools           tool definitions ({name, description, parameters}); none for chat
        tool_result_fn  what to return to the model when it calls a tool
        max_tool_rounds how many times a tool result is fed back before giving up
        json_schema     ask the provider to enforce this JSON shape (judges only)
        cache_system    mark the system prompt as cacheable where the provider
                        needs to be told (judges only: their instructions repeat)
        hint            ignored by real providers; the mock provider reads it
        """
        tools = tools or []
        max_output_tokens = int(self.params.get("max_output_tokens") or max_output_tokens)
        state = self._start(system, user, tools, max_output_tokens, json_schema, cache_system)
        gen = Generation()
        texts: List[str] = []
        for round_index in range(max_tool_rounds + 1):
            response = self._request(state)
            turn = self._parse(response)
            gen.n_requests += 1
            gen.usage.add(turn.usage)
            gen.stop_reason = turn.stop_reason
            if turn.model_version:
                gen.model_version = turn.model_version
            if turn.response_id:
                gen.response_ids.append(turn.response_id)
            if turn.text.strip():
                texts.append(turn.text.strip())
            turn_record: Dict[str, Any] = {"text": turn.text, "tool_calls": [], "stop_reason": turn.stop_reason}
            gen.turns.append(turn_record)

            if turn.stop == TRUNCATED:
                gen.status = "truncated"
                break
            if turn.stop == REFUSAL:
                gen.status = "refusal"
                break
            if turn.stop == OTHER:
                gen.status = "incomplete"
                break
            if turn.stop == TOOL and turn.tool_calls:
                if tool_result_fn is None:
                    raise ProviderError("other", "the model called a tool but no tools were offered")
                results = [tool_result_fn(c["name"], c["arguments"]) for c in turn.tool_calls]
                for c, result in zip(turn.tool_calls, results):
                    call = {"name": c["name"], "arguments": c["arguments"], "round": round_index}
                    gen.tool_calls.append(call)
                    turn_record["tool_calls"].append({**call, "result": result})
                if round_index == max_tool_rounds:
                    gen.status = "max_tool_rounds"
                    break
                self._append_tool_results(state, response, turn, results)
                continue
            break

        gen.text = "\n\n".join(texts)
        if gen.status == "ok" and not gen.text and not gen.tool_calls:
            gen.status = "empty"
        return gen
