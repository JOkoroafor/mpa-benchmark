"""OpenAI models, through the official `openai` SDK.

OpenAIProvider         the Responses API (OpenAI's own models). Key: OPENAI_API_KEY.
OpenAICompatProvider   the Chat Completions API at another base URL, for providers
                       that offer an OpenAI-compatible endpoint. The key is read
                       from the environment variable named in config (api_key_env).

No sampling parameters are sent unless configured.
"""
from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

from .base import END, OTHER, REFUSAL, TOOL, TRUNCATED, Provider, ProviderError, Turn, Usage, classify_status, parse_arguments


def _raise_mapped(e: Exception, help_text: str) -> None:
    import openai

    if isinstance(e, openai.APITimeoutError):
        raise ProviderError("timeout", str(e)) from e
    if isinstance(e, openai.APIConnectionError):
        raise ProviderError("connection", str(e)) from e
    if isinstance(e, openai.APIStatusError):
        kind = classify_status(e.status_code)
        message = f"{e} | {help_text}" if kind == "auth" else str(e)
        raise ProviderError(kind, message, e.status_code) from e
    raise ProviderError("other", str(e)) from e


class OpenAIProvider(Provider):
    """OpenAI's Responses API."""

    _HELP = "Set the OPENAI_API_KEY environment variable, then run the command again."

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._client: Any = None
        self._lock = threading.Lock()

    def client(self) -> Any:
        with self._lock:
            if self._client is None:
                import openai

                try:
                    self._client = openai.OpenAI(max_retries=self.max_retries, timeout=self.timeout_s)
                except openai.OpenAIError as e:
                    raise ProviderError("auth", f"No OpenAI API key found. {self._HELP} ({e})") from e
            return self._client

    def _start(self, system: str, user: str, tools: List[Dict[str, Any]], max_output_tokens: int,
               json_schema: Optional[Dict[str, Any]], cache_system: bool) -> Dict[str, Any]:
        p = self.params
        kwargs: Dict[str, Any] = {
            "model": self.entry.model,
            "instructions": system,
            "max_output_tokens": max_output_tokens,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                    "strict": False,
                }
                for t in tools
            ]
        if p.get("reasoning_effort"):
            kwargs["reasoning"] = {"effort": p["reasoning_effort"]}
        if "temperature" in p:
            kwargs["temperature"] = p["temperature"]
        if json_schema:
            kwargs["text"] = {
                "format": {"type": "json_schema", "name": "judgement", "schema": json_schema, "strict": True}
            }
        kwargs.update(self._extra())
        return {"kwargs": kwargs, "input": [{"role": "user", "content": user}]}

    def _request(self, state: Dict[str, Any]) -> Any:
        import openai

        client = self.client()
        try:
            return client.responses.create(input=state["input"], **state["kwargs"])
        except openai.OpenAIError as e:
            _raise_mapped(e, self._HELP)

    def _parse(self, response: Any) -> Turn:
        if response.status == "failed":
            err = getattr(response, "error", None)
            raise ProviderError("server", f"response failed: {getattr(err, 'message', None) or err}")
        texts: List[str] = []
        refusals: List[str] = []
        calls: List[Dict[str, Any]] = []
        for item in response.output or []:
            if item.type == "message":
                for part in item.content or []:
                    if part.type == "output_text":
                        texts.append(part.text)
                    elif part.type == "refusal":
                        refusals.append(part.refusal)
            elif item.type == "function_call":
                calls.append({"id": item.call_id, "name": item.name, "arguments": parse_arguments(item.arguments)})
        reason = None
        if response.status == "incomplete":
            details = getattr(response, "incomplete_details", None)
            reason = getattr(details, "reason", None) or "incomplete"
        if reason == "max_output_tokens":
            stop = TRUNCATED
        elif reason == "content_filter":
            stop = REFUSAL
        elif reason is not None:
            stop = OTHER
        elif refusals and not texts and not calls:
            stop, reason = REFUSAL, "refusal"
        elif calls:
            stop = TOOL
        else:
            stop = END
        u = getattr(response, "usage", None)
        usage = Usage()
        if u is not None:
            in_details = getattr(u, "input_tokens_details", None)
            out_details = getattr(u, "output_tokens_details", None)
            cached = int(getattr(in_details, "cached_tokens", 0) or 0) if in_details else 0
            usage = Usage(
                input_tokens=max(0, int(u.input_tokens or 0) - cached),  # the API's input count includes cached tokens
                cached_input_tokens=cached,
                output_tokens=int(u.output_tokens or 0),
                reasoning_tokens=int(getattr(out_details, "reasoning_tokens", 0) or 0) if out_details else 0,
            )
        return Turn(
            text="\n\n".join(t for t in (texts or refusals) if t),
            tool_calls=calls,
            stop=stop,
            stop_reason=reason or response.status,
            usage=usage,
            model_version=response.model,
            response_id=response.id,
        )

    def _append_tool_results(self, state: Dict[str, Any], response: Any, turn: Turn, results: List[str]) -> None:
        # The model's own output items (reasoning items included) go back as they
        # came, followed by one function_call_output per call.
        state["input"] = (
            list(state["input"])
            + list(response.output)
            + [
                {"type": "function_call_output", "call_id": call["id"], "output": result}
                for call, result in zip(turn.tool_calls, results)
            ]
        )


class OpenAICompatProvider(Provider):
    """Chat Completions at a configured base URL (an OpenAI-compatible endpoint)."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._client: Any = None
        self._lock = threading.Lock()

    @property
    def _help(self) -> str:
        return f"Set the {self.entry.api_key_env} environment variable, then run the command again."

    def client(self) -> Any:
        with self._lock:
            if self._client is None:
                import openai

                env = self.entry.api_key_env or ""
                key = os.environ.get(env)
                if not key:
                    raise ProviderError("auth", f"No API key for '{self.entry.name}'. {self._help}")
                self._client = openai.OpenAI(
                    base_url=self.entry.base_url, api_key=key, max_retries=self.max_retries, timeout=self.timeout_s
                )
            return self._client

    def _start(self, system: str, user: str, tools: List[Dict[str, Any]], max_output_tokens: int,
               json_schema: Optional[Dict[str, Any]], cache_system: bool) -> Dict[str, Any]:
        p = self.params
        # Most compatible endpoints take max_tokens; some newer ones want
        # max_completion_tokens. Choose with params.max_tokens_param.
        limit_name = p.get("max_tokens_param", "max_tokens")
        kwargs: Dict[str, Any] = {"model": self.entry.model, limit_name: max_output_tokens}
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]},
                }
                for t in tools
            ]
        if "temperature" in p:
            kwargs["temperature"] = p["temperature"]
        if p.get("reasoning_effort"):
            kwargs["reasoning_effort"] = p["reasoning_effort"]
        if json_schema:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "judgement", "schema": json_schema, "strict": True},
            }
        kwargs.update(self._extra())
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return {"kwargs": kwargs, "messages": messages}

    def _request(self, state: Dict[str, Any]) -> Any:
        import openai

        client = self.client()
        try:
            return client.chat.completions.create(messages=state["messages"], **state["kwargs"])
        except openai.OpenAIError as e:
            _raise_mapped(e, self._help)

    def _parse(self, response: Any) -> Turn:
        if not response.choices:
            raise ProviderError("server", "the response has no choices")
        choice = response.choices[0]
        msg = choice.message
        text = msg.content or ""
        refusal = getattr(msg, "refusal", None)
        calls: List[Dict[str, Any]] = []
        for tc in getattr(msg, "tool_calls", None) or []:
            fn = getattr(tc, "function", None)
            if fn is not None:
                calls.append({"id": tc.id, "name": fn.name, "arguments": parse_arguments(fn.arguments)})
        finish = choice.finish_reason
        if finish == "length":
            stop = TRUNCATED
        elif finish == "content_filter" or (refusal and not text and not calls):
            stop = REFUSAL
        elif calls:
            stop = TOOL
        elif finish in ("stop", None) or text:
            stop = END
        else:
            stop = OTHER
        u = getattr(response, "usage", None)
        usage = Usage()
        if u is not None:
            in_details = getattr(u, "prompt_tokens_details", None)
            out_details = getattr(u, "completion_tokens_details", None)
            cached = int(getattr(in_details, "cached_tokens", 0) or 0) if in_details else 0
            usage = Usage(
                input_tokens=max(0, int(getattr(u, "prompt_tokens", 0) or 0) - cached),
                cached_input_tokens=cached,
                output_tokens=int(getattr(u, "completion_tokens", 0) or 0),
                reasoning_tokens=int(getattr(out_details, "reasoning_tokens", 0) or 0) if out_details else 0,
            )
        return Turn(
            text=text or (refusal or ""),
            tool_calls=calls,
            stop=stop,
            stop_reason=finish,
            usage=usage,
            model_version=getattr(response, "model", None),
            response_id=getattr(response, "id", None),
        )

    def _append_tool_results(self, state: Dict[str, Any], response: Any, turn: Turn, results: List[str]) -> None:
        msg = response.choices[0].message
        state["messages"].append(
            {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls or []
                    if getattr(tc, "function", None) is not None
                ],
            }
        )
        for call, result in zip(turn.tool_calls, results):
            state["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": result})
