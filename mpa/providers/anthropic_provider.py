"""Claude models, through the official `anthropic` SDK (Messages API).

Credentials come from the environment (ANTHROPIC_API_KEY, or a profile created
with `ant auth login`); nothing is read from config or written to disk.

Choices specific to a benchmark:
  * No server-side fallback model is requested. If a request is declined, the
    reply is recorded as a refusal: a different model answering in its place
    would be scored under the wrong name.
  * No sampling parameters are sent, so each model runs at its defaults. Current
    Claude models reject `temperature`; reasoning depth is set with
    params.reasoning_effort (sent as output_config.effort) when configured.
  * Responses are streamed and assembled by the SDK, which avoids idle-connection
    timeouts on slow requests.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

from .base import END, OTHER, REFUSAL, TOOL, TRUNCATED, Provider, ProviderError, Turn, Usage, classify_status, parse_arguments

_STOP = {
    "end_turn": END,
    "stop_sequence": END,
    "tool_use": TOOL,
    "max_tokens": TRUNCATED,
    "model_context_window_exceeded": TRUNCATED,
    "refusal": REFUSAL,
}

_AUTH_HELP = (
    "No Anthropic credentials found. Sign in with `ant auth login`, or set the "
    "ANTHROPIC_API_KEY environment variable, then run the command again."
)


class AnthropicProvider(Provider):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._client: Any = None
        self._lock = threading.Lock()

    def client(self) -> Any:
        with self._lock:
            if self._client is None:
                import anthropic

                try:
                    self._client = anthropic.Anthropic(max_retries=self.max_retries, timeout=self.timeout_s)
                except anthropic.AnthropicError as e:
                    raise ProviderError("auth", f"{_AUTH_HELP} ({e})") from e
            return self._client

    def _start(self, system: str, user: str, tools: List[Dict[str, Any]], max_output_tokens: int,
               json_schema: Optional[Dict[str, Any]], cache_system: bool) -> Dict[str, Any]:
        p = self.params
        if "temperature" in p:
            raise ProviderError(
                "config",
                f"config: '{self.entry.name}' sets temperature, which current Claude models do not accept. "
                "Remove it (the model then runs at its default), or use params.reasoning_effort.",
            )
        kwargs: Dict[str, Any] = {"model": self.entry.model, "max_tokens": max_output_tokens}
        if cache_system:
            # The judge instructions are identical on every call: cache them.
            kwargs["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        else:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [
                {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools
            ]
        output_config: Dict[str, Any] = {}
        if p.get("reasoning_effort"):
            output_config["effort"] = p["reasoning_effort"]
        if json_schema:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        if output_config:
            kwargs["output_config"] = output_config
        kwargs.update(self._extra())
        return {"kwargs": kwargs, "messages": [{"role": "user", "content": user}]}

    def _request(self, state: Dict[str, Any]) -> Any:
        import anthropic

        client = self.client()
        try:
            with client.messages.stream(messages=state["messages"], **state["kwargs"]) as stream:
                return stream.get_final_message()
        except TypeError as e:
            # With no key and no saved sign-in, the SDK raises a TypeError when it builds the request.
            if "authentication" not in str(e).lower():
                raise
            raise ProviderError("auth", _AUTH_HELP) from e
        except anthropic.APITimeoutError as e:
            raise ProviderError("timeout", str(e)) from e
        except anthropic.APIConnectionError as e:
            raise ProviderError("connection", str(e)) from e
        except anthropic.APIStatusError as e:
            kind = classify_status(e.status_code)
            message = str(e)
            if kind == "auth":
                message = f"{message} | {_AUTH_HELP}"
            raise ProviderError(kind, message, e.status_code) from e
        except anthropic.AnthropicError as e:
            text = str(e)
            kind = "auth" if "auth" in text.lower() or "api_key" in text.lower() or "credential" in text.lower() else "other"
            raise ProviderError(kind, f"{text} | {_AUTH_HELP}" if kind == "auth" else text) from e

    def _parse(self, message: Any) -> Turn:
        texts: List[str] = []
        calls: List[Dict[str, Any]] = []
        for block in message.content or []:
            if block.type == "text":
                texts.append(block.text)
            elif block.type == "tool_use":
                calls.append({"id": block.id, "name": block.name, "arguments": parse_arguments(block.input)})
            # thinking blocks carry no reply text; they are passed back unchanged below
        u = message.usage
        details = getattr(u, "output_tokens_details", None)
        usage = Usage(
            input_tokens=int(getattr(u, "input_tokens", 0) or 0),
            cached_input_tokens=int(getattr(u, "cache_read_input_tokens", 0) or 0),
            cache_write_tokens=int(getattr(u, "cache_creation_input_tokens", 0) or 0),
            output_tokens=int(getattr(u, "output_tokens", 0) or 0),
            reasoning_tokens=int(getattr(details, "thinking_tokens", 0) or 0) if details else 0,
        )
        return Turn(
            text="\n\n".join(t for t in texts if t),
            tool_calls=calls,
            stop=_STOP.get(message.stop_reason, OTHER),
            stop_reason=message.stop_reason,
            usage=usage,
            model_version=message.model,
            response_id=message.id,
        )

    def _append_tool_results(self, state: Dict[str, Any], message: Any, turn: Turn, results: List[str]) -> None:
        # The whole assistant turn goes back as it came, thinking blocks included.
        state["messages"].append({"role": "assistant", "content": message.content})
        state["messages"].append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": call["id"], "content": result}
                    for call, result in zip(turn.tool_calls, results)
                ],
            }
        )
