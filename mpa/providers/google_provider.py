"""Gemini models, through the official `google-genai` SDK.

The key comes from GEMINI_API_KEY (or GOOGLE_API_KEY). This uses
`client.models.generate_content`, which Google documents as fully supported; the
newer Interactions API would also work and can replace it here without touching
the rest of the benchmark.

The SDK's automatic function calling is switched off: the benchmark returns the
tool result itself, so that every provider's model sees the same thing.
"""
from __future__ import annotations

import json
import threading
from typing import Any, Dict, List, Optional

from .base import END, OTHER, REFUSAL, TOOL, TRUNCATED, Provider, ProviderError, Turn, Usage, classify_status

_HELP = "Set the GEMINI_API_KEY environment variable, then run the command again."

_BLOCKED = {"SAFETY", "RECITATION", "LANGUAGE", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "MODEL_ARMOR"}


def _name(value: Any) -> Optional[str]:
    """An enum member's name, or the string itself."""
    if value is None:
        return None
    return getattr(value, "name", None) or str(value)


class GoogleProvider(Provider):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._client: Any = None
        self._lock = threading.Lock()

    def client(self) -> Any:
        with self._lock:
            if self._client is None:
                from google import genai
                from google.genai import types

                try:
                    self._client = genai.Client(
                        http_options=types.HttpOptions(
                            timeout=int(self.timeout_s * 1000),  # milliseconds
                            retry_options=types.HttpRetryOptions(attempts=self.max_retries + 1),
                        )
                    )
                except Exception as e:  # the SDK raises ValueError when no key is set
                    raise ProviderError("auth", f"No Gemini API key found. {_HELP} ({e})") from e
            return self._client

    def _start(self, system: str, user: str, tools: List[Dict[str, Any]], max_output_tokens: int,
               json_schema: Optional[Dict[str, Any]], cache_system: bool) -> Dict[str, Any]:
        from google.genai import types

        p = self.params
        cfg: Dict[str, Any] = {"system_instruction": system, "max_output_tokens": max_output_tokens}
        if tools:
            cfg["tools"] = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t["name"], description=t["description"], parameters_json_schema=t["parameters"]
                        )
                        for t in tools
                    ]
                )
            ]
            cfg["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
        if "temperature" in p:
            cfg["temperature"] = p["temperature"]
        if p.get("reasoning_effort"):
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=str(p["reasoning_effort"]).upper())
        if json_schema:
            cfg["response_mime_type"] = "application/json"
            cfg["response_json_schema"] = json_schema
        cfg.update(self._extra())
        return {
            "model": self.entry.model,
            "config": types.GenerateContentConfig(**cfg),
            "contents": [types.Content(role="user", parts=[types.Part(text=user)])],
        }

    def _request(self, state: Dict[str, Any]) -> Any:
        import httpx2 as httpx  # the HTTP library the SDK itself uses
        from google.genai import errors

        client = self.client()
        try:
            return client.models.generate_content(
                model=state["model"], contents=state["contents"], config=state["config"]
            )
        except errors.APIError as e:
            code = getattr(e, "code", None)
            message = str(e)
            kind = classify_status(code)
            if "api key" in message.lower() or "api_key" in message.lower():
                kind = "auth"  # an invalid key comes back as a 400
            raise ProviderError(kind, f"{message} | {_HELP}" if kind == "auth" else message, code) from e
        except httpx.TimeoutException as e:
            raise ProviderError("timeout", str(e)) from e
        except httpx.HTTPError as e:
            raise ProviderError("connection", str(e)) from e

    def _parse(self, response: Any) -> Turn:
        u = getattr(response, "usage_metadata", None)
        usage = Usage()
        if u is not None:
            cached = int(getattr(u, "cached_content_token_count", 0) or 0)
            prompt = int(getattr(u, "prompt_token_count", 0) or 0) + int(getattr(u, "tool_use_prompt_token_count", 0) or 0)
            thoughts = int(getattr(u, "thoughts_token_count", 0) or 0)
            usage = Usage(
                input_tokens=max(0, prompt - cached),  # the prompt count includes cached tokens
                cached_input_tokens=cached,
                output_tokens=int(getattr(u, "candidates_token_count", 0) or 0) + thoughts,  # thoughts are billed as output
                reasoning_tokens=thoughts,
            )
        model_version = getattr(response, "model_version", None)
        response_id = getattr(response, "response_id", None)

        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            feedback = getattr(response, "prompt_feedback", None)
            reason = _name(getattr(feedback, "block_reason", None)) or "no_candidates"
            return Turn(stop=REFUSAL, stop_reason=f"prompt_blocked:{reason}", usage=usage,
                        model_version=model_version, response_id=response_id)

        cand = candidates[0]
        texts: List[str] = []
        calls: List[Dict[str, Any]] = []
        parts = (getattr(cand.content, "parts", None) or []) if getattr(cand, "content", None) else []
        for part in parts:
            if getattr(part, "thought", None):
                continue  # a summary of the model's reasoning, not part of the reply
            fc = getattr(part, "function_call", None)
            if fc is not None:
                calls.append({"id": getattr(fc, "id", None), "name": fc.name, "arguments": dict(fc.args or {})})
            elif getattr(part, "text", None):
                texts.append(part.text)
        finish = _name(getattr(cand, "finish_reason", None))
        if finish == "MAX_TOKENS":
            stop = TRUNCATED
        elif finish in _BLOCKED:
            stop = REFUSAL
        elif calls:
            stop = TOOL
        elif finish in ("STOP", None, "FINISH_REASON_UNSPECIFIED"):
            stop = END
        else:
            stop = OTHER
        return Turn(
            text="".join(texts),
            tool_calls=calls,
            stop=stop,
            stop_reason=finish,
            usage=usage,
            model_version=model_version,
            response_id=response_id,
        )

    def _append_tool_results(self, state: Dict[str, Any], response: Any, turn: Turn, results: List[str]) -> None:
        from google.genai import types

        # The model's turn goes back as it came (it carries the thought signatures
        # the API needs), followed by one function response per call.
        state["contents"].append(response.candidates[0].content)
        parts = []
        for call, result in zip(turn.tool_calls, results):
            try:
                payload = json.loads(result)
            except ValueError:
                payload = {"result": result}
            if not isinstance(payload, dict):
                payload = {"result": payload}
            parts.append(
                types.Part(function_response=types.FunctionResponse(id=call.get("id"), name=call["name"], response=payload))
            )
        state["contents"].append(types.Content(role="user", parts=parts))
