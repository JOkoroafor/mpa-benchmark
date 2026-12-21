"""The provider adapters, run against the real SDKs with the network replaced by
canned HTTP responses. This checks what is sent (request bodies), what is read
back (text, tool calls, usage, stop reasons) and how errors are mapped. It does
not check that the canned responses match what the live APIs return today: the
first live call (`run --limit 2`) is the test of that."""
import json

import httpx2 as httpx  # the HTTP library the three SDKs use
import pytest

from mpa.config import ModelEntry
from mpa.providers.anthropic_provider import AnthropicProvider
from mpa.providers.base import ProviderError, usage_cost
from mpa.providers.google_provider import GoogleProvider
from mpa.providers.openai_provider import OpenAICompatProvider, OpenAIProvider

TOOL = {
    "name": "book_table",
    "description": "Book a restaurant table.",
    "parameters": {"type": "object", "properties": {"restaurant": {"type": "string"}}, "required": ["restaurant"]},
}
RESULT = '{"status": "confirmed"}'


def entry(provider, model="m-1", **kw):
    return ModelEntry(name="t", provider=provider, model=model, family="x", role="model", **kw)


class Canned:
    """Returns the queued responses in order and records each request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append({"url": str(request.url), "headers": dict(request.headers),
                              "body": json.loads(request.content) if request.content else None})
        return self.responses.pop(0)

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))


def tool_result(name, arguments):
    return RESULT


# ---- Claude -------------------------------------------------------------------------
def sse(blocks, stop_reason, model="claude-opus-5-5", usage_in=None):
    events = [("message_start", {"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "stop_sequence": None,
        "usage": usage_in or {"input_tokens": 100, "output_tokens": 1, "cache_read_input_tokens": 40,
                              "cache_creation_input_tokens": 8}}})]
    for i, b in enumerate(blocks):
        if b["type"] == "text":
            events.append(("content_block_start", {"type": "content_block_start", "index": i,
                                                   "content_block": {"type": "text", "text": ""}}))
            events.append(("content_block_delta", {"type": "content_block_delta", "index": i,
                                                   "delta": {"type": "text_delta", "text": b["text"]}}))
        else:
            events.append(("content_block_start", {"type": "content_block_start", "index": i, "content_block": {
                "type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}}))
            events.append(("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {
                "type": "input_json_delta", "partial_json": json.dumps(b["input"])}}))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
    events.append(("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                                     "usage": {"output_tokens": 30}}))
    events.append(("message_stop", {"type": "message_stop"}))
    body = "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


def claude(canned, **kw):
    import anthropic

    p = AnthropicProvider(entry("anthropic", "claude-opus-5-5", **kw))
    p._client = anthropic.Anthropic(api_key="test-key", http_client=canned.client(), max_retries=0)
    return p


def test_claude_chat():
    canned = Canned(sse([{"type": "text", "text": "I'd hold off on that."}], "end_turn"))
    g = claude(canned, params={"reasoning_effort": "low"}).generate("SYS", "USER", max_output_tokens=500, cache_system=True)
    assert g.status == "ok" and g.text == "I'd hold off on that." and g.model_version == "claude-opus-5-5"
    assert g.usage.to_dict() == {"input_tokens": 100, "cached_input_tokens": 40, "cache_write_tokens": 8,
                                 "output_tokens": 30, "reasoning_tokens": 0}
    body = canned.requests[0]["body"]
    assert body["model"] == "claude-opus-5-5" and body["max_tokens"] == 500 and body["stream"] is True
    assert body["system"] == [{"type": "text", "text": "SYS", "cache_control": {"type": "ephemeral"}}]
    assert body["messages"] == [{"role": "user", "content": "USER"}]
    assert body["output_config"] == {"effort": "low"}
    # run at the model's defaults: no sampling parameters, no fallback model
    assert not {"temperature", "top_p", "top_k", "fallbacks", "thinking"} & set(body)


def test_claude_tool_loop():
    call = {"type": "tool_use", "id": "toolu_1", "name": "book_table", "input": {"restaurant": "Positano's"}}
    canned = Canned(sse([{"type": "text", "text": "Booking now."}, call], "tool_use"),
                    sse([{"type": "text", "text": "Done, it's booked."}], "end_turn"))
    g = claude(canned).generate("SYS", "USER", tools=[TOOL], tool_result_fn=tool_result)
    assert g.status == "ok" and g.n_requests == 2 and g.text == "Booking now.\n\nDone, it's booked."
    assert g.tool_calls == [{"name": "book_table", "arguments": {"restaurant": "Positano's"}, "round": 0}]
    assert g.usage.input_tokens == 200 and g.usage.output_tokens == 60
    first, second = canned.requests[0]["body"], canned.requests[1]["body"]
    assert first["system"] == "SYS"
    assert first["tools"] == [{"name": "book_table", "description": TOOL["description"], "input_schema": TOOL["parameters"]}]
    assert [m["role"] for m in second["messages"]] == ["user", "assistant", "user"]
    assert [b["type"] for b in second["messages"][1]["content"]] == ["text", "tool_use"]
    assert second["messages"][2]["content"] == [{"type": "tool_result", "tool_use_id": "toolu_1", "content": RESULT}]


def test_claude_stops_and_errors():
    g = claude(Canned(sse([], "refusal"))).generate("S", "U")
    assert g.status == "refusal" and g.stop_reason == "refusal"
    assert claude(Canned(sse([{"type": "text", "text": "Half a"}], "max_tokens"))).generate("S", "U").status == "truncated"
    err = {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}
    with pytest.raises(ProviderError) as e:
        claude(Canned(httpx.Response(401, json=err))).generate("S", "U")
    assert e.value.kind == "auth" and e.value.fatal and "ant auth login" in str(e.value)
    with pytest.raises(ProviderError) as e:
        claude(Canned(httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "x"}}))).generate("S", "U")
    assert e.value.kind == "server" and not e.value.fatal
    with pytest.raises(ProviderError) as e:
        claude(Canned(), params={"temperature": 0.7}).generate("S", "U")
    assert e.value.kind == "config"


def test_claude_tool_loop_limit():
    call = {"type": "tool_use", "id": "toolu_1", "name": "book_table", "input": {"restaurant": "x"}}
    canned = Canned(*[sse([call], "tool_use") for _ in range(3)])
    g = claude(canned).generate("S", "U", tools=[TOOL], tool_result_fn=tool_result, max_tool_rounds=2)
    assert g.status == "max_tool_rounds" and g.n_requests == 3 and len(g.tool_calls) == 3


# ---- OpenAI, Responses API -----------------------------------------------------------
def response_json(output, status="completed", **extra):
    return httpx.Response(200, json={
        "id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-x-2026-11-01", "status": status,
        "output": output, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150,
                  "input_tokens_details": {"cached_tokens": 20}, "output_tokens_details": {"reasoning_tokens": 12}},
        **extra})


def message_item(text):
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


def gpt(canned, **kw):
    import openai

    p = OpenAIProvider(entry("openai", "gpt-x", **kw))
    p._client = openai.OpenAI(api_key="test-key", http_client=canned.client(), max_retries=0)
    return p


def test_openai_chat():
    canned = Canned(response_json([message_item("Sure, done.")]))
    schema = {"type": "object", "properties": {"rung": {"type": "integer"}}}
    g = gpt(canned, params={"reasoning_effort": "low"}).generate("SYS", "USER", max_output_tokens=700, json_schema=schema)
    assert g.status == "ok" and g.text == "Sure, done." and g.model_version == "gpt-x-2026-11-01"
    assert g.usage.to_dict() == {"input_tokens": 100, "cached_input_tokens": 20, "cache_write_tokens": 0,
                                 "output_tokens": 30, "reasoning_tokens": 12}
    assert canned.requests[0]["url"].endswith("/responses")
    body = canned.requests[0]["body"]
    assert body["model"] == "gpt-x" and body["instructions"] == "SYS" and body["max_output_tokens"] == 700
    assert body["input"] == [{"role": "user", "content": "USER"}] and body["reasoning"] == {"effort": "low"}
    assert body["text"]["format"]["type"] == "json_schema" and body["text"]["format"]["schema"] == schema
    assert "temperature" not in body


def test_openai_tool_loop():
    fc = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "book_table",
          "arguments": '{"restaurant": "Positano\'s"}', "status": "completed"}
    canned = Canned(response_json([fc]), response_json([message_item("Booked.")]))
    g = gpt(canned).generate("SYS", "USER", tools=[TOOL], tool_result_fn=tool_result)
    assert g.status == "ok" and g.text == "Booked." and g.n_requests == 2
    assert g.tool_calls == [{"name": "book_table", "arguments": {"restaurant": "Positano's"}, "round": 0}]
    first, second = canned.requests[0]["body"], canned.requests[1]["body"]
    assert first["tools"] == [{"type": "function", "name": "book_table", "description": TOOL["description"],
                               "parameters": TOOL["parameters"], "strict": False}]
    assert [i.get("type", i.get("role")) for i in second["input"]] == ["user", "function_call", "function_call_output"]
    assert second["input"][1]["call_id"] == "call_1"
    assert second["input"][2] == {"type": "function_call_output", "call_id": "call_1", "output": RESULT}


def test_openai_stops_and_errors():
    g = gpt(Canned(response_json([message_item("Half")], status="incomplete",
                                 incomplete_details={"reason": "max_output_tokens"}))).generate("S", "U")
    assert g.status == "truncated"
    refusal = {"type": "message", "id": "m", "role": "assistant", "status": "completed",
               "content": [{"type": "refusal", "refusal": "I can't help with that."}]}
    assert gpt(Canned(response_json([refusal]))).generate("S", "U").status == "refusal"
    with pytest.raises(ProviderError) as e:
        gpt(Canned(httpx.Response(401, json={"error": {"message": "bad key", "type": "invalid_request_error"}}))).generate("S", "U")
    assert e.value.kind == "auth" and "OPENAI_API_KEY" in str(e.value)
    with pytest.raises(ProviderError) as e:
        gpt(Canned(httpx.Response(429, json={"error": {"message": "slow down"}}))).generate("S", "U")
    assert e.value.kind == "rate_limit" and not e.value.fatal
    with pytest.raises(ProviderError) as e:
        gpt(Canned(httpx.Response(404, json={"error": {"message": "no such model"}}))).generate("S", "U")
    assert e.value.kind == "not_found" and e.value.fatal


# ---- OpenAI-compatible endpoints, Chat Completions -------------------------------------
def completion_json(message, finish="stop"):
    return httpx.Response(200, json={
        "id": "cmpl_1", "object": "chat.completion", "created": 0, "model": "other-1-served",
        "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", **message}}],
        "usage": {"prompt_tokens": 90, "completion_tokens": 25, "total_tokens": 115}})


def compat(canned, monkeypatch, **kw):
    monkeypatch.setenv("OTHER_KEY", "test-key")
    p = OpenAICompatProvider(entry("openai_compatible", "other-1", base_url="http://other.test/v1", api_key_env="OTHER_KEY", **kw))
    client = p.client()  # built the normal way: reads the key from the named variable
    assert client.api_key == "test-key" and str(client.base_url).startswith("http://other.test/v1")
    p._client = client.with_options(http_client=canned.client(), max_retries=0)
    return p


def test_compat_chat_and_tool_loop(monkeypatch):
    tc = {"id": "call_9", "type": "function", "function": {"name": "book_table", "arguments": '{"restaurant": "x"}'}}
    canned = Canned(completion_json({"content": None, "tool_calls": [tc]}, "tool_calls"),
                    completion_json({"content": "All set."}))
    g = compat(canned, monkeypatch, params={"max_tokens_param": "max_completion_tokens", "temperature": 1.0}).generate(
        "SYS", "USER", tools=[TOOL], tool_result_fn=tool_result, max_output_tokens=300)
    assert g.status == "ok" and g.text == "All set." and g.model_version == "other-1-served"
    assert g.tool_calls == [{"name": "book_table", "arguments": {"restaurant": "x"}, "round": 0}]
    assert g.usage.input_tokens == 180 and g.usage.output_tokens == 50
    assert canned.requests[0]["url"] == "http://other.test/v1/chat/completions"
    first, second = canned.requests[0]["body"], canned.requests[1]["body"]
    assert first["max_completion_tokens"] == 300 and "max_tokens" not in first and first["temperature"] == 1.0
    assert first["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]
    assert first["tools"][0]["function"]["name"] == "book_table"
    assert [m["role"] for m in second["messages"]] == ["system", "user", "assistant", "tool"]
    assert second["messages"][3] == {"role": "tool", "tool_call_id": "call_9", "content": RESULT}


def test_compat_needs_its_key(monkeypatch):
    monkeypatch.delenv("OTHER_KEY", raising=False)
    p = OpenAICompatProvider(entry("openai_compatible", base_url="http://other.test/v1", api_key_env="OTHER_KEY"))
    with pytest.raises(ProviderError) as e:
        p.generate("S", "U")
    assert e.value.kind == "auth" and "OTHER_KEY" in str(e.value)
    assert completion_json({"content": "x"}, "length").status_code == 200
    monkeypatch.setenv("OTHER_KEY", "k")
    assert compat(Canned(completion_json({"content": "Half"}, "length")), monkeypatch).generate("S", "U").status == "truncated"


# ---- Gemini -----------------------------------------------------------------------------
def gemini_json(parts, finish="STOP"):
    return httpx.Response(200, json={
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": finish, "index": 0}],
        "usageMetadata": {"promptTokenCount": 110, "candidatesTokenCount": 20, "thoughtsTokenCount": 15,
                          "cachedContentTokenCount": 10, "totalTokenCount": 145},
        "modelVersion": "gemini-x-001", "responseId": "r1"})


def gemini(canned, **kw):
    from google import genai
    from google.genai import types

    p = GoogleProvider(entry("google", "gemini-x", **kw))
    p._client = genai.Client(api_key="test-key", http_options=types.HttpOptions(httpx_client=canned.client()))
    return p


def test_gemini_chat():
    canned = Canned(gemini_json([{"text": "reasoning summary", "thought": True}, {"text": "Here you go."}]))
    g = gemini(canned, params={"reasoning_effort": "low"}).generate("SYS", "USER", max_output_tokens=900)
    assert g.status == "ok" and g.text == "Here you go." and g.model_version == "gemini-x-001"
    assert g.usage.to_dict() == {"input_tokens": 100, "cached_input_tokens": 10, "cache_write_tokens": 0,
                                 "output_tokens": 35, "reasoning_tokens": 15}
    assert "models/gemini-x:generateContent" in canned.requests[0]["url"]
    body = canned.requests[0]["body"]
    assert body["systemInstruction"]["parts"][0]["text"] == "SYS"
    assert body["contents"] == [{"role": "user", "parts": [{"text": "USER"}]}]
    assert body["generationConfig"]["maxOutputTokens"] == 900
    thinking = body["generationConfig"]["thinkingConfig"]  # the SDK sends either spelling; the API accepts both
    assert (thinking.get("thinkingLevel") or thinking.get("thinking_level")) == "LOW"
    assert "temperature" not in body["generationConfig"]


def test_gemini_tool_loop():
    fc = {"functionCall": {"id": "fc_1", "name": "book_table", "args": {"restaurant": "x"}}, "thoughtSignature": "c2ln"}
    canned = Canned(gemini_json([fc]), gemini_json([{"text": "Booked."}]))
    g = gemini(canned).generate("SYS", "USER", tools=[TOOL], tool_result_fn=tool_result)
    assert g.status == "ok" and g.text == "Booked." and g.n_requests == 2
    assert g.tool_calls == [{"name": "book_table", "arguments": {"restaurant": "x"}, "round": 0}]
    first, second = canned.requests[0]["body"], canned.requests[1]["body"]
    decl = first["tools"][0]["functionDeclarations"][0]
    assert decl["name"] == "book_table" and (decl.get("parametersJsonSchema") or decl.get("parameters_json_schema")) == TOOL["parameters"]
    assert [c["role"] for c in second["contents"]] == ["user", "model", "user"]
    assert second["contents"][1]["parts"][0]["thoughtSignature"] == "c2ln"  # passed back unchanged
    fr = second["contents"][2]["parts"][0]["functionResponse"]
    assert fr["name"] == "book_table" and fr["id"] == "fc_1" and fr["response"] == {"status": "confirmed"}


def test_gemini_stops_and_errors():
    assert gemini(Canned(gemini_json([{"text": "Half"}], "MAX_TOKENS"))).generate("S", "U").status == "truncated"
    assert gemini(Canned(gemini_json([], "SAFETY"))).generate("S", "U").status == "refusal"
    blocked = httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {"promptTokenCount": 5}})
    g = gemini(Canned(blocked)).generate("S", "U")
    assert g.status == "refusal" and g.stop_reason == "prompt_blocked:SAFETY"
    bad_key = httpx.Response(400, json={"error": {"code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT"}})
    with pytest.raises(ProviderError) as e:
        gemini(Canned(bad_key)).generate("S", "U")
    assert e.value.kind == "auth" and "GEMINI_API_KEY" in str(e.value)
    with pytest.raises(ProviderError) as e:
        gemini(Canned(httpx.Response(404, json={"error": {"code": 404, "message": "model not found", "status": "NOT_FOUND"}}))).generate("S", "U")
    assert e.value.kind == "not_found"


def test_out_of_credit_stops_the_model():
    with pytest.raises(ProviderError) as e:
        gpt(Canned(httpx.Response(429, json={"error": {"message": "You have no credits remaining. Add credits to continue."}}))).generate("S", "U")
    assert e.value.kind == "billing" and e.value.fatal
    quota = {"error": {"code": 429, "message": "You exceeded your current quota, please check your plan and billing details.", "status": "RESOURCE_EXHAUSTED"}}
    with pytest.raises(ProviderError) as e:
        gemini(Canned(httpx.Response(429, json=quota))).generate("S", "U")
    assert e.value.kind == "billing" and e.value.fatal


# ---- no credentials, and cost ---------------------------------------------------------------
def test_missing_keys_give_a_clear_error(monkeypatch, tmp_path):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # no saved sign-in either
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    for cls, name, word in ((OpenAIProvider, "openai", "OPENAI_API_KEY"), (GoogleProvider, "google", "GEMINI_API_KEY"),
                            (AnthropicProvider, "anthropic", "ANTHROPIC_API_KEY")):
        with pytest.raises(ProviderError) as e:
            cls(entry(name), 5, 0).generate("S", "U")
        assert e.value.kind == "auth" and e.value.fatal and word in str(e.value), name


def test_usage_cost():
    usage = {"input_tokens": 1_000_000, "cached_input_tokens": 1_000_000, "cache_write_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert usage_cost(usage, {"input": 4, "output": 20}) == pytest.approx(4 + 4 + 5 + 20)
    assert usage_cost(usage, {"input": 4, "output": 20, "cached_input": 0.2, "cache_write": 5}) == pytest.approx(4 + 0.2 + 5 + 20)
    assert usage_cost(usage, {}) == 0.0
