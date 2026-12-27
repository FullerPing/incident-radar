"""Unit tests for token estimation, Sentry cost invariants, provider resolution, and HTTP LLM adapters."""

from __future__ import annotations

import json
from pathlib import Path
import httpx
import pytest

from incident_radar.config import load_dotenv, resolve_provider
from incident_radar.llm.base import estimate_messages_tokens, estimate_tokens
from incident_radar.llm.http_clients import GeminiClient, LLMRequestError, OpenAICompatibleClient
from incident_radar.models import TokenUsage
from incident_radar.telemetry import estimate_cost_usd


def test_token_usage_clamps_subsets_and_cost_never_negative() -> None:
    # Even if a buggy caller passes cached > input, TokenUsage clamps so Sentry cost math stays valid
    usage = TokenUsage(
        input_tokens=100,
        output_tokens=50,
        cache_read_input_tokens=250,
        reasoning_output_tokens=90,
    )
    assert usage.cache_read_input_tokens == 100
    assert usage.reasoning_output_tokens == 50
    assert usage.total_tokens == 150

    cost = estimate_cost_usd("gpt-4o-mini", usage)
    assert cost > 0.0

    # Verify cached tokens lower cost vs uncached
    uncached = TokenUsage(input_tokens=100_000, output_tokens=1_000, cache_read_input_tokens=0)
    cached = TokenUsage(input_tokens=100_000, output_tokens=1_000, cache_read_input_tokens=80_000)
    assert estimate_cost_usd("gpt-4o-mini", cached) < estimate_cost_usd("gpt-4o-mini", uncached)


def test_estimate_tokens_scales_with_message_size() -> None:
    short_msg = [{"role": "user", "parts": [{"type": "text", "content": "hi"}]}]
    long_msg = [{"role": "user", "parts": [{"type": "text", "content": "error " * 2000}]}]
    assert estimate_tokens("hello world") >= 3
    assert estimate_messages_tokens("sys", [], long_msg) > estimate_messages_tokens("sys", [], short_msg) * 10


def test_openai_compatible_client_parses_tool_calls_and_usage() -> None:
    seen_request: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_request["url"] = str(request.url)
        seen_request["headers"] = dict(request.headers)
        seen_request["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-live-1",
                "model": "gpt-4o-mini-2024-07-18",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_xyz",
                                    "type": "function",
                                    "function": {
                                        "name": "search_logs",
                                        "arguments": '{"service":"checkout-api"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 40,
                    "prompt_tokens_details": {"cached_tokens": 200},
                    "completion_tokens_details": {"reasoning_tokens": 10},
                },
            },
        )

    client = OpenAICompatibleClient(
        provider="openrouter",
        api_key="sk-test",
        model="openai/gpt-4o-mini",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    resp = client.chat(
        agent_name="LogForensicsAgent",
        system_instructions="Investigate incident",
        messages=[{"role": "user", "parts": [{"type": "text", "content": "Check logs"}]}],
        tool_definitions=[
            {
                "name": "search_logs",
                "description": "Search logs",
                "parameters": {"type": "object", "properties": {"service": {"type": "string"}}},
            }
        ],
    )

    assert seen_request["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert seen_request["headers"]["authorization"] == "Bearer sk-test"
    assert resp.response_model == "gpt-4o-mini-2024-07-18"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "search_logs"
    assert resp.tool_calls[0].arguments == {"service": "checkout-api"}
    assert resp.usage.input_tokens == 500
    assert resp.usage.cache_read_input_tokens == 200
    assert resp.usage.reasoning_output_tokens == 10


def test_gemini_client_parses_thoughts_function_calls_and_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "gemini-3.5-flash-lite:generateContent" in str(request.url)
        # The key must stay out of the URL, which Sentry records
        assert "gem-test-key" not in str(request.url)
        assert request.headers["x-goog-api-key"] == "gem-test-key"
        assert "temperature" not in json.loads(request.content)["generationConfig"]
        return httpx.Response(
            200,
            json={
                "responseId": "gem-resp-1",
                "modelVersion": "gemini-3.5-flash-lite",
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [
                                {"thought": True, "text": "Inspect recent commits first."},
                                {
                                    "functionCall": {
                                        "name": "list_recent_commits",
                                        "args": {"service": "checkout-api", "limit": 5},
                                    }
                                },
                            ],
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 420,
                    "candidatesTokenCount": 65,
                    "cachedContentTokenCount": 120,
                    "thoughtsTokenCount": 25,
                },
            },
        )

    client = GeminiClient(
        api_key="gem-test-key",
        model="gemini-3.5-flash-lite",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    resp = client.chat(
        agent_name="LogForensicsAgent",
        system_instructions="Investigate incident",
        messages=[{"role": "user", "parts": [{"type": "text", "content": "Check commits"}]}],
        tool_definitions=[
            {
                "name": "list_recent_commits",
                "description": "List commits",
                "parameters": {"type": "object", "properties": {"service": {"type": "string"}}},
            }
        ],
    )
    assert resp.provider == "google"
    assert resp.response_model == "gemini-3.5-flash-lite"
    assert resp.reasoning == "Inspect recent commits first."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "list_recent_commits"
    assert resp.usage.input_tokens == 420
    assert resp.usage.cache_read_input_tokens == 120
    assert resp.usage.reasoning_output_tokens == 25
    assert resp.usage.output_tokens == 65 + 25  # thinking is billed as output


def _user(text: str) -> dict:
    return {"role": "user", "parts": [{"type": "text", "content": text}]}


def _tool_result(call_id: str, name: str, content: str) -> dict:
    part = {"type": "tool_call_response", "id": call_id, "name": name, "content": content}
    return {"role": "tool", "parts": [part]}


def _chat(client, messages: list[dict]):
    return client.chat(
        agent_name="A", system_instructions="S", messages=messages, tool_definitions=[]
    )


def test_openai_gets_a_prefetched_tool_result_as_user_text() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = OpenAICompatibleClient(
        provider="openai",
        api_key="sk-test",
        model="gpt-4o-mini",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    call = {"type": "tool_call", "id": "call_1", "name": "search_logs", "arguments": {}}
    _chat(
        client,
        [
            _user("go"),
            {"role": "assistant", "parts": [call]},
            _tool_result("call_1", "search_logs", "logs"),
            _tool_result("prefetch_1", "get_service_blast_radius", "blast"),
        ],
    )
    roles = [m["role"] for m in sent[0]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "user"]
    assert "get_service_blast_radius" in sent[0]["messages"][-1]["content"]


def test_gemini_returns_the_call_with_its_signature_and_id() -> None:
    call_part = {
        "functionCall": {"id": "fc-9", "name": "search_logs", "args": {"service": "x"}},
        "thoughtSignature": "sig-abc",
    }
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        parts = [call_part] if len(sent) == 1 else [{"text": "done"}]
        return httpx.Response(200, json={"candidates": [{"content": {"parts": parts}}]})

    client = GeminiClient(
        api_key="k", http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    messages = [_user("go")]
    first = _chat(client, messages)
    messages += first.to_sentry_output_messages()
    assert "sig-abc" not in json.dumps(messages)  # not sent to Sentry
    messages.append(_tool_result(first.tool_calls[0].id, "search_logs", '{"n": 1}'))
    messages.append(_tool_result("prefetch_1", "get_service_blast_radius", "blast"))
    _chat(client, messages)

    contents = sent[1]["contents"]
    assert contents[1] == {"role": "model", "parts": [call_part]}
    assert contents[2]["parts"][0]["functionResponse"]["id"] == "fc-9"
    assert "get_service_blast_radius" in contents[3]["parts"][0]["text"]


def test_rate_limit_is_retried_and_the_wait_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    monkeypatch.setattr("incident_radar.llm.http_clients.time.sleep", waits.append)
    replies = [
        httpx.Response(429, text='{"error": {"details": [{"retryDelay": "17s"}]}}'),
        httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}),
    ]
    transport = httpx.MockTransport(lambda _request: replies.pop(0))
    client = GeminiClient(api_key="k", http_client=httpx.Client(transport=transport))
    resp = _chat(client, [_user("go")])
    assert resp.text == "ok"
    assert waits == [18.0]
    assert resp.retry_wait_seconds == 18.0


def test_a_rejected_request_fails_with_the_api_message() -> None:
    transport = httpx.MockTransport(lambda _request: httpx.Response(400, text="bad field"))
    client = GeminiClient(api_key="secret-key", http_client=httpx.Client(transport=transport))
    with pytest.raises(LLMRequestError, match="HTTP 400.*bad field") as info:
        _chat(client, [_user("go")])
    assert "secret-key" not in str(info.value)


def test_unknown_model_has_no_made_up_cost() -> None:
    with pytest.warns(UserWarning, match="No price known"):
        assert estimate_cost_usd("some/other-model", TokenUsage(1000, 1000)) == 0.0


def test_resolve_provider_and_load_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "INCIDENT_RADAR_PROVIDER"):
        monkeypatch.delenv(var, raising=False)

    assert resolve_provider(None, force_mock=True)[0] == "mock"
    assert resolve_provider("auto", force_mock=False)[0] == "mock"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-demo")
    prov, model, key = resolve_provider("auto", force_mock=False)
    assert (prov, model, key) == ("openai", "gpt-4o-mini", "sk-demo")

    env_file = tmp_path / ".env"
    env_file.write_text('CUSTOM_TEST_KEY="hello"\n# comment\n', encoding="utf-8")
    monkeypatch.delenv("CUSTOM_TEST_KEY", raising=False)
    loaded = load_dotenv(env_file)
    assert loaded["CUSTOM_TEST_KEY"] == "hello"
