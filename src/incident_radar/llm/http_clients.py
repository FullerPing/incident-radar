"""Live HTTP LLM clients (OpenAI, OpenRouter, and Google Gemini) over httpx."""

from __future__ import annotations

import json
import re
import sys
import time
import uuid
from typing import Any

import httpx

from incident_radar.llm.base import estimate_messages_tokens, estimate_tokens
from incident_radar.models import LLMResponse, TokenUsage, ToolCallRequest


_RETRY_STATUSES = {429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 4
_MAX_RETRY_WAIT_SECONDS = 65.0


class LLMRequestError(RuntimeError):
    """The provider rejected a request, or kept failing after the retries."""


def _retry_delay_seconds(resp: httpx.Response, attempt: int) -> float:
    """Use the wait the provider asks for, or back off exponentially."""
    try:
        delay = float(resp.headers["retry-after"])
    except (KeyError, ValueError):
        # Gemini puts it in the body: "retryDelay": "17s"
        match = re.search(r'"retryDelay":\s*"([\d.]+)s"', resp.text)
        delay = float(match.group(1)) + 1.0 if match else 2.0 * 2**attempt
    return min(delay, _MAX_RETRY_WAIT_SECONDS)


def _post_with_retry(
    http: httpx.Client, url: str, *, headers: dict[str, str], payload: dict[str, Any]
) -> tuple[dict[str, Any], float]:
    """POST JSON and return (body, seconds spent waiting between retries)."""
    waited = 0.0
    for attempt in range(_MAX_ATTEMPTS):
        resp = http.post(url, headers=headers, json=payload)
        if resp.is_success:
            return resp.json(), waited
        if resp.status_code not in _RETRY_STATUSES or attempt == _MAX_ATTEMPTS - 1:
            break
        delay = _retry_delay_seconds(resp, attempt)
        print(f"HTTP {resp.status_code} from the model API, retrying in {delay:.0f}s", file=sys.stderr)
        time.sleep(delay)
        waited += delay
    raise LLMRequestError(f"HTTP {resp.status_code} from the model API: {resp.text[:500]}")


def _prefetched_text(part: dict[str, Any]) -> str:
    """Word a tool result the model did not ask for, which APIs reject as a tool message."""
    return f"Result of {part.get('name', 'tool')}, already fetched for you:\n{part.get('content', '')}"


def _to_openai_messages(
    system_instructions: str,
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert Sentry `{role, parts}` messages into OpenAI Chat Completions wire format."""
    out: list[dict[str, Any]] = [{"role": "system", "content": system_instructions}]
    requested_ids: set[str] = set()
    for msg in messages:
        role = msg.get("role", "user")
        parts = msg.get("parts", [])
        if role == "tool":
            for part in parts:
                if part.get("type") == "tool_call_response":
                    if str(part.get("id")) not in requested_ids:
                        out.append({"role": "user", "content": _prefetched_text(part)})
                        continue
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(part.get("id", "call_0")),
                            "content": str(part.get("content", "")),
                        }
                    )
            continue

        text_chunks = [
            str(p.get("content", "")) for p in parts if p.get("type") == "text"
        ]
        tool_calls = [
            {
                "id": str(p.get("id", f"call_{uuid.uuid4().hex[:8]}")),
                "type": "function",
                "function": {
                    "name": str(p.get("name", "")),
                    "arguments": json.dumps(p.get("arguments", {}), separators=(",", ":")),
                },
            }
            for p in parts
            if p.get("type") == "tool_call"
        ]
        wire_msg: dict[str, Any] = {
            "role": role,
            "content": "\n".join(text_chunks) if text_chunks else (None if tool_calls else ""),
        }
        if tool_calls:
            wire_msg["tool_calls"] = tool_calls
            requested_ids.update(tc["id"] for tc in tool_calls)
        out.append(wire_msg)
    return out


class OpenAICompatibleClient:
    """Real Chat Completions client supporting both OpenAI and OpenRouter endpoints."""

    def __init__(
        self,
        *,
        provider: str,
        api_key: str,
        model: str,
        base_url: str | None = None,
        http_client: httpx.Client | None = None,
        timeout_seconds: float = 45.0,
    ) -> None:
        self.provider_name = provider
        self.api_key = api_key
        self.request_model = model
        self.base_url = (
            base_url
            or (
                "https://openrouter.ai/api/v1"
                if provider == "openrouter"
                else "https://api.openai.com/v1"
            )
        ).rstrip("/")
        self._http = http_client or httpx.Client(timeout=timeout_seconds)

    def chat(
        self,
        *,
        agent_name: str,
        system_instructions: str,
        messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]],
        json_mode: bool = False,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.request_model,
            "temperature": 0.0,
            "messages": _to_openai_messages(system_instructions, messages),
        }
        if tool_definitions:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": td["name"],
                        "description": td["description"],
                        "parameters": td["parameters"],
                    },
                }
                for td in tool_definitions
            ]
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.provider_name == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/incident-radar"
            headers["X-Title"] = "IncidentRadar Sentry Agent Challenge"

        data, retry_wait = _post_with_retry(
            self._http, f"{self.base_url}/chat/completions", headers=headers, payload=payload
        )

        choice = data["choices"][0]
        msg = choice.get("message", {})
        text = str(msg.get("content") or "")
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")

        parsed_calls: list[ToolCallRequest] = []
        for raw_tc in msg.get("tool_calls") or []:
            fn = raw_tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            try:
                args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args_dict = {"_raw": str(raw_args)}
            parsed_calls.append(
                ToolCallRequest(
                    id=str(raw_tc.get("id", f"call_{uuid.uuid4().hex[:8]}")),
                    name=str(fn.get("name", "")),
                    arguments=args_dict,
                )
            )

        usage_raw = data.get("usage") or {}
        prompt_tokens = int(
            usage_raw.get("prompt_tokens")
            or estimate_messages_tokens(system_instructions, tool_definitions, messages)
        )
        completion_tokens = int(
            usage_raw.get("completion_tokens") or max(1, estimate_tokens(text))
        )
        prompt_details = usage_raw.get("prompt_tokens_details") or {}
        completion_details = usage_raw.get("completion_tokens_details") or {}

        return LLMResponse(
            provider=self.provider_name,
            request_model=self.request_model,
            response_model=str(data.get("model") or self.request_model),
            response_id=str(data.get("id") or f"chatcmpl-{uuid.uuid4().hex[:10]}"),
            text=text,
            reasoning=str(reasoning) if reasoning else None,
            tool_calls=parsed_calls,
            finish_reason=str(choice.get("finish_reason") or "stop"),
            usage=TokenUsage(
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                cache_read_input_tokens=int(prompt_details.get("cached_tokens") or 0),
                reasoning_output_tokens=int(completion_details.get("reasoning_tokens") or 0),
            ),
            retry_wait_seconds=retry_wait,
        )


class GeminiClient:
    """Real Google Gemini REST API client supporting function calling & JSON output."""

    provider_name = "google"
    # Gemini 3.5 and later deprecate temperature, so none is sent
    request_temperature = None

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        http_client: httpx.Client | None = None,
        timeout_seconds: float = 45.0,
    ) -> None:
        self.api_key = api_key
        self.request_model = model
        self.base_url = base_url.rstrip("/")
        self._http = http_client or httpx.Client(timeout=timeout_seconds)
        # Function calls exactly as Gemini sent them, by our call id. Gemini 3 and later
        # need the thoughtSignature (and id) back with the call on the next turn.
        self._raw_calls: dict[str, dict[str, Any]] = {}

    def _to_gemini_contents(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        contents: list[dict[str, Any]] = []
        requested_ids: set[str] = set()
        for msg in messages:
            role = msg.get("role", "user")
            gemini_role = "model" if role == "assistant" else "user"
            gparts: list[dict[str, Any]] = []
            for part in msg.get("parts", []):
                ptype = part.get("type")
                if ptype == "text":
                    gparts.append({"text": str(part.get("content", ""))})
                elif ptype == "tool_call":
                    requested_ids.add(str(part.get("id")))
                    gparts.append(
                        self._raw_calls.get(str(part.get("id")))
                        or {
                            "functionCall": {
                                "name": str(part.get("name", "")),
                                "args": part.get("arguments", {}),
                            }
                        }
                    )
                elif ptype == "tool_call_response":
                    call_id = str(part.get("id"))
                    if call_id not in requested_ids:
                        gparts.append({"text": _prefetched_text(part)})
                        continue
                    raw_content = str(part.get("content", ""))
                    try:
                        resp_obj = json.loads(raw_content)
                        if not isinstance(resp_obj, dict):
                            resp_obj = {"result": resp_obj}
                    except json.JSONDecodeError:
                        resp_obj = {"result": raw_content}
                    function_response = {
                        "name": str(part.get("name", "")),
                        "response": resp_obj,
                    }
                    raw_call = self._raw_calls.get(call_id, {}).get("functionCall", {})
                    if raw_call.get("id"):
                        function_response["id"] = raw_call["id"]
                    gparts.append({"functionResponse": function_response})
            if gparts:
                contents.append({"role": gemini_role, "parts": gparts})
        return contents

    def chat(
        self,
        *,
        agent_name: str,
        system_instructions: str,
        messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]],
        json_mode: bool = False,
    ) -> LLMResponse:
        gen_config: dict[str, Any] = {}
        if json_mode and not tool_definitions:
            gen_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_instructions}]},
            "contents": self._to_gemini_contents(messages),
            "generationConfig": gen_config,
        }
        if tool_definitions:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": td["name"],
                            "description": td["description"],
                            "parameters": td["parameters"],
                        }
                        for td in tool_definitions
                    ]
                }
            ]

        url = f"{self.base_url}/models/{self.request_model}:generateContent"
        # The key goes in a header: Sentry's httpx integration records the URL query
        data, retry_wait = _post_with_retry(
            self._http,
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            payload=payload,
        )

        candidates = data.get("candidates") or [{}]
        cand = candidates[0]
        parts = (cand.get("content") or {}).get("parts") or []

        text_chunks: list[str] = []
        reasoning_chunks: list[str] = []
        tool_calls: list[ToolCallRequest] = []
        for idx, p in enumerate(parts):
            if p.get("thought") and "text" in p:
                reasoning_chunks.append(str(p["text"]))
            elif "text" in p:
                text_chunks.append(str(p["text"]))
            elif "functionCall" in p:
                fc = p["functionCall"]
                call_id = f"gcall_{idx}_{uuid.uuid4().hex[:6]}"
                self._raw_calls[call_id] = p
                tool_calls.append(
                    ToolCallRequest(
                        id=call_id,
                        name=str(fc.get("name", "")),
                        arguments=dict(fc.get("args") or {}),
                    )
                )

        usage_meta = data.get("usageMetadata") or {}
        in_tok = int(
            usage_meta.get("promptTokenCount")
            or estimate_messages_tokens(system_instructions, tool_definitions, messages)
        )
        out_tok = int(
            usage_meta.get("candidatesTokenCount")
            or max(1, estimate_tokens("\n".join(text_chunks)))
        )
        cached_tok = int(usage_meta.get("cachedContentTokenCount") or 0)
        # Gemini counts thinking tokens apart from the answer but bills them as output
        thoughts_tok = int(usage_meta.get("thoughtsTokenCount") or 0)
        out_tok += thoughts_tok

        return LLMResponse(
            provider=self.provider_name,
            request_model=self.request_model,
            response_model=str(data.get("modelVersion") or self.request_model),
            response_id=str(data.get("responseId") or f"gemini-{uuid.uuid4().hex[:10]}"),
            text="\n".join(text_chunks),
            reasoning="\n".join(reasoning_chunks) if reasoning_chunks else None,
            tool_calls=tool_calls,
            finish_reason=str(cand.get("finishReason") or "STOP").lower(),
            usage=TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_read_input_tokens=cached_tok,
                reasoning_output_tokens=thoughts_tok,
            ),
            retry_wait_seconds=retry_wait,
        )
