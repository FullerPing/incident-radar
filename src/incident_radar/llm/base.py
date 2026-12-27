"""Base protocol and real content-derived token estimator for LLM clients."""

from __future__ import annotations

import json
import math
from typing import Any, Protocol

from incident_radar.models import LLMResponse


def estimate_tokens(text: str) -> int:
    """Estimate BPE token count directly from text length (~3.7 chars/token for code/JSON)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3.7))


def estimate_messages_tokens(
    system_instructions: str,
    tool_definitions: list[dict[str, Any]],
    messages: list[dict[str, Any]],
) -> int:
    """Compute realistic prompt token count from the exact serialized prompt payload."""
    total = estimate_tokens(system_instructions) + 24
    if tool_definitions:
        total += estimate_tokens(json.dumps(tool_definitions, separators=(",", ":"))) + 16
    for msg in messages:
        total += 8 + estimate_tokens(json.dumps(msg, separators=(",", ":")))
    return total


class LLMClient(Protocol):
    provider_name: str
    request_model: str

    def chat(
        self,
        *,
        agent_name: str,
        system_instructions: str,
        messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]],
        json_mode: bool = False,
    ) -> LLMResponse:
        """Execute one chat completion turn and return a normalized LLMResponse."""
        ...
