"""Anthropic adapter for the ChatModel protocol.

Structured output goes through the SDK's `parse` helper: the Pydantic schema becomes the
API's JSON schema and the reply is validated back into the model. Invalid output surfaces as
a pydantic ValidationError, which RetryingChatModel already retries with feedback.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import anthropic
from anthropic import AsyncAnthropic

from emap.llm.base import Message, T
from emap.llm.retry import TransientLLMError
from emap.llm.usage import record

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMRefusalError(Exception):
    """A safety classifier declined the request. Permanent: never retried."""


class LLMOutputTruncatedError(Exception):
    """The reply hit max_tokens before completing. Permanent: raise max_tokens instead."""


def _is_transient(exc: anthropic.APIStatusError) -> bool:
    return exc.status_code == 429 or exc.status_code >= 500  # includes 529 (overloaded)


class AnthropicChatModel:
    def __init__(
        self,
        client: AsyncAnthropic,
        model: str,
        max_tokens: int = 16000,
        fallbacks: bool = True,
    ) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._fallbacks = fallbacks

    async def generate_structured(self, messages: Sequence[Message], schema: type[T]) -> T:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        request: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": [
                {"role": m.role, "content": m.content} for m in messages if m.role != "system"
            ],
            "output_format": schema,
        }
        if system:
            request["system"] = system
        if self._fallbacks:
            # A declined request is re-run server-side on the fallback Anthropic recommends.
            request["betas"] = [FALLBACK_BETA]
            request["fallbacks"] = "default"

        try:
            response = await self._client.beta.messages.parse(**request)
        except (anthropic.APIConnectionError, anthropic.APITimeoutError) as exc:
            raise TransientLLMError(f"connection problem: {type(exc).__name__}") from exc
        except anthropic.APIStatusError as exc:
            if _is_transient(exc):
                raise TransientLLMError(f"HTTP {exc.status_code}") from exc
            raise  # 400/401/403/404: retrying cannot help

        record(response.usage.input_tokens, response.usage.output_tokens)

        if response.stop_reason == "refusal":
            category = response.stop_details.category if response.stop_details else None
            raise LLMRefusalError(f"request declined (category: {category})")
        if response.stop_reason == "max_tokens":
            raise LLMOutputTruncatedError(f"reply truncated at {self._max_tokens} tokens")
        if response.parsed_output is None:
            raise ValueError("model returned no structured output")
        return response.parsed_output  # type: ignore[no-any-return]
