from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import time
from typing import Any, Callable, Mapping, Protocol
import urllib.error
import urllib.request

from orchestrator.types import (
    Message,
    ModelSpec,
    ReasoningEffort,
    ToolCall,
    ToolDef,
    UsageStats,
)


@dataclass(frozen=True)
class CompletionRequest:
    spec: ModelSpec
    system_prompt: str
    messages: tuple[Message, ...]
    tools: tuple[ToolDef, ...] = ()
    cache_breakpoints: tuple[int, ...] = ()


@dataclass(frozen=True)
class CompletionResponse:
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: UsageStats = UsageStats()
    provider_state: dict[str, Any] | None = None
    stop_reason: str = "end_turn"


class ProviderError(Exception):
    def __init__(
        self,
        provider: str,
        message: str,
        status_code: int | None = None,
        retryable: bool = False,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after_s = retry_after_s


class ModelAdapter(Protocol):
    def complete(self, request: CompletionRequest) -> CompletionResponse: ...


class CallableAdapter:
    """Wrap a simple Python callable as a ModelAdapter."""

    def __init__(self, fn: Callable[[CompletionRequest], CompletionResponse]) -> None:
        self._fn = fn

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        return self._fn(request)


class ProviderRouter:
    """Route CompletionRequests to the adapter registered for request.spec.provider."""

    def __init__(self, adapters: Mapping[str, ModelAdapter]) -> None:
        self._adapters = dict(adapters)

    def register(self, provider: str, adapter: ModelAdapter) -> None:
        self._adapters[provider] = adapter

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        adapter = self._adapters.get(request.spec.provider)
        if adapter is None:
            raise ProviderError(
                provider=request.spec.provider,
                message=f"No adapter registered for provider '{request.spec.provider}'.",
                retryable=False,
            )
        return adapter.complete(request)


_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    raw = header_value.strip()
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except Exception:
        return None


def _http_post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    provider: str,
    timeout_s: float,
) -> tuple[dict[str, Any], float]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            err_body = str(exc)
        retry_after_header = exc.headers.get("Retry-After") if exc.headers else None
        raise ProviderError(
            provider=provider,
            message=f"HTTP {exc.code}: {err_body}",
            status_code=exc.code,
            retryable=exc.code in _RETRYABLE_STATUS_CODES,
            retry_after_s=_parse_retry_after(retry_after_header),
        ) from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise ProviderError(
            provider=provider,
            message=f"Network error: {exc}",
            retryable=True,
        ) from exc
    latency_ms = (time.perf_counter() - t0) * 1000.0
    try:
        return json.loads(raw), latency_ms
    except json.JSONDecodeError as exc:
        raise ProviderError(
            provider=provider,
            message=f"Invalid JSON response: {exc}",
            retryable=False,
        ) from exc


class OpenAICompatibleAdapter:
    """Adapter for OpenAI Chat Completions and OpenAI-compatible APIs (OpenRouter, vLLM)."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        provider_name: str = "openai",
        timeout_s: float = 60.0,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.provider_name = provider_name
        self.timeout_s = timeout_s
        self.extra_headers = dict(extra_headers or {})

    def build_payload(self, request: CompletionRequest) -> dict[str, Any]:
        wire_messages: list[dict[str, Any]] = [
            {"role": "system", "content": request.system_prompt}
        ]
        for msg in request.messages:
            if msg.role == "system":
                wire_messages.append({"role": "system", "content": msg.content})
            elif msg.role == "user":
                wire_messages.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                entry: dict[str, Any] = {"role": "assistant"}
                entry["content"] = msg.content if msg.content else (None if msg.tool_calls else "")
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": (
                                    tc.raw_arguments
                                    if tc.raw_arguments is not None
                                    else json.dumps(tc.arguments)
                                ),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                if (
                    msg.provider_state
                    and msg.provider_state.get("provider") == self.provider_name
                    and isinstance(msg.provider_state.get("extra_fields"), dict)
                ):
                    for k, v in msg.provider_state["extra_fields"].items():
                        if k not in entry:
                            entry[k] = v
                wire_messages.append(entry)
            elif msg.role == "tool":
                wire_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "",
                        "content": msg.content,
                    }
                )

        payload: dict[str, Any] = {
            "model": request.spec.model,
            "messages": wire_messages,
            "max_completion_tokens": request.spec.max_output_tokens,
        }
        if request.spec.temperature is not None:
            payload["temperature"] = request.spec.temperature

        if request.spec.reasoning_effort != ReasoningEffort.NONE:
            effort = request.spec.reasoning_effort.value
            if request.spec.reasoning_effort == ReasoningEffort.MAX:
                effort = "high"
            payload["reasoning_effort"] = effort

        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in request.tools
            ]

        return payload

    def parse_response(
        self,
        data: dict[str, Any],
        spec: ModelSpec,
        latency_ms: float = 0.0,
    ) -> CompletionResponse:
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(
                provider=self.provider_name,
                message="Response contained no choices.",
                retryable=False,
            )
        choice = choices[0]
        message = choice.get("message") or {}

        raw_content = message.get("content")
        if raw_content is None:
            text_content = ""
        elif isinstance(raw_content, str):
            text_content = raw_content
        elif isinstance(raw_content, list):
            parts = [
                part.get("text", "")
                for part in raw_content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            text_content = "".join(parts)
        else:
            text_content = str(raw_content)

        parsed_tool_calls: list[ToolCall] = []
        for raw_tc in message.get("tool_calls") or []:
            fn = raw_tc.get("function") or {}
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                args = raw_args
                raw_args_str = json.dumps(raw_args)
                parse_err = None
            else:
                raw_args_str = raw_args if isinstance(raw_args, str) else ""
                if not raw_args_str.strip():
                    args = {}
                    parse_err = None
                else:
                    try:
                        loaded = json.loads(raw_args_str)
                        if isinstance(loaded, dict):
                            args = loaded
                            parse_err = None
                        else:
                            args = {}
                            parse_err = f"Expected JSON object for tool arguments, got {type(loaded).__name__}."
                    except json.JSONDecodeError as exc:
                        args = {}
                        parse_err = f"Invalid JSON arguments: {exc}"

            parsed_tool_calls.append(
                ToolCall(
                    id=str(raw_tc.get("id") or ""),
                    name=str(fn.get("name") or ""),
                    arguments=args,
                    raw_arguments=raw_args_str,
                    parse_error=parse_err,
                )
            )

        usage_raw = data.get("usage") or {}
        prompt_details = usage_raw.get("prompt_tokens_details") or {}
        completion_details = usage_raw.get("completion_tokens_details") or {}
        usage = UsageStats(
            input_tokens=int(usage_raw.get("prompt_tokens") or 0),
            cached_input_tokens=int(prompt_details.get("cached_tokens") or 0),
            output_tokens=int(usage_raw.get("completion_tokens") or 0),
            reasoning_tokens=int(completion_details.get("reasoning_tokens") or 0),
            latency_ms=latency_ms,
        )

        return CompletionResponse(
            content=text_content,
            tool_calls=tuple(parsed_tool_calls),
            usage=usage,
            provider_state=None,
            stop_reason=str(choice.get("finish_reason") or "stop"),
        )

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        payload = self.build_payload(request)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            **self.extra_headers,
        }
        data, latency_ms = _http_post_json(
            url=f"{self.base_url}/chat/completions",
            headers=headers,
            payload=payload,
            provider=self.provider_name,
            timeout_s=self.timeout_s,
        )
        return self.parse_response(data, request.spec, latency_ms=latency_ms)


_ANTHROPIC_THINKING_BUDGETS: dict[ReasoningEffort, int] = {
    ReasoningEffort.LOW: 1024,
    ReasoningEffort.MEDIUM: 4096,
    ReasoningEffort.HIGH: 10000,
    ReasoningEffort.MAX: 24000,
}


class AnthropicMessagesAdapter:
    """Adapter for the Anthropic /v1/messages API with explicit prompt-cache breakpoints."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.anthropic.com/v1",
        anthropic_version: str = "2023-06-01",
        timeout_s: float = 60.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.anthropic_version = anthropic_version
        self.timeout_s = timeout_s

    def build_payload(self, request: CompletionRequest) -> dict[str, Any]:
        # Budget cache_control blocks (max 4 per Anthropic request):
        # 1 for system, up to 1 for last tool, up to 2 for message breakpoints.
        system_blocks: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": request.system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ]

        max_msg_breakpoints = 2
        selected_breakpoints = set(request.cache_breakpoints[-max_msg_breakpoints:])

        wire_messages: list[dict[str, Any]] = []
        idx = 0
        msgs = request.messages
        while idx < len(msgs):
            msg = msgs[idx]
            if msg.role == "tool":
                # Coalesce consecutive tool results into a single user message.
                tool_blocks: list[dict[str, Any]] = []
                hit_breakpoint = False
                while idx < len(msgs) and msgs[idx].role == "tool":
                    t_msg = msgs[idx]
                    if idx in selected_breakpoints:
                        hit_breakpoint = True
                    tool_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": t_msg.tool_call_id or "",
                            "content": t_msg.content,
                            "is_error": bool(t_msg.is_error),
                        }
                    )
                    idx += 1
                if hit_breakpoint and tool_blocks:
                    tool_blocks[-1]["cache_control"] = {"type": "ephemeral"}
                if wire_messages and wire_messages[-1]["role"] == "user":
                    wire_messages[-1]["content"].extend(tool_blocks)
                else:
                    wire_messages.append({"role": "user", "content": tool_blocks})
                continue

            if msg.role in ("user", "system"):
                blocks: list[dict[str, Any]] = [{"type": "text", "text": msg.content or ""}]
                if idx in selected_breakpoints:
                    blocks[-1]["cache_control"] = {"type": "ephemeral"}
                if wire_messages and wire_messages[-1]["role"] == "user":
                    wire_messages[-1]["content"].extend(blocks)
                else:
                    wire_messages.append({"role": "user", "content": blocks})
                idx += 1
                continue

            if msg.role == "assistant":
                blocks = []
                if (
                    msg.provider_state
                    and msg.provider_state.get("provider") == "anthropic"
                    and isinstance(msg.provider_state.get("thinking_blocks"), list)
                ):
                    for tb in msg.provider_state["thinking_blocks"]:
                        if isinstance(tb, dict):
                            blocks.append(dict(tb))

                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})

                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )

                if not blocks:
                    blocks.append({"type": "text", "text": ""})

                if idx in selected_breakpoints:
                    # Prefer placing cache_control on the last non-thinking block if possible.
                    target = blocks[-1]
                    for b in reversed(blocks):
                        if b.get("type") not in ("thinking", "redacted_thinking"):
                            target = b
                            break
                    target["cache_control"] = {"type": "ephemeral"}

                wire_messages.append({"role": "assistant", "content": blocks})
                idx += 1
                continue

            idx += 1

        max_tokens = request.spec.max_output_tokens
        thinking_config: dict[str, Any] | None = None
        if request.spec.reasoning_effort != ReasoningEffort.NONE:
            budget = _ANTHROPIC_THINKING_BUDGETS[request.spec.reasoning_effort]
            max_tokens = max(max_tokens, budget + 1024)
            thinking_config = {"type": "enabled", "budget_tokens": budget}

        payload: dict[str, Any] = {
            "model": request.spec.model,
            "system": system_blocks,
            "messages": wire_messages,
            "max_tokens": max_tokens,
        }
        if thinking_config is not None:
            payload["thinking"] = thinking_config
        elif request.spec.temperature is not None:
            payload["temperature"] = request.spec.temperature

        if request.tools:
            tools_payload = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                }
                for tool in request.tools
            ]
            tools_payload[-1]["cache_control"] = {"type": "ephemeral"}
            payload["tools"] = tools_payload

        return payload

    def parse_response(
        self,
        data: dict[str, Any],
        spec: ModelSpec,
        latency_ms: float = 0.0,
    ) -> CompletionResponse:
        content_blocks = data.get("content") or []
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        thinking_blocks: list[dict[str, Any]] = []
        thinking_chars = 0

        for block in content_blocks:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text") or ""))
            elif btype in ("thinking", "redacted_thinking"):
                thinking_blocks.append(block)
                thinking_chars += len(str(block.get("thinking") or ""))
            elif btype == "tool_use":
                raw_input = block.get("input")
                if isinstance(raw_input, dict):
                    args = raw_input
                    parse_err = None
                    raw_str = json.dumps(raw_input)
                else:
                    args = {}
                    parse_err = f"Expected dict input for Anthropic tool_use, got {type(raw_input).__name__}."
                    raw_str = str(raw_input)
                tool_calls.append(
                    ToolCall(
                        id=str(block.get("id") or ""),
                        name=str(block.get("name") or ""),
                        arguments=args,
                        raw_arguments=raw_str,
                        parse_error=parse_err,
                    )
                )

        usage_raw = data.get("usage") or {}
        raw_in = int(usage_raw.get("input_tokens") or 0)
        cache_read = int(usage_raw.get("cache_read_input_tokens") or 0)
        cache_create = int(usage_raw.get("cache_creation_input_tokens") or 0)
        total_in = raw_in + cache_read + cache_create
        reasoning_tokens = int(usage_raw.get("reasoning_tokens") or (thinking_chars // 4))

        provider_state = (
            {"provider": "anthropic", "thinking_blocks": thinking_blocks}
            if thinking_blocks
            else None
        )

        return CompletionResponse(
            content="".join(text_parts),
            tool_calls=tuple(tool_calls),
            usage=UsageStats(
                input_tokens=total_in,
                cached_input_tokens=cache_read,
                output_tokens=int(usage_raw.get("output_tokens") or 0),
                reasoning_tokens=reasoning_tokens,
                latency_ms=latency_ms,
            ),
            provider_state=provider_state,
            stop_reason=str(data.get("stop_reason") or "end_turn"),
        )

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        payload = self.build_payload(request)
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": self.anthropic_version,
        }
        if self.api_key.startswith("sk-ant-oat"):
            headers["Authorization"] = f"Bearer {self.api_key}"
            headers["anthropic-beta"] = "oauth-2025-04-20"
        else:
            headers["x-api-key"] = self.api_key
        base = self.base_url.rstrip("/")
        messages_url = f"{base}/messages" if base.endswith("/v1") else f"{base}/v1/messages"
        data, latency_ms = _http_post_json(
            url=messages_url,
            headers=headers,
            payload=payload,
            provider="anthropic",
            timeout_s=self.timeout_s,
        )
        return self.parse_response(data, request.spec, latency_ms=latency_ms)
