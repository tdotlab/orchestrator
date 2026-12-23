from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import copy
from email.utils import parsedate_to_datetime
import http.client
import json
import re
import time
from typing import Any, Callable, Mapping, Protocol
import urllib.error
import urllib.request
import uuid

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


# 529 is Anthropic's "overloaded".
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504, 529}

# Replies are not streamed, so nothing arrives until the model has finished thinking.
# A short limit gives up on a slow reply that is still billed, and then pays for a retry.
DEFAULT_TIMEOUT_S = 600.0

# Room for thinking on top of ModelSpec.max_output_tokens. Providers count thinking against
# the output limit, so without it a long think leaves nothing for the answer or the plan.
_THINKING_HEADROOM: dict[ReasoningEffort, int] = {
    ReasoningEffort.NONE: 0,
    ReasoningEffort.LOW: 1024,
    ReasoningEffort.MEDIUM: 4096,
    ReasoningEffort.HIGH: 10000,
    ReasoningEffort.MAX: 24000,
}

_REFUSAL_REASONS = {"refusal", "content_filter"}


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """urllib repeats a redirected POST as a GET and sends the API key along, even to another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None


_OPENER = urllib.request.build_opener(_NoRedirects)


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
        with _OPENER.open(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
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
    except (OSError, http.client.HTTPException) as exc:
        # OSError covers URLError, timeouts and a connection dropped halfway through a reply.
        raise ProviderError(
            provider=provider,
            message=f"Network error: {exc or type(exc).__name__}",
            retryable=True,
        ) from exc
    latency_ms = (time.perf_counter() - t0) * 1000.0
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProviderError(
            provider=provider,
            message=f"Invalid JSON response: {exc}",
            retryable=False,
        ) from exc
    if not isinstance(data, dict):
        raise ProviderError(
            provider=provider,
            message=f"Expected a JSON object, got {type(data).__name__}.",
            retryable=False,
        )
    return data, latency_ms


def _raise_error_body(provider: str, data: dict[str, Any]) -> None:
    """Some gateways (OpenRouter among them) answer HTTP 200 with the failure in the body."""
    error = data.get("error")
    if not error:
        return
    detail = error if isinstance(error, dict) else {"message": str(error)}
    raw_code = detail.get("code")
    code = int(raw_code) if str(raw_code).isdigit() else None
    raise ProviderError(
        provider=provider,
        message=str(detail.get("message") or error),
        status_code=code,
        retryable=code in _RETRYABLE_STATUS_CODES,
    )


def _raise_refusal(provider: str, stop_reason: str) -> None:
    if stop_reason in _REFUSAL_REASONS:
        raise ProviderError(
            provider=provider,
            message=f"The model declined this request (stop reason: {stop_reason}).",
            retryable=False,
        )


class OpenAICompatibleAdapter:
    """Adapter for OpenAI Chat Completions and OpenAI-compatible APIs (OpenRouter, vLLM)."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        provider_name: str = "openai",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.provider_name = provider_name
        self.timeout_s = timeout_s
        self.extra_headers = dict(extra_headers or {})

    @staticmethod
    def _wire_arguments(tc: ToolCall) -> str:
        # Several compatible servers parse the arguments in the history and refuse the whole
        # request when they are broken. The tool result already says what was wrong with them.
        if tc.parse_error:
            return "{}"
        if tc.raw_arguments and tc.raw_arguments.strip():
            return tc.raw_arguments
        return json.dumps(tc.arguments)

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
                                "arguments": self._wire_arguments(tc),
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
            "max_completion_tokens": (
                request.spec.max_output_tokens + _THINKING_HEADROOM[request.spec.reasoning_effort]
            ),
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
        _raise_error_body(self.provider_name, data)
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(
                provider=self.provider_name,
                message="Response contained no choices.",
                retryable=False,
            )
        choice = choices[0]
        stop_reason = str(choice.get("finish_reason") or "stop")
        _raise_refusal(self.provider_name, stop_reason)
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
                    # Some compatible servers send no id; two blank ones would collide.
                    id=str(raw_tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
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
            stop_reason=stop_reason,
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


# Claude models up to 4.6 take a fixed thinking budget. Every later one answers it with an
# error, takes `adaptive` thinking plus an effort level instead, and refuses a temperature.
_CLAUDE_VERSION = re.compile(
    r"claude-(?:(?:opus|sonnet|haiku)-)?(\d{1,2})(?:[-.](\d{1,2}))?(?!\d)", re.IGNORECASE
)


def _takes_thinking_budget(model: str) -> bool:
    match = _CLAUDE_VERSION.search(model)
    if match is None:
        return False
    return (int(match.group(1)), int(match.group(2) or 0)) <= (4, 6)


_THINKING_TYPES = ("thinking", "redacted_thinking")


class AnthropicMessagesAdapter:
    """Adapter for the Anthropic /v1/messages API with explicit prompt-cache breakpoints."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.anthropic.com/v1",
        anthropic_version: str = "2023-06-01",
        timeout_s: float = DEFAULT_TIMEOUT_S,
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
                if not msg.content.strip():
                    # The API refuses blank text blocks.
                    idx += 1
                    continue
                blocks: list[dict[str, Any]] = [{"type": "text", "text": msg.content}]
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
                    # The API checks that thinking comes back unchanged and in its place, so a
                    # reply that mixed it with text or tool calls is replayed as it arrived.
                    replay = msg.provider_state.get("content_blocks")
                    if isinstance(replay, list):
                        blocks = copy.deepcopy(replay)
                    else:
                        blocks = [
                            dict(tb)
                            for tb in msg.provider_state["thinking_blocks"]
                            if isinstance(tb, dict)
                        ]

                if not any(b.get("type") not in _THINKING_TYPES for b in blocks):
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

                # Thinking cannot carry a cache marker, and a turn with nothing but thinking (or
                # nothing at all) is refused, so an empty reply is left out of the request.
                visible = [b for b in blocks if b.get("type") not in _THINKING_TYPES]
                if not visible:
                    idx += 1
                    continue
                if idx in selected_breakpoints:
                    visible[-1]["cache_control"] = {"type": "ephemeral"}

                if wire_messages and wire_messages[-1]["role"] == "assistant":
                    wire_messages[-1]["content"].extend(blocks)
                else:
                    wire_messages.append({"role": "assistant", "content": blocks})
                idx += 1
                continue

            idx += 1

        effort = request.spec.reasoning_effort
        budget = _THINKING_HEADROOM[effort]
        max_tokens = request.spec.max_output_tokens + budget
        fixed_budget = _takes_thinking_budget(request.spec.model)
        thinking_config: dict[str, Any] | None = None
        if effort != ReasoningEffort.NONE:
            thinking_config = (
                {"type": "enabled", "budget_tokens": budget} if fixed_budget else {"type": "adaptive"}
            )

        payload: dict[str, Any] = {
            "model": request.spec.model,
            "system": system_blocks,
            "messages": wire_messages,
            "max_tokens": max_tokens,
        }
        if thinking_config is not None:
            payload["thinking"] = thinking_config
            if not fixed_budget:
                payload["output_config"] = {"effort": effort.value}
        elif request.spec.temperature is not None and fixed_budget:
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
        _raise_error_body("anthropic", data)
        stop_reason = str(data.get("stop_reason") or "end_turn")
        _raise_refusal("anthropic", stop_reason)
        content_blocks = [b for b in data.get("content") or [] if isinstance(b, dict)]
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        thinking_blocks: list[dict[str, Any]] = []
        thinking_chars = 0

        for position, block in enumerate(content_blocks, start=1):
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text") or ""))
            elif btype in _THINKING_TYPES:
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
                if stop_reason == "max_tokens" and position == len(content_blocks):
                    # Cut off mid-call: what arrived can parse and still be half a file.
                    parse_err = "The reply was cut off by the output limit before this call was complete."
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

        provider_state = None
        if thinking_blocks:
            replay = [
                {**b, "input": {}} if b.get("type") == "tool_use" and not isinstance(b.get("input"), dict) else b
                for b in content_blocks
                if b.get("type") != "text" or b.get("text")
            ]
            provider_state = {
                "provider": "anthropic",
                "thinking_blocks": thinking_blocks,
                "content_blocks": replay,
            }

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
            stop_reason=stop_reason,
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
