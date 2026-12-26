"""Session-level model egress policy, shared by foreground and auxiliary calls."""

import ipaddress
import os
from collections.abc import Mapping
from dataclasses import replace
from typing import Literal
from urllib.parse import urlsplit

import httpx

from character.memory_llm import MemoryLlmConfig
from inference.context_budget import CONTEXT_SAFETY_MARGIN_TOKENS, InputBudgetError
from inference.token_counting import text_token_counter
from infra.environment import ConfigurationError, read_bool


class ModelHistoryScope:
    """A retained fact does not by itself authorize its source dialogue."""

    def __init__(self, session):
        self.session_id = session.get("id")
        self.has_parent = bool(session.get("source_session_id"))
        self.inherited = {
            (turn.get("session_id"), turn["id"])
            for turn in session.get("baseline", {}).get("history", ())
        }

    def includes_source(self, item):
        source = item.get("source_session_id")
        if not source:
            return not self.has_parent
        return source == self.session_id or (source, item.get("source_turn_id")) in self.inherited

    def relationship(self, record):
        if self.includes_source(record):
            return record
        return {key: record[key] for key in ("stage", "summary", "origin", "dimensions") if key in record}

    def text_only(self, memory):
        return memory.get("origin") in {"shared", "user"} or not self.includes_source(memory)


class LocalOnlyPolicyError(ValueError):
    def __init__(self, service: Literal["模型", "原作资料检索"] = "模型"):
        self.code = "local_model_required" if service == "模型" else "local_search_required"
        super().__init__(f"此会话仅允许本地{service}；请配置本地{service}服务后重试")


def is_local_only(session):
    return session.get('network_policy', session.get('baseline', {}).get('network_policy')) == 'local_only'


def local_endpoint_allowed(url):
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username or parsed.password:
            return False
        port = parsed.port or (443 if parsed.scheme == 'https' else 80)
        host = parsed.hostname.lower()
        if host == 'localhost':
            return True
        try:
            if ipaddress.ip_address(host).is_loopback:
                return True
        except ValueError:
            pass
        # Explicit administrator declaration of self-hosted services; no DNS/private-IP guesses.
        for entry in os.getenv('LOCAL_MODEL_ALLOWED_ORIGINS', '').split(','):
            candidate = urlsplit(entry.strip())
            if candidate.path not in {'', '/'} or candidate.query or candidate.fragment or candidate.username or candidate.password:
                continue
            if (candidate.scheme, candidate.hostname, candidate.port or (443 if candidate.scheme == 'https' else 80)) == (parsed.scheme, host, port):
                return True
    except (TypeError, ValueError):
        return False
    return False


def chat_task_config(
    task: Literal["RELATIONSHIP", "SUMMARY"], env: Mapping[str, str] | None = None,
) -> MemoryLlmConfig:
    """Resolve an enabled task without forwarding credentials to a different provider."""
    env = os.environ if env is None else env
    prefix = f"{task}_LLM_"
    settings = {
        field: env.get(prefix + field, "").strip()
        for field in ("BASE_URL", "MODEL", "API_KEY", "CONTEXT_WINDOW_TOKENS")
    }
    if not any(settings.values()):
        return MemoryLlmConfig.from_env({**env, "MEMORY_LLM_ENABLED": "true"})
    if not settings["BASE_URL"] or not settings["MODEL"]:
        raise ValueError(f"Configure both {prefix}BASE_URL and {prefix}MODEL")

    config = MemoryLlmConfig.from_env({
        "MEMORY_LLM_ENABLED": "true",
        **{"MEMORY_LLM_" + field: value for field, value in settings.items()},
        **{key: env[key] for key in ("MEMORY_LLM_TIMEOUT", "MEMORY_LLM_CONFIDENCE_THRESHOLD") if key in env},
    })
    return replace(config, bypass_proxy=local_endpoint_allowed(config.base_url))


def creative_summary_status(session, *, background, env=None):
    """Share the writer's policy across automatic admission, manual requests and the UI."""
    env = os.environ if env is None else env
    try:
        if not background or not read_bool(env, "SUMMARY_LLM_ENABLED"):
            return "disabled"
        config = chat_task_config("SUMMARY", env)
    except (ValueError, ConfigurationError):
        return "unavailable"
    if is_local_only(session) and not local_endpoint_allowed(config.base_url):
        return "local_only"
    return "ready"


def chat_task_error_type(error: Exception) -> str:
    """Keep provider status useful without exposing the URL, body or credentials."""
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTPStatusError status={error.response.status_code}"
    return type(error).__name__


def chat_task_messages(config: MemoryLlmConfig, instruction: str, payload: str, *, max_tokens: int):
    """Budget the exact auxiliary request against its writer, independent of the chat model."""
    messages = [{"role": "system", "content": instruction}, {"role": "user", "content": payload}]
    if config.context_window_tokens:
        count = text_token_counter("openai_compat", config.base_url, config.model)
        required = sum(count(item["content"]) + 4 for item in messages)
        if required + max_tokens + CONTEXT_SAFETY_MARGIN_TOKENS > config.context_window_tokens:
            raise InputBudgetError("Chat task exceeds model context budget")
    elif len(payload) > config.max_input_chars:
        raise InputBudgetError("Chat task exceeds input budget")
    return messages


def require_local_endpoint(session, url, *, service="模型"):
    if is_local_only(session) and not local_endpoint_allowed(url):
        raise LocalOnlyPolicyError(service)


def require_local_provider(session, context):
    if not is_local_only(session) or context.provider_name == 'transformers_peft':
        return
    if context.provider_name == 'vllm':
        return  # Check actual load-balancer endpoints after obtaining its client.
    require_local_endpoint(session, getattr(context.provider, 'base_url', ''))
