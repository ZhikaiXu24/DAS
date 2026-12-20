"""OpenAI-compatible clients for survey writing and image generation."""

import base64
import os
from urllib.parse import urlsplit
import time
import random
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional

import requests
from openai import OpenAI

from das_method.config import get_config_value, get_env_or_config_value


class ModelConfigurationError(RuntimeError):
    """The endpoint rejected the request and retrying it will not help."""


def get_model_client_config_value(path: str, default: Any = None, required: bool = False) -> Any:
    """Read config from the model_clients.* namespace."""
    env_names = {
        "base_url": "SURVEY_LLM_BASE_URL",
        "api_key": "SURVEY_LLM_API_KEY",
        "model_name": "SURVEY_LLM_MODEL_NAME",
    }
    if path in env_names:
        return get_env_or_config_value(
            env_names[path],
            f"model_clients.{path}",
            default,
            required=required,
        )
    return get_config_value(f"model_clients.{path}", default, required=required)
# Text LLM API configuration

LLM_BASE_URL = str(get_model_client_config_value("base_url", required=True))
LLM_API_KEY = str(get_model_client_config_value("api_key", required=True))
LLM_MODEL_NAME = str(get_model_client_config_value("model_name", required=True))

LLM_PROFILE = os.getenv("SURVEY_LLM_PROFILE", "standard").strip().lower()
if LLM_PROFILE not in {"standard", "minimal", "qwen"}:
    raise ValueError("SURVEY_LLM_PROFILE must be standard, minimal or qwen")

LLM_TIMEOUT = int(get_model_client_config_value("timeout", 600))
LLM_DEFAULT_RETRIES = int(get_model_client_config_value("retries", 3))
LLM_RETRY_SLEEP_BASE_SECONDS = float(get_model_client_config_value("retry_sleep_base_seconds", 5))


LLM_THINKING_MAX_TOKENS = int(get_config_value("llm_generation.thinking.max_tokens", 32768))
LLM_THINKING_TEMPERATURE = float(get_config_value("llm_generation.thinking.temperature", 0.6))
LLM_THINKING_TOP_P = float(get_config_value("llm_generation.thinking.top_p", 0.95))
LLM_THINKING_PRESENCE_PENALTY = float(get_config_value("llm_generation.thinking.presence_penalty", 0.0))
LLM_THINKING_TOP_K = int(get_config_value("llm_generation.thinking.top_k", 20))
LLM_THINKING_ENABLE_THINKING = bool(get_config_value("llm_generation.thinking.enable_thinking", True))


LLM_NON_THINKING_MAX_TOKENS = int(get_config_value("llm_generation.non_thinking.max_tokens", 32768))
LLM_NON_THINKING_TEMPERATURE = float(get_config_value("llm_generation.non_thinking.temperature", 0.7))
LLM_NON_THINKING_TOP_P = float(get_config_value("llm_generation.non_thinking.top_p", 0.8))
LLM_NON_THINKING_PRESENCE_PENALTY = float(get_config_value("llm_generation.non_thinking.presence_penalty", 1.5))
LLM_NON_THINKING_TOP_K = int(get_config_value("llm_generation.non_thinking.top_k", 20))
LLM_NON_THINKING_ENABLE_THINKING = bool(get_config_value("llm_generation.non_thinking.enable_thinking", False))


@lru_cache(maxsize=16)
def get_llm_client(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: Optional[int] = None,
) -> OpenAI:
    """Return a cached OpenAI-compatible client."""
    return OpenAI(
        base_url=base_url or LLM_BASE_URL,
        api_key=api_key or LLM_API_KEY,
        max_retries=0,
        timeout=LLM_TIMEOUT if timeout is None else timeout,
    )


def build_extra_body(*, enable_thinking: bool) -> Dict[str, Any]:
    """Build provider-specific request parameters for thinking control."""
    if enable_thinking:
        return {
            "top_k": LLM_THINKING_TOP_K,
            "chat_template_kwargs": {
                "enable_thinking": LLM_THINKING_ENABLE_THINKING
            },
        }

    return {
        "top_k": LLM_NON_THINKING_TOP_K,
        "chat_template_kwargs": {
            "enable_thinking": LLM_NON_THINKING_ENABLE_THINKING
        },
    }


def _extract_stream_text(stream_response: Iterable[Any]) -> str:
    """Collect streamed chat completion chunks into plain text."""
    output = ""
    for chunk in stream_response:
        try:
            delta = chunk.choices[0].delta
            if delta is not None and delta.content is not None:
                output += delta.content
        except Exception:
            continue
    return output


def call_llm(
    messages: List[Dict[str, str]],
    *,
    enable_thinking: bool,
    retries: Optional[int] = None,
    retry_sleep_base_seconds: Optional[float] = None,
    stream: bool = False,
    return_response: bool = False,
    error_prefix: str = "LLM API Error",
) -> Any:
    """Apply the selected profile and sampling defaults for the requested writing stage."""
    if not messages:
        raise ValueError("messages must be a non-empty list")

    client = get_llm_client()
    retry_count = LLM_DEFAULT_RETRIES if retries is None else int(retries)
    if retry_count < 1:
        raise ValueError("retries must be >= 1")

    sleep_base = (
        LLM_RETRY_SLEEP_BASE_SECONDS
        if retry_sleep_base_seconds is None
        else float(retry_sleep_base_seconds)
    )

    if enable_thinking:
        request_kwargs: Dict[str, Any] = {
            "model": LLM_MODEL_NAME,
            "messages": messages,
            "max_tokens": LLM_THINKING_MAX_TOKENS,
            "temperature": LLM_THINKING_TEMPERATURE,
            "top_p": LLM_THINKING_TOP_P,
            "presence_penalty": LLM_THINKING_PRESENCE_PENALTY,
            "extra_body": build_extra_body(enable_thinking=True),
        }
    else:
        request_kwargs = {
            "model": LLM_MODEL_NAME,
            "messages": messages,
            "max_tokens": LLM_NON_THINKING_MAX_TOKENS,
            "temperature": LLM_NON_THINKING_TEMPERATURE,
            "top_p": LLM_NON_THINKING_TOP_P,
            "presence_penalty": LLM_NON_THINKING_PRESENCE_PENALTY,
            "extra_body": build_extra_body(enable_thinking=False),
        }

    if LLM_PROFILE == "minimal":
        request_kwargs = {"model": LLM_MODEL_NAME, "messages": messages}
    elif LLM_PROFILE == "standard":
        request_kwargs.pop("extra_body")

    if stream:
        request_kwargs["stream"] = True

    for attempt in range(1, retry_count + 1):
        try:
            response = client.chat.completions.create(**request_kwargs)

            if return_response and not stream:
                return response

            if stream:
                text = _extract_stream_text(response).strip()
                if not text:
                    raise RuntimeError("LLM stream response is empty")
                return text

            content = response.choices[0].message.content
            if content is None:
                raise RuntimeError("LLM response content is None")

            text = content.strip()
            if not text:
                raise RuntimeError("LLM response content is empty")

            return text

        except Exception as exc:
            error_text = str(exc)
            status = getattr(exc, "status_code", None)
            detail = f"HTTP {status}" if status else type(exc).__name__
            print(f"{error_prefix} (attempt {attempt}/{retry_count}): {detail}")
            if status in (400, 401, 403, 404, 422):
                raise ModelConfigurationError(f"{error_prefix}: {detail}. Check the endpoint, model, key and profile.") from None

            # Recreate the client after transient server failures.
            if (
                "500" in error_text
                or "Internal Server Error" in error_text
                or "502" in error_text
                or "503" in error_text
                or "timeout" in error_text.lower()
                or "temporarily unavailable" in error_text.lower()
                or "max requests" in error_text.lower()
            ):
                try:
                    get_llm_client.cache_clear()
                    client = get_llm_client()
                except Exception:
                    pass

            if attempt >= retry_count:
                raise RuntimeError(
                    f"{error_prefix} failed after {retry_count} attempt(s)"
                ) from None

            sleep_seconds = min(
                180,
                sleep_base * (2 ** min(attempt - 1, 6)) + random.uniform(1.0, 8.0),
            )
            print(f"   ⏳ Retry after {sleep_seconds:.1f}s ...")
            time.sleep(sleep_seconds)

    raise RuntimeError(f"{error_prefix} failed before receiving a response")


def call_llm_with_thinking(messages: List[Dict[str, str]], **kwargs: Any) -> Any:
    """Call the text LLM with thinking mode enabled."""
    return call_llm(messages, enable_thinking=True, **kwargs)


def call_llm_without_thinking(messages: List[Dict[str, str]], **kwargs: Any) -> Any:
    """Call the text LLM with thinking mode disabled."""
    return call_llm(messages, enable_thinking=False, **kwargs)


# T2I API configuration and calls

_T2I_BASE_URL = str(get_env_or_config_value("SURVEY_T2I_BASE_URL", "t2i_api.base_url", ""))
_T2I_MODEL = str(get_env_or_config_value("SURVEY_T2I_MODEL_NAME", "t2i_api.model_name", ""))
_T2I_API_KEY = str(get_env_or_config_value("SURVEY_T2I_API_KEY", "t2i_api.api_key", ""))
_T2I_DEFAULT_SIZE = str(get_config_value("t2i_api.default_size", "16:9"))

_T2I_TAXONOMY_SIZE = str(
    get_config_value("figure_sizes.taxonomy", "16:9")
)
_T2I_TREND_SIZE = str(
    get_config_value("figure_sizes.trend", "16:9")
)
_T2I_FIGURE3_INTERNAL_ARCH_SIZE = str(
    get_config_value("figure_sizes.figure3_internal_arch", "4:3")
)
_T2I_TIMELINE_SIZE = str(
    get_config_value("figure_sizes.timeline", "4:3")
)

_T2I_TIMEOUT = int(get_config_value("t2i_api.timeout_seconds", 600))


def get_t2i_api_key(api_key: Optional[str] = None) -> str:
    """Return explicit T2I API key or the configured default key."""
    return api_key or _T2I_API_KEY


def get_t2i_default_size(size: Optional[str] = None) -> str:
    """Return explicit T2I size or the configured default size."""
    return size or _T2I_DEFAULT_SIZE


def resolve_t2i_size(
    *,
    prompt_filename: Optional[str] = None,
    output_filename: Optional[str] = None,
    explicit_size: Optional[str] = None,
) -> str:
    """
    Resolve T2I size by fixed DAS figure naming rules.

    Priority:
      1. explicit_size from CLI --size, if provided
      2. exact / prefix filename rules
      3. t2i_api.default_size

    Fixed rules:
      - Figure_taxonomy_prompt.md     / Figure_taxonomy.png -> taxonomy
      - Figure_trend_prompt.md        / Figure_trend.png    -> trend
      - Figure_3.x_T2I_prompt.md      / Figure_3.x.png      -> figure3_internal_arch
      - Figure_timeline_prompt.md     / Figure_timeline.png -> timeline
    """
    if explicit_size:
        return explicit_size

    def _basename(name: Optional[str]) -> str:
        return str(name or "").replace("\\", "/").split("/")[-1]

    prompt_name = _basename(prompt_filename)
    output_name = _basename(output_filename)

    if prompt_name == "Figure_timeline_prompt.md" or output_name == "Figure_timeline.png":
        return _T2I_TIMELINE_SIZE

    if prompt_name.startswith("Figure_3.") or output_name.startswith("Figure_3."):
        return _T2I_FIGURE3_INTERNAL_ARCH_SIZE

    if prompt_name == "Figure_trend_prompt.md" or output_name == "Figure_trend.png":
        return _T2I_TREND_SIZE

    if prompt_name == "Figure_taxonomy_prompt.md" or output_name == "Figure_taxonomy.png":
        return _T2I_TAXONOMY_SIZE

    return _T2I_DEFAULT_SIZE


def generate_image(prompt: str, size: str, api_key: str) -> bytes:
    """Request one image. Only the generation endpoint receives the image key."""
    if not (_T2I_BASE_URL and _T2I_MODEL and api_key):
        raise ValueError("Set SURVEY_T2I_BASE_URL, SURVEY_T2I_MODEL_NAME and SURVEY_T2I_API_KEY")
    # The existing prompts use aspect ratios. Most image APIs expect pixel sizes.
    default_size = "1536x1024" if size in {"16:9", "4:3"} else size
    pixel_size = os.getenv("SURVEY_T2I_SIZE") or default_size
    try:
        response = requests.post(
            _T2I_BASE_URL.rstrip("/") + "/images/generations",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": _T2I_MODEL, "prompt": prompt, "size": pixel_size},
            timeout=_T2I_TIMEOUT,
            allow_redirects=False,
        )
        response.raise_for_status()
        item = response.json()["data"][0]
        if item.get("b64_json"):
            return base64.b64decode(item["b64_json"], validate=True)
        url = item.get("url", "")
        parsed = urlsplit(url)
        if parsed.scheme in {"http", "https"} and parsed.hostname and not parsed.username:
            download = requests.get(url, timeout=_T2I_TIMEOUT)
            download.raise_for_status()
            return download.content
    except requests.RequestException as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        detail = f"HTTP {status}" if status else type(exc).__name__
        raise RuntimeError(f"Image API request failed ({detail})") from None
    except (AttributeError, KeyError, IndexError, ValueError, TypeError):
        pass
    raise ValueError("Expected data[0].b64_json or data[0].url from the image API")
