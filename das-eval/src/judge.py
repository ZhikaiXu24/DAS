"""Shared judge transport and JSON helpers. Metric-specific scoring stays local."""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from mimetypes import guess_type
from pathlib import Path
from typing import Any, Dict, Optional

from .config import judge_key


def chat_options(temperature, max_tokens, *, sdk=False):
    """Preserve the original sampling defaults unless the model requires minimal requests."""
    profile = os.getenv("SURVEY_LLM_PROFILE", "standard").strip().lower()
    if profile == "minimal":
        return {}
    options = {"temperature": temperature, "max_tokens": max_tokens}
    if profile == "qwen":
        extra = {"thinking": {"type": "disabled"}}
        options.update({"extra_body": extra} if sdk else extra)
    return options


def selected_api_config(config: Dict[str, Any], mode_override: str = "off") -> Dict[str, Any]:
    llm = config.get("llm_api", {})
    if mode_override == "config":
        mode = llm.get("api_mode", "off")
    else:
        mode = mode_override
    key = "api_on" if mode == "on" else "api_off"
    cfg = dict(llm.get(key, {}))
    cfg["api_mode"] = mode
    cfg["api_config_key"] = key
    return cfg


def extract_response_text_from_dict(data: Dict[str, Any]) -> str:
    if data.get("output_text"):
        return str(data["output_text"])
    choices = data.get("choices")
    if choices:
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks = []
            for part in content:
                if isinstance(part, dict):
                    chunks.append(str(part.get("text", part)))
                else:
                    chunks.append(str(part))
            return "\n".join(chunks)
    output = data.get("output")
    if output:
        chunks = []
        for item in output:
            for content in item.get("content", []) or []:
                if isinstance(content, dict):
                    text = content.get("text")
                    if text:
                        chunks.append(str(text))
        if chunks:
            return "\n".join(chunks)
    return json.dumps(data, ensure_ascii=False)


def http_post_json(url: str, payload: Dict[str, Any], api_key: str, timeout: int) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} from LLM API") from None
    return json.loads(raw)


def request_judgment(content: str | list[dict], config: dict, mode: str, model_name: str):
    """Send BSC text or MAR page messages with the original sampling defaults."""
    api_cfg = selected_api_config(config, mode)
    if model_name:
        api_cfg["model_name"] = model_name
    api_key = judge_key(api_cfg)
    model = api_cfg["model_name"]
    base_url = api_cfg["base_url"].rstrip("/")
    timeout = int(api_cfg.get("timeout", 600))
    retries = int(api_cfg.get("retries", 1))
    sleep_base = float(api_cfg.get("retry_sleep_base_seconds", 5))
    if api_cfg.get("provider") == "openai_responses":
        endpoint = "responses"
        items = [{"type": "text", "text": content}] if isinstance(content, str) else content
        parts = []
        for item in items:
            if item["type"] == "text":
                parts.append({"type": "input_text", "text": item["text"]})
            elif item["type"] == "image_url":
                parts.append({"type": "input_image", "image_url": item["image_url"]["url"]})
        payload = {
            "model": model,
            "input": [{"role": "user", "content": parts}],
            "temperature": float(api_cfg.get("temperature", 0.2)),
            "max_output_tokens": int(api_cfg.get("max_output_tokens", api_cfg.get("max_tokens", 4096))),
        }
    else:
        endpoint = "chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            **chat_options(0.6, int(api_cfg.get("max_tokens", api_cfg.get("max_output_tokens", 4096)))),
        }
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            data = http_post_json(f"{base_url}/{endpoint}", payload, api_key, timeout)
            return extract_response_text_from_dict(data), model, api_cfg["api_config_key"]
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(sleep_base * attempt)
    raise RuntimeError(f"LLM judge failed after {retries} attempts: {last_exc}")


def extract_first_json_object(text: str) -> Optional[str]:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _json_unescape_string(value: str) -> str:
    try:
        return json.loads('"' + value + '"')
    except Exception:
        return value.replace('\\"', '"').replace('\\n', '\n')


def encode_file_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _openai_client(api_key: str, base_url: str, timeout: int):
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("OpenAI Python SDK is required. Install with: pip install openai") from exc
    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)


def _extract_response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text)

    choices = getattr(response, "choices", None)
    if choices:
        message = choices[0].message
        content = getattr(message, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks = []
            for item in content:
                if isinstance(item, dict):
                    chunks.append(str(item.get("text", "")))
                else:
                    chunks.append(str(getattr(item, "text", "")))
            return "".join(chunks)

    output = getattr(response, "output", None)
    if output:
        chunks = []
        for item in output:
            content = getattr(item, "content", None) or []
            for content_item in content:
                text = getattr(content_item, "text", None)
                if text:
                    chunks.append(str(text))
        if chunks:
            return "\n".join(chunks)

    return str(response)


def call_responses_pdf_judge(
    pdf_path: Path, prompt: str, api_cfg: dict[str, Any]
) -> tuple[str, list[str]]:
    warnings: list[str] = []
    api_key = judge_key(api_cfg)
    try:
        client = _openai_client(
            api_key=api_key,
            base_url=api_cfg["base_url"],
            timeout=int(api_cfg.get("timeout", 600)),
        )
    except Exception as exc:  # noqa: BLE001
        return "", [str(exc)]

    pdf_b64 = encode_file_base64(pdf_path)
    retries = int(api_cfg.get("retries", 3))
    sleep_base = float(api_cfg.get("retry_sleep_base_seconds", 5))

    for attempt in range(1, retries + 1):
        try:
            response = client.responses.create(
                model=api_cfg["model_name"],
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {
                                "type": "input_file",
                                "filename": pdf_path.name,
                                "file_data": f"data:application/pdf;base64,{pdf_b64}",
                            },
                        ],
                    }
                ],
                temperature=api_cfg.get("temperature", 0.2),
                max_output_tokens=api_cfg.get("max_output_tokens", 4096),
            )
            return _extract_response_text(response), warnings
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Responses API attempt {attempt} failed: {type(exc).__name__}")
            if attempt < retries:
                time.sleep(sleep_base * attempt)

    return "", warnings


def image_to_data_url(image_path: Path) -> str:
    mime_type = guess_type(image_path.name)[0] or "image/png"
    encoded = encode_file_base64(image_path)
    return f"data:{mime_type};base64,{encoded}"


def call_page_judge(
    image_paths: list[Path], prompt: str, api_cfg: dict[str, Any]
) -> tuple[str, list[str]]:
    warnings: list[str] = []
    if not image_paths:
        return "", warnings + ["No page images available for --api off evaluation."]

    try:
        client = _openai_client(
            api_key=judge_key(api_cfg),
            base_url=api_cfg["base_url"],
            timeout=int(api_cfg.get("timeout", 600)),
        )
    except Exception as exc:  # noqa: BLE001
        return "", warnings + [str(exc)]

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for image_path in image_paths:
        content.append({"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}})
    messages = [{"role": "user", "content": content}]
    retries = int(api_cfg.get("retries", 3))
    sleep_base = float(api_cfg.get("retry_sleep_base_seconds", 5))

    for attempt in range(1, retries + 1):
        try:
            response = client.chat.completions.create(
                model=api_cfg["model_name"],
                messages=messages,
                **chat_options(api_cfg.get("temperature", 0.2), api_cfg.get("max_tokens", 4096), sdk=True),
            )
            return _extract_response_text(response), warnings
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Chat Completions attempt {attempt} failed: {type(exc).__name__}")
            if attempt < retries:
                time.sleep(sleep_base * attempt)

    return "", warnings
