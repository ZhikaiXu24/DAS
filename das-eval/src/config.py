"""Packaged defaults, working directories and safe output files."""

import json
import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

RESOURCES = Path(__file__).resolve().parent / "resources"
DEFAULT_CONFIG = RESOURCES / "defaults.json"
TOPIC_TITLES = {
    item["topic_id"]: item["topic"]
    for item in json.loads((RESOURCES / "topics.json").read_text(encoding="utf-8"))
}


def default_root() -> Path:
    here = Path.cwd()
    return here / "das-eval" if (here / "das-eval").is_dir() else here


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def load_config(path: Path, root: Path) -> dict:
    config = json.loads(read_text(path))
    env_file = (root.parent if root.name == "das-eval" else root) / ".env"
    if env_file.is_file():
        from dotenv import load_dotenv

        load_dotenv(env_file, override=False, interpolate=False)
    for mode in ("api_off", "api_on"):
        settings = config["llm_api"].get(mode)
        if settings is None:
            continue
        for field in ("base_url", "model_name"):
            value = os.getenv("SURVEY_LLM_" + field.upper(), "").strip()
            if value:
                settings[field] = value
    return config


def api_result_dir_name(api_mode: str) -> str:
    return f"api_{api_mode}"


def check_output(path: Path, overwrite: bool) -> None:
    if path.is_dir():
        raise IsADirectoryError(f"Expected an output file: {path}")
    if (path.exists() or path.is_symlink()) and not overwrite:
        raise FileExistsError(f"Already exists: {path}. Use --overwrite to replace it.")


def atomic_write(path: Path, text: str, *, overwrite: bool) -> None:
    """Publish a complete file. An exclusive link protects simultaneous first runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    staged = Path(temp.name)
    try:
        with temp:
            temp.write(text.encode("utf-8"))
        if overwrite:
            staged.replace(path)
        else:
            os.link(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def save_result(path: Path, result: dict, *, overwrite: bool) -> None:
    if result.get("status") not in {"success", "done"}:
        raise ValueError("Only successful evaluations can replace a score file.")
    atomic_write(path, json.dumps(result, ensure_ascii=False, indent=2) + "\n", overwrite=overwrite)


def judge_key(settings):
    key_name = settings.get("api_key_env") or "SURVEY_LLM_API_KEY"
    key = os.getenv(key_name, "").strip()
    url = urlsplit(settings.get("base_url") or "")
    if url.scheme not in ("https", "http") or not url.hostname or url.username or url.query or url.fragment:
        raise ValueError("Set SURVEY_LLM_BASE_URL to the API base URL, including its version prefix.")
    if not settings.get("model_name") or not key:
        raise ValueError(f"Set SURVEY_LLM_MODEL_NAME and {key_name} before running the judge.")
    return key
