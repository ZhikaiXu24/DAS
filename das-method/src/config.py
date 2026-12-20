"""Per-process settings. Installed resources are read-only, outputs belong to the current run."""

import json
import os
from pathlib import Path
from typing import Any

RESOURCES = Path(__file__).resolve().parent / "resources"
PROJECT_ROOT = str(Path.cwd())
GLOBAL_SURVEY_CONFIG = json.loads((RESOURCES / "defaults.json").read_text(encoding="utf-8"))
if os.getenv("SURVEY_INPUT_MODE") == "retrieval":
    for group, settings in GLOBAL_SURVEY_CONFIG["retrieval_overrides"].items():
        GLOBAL_SURVEY_CONFIG[group].update(settings)


def get_config_value(path: str, default: Any = None, required: bool = False) -> Any:
    value = GLOBAL_SURVEY_CONFIG
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            if required:
                raise KeyError(f"Missing default setting {path}")
            return default
        value = value[key]
    return value


def get_env_or_config_value(env_name, config_path, default=None, required=False):
    value = os.getenv(env_name, "").strip() or get_config_value(config_path, default)
    if required and not value:
        raise ValueError(f"Set {env_name} in .env or the environment.")
    return value


def resolve_project_path(path):
    return str(Path(path).expanduser().resolve()) if path else ""


def _get_int_env(names, default):
    if isinstance(names, str):
        names = [names]
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            if not value.isdecimal() or int(value) < 1:
                raise ValueError(f"{name} must be a positive integer.")
            return int(value)
    return int(default)


def is_explicit_run_context():
    return bool(os.getenv("SURVEY_RUN_DIR"))


RUN = Path(os.getenv("SURVEY_RUN_DIR") or "runs").resolve()
GLOBAL_SURVEY_LENGTH_PROFILE = os.getenv("SURVEY_LENGTH_PROFILE", "medium").strip().lower()
if GLOBAL_SURVEY_LENGTH_PROFILE not in {"short", "medium", "long"}:
    raise ValueError("SURVEY_LENGTH_PROFILE must be short, medium or long.")

GLOBAL_RUN_RETRIEVAL_DIR = GLOBAL_KEY_INFO_DIR = str(RUN / "retrieval")
GLOBAL_RUN_DRAFT_DIR = str(RUN / "drafts")
GLOBAL_RUN_LOG_DIR = str(RUN / "logs")
GLOBAL_OUTPUT_DIR = str(RUN / f"drafts_{GLOBAL_SURVEY_LENGTH_PROFILE}")
GLOBAL_ASSETS_DIR = str(RESOURCES)
GLOBAL_PROMPT_DIR = str(RESOURCES / "prompts")
GLOBAL_PDF_EXTRACT_DIR = resolve_project_path(os.getenv("SURVEY_PDF_EXTRACT_DIR", "data/pdf_extract"))
GLOBAL_INPUT_CONFIG_PATH = str(RUN / "drafts" / "outline_config.json")
GLOBAL_RETRIEVAL_BASENAME = get_config_value("retrieval.basename")
GLOBAL_RETRIEVAL_RESULTS_PATH = str(RUN / "retrieval" / f"{GLOBAL_RETRIEVAL_BASENAME}.jsonl")
GLOBAL_OUTLINE_TOP_K = _get_int_env("SURVEY_OUTLINE_TOP_K", get_config_value("outline.top_k"))
GLOBAL_EVIDENCE_SEARCH_MODE = get_config_value("evidence_search.mode")
GLOBAL_EVIDENCE_SEARCH_MAX_PER_PARAGRAPH = get_config_value("evidence_search.max_per_paragraph")
GLOBAL_EVIDENCE_SEARCH_MAX_PER_SECTION = get_config_value("evidence_search.max_per_section")

GLOBAL_STRUCTURE_ROUTER_WORKERS = _get_int_env(
    "SURVEY_STRUCTURE_ROUTER_WORKERS",
    get_config_value("workers.structure_router", 20)
)

GLOBAL_MAIN_WRITING_WORKERS = _get_int_env(
    "SURVEY_MAIN_WRITING_WORKERS",
    get_config_value("workers.main_writing", 20)
)

GLOBAL_FIGURE3_INTERNAL_ARCH_WORKERS = _get_int_env(
    ["SURVEY_FIGURE3_INTERNAL_ARCH_WORKERS", "SURVEY_LOCAL_FIGURE_WORKERS"],
    get_config_value("workers.figure3_internal_arch", 4)
)

GLOBAL_TREND_FIGURE_WORKERS = _get_int_env(
    "SURVEY_TREND_WORKERS",
    get_config_value("workers.trend", 20)
)

GLOBAL_TABLE_GEN_WORKERS = _get_int_env(
    "SURVEY_TABLE_GEN_WORKERS",
    get_config_value("workers.table_gen", 20)
)

GLOBAL_FIGUREA_AFFILIATION_LLM_WORKERS = _get_int_env(
    "SURVEY_FIGUREA_AFFILIATION_LLM_WORKERS",
    get_config_value("workers.figureA_affiliation_llm", 10)
)

GLOBAL_T2I_MAX_WORKERS = _get_int_env(
    "SURVEY_T2I_MAX_WORKERS",
    get_config_value("workers.t2i", 10)
)

GLOBAL_INTEGRATE_VISUAL_REFS_WORKERS = _get_int_env(
    "SURVEY_INTEGRATE_VISUAL_REFS_WORKERS",
    get_config_value("workers.integrate_visual_refs", 20)
)


# Bounded reviewer routing and rollback controls.
GLOBAL_REVIEW_MAX_LOOPS = max(1, int(
    os.environ.get("SURVEY_REVIEW_MAX_LOOPS", get_config_value("review.max_loops", 5))
))
GLOBAL_REVIEW_MAX_DIRECT_EDITS_PER_PARAGRAPH = max(1, int(
    os.environ.get(
        "SURVEY_REVIEW_MAX_DIRECT_EDITS_PER_PARAGRAPH",
        get_config_value("review.max_direct_edits_per_paragraph", 2),
    )
))
GLOBAL_REVIEW_MAX_PARAGRAPH_REPLANS = max(0, int(
    os.environ.get(
        "SURVEY_REVIEW_MAX_PARAGRAPH_REPLANS",
        get_config_value("review.max_paragraph_replans", 2),
    )
))
GLOBAL_REVIEW_MAX_SECTION_REPLANS = max(0, int(
    os.environ.get(
        "SURVEY_REVIEW_MAX_SECTION_REPLANS",
        get_config_value("review.max_section_replans", 1),
    )
))
GLOBAL_REVIEW_ESCALATE_ON_FAST_CHECK_REJECTION = str(
    os.environ.get(
        "SURVEY_REVIEW_ESCALATE_ON_FAST_CHECK_REJECTION",
        get_config_value("review.escalate_on_fast_check_rejection", True),
    )
).strip().lower() in {"1", "true", "yes", "on"}
GLOBAL_REVIEW_SAVE_EVENTS = str(
    os.environ.get(
        "SURVEY_REVIEW_SAVE_EVENTS",
        get_config_value("review.save_review_events", True),
    )
).strip().lower() in {"1", "true", "yes", "on"}
