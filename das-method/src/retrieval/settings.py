"""Load database and embedding options only for retrieval and indexing."""

import os
from pathlib import Path

from dotenv import load_dotenv

from das_method.config import (
    GLOBAL_RETRIEVAL_BASENAME,
    GLOBAL_RUN_RETRIEVAL_DIR,
    get_config_value,
    get_env_or_config_value,
    is_explicit_run_context,
    resolve_project_path,
)

load_dotenv(Path.cwd() / ".env", override=False, interpolate=False)
GLOBAL_LANCEDB_URI = resolve_project_path(os.getenv("SURVEY_LANCEDB_URI") or "data/retrieval_lancedb")
_tables = get_env_or_config_value("SURVEY_LANCEDB_TABLE_NAMES", "lancedb.table_names")
if isinstance(_tables, str):
    _tables = _tables.split(",")
GLOBAL_LANCEDB_TABLE_NAMES = [name.strip() for name in _tables if name.strip()]
if not GLOBAL_LANCEDB_TABLE_NAMES:
    raise ValueError("Set SURVEY_LANCEDB_TABLE_NAMES to a comma-separated list of table names.")

GLOBAL_RETRIEVAL_OUTPUT_BASE_PATH = str(Path(GLOBAL_RUN_RETRIEVAL_DIR) / GLOBAL_RETRIEVAL_BASENAME)
GLOBAL_RETRIEVAL_TOP_K = int(get_env_or_config_value("SURVEY_RETRIEVAL_TOP_K", "retrieval.top_k"))
GLOBAL_RETRIEVAL_QUERY_INSTRUCTION = get_config_value("retrieval.query_instruction")
GLOBAL_EMBEDDING_BACKEND = get_env_or_config_value("SURVEY_EMBEDDING_BACKEND", "embedding.backend").lower()
if GLOBAL_EMBEDDING_BACKEND not in {"local", "server"}:
    raise ValueError("SURVEY_EMBEDDING_BACKEND must be local or server.")
GLOBAL_EMBEDDING_USE_SERVER = GLOBAL_EMBEDDING_BACKEND == "server"
GLOBAL_EMBEDDING_SERVER_URL = get_env_or_config_value("SURVEY_EMBEDDING_SERVER_URL", "embedding.server_url")
GLOBAL_EMBEDDING_SERVER_MODEL = get_env_or_config_value("SURVEY_EMBEDDING_SERVER_MODEL", "embedding.server_model")
GLOBAL_EMBEDDING_LOCAL_MODEL_PATH = resolve_project_path(
    get_env_or_config_value("SURVEY_EMBEDDING_LOCAL_MODEL_PATH", "embedding.local_model_path")
)
GLOBAL_EMBEDDING_GPU_MEMORY_UTILIZATION = float(
    get_env_or_config_value("SURVEY_EMBEDDING_GPU_MEMORY_UTILIZATION", "embedding.gpu_memory_utilization")
)
GLOBAL_EMBEDDING_MAX_MODEL_LEN = int(
    get_env_or_config_value("SURVEY_EMBEDDING_MAX_MODEL_LEN", "embedding.max_model_len")
)
