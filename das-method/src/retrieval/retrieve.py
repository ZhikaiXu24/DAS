import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import lancedb

from das_method.retrieval.settings import (
    GLOBAL_LANCEDB_URI,
    GLOBAL_LANCEDB_TABLE_NAMES,
    GLOBAL_EMBEDDING_SERVER_URL,
    GLOBAL_EMBEDDING_SERVER_MODEL,
    GLOBAL_RETRIEVAL_QUERY_INSTRUCTION,
    GLOBAL_RETRIEVAL_BASENAME,
    GLOBAL_RETRIEVAL_OUTPUT_BASE_PATH,
    GLOBAL_RETRIEVAL_TOP_K,
    GLOBAL_EMBEDDING_BACKEND,
    GLOBAL_EMBEDDING_USE_SERVER,
    GLOBAL_EMBEDDING_LOCAL_MODEL_PATH,
    GLOBAL_EMBEDDING_GPU_MEMORY_UTILIZATION,
    GLOBAL_EMBEDDING_MAX_MODEL_LEN,
    GLOBAL_RUN_RETRIEVAL_DIR,
    is_explicit_run_context,
)
from das_method.model_clients import call_llm_without_thinking
# Defaults

DEFAULT_LANCEDB_URI = GLOBAL_LANCEDB_URI
DEFAULT_TABLE_NAMES = GLOBAL_LANCEDB_TABLE_NAMES

DEFAULT_EMBEDDING_SERVER_URL = GLOBAL_EMBEDDING_SERVER_URL
DEFAULT_EMBEDDING_SERVER_MODEL = GLOBAL_EMBEDDING_SERVER_MODEL
DEFAULT_EMBEDDING_BACKEND = GLOBAL_EMBEDDING_BACKEND
DEFAULT_EMBEDDING_USE_SERVER = GLOBAL_EMBEDDING_USE_SERVER
DEFAULT_EMBEDDING_LOCAL_MODEL_PATH = GLOBAL_EMBEDDING_LOCAL_MODEL_PATH
DEFAULT_EMBEDDING_GPU_MEMORY_UTILIZATION = GLOBAL_EMBEDDING_GPU_MEMORY_UTILIZATION
DEFAULT_EMBEDDING_MAX_MODEL_LEN = GLOBAL_EMBEDDING_MAX_MODEL_LEN

if is_explicit_run_context():
    DEFAULT_OUTPUT_PATH = os.path.join(
        GLOBAL_RUN_RETRIEVAL_DIR,
        f"{GLOBAL_RETRIEVAL_BASENAME}.jsonl",
    )
else:
    DEFAULT_OUTPUT_PATH = GLOBAL_RETRIEVAL_OUTPUT_BASE_PATH
DEFAULT_QUERY_INSTRUCTION = GLOBAL_RETRIEVAL_QUERY_INSTRUCTION
DEFAULT_RETRIES = 3
# QueryPlan prompt

SYSTEM_PROMPT = """You are a query planner for SurveyAgent, a metadata-first scientific paper retrieval system.

Your task is to convert a user's research query into a structured retrieval plan for hybrid paper retrieval over arXiv metadata.

The retrieval system has two routes:
1. BM25 full-text search over lexical_text, which is good for exact terms such as methods, datasets, models, acronyms, and task names.
2. Dense vector search over semantic_text, which is good for conceptual, synonym-based, and cross-domain semantic retrieval.

The system will later fuse results with weighted RRF. Your output must help improve recall while avoiding topic drift.

Important rules:
- Do not retrieve papers yourself.
- Do not include long explanations.
- Keep the plan focused on the user's main research topic.
- Generate at most 4 bm25_queries.
- BM25 queries must be plain keyword strings without quotation marks. Do NOT wrap queries in double quotes, because phrase queries are disabled.
- Generate at most 3 dense_queries.
- Generate at most 2 background_queries.
- Use background_queries only for parent methods, foundational concepts, or closely related background, and assign low weights.
- negative_terms are optional diagnostic hints for likely false-positive retrieval directions. Use them only when the query contains ambiguous terms that commonly retrieve unrelated papers.
- If the user query is written in Chinese or any non-English language, translate the retrieval queries into English academic search terms.
- Keep original_query exactly as the user wrote it, but write normalized_query, bm25_queries, dense_queries, background_queries, positive_terms, and negative_terms in English.
- Do not over-expand the topic into unrelated fields.
- negative_terms must be specific misleading phrases or off-topic subareas, not broad disciplines. Do not overuse negative_terms. If no clear false-positive direction exists, output an empty list. negative_terms will be saved for debugging and optional downstream reranking, not used as hard filters.
- Output ONLY valid JSON wrapped in <JSON_OUTPUT>...</JSON_OUTPUT>.
"""


USER_PROMPT_TEMPLATE = """User query:
{query}

Generate a retrieval QueryPlan with this JSON schema:

{{
  "original_query": string,
  "normalized_query": string,
  "query_intent": "survey_topic" | "method" | "dataset" | "model" | "task" | "comparison" | "other",
  "query_type": "entity_heavy" | "concept_heavy" | "balanced",
  "domain_scope": {{
    "primary_domain": string,
    "secondary_domains": string[],
    "exclude_domains": string[]
  }},
  "bm25_queries": [
    {{
      "query": string,
      "weight": number,
      "purpose": "core_exact" | "synonym_expansion" | "facet" | "entity"
    }}
  ],
  "dense_queries": [
    {{
      "query": string,
      "weight": number,
      "purpose": "core_semantic" | "conceptual_semantic" | "facet"
    }}
  ],
  "background_queries": [
    {{
      "query": string,
      "weight": number,
      "purpose": "background"
    }}
  ],
  "positive_terms": {{
    "methods": string[],
    "models": string[],
    "datasets": string[],
    "tasks": string[],
    "metrics": string[]
  }},
  "negative_terms": string[],
  "retrieval_weights": {{
    "bm25_weight": number,
    "dense_weight": number,
    "background_weight": number
  }}
}}

Weight guidelines:
- Each individual query has its own "weight".
- Query weights should usually be between 0.4 and 1.3.
- Core queries should have weight 1.0 to 1.3.
- Synonym or facet queries should have weight 0.7 to 1.0.
- Background queries should have weight 0.3 to 0.5.

Retrieval route weight guidelines:
- retrieval_weights are relative route weights, not probabilities.
- bm25_weight and dense_weight should usually be between 0.8 and 1.3.
- background_weight should usually be between 0.3 and 0.5.
- Use values around 1.0 for normal importance.
- If the query contains exact method names, datasets, acronyms, or model names, set query_type to entity_heavy and set bm25_weight slightly higher, e.g. 1.1 to 1.3.
- If the query is broad or conceptual, set query_type to concept_heavy and set dense_weight slightly higher, e.g. 1.1 to 1.3.
- If the query is balanced, use bm25_weight around 1.0 and dense_weight around 1.0.
- Do NOT output very small bm25_weight or dense_weight values such as 0.45 or 0.5.

negative_terms note:
- negative_terms are not hard filters. They are only diagnostic hints for later optional soft reranking or manual analysis.

Focus rules:
- bm25_queries should contain exact academic terms, acronyms, model names, datasets, method names, and task names.
- dense_queries should be natural-language semantic descriptions.
- background_queries should not dominate the topic.
- If the user query is Chinese or another non-English language, translate all retrieval queries into English.
- negative_terms are optional. Use them only when the query contains ambiguous terms that are likely to retrieve clearly unrelated papers.
- negative_terms should be concrete misleading phrases or off-topic subareas, not broad disciplines.
- Good negative_terms examples are specific phrases such as "instrument calibration" for a language-model calibration query, or "molecular generation" for a robot diffusion-policy query.
- Bad negative_terms are broad fields such as an entire discipline or a general research area, because they may wrongly suppress interdisciplinary papers.
- If there is no obvious false-positive direction, set negative_terms to an empty list.

Output format:
<JSON_OUTPUT>
{{ valid JSON object here }}
</JSON_OUTPUT>
"""
# Args
def default_table_names_to_str(value):
    if isinstance(value, (list, tuple)):
        return ",".join(str(x).strip() for x in value if str(x).strip())
    return str(value or "").strip()

def str2bool(value):
    if isinstance(value, bool):
        return value

    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False

    raise argparse.ArgumentTypeError(
        f"Boolean value expected, got: {value}. Use true/false."
    )


def normalize_embedding_backend(value: str) -> str:
    backend = str(value or "").strip().lower()

    if backend in {"local", "transformers"}:
        return "local"
    if backend in {"server", "cs", "c/s"}:
        return "server"

    raise argparse.ArgumentTypeError(
        f"Invalid embedding backend: {value}. Use local/server."
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="QueryPlan + BM25 + dense retrieval + weighted RRF fusion for DAS."
    )

    parser.add_argument(
        "--query",
        type=str,
        default="language model calibration self evaluation uncertainty estimation",
        help="User research query.",
    )

    parser.add_argument(
        "--query-plan-path",
        type=str,
        default=None,
        help="Optional existing QueryPlan JSON/JSONL file. If provided, skip live LLM planning.",
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help="Query planner retry attempts.",
    )

    parser.add_argument(
        "--lancedb-uri",
        type=str,
        default=DEFAULT_LANCEDB_URI,
        help="LanceDB URI.",
    )

    parser.add_argument(
        "--table-names",
        type=str,
        default=default_table_names_to_str(DEFAULT_TABLE_NAMES),
        help="Comma-separated LanceDB table names. Retrieval always uses all listed tables.",
    )

    parser.add_argument(
        "--embedding-server-url",
        type=str,
        default=DEFAULT_EMBEDDING_SERVER_URL,
        help="Embedding server URL.",
    )

    parser.add_argument(
        "--embedding-server-model",
        type=str,
        default=DEFAULT_EMBEDDING_SERVER_MODEL,
        help="Served embedding model name.",
    )

    parser.add_argument(
        "--embedding-backend",
        type=normalize_embedding_backend,
        default=None,
        choices=["local", "server"],
        help="Embedding backend. local: load transformers model in this process. server: call embedding HTTP server.",
    )

    parser.add_argument(
        "--embedding-use-server",
        type=str2bool,
        default=None,
        help="Deprecated compatibility option. True maps to --embedding-backend server; false maps to local.",
    )

    parser.add_argument(
        "--embedding-model-path",
        type=str,
        default=DEFAULT_EMBEDDING_LOCAL_MODEL_PATH,
        help="Local embedding model path used when --embedding-use-server false.",
    )

    parser.add_argument(
        "--embedding-gpu-memory-utilization",
        type=float,
        default=DEFAULT_EMBEDDING_GPU_MEMORY_UTILIZATION,
        help="Reserved compatibility argument. Not used by local transformers embedding mode.",
    )

    parser.add_argument(
        "--embedding-max-model-len",
        type=int,
        default=DEFAULT_EMBEDDING_MAX_MODEL_LEN,
        help="Max model length for local transformers embedding mode.",
    )

    parser.add_argument(
        "--query-instruction",
        type=str,
        default=DEFAULT_QUERY_INSTRUCTION,
        help="Instruction prefix for dense query embedding.",
    )

    parser.add_argument(
        "--no-query-instruction",
        action="store_true",
        help="Disable dense query instruction.",
    )

    parser.add_argument(
        "--bm25-top-k",
        type=int,
        default=GLOBAL_RETRIEVAL_TOP_K,
        help="Top-k for each BM25 sub-query.",
    )

    parser.add_argument(
        "--dense-top-k",
        type=int,
        default=GLOBAL_RETRIEVAL_TOP_K,
        help="Top-k for each dense sub-query.",
    )

    parser.add_argument(
        "--background-top-k",
        type=int,
        default=GLOBAL_RETRIEVAL_TOP_K,
        help="Top-k for each background sub-query.",
    )

    parser.add_argument(
        "--background-routes",
        type=str,
        default="both",
        choices=["both", "bm25", "dense", "none"],
        help="How to retrieve background queries.",
    )

    parser.add_argument(
        "--final-top-k",
        type=int,
        default=GLOBAL_RETRIEVAL_TOP_K,
        help="Final top-k after weighted RRF fusion.",
    )

    parser.add_argument(
        "--print-top-k",
        type=int,
        default=30,
        help="Number of final results to print.",
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="RRF constant.",
    )

    parser.add_argument(
        "--vector-column",
        type=str,
        default="vector",
        help="Vector column name.",
    )

    parser.add_argument(
        "--fts-query-type",
        type=str,
        default="fts",
        help="LanceDB FTS query_type.",
    )

    parser.add_argument(
        "--nprobes",
        type=int,
        default=0,
        help="Optional IVF nprobes. 0 means do not set.",
    )

    parser.add_argument(
        "--refine-factor",
        type=int,
        default=0,
        help="Optional refine factor. 0 means do not set.",
    )

    parser.add_argument(
        "--include-debug-text",
        action="store_true",
        help="Include lexical_text and semantic_text in output for debugging.",
    )

    parser.add_argument(
        "--debug-text-mode",
        type=str,
        default="preview",
        choices=["preview", "full"],
        help="Whether to save preview or full lexical_text/semantic_text.",
    )

    parser.add_argument(
        "--text-preview-chars",
        type=int,
        default=2000,
        help="Number of chars to keep when debug-text-mode=preview.",
    )

    parser.add_argument(
        "--use-negative-penalty",
        action="store_true",
        help="Optional experimental soft penalty using QueryPlan negative_terms. Default disabled.",
    )

    parser.add_argument(
        "--negative-penalty-factor",
        type=float,
        default=0.8,
        help="Soft penalty factor if negative_terms match. Used only with --use-negative-penalty.",
    )

    parser.add_argument(
        "--output-path",
        type=str,
        default=DEFAULT_OUTPUT_PATH,
        help="Base output JSONL path. A timestamped directory will be created automatically.",
    )

    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save output files.",
    )

    parser.add_argument(
        "--print-query-plan-raw",
        action="store_true",
        help="Print raw LLM QueryPlan response.",
    )

    args = parser.parse_args()

    if args.embedding_backend is not None:
        pass
    elif args.embedding_use_server is not None:
        args.embedding_backend = "server" if args.embedding_use_server else "local"
    else:
        args.embedding_backend = DEFAULT_EMBEDDING_BACKEND

    args.embedding_use_server = args.embedding_backend == "server"

    return args


def get_effective_table_names(args) -> List[str]:
    table_names_raw = str(args.table_names or "").strip()

    table_names = [
        x.strip()
        for x in table_names_raw.split(",")
        if x.strip()
    ]

    if not table_names:
        raise ValueError(
            "No LanceDB tables configured. Set SURVEY_LANCEDB_TABLE_NAMES."
        )

    return table_names
# QueryPlan utilities

def extract_json_from_text(text: str) -> Dict[str, Any]:
    tagged = re.search(
        r"<JSON_OUTPUT>\s*(\{.*?\})\s*</JSON_OUTPUT>",
        text,
        flags=re.DOTALL,
    )

    if tagged:
        return json.loads(tagged.group(1))

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in response.")

    return json.loads(text[start : end + 1])


def clamp_float(value: Any, default: float, min_value: float, max_value: float) -> float:
    try:
        x = float(value)
    except Exception:
        return default

    if x < min_value:
        return min_value
    if x > max_value:
        return max_value

    return x


def ensure_string_list(value: Any, max_len: Optional[int] = None) -> List[str]:
    if value is None:
        items = []
    elif isinstance(value, list):
        items = [str(x).strip() for x in value if str(x).strip()]
    elif isinstance(value, str):
        items = [value.strip()] if value.strip() else []
    else:
        items = [str(value).strip()] if str(value).strip() else []

    if max_len is not None:
        items = items[:max_len]

    return items


def normalize_query_item(
    item: Any,
    allowed_purposes: List[str],
    default_purpose: str,
    default_weight: float,
) -> Optional[Dict[str, Any]]:
    if not isinstance(item, dict):
        return None

    query = str(item.get("query") or "").strip()
    if not query:
        return None

    purpose = str(item.get("purpose") or default_purpose).strip()
    if purpose not in allowed_purposes:
        purpose = default_purpose

    weight = clamp_float(
        item.get("weight"),
        default=default_weight,
        min_value=0.1,
        max_value=2.0,
    )

    return {
        "query": query,
        "weight": weight,
        "purpose": purpose,
    }


def normalize_query_items(
    value: Any,
    allowed_purposes: List[str],
    default_purpose: str,
    default_weight: float,
    max_len: int,
) -> List[Dict[str, Any]]:
    if not isinstance(value, list):
        return []

    items = []

    for item in value:
        normalized = normalize_query_item(
            item=item,
            allowed_purposes=allowed_purposes,
            default_purpose=default_purpose,
            default_weight=default_weight,
        )
        if normalized:
            items.append(normalized)

    return items[:max_len]


def fallback_query_plan(query: str) -> Dict[str, Any]:
    return {
        "original_query": query,
        "normalized_query": query,
        "query_intent": "survey_topic",
        "query_type": "balanced",
        "domain_scope": {
            "primary_domain": "",
            "secondary_domains": [],
            "exclude_domains": [],
        },
        "bm25_queries": [
            {
                "query": query,
                "weight": 1.0,
                "purpose": "core_exact",
            }
        ],
        "dense_queries": [
            {
                "query": f"Research papers about {query}.",
                "weight": 1.0,
                "purpose": "core_semantic",
            }
        ],
        "background_queries": [],
        "positive_terms": {
            "methods": [],
            "models": [],
            "datasets": [],
            "tasks": [],
            "metrics": [],
        },
        "negative_terms": [],
        "retrieval_weights": {
            "bm25_weight": 1.0,
            "dense_weight": 1.0,
            "background_weight": 0.4,
        },
    }


def validate_and_normalize_plan(plan: Dict[str, Any], original_query: str) -> Dict[str, Any]:
    if not isinstance(plan, dict):
        raise ValueError("QueryPlan must be a JSON object.")

    normalized_query = str(plan.get("normalized_query") or original_query).strip()
    if not normalized_query:
        normalized_query = original_query

    query_intent = str(plan.get("query_intent") or "survey_topic").strip()
    allowed_intents = {
        "survey_topic",
        "method",
        "dataset",
        "model",
        "task",
        "comparison",
        "other",
    }
    if query_intent not in allowed_intents:
        query_intent = "other"

    query_type = str(plan.get("query_type") or "balanced").strip()
    if query_type not in {"entity_heavy", "concept_heavy", "balanced"}:
        query_type = "balanced"

    domain_scope_raw = plan.get("domain_scope") or {}
    if not isinstance(domain_scope_raw, dict):
        domain_scope_raw = {}

    domain_scope = {
        "primary_domain": str(domain_scope_raw.get("primary_domain") or "").strip(),
        "secondary_domains": ensure_string_list(domain_scope_raw.get("secondary_domains"), max_len=8),
        "exclude_domains": ensure_string_list(domain_scope_raw.get("exclude_domains"), max_len=8),
    }

    bm25_queries = normalize_query_items(
        plan.get("bm25_queries"),
        allowed_purposes=["core_exact", "synonym_expansion", "facet", "entity"],
        default_purpose="core_exact",
        default_weight=1.0,
        max_len=4,
    )

    dense_queries = normalize_query_items(
        plan.get("dense_queries"),
        allowed_purposes=["core_semantic", "conceptual_semantic", "facet"],
        default_purpose="core_semantic",
        default_weight=1.0,
        max_len=3,
    )

    background_queries = normalize_query_items(
        plan.get("background_queries"),
        allowed_purposes=["background"],
        default_purpose="background",
        default_weight=0.4,
        max_len=2,
    )

    if not bm25_queries:
        bm25_queries = [
            {
                "query": normalized_query,
                "weight": 1.0,
                "purpose": "core_exact",
            }
        ]

    if not dense_queries:
        dense_queries = [
            {
                "query": f"Research papers about {normalized_query}.",
                "weight": 1.0,
                "purpose": "core_semantic",
            }
        ]

    positive_terms_raw = plan.get("positive_terms") or {}
    if not isinstance(positive_terms_raw, dict):
        positive_terms_raw = {}

    positive_terms = {
        "methods": ensure_string_list(positive_terms_raw.get("methods"), max_len=20),
        "models": ensure_string_list(positive_terms_raw.get("models"), max_len=20),
        "datasets": ensure_string_list(positive_terms_raw.get("datasets"), max_len=20),
        "tasks": ensure_string_list(positive_terms_raw.get("tasks"), max_len=20),
        "metrics": ensure_string_list(positive_terms_raw.get("metrics"), max_len=20),
    }

    negative_terms = ensure_string_list(plan.get("negative_terms"), max_len=12)

    retrieval_weights_raw = plan.get("retrieval_weights") or {}
    if not isinstance(retrieval_weights_raw, dict):
        retrieval_weights_raw = {}

    retrieval_weights = {
        "bm25_weight": clamp_float(
            retrieval_weights_raw.get("bm25_weight"),
            default=1.0,
            min_value=0.8,
            max_value=1.3,
        ),
        "dense_weight": clamp_float(
            retrieval_weights_raw.get("dense_weight"),
            default=1.0,
            min_value=0.8,
            max_value=1.3,
        ),
        "background_weight": clamp_float(
            retrieval_weights_raw.get("background_weight"),
            default=0.4,
            min_value=0.2,
            max_value=0.6,
        ),
    }

    return {
        "original_query": original_query,
        "normalized_query": normalized_query,
        "query_intent": query_intent,
        "query_type": query_type,
        "domain_scope": domain_scope,
        "bm25_queries": bm25_queries,
        "dense_queries": dense_queries,
        "background_queries": background_queries,
        "positive_terms": positive_terms,
        "negative_terms": negative_terms,
        "retrieval_weights": retrieval_weights,
    }


def build_messages(query: str) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": USER_PROMPT_TEMPLATE.format(query=query),
        },
    ]


def call_query_planner(args) -> Dict[str, Any]:
    messages = build_messages(args.query)
    last_raw_text = None

    for attempt in range(args.retries):
        try:
            text = call_llm_without_thinking(
                messages,
                retries=1,
                error_prefix="Query planner API Error",
            )
            last_raw_text = text

            if args.print_query_plan_raw:
                print("\n========== Raw QueryPlan Response ==========")
                print(text)
                print("============================================\n")

            parsed = extract_json_from_text(text)
            plan = validate_and_normalize_plan(parsed, original_query=args.query)

            return {
                "ok": True,
                "query_plan": plan,
                "raw_response": text,
                "attempts": attempt + 1,
                "error": None,
            }

        except Exception as e:
            print(f"⚠️ QueryPlan attempt {attempt + 1} failed: {e}")

            if last_raw_text:
                messages.append({"role": "assistant", "content": last_raw_text})

            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Format Error: Your output was not a valid JSON object wrapped in "
                        "<JSON_OUTPUT>...</JSON_OUTPUT>, or it did not match the required schema. "
                        "Please correct it and output ONLY the JSON object wrapped in <JSON_OUTPUT>."
                    ),
                }
            )

            if attempt < args.retries - 1:
                sleep_time = 3 + random.uniform(1.0, 2.0)
                print(f"⏳ Retrying in {sleep_time:.2f} seconds...")
                time.sleep(sleep_time)

    fallback = fallback_query_plan(args.query)

    return {
        "ok": False,
        "query_plan": fallback,
        "raw_response": last_raw_text,
        "attempts": args.retries,
        "error": "All attempts failed; fallback QueryPlan was used.",
    }


def load_query_plan_from_path(path_str: str, query: str) -> Dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"QueryPlan path not found: {path}")

    if path.suffix.lower() == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))

        if not rows:
            raise ValueError(f"Empty JSONL: {path}")

        for row in rows:
            if row.get("query") == query and "query_plan" in row:
                return validate_and_normalize_plan(row["query_plan"], original_query=query)

        first = rows[0]
        if "query_plan" in first:
            return validate_and_normalize_plan(first["query_plan"], original_query=query)

        return validate_and_normalize_plan(first, original_query=query)

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        for row in data:
            if isinstance(row, dict) and row.get("query") == query and "query_plan" in row:
                return validate_and_normalize_plan(row["query_plan"], original_query=query)

        first = data[0]
        if isinstance(first, dict) and "query_plan" in first:
            return validate_and_normalize_plan(first["query_plan"], original_query=query)

        return validate_and_normalize_plan(first, original_query=query)

    if isinstance(data, dict) and "query_plan" in data:
        return validate_and_normalize_plan(data["query_plan"], original_query=query)

    return validate_and_normalize_plan(data, original_query=query)
# Embedding utilities

def build_dense_query(text: str, instruction: str, use_instruction: bool) -> str:
    if not use_instruction:
        return text
    return f"Instruct: {instruction}\nQuery: {text}"

_LOCAL_EMBEDDING_TOKENIZER = None
_LOCAL_EMBEDDING_MODEL = None


def _last_token_pool(last_hidden_states, attention_mask):
    """
    Last-token pooling for decoder-only embedding models.
    This is suitable for Qwen-style embedding models with right padding.
    """
    import torch

    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_indices = torch.arange(last_hidden_states.size(0), device=last_hidden_states.device)
    return last_hidden_states[batch_indices, sequence_lengths]


def embed_texts_with_local_model(args, texts: List[str]) -> np.ndarray:
    """Embed queries with the local Transformers model used for the corpus."""
    global _LOCAL_EMBEDDING_TOKENIZER, _LOCAL_EMBEDDING_MODEL

    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel

    model_path = args.embedding_model_path
    max_len = int(args.embedding_max_model_len)

    if not str(model_path or "").strip():
        raise FileNotFoundError(
            "\n❌ embedding.local_model_path is empty while embedding backend is local.\n"
            "Set "
            "SURVEY_EMBEDDING_LOCAL_MODEL_PATH, or use SURVEY_EMBEDDING_BACKEND=server.\n"
        )

    if not os.path.isdir(model_path):
        raise FileNotFoundError(
            "\n❌ Local embedding model path does not exist.\n"
            f"Path: {model_path}\n"
            "Action: Set embedding.local_model_path to an existing local model directory, "
            "or use SURVEY_EMBEDDING_BACKEND=server.\n"
        )

    if _LOCAL_EMBEDDING_TOKENIZER is None or _LOCAL_EMBEDDING_MODEL is None:
        print("[Embedding] Local transformers mode enabled.")
        print(f"[Embedding] model_path={model_path}")
        print(f"[Embedding] max_model_len={max_len}")
        print(f"[Embedding] cuda_available={torch.cuda.is_available()}")

        _LOCAL_EMBEDDING_TOKENIZER = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )

        _LOCAL_EMBEDDING_MODEL = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="cuda:0" if torch.cuda.is_available() else "cpu",
        )
        _LOCAL_EMBEDDING_MODEL.eval()

        device = next(_LOCAL_EMBEDDING_MODEL.parameters()).device
        print(f"[Embedding] Local transformers model loaded on device={device}")

    tokenizer = _LOCAL_EMBEDDING_TOKENIZER
    model = _LOCAL_EMBEDDING_MODEL
    device = next(model.parameters()).device

    batch_size = 16
    all_embeddings = []

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]

        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        embeddings = _last_token_pool(
            outputs.last_hidden_state,
            inputs["attention_mask"],
        )

        embeddings = F.normalize(embeddings, p=2, dim=1)
        all_embeddings.append(embeddings.detach().cpu().float().numpy())

    arr = np.concatenate(all_embeddings, axis=0).astype(np.float32)

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape {arr.shape}")

    if arr.shape[0] != len(texts):
        raise ValueError(
            f"Embedding count mismatch: got {arr.shape[0]}, expected {len(texts)}"
        )

    print(f"[Embedding] Local transformers embeddings shape={arr.shape}")

    return arr


def embed_texts_with_server(args, texts: List[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    payload = {
        "model": args.embedding_server_model,
        "input": texts,
    }

    data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        args.embedding_server_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Failed to call embedding server: {args.embedding_server_url}. "
            f"Check the configured embedding service. Error: {e}"
        ) from e

    result = json.loads(body)

    try:
        data_items = result["data"]
        data_items = sorted(data_items, key=lambda x: x.get("index", 0))
        embeddings = [item["embedding"] for item in data_items]
    except Exception as e:
        raise RuntimeError(f"Unexpected embedding server response: {result}") from e

    arr = np.array(embeddings, dtype=np.float32)

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape {arr.shape}")

    return arr


def embed_texts(args, texts: List[str]) -> np.ndarray:
    if args.embedding_backend == "server":
        return embed_texts_with_server(args, texts)

    if args.embedding_backend != "local":
        raise ValueError(f"Unknown embedding backend: {args.embedding_backend}")

    return embed_texts_with_local_model(args, texts)
# Retrieval utilities

def build_select_columns(score_col: str, args, force_text: bool = False) -> List[str]:
    cols = [
        "arxiv_id",
        "title",
        "source_metadata_file",
        "publication_date",
        score_col,
    ]

    if args.include_debug_text or force_text:
        cols.insert(-1, "lexical_text")
        cols.insert(-1, "semantic_text")

    return cols


def format_debug_text(row, args) -> Dict[str, str]:
    lexical_text = str(row.get("lexical_text") or "")
    semantic_text = str(row.get("semantic_text") or "")

    if args.debug_text_mode == "preview":
        lexical_text = lexical_text[: args.text_preview_chars]
        semantic_text = semantic_text[: args.text_preview_chars]

    return {
        "lexical_text": lexical_text,
        "semantic_text": semantic_text,
    }


def apply_optional_vector_search_params(query_builder, nprobes: int, refine_factor: int):
    qb = query_builder

    if nprobes:
        if hasattr(qb, "nprobes"):
            qb = qb.nprobes(nprobes)
        else:
            print("[WARN] LanceDB query builder does not expose .nprobes(); skipped.")

    if refine_factor:
        if hasattr(qb, "refine_factor"):
            qb = qb.refine_factor(refine_factor)
        else:
            print("[WARN] LanceDB query builder does not expose .refine_factor(); skipped.")

    return qb


def sanitize_fts_query(query: str) -> str:
    query = str(query or "").strip()

    if len(query) >= 2 and (
        (query[0] == '"' and query[-1] == '"') or
        (query[0] == "'" and query[-1] == "'") or
        (query[0] == "“" and query[-1] == "”") or
        (query[0] == "‘" and query[-1] == "’")
    ):
        query = query[1:-1].strip()

    query = query.replace('"', " ").replace("“", " ").replace("”", " ")
    query = query.replace("'", " ").replace("‘", " ").replace("’", " ")
    query = re.sub(r"\s+", " ", query).strip()

    return query


def bm25_search_one(
    table,
    table_name: str,
    query: str,
    top_k: int,
    query_meta: Dict[str, Any],
    args,
) -> List[Dict[str, Any]]:
    select_cols = build_select_columns("_score", args, force_text=args.use_negative_penalty)

    fts_query = sanitize_fts_query(query)

    df = (
        table.search(fts_query, query_type=args.fts_query_type)
        .select(select_cols)
        .limit(top_k)
        .to_pandas()
    )

    results = []

    for i, row in df.iterrows():
        item = {
            "arxiv_id": str(row["arxiv_id"]),
            "title": str(row["title"]),
            "source_metadata_file": str(row["source_metadata_file"]),
            "publication_date": str(row["publication_date"]),
            "table_name": table_name,
            "route": query_meta["route"],
            "purpose": query_meta["purpose"],
            "query": query,
            "fts_query": fts_query,
            "query_weight": query_meta["query_weight"],
            "route_weight": query_meta["route_weight"],
            "rank": int(i) + 1,
            "raw_score": float(row["_score"]),
            "score_type": "bm25_score",
        }

        if args.include_debug_text or args.use_negative_penalty:
            item.update(format_debug_text(row, args))

        results.append(item)

    return results


def dense_search_one(
    table,
    table_name: str,
    query: str,
    query_vector: np.ndarray,
    top_k: int,
    query_meta: Dict[str, Any],
    args,
) -> List[Dict[str, Any]]:
    select_cols = build_select_columns("_distance", args, force_text=args.use_negative_penalty)

    qb = table.search(query_vector, vector_column_name=args.vector_column)
    qb = apply_optional_vector_search_params(qb, args.nprobes, args.refine_factor)

    df = (
        qb.select(select_cols)
        .limit(top_k)
        .to_pandas()
    )

    results = []

    for i, row in df.iterrows():
        item = {
            "arxiv_id": str(row["arxiv_id"]),
            "title": str(row["title"]),
            "source_metadata_file": str(row["source_metadata_file"]),
            "publication_date": str(row["publication_date"]),
            "table_name": table_name,
            "route": query_meta["route"],
            "purpose": query_meta["purpose"],
            "query": query,
            "query_weight": query_meta["query_weight"],
            "route_weight": query_meta["route_weight"],
            "rank": int(i) + 1,
            "raw_score": float(row["_distance"]),
            "score_type": "dense_distance",
        }

        if args.include_debug_text or args.use_negative_penalty:
            item.update(format_debug_text(row, args))

        results.append(item)

    return results
# Fusion utilities

def initialize_fused_item(item: Dict[str, Any]) -> Dict[str, Any]:
    fused_item = {
        "arxiv_id": item["arxiv_id"],
        "title": item["title"],
        "source_metadata_file": item["source_metadata_file"],
        "publication_date": item["publication_date"],
        "rrf_score": 0.0,
        "rrf_score_before_penalty": None,
        "negative_terms_matched": [],
        "matched_tables": [],
        "matched_routes": [],
        "matched_queries": [],
        "best_bm25_rank": None,
        "best_dense_rank": None,
        "best_background_rank": None,
        "best_bm25_score": None,
        "best_dense_distance": None,
    }

    if "lexical_text" in item:
        fused_item["lexical_text"] = item["lexical_text"]
    if "semantic_text" in item:
        fused_item["semantic_text"] = item["semantic_text"]

    return fused_item


def maybe_merge_debug_text(target: Dict[str, Any], item: Dict[str, Any]) -> None:
    if "lexical_text" in item and "lexical_text" not in target:
        target["lexical_text"] = item["lexical_text"]
    if "semantic_text" in item and "semantic_text" not in target:
        target["semantic_text"] = item["semantic_text"]


def update_best_rank_fields(fused_item: Dict[str, Any], item: Dict[str, Any]) -> None:
    route = item["route"]
    rank = item["rank"]

    if route == "bm25":
        if fused_item["best_bm25_rank"] is None or rank < fused_item["best_bm25_rank"]:
            fused_item["best_bm25_rank"] = rank
            fused_item["best_bm25_score"] = item["raw_score"]

    elif route == "dense":
        if fused_item["best_dense_rank"] is None or rank < fused_item["best_dense_rank"]:
            fused_item["best_dense_rank"] = rank
            fused_item["best_dense_distance"] = item["raw_score"]

    elif route.startswith("background"):
        if fused_item["best_background_rank"] is None or rank < fused_item["best_background_rank"]:
            fused_item["best_background_rank"] = rank


def weighted_rrf_fuse(
    all_route_results: List[Dict[str, Any]],
    query_plan: Dict[str, Any],
    args,
) -> List[Dict[str, Any]]:
    fused: Dict[str, Dict[str, Any]] = {}

    for item in all_route_results:
        arxiv_id = item["arxiv_id"]

        if arxiv_id not in fused:
            fused[arxiv_id] = initialize_fused_item(item)

        contribution = (
            item["route_weight"]
            * item["query_weight"]
            / (args.rrf_k + item["rank"])
        )

        fused[arxiv_id]["rrf_score"] += contribution

        table_name = item.get("table_name", "")
        if table_name and table_name not in fused[arxiv_id]["matched_tables"]:
            fused[arxiv_id]["matched_tables"].append(table_name)

        if item["route"] not in fused[arxiv_id]["matched_routes"]:
            fused[arxiv_id]["matched_routes"].append(item["route"])

        fused[arxiv_id]["matched_queries"].append(
            {
                "table_name": table_name,
                "route": item["route"],
                "purpose": item["purpose"],
                "query": item["query"],
                "query_weight": item["query_weight"],
                "route_weight": item["route_weight"],
                "rank": item["rank"],
                "raw_score": item["raw_score"],
                "score_type": item["score_type"],
                "score_contribution": contribution,
            }
        )

        update_best_rank_fields(fused[arxiv_id], item)
        maybe_merge_debug_text(fused[arxiv_id], item)

    results = list(fused.values())

    if args.use_negative_penalty:
        apply_negative_penalty(results, query_plan, args)

    results.sort(
        key=lambda x: (
            -x["rrf_score"],
            x["best_bm25_rank"] if x["best_bm25_rank"] is not None else 10**9,
            x["best_dense_rank"] if x["best_dense_rank"] is not None else 10**9,
            x["best_background_rank"] if x["best_background_rank"] is not None else 10**9,
        )
    )

    final_results = []

    for final_rank, item in enumerate(results[: args.final_top_k], start=1):
        item["rank"] = final_rank

        if not args.include_debug_text:
            item.pop("lexical_text", None)
            item.pop("semantic_text", None)

        final_results.append(item)

    return final_results


def apply_negative_penalty(results: List[Dict[str, Any]], query_plan: Dict[str, Any], args) -> None:
    negative_terms = query_plan.get("negative_terms") or []
    negative_terms = [str(x).lower().strip() for x in negative_terms if str(x).strip()]

    if not negative_terms:
        return

    for item in results:
        text_parts = [
            str(item.get("title") or ""),
            str(item.get("lexical_text") or ""),
            str(item.get("semantic_text") or ""),
        ]
        haystack = "\n".join(text_parts).lower()

        matched = [term for term in negative_terms if term in haystack]

        if matched:
            item["rrf_score_before_penalty"] = item["rrf_score"]
            item["negative_terms_matched"] = matched
            item["rrf_score"] *= args.negative_penalty_factor
# Output utilities

def make_query_slug(query: str, max_len: int = 100) -> Optional[str]:
    query = str(query or "").strip()
    if not query:
        return None

    ascii_part = re.sub(r"[^A-Za-z0-9]+", "_", query.lower())
    ascii_part = ascii_part.strip("_")
    ascii_part = re.sub(r"_+", "_", ascii_part)

    if ascii_part:
        alnum_chars = re.findall(r"[A-Za-z0-9]", ascii_part)
        if len(alnum_chars) >= 3:
            return ascii_part[:max_len].strip("_") or None

    acronyms = re.findall(r"\b[A-Z][A-Z0-9]{1,}\b", query)
    if acronyms:
        slug = "_".join(acronyms[:3])
        return slug[:max_len].strip("_") or None

    return None


def build_run_output_paths(output_path: str, query: str):
    output_path = Path(output_path)

    if is_explicit_run_context():
        run_dir = output_path.parent
        result_jsonl = output_path
        meta_json = output_path.with_name(f"{output_path.stem}.meta.json")
        return run_dir, result_jsonl, meta_json

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    query_slug = make_query_slug(query)

    if query_slug:
        run_dir_name = f"{timestamp}_query_{query_slug}"
    else:
        run_dir_name = f"{timestamp}_{output_path.stem}"

    run_dir = output_path.parent / run_dir_name

    if run_dir.exists():
        idx = 1
        while True:
            candidate = output_path.parent / f"{run_dir_name}_{idx:02d}"
            if not candidate.exists():
                run_dir = candidate
                break
            idx += 1

    result_jsonl = run_dir / output_path.name
    meta_json = run_dir / f"{output_path.stem}.meta.json"

    return run_dir, result_jsonl, meta_json


def save_outputs(
    path: str,
    query: str,
    query_plan_result: Dict[str, Any],
    query_plan: Dict[str, Any],
    args,
    results: List[Dict[str, Any]],
    elapsed: float,
    route_counts: Dict[str, int],
) -> None:
    run_dir, result_jsonl, meta_json = build_run_output_paths(path, query)
    run_dir.mkdir(parents=True, exist_ok=True)

    with result_jsonl.open("w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    meta = {
        "query": query,
        "query_plan_ok": query_plan_result.get("ok"),
        "query_plan_attempts": query_plan_result.get("attempts"),
        "query_plan_error": query_plan_result.get("error"),
        "query_plan": query_plan,
        "raw_query_plan_response": query_plan_result.get("raw_response"),
        "config": {
            "lancedb_uri": args.lancedb_uri,
            "table_names": get_effective_table_names(args),
            "embedding_backend": args.embedding_backend,
            "embedding_use_server": args.embedding_use_server,
            "embedding_server_url": args.embedding_server_url,
            "embedding_server_model": args.embedding_server_model,
            "embedding_model_path": args.embedding_model_path,
            "embedding_gpu_memory_utilization": args.embedding_gpu_memory_utilization,
            "embedding_max_model_len": args.embedding_max_model_len,
            "bm25_top_k": args.bm25_top_k,
            "dense_top_k": args.dense_top_k,
            "background_top_k": args.background_top_k,
            "background_routes": args.background_routes,
            "final_top_k": args.final_top_k,
            "rrf_k": args.rrf_k,
            "nprobes": args.nprobes,
            "refine_factor": args.refine_factor,
            "include_debug_text": args.include_debug_text,
            "use_negative_penalty": args.use_negative_penalty,
            "negative_penalty_factor": args.negative_penalty_factor if args.use_negative_penalty else None,
        },
        "summary": {
            "elapsed_seconds": elapsed,
            "route_counts": route_counts,
            "final_results": len(results),
        },
        "output": {
            "run_dir": str(run_dir),
            "result_jsonl": str(result_jsonl),
            "meta_json": str(meta_json),
        },
    }

    with meta_json.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n========== Saved Outputs ==========")
    print(f"Run directory: {run_dir}")
    print(f"Results JSONL: {result_jsonl}")
    print(f"Meta JSON: {meta_json}")
    print("===================================")


def print_query_plan_summary(query_plan: Dict[str, Any]) -> None:
    print("\n========== QueryPlan ==========")
    print(f"normalized_query: {query_plan['normalized_query']}")
    print(f"query_intent: {query_plan['query_intent']}")
    print(f"query_type: {query_plan['query_type']}")
    print(f"primary_domain: {query_plan['domain_scope']['primary_domain']}")
    print(f"retrieval_weights: {query_plan['retrieval_weights']}")

    print("\nBM25 queries:")
    for i, q in enumerate(query_plan["bm25_queries"], start=1):
        print(f"  {i}. [{q['purpose']}, w={q['weight']}] {q['query']}")

    print("\nDense queries:")
    for i, q in enumerate(query_plan["dense_queries"], start=1):
        print(f"  {i}. [{q['purpose']}, w={q['weight']}] {q['query']}")

    print("\nBackground queries:")
    for i, q in enumerate(query_plan["background_queries"], start=1):
        print(f"  {i}. [{q['purpose']}, w={q['weight']}] {q['query']}")

    print("\nNegative terms:")
    for term in query_plan.get("negative_terms", []):
        print(f"  - {term}")
    print("===============================")


def print_results(results: List[Dict[str, Any]], print_top_k: int) -> None:
    print("\n========== Final QueryPlan Hybrid Results ==========")

    for item in results[:print_top_k]:
        print("----------------------------------------")
        print(f"Rank: {item['rank']}")
        print(f"arxiv_id: {item['arxiv_id']}")
        print(f"title: {item['title']}")
        print(f"publication_date: {item['publication_date']}")
        print(f"rrf_score: {item['rrf_score']:.8f}")
        print(f"matched_tables: {item.get('matched_tables', [])}")
        print(f"matched_routes: {item['matched_routes']}")
        print(f"best_bm25_rank: {item['best_bm25_rank']} | best_bm25_score: {item['best_bm25_score']}")
        print(f"best_dense_rank: {item['best_dense_rank']} | best_dense_distance: {item['best_dense_distance']}")
        print(f"best_background_rank: {item['best_background_rank']}")
        print(f"source_metadata_file: {item['source_metadata_file']}")

        top_matches = sorted(
            item["matched_queries"],
            key=lambda x: -x["score_contribution"],
        )[:5]

        print("top matched_queries:")
        for mq in top_matches:
            print(
                f"  - table={mq.get('table_name', '')} route={mq['route']} "
                f"purpose={mq['purpose']} rank={mq['rank']} "
                f"contrib={mq['score_contribution']:.6f} query={mq['query']}"
            )

        if item.get("negative_terms_matched"):
            print(f"negative_terms_matched: {item['negative_terms_matched']}")

        if "lexical_text" in item:
            print(f"lexical_text preview: {item['lexical_text'][:300].replace(chr(10), ' ')}")
        if "semantic_text" in item:
            print(f"semantic_text preview: {item['semantic_text'][:300].replace(chr(10), ' ')}")

    print("====================================================")
# Main execution

def collect_route_queries(query_plan: Dict[str, Any], args) -> List[Dict[str, Any]]:
    weights = query_plan["retrieval_weights"]
    route_queries = []

    for q in query_plan["bm25_queries"]:
        route_queries.append(
            {
                "route": "bm25",
                "query": q["query"],
                "purpose": q["purpose"],
                "query_weight": q["weight"],
                "route_weight": weights["bm25_weight"],
                "top_k": args.bm25_top_k,
            }
        )

    for q in query_plan["dense_queries"]:
        route_queries.append(
            {
                "route": "dense",
                "query": q["query"],
                "purpose": q["purpose"],
                "query_weight": q["weight"],
                "route_weight": weights["dense_weight"],
                "top_k": args.dense_top_k,
            }
        )

    if args.background_routes != "none":
        for q in query_plan["background_queries"]:
            if args.background_routes in {"bm25", "both"}:
                route_queries.append(
                    {
                        "route": "background_bm25",
                        "query": q["query"],
                        "purpose": q["purpose"],
                        "query_weight": q["weight"],
                        "route_weight": weights["background_weight"],
                        "top_k": args.background_top_k,
                    }
                )

            if args.background_routes in {"dense", "both"}:
                route_queries.append(
                    {
                        "route": "background_dense",
                        "query": q["query"],
                        "purpose": q["purpose"],
                        "query_weight": q["weight"],
                        "route_weight": weights["background_weight"],
                        "top_k": args.background_top_k,
                    }
                )

    return route_queries

def list_lancedb_tables(db):
    try:
        tables_obj = db.list_tables()
    except Exception:
        tables_obj = db.table_names()

    # Newer LanceDB may return an object like:
    # TableNamesPage(tables=[...], page_token=None)
    if hasattr(tables_obj, "tables"):
        tables_obj = tables_obj.tables
    elif isinstance(tables_obj, dict) and "tables" in tables_obj:
        tables_obj = tables_obj["tables"]

    names = []

    for item in tables_obj:
        if isinstance(item, str):
            names.append(item)
            continue

        elif isinstance(item, dict):
            if "tables" in item and isinstance(item["tables"], list):
                names.extend(str(x) for x in item["tables"] if x)
                continue
            name = item.get("name") or item.get("table_name")
            if name:
                names.append(str(name))
            continue

        # Defensive handling for tuple-like outputs such as:
        # ("tables", ["meta_all_2020", ...])
        if isinstance(item, tuple) and len(item) == 2:
            key, value = item
            if key == "tables" and isinstance(value, list):
                names.extend(str(x) for x in value if x)
                continue
            if value is None:
                continue
            if isinstance(value, str):
                names.append(value)
                continue

        text = str(item)
        if text and text not in {"None"}:
            names.append(text)
    return names


def open_configured_tables(db, table_names: List[str]):
    available_tables = set(list_lancedb_tables(db))
    opened = []

    for table_name in table_names:
        if table_name not in available_tables:
            raise FileNotFoundError(
                f"Missing LanceDB table: {table_name}. "
                f"Available tables: {sorted(available_tables)}"
            )
        opened.append((table_name, db.open_table(table_name)))

    return opened


def run_retrieval(query_plan: Dict[str, Any], args) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    db = lancedb.connect(args.lancedb_uri)

    table_names = get_effective_table_names(args)
    tables = open_configured_tables(db, table_names)

    route_queries = collect_route_queries(query_plan, args)

    all_results = []
    route_counts = {}

    dense_route_queries = [
        q for q in route_queries
        if q["route"] in {"dense", "background_dense"}
    ]

    dense_vectors_by_query = {}

    if dense_route_queries:
        dense_texts = [
            build_dense_query(
                q["query"],
                instruction=args.query_instruction,
                use_instruction=not args.no_query_instruction,
            )
            for q in dense_route_queries
        ]

        print(f"\n[Embedding] Embedding {len(dense_texts)} dense/background dense queries...")
        dense_vectors = embed_texts(args, dense_texts)

        for q, vec in zip(dense_route_queries, dense_vectors):
            dense_vectors_by_query[(q["route"], q["query"], q["purpose"])] = vec

    total_jobs = len(tables) * len(route_queries)
    job_idx = 0

    for table_name, table in tables:
        for q in route_queries:
            job_idx += 1
            route = q["route"]

            print(
                f"\n[{job_idx}/{total_jobs}] table={table_name} "
                f"route={route} purpose={q['purpose']} top_k={q['top_k']}"
            )
            print(f"query: {q['query']}")

            if route in {"bm25", "background_bm25"}:
                results = bm25_search_one(
                    table=table,
                    table_name=table_name,
                    query=q["query"],
                    top_k=q["top_k"],
                    query_meta=q,
                    args=args,
                )

            elif route in {"dense", "background_dense"}:
                vec = dense_vectors_by_query[(q["route"], q["query"], q["purpose"])]
                results = dense_search_one(
                    table=table,
                    table_name=table_name,
                    query=q["query"],
                    query_vector=vec,
                    top_k=q["top_k"],
                    query_meta=q,
                    args=args,
                )

            else:
                raise ValueError(f"Unknown route: {route}")

            print(f"got {len(results)} results.")

            route_key = f"{table_name}:{route}"
            route_counts[route_key] = route_counts.get(route_key, 0) + len(results)
            all_results.extend(results)

    fused_results = weighted_rrf_fuse(
        all_route_results=all_results,
        query_plan=query_plan,
        args=args,
    )

    return fused_results, route_counts


def main():
    args = parse_args()

    print("========== QueryPlan Hybrid Retrieval ==========")
    print(f"Query: {args.query}")
    print(f"LanceDB URI: {args.lancedb_uri}")
    print(f"Tables: {get_effective_table_names(args)}")
    print(f"Embedding backend: {args.embedding_backend}")
    print(f"Embedding mode: {'C/S server' if args.embedding_backend == 'server' else 'local transformers'}")
    print(f"Embedding server: {args.embedding_server_url}")
    print(f"Embedding local model: {args.embedding_model_path}")
    print(f"Embedding GPU memory utilization: {args.embedding_gpu_memory_utilization}")
    print(f"Output path base: {args.output_path}")
    print("================================================")

    start = time.time()

    if args.query_plan_path:
        print(f"\nLoading QueryPlan from: {args.query_plan_path}")
        query_plan = load_query_plan_from_path(args.query_plan_path, args.query)
        query_plan_result = {
            "ok": True,
            "query_plan": query_plan,
            "raw_response": None,
            "attempts": 0,
            "error": None,
        }
    else:
        query_plan_result = call_query_planner(args)
        query_plan = query_plan_result["query_plan"]

    print_query_plan_summary(query_plan)

    results, route_counts = run_retrieval(query_plan, args)

    elapsed = time.time() - start

    print_results(results, args.print_top_k)

    print("\n========== Summary ==========")
    print(f"Final results: {len(results)}")
    print(f"Route counts: {route_counts}")
    print(f"Elapsed time: {elapsed:.2f} seconds")
    print("=============================")

    if not args.no_save:
        save_outputs(
            path=args.output_path,
            query=args.query,
            query_plan_result=query_plan_result,
            query_plan=query_plan,
            args=args,
            results=results,
            elapsed=elapsed,
            route_counts=route_counts,
        )


if __name__ == "__main__":
    main()
