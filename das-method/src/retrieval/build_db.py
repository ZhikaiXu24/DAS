#!/usr/bin/env python3
"""Build or incrementally update yearly DAS retrieval LanceDB tables."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


VECTOR_DIM = 1024
PROJECT_ROOT = Path.cwd()
DEFAULT_LANCEDB_URI = str(PROJECT_ROOT / "data" / "retrieval_lancedb")
DEFAULT_METADATA_ROOT_TEMPLATE = str(PROJECT_ROOT / "data" / "metadata" / "{year}")
DEFAULT_JSONL_OUTPUT_DIR = str(PROJECT_ROOT / "data" / "retrieval_jsonl")
DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "models" / "embedding_model")
DEFAULT_ENCODE_BATCH_SIZE = 64
DEFAULT_GPU_MEMORY_UTILIZATION = 0.90
DEFAULT_MAX_MODEL_LEN = 8192
DEFAULT_NUM_PARTITIONS = 256
DEFAULT_NUM_SUB_VECTORS = 64

ARXIV_ID_RE = re.compile(r"(?:^|_)(\d{4}\.\d{4,5})(?:v\d+)?_processed\.json$")

@dataclass
class ScanStats:
    metadata_root_missing: bool = False
    metadata_files_scanned: int = 0
    unique_arxiv_ids_discovered: int = 0
    duplicate_arxiv_ids: int = 0
    bad_filename_count: int = 0
    bad_json_count: int = 0
    missing_title_count: int = 0
    missing_lexical_text_count: int = 0
    missing_semantic_text_count: int = 0
    month_warnings: List[str] = field(default_factory=list)


@dataclass
class YearResult:
    year: str
    months: List[str]
    jsonl_path: Path
    raw_table_name: str
    embedding_table_name: str
    lancedb_uri: str
    stats: ScanStats
    discovered_records: int = 0
    jsonl_rows_written: int = 0
    raw_rows_written: int = 0
    embedding_rows_written: int = 0
    skipped_existing_rows: int = 0
    skipped_empty_embedding_rows: int = 0
    final_row_count: int = 0


def import_lancedb():
    try:
        import lancedb
    except ImportError as exc:
        raise RuntimeError("Missing dependency: lancedb. Install project requirements before building retrieval DB.") from exc
    return lancedb


def import_pyarrow():
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise RuntimeError("Missing dependency: pyarrow. Install project requirements before building retrieval DB.") from exc
    return pa


def import_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Missing dependency: numpy. Install project requirements before building retrieval DB.") from exc
    return np


def raw_schema():
    pa = import_pyarrow()
    return pa.schema(
        [
            pa.field("arxiv_id", pa.string()),
            pa.field("title", pa.large_string()),
            pa.field("source_metadata_file", pa.large_string()),
            pa.field("publication_date", pa.string()),
            pa.field("lexical_text", pa.large_string()),
            pa.field("semantic_text", pa.large_string()),
        ]
    )


def embedding_schema():
    pa = import_pyarrow()
    return pa.schema(
        [
            pa.field("arxiv_id", pa.string()),
            pa.field("title", pa.large_string()),
            pa.field("source_metadata_file", pa.large_string()),
            pa.field("publication_date", pa.string()),
            pa.field("lexical_text", pa.large_string()),
            pa.field("semantic_text", pa.large_string()),
            pa.field("vector", pa.list_(pa.float32(), list_size=VECTOR_DIM)),
        ]
    )


def read_project_config_defaults() -> Dict[str, Any]:
    from das_method.retrieval import settings

    return {
        "lancedb_uri": settings.GLOBAL_LANCEDB_URI,
        "model_path": settings.GLOBAL_EMBEDDING_LOCAL_MODEL_PATH,
        "gpu_memory_utilization": settings.GLOBAL_EMBEDDING_GPU_MEMORY_UTILIZATION,
        "max_model_len": settings.GLOBAL_EMBEDDING_MAX_MODEL_LEN,
    }


def safe_get(d: Dict[str, Any], *keys: str, default=None):
    cur: Any = d
    for key in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
    return cur if cur is not None else default


def as_list(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, list):
        return [str(v).strip() for v in x if str(v).strip()]
    if isinstance(x, str):
        x = x.strip()
        return [x] if x else []
    return [str(x).strip()] if str(x).strip() else []


def join_list(x: Any, sep: str = "; ") -> str:
    return sep.join(as_list(x))


def extract_arxiv_id(path: Path) -> Optional[str]:
    match = ARXIV_ID_RE.search(path.name)
    return match.group(1) if match else None


def metadata_quality_score(meta: Dict[str, Any]) -> int:
    score = 0
    title = safe_get(meta, "basic_info", "title", default="")
    file_path = safe_get(meta, "basic_info", "file_path", default="")
    keywords = safe_get(meta, "categorization", "keywords", default=[])
    method_name = safe_get(meta, "method_details", "method_name", default="")
    architecture = safe_get(meta, "method_details", "architecture_description", default="")
    motivation = safe_get(meta, "research_logic", "motivation", default="")
    key_insights = safe_get(meta, "research_logic", "key_insights", default="")
    conclusion = safe_get(meta, "research_logic", "conclusion", default="")
    datasets = safe_get(meta, "dataset_info", "datasets_used_for_eval", default=[])

    if title:
        score += 2
    if file_path:
        score += 2
    if as_list(keywords):
        score += 1
    if method_name:
        score += 1
    if architecture:
        score += 1
    if motivation:
        score += 1
    if key_insights:
        score += 1
    if conclusion:
        score += 1
    if as_list(datasets):
        score += 1

    return score


def build_main_results_text(meta: Dict[str, Any]) -> str:
    results = safe_get(meta, "evaluation", "main_results", default=[])
    if not isinstance(results, list):
        return ""

    parts = []
    for item in results:
        if not isinstance(item, dict):
            continue
        dataset = item.get("dataset")
        metric = item.get("metric")
        value = item.get("value")
        comparison = item.get("comparison")

        line_parts = []
        if dataset:
            line_parts.append(f"dataset: {dataset}")
        if metric:
            line_parts.append(f"metric: {metric}")
        if value:
            line_parts.append(f"value: {value}")
        if comparison:
            line_parts.append(f"comparison: {comparison}")

        if line_parts:
            parts.append(", ".join(line_parts))

    return " | ".join(parts)


def build_lexical_text(meta: Dict[str, Any]) -> str:
    title = safe_get(meta, "basic_info", "title", default="")
    task_category = safe_get(meta, "categorization", "task_category", default="")
    keywords = safe_get(meta, "categorization", "keywords", default=[])

    pipeline_type = safe_get(meta, "technical_attributes", "pipeline_type", default="")
    learning_paradigm = safe_get(meta, "technical_attributes", "learning_paradigm", default="")
    knowledge_source = safe_get(meta, "technical_attributes", "knowledge_source", default="")
    backbone_model = safe_get(meta, "technical_attributes", "backbone_model", default="")

    method_name = safe_get(meta, "method_details", "method_name", default="")
    innovations = safe_get(meta, "method_details", "innovations", default=[])

    new_dataset_name = safe_get(meta, "dataset_info", "new_dataset_name", default="")
    datasets_used = safe_get(meta, "dataset_info", "datasets_used_for_eval", default=[])

    main_results_text = build_main_results_text(meta)
    lines = []

    if title:
        lines.extend([f"Title: {title}"] * 3)
    if task_category:
        lines.extend([f"Task Category: {task_category}"] * 2)
    if keywords:
        lines.extend([f"Keywords: {join_list(keywords)}"] * 2)
    if method_name:
        lines.extend([f"Method: {method_name}"] * 2)
    if datasets_used:
        lines.extend([f"Datasets: {join_list(datasets_used)}"] * 2)
    if new_dataset_name:
        lines.extend([f"New Dataset: {new_dataset_name}"] * 2)
    if backbone_model:
        lines.append(f"Backbone Model: {backbone_model}")
    if pipeline_type:
        lines.append(f"Pipeline Type: {pipeline_type}")
    if learning_paradigm:
        lines.append(f"Learning Paradigm: {learning_paradigm}")
    if knowledge_source:
        lines.append(f"Knowledge Source: {knowledge_source}")
    if innovations:
        lines.append(f"Innovations: {join_list(innovations)}")
    if main_results_text:
        lines.append(f"Evaluation Results: {main_results_text}")

    return "\n".join(lines).strip()


def build_semantic_text(meta: Dict[str, Any]) -> str:
    title = safe_get(meta, "basic_info", "title", default="")
    task_category = safe_get(meta, "categorization", "task_category", default="")
    keywords = safe_get(meta, "categorization", "keywords", default=[])

    pipeline_type = safe_get(meta, "technical_attributes", "pipeline_type", default="")
    learning_paradigm = safe_get(meta, "technical_attributes", "learning_paradigm", default="")
    knowledge_source = safe_get(meta, "technical_attributes", "knowledge_source", default="")
    backbone_model = safe_get(meta, "technical_attributes", "backbone_model", default="")

    method_name = safe_get(meta, "method_details", "method_name", default="")
    architecture = safe_get(meta, "method_details", "architecture_description", default="")
    innovations = safe_get(meta, "method_details", "innovations", default=[])

    contributed_new_dataset = safe_get(meta, "dataset_info", "contributed_new_dataset", default=None)
    new_dataset_name = safe_get(meta, "dataset_info", "new_dataset_name", default="")
    datasets_used = safe_get(meta, "dataset_info", "datasets_used_for_eval", default=[])

    motivation = safe_get(meta, "research_logic", "motivation", default="")
    key_insights = safe_get(meta, "research_logic", "key_insights", default="")
    conclusion = safe_get(meta, "research_logic", "conclusion", default="")
    limitations = safe_get(meta, "evaluation", "limitations", default="")
    main_results_text = build_main_results_text(meta)

    parts = []
    if title:
        parts.append(f"Title: {title}.")
    if task_category:
        parts.append(f"This paper belongs to the task category of {task_category}.")
    if keywords:
        parts.append(f"The main keywords are {join_list(keywords, ', ')}.")

    tech_parts = []
    if pipeline_type:
        tech_parts.append(f"pipeline type: {pipeline_type}")
    if learning_paradigm:
        tech_parts.append(f"learning paradigm: {learning_paradigm}")
    if knowledge_source:
        tech_parts.append(f"knowledge source: {knowledge_source}")
    if backbone_model:
        tech_parts.append(f"backbone model: {backbone_model}")
    if tech_parts:
        parts.append("The technical attributes include " + "; ".join(tech_parts) + ".")

    if method_name:
        parts.append(f"The paper proposes or studies {method_name}.")
    if motivation:
        parts.append(f"The motivation is: {motivation}")
    if architecture:
        parts.append(f"The architecture and method are: {architecture}")
    if innovations:
        parts.append(f"The key innovations are: {join_list(innovations)}.")

    dataset_parts = []
    if contributed_new_dataset is True and new_dataset_name:
        dataset_parts.append(f"it contributes a new dataset named {new_dataset_name}")
    if datasets_used:
        dataset_parts.append(f"it evaluates on {join_list(datasets_used, ', ')}")
    if dataset_parts:
        parts.append("For datasets, " + "; ".join(dataset_parts) + ".")

    if main_results_text:
        parts.append(f"The main evaluation results are: {main_results_text}")
    if key_insights:
        parts.append(f"The key insights are: {key_insights}")
    if conclusion:
        parts.append(f"The conclusion is: {conclusion}")
    if limitations:
        parts.append(f"The limitations are: {limitations}")

    return "\n".join(parts).strip()


def normalize_record(arxiv_id: str, meta: Dict[str, Any], source_file: Path) -> Dict[str, Any]:
    if not isinstance(meta, dict):
        meta = {}

    basic_info = meta.get("basic_info", {})
    basic = basic_info if isinstance(basic_info, dict) else {}
    title = basic.get("title") or ""
    publication_date = basic.get("publication_date") or source_file.parent.name

    return {
        "arxiv_id": arxiv_id,
        "title": title,
        "source_metadata_file": str(source_file),
        "publication_date": publication_date,
        "lexical_text": build_lexical_text(meta),
        "semantic_text": build_semantic_text(meta),
    }


def normalize_months(year: str, months: Optional[Sequence[str]]) -> List[str]:
    if not months:
        return [f"{year}-{m:02d}" for m in range(1, 13)]

    normalized = []
    for month in months:
        item = str(month).strip()
        if not item:
            continue
        if re.fullmatch(r"\d{2}", item):
            normalized.append(f"{year}-{item}")
        elif re.fullmatch(r"\d{4}-\d{2}", item):
            normalized.append(item)
        else:
            raise ValueError(f"Invalid month value: {item}. Expected MM or YYYY-MM.")

    return normalized


def jsonl_path_for_year(output_dir: Path, year: str) -> Path:
    return output_dir / f"papers_{year}_for_retrieval.jsonl"


def raw_table_name(year: str) -> str:
    return f"meta_raw_{year}"


def embedding_table_name(year: str) -> str:
    return f"meta_all_{year}"


def scan_metadata_for_year(year: str, months: List[str], metadata_root_template: str) -> tuple[List[Dict[str, Any]], ScanStats]:
    input_root = Path(metadata_root_template.format(year=year))
    stats = ScanStats()

    if not input_root.exists():
        print(f"[WARN] Metadata root does not exist for year {year}: {input_root}")
        stats.metadata_root_missing = True
        return [], stats

    candidates_by_arxiv_id: Dict[str, List[Path]] = {}

    for month in months:
        month_dir = input_root / month
        if not month_dir.exists():
            warning = f"[WARN] Missing month directory: {month_dir}"
            print(warning)
            stats.month_warnings.append(warning)
            continue

        for path in sorted(month_dir.glob("*.json")):
            stats.metadata_files_scanned += 1
            arxiv_id = extract_arxiv_id(path)
            if not arxiv_id:
                stats.bad_filename_count += 1
                continue
            candidates_by_arxiv_id.setdefault(arxiv_id, []).append(path)

    stats.unique_arxiv_ids_discovered = len(candidates_by_arxiv_id)
    records = []

    arxiv_ids = sorted(candidates_by_arxiv_id.keys())
    iterator: Iterable[str]
    if tqdm is not None:
        iterator = tqdm(arxiv_ids, total=len(arxiv_ids), desc=f"Scanning metadata {year}", unit="paper")
    else:
        iterator = arxiv_ids

    for arxiv_id in iterator:
        paths = candidates_by_arxiv_id[arxiv_id]
        if len(paths) > 1:
            stats.duplicate_arxiv_ids += len(paths) - 1

        best_meta = None
        best_path = None
        best_score = -1

        for path in paths:
            try:
                with path.open("r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception as exc:
                stats.bad_json_count += 1
                print(f"[WARN] Failed to load JSON: {path} | {exc}")
                continue

            if not isinstance(meta, dict):
                stats.bad_json_count += 1
                print(f"[WARN] Non-dict metadata JSON ignored: {path} | type={type(meta).__name__}")
                continue

            score = metadata_quality_score(meta)
            if score > best_score:
                best_meta = meta
                best_path = path
                best_score = score

        if best_meta is None or best_path is None:
            continue

        record = normalize_record(arxiv_id, best_meta, best_path)
        if not record.get("title"):
            stats.missing_title_count += 1
        if not record.get("lexical_text"):
            stats.missing_lexical_text_count += 1
        if not record.get("semantic_text"):
            stats.missing_semantic_text_count += 1
        records.append(record)

    return records, stats


def read_jsonl_ids(path: Path) -> Set[str]:
    ids: Set[str] = set()
    if not path.exists():
        return ids
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                print(f"[WARN] Bad JSONL line ignored in {path}:{line_no}")
                continue
            arxiv_id = rec.get("arxiv_id") or rec.get("paper_id")
            if arxiv_id:
                ids.add(str(arxiv_id))
    return ids


def ensure_trailing_newline(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
    with path.open("ab") as f:
        f.write(b"\n")


def write_jsonl(records: List[Dict[str, Any]], path: Path, mode: str, existing_ids: Set[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    open_mode = "w" if mode == "rebuild" else "a"
    if open_mode == "a":
        ensure_trailing_newline(path)

    written = 0
    with path.open(open_mode, encoding="utf-8") as f:
        for rec in records:
            arxiv_id = str(rec.get("arxiv_id") or "")
            if mode == "append" and arxiv_id in existing_ids:
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
            existing_ids.add(arxiv_id)
    return written


def db_table_names(db) -> Set[str]:
    def normalize_table_names(items) -> Set[str]:
        names: Set[str] = set()
        for item in items:
            if isinstance(item, str):
                names.add(item)
            elif isinstance(item, dict):
                name = item.get("name") or item.get("table_name")
                if name:
                    names.add(str(name))
            else:
                names.add(str(item))
        return names

    try:
        return normalize_table_names(db.list_tables())
    except Exception:
        return normalize_table_names(db.table_names())


def load_existing_table_ids(db, table_name: str) -> Set[str]:
    if table_name not in db_table_names(db):
        return set()
    table = db.open_table(table_name)
    try:
        df = table.to_pandas()
    except Exception as exc:
        print(f"[WARN] Failed to load existing arxiv_ids from {table_name}: {exc}")
        return set()
    if "arxiv_id" not in df.columns:
        return set()
    return set(df["arxiv_id"].astype(str).tolist())


def create_or_open_table(db, table_name: str, schema, mode: str):
    if mode == "rebuild":
        return db.create_table(table_name, schema=schema, mode="overwrite")

    if table_name in db_table_names(db):
        return db.open_table(table_name)

    try:
        return db.open_table(table_name)
    except Exception:
        pass

    try:
        return db.create_table(table_name, schema=schema)
    except ValueError as exc:
        if "already exists" in str(exc):
            return db.open_table(table_name)
        raise


def add_raw_rows(db, table_name: str, records: List[Dict[str, Any]], mode: str) -> int:
    if not records:
        return 0
    pa = import_pyarrow()
    schema = raw_schema()
    table = create_or_open_table(db, table_name, schema, mode)
    existing_ids = set() if mode == "rebuild" else load_existing_table_ids(db, table_name)
    rows = []
    for rec in records:
        arxiv_id = str(rec.get("arxiv_id") or "")
        if mode == "append" and arxiv_id in existing_ids:
            continue
        rows.append(
            {
                "arxiv_id": arxiv_id,
                "title": str(rec.get("title") or ""),
                "source_metadata_file": str(rec.get("source_metadata_file") or ""),
                "publication_date": str(rec.get("publication_date") or ""),
                "lexical_text": str(rec.get("lexical_text") or ""),
                "semantic_text": str(rec.get("semantic_text") or ""),
            }
        )

    if rows:
        table.add(pa.Table.from_pylist(rows, schema=schema))
    return len(rows)


def extract_embedding(output) -> List[float]:
    outputs = output.outputs
    if hasattr(outputs, "embedding"):
        return outputs.embedding
    if hasattr(outputs, "data"):
        return outputs.data
    if isinstance(outputs, list) and outputs:
        first = outputs[0]
        if hasattr(first, "embedding"):
            return first.embedding
        if hasattr(first, "data"):
            return first.data
    raise TypeError(f"Unknown vLLM embedding output format: {type(outputs)}")


def load_local_embedding_model(args):
    from vllm import LLM

    print("Loading local vLLM embedding model...")
    print(f"Model path: {args.model_path}")
    print(f"GPU memory utilization: {args.gpu_memory_utilization}")
    print(f"Max model len: {args.max_model_len}")

    return LLM(
        model=args.model_path,
        runner="pooling",
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        convert="embed",
    )


def process_embedding_batch(llm, batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    np = import_numpy()
    texts = [(rec.get("semantic_text") or rec.get("title") or "") for rec in batch]
    outputs = llm.encode(texts, pooling_task="embed")
    embeddings = np.array([extract_embedding(o) for o in outputs], dtype=np.float32)

    if embeddings.ndim != 2 or embeddings.shape[1] != VECTOR_DIM:
        raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")

    rows = []
    for rec, emb in zip(batch, embeddings):
        rows.append(
            {
                "arxiv_id": str(rec.get("arxiv_id") or ""),
                "title": str(rec.get("title") or ""),
                "source_metadata_file": str(rec.get("source_metadata_file") or ""),
                "publication_date": str(rec.get("publication_date") or ""),
                "lexical_text": str(rec.get("lexical_text") or ""),
                "semantic_text": str(rec.get("semantic_text") or rec.get("title") or ""),
                "vector": emb.astype(np.float32).tolist(),
            }
        )
    return rows


def add_embedding_rows(db, table_name: str, records: List[Dict[str, Any]], args, mode: str) -> tuple[int, int, int]:
    pa = import_pyarrow()
    schema = embedding_schema()
    table = create_or_open_table(db, table_name, schema, mode)
    existing_ids = set() if mode == "rebuild" else load_existing_table_ids(db, table_name)
    pending = []
    skipped_existing = 0
    skipped_empty = 0

    for rec in records:
        arxiv_id = str(rec.get("arxiv_id") or "")
        if mode == "append" and arxiv_id in existing_ids:
            skipped_existing += 1
            continue
        text = rec.get("semantic_text") or rec.get("title")
        if not arxiv_id or not text:
            skipped_empty += 1
            continue
        pending.append(rec)

    if not pending:
        return 0, skipped_existing, skipped_empty

    llm = load_local_embedding_model(args)
    written = 0
    iterator = range(0, len(pending), args.encode_batch_size)
    if tqdm is not None:
        iterator = tqdm(iterator, total=(len(pending) + args.encode_batch_size - 1) // args.encode_batch_size, desc=f"Embedding {table_name}", unit="batch")

    for start in iterator:
        batch = pending[start:start + args.encode_batch_size]
        rows = process_embedding_batch(llm, batch)
        if rows:
            table.add(pa.Table.from_pylist(rows, schema=schema))
            written += len(rows)

    return written, skipped_existing, skipped_empty


def create_indices(db, table_name: str, num_partitions: int, num_sub_vectors: int) -> None:
    table = db.open_table(table_name)
    if table.count_rows() == 0:
        print(f"[WARN] Skip indices for empty table: {table_name}")
        return

    print(f"Creating FTS index on {table_name}.lexical_text")
    try:
        table.create_fts_index("lexical_text", replace=True, with_position=True)
    except TypeError:
        table.create_fts_index("lexical_text", replace=True)

    print(f"Creating vector index on {table_name}.vector")
    table.create_index(
        vector_column_name="vector",
        index_type="IVF_PQ",
        metric="cosine",
        num_partitions=num_partitions,
        num_sub_vectors=num_sub_vectors,
        replace=True,
    )


def validate_rebuild_safety(args, years: List[str]) -> None:
    if args.mode != "rebuild":
        return
    if args.force:
        return

    lancedb = import_lancedb()
    db = lancedb.connect(args.lancedb_uri)
    existing_tables = db_table_names(db)
    conflicts = []
    for year in years:
        jsonl_path = jsonl_path_for_year(Path(args.jsonl_output_dir), year)
        if raw_table_name(year) in existing_tables:
            conflicts.append(raw_table_name(year))
        if embedding_table_name(year) in existing_tables:
            conflicts.append(embedding_table_name(year))
        if jsonl_path.exists():
            conflicts.append(str(jsonl_path))

    if conflicts:
        raise RuntimeError(
            "Refusing rebuild without --force because existing outputs would be overwritten: "
            + ", ".join(conflicts)
        )


def drop_year_tables_for_rebuild(db, year: str, skip_raw: bool) -> None:
    names = db_table_names(db)
    targets = [embedding_table_name(year)]
    if not skip_raw:
        targets.append(raw_table_name(year))
    for table_name in targets:
        if table_name in names:
            print(f"[Force] Dropping table: {table_name}")
            db.drop_table(table_name)


def process_year(year: str, months: List[str], args) -> YearResult:
    jsonl_path = jsonl_path_for_year(Path(args.jsonl_output_dir), year)
    raw_name = raw_table_name(year)
    embed_name = embedding_table_name(year)

    print("\n" + "=" * 72)
    print(f"Year: {year}")
    print(f"Months: {months}")
    print(f"Mode: {args.mode}")
    print(f"LanceDB URI: {args.lancedb_uri}")
    print(f"JSONL path: {jsonl_path}")
    print(f"Raw table: {raw_name}")
    print(f"Embedding table: {embed_name}")
    print("=" * 72)

    records, stats = scan_metadata_for_year(year, months, args.metadata_root_template)
    lancedb = import_lancedb()
    db = lancedb.connect(args.lancedb_uri)

    if stats.metadata_root_missing:
        result = YearResult(
            year=year,
            months=months,
            jsonl_path=jsonl_path,
            raw_table_name=raw_name,
            embedding_table_name=embed_name,
            lancedb_uri=args.lancedb_uri,
            stats=stats,
            final_row_count=0,
        )
        print_year_result(result)
        return result

    if args.mode == "rebuild":
        drop_year_tables_for_rebuild(db, year, args.skip_raw)

    existing_jsonl_ids = set() if args.mode == "rebuild" else read_jsonl_ids(jsonl_path)
    jsonl_written = write_jsonl(records, jsonl_path, args.mode, existing_jsonl_ids)

    raw_written = 0
    if not args.skip_raw:
        raw_written = add_raw_rows(db, raw_name, records, args.mode)

    embedding_written, skipped_existing, skipped_empty = add_embedding_rows(db, embed_name, records, args, args.mode)

    if not args.skip_index:
        create_indices(db, embed_name, args.num_partitions, args.num_sub_vectors)

    final_row_count = db.open_table(embed_name).count_rows() if embed_name in db_table_names(db) else 0

    result = YearResult(
        year=year,
        months=months,
        jsonl_path=jsonl_path,
        raw_table_name=raw_name,
        embedding_table_name=embed_name,
        lancedb_uri=args.lancedb_uri,
        stats=stats,
        discovered_records=len(records),
        jsonl_rows_written=jsonl_written,
        raw_rows_written=raw_written,
        embedding_rows_written=embedding_written,
        skipped_existing_rows=skipped_existing,
        skipped_empty_embedding_rows=skipped_empty,
        final_row_count=final_row_count,
    )
    print_year_result(result)
    return result


def print_year_result(result: YearResult) -> None:
    s = result.stats
    print("\n========== Retrieval DB Build Summary ==========")
    print(f"year: {result.year}")
    print(f"months: {result.months}")
    print(f"metadata files scanned: {s.metadata_files_scanned}")
    print(f"unique arxiv ids discovered: {s.unique_arxiv_ids_discovered}")
    print(f"duplicate arxiv ids: {s.duplicate_arxiv_ids}")
    print(f"bad filename count: {s.bad_filename_count}")
    print(f"bad json count: {s.bad_json_count}")
    print(f"missing title count: {s.missing_title_count}")
    print(f"missing lexical_text count: {s.missing_lexical_text_count}")
    print(f"missing semantic_text count: {s.missing_semantic_text_count}")
    print(f"jsonl rows written: {result.jsonl_rows_written}")
    print(f"raw rows written: {result.raw_rows_written}")
    print(f"embedding rows written: {result.embedding_rows_written}")
    print(f"skipped existing rows: {result.skipped_existing_rows}")
    print(f"skipped empty embedding rows: {result.skipped_empty_embedding_rows}")
    print(f"final row count: {result.final_row_count}")
    print(f"output JSONL path: {result.jsonl_path}")
    print(f"raw table name: {result.raw_table_name}")
    print(f"embedding table name: {result.embedding_table_name}")
    print(f"lancedb uri: {result.lancedb_uri}")
    print("===============================================")


def parse_args():
    defaults = read_project_config_defaults()
    parser = argparse.ArgumentParser(
        description="Build or append yearly DAS LanceDB retrieval tables."
    )
    year_group = parser.add_mutually_exclusive_group(required=True)
    year_group.add_argument("--year", type=str, help="Single year to build, e.g. 2026.")
    year_group.add_argument("--years", nargs="+", type=str, help="Multiple years to build.")
    parser.add_argument("--months", nargs="+", default=None, help="Optional months as MM or YYYY-MM.")
    parser.add_argument("--metadata-root-template", default=DEFAULT_METADATA_ROOT_TEMPLATE)
    parser.add_argument("--jsonl-output-dir", default=DEFAULT_JSONL_OUTPUT_DIR)
    parser.add_argument("--lancedb-uri", default=defaults.get("lancedb_uri") or DEFAULT_LANCEDB_URI)
    parser.add_argument("--model-path", default=defaults.get("model_path") or DEFAULT_MODEL_PATH)
    parser.add_argument("--encode-batch-size", type=int, default=DEFAULT_ENCODE_BATCH_SIZE)
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=defaults.get("gpu_memory_utilization") or DEFAULT_GPU_MEMORY_UTILIZATION,
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=defaults.get("max_model_len") or DEFAULT_MAX_MODEL_LEN,
    )
    parser.add_argument("--mode", choices=["rebuild", "append"], default="append")
    parser.add_argument("--force", action="store_true", help="Required to overwrite JSONL or drop tables in rebuild mode.")
    parser.add_argument("--skip-raw", action="store_true", help="Skip raw LanceDB table creation/update.")
    parser.add_argument("--skip-index", action="store_true", help="Skip FTS and vector index creation.")
    parser.add_argument("--num-partitions", type=int, default=DEFAULT_NUM_PARTITIONS)
    parser.add_argument("--num-sub-vectors", type=int, default=DEFAULT_NUM_SUB_VECTORS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    years = [args.year] if args.year else list(args.years)
    years = [str(year).strip() for year in years if str(year).strip()]

    validate_rebuild_safety(args, years)

    results = []
    for year in years:
        try:
            months = normalize_months(year, args.months)
            result = process_year(year, months, args)
            results.append(result)
        except Exception as exc:
            print(f"[ERROR] Year {year} failed: {exc}")
            if len(years) == 1:
                raise

    print("\n========== All Requested Years Complete ==========")
    for result in results:
        print(
            f"{result.year}: scanned={result.stats.metadata_files_scanned}, "
            f"unique={result.stats.unique_arxiv_ids_discovered}, "
            f"jsonl_written={result.jsonl_rows_written}, "
            f"raw_written={result.raw_rows_written}, "
            f"embedding_written={result.embedding_rows_written}, "
            f"skipped_existing={result.skipped_existing_rows}, "
            f"final_rows={result.final_row_count}"
        )
    print("==================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
