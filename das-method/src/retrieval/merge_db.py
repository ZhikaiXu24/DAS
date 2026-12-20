#!/usr/bin/env python3
"""Merge yearly DAS LanceDB retrieval tables into one global table.

Typical use
-----------
Initial global rebuild from existing yearly tables:

python -m das_method.retrieval.merge_db \
  --lancedb-uri data/retrieval_lancedb \
  --target-table meta_all_global \
  --mode rebuild \
  --force

Later append newly added 2026 rows after updating meta_all_2026:

python -m das_method.retrieval.merge_db \
  --lancedb-uri data/retrieval_lancedb \
  --source-tables meta_all_2026 \
  --target-table meta_all_global \
  --mode append

The program does not re-embed papers. It copies existing vectors from source
tables and deduplicates by arxiv_id.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


from das_method.retrieval.build_db import VECTOR_DIM, embedding_schema as global_schema
PROJECT_ROOT = Path.cwd()
DEFAULT_LANCEDB_URI = str(PROJECT_ROOT / "data" / "retrieval_lancedb")
DEFAULT_TARGET_TABLE = "meta_all_global"
DEFAULT_SOURCE_TABLES = [
    "meta_all_2020",
    "meta_all_2021",
    "meta_all_2022",
    "meta_all_2023",
    "meta_all_2024",
    "meta_all_2025",
    "meta_all_2026",
]
DEFAULT_BATCH_SIZE = 2048
DEFAULT_NUM_PARTITIONS = 256
DEFAULT_NUM_SUB_VECTORS = 64

COLUMNS = [
    "arxiv_id",
    "title",
    "source_metadata_file",
    "publication_date",
    "lexical_text",
    "semantic_text",
    "vector",
]


def import_lancedb():
    try:
        import lancedb
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: lancedb. Activate the environment that built the yearly tables."
        ) from exc
    return lancedb


def import_pyarrow():
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise RuntimeError("Missing dependency: pyarrow.") from exc
    return pa


def normalize_table_names(items) -> Set[str]:
    names: Set[str] = set()

    if hasattr(items, "tables"):
        items = items.tables
    elif isinstance(items, dict) and "tables" in items:
        items = items["tables"]

    for item in items:
        if isinstance(item, str):
            names.add(item)
        elif isinstance(item, dict):
            name = item.get("name") or item.get("table_name")
            if name:
                names.add(str(name))
        elif isinstance(item, tuple) and len(item) == 2:
            key, value = item
            if key == "tables" and isinstance(value, list):
                names.update(str(x) for x in value if x)
            elif isinstance(value, str):
                names.add(value)
        else:
            text = str(item)
            if text and text != "None":
                names.add(text)

    return names


def db_table_names(db) -> Set[str]:
    try:
        return normalize_table_names(db.list_tables())
    except Exception:
        return normalize_table_names(db.table_names())


def load_existing_ids(db, table_name: str, batch_size: int) -> Set[str]:
    if table_name not in db_table_names(db):
        return set()

    table = db.open_table(table_name)
    ids: Set[str] = set()

    for batch in iter_arrow_batches(table, columns=["arxiv_id"], batch_size=batch_size):
        rows = batch.to_pylist()
        for row in rows:
            arxiv_id = row.get("arxiv_id")
            if arxiv_id:
                ids.add(str(arxiv_id))

    return ids


def create_or_open_target_table(db, table_name: str, mode: str):
    schema = global_schema()
    names = db_table_names(db)

    if mode == "rebuild":
        # The caller should have already dropped the table when needed.
        return db.create_table(table_name, schema=schema, mode="overwrite")

    if table_name in names:
        return db.open_table(table_name)

    try:
        return db.create_table(table_name, schema=schema)
    except ValueError as exc:
        if "already exists" in str(exc).lower():
            return db.open_table(table_name)
        raise


def iter_arrow_batches(table, columns: Sequence[str], batch_size: int) -> Iterator[Any]:
    """Yield pyarrow RecordBatch objects from a LanceDB table.

    Prefer the Lance dataset streaming path to avoid materializing all vectors
    into pandas. Fall back to to_arrow / to_pandas for compatibility with older
    LanceDB versions.
    """
    # Preferred path: Lance dataset streaming.
    try:
        dataset = table.to_lance()
        yield from dataset.to_batches(columns=list(columns), batch_size=batch_size)
        return
    except Exception:
        pass

    # Common path in some LanceDB versions.
    try:
        arrow_table = table.to_arrow()
        if columns:
            arrow_table = arrow_table.select(list(columns))
        yield from arrow_table.to_batches(max_chunksize=batch_size)
        return
    except Exception:
        pass

    # Last-resort fallback. This is memory-heavier but keeps the script usable.
    try:
        pa = import_pyarrow()
        df = table.to_pandas()
        if columns:
            df = df[list(columns)]
        for start in range(0, len(df), batch_size):
            yield pa.Table.from_pandas(df.iloc[start : start + batch_size], preserve_index=False).to_batches()[0]
        return
    except Exception as exc:
        raise RuntimeError(f"Failed to stream rows from table. Last error: {exc}") from exc


def normalize_vector(vec: Any) -> Optional[List[float]]:
    if vec is None:
        return None

    # pyarrow fixed_size_list may arrive as list-like, numpy array, or objects
    # with to_pylist / as_py.
    if hasattr(vec, "to_pylist"):
        vec = vec.to_pylist()
    elif hasattr(vec, "as_py"):
        vec = vec.as_py()

    try:
        values = list(vec)
    except Exception:
        return None

    if len(values) != VECTOR_DIM:
        return None

    out = []
    for x in values:
        try:
            out.append(float(x))
        except Exception:
            return None

    return out


def normalize_row(row: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    arxiv_id = str(row.get("arxiv_id") or "").strip()
    if not arxiv_id:
        return None, "missing_arxiv_id"

    vector = normalize_vector(row.get("vector"))
    if vector is None:
        return None, "bad_vector"

    title = str(row.get("title") or "")
    semantic_text = str(row.get("semantic_text") or "")
    lexical_text = str(row.get("lexical_text") or "")

    if not title and not semantic_text and not lexical_text:
        return None, "empty_text"

    return (
        {
            "arxiv_id": arxiv_id,
            "title": title,
            "source_metadata_file": str(row.get("source_metadata_file") or ""),
            "publication_date": str(row.get("publication_date") or ""),
            "lexical_text": lexical_text,
            "semantic_text": semantic_text,
            "vector": vector,
        },
        None,
    )


def add_rows(target_table, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    pa = import_pyarrow()
    target_table.add(pa.Table.from_pylist(rows, schema=global_schema()))


def merge_one_source_table(
    db,
    source_table_name: str,
    target_table,
    seen_ids: Set[str],
    args,
) -> Dict[str, int]:
    if source_table_name == args.target_table:
        print(f"[SKIP] source table is target table: {source_table_name}")
        return {
            "scanned": 0,
            "written": 0,
            "skipped_existing": 0,
            "skipped_invalid": 0,
        }

    names = db_table_names(db)
    if source_table_name not in names:
        if args.ignore_missing:
            print(f"[WARN] Source table missing, skipped: {source_table_name}")
            return {
                "scanned": 0,
                "written": 0,
                "skipped_existing": 0,
                "skipped_invalid": 0,
            }
        raise FileNotFoundError(
            f"Missing source table: {source_table_name}. Available tables: {sorted(names)}"
        )

    source = db.open_table(source_table_name)
    source_rows = source.count_rows()
    print("\n" + "=" * 80)
    print(f"Source table: {source_table_name}")
    print(f"Source rows:  {source_rows}")
    print(f"Target table: {args.target_table}")
    print("=" * 80)

    scanned = 0
    written = 0
    skipped_existing = 0
    skipped_invalid = 0
    invalid_reasons: Dict[str, int] = {}
    buffer: List[Dict[str, Any]] = []

    batches = iter_arrow_batches(source, COLUMNS, args.batch_size)
    if tqdm is not None:
        batches = tqdm(batches, desc=f"Merging {source_table_name}", unit="batch")

    for batch in batches:
        for raw_row in batch.to_pylist():
            scanned += 1
            row, reason = normalize_row(raw_row)
            if row is None:
                skipped_invalid += 1
                invalid_reasons[reason or "invalid"] = invalid_reasons.get(reason or "invalid", 0) + 1
                continue

            arxiv_id = row["arxiv_id"]
            if arxiv_id in seen_ids:
                skipped_existing += 1
                continue

            seen_ids.add(arxiv_id)
            buffer.append(row)

            if len(buffer) >= args.batch_size:
                add_rows(target_table, buffer)
                written += len(buffer)
                buffer.clear()

    if buffer:
        add_rows(target_table, buffer)
        written += len(buffer)
        buffer.clear()

    print(f"[DONE] {source_table_name}: scanned={scanned}, written={written}, "
          f"skipped_existing={skipped_existing}, skipped_invalid={skipped_invalid}")
    if invalid_reasons:
        print(f"[WARN] invalid reasons: {invalid_reasons}")

    return {
        "scanned": scanned,
        "written": written,
        "skipped_existing": skipped_existing,
        "skipped_invalid": skipped_invalid,
    }


def create_indices(db, table_name: str, args) -> None:
    table = db.open_table(table_name)
    row_count = table.count_rows()
    if row_count == 0:
        print(f"[WARN] Skip indices for empty table: {table_name}")
        return

    print("\n========== Creating / Replacing Indices ==========")
    print(f"Table: {table_name}")
    print(f"Rows:  {row_count}")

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
        num_partitions=args.num_partitions,
        num_sub_vectors=args.num_sub_vectors,
        replace=True,
    )
    print("==================================================")


def parse_source_tables(value: Optional[str]) -> List[str]:
    if not value:
        return list(DEFAULT_SOURCE_TABLES)

    tables: List[str] = []
    for item in value.replace("\n", ",").split(","):
        item = item.strip()
        if item:
            tables.append(item)

    if not tables:
        raise ValueError("No source tables specified.")

    return tables


def write_summary(args, summary: Dict[str, Any]) -> None:
    if not args.summary_path:
        return

    path = Path(args.summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Summary saved to: {path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge yearly DAS LanceDB retrieval tables into one global table."
    )
    parser.add_argument("--lancedb-uri", default=DEFAULT_LANCEDB_URI)
    parser.add_argument(
        "--source-tables",
        default=",".join(DEFAULT_SOURCE_TABLES),
        help=(
            "Comma-separated source table names. "
            "For future incremental updates, you can pass only meta_all_2026."
        ),
    )
    parser.add_argument("--target-table", default=DEFAULT_TARGET_TABLE)
    parser.add_argument("--mode", choices=["rebuild", "append"], default="append")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Required in rebuild mode if the target table already exists.",
    )
    parser.add_argument(
        "--ignore-missing",
        action="store_true",
        help="Skip missing source tables instead of failing.",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Skip FTS/vector index creation. Use this if you want to create indices later.",
    )
    parser.add_argument("--num-partitions", type=int, default=DEFAULT_NUM_PARTITIONS)
    parser.add_argument("--num-sub-vectors", type=int, default=DEFAULT_NUM_SUB_VECTORS)
    parser.add_argument(
        "--summary-path",
        default=None,
        help="Optional path to save a JSON summary.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_tables = parse_source_tables(args.source_tables)

    if args.target_table in source_tables:
        raise ValueError(
            f"target_table={args.target_table} is also listed in source_tables. "
            "Use a different target table name."
        )

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")

    start_time = time.time()

    lancedb = import_lancedb()
    db = lancedb.connect(args.lancedb_uri)
    existing_tables = db_table_names(db)

    print("========== Merge Yearly LanceDB Tables ==========")
    print(f"LanceDB URI:   {args.lancedb_uri}")
    print(f"Source tables: {source_tables}")
    print(f"Target table:  {args.target_table}")
    print(f"Mode:          {args.mode}")
    print(f"Batch size:    {args.batch_size}")
    print(f"Skip index:    {args.skip_index}")
    print("=================================================")

    if args.mode == "rebuild":
        if args.target_table in existing_tables:
            if not args.force:
                raise RuntimeError(
                    f"Target table already exists: {args.target_table}. "
                    "Use --force to overwrite in rebuild mode."
                )
            print(f"[Force] Dropping existing target table: {args.target_table}")
            db.drop_table(args.target_table)

    target_table = create_or_open_target_table(db, args.target_table, args.mode)

    if args.mode == "append":
        print(f"Loading existing arxiv_id values from target table: {args.target_table}")
        seen_ids = load_existing_ids(db, args.target_table, args.batch_size)
    else:
        seen_ids = set()

    print(f"Existing target ids before merge: {len(seen_ids)}")

    per_source: Dict[str, Dict[str, int]] = {}
    for source_table_name in source_tables:
        per_source[source_table_name] = merge_one_source_table(
            db=db,
            source_table_name=source_table_name,
            target_table=target_table,
            seen_ids=seen_ids,
            args=args,
        )

    if not args.skip_index:
        create_indices(db, args.target_table, args)

    final_count = db.open_table(args.target_table).count_rows()
    elapsed = time.time() - start_time

    summary = {
        "lancedb_uri": args.lancedb_uri,
        "source_tables": source_tables,
        "target_table": args.target_table,
        "mode": args.mode,
        "batch_size": args.batch_size,
        "final_row_count": final_count,
        "unique_ids_seen": len(seen_ids),
        "elapsed_seconds": elapsed,
        "per_source": per_source,
        "index_created": not args.skip_index,
        "num_partitions": args.num_partitions if not args.skip_index else None,
        "num_sub_vectors": args.num_sub_vectors if not args.skip_index else None,
    }

    print("\n========== Merge Summary ==========")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("===================================")

    write_summary(args, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
