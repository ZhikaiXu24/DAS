#!/usr/bin/env python3
"""Lightweight checks for a yearly DAS retrieval LanceDB table."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List


PROJECT_ROOT = Path.cwd()
DEFAULT_LANCEDB_URI = str(PROJECT_ROOT / "data" / "retrieval_lancedb")


def import_lancedb():
    try:
        import lancedb
    except ImportError as exc:
        raise RuntimeError("Missing dependency: lancedb. Install project requirements before testing retrieval DB.") from exc
    return lancedb


def import_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Missing dependency: numpy. Install project requirements before testing retrieval DB.") from exc
    return np


def parse_args():
    parser = argparse.ArgumentParser(description="Smoke-test a DAS retrieval LanceDB table.")
    parser.add_argument("--lancedb-uri", default=DEFAULT_LANCEDB_URI)
    parser.add_argument("--table", required=True, help="Embedding table name, e.g. meta_all_2026.")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--fts-query", default="retrieval augmented generation")
    parser.add_argument("--vector-limit", type=int, default=5)
    return parser.parse_args()


def vector_length(value) -> int:
    if value is None:
        return 0
    try:
        return len(value)
    except TypeError:
        return 0


def print_sample_rows(table, sample_count: int) -> List[float]:
    df = table.to_pandas()
    if df.empty:
        print("No rows available.")
        return []

    row_count = len(df)
    sample_count = min(sample_count, row_count)
    sample_indices = random.sample(range(row_count), sample_count)
    first_vector: List[float] = []

    print("\n========== Sample Rows ==========")
    for idx in sample_indices:
        row = df.iloc[idx]
        vector = row.get("vector")
        if not first_vector and vector_length(vector) > 0:
            first_vector = list(vector)
        print("--------------------------------")
        print(f"arxiv_id: {row.get('arxiv_id')}")
        print(f"title: {str(row.get('title') or '')[:160]}")
        print(f"publication_date: {row.get('publication_date')}")
        print(f"lexical_text chars: {len(str(row.get('lexical_text') or ''))}")
        print(f"semantic_text chars: {len(str(row.get('semantic_text') or ''))}")
        print(f"vector length: {vector_length(vector)}")

    return first_vector


def main() -> int:
    args = parse_args()
    lancedb = import_lancedb()
    db = lancedb.connect(args.lancedb_uri)
    table = db.open_table(args.table)

    print("========== LanceDB Table ==========")
    print(f"LanceDB URI: {args.lancedb_uri}")
    print(f"Table: {args.table}")
    print(f"Rows: {table.count_rows()}")
    print("Schema:")
    print(table.schema)

    first_vector = print_sample_rows(table, args.samples)

    print("\n========== FTS Query ==========")
    try:
        fts_results = (
            table.search(args.fts_query, query_type="fts")
            .select(["arxiv_id", "title", "publication_date", "_score"])
            .limit(5)
            .to_pandas()
        )
        print(fts_results)
    except Exception as exc:
        print(f"[WARN] FTS query failed: {exc}")

    print("\n========== Vector Query ==========")
    if first_vector:
        try:
            np = import_numpy()
            query_vector = np.array(first_vector, dtype=np.float32)
            vector_results = (
                table.search(query_vector, vector_column_name="vector")
                .select(["arxiv_id", "title", "publication_date", "_distance"])
                .limit(args.vector_limit)
                .to_pandas()
            )
            print(vector_results)
        except Exception as exc:
            print(f"[WARN] Vector query failed: {exc}")
    else:
        print("[WARN] No vector found for vector query.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
