# Candidate inputs and optional retrieval

Run the commands below from the repository root. The default `das` command starts from a ranked collection of 300 papers. It skips retrieval and uses local metadata for the bibliography. Search and indexing are optional.

## Use your own papers

Start from [demo.json](../resources/demo.json). Set `query` and provide a `papers` array in relevance order. Use one complete `metadata` object per paper. Include `basic_info.arxiv_id` and `basic_info.title`. Preserve authors, publication dates, categorization, method details, evaluation results and research logic where available. The following fragment illustrates the schema. Use a substantial collection for a survey.

```json
{
  "query": "Tool Learning and Function Calling for LLM Agents",
  "papers": [
    {
      "metadata": {
        "basic_info": {
          "arxiv_id": "2508.15214",
          "title": "Self-Guided Function Calling in Large Language Models via Stepwise Experience Recall",
          "publication_year": 2025
        }
      }
    }
  ]
}
```

Each ID must be unique. If supplied, `rank` starts at 1 and follows array order. The optional `rrf_score` and `matched_routes` preserve retrieval information. The launcher writes a per-run index and individual metadata records. A relative `basic_info.file_path` is resolved from the input file's directory. The supplied-paper workflow uses metadata without full-text evidence search. Supply a matching collection for each new query.

```bash
das --check --input papers.json
das --input papers.json
```

## Resume or troubleshoot

Each `runs/<run-id>/` contains `run.json` with the query and completed stages, `logs/` with per-stage logs, `retrieval/` with paper records, `drafts/` with the outline, `drafts_medium/` with manuscript fragments, and `build/` with LaTeX intermediates. The finished document is `survey.pdf` in the run directory.

Keep the run in place. Fix the reported issue and run `das --resume runs/<run-id>` from the same working directory. Successful stages are skipped, including either successful branch of the parallel writing and figure step. A failed stage can issue new requests. The image stage reuses valid completed PNGs. Start a new run when changing the inputs.

The following settings are optional. Set them in `.env` or the process environment.

| Setting | Behavior |
| --- | --- |
| `SURVEY_LLM_PROFILE` | `standard` keeps the original sampling settings and token limits. `minimal` sends model, messages and the streaming flag when needed. `qwen` adds provider-specific thinking and top-k options. |
| `SURVEY_T2I_SIZE` | Overrides the default `1536x1024` output size. Use a size supported by your provider. |
| `SURVEY_T2I_MAX_WORKERS` | Limits simultaneous image requests. Use `1` for a serial image queue. |
| `SURVEY_MAIN_WRITING_WORKERS` | Limits parallel writing requests. The example defaults to `4`. |
| `SURVEY_LENGTH_PROFILE` | Chooses `short`, `medium` (default) or `long` for a new run. |
| `SURVEY_BIBLIOGRAPHY_OFFLINE` | Set to `1` to use local metadata only, the default for supplied papers. Setting `0` allows Semantic Scholar and arXiv lookups that send paper IDs to those services. |
| `LATEXMK` | Optional executable path if `latexmk` is outside `PATH`. |

The two model services have separate keys. The text API must accept `/chat/completions` and streaming. For rate limits, reduce the relevant worker counts. For providers that reject sampling fields, try `SURVEY_LLM_PROFILE=minimal`. If the outline input exceeds the model's context limit, choose a larger-context model or prepare a smaller collection explicitly.

## Retrieve from an existing corpus

Install the retrieval dependencies only when you want to search a local LanceDB collection.

```bash
python -m pip install './das-method[retrieval]'
das --check --topic "Your research topic"
das --topic "Your research topic"
```

The local check verifies dependency availability and configured directories. It does not load the model or query the database. The default database is `data/retrieval_lancedb`, the default table is `meta_all_global` and the default embedding model directory is `models/Qwen3-Embedding-0.6B`. Set `SURVEY_LANCEDB_URI`, `SURVEY_LANCEDB_TABLE_NAMES` (comma-separated) and `SURVEY_EMBEDDING_LOCAL_MODEL_PATH` to override them.

For an existing embedding service set `SURVEY_EMBEDDING_BACKEND=server`, `SURVEY_EMBEDDING_SERVER_URL` to the full embeddings endpoint and `SURVEY_EMBEDDING_SERVER_MODEL` to the matching model. The corpus and query embeddings must use compatible models and dimensions. Search defaults to 1,000 candidates. Routing selects up to 300 papers. This mode enables full-text evidence search and online bibliography lookup by default. Provide the corresponding source files and set `SURVEY_PDF_EXTRACT_DIR` as needed.

## Build an index

Indexing uses vLLM and a compatible accelerator runtime. Prepare one structured JSON metadata file per paper under `data/metadata/<year>/`. Use names containing an arXiv ID, such as `2401.01234_processed.json`. Keep the original metadata files accessible after indexing. The table stores `arxiv_id`, `title`, `source_metadata_file`, `publication_date`, `lexical_text`, `semantic_text` and a 1,024-dimensional float vector.

The following example indexes one year, appends its rows to a global table and checks that table.

```bash
python -m pip install './das-method[retrieval,index]'
python -m das_method.retrieval.build_db --year 2025 \
  --metadata-root-template 'data/metadata/{year}' \
  --jsonl-output-dir data/retrieval_jsonl \
  --lancedb-uri data/retrieval_lancedb \
  --model-path models/Qwen3-Embedding-0.6B --mode append
python -m das_method.retrieval.merge_db \
  --lancedb-uri data/retrieval_lancedb --source-tables meta_all_2025 \
  --target-table meta_all_global --mode append
python -m das_method.retrieval.check_db \
  --lancedb-uri data/retrieval_lancedb --table meta_all_global
```

Add more annual tables to `--source-tables` as a comma-separated list. Use `--help` on each command for available options. Check your corpus and model permissions before sharing any source material or generated outputs.
