# DAS Evaluation

Evaluate a survey independently of generation. TSQ and HDQ share one review. MAR checks the rendered manuscript. BSC checks citations against the cited papers.

## Quick start

Run from the repository root with Python 3.10 or later.

```bash
python -m pip install ./das-eval
cp -n .env.example .env
```

Set `SURVEY_LLM_BASE_URL`, `SURVEY_LLM_MODEL_NAME` and `SURVEY_LLM_API_KEY` in [`.env`](../.env.example). Shell variables take precedence. Use a vision-capable judge for page reviews. No image generation key is needed.

Replace `demo_ID` with the run directory printed by `das`. Topic `001` covers tool learning and function calling. Match your manuscript to the [topic list](src/resources/topics.json) before judging it.

```bash
das-eval tsq-hdq --topic-id 001 --pdf runs/demo_ID/survey.pdf
das-eval mar --topic-id 001 --pdf runs/demo_ID/survey.pdf
```

Either command can run first. Both render missing pages on the CPU and reuse verified pages. By default TSQ/HDQ sends up to the first 100 pages. MAR samples up to 50 pages across the manuscript.

**Judging sends data to your provider and may incur charges.** The default `--api-mode off` selects Chat Completions. With `--api-mode on`, TSQ/HDQ sends the PDF to the Responses API and MAR still sends images. Use `--model-name` to override the judge or `--config` to supply a copy of the [settings](src/resources/defaults.json).

## Inputs and results

The workspace is `./das-eval` if present, otherwise the current directory. Use `--root PATH` after a subcommand to choose another workspace. Paths below are relative to the workspace. The default method is `das`. Use `--method NAME` for another system.

- Without `--pdf`, place the manuscript at `eval_inputs/das/001.pdf`. Image-based reviews also accept numbered cached pages in `eval_cache/das/png/001/`. Legacy pages (`page_001.png`, etc.) work without a PDF. If a supplied PDF cannot be matched to a cache, verify the input and use `--overwrite` to render fresh pages.
- Results go to `results/das/{tsq_hdq,mar,bsc}/api_off/001.json` or the corresponding `api_on/` directory. TSQ/HDQ also updates `results/tsq_hdq_scores.csv`.
- Existing scores are protected. Use `--overwrite` for an intentional rerun. Failed reviews leave prior scores intact. To compare models, use separate workspaces or method names.
- For batches, `--all` uses the topic list for TSQ/HDQ, cached PNG directories for MAR and reference maps for BSC. Check the inputs first. A batch can make many API calls.

## BSC citation evaluation

Use a text judge with enough context for the evidence file. Prepare the following inputs for each survey.

| File | Contents |
| --- | --- |
| `eval_cache/das/md/001.md` | Survey Markdown retaining numeric citations such as `[1, 2]` |
| `eval_inputs/das/ref_001.json` | Final printed bibliography numbers mapped to arXiv IDs, e.g. `{"1":"2508.15214","2":"2501.05255"}` |
| `data/metadata_extract/2025_new/2025-08/001_2508.15214_processed.json` | Structured metadata for each cited paper |
| `data/mineru_parsed_output/2025_new/2025-08/001_2508.15214.md` | Original paper Markdown with headings, abstract and body |

Verify the printed reference numbers against the bibliography. Retrieval rank can differ. The [example](../das-method/src/resources/demo.json) illustrates the metadata schema in `papers[].metadata`. Supply the source papers separately. Use `--metadata-root` and `--mineru-root` for existing collections.

Build and inspect the evidence locally without calling a model.

```bash
das-eval bsc --topic-id 001 --build-only
```

Check `eval_cache/das/ref/001.jsonl` and `eval_cache/das/logs/bsc_log.txt` for coverage and missing sources. The default 2020–2026 filter and seed 42 are retained. Up to 100 claims are sampled. Groups are capped at 50 and single citations can fill unused slots.

The following command rebuilds evidence and calls the judge. It also authorizes replacing an existing score on success. Omit `--overwrite` on a first run with no existing evidence or score.

```bash
das-eval bsc --topic-id 001 --overwrite
```

## Optional Markdown extraction

Skip this step if you already have survey Markdown. The dry run lists pending PDF inputs without starting a GPU worker or creating cache files.

```bash
das-eval prepare --topic-id 001 --dry-run
```

For full extraction, use Linux with CUDA, PyTorch, OpenCV and a MinerU installation providing `mineru.cli.common.do_parse` and `read_fn`. Put the local PDF-Extract-Kit weights under `models/PDF-Extract-Kit-1.0/models/` or set `PDF_EXTRACT_KIT_ROOT` to the parent of `models/`. The optional `./das-eval[prepare]` extra supplies logging and progress helpers only.

```bash
das-eval prepare --topic-id 001 --gpus 0
```

This produces Markdown and page images from `eval_inputs/das/001.pdf`. Supply the citation map and cited papers separately.

## Offline tests

After installation, run `python -m unittest discover -s das-eval/tests -v` from the repository root.
