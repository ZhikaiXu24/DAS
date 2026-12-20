# DAS Method

DAS turns a ranked collection of papers into an illustrated survey PDF. The example uses metadata from 300 papers on tool learning and function calling for LLM agents. It runs without a GPU or a local search index.

## Quick start

Use Python 3.10+ with `latexmk`, `pdflatex` and `bibtex` on your `PATH`. Run all commands from the repository root.

```bash
python -m pip install ./das-method
cp -n .env.example .env
```

Set the base URL, model name and API key for both OpenAI-compatible services in `.env`. Use a long-context text model with streaming support and an image model. See [API requirements](../README.md#generate-the-example-pdf).

`das --check` validates your setup without calling either service. Run the following command to generate the survey. API usage may incur charges.

```bash
das
```

DAS prints the path to **`runs/<run-id>/survey.pdf`**. To use your own [ranked paper collection](src/retrieval/README.md), run `das --input papers.json`.

## Source guide

- [Pipeline](src/pipeline.py) and [outline generation](src/stages/build_outline.py)
- [Writing and review](src/stages/write_sections.py) and [prompts](src/prompt_builder.py)
- [Figures and tables](src/visuals/) and [PDF compilation](src/stages/compile_pdf.py)
