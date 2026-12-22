<div align="center">

<picture>
  <source media="(max-width: 620px)" srcset="assets/das_title_mobile.svg" />
  <img src="assets/das_title.svg" width="100%" alt="Deep Academic Survey — Stateful Agentic Orchestration over an Evolving Scholarly Metadata Lake" />
</picture>

[Zhikai&nbsp;Xu](https://zhikaixu24.github.io/)<sup>1</sup> &nbsp; [Zhucun&nbsp;Xue](https://scholar.google.com/citations?hl=zh-CN&user=m3KDreEAAAAJ)<sup>1</sup> &nbsp; [Teng&nbsp;Hu](https://sjtuplayer.github.io/)<sup>2</sup> &nbsp; [Yabiao&nbsp;Wang](https://scholar.google.com.hk/citations?hl=zh-CN&user=xiK4nFUAAAAJ)<sup>1</sup> &nbsp; [Yong&nbsp;Liu](https://scholar.google.com/citations?user=qYcgBbEAAAAJ)<sup>1</sup> &nbsp; [Jiangning&nbsp;Zhang](https://zhangzjn.github.io/)<sup>1,&#8288;&#9993;&#65038;</sup>

<sup>1</sup>Zhejiang&nbsp;University &ensp; <sup>2</sup>Shanghai&nbsp;Jiao&nbsp;Tong&nbsp;University &ensp; <sup>&#9993;&#65038;</sup>&nbsp;Corresponding&nbsp;author

**English** &nbsp;·&nbsp; [简体中文](README_zh-CN.md)

<a href="https://zhikaixu24.github.io/projects/DAS/" title="Website"><img width="136" src="assets/links/project.svg" alt="Website" /></a>&nbsp;<a href="https://arxiv.org/abs/2608.18034" title="arXiv"><img width="136" src="assets/links/paper.svg" alt="arXiv" /></a> <a href="https://zhikaixu24.github.io/projects/DAS/#manuscripts" title="220 surveys"><img width="136" src="assets/links/surveys.svg" alt="220 surveys" /></a> <a href="https://huggingface.co/datasets/ZhikaiXu24/DAS-Lake" title="DAS-Lake on Hugging Face"><img width="136" src="assets/links/das-lake.svg" alt="DAS-Lake on Hugging Face" /></a>&nbsp;<a href="https://huggingface.co/datasets/ZhikaiXu24/DAS-Bench" title="DAS-Bench on Hugging Face"><img width="136" src="assets/links/das-bench.svg" alt="DAS-Bench on Hugging Face" /></a>

[Quick&nbsp;start](#generate-the-example-pdf) · [Your&nbsp;topic](#use-your-own-topic) · [Highlights](#highlights) · [Method](#how-das-writes-a-survey) · [Surveys](#220-surveys-by-das) · [Results](#das-bench) · [Citation](#citation)

</div>

<a name="generate-the-example-pdf"></a>
<p align="center">
  <picture>
    <source media="(max-width: 620px)" srcset="assets/two_steps_mobile.svg" />
    <img src="assets/two_steps.svg" width="100%" alt="One repo. Two APIs." />
  </picture>
</p>

DAS turns a collection of papers into a **publication-oriented academic survey** with citations, figures, tables and a compiled PDF.

Try the [300-paper example](das-method/src/resources/demo.json) on *Tool Learning and Function Calling for LLM Agents*. It runs without a local GPU or search index. Have a different question in mind? [Start with your own topic](#use-your-own-topic).

### Run with Codex · Recommended

Copy this prompt into Codex. Enter your text and image API keys in the local `.env` file and keep them out of chat. Generating the survey may incur API charges.

```text
Clone or reuse this repository
https://github.com/ZhikaiXu24/DAS
Install ./das-method in a Python 3.10+
virtual environment. Set up latexmk,
pdflatex and bibtex.

Create .env from .env.example only
if missing. Ask me to fill in the base
URL, model and key in .env for two
OpenAI-compatible APIs: long-context
streaming text and image generation.
Never print or commit keys. Leave
the source code unchanged.

Run das --check and fix setup errors.
Once it passes, run das on the bundled
300 papers. Verify the PDF and report
its absolute path.
```

<details>
<summary><strong>Set up manually · Clone, configure and run</strong></summary>

Use macOS, Linux or WSL with Python 3.10+ and a TeX distribution that provides `latexmk`, `pdflatex` and `bibtex`.

<img src="assets/steps/1.svg" width="21" alt="1" /> &nbsp;**Install [DAS-Method](das-method/README.md)**

```bash
git clone https://github.com/ZhikaiXu24/DAS.git
cd DAS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./das-method
cp -n .env.example .env
```

<img src="assets/steps/2.svg" width="21" alt="2" /> &nbsp;**Connect both APIs and generate the PDF**

Edit [the six settings](.env.example) in `.env` at the repository root. Replace the example values with your provider's details. Include the version prefix in each base URL and omit the request path.

```dotenv
SURVEY_LLM_BASE_URL=https://api.openai.com/v1
SURVEY_LLM_MODEL_NAME=<text-model>
SURVEY_LLM_API_KEY=<text-key>

SURVEY_T2I_BASE_URL=https://api.openai.com/v1
SURVEY_T2I_MODEL_NAME=<image-model>
SURVEY_T2I_API_KEY=<image-key>
```

The text model must support streaming at `/chat/completions` and a long context. The first outline request contains about 398,000 characters. The image service must support `/images/generations`.

From the repository root, check the local setup offline. If the check passes, `das` starts generation.

```bash
das --check && das
```

</details>

**Output** &nbsp; `runs/<run-id>/survey.pdf` &nbsp; · &nbsp; [Sample PDF](https://zhikaixu24.github.io/projects/DAS/examples/benchmark/pdfs/DAS/001.pdf) &nbsp; · &nbsp; [Resume a run](das-method/src/retrieval/README.md#resume-or-troubleshoot)

*Three letters. The bibliography is a little longer.*

## Use your own topic

**Already have the papers?** Put your question and ranked paper profiles in [`papers.json`](das-method/src/retrieval/README.md#use-your-own-papers). Run `das --check --input papers.json` followed by `das --input papers.json`. This skips retrieval.

**Want DAS to find the papers?** Start with [DAS-Lake on Hugging Face](https://huggingface.co/datasets/ZhikaiXu24/DAS-Lake). It contains **1.47 million arXiv paper profiles**. Build a local LanceDB index once and reuse it across topics. If you [already have an index](das-method/src/retrieval/README.md#retrieve-from-an-existing-corpus), use the same embedding model for queries.

<details>
<summary><strong>Set up topic retrieval with Codex</strong></summary>

```text
Set up topic retrieval for https://github.com/ZhikaiXu24/DAS.
Follow the README to set up DAS and both APIs locally. Ask for my
topic and date range. Check hardware, disk and existing indexes.
Reuse compatible resources.

If needed, download the relevant monthly metadata shards from
https://huggingface.co/datasets/ZhikaiXu24/DAS-Lake and convert
them to one JSON per paper. Build and test a local LanceDB index
with matching document and query embeddings. Report its coverage.

Keep keys in .env. Never print or commit them or edit source code.
Run das --check --topic with my topic, then das --topic with the
same topic. Verify the PDF and return its full path.
```

</details>

<details>
<summary><strong>Set up DAS-Lake manually · A one-month example</strong></summary>

Complete the manual setup above through API configuration. You can skip the example run. The index builder needs vLLM and a compatible accelerator. Install the `zstd` command-line tool. Run the following commands from the repository root with your virtual environment active.

**1. Download a sample.** This example searches **January 2025 only**. The download contains structured profiles. You compute embeddings locally.

```bash
python -m pip install './das-method[retrieval,index]' huggingface_hub
hf download ZhikaiXu24/DAS-Lake metadata/2025/metadata_2025-01.jsonl.zst \
  --repo-type dataset --local-dir data/lake
hf download Qwen/Qwen3-Embedding-0.6B --local-dir models/Qwen3-Embedding-0.6B
```

**2. Prepare the profiles.** The [index builder](das-method/src/retrieval/build_db.py) reads one JSON file per paper. This example skips records without a title and preserves existing files. Keep these files in place after indexing. Full-text evidence lookup also needs the corresponding parsed papers and local `basic_info.file_path` values.

```bash
python - <<'PY'
import json, re, subprocess
from pathlib import Path

month = "2025-01"
year = month[:4]
shard = Path(f"data/lake/metadata/{year}/metadata_{month}.jsonl.zst")
dest = Path("data/metadata") / year / month
dest.mkdir(parents=True, exist_ok=True)
with subprocess.Popen(["zstd", "-dc", shard], stdout=subprocess.PIPE) as stream:
    for line in stream.stdout:
        paper = json.loads(line)
        if not (paper["basic_info"].get("title") or "").strip():
            continue
        pid = paper["arxiv_id"]
        if not re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", pid):
            raise ValueError(pid)
        paper["basic_info"]["arxiv_id"] = pid
        target = dest / f"{pid}_processed.json"
        if not target.exists():
            target.write_text(json.dumps(paper, ensure_ascii=False), encoding="utf-8")
    if stream.wait():
        raise SystemExit("Check the downloaded shard.")
PY
```

**3. Build and test the index.** Inspect the text and vector search results from `check_db`. The `das --check` command alone does not query the database.

```bash
python -m das_method.retrieval.build_db --year 2025 --months 01 \
  --model-path models/Qwen3-Embedding-0.6B --mode append
export SURVEY_LANCEDB_TABLE_NAMES=meta_all_2025
python -m das_method.retrieval.check_db --table "$SURVEY_LANCEDB_TABLE_NAMES"
```

Keep the same shell open for the command below. Set `SURVEY_LANCEDB_TABLE_NAMES=meta_all_2025` in `.env` to reuse this table in new sessions. For broader coverage, repeat the conversion for the relevant months and follow the [multi-year indexing guide](das-method/src/retrieval/README.md#build-an-index).

</details>

Once your index and APIs are ready, replace the example topic with your own.

```bash
das --check --topic "Reasoning in Large Language Models" &&
das --topic "Reasoning in Large Language Models"
```

## Highlights

- **DAS-Lake** makes full-text profiles of **1.47 million arXiv papers** reusable across survey topics. In a paired study of 100 papers, the profiles captured 60.9% of key information, compared with 32.0% for titles and abstracts.
- **DAS-Harness** plans which claims each paragraph should make and which papers support them. Storing plans separately from drafts lets DAS revise a single paragraph. With the repair policy held fixed, reusing valid states cut repair calls by **38.7%**.
- **DAS-Bench** covers **30 topics** across disciplines. Three model judges ranked DAS **first overall among nine systems**. In blind comparisons with four baselines, human reviewers preferred DAS in **100 of 111 cases (90.1%)**.

<p align="center">
  <a href="assets/das_teaser.pdf"><img src="assets/das_teaser.png" width="530" alt="How DAS combines literature profiles, planning, review and PDF assembly in a single workflow" /></a>
</p>

## How DAS writes a survey

One paper can do two jobs. Its model architecture may belong in *Methods*, while the limits revealed by its experiments belong in *Challenges*. DAS stores what the paper says in **DAS-Lake** and lets **DAS-Harness** decide where to use it in each survey.

<p align="center">
  <a href="assets/das_overview.pdf">
    <img src="assets/das_overview.png" width="100%" alt="DAS-Lake and DAS-Harness, from hybrid retrieval and paper routing to review and PDF assembly" />
  </a>
</p>

### DAS-Lake

The study snapshot covers arXiv submissions from January 2020 through July 2026. DAS extracts methods, experimental settings, findings and limitations from each paper and keeps a link to the parsed source. Monthly updates deduplicate papers by arXiv identifier and refresh both the lexical and semantic indexes.

To identify research directions, the taxonomy planner reads a compact view of each candidate paper. The claim planner reads full profiles for the papers assigned to a paragraph and can consult the source for a missing technical detail.

[Paper metadata on Hugging Face](https://huggingface.co/datasets/ZhikaiXu24/DAS-Lake) · [Build an index](das-method/src/retrieval/README.md#build-an-index)

### DAS-Harness

1. **Organize the literature.** DAS retrieves candidates, identifies research directions and routes each paper to the sections it can support. If too few papers find a place, DAS revisits the taxonomy and routing together.
2. **Plan the argument.** The paragraph planner assigns each paragraph a role. For a detailed discussion, the claim planner pairs each point with its supporting papers before the drafter writes the prose.
3. **Revise at the right scale.** A misplaced citation calls for a local edit. A gap in the argument may require a new claim plan. Overlap across paragraphs can send the whole subsection back to planning. DAS checks each revision and keeps unaffected work intact.
4. **Assemble the manuscript.** DAS draws figures from the taxonomy and section content, builds comparison tables, resolves references and compiles the PDF.

<details>
<summary><strong>Compare the capabilities of seven survey systems</strong></summary>

✓ indicates documented support. × indicates an absent or undocumented capability.

| <sub>System</sub> | <sub>Corpus</sub> | <sub>Text</sub> | <sub>Reuse</sub> | <sub>Tax.</sub> | <sub>Route</sub> | <sub>Plan</sub> | <sub>Loop</sub> | <sub>Scope</sub> | <sub>Retry</sub> | <sub>Fig.</sub> | <sub>PDF</sub> |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| AutoSurvey | 530K (CS) | × | × | × | × | × | × | × | × | × | × |
| SurveyForge | 600K+20K (CS) | × | × | × | × | × | × | × | × | × | × |
| SurveyX | arXiv + online | ✓ | × | ✓ | ✓ | × | × | × | ✓ | × | ✓ |
| InteractiveSurvey | online + uploads | × | × | ✓ | × | × | × | × | × | × | ✓ |
| LiRA | provided refs. | × | × | × | × | × | ✓ | × | × | × | × |
| DeepSurvey | online | ✓ | × | ✓ | ✓ | × | ✓ | × | ✓ | × | × |
| **DAS** | **1.47M** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

**Text** and **Reuse** cover structured full-text profiles and their reuse across topics. **Tax.**, **Route** and **Plan** cover taxonomy construction from candidate papers, paper-to-section routing and claim planning. **Loop**, **Scope** and **Retry** cover review, localized replanning and retries after failed checks. **Fig.** denotes figures tailored to the manuscript.

</details>

## 220 surveys by DAS

<p align="center">
  <a href="https://zhikaixu24.github.io/projects/DAS/#manuscripts"><img src="assets/survey_library.webp" width="100%" alt="Six survey covers from the DAS library. Open the library to search all 220 surveys." /></a>
</p>

[Browse the survey library](https://zhikaixu24.github.io/projects/DAS/#manuscripts) by topic, title or number. Each entry opens a complete manuscript.

<details>
<summary><strong>Browse ten collections and download all 220 PDFs</strong></summary>

| Survey IDs | Collection |
|:---|:---|
| 001–020 | [Foundation models](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/1_Foundation%20Model) |
| 021–045 | [Vision foundation models](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/2_Vision%20Foundation%20Model) |
| 046–075 | [Multimodal large models](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/3_Multimodal%20Large%20Models) |
| 076–100 | [Generative AI, diffusion and video](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/4_Generative%20AI) |
| 101–125 | [3D and spatial intelligence](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/5_3D%20Spatial%20Intelligence) |
| 126–160 | [Embodied AI and robotics](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/6_Embodied%20AI%20Robotics) |
| 161–180 | [AI agents and reasoning](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/7_AI%20Agent%20Reasoning) |
| 181–195 | [Data-centric AI](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/8_Data-centric%20AI) |
| 196–200 | [Emerging interdisciplinary topics](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/9_Emerging%20Cross-disciplinary%20Topics) |
| 201–220 | [Top 20 high-potential topics](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/TOP_Popularity) |

Use a sparse checkout to download the PDFs from the project website repository (about 2.2 GB).

```bash
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/ZhikaiXu24/ZhikaiXu24.github.io.git das-surveys
git -C das-surveys sparse-checkout set projects/DAS/examples/gallery
```

</details>

## DAS-Bench

[30 topics](das-eval/src/resources/topics.json) span computer science (21) and other fields (9), including biomedicine, materials science and climate science. [DAS-Eval](das-eval/README.md) scores anonymized manuscripts on 16 criteria, each from 1 to 5.

[Explore all three judges](https://zhikaixu24.github.io/projects/DAS/#benchmark) · [Compare manuscripts side by side](https://zhikaixu24.github.io/projects/DAS/#compare) · [Benchmark on Hugging Face](https://huggingface.co/datasets/ZhikaiXu24/DAS-Bench)

### Overall scores across judges

All three judges ranked **DAS first among the nine systems**. The closest competitor was Gemini Deep Research under GPT-6.2 Astra and Naive RAG under both Claude Opus 5.5 and Qwen3.5.

<p align="center">
  <img src="assets/judge_overall.svg" width="428" alt="Overall scores from GPT, Opus and Qwen for nine systems and the human reference. DAS scored 4.18, 3.59 and 4.36, respectively." />
  <br />
  <sub>Gray lines show the range of scores across judges. Human surveys serve as a reference.</sub>
</p>

### Main comparison

**Overall** averages all 16 scores from GPT-6.2 Astra. **CAvg.** covers the 12 criteria for citations (BSC), taxonomy (TSQ) and discourse (HDQ), excluding manuscript assembly (MAR).

| Method | Overall&nbsp;↑ | CAvg.&nbsp;↑ | BSC&nbsp;↑ | TSQ&nbsp;↑ | HDQ&nbsp;↑ | MAR&nbsp;↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Human | 4.26 | 4.22 | 4.48 | 4.08 | 4.12 | 4.37 |
| Codex | 2.92 | 2.72 | 2.91 | 2.75 | 2.51 | 3.50 |
| GPT Deep Research | 3.59 | 3.76 | 4.03 | 3.35 | 3.89 | 3.08 |
| Gemini Deep Research | 3.73 | 3.82 | 3.75 | 3.72 | 3.99 | 3.48 |
| Naive RAG | 3.64 | 3.67 | 4.17 | 3.30 | 3.53 | 3.55 |
| AutoSurvey<sup>†</sup> | 3.03 | 3.37 | 4.01 | 2.76 | 3.35 | 1.99 |
| SurveyForge<sup>†</sup> | 3.43 | 3.82 | 4.18 | 3.58 | 3.69 | 2.25 |
| LiRA | 3.34 | 3.88 | 4.12 | 3.63 | 3.88 | 1.72 |
| InteractiveSurvey | 3.33 | 3.44 | 3.20 | 3.42 | 3.69 | 2.99 |
| **DAS** | **4.18** | **4.16** | **4.26** | **3.98** | **4.23** | **4.25** |

<sup>†</sup> AutoSurvey and SurveyForge cover the 21 computer science topics. The other seven systems cover all 30. The human reference consists of one published survey per topic and is excluded from system rankings.

<details>
<summary><strong>Scoring criteria and model judges</strong></summary>

- **BSC — Balanced Scholarly Citation Quality** measures support for claims, attribution, synthesis across references and citation balance.
- **TSQ — Taxonomic Synthesis Quality** measures coverage, clarity of boundaries between research directions, global organization and research insights.
- **HDQ — Hierarchical Discourse Quality** assesses goal alignment, argument progression, technical specificity and synthesis within sections.
- **MAR — Manuscript Assembly Reliability** checks reference integrity, visual integration, layout quality and completeness.

The three judges were GPT-6.2 Astra, Qwen3.5-397B-A17B-FP8 and Claude Opus 5.5. The [interactive table](https://zhikaixu24.github.io/projects/DAS/#benchmark) reports each judge's scores for all 16 criteria.

</details>

<details>
<summary><strong>Ablations, blinded comparisons and citation checks</strong></summary>

| Question | Finding |
|:---|:---|
| How much do the paper profiles contribute? | Replacing full profiles with titles and abstracts throughout generation lowered CAvg. from 4.16 to 3.84. |
| What does state reuse save? | Starting from the same drafts, reusing valid states reduced repair calls by 38.7% and review-loop tokens by 36.3%. Full DAS achieved a review pass rate of 86.29% at 0.79 million review-loop tokens per survey. |
| Which manuscripts did readers prefer? | Three researchers independently ranked anonymized manuscripts. DAS won the majority vote in 25/30 comparisons with Gemini Deep Research, 29/30 with LiRA, 27/30 with Naive RAG and 19/21 with AutoSurvey. |
| Did the cited papers support the claims? | Reviewers sampled four claims per survey. The cited sources supported 116 of 120 claims (96.7%), left one unsupported and contradicted three. |

</details>

<details>
<summary><strong>Annotated pages from five manuscripts on the same topic</strong></summary>

The annotations flag repeated citation groups, duplicated headings and figures that receive little discussion in the text. In the DAS example, the taxonomy diagram mirrors the section structure and the table groups methods by subsection.

<p align="center">
  <a href="assets/das_exps.webp">
    <img src="assets/das_exps.webp" width="100%" alt="Qualitative comparison of generated survey manuscripts" />
  </a>
</p>

</details>

<details>
<summary><strong>Evaluate a survey with DAS-Eval</strong></summary>

Install [DAS-Eval](das-eval/README.md) from the repository root and configure a vision-capable judge in `.env`. Evaluation uses the text API and may incur charges.

```bash
python -m pip install ./das-eval
cp -n .env.example .env
```

To evaluate the example on topic `001`, replace `demo_ID` with the run directory printed by `das`.

```bash
das-eval tsq-hdq --topic-id 001 --pdf runs/demo_ID/survey.pdf
das-eval mar --topic-id 001 --pdf runs/demo_ID/survey.pdf
```

[BSC citation evaluation](das-eval/README.md#bsc-citation-evaluation) also requires the survey Markdown, a bibliography map, paper metadata and source texts. Verify claims and references before submission.

</details>

## Citation

If you use DAS, DAS-Lake or DAS-Bench in your research, please cite the [original arXiv preprint](https://arxiv.org/abs/2608.18034).

```bibtex
@article{xu2026deepacademicsurvey,
  title   = {Deep Academic Survey: Stateful Agentic Orchestration over an Evolving Scholarly Metadata Lake},
  author  = {Xu, Zhikai and Xue, Zhucun and Hu, Teng and Wang, Yabiao and Liu, Yong and Zhang, Jiangning},
  journal = {arXiv preprint arXiv:2608.18034},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.18034}
}
```

## License and contact

The code and documentation use the [Apache License 2.0](LICENSE). The [paper metadata](https://huggingface.co/datasets/ZhikaiXu24/DAS-Lake) has separate terms on Hugging Face.

### Contact the authors

```text
zhikai.xu24@zju.edu.cn
```

```text
186368@zju.edu.cn
```
