<p align="center">
  <a href="https://zhikaixu24.github.io/projects/DAS/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/das-dark.png">
      <img src="assets/das-light.png" width="100%" alt="Deep Academic Survey (DAS)">
    </picture>
  </a><br>
  <strong>Stateful Agentic Orchestration over an Evolving Scholarly Metadata Lake</strong>
</p>

<p align="center">
  <a href="https://zhikaixu24.github.io/">Zhikai&nbsp;Xu</a><sup>1</sup>
  &nbsp; <a href="https://scholar.google.com/citations?hl=zh-CN&amp;user=m3KDreEAAAAJ">Zhucun&nbsp;Xue</a><sup>1</sup>
  &nbsp; <a href="https://sjtuplayer.github.io/">Teng&nbsp;Hu</a><sup>2</sup>
  &nbsp; <a href="https://scholar.google.com.hk/citations?hl=zh-CN&amp;user=xiK4nFUAAAAJ">Yabiao&nbsp;Wang</a><sup>1</sup>
  &nbsp; <a href="https://scholar.google.com/citations?user=qYcgBbEAAAAJ">Yong&nbsp;Liu</a><sup>1</sup>
  &nbsp; <a href="https://zhangzjn.github.io/">Jiangning&nbsp;Zhang</a><sup>1,✉</sup><br>
  <sub>¹ Zhejiang University &nbsp; · &nbsp; ² Shanghai Jiao Tong University &ensp; ✉&nbsp;Corresponding&nbsp;author</sub>
</p>

<p align="center">
  <a href="https://zhikaixu24.github.io/projects/DAS/"><img src="assets/links/project.svg" alt="Project" height="32"></a>
  <a href="https://arxiv.org/abs/2608.18034"><img src="assets/links/paper.svg" alt="Paper" height="32"></a>
  <a href="https://github.com/ZhikaiXu24/DAS/tree/cd7c4c0d429bd3fedf3760c819c287e98c280580/examples"><img src="assets/links/surveys.svg" alt="220 surveys" height="32"></a>
  <a href="https://huggingface.co/datasets/ZhikaiXu24/DAS-2M"><img src="assets/links/das-2m.svg" alt="DAS-2M" height="32"></a>
  <a href="https://huggingface.co/datasets/ZhikaiXu24/DAS-Bench"><img src="assets/links/das-bench.svg" alt="DAS-Bench" height="32"></a>
</p>

<p align="center">
  <a href="#generate-the-example-pdf">Quick&nbsp;start</a> &ensp; <a href="#overview">Overview</a> &ensp; <a href="#surveys-by-das">Surveys</a> &ensp; <a href="#das-bench">Results</a> &ensp; <a href="#releases">Releases</a> &ensp; <a href="#citation">Citation</a>
</p>

<a name="generate-the-example-pdf"></a>

## Two steps to a publication-ready survey draft

Turn **300 papers** on tool use by LLM agents into an illustrated survey. [Preview a sample PDF](https://zhikaixu24.github.io/projects/DAS/examples/benchmark/pdfs/DAS/001.pdf).

<img src="assets/steps/1.svg" width="22" alt="1"> &nbsp;**Clone and install**

```bash
git clone \
  https://github.com/ZhikaiXu24/DAS.git
cd DAS
python -m pip install ./das-method
cp -n .env.example .env
```

<img src="assets/steps/2.svg" width="22" alt="2"> &nbsp;**Connect text and image APIs in [`.env`](.env.example)**

```bash
das
```

Open **`runs/<run-id>/survey.pdf`** and check the claims and references before submission.

[Setup](das-method/README.md) · [Your papers](das-method/src/retrieval/README.md#use-your-own-papers) · [Resume](das-method/src/retrieval/README.md#resume-or-troubleshoot) · [Evaluation](das-eval/README.md)

<details>
<summary>API requirements and offline checks</summary>

The example runs without a local GPU. It uses two OpenAI-compatible services.

- **Text** (`SURVEY_LLM_*`) requires streaming Chat Completions. The first request contains about 398,000 characters.
- **Image generation** (`SURVEY_T2I_*`) uses `/images/generations`. The service should return `data[0].b64_json` or `data[0].url`.

Run `das --check` to validate the local setup offline. Generation may incur API charges.

</details>

## Overview

**Deep Academic Survey (DAS)** builds an outline from the literature and connects each claim to supporting papers. It keeps paragraph plans, citation plans and drafts separate, so it can correct a citation or reorganize a subsection while preserving the rest of the manuscript.

<p align="center">
  <a href="assets/das_teaser.pdf"><img src="assets/das_teaser.png" width="336" alt="How DAS combines literature discovery, drafting and review to produce a survey"></a>
  <a href="assets/das_overview.pdf"><img src="assets/das_overview.png" width="416" alt="DAS-Lake and DAS-Harness, from paper profiles and retrieval to revision and PDF assembly"></a>
</p>

- **DAS-Lake** stores reusable profiles of methods, experiments, findings and limitations. The study covers **1.47 million arXiv papers** from January 2020 through July 2026.
- **DAS-Harness** assigns papers to sections and plans claims and citations before drafting. Reusing valid plans reduced repair calls by **38.7%** under the same review policy.

<details>
<summary><b>DAS-Method</b> · From papers to PDF</summary>

- **Discovery.** DAS combines keyword and semantic search over DAS-Lake. The example starts with [300 preselected papers](das-method/src/resources/demo.json).
- **Organization.** The planner builds a taxonomy from the selected papers. The router assigns each paper to every section it can support.
- **Drafting.** DAS plans the purpose of each paragraph and the citations for each claim, then checks the draft against structural and formatting rules.
- **Revision and assembly.** The reviewer can request a direct edit, a new paragraph plan or a new subsection plan. DAS compiles the revised text, figures, tables and bibliography into a PDF.

[Explore the method](https://zhikaixu24.github.io/projects/DAS/#method) · [Build a search index](das-method/src/retrieval/README.md#build-an-index) · [Read the source guide](das-method/README.md#source-guide)

</details>

<details>
<summary><b>System capabilities</b> · Seven systems</summary>

The comparison covers AutoSurvey, SurveyForge, SurveyX, InteractiveSurvey, LiRA, DeepSurvey and DAS. Each row lists the systems that document the capability.

| Capability | Systems |
|:--|:--|
| Structured extraction from full text | SurveyX, DeepSurvey, DAS |
| Reuse of paper profiles across topics | DAS |
| Taxonomy grounded in candidate papers | SurveyX, InteractiveSurvey, DeepSurvey, DAS |
| Paper-to-section routing | SurveyX, DeepSurvey, DAS |
| Claim planning | DAS |
| Review and revision loop | LiRA, DeepSurvey, DAS |
| Replanning only the affected text | DAS |
| Automatic retries after rule checks | SurveyX, DeepSurvey, DAS |
| Figures tailored to manuscript content | DAS |
| Compiled PDF | SurveyX, InteractiveSurvey, DAS |

</details>

## Surveys by DAS

Browse **[220 complete surveys](https://zhikaixu24.github.io/projects/DAS/#manuscripts)** across ten collections. Try [reasoning with foundation models](https://zhikaixu24.github.io/projects/DAS/examples/gallery/1_Foundation%20Model/009_foundation_models_as_general_purpose_reasoning_engines.pdf), [long-form video synthesis](https://zhikaixu24.github.io/projects/DAS/examples/gallery/4_Generative%20AI/087_long_video_generation.pdf) or [robot imitation learning](https://zhikaixu24.github.io/projects/DAS/examples/gallery/6_Embodied%20AI%20Robotics/153_robot_imitation_learning.pdf).

<p align="center">
  <a href="https://zhikaixu24.github.io/projects/DAS/#manuscripts"><img src="assets/das_github_preview.png" width="650" alt="First pages of ten surveys generated by DAS"></a>
</p>

<details>
<summary><b>Browse all 10 collections on GitHub</b></summary>

| Collection | IDs | Surveys |
|:--|:--|--:|
| [Foundation models](https://github.com/ZhikaiXu24/DAS/tree/cd7c4c0d429bd3fedf3760c819c287e98c280580/examples/1_Foundation%20Model) | 001–020 | 20 |
| [Vision foundation models](https://github.com/ZhikaiXu24/DAS/tree/cd7c4c0d429bd3fedf3760c819c287e98c280580/examples/2_Vision%20Foundation%20Model) | 021–045 | 25 |
| [Multimodal large models](https://github.com/ZhikaiXu24/DAS/tree/cd7c4c0d429bd3fedf3760c819c287e98c280580/examples/3_Multimodal%20Large%20Models) | 046–075 | 30 |
| [Generative AI, diffusion and video](https://github.com/ZhikaiXu24/DAS/tree/cd7c4c0d429bd3fedf3760c819c287e98c280580/examples/4_Generative%20AI) | 076–100 | 25 |
| [3D and spatial intelligence](https://github.com/ZhikaiXu24/DAS/tree/cd7c4c0d429bd3fedf3760c819c287e98c280580/examples/5_3D%20Spatial%20Intelligence) | 101–125 | 25 |
| [Embodied AI and robotics](https://github.com/ZhikaiXu24/DAS/tree/cd7c4c0d429bd3fedf3760c819c287e98c280580/examples/6_Embodied%20AI%20Robotics) | 126–160 | 35 |
| [Agents and reasoning](https://github.com/ZhikaiXu24/DAS/tree/cd7c4c0d429bd3fedf3760c819c287e98c280580/examples/7_AI%20Agent%20Reasoning) | 161–180 | 20 |
| [Data-centric AI](https://github.com/ZhikaiXu24/DAS/tree/cd7c4c0d429bd3fedf3760c819c287e98c280580/examples/8_Data-centric%20AI) | 181–195 | 15 |
| [Cross-disciplinary topics](https://github.com/ZhikaiXu24/DAS/tree/cd7c4c0d429bd3fedf3760c819c287e98c280580/examples/9_Emerging%20Cross-disciplinary%20Topics) | 196–200 | 5 |
| [Top 20 high-potential topics](https://github.com/ZhikaiXu24/DAS/tree/cd7c4c0d429bd3fedf3760c819c287e98c280580/examples/TOP_Popularity) | 201–220 | 20 |

</details>

## DAS-Bench

[**DAS-Bench**](https://huggingface.co/datasets/ZhikaiXu24/DAS-Bench) covers [30 topics](das-eval/src/resources/topics.json), with 21 in computer science and nine in other fields. [**DAS-Eval**](das-eval/README.md) scores citations, synthesis, discourse and manuscript assembly using **16 criteria**.

All three model judges ranked DAS **first overall among nine systems**. In blind comparisons against four baselines, human reviewers preferred DAS by majority vote in **100 of 111** cases (90.1%).

[Explore scores](https://zhikaixu24.github.io/projects/DAS/#benchmark) &nbsp; · &nbsp; [Compare manuscripts](https://zhikaixu24.github.io/projects/DAS/#compare)

<details>
<summary><b>Main comparison</b> · GPT-6.2 Astra</summary>

Among the seven systems evaluated on all 30 topics, DAS scored **4.18/5** overall, followed by Gemini Deep Research at **3.73/5**.

| System | Topics | BSC | TSQ | HDQ | CAvg. | MAR | Overall |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Human (reference) | 30 | 4.48 | 4.08 | 4.12 | 4.22 | 4.37 | 4.26 |
| Codex | 30 | 2.91 | 2.75 | 2.51 | 2.72 | 3.50 | 2.92 |
| GPT Deep Research | 30 | 4.03 | 3.35 | 3.89 | 3.76 | 3.08 | 3.59 |
| Gemini Deep Research | 30 | 3.75 | 3.72 | 3.99 | 3.82 | 3.48 | 3.73 |
| Naive RAG | 30 | 4.17 | 3.30 | 3.53 | 3.67 | 3.55 | 3.64 |
| LiRA | 30 | 4.12 | 3.63 | 3.88 | 3.88 | 1.72 | 3.34 |
| InteractiveSurvey | 30 | 3.20 | 3.42 | 3.69 | 3.44 | 2.99 | 3.33 |
| **DAS** | 30 | **4.26** | **3.98** | **4.23** | **4.16** | **4.25** | **4.18** |
| AutoSurvey | 21 CS | 4.01 | 2.76 | 3.35 | 3.37 | 1.99 | 3.03 |
| SurveyForge | 21 CS | 4.18 | 3.58 | 3.69 | 3.82 | 2.25 | 3.43 |

Judges score each criterion from 1 to 5. **CAvg.** is the mean of the 12 content scores. **Overall** is the mean across all 16 criteria. AutoSurvey and SurveyForge cover the 21 computer science topics. Human surveys serve as a reference.

- **BSC · Balanced Scholarly Citation Quality** checks whether sources support claims and how citations are distributed.
- **TSQ · Taxonomic Synthesis Quality** assesses coverage and how clearly the survey distinguishes research directions.
- **HDQ · Hierarchical Discourse Quality** evaluates how arguments develop within and across sections.
- **MAR · Manuscript Assembly Reliability** checks references, visuals, layout and completeness.

</details>

<details>
<summary><b>Qualitative manuscript comparison</b></summary>

Compare how Codex, GPT Deep Research, AutoSurvey, InteractiveSurvey and DAS cite individual claims, organize sections and connect figures to the surrounding discussion.

[![Annotated manuscript pages from five systems](assets/das_exps.webp)](assets/das_exps.webp)

</details>

<details>
<summary><b>Human evaluation and ablations</b></summary>

| Study | Finding |
|:--|:--|
| Blind review | Majority votes favored DAS over Gemini Deep Research on 25/30 topics, LiRA on 29/30, Naive RAG on 27/30 and AutoSurvey on 19/21. |
| Citation audit | Of 120 randomly sampled claims, 116 had support in the cited papers, one lacked support and three contradicted their sources. |
| Paper profiles | Across 100 papers, full-text profiles captured 60.9% of key facts. Titles and abstracts captured 32.0%. |
| Revision | Reusing plans reduced repair calls from 196.97 to 120.73 per survey. The share of subsections passing an additional review rose from 81.43% to 86.29%. |

</details>

## Releases

- **2026-12-20** &nbsp; [DAS-Method](das-method/) and the updated [DAS-Eval](das-eval/) are available with a runnable example.
- **2026-08-20** &nbsp; [DAS-Bench](https://huggingface.co/datasets/ZhikaiXu24/DAS-Bench) launched on Hugging Face.
- **2026-08-14** &nbsp; We released [220 survey PDFs](https://github.com/ZhikaiXu24/DAS/tree/cd7c4c0d429bd3fedf3760c819c287e98c280580/examples).
- **2026-08-08** &nbsp; We released the [DAS-2M metadata collection](https://huggingface.co/datasets/ZhikaiXu24/DAS-2M), DAS-Bench and its evaluation toolkit.

## Citation

<details>
<summary>Cite the <a href="https://arxiv.org/abs/2608.18034">original arXiv preprint</a> · BibTeX</summary>

```bibtex
@article{xu2026deepacademicsurvey,
  title   = {Deep Academic Survey: Stateful Agentic Closed-Loop Paradigm
             for Academic Survey Automation},
  author  = {Xu, Zhikai and Xue, Zhucun and Hu, Teng and
             Wang, Yabiao and Liu, Yong and Zhang, Jiangning},
  journal = {arXiv preprint arXiv:2608.18034},
  year    = {2026}
}
```

</details>

The code and documentation use the [Apache License 2.0](LICENSE). [DAS-2M](https://huggingface.co/datasets/ZhikaiXu24/DAS-2M) has separate terms.

## ✉️ Contact

[zhikai.xu24@zju.edu.cn](mailto:zhikai.xu24@zju.edu.cn) &nbsp; · &nbsp; [186368@zju.edu.cn](mailto:186368@zju.edu.cn)
