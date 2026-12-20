<p align="center">
  <a href="https://zhikaixu24.github.io/projects/DAS/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/das-dark.png">
      <img src="assets/das-light.png" width="100%" alt="Deep Academic Survey (DAS)">
    </picture>
  </a>
</p>

<p align="center">
  Zhikai&nbsp;Xu<sup>1,*</sup> &nbsp; Zhucun&nbsp;Xue<sup>1,*</sup> &nbsp; Teng&nbsp;Hu<sup>2</sup> &nbsp; Yabiao&nbsp;Wang<sup>1</sup> &nbsp; Yong&nbsp;Liu<sup>1</sup> &nbsp; Jiangning&nbsp;Zhang<sup>1,✉</sup><br>
  <sub>¹ Zhejiang University &nbsp; · &nbsp; ² Shanghai Jiao Tong University &nbsp; · &nbsp; *&nbsp;Equal&nbsp;contribution &nbsp; · &nbsp; ✉&nbsp;Corresponding&nbsp;author</sub>
</p>

<p align="center">
  <a href="https://zhikaixu24.github.io/projects/DAS/"><img src="assets/links/project.svg" alt="Project" height="32"></a>
  <a href="https://arxiv.org/abs/2608.18034"><img src="assets/links/paper.svg" alt="Paper" height="32"></a>
  <a href="https://github.com/ZhikaiXu24/DAS/tree/cd7c4c0d429bd3fedf3760c819c287e98c280580/examples"><img src="assets/links/surveys.svg" alt="220 surveys" height="32"></a>
  <a href="https://huggingface.co/datasets/ZhikaiXu24/DAS-2M"><img src="assets/links/das-2m.svg" alt="DAS-2M" height="32"></a>
  <a href="https://huggingface.co/datasets/ZhikaiXu24/DAS-Bench"><img src="assets/links/das-bench.svg" alt="DAS-Bench" height="32"></a>
</p>

<a name="generate-the-example-pdf"></a>

## Three steps to a publication-ready survey draft

Turn **300 papers** on tool learning for LLM agents into a cited PDF with figures and tables. No local GPU needed.

<img src="assets/steps/1.svg" width="22" alt="1"> &nbsp;**Clone and install** &nbsp; · &nbsp; Python 3.10+ on Linux, macOS or WSL with `latexmk`, `pdflatex` and `bibtex`.

```bash
git clone \
  https://github.com/ZhikaiXu24/DAS.git
cd DAS
python -m pip install ./das-method
cp -n .env.example .env
```

<img src="assets/steps/2.svg" width="22" alt="2"> &nbsp;**Connect two OpenAI-compatible APIs** &nbsp; · &nbsp; Set each service’s base URL, model name and API key in [`.env`](.env.example).

- **Text** (`SURVEY_LLM_*`) — Streaming Chat Completions. The first request uses about 398,000 characters.
- **Images** (`SURVEY_T2I_*`) — `/images/generations` returning `data[0].b64_json` or `data[0].url`.

<img src="assets/steps/3.svg" width="22" alt="3"> &nbsp;**Type three letters** &nbsp; · &nbsp; Try `das --check` offline first. Generation may incur API charges.

```bash
das
```

Open **`runs/<run-id>/survey.pdf`** and verify the claims and references before submission.

[Your own papers](das-method/src/retrieval/README.md#use-your-own-papers) &nbsp; · &nbsp; [Resume](das-method/src/retrieval/README.md#resume-or-troubleshoot) &nbsp; · &nbsp; [Evaluation](das-eval/README.md)

## How DAS works

<p align="center">
  <a href="assets/das_teaser.pdf"><img src="assets/das_teaser.png" width="42%" alt="How DAS combines literature discovery, drafting and review to produce a survey"></a>&nbsp;
  <a href="assets/das_overview.pdf"><img src="assets/das_overview.png" width="52%" alt="DAS-Lake and DAS-Harness, from paper profiles and retrieval to revision and PDF assembly"></a>
</p>

<details>
<summary><b>Citation and license</b></summary>

```bibtex
@article{xu2026deepacademicsurvey,
  title   = {Deep Academic Survey: Stateful Agentic Closed-Loop Paradigm for Academic Survey Automation},
  author  = {Xu, Zhikai and Xue, Zhucun and Hu, Teng and Wang, Yabiao and Liu, Yong and Zhang, Jiangning},
  journal = {arXiv preprint arXiv:2608.18034},
  year    = {2026}
}
```

The code and documentation are available under the [Apache License 2.0](LICENSE). [DAS-2M](https://huggingface.co/datasets/ZhikaiXu24/DAS-2M) has separate terms.

</details>

## ✉️ Contact

[zhikai.xu24@zju.edu.cn](mailto:zhikai.xu24@zju.edu.cn) &nbsp; · &nbsp; [186368@zju.edu.cn](mailto:186368@zju.edu.cn)
