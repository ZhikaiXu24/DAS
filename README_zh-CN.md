<div align="center">

<picture>
  <source media="(max-width: 620px)" srcset="assets/das_title_mobile.svg" />
  <img src="assets/das_title.svg" width="100%" alt="Deep Academic Survey — 持续演化的学术元数据湖与有状态智能体编排" />
</picture>

[Zhikai&nbsp;Xu](https://zhikaixu24.github.io/)<sup>1</sup> &nbsp; [Zhucun&nbsp;Xue](https://scholar.google.com/citations?hl=zh-CN&user=m3KDreEAAAAJ)<sup>1</sup> &nbsp; [Teng&nbsp;Hu](https://sjtuplayer.github.io/)<sup>2</sup> &nbsp; [Yabiao&nbsp;Wang](https://scholar.google.com.hk/citations?hl=zh-CN&user=xiK4nFUAAAAJ)<sup>1</sup> &nbsp; [Yong&nbsp;Liu](https://scholar.google.com/citations?user=qYcgBbEAAAAJ)<sup>1</sup> &nbsp; [Jiangning&nbsp;Zhang](https://zhangzjn.github.io/)<sup>1,&#8288;&#9993;&#65038;</sup>

<sup>1</sup>浙江大学 &ensp; <sup>2</sup>上海交通大学 &ensp; <sup>&#9993;&#65038;</sup>&nbsp;通讯作者

[English](README.md) &nbsp;·&nbsp; **简体中文**

<a href="https://zhikaixu24.github.io/projects/DAS/" title="项目官网"><img width="136" src="assets/links/project.svg" alt="项目官网" /></a>&nbsp;<a href="https://arxiv.org/abs/2608.18034" title="arXiv"><img width="136" src="assets/links/paper.svg" alt="arXiv" /></a> <a href="https://zhikaixu24.github.io/projects/DAS/#manuscripts" title="220 篇综述"><img width="136" src="assets/links/surveys.svg" alt="220 篇综述" /></a> <a href="https://huggingface.co/datasets/ZhikaiXu24/DAS-Lake" title="DAS-Lake · Hugging Face"><img width="136" src="assets/links/das-lake.svg" alt="DAS-Lake · Hugging Face" /></a>&nbsp;<a href="https://huggingface.co/datasets/ZhikaiXu24/DAS-Bench" title="DAS-Bench · Hugging Face"><img width="136" src="assets/links/das-bench.svg" alt="DAS-Bench · Hugging Face" /></a>

[入门](#generate-the-example-pdf) · [选题](#自选研究主题) · [亮点](#研究亮点) · [方法](#das-如何撰写综述) · [综述](#das-生成的-220-篇综述) · [评测](#das-bench) · [引用](#引用)

</div>

<a name="generate-the-example-pdf"></a>
<p align="center">
  <picture>
    <source media="(max-width: 620px)" srcset="assets/two_steps_mobile.svg" />
    <img src="assets/two_steps.svg" width="100%" alt="一个仓库，两个 API。" />
  </picture>
</p>

DAS 将一组论文整理成一篇**面向正式发表的学术综述**，为具体论点匹配引文，生成图表，并将全文编译为 PDF。

第一次使用，建议先试试内置的 [300 篇候选论文](das-method/src/resources/demo.json)，主题为「大语言模型智能体的工具学习与函数调用」。运行示例无需本地 GPU 或检索索引。已有选题？直接看[如何生成自己的综述](#自选研究主题)。

### 用 Codex 运行 · 推荐

将下面的指令复制到 Codex。你只需准备文本生成和图像生成两组 API 配置。请在本地 `.env` 文件中填写密钥，避免将密钥发到对话中。生成综述可能产生 API 费用。

```text
克隆或复用以下仓库
https://github.com/ZhikaiXu24/DAS
用 Python 3.10+ 虚拟环境安装
./das-method，配好 latexmk、
pdflatex 和 bibtex。

若无 .env，从 .env.example 创建。
请仅引导我在本地填写两组兼容 OpenAI
的 API 地址、模型名和密钥，分别用于
长上下文流式文本生成和图像生成。
不要显示或提交密钥，不要改源码。

执行 das --check 并解决环境问题。
检查通过后运行 das，用内置的 300 篇
论文生成综述。验证 PDF 并返回绝对路径。
```

<details>
<summary><strong>手动部署 · 克隆、配置与运行</strong></summary>

适用于 macOS、Linux 或 WSL。请准备 Python 3.10 及以上版本，并安装包含 `latexmk`、`pdflatex` 和 `bibtex` 的 TeX 发行版。

<img src="assets/steps/1.svg" width="21" alt="1" /> &nbsp;**安装 [DAS-Method](das-method/README.md)**

```bash
git clone https://github.com/ZhikaiXu24/DAS.git
cd DAS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./das-method
cp -n .env.example .env
```

<img src="assets/steps/2.svg" width="21" alt="2" /> &nbsp;**配置两个 API，生成 PDF**

在仓库根目录的 `.env` 中填写[这六项配置](.env.example)。将示例值换成服务商提供的信息。接口地址保留版本前缀，不要附加具体的请求路径。

```dotenv
SURVEY_LLM_BASE_URL=https://api.openai.com/v1
SURVEY_LLM_MODEL_NAME=<text-model>
SURVEY_LLM_API_KEY=<text-key>

SURVEY_T2I_BASE_URL=https://api.openai.com/v1
SURVEY_T2I_MODEL_NAME=<image-model>
SURVEY_T2I_API_KEY=<image-key>
```

文本模型需要支持 `/chat/completions` 流式输出和长上下文。首次生成大纲的输入约为 39.8 万个字符。图像服务需要支持 `/images/generations`。

在仓库根目录执行以下命令。`das --check` 只检查本地环境，不会调用模型。检查通过后，`das` 开始生成综述。

```bash
das --check && das
```

</details>

**输出文件** &nbsp; `runs/<run-id>/survey.pdf` &nbsp; · &nbsp; [查看 PDF 样例](https://zhikaixu24.github.io/projects/DAS/examples/benchmark/pdfs/DAS/001.pdf) &nbsp; · &nbsp; [从中断处继续](das-method/src/retrieval/README.md#resume-or-troubleshoot)

*DAS 只有三个字母，参考文献可就长多了。*

## 自选研究主题

**已经选好论文？** 将研究问题和按相关性排序的论文档案整理成 [`papers.json`](das-method/src/retrieval/README.md#use-your-own-papers)，依次运行 `das --check --input papers.json` 和 `das --input papers.json`。这种方式会跳过检索。

**希望 DAS 帮你检索文献？** 从 [Hugging Face 下载 DAS-Lake](https://huggingface.co/datasets/ZhikaiXu24/DAS-Lake)，其中包含约 **147 万篇 arXiv 论文**的结构化档案。本地 LanceDB 索引建好后，可以跨选题复用。[已有索引](das-method/src/retrieval/README.md#retrieve-from-an-existing-corpus)的用户，请使用与建库时一致的嵌入模型进行查询。

<details>
<summary><strong>用 Codex 配置主题检索</strong></summary>

```text
请为 https://github.com/ZhikaiXu24/DAS 配置自选主题检索。
按照 README 安装 DAS，先询问我的研究主题和文献时间范围。
检查硬件、磁盘和已有索引，优先复用兼容的资源。

如需建库，从 https://huggingface.co/datasets/ZhikaiXu24/DAS-Lake
下载所需月份的元数据，按每篇论文一个 JSON 文件转换。
构建并测试本地 LanceDB 索引，确保建库与查询使用相同的嵌入模型，
并告诉我索引覆盖的时间范围。

引导我在本地 .env 填好缺少的文本和图像 API 配置。
不显示或提交密钥，不改源码。用我的选题执行 das --check --topic，
通过后用 das --topic 生成综述。验证 PDF 并返回文件的绝对路径。
```

</details>

<details>
<summary><strong>手动配置 DAS-Lake · 以一个月的数据为例</strong></summary>

先按上方的手动部署说明完成安装和两组 API 配置，可以跳过示例生成。建库需要 vLLM 和兼容的加速硬件。请先安装 `zstd` 命令行工具。以下命令在仓库根目录、激活虚拟环境后执行，第一条命令会安装 Hugging Face 命令行工具。

**1. 下载样例数据。** 本例的检索范围**仅为 2025 年 1 月**。下载的是结构化论文档案，向量在本地计算。

```bash
python -m pip install './das-method[retrieval,index]' huggingface_hub
hf download ZhikaiXu24/DAS-Lake metadata/2025/metadata_2025-01.jsonl.zst \
  --repo-type dataset --local-dir data/lake
hf download Qwen/Qwen3-Embedding-0.6B --local-dir models/Qwen3-Embedding-0.6B
```

**2. 整理论文档案。** [建库工具](das-method/src/retrieval/build_db.py)按每篇论文一个 JSON 文件读取数据。本例会跳过缺少标题的记录，并保留已有文件。建库后请保留这些文件及其路径。若需回查全文，还需准备对应的解析原文，并在 `basic_info.file_path` 中填写本地路径。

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

**3. 构建并验证索引。** 检查 `check_db` 输出的文本检索和向量检索结果。单独运行 `das --check` 不会查询数据库。

```bash
python -m das_method.retrieval.build_db --year 2025 --months 01 \
  --model-path models/Qwen3-Embedding-0.6B --mode append
export SURVEY_LANCEDB_TABLE_NAMES=meta_all_2025
python -m das_method.retrieval.check_db --table "$SURVEY_LANCEDB_TABLE_NAMES"
```

请在同一终端继续运行下方命令。如需在新终端复用该表，可将 `SURVEY_LANCEDB_TABLE_NAMES=meta_all_2025` 写入 `.env`。如需扩大检索范围，请按需转换其他月份的分片，并参考[跨年度建库说明](das-method/src/retrieval/README.md#build-an-index)。

</details>

索引和 API 就绪后，将下面的示例选题换成你的研究主题。

```bash
das --check --topic "Reasoning in Large Language Models" &&
das --topic "Reasoning in Large Language Models"
```

## 研究亮点

- **DAS-Lake** 将 **147 万篇 arXiv 论文**的全文信息提炼成可跨选题复用的结构化档案。在对同一批 100 篇论文的比较中，档案保留了 60.9% 的关键信息，仅用标题和摘要则为 32.0%。
- **DAS-Harness** 在起草前规划每段要提出哪些论点、由哪些论文支撑。计划和草稿分开保存，因此可以单独修改一个段落。在修复策略相同的条件下，复用仍然有效的写作状态使修复调用次数减少了 **38.7%**。
- **DAS-Bench** 覆盖跨学科的 **30 个主题**。三个评审模型均将 DAS 的综合表现排在 **9 个系统中的第一位**。在与四个基线系统的盲评中，DAS 在 **111 次比较中赢得 100 次（90.1%）**。

<p align="center">
  <a href="assets/das_teaser.pdf"><img src="assets/das_teaser.png" width="530" alt="DAS 如何利用论文档案，完成写作规划、审阅和 PDF 编译" /></a>
</p>

## DAS 如何撰写综述

同一篇论文可以在不同章节发挥不同作用。它的模型架构可以支撑「方法」中的技术分类，实验局限则可以为「挑战」中的分析提供依据。**DAS-Lake** 保存论文信息，**DAS-Harness** 根据每篇综述的论证需要安排这些信息。

<p align="center">
  <a href="assets/das_overview.pdf">
    <img src="assets/das_overview.png" width="100%" alt="DAS-Lake 与 DAS-Harness 从混合检索、文献分配到审阅修复和定稿的流程" />
  </a>
</p>

### DAS-Lake

研究使用的数据快照覆盖 2020 年 1 月至 2026 年 7 月提交至 arXiv 的论文。DAS 从每篇论文提取研究方法、实验设置、主要发现和局限，并在构建时保留指向解析原文的链接。每月更新时，系统按 arXiv 编号去重，并更新词法索引和语义索引。

规划研究分类时，系统读取每篇候选论文的精简档案，识别主要研究方向。规划具体论点时，系统读取分配给当前段落的完整档案。若缺少必要的技术细节，还可以回查原文。

[在 Hugging Face 获取论文元数据](https://huggingface.co/datasets/ZhikaiXu24/DAS-Lake) · [构建检索索引](das-method/src/retrieval/README.md#build-an-index)

### DAS-Harness

1. **组织文献。** DAS 检索候选论文，识别研究方向，并将每篇论文分配到它能支撑的章节。如果能分配的论文太少，系统会重新规划分类和文献分配。
2. **规划论证。** 段落规划器决定各段承担的论证任务。对需要详细展开的段落，论点规划器先将具体论点与支撑文献配对，再由写作智能体起草。
3. **按问题范围修订。** 引用位置不当时，局部编辑即可。论证有缺口时，系统可以重新规划该段论点。若多个段落内容重叠，则可重新规划整个小节。每次修复后，DAS 重新检查修订结果，并保留未受影响的写作状态。
4. **完成定稿。** DAS 根据研究分类和章节内容绘图，生成对比表，整理参考文献及交叉引用，最后编译为 PDF。

<details>
<summary><strong>比较七个综述生成系统的能力</strong></summary>

✓ 表示已有公开资料明确说明支持该能力，× 表示不支持或尚无公开说明。

| <sub>系统</sub> | <sub>语料</sub> | <sub>全文</sub> | <sub>复用</sub> | <sub>分类</sub> | <sub>分配</sub> | <sub>论点</sub> | <sub>审阅</sub> | <sub>局部</sub> | <sub>重试</sub> | <sub>绘图</sub> | <sub>PDF</sub> |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| AutoSurvey | 530K (CS) | × | × | × | × | × | × | × | × | × | × |
| SurveyForge | 600K+20K (CS) | × | × | × | × | × | × | × | × | × | × |
| SurveyX | arXiv + 在线 | ✓ | × | ✓ | ✓ | × | × | × | ✓ | × | ✓ |
| InteractiveSurvey | 在线与上传 | × | × | ✓ | × | × | × | × | × | × | ✓ |
| LiRA | 自备文献 | × | × | × | × | × | ✓ | × | × | × | × |
| DeepSurvey | 在线 | ✓ | × | ✓ | ✓ | × | ✓ | × | ✓ | × | × |
| **DAS** | **1.47M** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

**全文**与**复用**分别指结构化全文档案和跨主题复用。**分类**、**分配**和**论点**分别指依据候选论文构建分类体系、按论文分配章节和规划论点。**审阅**、**局部**和**重试**分别指循环审阅、局部重规划和检查失败后重试。**绘图**指根据稿件内容生成配图。

</details>

## DAS 生成的 220 篇综述

<p align="center">
  <a href="https://zhikaixu24.github.io/projects/DAS/#manuscripts"><img src="assets/survey_library.webp" width="100%" alt="六篇综述的封面。点击进入可检索的 220 篇综述库。" /></a>
</p>

在[综述库](https://zhikaixu24.github.io/projects/DAS/#manuscripts)中按主题、标题或编号搜索，点击任意一篇即可阅读全文。

<details>
<summary><strong>浏览十大主题分类，下载全部 220 篇 PDF</strong></summary>

| 综述编号 | 主题分类 |
|:---|:---|
| 001–020 | [基础模型](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/1_Foundation%20Model) |
| 021–045 | [视觉基础模型](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/2_Vision%20Foundation%20Model) |
| 046–075 | [多模态大模型](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/3_Multimodal%20Large%20Models) |
| 076–100 | [生成式人工智能、扩散模型与视频](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/4_Generative%20AI) |
| 101–125 | [三维与空间智能](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/5_3D%20Spatial%20Intelligence) |
| 126–160 | [具身智能与机器人](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/6_Embodied%20AI%20Robotics) |
| 161–180 | [智能体与推理](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/7_AI%20Agent%20Reasoning) |
| 181–195 | [以数据为中心的人工智能](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/8_Data-centric%20AI) |
| 196–200 | [新兴交叉学科](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/9_Emerging%20Cross-disciplinary%20Topics) |
| 201–220 | [20 个高潜力研究主题](https://github.com/ZhikaiXu24/ZhikaiXu24.github.io/tree/main/projects/DAS/examples/gallery/TOP_Popularity) |

使用 Git 稀疏检出，单独下载项目官网仓库中的综述 PDF（约 2.2 GB）。

```bash
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/ZhikaiXu24/ZhikaiXu24.github.io.git das-surveys
git -C das-surveys sparse-checkout set projects/DAS/examples/gallery
```

</details>

## DAS-Bench

[30 个评测主题](das-eval/src/resources/topics.json)中，21 个来自计算机科学，另 9 个来自生物医学、材料科学、气候科学等领域。[DAS-Eval](das-eval/README.md) 从 16 项指标评估匿名稿件，每项计 1 至 5 分。

[查看三个模型的评分](https://zhikaixu24.github.io/projects/DAS/#benchmark) · [并排比较稿件](https://zhikaixu24.github.io/projects/DAS/#compare) · [在 Hugging Face 获取评测数据](https://huggingface.co/datasets/ZhikaiXu24/DAS-Bench)

### 三个评审模型的综合评分

三个评审模型均将 **DAS 排在 9 个系统中的第一位**。在 GPT-6.2 Astra 的评测中，Gemini Deep Research 排名第二。在 Claude Opus 5.5 和 Qwen3.5 的评测中，Naive RAG 均排名第二。

<p align="center">
  <img src="assets/judge_overall.svg" width="428" alt="三个评审模型对九个系统和人工综述的综合评分。DAS 得分依次为 4.18、3.59、4.36。" />
  <br />
  <sub>灰线表示三个评审模型给出的分数范围。人工撰写的综述作为参照。</sub>
</p>

### 主要结果

**Overall** 是 GPT-6.2 Astra 对 16 项指标的平均评分。**CAvg.** 只计算引用（BSC）、分类体系（TSQ）和论述质量（HDQ）三个维度共 12 项指标的平均分，不含稿件组装（MAR）。

| 方法 | Overall&nbsp;↑ | CAvg.&nbsp;↑ | BSC&nbsp;↑ | TSQ&nbsp;↑ | HDQ&nbsp;↑ | MAR&nbsp;↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 人工综述 | 4.26 | 4.22 | 4.48 | 4.08 | 4.12 | 4.37 |
| Codex | 2.92 | 2.72 | 2.91 | 2.75 | 2.51 | 3.50 |
| GPT Deep Research | 3.59 | 3.76 | 4.03 | 3.35 | 3.89 | 3.08 |
| Gemini Deep Research | 3.73 | 3.82 | 3.75 | 3.72 | 3.99 | 3.48 |
| Naive RAG | 3.64 | 3.67 | 4.17 | 3.30 | 3.53 | 3.55 |
| AutoSurvey<sup>†</sup> | 3.03 | 3.37 | 4.01 | 2.76 | 3.35 | 1.99 |
| SurveyForge<sup>†</sup> | 3.43 | 3.82 | 4.18 | 3.58 | 3.69 | 2.25 |
| LiRA | 3.34 | 3.88 | 4.12 | 3.63 | 3.88 | 1.72 |
| InteractiveSurvey | 3.33 | 3.44 | 3.20 | 3.42 | 3.69 | 2.99 |
| **DAS** | **4.18** | **4.16** | **4.26** | **3.98** | **4.23** | **4.25** |

<sup>†</sup> AutoSurvey 和 SurveyForge 覆盖 21 个计算机科学主题，其余 7 个系统覆盖全部 30 个主题。每个主题选取一篇已发表的人工综述作为参照，不参与系统排名。

<details>
<summary><strong>评分标准与评审模型</strong></summary>

- **BSC · 学术引用质量**考察引文对论点的支撑、归因准确性、多文献综合和引用均衡性。
- **TSQ · 分类体系质量**考察研究方向的覆盖度、分类边界的清晰度、整体组织和研究洞见。
- **HDQ · 层次化论述质量**考察写作目标的一致性、论证推进、技术细节和章节内的综合分析。
- **MAR · 稿件组装可靠性**考察引用完整性、图文融合、排版质量和稿件完整性。

评审模型为 GPT-6.2 Astra、Qwen3.5-397B-A17B-FP8 和 Claude Opus 5.5。[交互式评分表](https://zhikaixu24.github.io/projects/DAS/#benchmark)提供三个模型对全部 16 项指标的评分。

</details>

<details>
<summary><strong>消融实验、匿名盲评与引用核验</strong></summary>

| 问题 | 实验发现 |
|:---|:---|
| 论文档案有多大作用？ | 在整个生成过程中将完整档案替换为标题和摘要后，CAvg. 从 4.16 降至 3.84。 |
| 复用写作状态节省了哪些开销？ | 从相同草稿出发，复用有效状态使修复调用次数减少 38.7%，审阅循环消耗的词元数减少 36.3%。完整 DAS 的审阅通过率为 86.29%，每篇综述的审阅循环平均消耗 79 万个词元。 |
| 读者更喜欢哪份稿件？ | 三位研究人员独立对匿名稿件排序。按多数票统计，DAS 对 Gemini Deep Research、LiRA、Naive RAG 和 AutoSurvey 分别赢得 25/30、29/30、27/30 和 19/21 次比较。 |
| 引用的论文能支撑论点吗？ | 评审者从每篇综述抽查 4 个论点。120 个论点中，116 个（96.7%）得到引用文献支持，1 个缺乏支持，3 个与文献内容相矛盾。 |

</details>

<details>
<summary><strong>同一选题下五份稿件的标注示例</strong></summary>

标注指出了成组引文反复出现、标题重复、正文对插图讨论不足等问题。在 DAS 示例中，分类图与章节结构对应，对比表按小节组织不同方法。

<p align="center">
  <a href="assets/das_exps.webp">
    <img src="assets/das_exps.webp" width="100%" alt="不同系统生成的学术综述对比" />
  </a>
</p>

</details>

<details>
<summary><strong>使用 DAS-Eval 评测一篇综述</strong></summary>

在仓库根目录安装 [DAS-Eval](das-eval/README.md)，并在 `.env` 中配置支持视觉输入的评审模型。评测会调用文本 API，可能产生费用。

```bash
python -m pip install ./das-eval
cp -n .env.example .env
```

如需评测主题 `001` 的示例综述，将 `demo_ID` 换成 `das` 输出的运行目录名。

```bash
das-eval tsq-hdq --topic-id 001 --pdf runs/demo_ID/survey.pdf
das-eval mar --topic-id 001 --pdf runs/demo_ID/survey.pdf
```

[BSC 引用评测](das-eval/README.md#bsc-citation-evaluation)还需要综述的 Markdown 文件、参考文献映射、论文元数据及原文。正式投稿前，请核查论点与引用。

</details>

## 引用

如果你的研究使用了 DAS、DAS-Lake 或 DAS-Bench，请引用[论文预印本](https://arxiv.org/abs/2608.18034)。

```bibtex
@article{xu2026deepacademicsurvey,
  title   = {Deep Academic Survey: Stateful Agentic Orchestration over an Evolving Scholarly Metadata Lake},
  author  = {Xu, Zhikai and Xue, Zhucun and Hu, Teng and Wang, Yabiao and Liu, Yong and Zhang, Jiangning},
  journal = {arXiv preprint arXiv:2608.18034},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.18034}
}
```

## 许可与联系方式

代码与文档采用 [Apache License 2.0](LICENSE)。[论文元数据](https://huggingface.co/datasets/ZhikaiXu24/DAS-Lake)适用 Hugging Face 数据集页面列出的许可条款。

### 联系作者

```text
zhikai.xu24@zju.edu.cn
```

```text
186368@zju.edu.cn
```
