"""Run each stage in its own Python process and checkpoint successful stages."""

import importlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from das_method.config import GLOBAL_RETRIEVAL_BASENAME, GLOBAL_SURVEY_LENGTH_PROFILE

STAGES = (
    ("stages.build_outline",),
    ("stages.write_sections", "visuals.section_figures"),
    ("visuals.trend",),
    ("stages.bibliography",),
    ("visuals.tables",),
    ("visuals.taxonomy",),
    ("visuals.timeline",),
    ("visuals.images",),
    ("stages.visual_references",),
    ("stages.latex_inputs",),
    ("stages.compile_pdf",),
)


def load_candidates(path: Path) -> dict:
    """Validate a portable, ranked collection before spending any API credits."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("query"), str) or not data["query"].strip():
        raise ValueError("Provide a nonempty query string.")
    papers = data.get("papers")
    if not isinstance(papers, list) or not papers:
        raise ValueError("Provide a nonempty papers array.")
    if data.setdefault("candidate_count", len(papers)) != len(papers):
        raise ValueError("The candidate count does not match the papers array.")
    seen = set()
    for i, row in enumerate(papers, 1):
        try:
            info = row["metadata"]["basic_info"]
            pid = info["arxiv_id"]
            title = info["title"]
        except (KeyError, TypeError):
            raise ValueError(f"Paper {i} needs metadata.basic_info with arxiv_id and title.") from None
        if not isinstance(pid, str) or not re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", pid):
            raise ValueError(f"Invalid arXiv identifier at paper {i}.")
        if pid.split("v")[0] in seen or row.setdefault("arxiv_id", pid) != pid:
            raise ValueError(f"Duplicate or inconsistent identifier at paper {i}.")
        rank = row.setdefault("rank", i)
        if not isinstance(title, str) or not title.strip() or type(rank) is not int or rank != i:
            raise ValueError(f"Check the title and one-based rank of paper {i}.")
        seen.add(pid.split("v")[0])
        if info.get("file_path"):
            if not isinstance(info["file_path"], str):
                raise ValueError(f"Invalid file_path at paper {i}.")
            info["file_path"] = str((path.parent / info["file_path"]).resolve())
    return data


def save_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_candidates(data: dict, destination: Path) -> None:
    """Restore the original index and metadata interface inside this run only."""
    metadata = destination / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    base = destination / GLOBAL_RETRIEVAL_BASENAME
    with base.with_suffix(".jsonl").open("w", encoding="utf-8") as handle:
        for paper in data["papers"]:
            row = paper.copy()
            record = metadata / f"{row['rank']:03d}_{row['arxiv_id']}.json"
            save_json(record, row.pop("metadata"))
            row["source_metadata_file"] = str(record.resolve())
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    save_json(base.with_suffix(".meta.json"), {k: v for k, v in data.items() if k != "papers"})


def require_files(paths) -> None:
    missing = [p.name for p in paths if not p.is_file() or not p.stat().st_size]
    if missing:
        raise RuntimeError("Missing or empty output files: " + ", ".join(missing))


def _run_writer() -> None:
    """Keep the original writer's imports local to its isolated child process."""
    for name in ("config", "model_clients", "tools", "prompt_builder"):
        sys.modules[name] = importlib.import_module(f"das_method.{name}")
    state = runpy.run_module("das_method.stages.write_sections", run_name="__main__")
    failed = [
        node.get("title", "Untitled")
        for job, node in state.get("future_to_node", {}).items() if not job.result()[0]
    ]
    if failed:
        raise RuntimeError("Writing failed for: " + ", ".join(failed))
    drafts = Path(state["GLOBAL_OUTPUT_DIR"])
    sections = [
        drafts / f"{node['section_id']}.tex" for node in state["all_tasks"]
        if not state["get_node_properties"](node)["is_abstract"]
    ]
    if not sections:
        raise RuntimeError("The outline produced no body sections.")
    require_files([drafts / "0_Abstract.tex", drafts / "0_Keywords.tex", *sections])
    for path in sections:
        if re.search(r"(?m)^\s*% Error:", path.read_text(encoding="utf-8")):
            raise RuntimeError(f"Incomplete draft in {path.name}.")


def check_stage(stage: str, run: Path, profile: str) -> None:
    drafts = run / f"drafts_{profile}"
    figure = drafts / "figure"
    if stage == "retrieve":
        base = run / "retrieval" / GLOBAL_RETRIEVAL_BASENAME
        require_files([base.with_suffix(".jsonl"), base.with_suffix(".meta.json")])
    elif stage == "build_outline":
        require_files([run / "drafts" / "outline_config.json"])
    elif stage in ("trend", "taxonomy", "timeline"):
        require_files([figure / f"Figure_{stage}{suffix}" for suffix in (".tex", "_prompt.md")])
    elif stage == "section_figures":
        data = json.loads((run / "drafts" / "outline_config.json").read_text(encoding="utf-8"))
        from das_method.visuals.section_figures import extract_method_section_payloads, extract_section_number
        for item in extract_method_section_payloads(data):
            number = extract_section_number(item["section_title"])
            require_files([figure / f"Figure_{number}{suffix}" for suffix in (".tex", "_T2I_prompt.md")])
    elif stage == "bibliography":
        require_files([drafts / "main.bib"])
    elif stage == "tables":
        tables = list((drafts / "table").glob("Table_*.tex"))
        if not tables:
            raise RuntimeError("No comparison tables were produced. Check the method sections and citations.")
        require_files(tables)
    elif stage == "images":
        from PIL import Image
        from das_method.visuals.images import extract_output_name_from_tex
        for source in figure.glob("Figure_*.tex"):
            path = figure / extract_output_name_from_tex(source)
            require_files([path])
            with Image.open(path) as image:
                image.verify()
    elif stage == "latex_inputs":
        inputs = drafts / "latex_inputs.txt"
        require_files([inputs])
        manifest = inputs.read_text(encoding="utf-8")
        sources = [*drafts.glob("sec_*.tex"), *figure.glob("Figure_*.tex"), *(drafts / "table").glob("Table_*.tex")]
        missing = [p.name for p in sources if p.relative_to(run).as_posix() not in manifest]
        if missing:
            raise RuntimeError("Missing LaTeX inputs: " + ", ".join(missing))
    elif stage == "compile_pdf":
        pdf = run / "survey.pdf"
        require_files([pdf])
        with pdf.open("rb") as handle:
            header = handle.read(5)
            handle.seek(max(0, pdf.stat().st_size - 1024))
            if header != b"%PDF-" or b"%%EOF" not in handle.read():
                raise RuntimeError("The compiler did not produce a complete PDF.")


def read_run(run: Path) -> dict:
    state = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if not isinstance(state, dict) or state["mode"] not in {"demo", "input", "retrieval"} or state["profile"] not in {"short", "medium", "long"}:
        raise ValueError("Invalid run settings.")
    if not isinstance(state["completed"], list) or not isinstance(state["query"], str):
        raise ValueError("Invalid run status.")
    return state


def generate(*, mode, candidates=None, topic=None, resume=None) -> Path:
    if resume:
        run = resume.resolve()
        state = read_run(run)
    else:
        runs = Path.cwd() / "runs"
        runs.mkdir(exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix=mode + "_", dir=runs))
        if candidates:
            prepare_candidates(candidates, run / "retrieval")
            topic = candidates["query"]
        state = dict(mode=mode, query=topic, profile=GLOBAL_SURVEY_LENGTH_PROFILE, completed=[])
        save_json(run / "run.json", state)
    print(f"Run directory: {run}", flush=True)
    for name in ("logs", "retrieval", "drafts", "drafts_" + state["profile"]):
        (run / name).mkdir(exist_ok=True)
    env = dict(os.environ, SURVEY_RUN_DIR=str(run), SURVEY_INPUT_MODE=mode,
               SURVEY_LENGTH_PROFILE=state["profile"], SURVEY_USER_QUERY=state["query"],
               PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    env.setdefault("SURVEY_BIBLIOGRAPHY_OFFLINE", "0" if mode == "retrieval" else "1")

    def execute(module):
        stage = module.split(".")[-1]
        log = run / "logs" / f"{stage}.log"
        cmd = [sys.executable, "-m", "das_method." + module]
        if stage == "write_sections":
            cmd[-1] = "das_method.pipeline"
        elif stage == "retrieve":
            cmd.extend(["--query", state["query"]])
        elif stage == "compile_pdf":
            cmd.extend(["--build-dir", str(run / "build"), "--output-filename", "survey.pdf",
                        "--final-output-dir", str(run)])
        print(f"Running {stage} ...", flush=True)
        with log.open("w", encoding="utf-8") as handle:
            result = subprocess.run(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT)
        try:
            if result.returncode:
                with log.open("rb") as handle:
                    handle.seek(max(0, log.stat().st_size - 4096))
                    errors = re.findall(rb"HTTP (400|401|403|404|422)\b", handle.read())
                if errors:
                    raise RuntimeError(f"HTTP {errors[-1].decode()}. Check the endpoint, key and model.")
                raise RuntimeError(f"Process exited with status {result.returncode}.")
            check_stage(stage, run, state["profile"])
        except (ValueError, OSError, RuntimeError, SyntaxError) as error:
            raise RuntimeError(f"{stage} failed. {error} See {log}") from error

    stages = (("retrieval.retrieve",),) + STAGES if mode == "retrieval" else STAGES
    try:
        for group in stages:
            pending = [m for m in group if m not in state["completed"]]
            if not pending:
                continue
            failures = []
            with ThreadPoolExecutor(max_workers=len(pending)) as pool:
                jobs = {m: pool.submit(execute, m) for m in pending}
                for name, job in jobs.items():
                    try:
                        job.result()
                    except (OSError, RuntimeError) as error:
                        failures.append(str(error))
                    else:
                        state["completed"].append(name)
                        save_json(run / "run.json", state)
            if failures:
                raise RuntimeError("\n".join(failures))
        check_stage("compile_pdf", run, state["profile"])
    except (RuntimeError, OSError, KeyboardInterrupt):
        print(f'Resume with das --resume "{run}"', file=sys.stderr)
        raise
    return run / "survey.pdf"


if __name__ == "__main__":
    _run_writer()
