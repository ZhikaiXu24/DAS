"""Generate the example academic survey or use a new candidate collection."""

import argparse
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import urlsplit

from dotenv import load_dotenv


def check_settings(resources: Path):
    errors = []
    if os.getenv("SURVEY_LLM_PROFILE", "standard").strip().lower() not in {"standard", "qwen", "minimal"}:
        errors.append("SURVEY_LLM_PROFILE must be standard, minimal or qwen.")
    for prefix in ("SURVEY_LLM", "SURVEY_T2I"):
        for field in ("BASE_URL", "MODEL_NAME", "API_KEY"):
            name = f"{prefix}_{field}"
            value = os.getenv(name, "").strip()
            if not value or value.startswith(("YOUR_", "<")):
                errors.append(f"Set {name} in .env or the environment.")
            elif field == "BASE_URL":
                try:
                    url = urlsplit(value)
                    valid = (
                        url.scheme in ("http", "https") and url.hostname and url.username is None
                        and (url.port is None or url.port > 0) and not url.query and not url.fragment
                        and not url.path.rstrip("/").endswith(("/chat/completions", "/images/generations"))
                    )
                except ValueError:
                    valid = False
                if not valid:
                    errors.append(f"Use an API base URL without a request path for {name}.")
    for module in ("openai", "PIL", "json_repair", "tqdm", "requests"):
        if importlib.util.find_spec(module) is None:
            errors.append(f"Missing {module}. Reinstall das-method with its default dependencies.")
    if os.name != "posix":
        errors.append("Use macOS, Linux or a Linux environment such as WSL.")
    for executable in ("latexmk", "pdflatex", "bibtex"):
        command = os.getenv("LATEXMK") if executable == "latexmk" else None
        if not shutil.which(os.path.expanduser(command or executable)):
            errors.append(f"Cannot find {executable}. Install a TeX distribution and check PATH.")
    for name in ("generate_skeleton.txt", "assign_papers.txt"):
        if not (resources / "prompts" / name).is_file():
            errors.append(f"Missing packaged prompt {name}. Reinstall das-method.")
    template = (resources / "anonymous_survey.tex").read_text(encoding="utf-8")
    if shutil.which("kpsewhich"):
        groups = re.findall(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}", template)
        files = [pkg.strip() + ".sty" for group in groups for pkg in group.split(",")]
        for name in [*files, "article.cls", "plainnat.bst"]:
            if subprocess.run(["kpsewhich", name], stdout=subprocess.DEVNULL).returncode:
                errors.append(f"Install the TeX package providing {name}.")
    return errors


def check_retrieval():
    from das_method.retrieval import settings
    errors = []
    modules = ["numpy", "lancedb", "pyarrow", "pandas"]
    if settings.GLOBAL_EMBEDDING_USE_SERVER:
        if not settings.GLOBAL_EMBEDDING_SERVER_URL:
            errors.append("Set SURVEY_EMBEDDING_SERVER_URL for server embeddings.")
    else:
        modules.extend(["torch", "transformers", "accelerate"])
        if not Path(settings.GLOBAL_EMBEDDING_LOCAL_MODEL_PATH).is_dir():
            errors.append("Set SURVEY_EMBEDDING_LOCAL_MODEL_PATH to your embedding model directory.")
    if any(importlib.util.find_spec(name) is None for name in modules):
        errors.append("Install the optional retrieval dependencies with pip install './das-method[retrieval]'.")
    if not Path(settings.GLOBAL_LANCEDB_URI).is_dir():
        errors.append("Set SURVEY_LANCEDB_URI to your LanceDB directory.")
    return errors


def main():
    parser = argparse.ArgumentParser(prog="das", description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check setup and inputs without model requests.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, metavar="FILE", help="Generate from your own ranked papers JSON.")
    source.add_argument("--topic", help="Retrieve a topic from an existing corpus (requires retrieval extras).")
    source.add_argument("--resume", type=Path, metavar="DIR", help="Continue an existing run after a failure.")
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env", override=False, interpolate=False)
    try:
        from das_method import pipeline
        from das_method.config import RESOURCES

        errors = check_settings(RESOURCES)
        candidates = None
        if args.resume:
            state = pipeline.read_run(args.resume)
            mode = state["mode"]
            print(f"Existing run: {state['query']}")
        elif args.topic is not None:
            mode = "retrieval"
            if not args.topic.strip():
                errors.append("Specify a nonempty topic.")
        else:
            mode = "input" if args.input else "demo"
            candidates = pipeline.load_candidates(args.input or RESOURCES / "demo.json")
            print(f"{candidates['query']} ({len(candidates['papers'])} candidates)")
            if not args.input:
                print("Use a long-context text model. The initial outline input is about 398,000 characters.")
        if mode == "retrieval" and (not args.resume or "retrieval.retrieve" not in state["completed"]):
            errors.extend(check_retrieval())
        if errors:
            print("\n".join(errors), file=sys.stderr)
            return 2
        if args.check:
            print("Local checks passed. No model requests were made.")
            return 0
        print("Text and image requests may incur charges.", flush=True)
        pdf = pipeline.generate(mode=mode, candidates=candidates, topic=args.topic, resume=args.resume)
        print(f"Survey PDF: {pdf}")
        return 0
    except (KeyError, ValueError, OSError, TypeError) as exc:
        print(f"Setup error: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
