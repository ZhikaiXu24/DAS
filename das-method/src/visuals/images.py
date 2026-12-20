"""Render the figure prompts as PNG files using the image generation API."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import re
import sys
import threading
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from das_method.config import GLOBAL_OUTPUT_DIR, GLOBAL_T2I_MAX_WORKERS
from das_method.model_clients import generate_image, get_t2i_api_key, resolve_t2i_size


PRINT_LOCK = threading.Lock()


def log(msg: str) -> None:
    with PRINT_LOCK:
        print(msg, flush=True)


def figure_dir() -> Path:
    return Path(GLOBAL_OUTPUT_DIR) / "figure"


def find_prompt_files(fig_dir: Path) -> list[Path]:
    return sorted(
        p for p in fig_dir.glob("*.md") if p.name.endswith("_prompt.md")
    )


def prompt_to_tex_path(md_path: Path) -> Path:
    stem = md_path.stem
    if stem.endswith("_T2I_prompt"):
        tex_stem = stem[: -len("_T2I_prompt")]
    elif stem.endswith("_prompt"):
        tex_stem = stem[: -len("_prompt")]
    else:
        tex_stem = stem.replace("_T2I", "").replace("T2I", "")
        tex_stem = tex_stem.rstrip("_-")
    return md_path.with_name(f"{tex_stem}.tex")


def extract_output_name_from_tex(tex_path: Path) -> str:
    if not tex_path.exists():
        raise FileNotFoundError(f"Paired tex file not found: {tex_path}")

    text = tex_path.read_text(encoding="utf-8")
    match = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text)
    if not match:
        raise ValueError(f"No \\includegraphics path found in tex file: {tex_path}")

    include_path = match.group(1).strip()
    basename = Path(include_path).name
    if not basename:
        raise ValueError(f"Invalid includegraphics path in tex file: {tex_path}")

    stem = Path(basename).stem
    return f"{stem}.png"


def read_prompt(md_path: Path) -> str:
    prompt = md_path.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"Prompt file is empty: {md_path}")
    return prompt


def process_one(md_path: Path, api_key: str, size: str | None) -> str:
    fig_dir = md_path.parent
    tex_path = prompt_to_tex_path(md_path)
    output_name = extract_output_name_from_tex(tex_path)
    output_path = fig_dir / output_name

    job_name = md_path.name
    resolved_size = resolve_t2i_size(
        prompt_filename=md_path.name,
        output_filename=output_name,
        explicit_size=size,
    )

    if output_path.exists() and output_path.stat().st_size > 0:
        try:
            with Image.open(output_path) as existing:
                existing.verify()
        except (OSError, ValueError, SyntaxError):
            log(f"[{job_name}] Regenerating unreadable image {output_path.name}")
        else:
            log(f"[{job_name}] Reusing {output_path.name}")
            return str(output_path)

    prompt = read_prompt(md_path)

    log(f"[{job_name}] Start processing")
    log(f"[{job_name}] prompt={md_path.name}")
    log(f"[{job_name}] tex={tex_path.name}")
    log(f"[{job_name}] output={output_path.name}")
    log(f"[{job_name}] size={resolved_size}")

    payload = generate_image(prompt, resolved_size, api_key)
    with Image.open(BytesIO(payload)) as image:
        image.load()
        with NamedTemporaryFile(dir=fig_dir, suffix=".png.tmp", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            image.convert("RGB").save(tmp_path, format="PNG")
            tmp_path.replace(output_path)
        finally:
            tmp_path.unlink(missing_ok=True)
    return str(output_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch-generate T2I images under the figure directory")
    parser.add_argument("--size", default=None, help="Override all image aspect ratios; otherwise infer from filenames")
    parser.add_argument("--workers", type=int, default=GLOBAL_T2I_MAX_WORKERS, help="Worker count from config by default")
    args = parser.parse_args()

    api_key = get_t2i_api_key()

    if not api_key:
        log("Error: provide an API key via SURVEY_T2I_API_KEY")
        return 1

    fig_dir = figure_dir()
    if not fig_dir.exists():
        log(f"Error: figure directory does not exist: {fig_dir}")
        return 1

    md_files = find_prompt_files(fig_dir)
    if not md_files:
        log(f"No *_prompt.md files found: {fig_dir}")
        return 0

    log(f"Figure directory: {fig_dir}")
    log(f"Found {len(md_files)} prompt files; workers={args.workers}")
    for p in md_files:
        log(f" - {p.name}")

    success: list[str] = []
    failed: list[tuple[str, str]] = []

    with cf.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_map = {
            executor.submit(process_one, md_path, api_key, args.size): md_path
            for md_path in md_files
        }
        for future in cf.as_completed(future_map):
            md_path = future_map[future]
            try:
                out = future.result()
                success.append(out)
            except Exception as e:
                failed.append((md_path.name, f"{type(e).__name__}: {e}"))
                log(f"[FAILED] {md_path.name} -> {type(e).__name__}: {e}")

    log("\n===== Done =====")
    log(f"Succeeded: {len(success)}")
    for s in success:
        log(f"  OK  {s}")

    log(f"Failed: {len(failed)}")
    for name, err in failed:
        log(f"  ERR {name} -> {err}")

    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
