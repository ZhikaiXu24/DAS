"""Compile an anonymous PDF in a dedicated build directory."""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import shutil
import subprocess
import sys
import threading
import unicodedata
import time
from pathlib import Path
from typing import Any, List, Optional


from das_method.config import (
    GLOBAL_ASSETS_DIR as CONFIG_GLOBAL_ASSETS_DIR,
    GLOBAL_OUTPUT_DIR as CONFIG_GLOBAL_OUTPUT_DIR,
)


ANONYMOUS_TEMPLATE_FILENAME = "anonymous_survey.tex"


def load_anonymous_template_source(assets_dir: Path) -> str:
    template_path = assets_dir / ANONYMOUS_TEMPLATE_FILENAME
    if not template_path.exists():
        fail(f"Anonymous template source not found: {template_path}")
    return template_path.read_text(encoding="utf-8")


def build_generated_template_from_source(source: str) -> str:
    """Validate and return the anonymous template source."""
    required_slots = (
        "@@TITLE@@",
        "@@ABSTRACT_BLOCK@@",
        "@@MAIN_CONTENT_INPUTS@@",
        "@@BIB_STYLE@@",
        "@@BIB_PATH@@",
    )
    for slot in required_slots:
        if source.count(slot) != 1:
            fail(f"Expected template slot exactly once: {slot}")
    return source


def log(message: str) -> None:
    print(message, flush=True)


def write_text_if_changed(path: Path, text: str, encoding: str = "utf-8") -> bool:
    """
    Write text only when content changes.

    This preserves file mtimes when generated LaTeX content is unchanged,
    allowing latexmk to reuse its dependency cache more effectively.
    """
    if path.exists():
        old = path.read_text(encoding=encoding, errors="ignore")
        if old == text:
            return False

    path.write_text(text, encoding=encoding)
    return True


def fail(message: str) -> None:
    raise RuntimeError(message)


def find_latexmk(user_latexmk: Optional[str]) -> str:
    command = user_latexmk or os.environ.get("LATEXMK") or "latexmk"
    path = shutil.which(os.path.expanduser(command))
    if not path:
        fail("Cannot find latexmk. Add it to PATH or set LATEXMK to its executable path.")
    return path


def infer_paths(global_output_dir: Path, cli_assets_dir: Optional[str]) -> tuple[Path, Path, Path]:
    draft_dir = global_output_dir.resolve()

    if not draft_dir.exists():
        fail(f"GLOBAL_OUTPUT_DIR does not exist: {draft_dir}")

    if not (draft_dir / "latex_inputs.txt").exists():
        fail(f"latex_inputs.txt not found in GLOBAL_OUTPUT_DIR: {draft_dir}")

    if not (draft_dir / "main.bib").exists():
        fail(f"main.bib not found in GLOBAL_OUTPUT_DIR: {draft_dir}")

    compile_root = draft_dir.parent
    assets_dir = Path(cli_assets_dir or CONFIG_GLOBAL_ASSETS_DIR).expanduser().resolve()

    if not assets_dir.exists():
        fail(f"assets directory not found: {assets_dir}")

    return draft_dir, compile_root, assets_dir


def resolve_output_filename(cli_output_filename: Optional[str]) -> str:
    filename = (cli_output_filename or "survey.pdf").strip()
    if os.path.basename(filename) != filename:
        fail(f"Output filename must not contain directories: {filename}")

    if not filename.lower().endswith(".pdf"):
        filename = f"{filename}.pdf"

    return filename


def make_output_stem(output_filename: str) -> str:
    return Path(output_filename).stem


def rel_path(from_dir: Path, to_path: Path) -> str:
    return os.path.relpath(to_path.resolve(), from_dir.resolve()).replace(os.sep, "/")


def extract_title_and_inputs(latex_inputs_path: Path) -> tuple[Optional[str], List[str]]:
    text = latex_inputs_path.read_text(encoding="utf-8", errors="ignore")

    title = None
    title_match = re.search(r"\\title\s*\{(.+?)\}", text, flags=re.DOTALL)
    if title_match:
        title = " ".join(title_match.group(1).split())

    input_pattern = re.compile(r"\\input\s*\{([^}]+)\}")
    inputs = []
    for item in input_pattern.findall(text):
        item = item.strip().replace("\\", "/")
        if item:
            inputs.append(item)

    return title, inputs


def is_abstract_input(path_str: str) -> bool:
    return Path(path_str).name == "0_Abstract.tex"


def is_keywords_input(path_str: str) -> bool:
    return Path(path_str).name == "0_Keywords.tex"


def latex_input(path_str: str) -> str:
    return f"\\input{{{path_str}}}"


def remove_bib_suffix(path_str: str) -> str:
    return path_str[:-4] if path_str.endswith(".bib") else path_str


def validate_inputs(raw_inputs: List[str], compile_root: Path) -> None:
    missing = []
    for item in raw_inputs:
        p = compile_root / item
        if not p.exists():
            missing.append(item)

    if missing:
        log("[WARN] Some \\input files do not exist relative to compile root:")
        for item in missing[:30]:
            log(f"  - {item}")
        if len(missing) > 30:
            log(f"  ... and {len(missing) - 30} more")

GRAPHICS_EXTS = ["", ".png", ".pdf", ".jpg", ".jpeg", ".JPG", ".PNG", ".PDF"]

def rewrite_stale_draft_prefixes(text: str, current_draft_name: str) -> tuple[str, int]:
    """
    Rewrite stale paths like:
      drafts_0502_air_ground_uav_gmc/figure/Figure_trend.png
    to:
      drafts_topic_slug/figure/Figure_trend.png
    """
    pattern = re.compile(r"drafts_[A-Za-z0-9_.-]+(?=/)")
    new_text, count = pattern.subn(current_draft_name, text)
    return new_text, count


PDFLATEX_UNSAFE_UNICODE_REPLACEMENTS = {
    '\u00A0': ' ',
    '\u00B0': ' degrees ',
    '\u00AB': '"',
    '\u00BB': '"',
    '\u2010': '-',
    '\u2011': '-',
    '\u2012': '-',
    '\u2013': '-',
    '\u2014': '--',
    '\u2018': "'",
    '\u2019': "'",
    '\u201A': ',',
    '\u201C': '"',
    '\u201D': '"',
    '\u201E': '"',
    '\u2022': '*',
    '\u2026': '...',
    '\u2032': "'",
    '\u2033': '"',
    '\u211D': 'R',
    '\u2206': 'delta',
    '\u2212': '-',
    '\u2264': ' less than or equal to ',
    '\u2265': ' greater than or equal to ',
    '\u2192': ' to ',
    '\u22C6': '*',
    '\u2606': '*',
    '\u2731': '*',
    '\u2A09': ' times ',
    '\uFF0C': ',',
    '\uFF0D': '-',
    '\uFF09': ')',
    '\uFFFD': '',
    '\u041C': 'M',
}


def normalize_pdflatex_unicode(text: str) -> tuple[str, int]:
    """Make a local compilation copy ASCII-safe for pdfLaTeX."""
    replacement_count = 0
    for source, replacement in PDFLATEX_UNSAFE_UNICODE_REPLACEMENTS.items():
        count = text.count(source)
        if count:
            text = text.replace(source, replacement)
            replacement_count += count

    normalized = unicodedata.normalize('NFKD', text)
    ascii_text = normalized.encode('ascii', 'ignore').decode('ascii')
    replacement_count += sum(1 for char in normalized if not char.isascii())
    return ascii_text, replacement_count


def repair_known_generated_latex(text: str) -> tuple[str, int]:
    """Repair narrow, known invalid fragments in generated local TeX copies."""
    total = 0

    text, count = re.subn(
        r'\\documentclass(?:\[[^\]]*\])?\{[^}]*\}.*?\\end\{document\}',
        '',
        text,
        flags=re.DOTALL,
    )
    total += count

    for source, replacement in (
        (r'\n', 'n'),
        (r'\margin', 'margin'),
        (r'\Tau', 'T'),
        ('\\' + '\u00B0', r'$^\circ$'),
        (r'{\deg}', r'$^\circ$'),
    ):
        count = text.count(source)
        if count:
            text = text.replace(source, replacement)
            total += count

    text, count = re.subn(
        r'(\\sum_\{(?:[^{}]|\{[^{}]*\})+\})\s*\\\\\s*&\s*\\quad\s*(?=\\exp\()',
        r'\1 ',
        text,
    )
    total += count
    return text, total


def protect_table_row_leading_brackets(text: str) -> tuple[str, int]:
    """Protect tables whose next row begins with an opening bracket."""
    return re.subn(
        r'(\\\\\s*\n\s*)(?=\[)',
        r'\1\\relax ',
        text,
    )


def sanitize_pdflatex_text(text: str) -> tuple[str, int, int]:
    text, latex_count = repair_known_generated_latex(text)
    text, unicode_count = normalize_pdflatex_unicode(text)
    return text, unicode_count, latex_count


def create_patched_tex_inputs(
    raw_inputs: list[str],
    compile_root: Path,
    draft_dir: Path,
    build_dir: Path,
) -> list[str]:
    """Create patched build-only TeX copies; source drafts remain unchanged."""
    patched_root = build_dir / 'patched_tex'
    current_draft_name = draft_dir.name

    patched_inputs: list[str] = []
    report_lines: list[str] = []
    total_path_replacements = 0
    total_unicode_replacements = 0
    total_latex_repairs = 0
    total_table_repairs = 0

    for raw in raw_inputs:
        raw = raw.strip().replace('\\', '/')
        src = compile_root / raw

        if not src.exists():
            patched_inputs.append(raw)
            report_lines.append(f'[MISSING INPUT] {raw}')
            continue

        if src.suffix.lower() != '.tex':
            patched_inputs.append(raw)
            continue

        try:
            src_rel = src.resolve().relative_to(compile_root.resolve())
        except ValueError:
            patched_inputs.append(raw)
            report_lines.append(f'[OUTSIDE COMPILE ROOT] {src}')
            continue

        dst = patched_root / src_rel
        dst.parent.mkdir(parents=True, exist_ok=True)

        original = src.read_text(encoding='utf-8', errors='ignore')
        patched, path_count = rewrite_stale_draft_prefixes(
            original,
            current_draft_name,
        )
        patched, unicode_count, latex_count = sanitize_pdflatex_text(patched)
        table_count = 0
        if src.name.startswith('Table_'):
            patched, table_count = protect_table_row_leading_brackets(patched)

        total_path_replacements += path_count
        total_unicode_replacements += unicode_count
        total_latex_repairs += latex_count
        total_table_repairs += table_count
        write_text_if_changed(dst, patched, encoding='utf-8')

        patched_rel = rel_path(compile_root, dst)
        patched_inputs.append(patched_rel)
        patch_count = path_count + unicode_count + latex_count + table_count
        if patch_count > 0:
            report_lines.append(
                f'[PATCHED {patch_count}] {raw} -> {patched_rel} '
                f'(paths={path_count}, unicode={unicode_count}, '
                f'latex={latex_count}, table={table_count})'
            )
        else:
            report_lines.append(f'[COPIED] {raw} -> {patched_rel}')

    report_path = build_dir / 'path_patch_report.txt'
    report_path.write_text('\n'.join(report_lines) + '\n', encoding='utf-8')

    log(f'[INFO] Patched tex inputs written under: {patched_root}')
    log(f'[INFO] Path replacements: {total_path_replacements}')
    log(f'[INFO] Unicode replacements: {total_unicode_replacements}')
    log(f'[INFO] Generated-LaTeX repairs: {total_latex_repairs}')
    log(f'[INFO] Table leading-bracket repairs: {total_table_repairs}')
    log(f'[INFO] Patch report: {report_path}')
    return patched_inputs


def create_patched_bib_input(
    draft_dir: Path,
    compile_root: Path,
    build_dir: Path,
) -> str:
    """Create an ASCII-safe local bibliography copy without editing main.bib."""
    source_bib = draft_dir / 'main.bib'
    patched_bib_root = (
        build_dir if _path_is_within(build_dir, compile_root) else compile_root
    )
    patched_bib = patched_bib_root / 'patched_bib' / 'main.bib'
    patched_bib.parent.mkdir(parents=True, exist_ok=True)

    original = source_bib.read_text(encoding='utf-8', errors='ignore')
    sanitized, unicode_count, latex_count = sanitize_pdflatex_text(original)
    write_text_if_changed(patched_bib, sanitized, encoding='utf-8')
    log(
        f'[INFO] Patched bibliography: {patched_bib} '
        f'(unicode={unicode_count}, latex={latex_count})'
    )
    return rel_path(compile_root, patched_bib)


def is_dynamic_graphics_path(path_str: str) -> bool:
    """
    If the graphics path contains TeX macros, do not try to validate it statically.
    """
    return "\\" in path_str or "{" in path_str or "}" in path_str


def candidate_graphics_paths(
    graphics_ref: str,
    tex_file: Path,
    compile_root: Path,
    draft_dir: Path,
) -> list[Path]:
    """
    Build candidate paths for a graphics reference.

    LaTeX normally resolves graphics paths relative to the main compile directory.
    But for robustness, we also check the original draft figure/table dirs.
    """
    ref = graphics_ref.strip().replace("\\", "/")
    ref_path = Path(ref)

    if ref_path.is_absolute():
        base_candidates = [ref_path]
    else:
        base_candidates = [
            compile_root / ref,
            draft_dir / ref,
            tex_file.parent / ref,
        ]

        # Common case: \includegraphics{Figure_trend.png}
        # while the actual image is under draft_dir/figure/Figure_trend.png.
        if "/" not in ref:
            base_candidates.extend([
                draft_dir / "figure" / ref,
                draft_dir / "figures" / ref,
                draft_dir / "table" / ref,
            ])

    expanded: list[Path] = []

    for p in base_candidates:
        if p.suffix:
            expanded.append(p)
        else:
            for ext in GRAPHICS_EXTS:
                if ext:
                    expanded.append(Path(str(p) + ext))
                else:
                    expanded.append(p)

    return expanded


def graphics_exists(
    graphics_ref: str,
    tex_file: Path,
    compile_root: Path,
    draft_dir: Path,
) -> bool:
    if is_dynamic_graphics_path(graphics_ref):
        return True

    for p in candidate_graphics_paths(
        graphics_ref=graphics_ref,
        tex_file=tex_file,
        compile_root=compile_root,
        draft_dir=draft_dir,
    ):
        if p.exists():
            return True

    return False


def find_missing_graphics_in_tex(
    tex_file: Path,
    compile_root: Path,
    draft_dir: Path,
) -> list[str]:
    """
    Return missing graphics paths used by \\includegraphics or \\safeincludegraphics.
    """
    if not tex_file.exists() or tex_file.suffix.lower() != ".tex":
        return []

    text = tex_file.read_text(encoding="utf-8", errors="ignore")

    pattern = re.compile(
        r"\\(?:includegraphics|safeincludegraphics)"
        r"(?:\s*\[[^\]]*\])?"
        r"\s*\{([^}]+)\}",
        flags=re.MULTILINE,
    )

    missing: list[str] = []

    for raw_ref in pattern.findall(text):
        ref = raw_ref.strip()
        if not ref:
            continue

        if not graphics_exists(
            graphics_ref=ref,
            tex_file=tex_file,
            compile_root=compile_root,
            draft_dir=draft_dir,
        ):
            missing.append(ref)

    return missing


def is_figure_tex_input(input_rel: str) -> bool:
    """
    Decide whether this input is a standalone figure file.
    We skip only standalone figure tex files when their images are missing.
    """
    p = Path(input_rel)
    parts = {x.lower() for x in p.parts}
    name = p.name.lower()

    return (
        "figure" in parts
        or "figures" in parts
        or name.startswith("figure_")
        or name.startswith("fig_")
    )


def neutralize_missing_graphics_in_tex(tex_file: Path, missing_refs: list[str]) -> int:
    """
    For non-figure tex files, replace missing \\includegraphics commands with
    a small placeholder, so compilation can continue.

    This avoids dropping an entire section just because one image is missing.
    """
    if not missing_refs:
        return 0

    text = tex_file.read_text(encoding="utf-8", errors="ignore")
    total = 0

    for ref in missing_refs:
        escaped_ref = re.escape(ref)

        pattern = re.compile(
            r"\\(?:includegraphics|safeincludegraphics)"
            r"(?:\s*\[[^\]]*\])?"
            r"\s*\{\s*" + escaped_ref + r"\s*\}",
            flags=re.MULTILINE,
        )

        replacement = (
            r"\fbox{\parbox{0.9\linewidth}{\centering "
            r"Missing figure: \texttt{\detokenize{" + ref + r"}}}}"
        )

        text, n = pattern.subn(replacement, text)
        total += n

    if total > 0:
        tex_file.write_text(text, encoding="utf-8")

    return total


def filter_inputs_with_missing_graphics(
    patched_inputs: list[str],
    compile_root: Path,
    draft_dir: Path,
    build_dir: Path,
    skip_missing_figure_tex: bool = True,
) -> list[str]:
    """
    If a standalone Figure_x.tex contains missing PNG/PDF/JPG files,
    skip that Figure_x.tex from the generated main tex.

    For non-figure tex files, keep the tex file but replace missing graphics
    with a placeholder.
    """
    kept_inputs: list[str] = []
    report_lines: list[str] = []

    skipped_count = 0
    neutralized_count = 0

    for input_rel in patched_inputs:
        tex_file = compile_root / input_rel

        if not tex_file.exists() or tex_file.suffix.lower() != ".tex":
            kept_inputs.append(input_rel)
            continue

        missing = find_missing_graphics_in_tex(
            tex_file=tex_file,
            compile_root=compile_root,
            draft_dir=draft_dir,
        )

        if not missing:
            kept_inputs.append(input_rel)
            continue

        if skip_missing_figure_tex and is_figure_tex_input(input_rel):
            skipped_count += 1
            report_lines.append(f"[SKIP FIGURE TEX] {input_rel}")
            for m in missing:
                report_lines.append(f"    missing: {m}")
            continue

        # For non-figure tex files, do not drop the whole section.
        n = neutralize_missing_graphics_in_tex(tex_file, missing)
        neutralized_count += n
        kept_inputs.append(input_rel)

        report_lines.append(f"[PATCH INCLUDEGRAPHICS] {input_rel}")
        for m in missing:
            report_lines.append(f"    missing: {m}")
        report_lines.append(f"    patched commands: {n}")

    report_path = build_dir / "missing_graphics_policy_report.txt"

    if report_lines:
        report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    else:
        report_path.write_text("No missing graphics detected.\n", encoding="utf-8")

    log(f"[INFO] Missing graphics policy report: {report_path}")
    log(f"[INFO] Skipped figure tex files: {skipped_count}")
    log(f"[INFO] Neutralized missing includegraphics commands: {neutralized_count}")

    return kept_inputs

def build_abstract_block(abstract_input: Optional[str], keywords_input: Optional[str]) -> str:
    parts = []

    if abstract_input:
        parts.append(latex_input(abstract_input))
    else:
        parts.append("% [WARN] 0_Abstract.tex not found in latex_inputs.txt.")

    if keywords_input:
        parts.append("")
        parts.append(r"\vspace{0pt}")
        parts.append(
            r"\noindent \textbf{Keywords:} " + latex_input(keywords_input)
        )
    else:
        parts.append("")
        parts.append("% [WARN] 0_Keywords.tex not found in latex_inputs.txt.")

    return "\n".join(parts)


def choose_bib_style(assets_dir: Path, cli_bib_style: Optional[str]) -> str:
    if cli_bib_style:
        return cli_bib_style
    return "plainnat"


def check_assets(assets_dir: Path) -> None:
    template_path = assets_dir / ANONYMOUS_TEMPLATE_FILENAME
    if not template_path.exists():
        fail(f"Anonymous LaTeX template not found: {template_path}")

    log(f"[INFO] Anonymous template: {template_path}")

def _path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def stage_local_compile_workspace(
    source_compile_root: Path,
    source_draft_dir: Path,
    source_assets_dir: Path,
    build_dir: Path,
) -> tuple[Path, Path, Path]:
    """Mirror compilation inputs into an isolated build workspace."""
    stage_start = time.monotonic()
    local_compile_root = build_dir / "local_workspace"
    local_draft_dir = local_compile_root / source_draft_dir.name
    local_assets_dir = local_compile_root / "assets"

    local_compile_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        source_draft_dir,
        local_draft_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("build_*", ".compile.lock"),
    )
    shutil.copytree(
        source_assets_dir,
        local_assets_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(".compile.lock"),
    )

    elapsed = time.monotonic() - stage_start
    log(
        "[INFO] Staged node-local LaTeX workspace: "
        f"{local_compile_root} (elapsed={_format_seconds(elapsed)})"
    )
    log("[INFO] LaTeX CWD and TEXINPUTS will contain node-local paths only.")

    return local_compile_root, local_draft_dir, local_assets_dir


def generate_main_tex(
    draft_dir: Path,
    compile_root: Path,
    assets_dir: Path,
    build_dir: Path,
    output_stem: str,
    title_override: Optional[str],
    bib_style: str,
) -> Path:
    latex_inputs_path = draft_dir / "latex_inputs.txt"
    title_from_file, raw_inputs = extract_title_and_inputs(latex_inputs_path)

    if not raw_inputs:
        fail(f"No \\input{{...}} entries found in {latex_inputs_path}")

    validate_inputs(raw_inputs, compile_root)

    patched_inputs = create_patched_tex_inputs(
        raw_inputs=raw_inputs,
        compile_root=compile_root,
        draft_dir=draft_dir,
        build_dir=build_dir,
    )

    safe_inputs = filter_inputs_with_missing_graphics(
        patched_inputs=patched_inputs,
        compile_root=compile_root,
        draft_dir=draft_dir,
        build_dir=build_dir,
        skip_missing_figure_tex=True,
    )

    abstract_input = next((x for x in safe_inputs if is_abstract_input(x)), None)
    keywords_input = next((x for x in safe_inputs if is_keywords_input(x)), None)

    body_inputs = [
        x for x in safe_inputs
        if not is_abstract_input(x) and not is_keywords_input(x)
    ]

    title = (
        title_override
        or title_from_file
        or "Anonymous Survey"
    )

    title, title_unicode_count, title_latex_count = sanitize_pdflatex_text(title)
    if title_unicode_count or title_latex_count:
        log(
            '[INFO] Sanitized generated title: '
            f'unicode={title_unicode_count}, latex={title_latex_count}'
        )

    bib_rel = create_patched_bib_input(
        draft_dir=draft_dir,
        compile_root=compile_root,
        build_dir=build_dir,
    )
    bib_path_without_suffix = remove_bib_suffix(bib_rel)

    assets_rel = rel_path(compile_root, assets_dir)

    main_content = "\n".join(latex_input(x) for x in body_inputs)
    abstract_block = build_abstract_block(abstract_input, keywords_input)

    main_tex = build_generated_template_from_source(
        load_anonymous_template_source(assets_dir)
    )
    main_tex = main_tex.replace("@@TITLE@@", title)
    main_tex = main_tex.replace("@@ABSTRACT_BLOCK@@", abstract_block)
    main_tex = main_tex.replace("@@MAIN_CONTENT_INPUTS@@", main_content)
    main_tex = main_tex.replace("@@BIB_PATH@@", bib_path_without_suffix)
    main_tex = main_tex.replace("@@BIB_STYLE@@", bib_style)
    main_tex = main_tex.replace("@@ASSETS_REL@@", assets_rel)

    main_tex_path = build_dir / f"auto_{output_stem}.tex"
    write_text_if_changed(main_tex_path, main_tex, encoding="utf-8")

    log(f"[INFO] Generated main tex: {main_tex_path}")
    log(f"[INFO] Title:              {title}")
    log(f"[INFO] Abstract input:     {abstract_input}")
    log(f"[INFO] Keywords input:     {keywords_input}")
    log(f"[INFO] Body input count:   {len(body_inputs)}")
    log(f"[INFO] Bib file:           {bib_rel}")
    log(f"[INFO] Bib style:          {bib_style}")
    log(f"[INFO] Assets rel path:    {assets_rel}")

    return main_tex_path

def build_latex_env(
    compile_root: Path,
    build_dir: Path,
    assets_dir: Path,
    draft_dir: Path,
    latexmk: str,
) -> dict[str, str]:
    env = os.environ.copy()

    latexmk_bin_dir = Path(latexmk).expanduser().parent
    if latexmk_bin_dir.exists():
        env["PATH"] = f"{latexmk_bin_dir}:{env.get('PATH', '')}"

    # Preserve the runtime's normal TeX cache while adding project inputs.
    texinputs_extra = (
        f"{build_dir.resolve()}:"
        f"{assets_dir.resolve()}:"
        f"{draft_dir.resolve()}:"
        f"{compile_root.resolve()}:"
    )
    bibinputs_extra = (
        f"{draft_dir.resolve()}:"
        f"{assets_dir.resolve()}:"
        f"{build_dir.resolve()}:"
        f"{compile_root.resolve()}:"
    )
    bstinputs_extra = (
        f"{assets_dir.resolve()}:"
        f"{build_dir.resolve()}:"
        f"{draft_dir.resolve()}:"
        f"{compile_root.resolve()}:"
    )

    env["TEXINPUTS"] = texinputs_extra + env.get("TEXINPUTS", "")
    env["BIBINPUTS"] = bibinputs_extra + env.get("BIBINPUTS", "")
    env["BSTINPUTS"] = bstinputs_extra + env.get("BSTINPUTS", "")

    return env

def clean_latexmk_artifacts(build_dir: Path, output_stem: str) -> None:
    """
    Clean stale LaTeX auxiliary files before compilation.

    Important:
    Do NOT delete auto_xxx.tex, because it is generated before compilation.
    """
    auto_stem = f"auto_{output_stem}"

    removable_suffixes = {
        ".aux",
        ".bbl",
        ".blg",
        ".brf",
        ".fdb_latexmk",
        ".fls",
        ".log",
        ".out",
        ".xdv",
        ".pdf",
        ".toc",
        ".lof",
        ".lot",
    }

    for p in build_dir.glob(f"{auto_stem}.*"):
        if not p.is_file():
            continue

        if p.name == f"{auto_stem}.tex":
            continue

        if p.name.endswith(".synctex.gz"):
            p.unlink()
            continue

        if p.suffix in removable_suffixes:
            p.unlink()

class CompilationStageError(RuntimeError):
    """A named compilation stage failed or exceeded its timeout."""


def _format_seconds(seconds: float) -> str:
    return f"{seconds:.2f}s"


def _write_compile_log_line(log_handle, message: str) -> None:
    print(message, flush=True)
    log_handle.write(message + "\n")
    log_handle.flush()


def _write_timing_summary(log_handle, timings: list[tuple[str, float, str]]) -> None:
    _write_compile_log_line(log_handle, "")
    _write_compile_log_line(log_handle, "========== Stage timing summary ==========")
    for stage_name, elapsed, status in timings:
        _write_compile_log_line(
            log_handle,
            f"[TIMING] {stage_name}: {_format_seconds(elapsed)} [{status}]",
        )
    _write_compile_log_line(log_handle, "==========================================")


def _run_logged_stage(
    stage_name: str,
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_seconds: float,
    log_handle,
    timings: list[tuple[str, float, str]],
) -> None:
    """
    Run one compiler stage while teeing output to both the terminal and log.

    A reader thread prevents stdout buffering from hiding progress. The main
    thread waits with a timeout so subprocess.TimeoutExpired identifies the
    exact stage that stalled.
    """
    stage_start = time.monotonic()
    _write_compile_log_line(log_handle, "")
    _write_compile_log_line(log_handle, f"[STAGE START] {stage_name}")
    _write_compile_log_line(log_handle, f"[COMMAND] {' '.join(cmd)}")
    _write_compile_log_line(log_handle, f"[CWD] {cwd}")

    process = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )

    assert process.stdout is not None

    def tee_output() -> None:
        for line in iter(process.stdout.readline, ""):
            print(line, end="", flush=True)
            log_handle.write(line)
            log_handle.flush()
        process.stdout.close()

    reader = threading.Thread(
        target=tee_output,
        name=f"compile-log-{stage_name}",
        daemon=True,
    )
    reader.start()

    try:
        returncode = process.wait(timeout=max(1.0, timeout_seconds))
    except subprocess.TimeoutExpired as exc:
        process.kill()
        process.wait()
        reader.join(timeout=5)
        elapsed = time.monotonic() - stage_start
        timings.append((stage_name, elapsed, "TIMEOUT"))
        _write_compile_log_line(
            log_handle,
            (
                f"[TIMEOUT] Compilation stopped during '{stage_name}' after "
                f"{_format_seconds(elapsed)}. Existing XDV files are preserved; "
                "no final PDF is marked as successful."
            ),
        )
        raise CompilationStageError(
            f"Compilation timed out during '{stage_name}' after {_format_seconds(elapsed)}."
        ) from exc

    reader.join(timeout=5)
    elapsed = time.monotonic() - stage_start

    if returncode != 0:
        timings.append((stage_name, elapsed, f"FAILED rc={returncode}"))
        _write_compile_log_line(
            log_handle,
            f"[STAGE FAILED] {stage_name}: rc={returncode}, elapsed={_format_seconds(elapsed)}",
        )
        raise CompilationStageError(
            f"Compilation failed during '{stage_name}' with return code {returncode}."
        )

    timings.append((stage_name, elapsed, "OK"))
    _write_compile_log_line(
        log_handle,
        f"[STAGE DONE] {stage_name}: elapsed={_format_seconds(elapsed)}",
    )


def compile_pdf(
    latexmk: str,
    compile_root: Path,
    draft_dir: Path,
    build_dir: Path,
    assets_dir: Path,
    main_tex_path: Path,
    final_output_dir: Path,
    output_filename: str,
    output_stem: str,
    timeout: int,
    shell_escape: bool,
    force_clean: bool,
    clean_after_success: bool,
    engine: str,
) -> Path:
    if force_clean:
        clean_latexmk_artifacts(build_dir, output_stem)

    env = build_latex_env(
        compile_root=compile_root,
        build_dir=build_dir,
        assets_dir=assets_dir,
        draft_dir=draft_dir,
        latexmk=latexmk,
    )

    main_tex_rel = rel_path(compile_root, main_tex_path)
    outdir_rel = rel_path(compile_root, build_dir)
    raw_pdf = build_dir / main_tex_path.with_suffix(".pdf").name
    final_pdf = final_output_dir / output_filename
    stdout_log = build_dir / "compile_stdout.log"
    timings: list[tuple[str, float, str]] = []

    if engine == "xelatex":
        engine_flag = "-xelatex"
        engine_label = "XeLaTeX"
    elif engine == "pdflatex":
        engine_flag = "-pdf"
        engine_label = "pdfLaTeX"
    else:
        fail(f"Unsupported LaTeX engine: {engine}")

    cmd = [
        latexmk,
        engine_flag,
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-file-line-error",
        f"-outdir={outdir_rel}",
    ]
    if shell_escape:
        cmd.append("-shell-escape")
    cmd.append(main_tex_rel)

    with stdout_log.open("w", encoding="utf-8", buffering=1) as log_handle:
        _write_compile_log_line(
            log_handle,
            f"[INFO] Total compilation timeout: {timeout}s",
        )
        _write_compile_log_line(
            log_handle,
            (
                f"[INFO] latexmk controls {engine_label}, BibTeX, reference "
                "convergence, and final PDF generation."
            ),
        )
        _write_compile_log_line(
            log_handle,
            f"[INFO] Final PDF is copied only after latexmk succeeds: {final_pdf}",
        )

        try:
            _run_logged_stage(
                stage_name=f"Latexmk {engine_label} build",
                cmd=cmd,
                cwd=compile_root,
                env=env,
                timeout_seconds=float(timeout),
                log_handle=log_handle,
                timings=timings,
            )

            if not raw_pdf.exists():
                fail(f"latexmk finished, but PDF was not found: {raw_pdf}")

            copy_start = time.monotonic()
            _write_compile_log_line(log_handle, "")
            _write_compile_log_line(log_handle, "[STAGE START] Copy final PDF")
            shutil.copy2(raw_pdf, final_pdf)
            copy_elapsed = time.monotonic() - copy_start
            timings.append(("Copy final PDF", copy_elapsed, "OK"))
            _write_compile_log_line(
                log_handle,
                f"[STAGE DONE] Copy final PDF: elapsed={_format_seconds(copy_elapsed)}",
            )
        except Exception:
            _write_timing_summary(log_handle, timings)
            raise

        _write_timing_summary(log_handle, timings)

    if clean_after_success:
        cleanup_after_success(
            build_dir=build_dir,
            output_stem=output_stem,
            keep_compile_log=True,
        )
        log(f"[INFO] Build dir cleaned: {build_dir}")
    else:
        log(f"[INFO] Build dir kept for latexmk incremental compilation: {build_dir}")

    log(f"[INFO] Final PDF: {final_pdf}")
    return final_pdf

def cleanup_after_success(build_dir: Path, output_stem: str, keep_compile_log: bool = True) -> None:
    """
    Remove unnecessary LaTeX intermediate files after successful compilation.

    Keep:
      - auto_xxx.tex: generated main tex for reproducibility
      - compile_stdout.log: optional, useful for debugging

    Remove:
      - aux, bbl, blg, brf, fdb_latexmk, fls, log, out, xdv, pdf, etc.
    """
    auto_stem = f"auto_{output_stem}"

    keep_names = {f"{auto_stem}.tex"}

    if keep_compile_log:
        keep_names.add("compile_stdout.log")

    removable_suffixes = {
        ".aux",
        ".bbl",
        ".blg",
        ".brf",
        ".fdb_latexmk",
        ".fls",
        ".log",
        ".out",
        ".xdv",
        ".pdf",
        ".toc",
        ".lof",
        ".lot",
        ".synctex.gz",
    }

    for p in build_dir.iterdir():
        if not p.is_file():
            continue

        if p.name in keep_names:
            continue

        if p.name.startswith(auto_stem):
            p.unlink()
            continue

        if p.suffix in removable_suffixes:
            p.unlink()
            continue

        if p.name.endswith(".synctex.gz"):
            p.unlink()
            continue

def main() -> int:
    parser = argparse.ArgumentParser(description="Compile DAS LaTeX output into PDF.")

    parser.add_argument(
        "--global-output-dir",
        type=str,
        default=None,
        help="Override GLOBAL_OUTPUT_DIR. Should point to the concrete drafts_xxx directory.",
    )
    parser.add_argument(
        "--assets-dir",
        type=str,
        default=None,
        help="Override the installed template directory.",
    )
    parser.add_argument(
        "--latexmk",
        type=str,
        default=None,
        help="Optional absolute path to latexmk.",
    )
    parser.add_argument(
        "--output-filename",
        type=str,
        default=None,
        help="Set the final PDF filename (default survey.pdf).",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Override title parsed from latex_inputs.txt.",
    )
    parser.add_argument(
        "--bib-style",
        type=str,
        default=None,
        help="Bibliography style. Default: plainnat.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Total LaTeX compilation timeout in seconds. Default: 3600.",
    )
    parser.add_argument(
        "--shell-escape",
        action="store_true",
        help="Enable shell escape only if needed.",
    )
    parser.add_argument(
        "--force-clean",
        action="store_true",
        help="Delete LaTeX auxiliary files before compilation. Disabled by default to preserve latexmk cache.",
    )
    parser.add_argument(
        "--clean-after-success",
        action="store_true",
        help="Delete LaTeX auxiliary files after successful compilation. Disabled by default to preserve latexmk cache.",
    )
    parser.add_argument(
        "--engine",
        choices=["xelatex", "pdflatex"],
        default="pdflatex",
        help="LaTeX engine. Default: pdflatex.",
    )
    parser.add_argument(
        "--build-dir",
        type=str,
        default=None,
        help=(
            "Optional exact build directory. When omitted, use "
            "drafts_xxx/build_<output_stem>_<engine> beside the manuscript."
        ),
    )
    parser.add_argument(
        "--final-output-dir",
        type=str,
        default=None,
        help=(
            "Optional directory for the successful final PDF. "
            "This lets inputs/builds stay on node-local storage while the final PDF "
            "is copied back to the persistent run directory."
        ),
    )

    args = parser.parse_args()

    global_output_dir = Path(args.global_output_dir or CONFIG_GLOBAL_OUTPUT_DIR).expanduser()
    draft_dir, compile_root, assets_dir = infer_paths(global_output_dir, args.assets_dir)
    latexmk = find_latexmk(args.latexmk)
    output_filename = resolve_output_filename(args.output_filename)
    output_stem = make_output_stem(output_filename)
    bib_style = choose_bib_style(assets_dir, args.bib_style)

    if args.build_dir:
        build_dir = Path(args.build_dir).expanduser().resolve()
    else:
        local_build_root = os.getenv("SURVEY_PDF_LOCAL_BUILD_ROOT", "").strip()
        if local_build_root:
            build_dir = (
                Path(local_build_root).expanduser().resolve()
                / compile_root.name
                / f"build_{output_stem}_{args.engine}"
            )
        else:
            build_dir = draft_dir / f"build_{output_stem}_{args.engine}"

    build_dir.mkdir(parents=True, exist_ok=True)

    if args.final_output_dir:
        final_output_dir = Path(args.final_output_dir).expanduser().resolve()
    else:
        final_output_dir = draft_dir
    if not final_output_dir.exists():
        fail(f"Final output directory does not exist: {final_output_dir}")

    log(f"[INFO] GLOBAL_OUTPUT_DIR: {global_output_dir}")
    log(f"[INFO] Draft dir:         {draft_dir}")
    log(f"[INFO] Compile root:      {compile_root}")
    log(f"[INFO] Assets dir:        {assets_dir}")
    log(f"[INFO] Build dir:         {build_dir}")
    log("[INFO] TEXMFVAR/TEXMFCACHE: inherited from the runtime environment")
    log(f"[INFO] Final output dir:  {final_output_dir}")
    log(f"[INFO] Output filename:   {output_filename}")
    log(f"[INFO] Output stem:       {output_stem}")
    log(f"[INFO] latexmk:           {latexmk}")

    lock_path = build_dir / ".compile.lock"
    lock_handle = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock_handle.seek(0)
            holder = lock_handle.read().strip() or "unknown process"
            fail(
                f"Another compilation already holds {lock_path}. "
                f"Lock owner: {holder}"
            )

        lock_handle.seek(0)
        lock_handle.truncate()
        lock_handle.write(
            f"pid={os.getpid()} started={time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        lock_handle.flush()
        log(f"[INFO] Build lock acquired: {lock_path}")

        runtime_compile_root = compile_root
        runtime_draft_dir = draft_dir
        runtime_assets_dir = assets_dir

        if not _path_is_within(build_dir, compile_root):
            (
                runtime_compile_root,
                runtime_draft_dir,
                runtime_assets_dir,
            ) = stage_local_compile_workspace(
                source_compile_root=compile_root,
                source_draft_dir=draft_dir,
                source_assets_dir=assets_dir,
                build_dir=build_dir,
            )

        check_assets(runtime_assets_dir)

        main_tex_path = generate_main_tex(
            draft_dir=runtime_draft_dir,
            compile_root=runtime_compile_root,
            assets_dir=runtime_assets_dir,
            build_dir=build_dir,
            output_stem=output_stem,
            title_override=args.title,
            bib_style=bib_style,
        )

        final_pdf = compile_pdf(
            latexmk=latexmk,
            compile_root=runtime_compile_root,
            draft_dir=runtime_draft_dir,
            build_dir=build_dir,
            assets_dir=runtime_assets_dir,
            main_tex_path=main_tex_path,
            final_output_dir=final_output_dir,
            output_filename=output_filename,
            output_stem=output_stem,
            timeout=args.timeout,
            shell_escape=args.shell_escape,
            force_clean=args.force_clean,
            clean_after_success=args.clean_after_success,
            engine=args.engine,
        )
    finally:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        finally:
            lock_handle.close()

    log("")
    log("[SUCCESS] DAS PDF generated successfully.")
    log(f"[SUCCESS] {final_pdf}")
    log("")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
