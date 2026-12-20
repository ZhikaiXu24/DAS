#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the chronological timeline overview figure prompt and LaTeX snippet."""

import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from das_method.visuals.formatting import escape_latex_cell
from das_method.visuals.formatting import clean_latex_cell, escape_structured_value, clean_generated_caption
from das_method.tools import canonicalize_paper_id, get_metadata_json_path_by_pid
from das_method.model_clients import call_llm_without_thinking

from das_method.config import GLOBAL_OUTPUT_DIR, GLOBAL_FIGUREA_AFFILIATION_LLM_WORKERS

TABLE_DIR = os.path.join(GLOBAL_OUTPUT_DIR, "table")
FIGURE_DIR = os.path.join(GLOBAL_OUTPUT_DIR, "figure")

OUTPUT_TIMELINE_MD_PATH = os.path.join(FIGURE_DIR, "Figure_timeline_prompt.md")
OUTPUT_TIMELINE_TEX_PATH = os.path.join(FIGURE_DIR, "Figure_timeline.tex")

# Timeline affiliation extraction config
# Only the first part of the original MinerU markdown is needed because author affiliations usually appear near the title/author block.
AFFILIATION_CONTEXT_CHAR_LIMIT = 12000
AFFILIATION_LLM_WORKERS = GLOBAL_FIGUREA_AFFILIATION_LLM_WORKERS
AFFILIATION_CACHE = {}
TIMELINE_PROMPT1 = """Create a publication-quality academic timeline infographic showing the chronological evolution of representative methods.

Merge all methods from the provided content into a single unified timeline.
Sort all methods strictly from earliest to latest publication year.

The figure must use a wide 4:3 landscape composition.

The timeline must be drawn as one continuous smooth light lavender-gray S-shaped path, like a winding mountain road:
- start from the upper-left area
- extend from left to right
- then curve downward
- then continue from right to left
- then curve again and continue from left to right
- use exactly five horizontal rows, with exactly four method nodes in each row
- arrange the 20 methods as a fixed 5-by-4 grid along the serpentine path: row 1 contains items 1-4, row 2 contains items 5-8, row 3 contains items 9-12, row 4 contains items 13-16, and row 5 contains items 17-20
- within each row, place the four method nodes at evenly spaced horizontal positions
- end the final segment with a single arrow at the terminal end

Layout requirements for each timeline node:
- for each node above the path, use this strict vertical order from top to bottom: institution logo/emblem, method name, publication venue
- if `first_author_institution` or `institution_logo_hint` is non-empty, infer and render one compact institution-specific logo or university/lab emblem at the top of the node; do NOT write the institution name as visible text
- the logo/emblem must correspond to the provided institution hint, not to the method topic, not to the venue, and not to a generic document/network/chart/robot icon
- if the institution hint is empty, leave the logo area blank or use a minimal neutral dot; do NOT invent a generic decorative icon
- place the method name directly below the logo/emblem
- place the publication venue directly below the method name in square brackets, such as [ICLR]
- place the publication year below the path at the corresponding node
- connect each node to the path using a thin vertical leader line

Typography and size requirements:
- slightly enlarge all textual elements compared with a default academic infographic
- make the method name clearly the most prominent text element in each node
- make the publication venue slightly smaller than the method name, but still clearly readable
- make the publication year slightly smaller than the venue, but still easy to read at a glance
- ensure text remains crisp, balanced, and spacious rather than tiny or cramped
- preserve a clear visual hierarchy: logo > method name > venue > year in prominence

Color and visual hierarchy requirements:
- use a restrained, publication-quality academic color palette rather than plain black text everywhere
- the institution logo should remain visually recognizable and serve as the main color cue for its node
- the method name should use a muted accent color that subtly harmonizes with or echoes the dominant color impression of the institution logo
- do NOT render all method names in the same plain black color
- publication venue text should use medium gray as secondary information
- publication year should also use gray and be visually weaker than the method name
- the main timeline path should be rendered in soft light lavender-gray rather than dark gray
- if colored node markers are used, let them match or softly echo the method-name color
- keep all colors elegant, low-saturation, and suitable for a top-tier academic survey figure

Important content constraints:
- each node may contain method name, venue, year, and at most one compact institution logo inferred from `first_author_institution`
- use `first_author_institution` only for logo inference; do NOT write the institution name as text
- do NOT include conference badges, journal marks, decorative icons, or unrelated brand graphics
- do NOT add any overall title, headline, or caption text inside the figure

Use a clean scholarly style similar to a top-tier survey-paper figure.
The figure should be wide, visually balanced, minimal, and easy to read, with all methods arranged clearly along the serpentine timeline.

Now visualize the following timeline data as the semantic structure of the figure:"""

TIMELINE_PROMPT2 = """Important rendering constraints:

- This is a scholarly timeline figure, not a poster and not a decorative illustration.
- Use a wide 4:3 landscape layout.
- Combine all methods from all tables into one global timeline.
- Order all nodes strictly by year from earlier to later.
- The timeline must be a single continuous smooth light lavender-gray serpentine S-shaped path across the page, not a straight line, not multiple disconnected curves, and not a circular layout.
- The path should alternate direction horizontally: left-to-right, then right-to-left, then left-to-right, while smoothly bending downward between segments.
- The final end of the path must contain one arrow only.
- Above the path, each node must follow this strict vertical stack: institution logo on top, method name in the middle, venue text at the bottom.
- If `first_author_institution` is provided, infer and render one compact institution logo at the top of the node; do not write the institution name as text.
- Method names must be placed directly below the logo.
- Venue text in square brackets must be placed directly below each method name.
- Year labels must be placed below the path.
- Each node must connect to the path with a thin vertical guide line.
- Do not show any figure caption or caption-like text below the figure.
- Keep spacing balanced and labels readable.
- Strictly follow the provided row and column assignment for each method node.
- Each row must contain exactly four method nodes; do not place five or six nodes in one row, and do not leave a row sparse.
- If multiple methods share the same year, keep chronological order but still preserve the fixed 5-row, 4-node-per-row layout.

Typography requirements:
- enlarge the text slightly compared with the previous minimalist rendering
- method names should be noticeably larger and more prominent than before
- method names must be the largest text elements in the figure
- venue text should also be slightly enlarged and clearly legible
- year labels should be slightly enlarged as well and should not look tiny or faint
- maintain clear typographic hierarchy: method name largest, venue medium, year slightly smaller
- avoid very small, thin, or visually weak text
- preserve generous spacing so the enlarged text still looks elegant and uncluttered

Visual style requirements:
- clean white or very light gray background
- soft light lavender-gray main timeline path
- light gray connector lines
- flat vector-like rendering
- minimal academic aesthetics
- subtle accents only
- unified typography
- crisp text rendering
- no decorative clutter
- use a restrained academic palette with a small set of muted accent colors, such as scholarly blue, warm orange-brown, soft golden ochre, or similarly elegant low-saturation tones
- method-name colors should not be arbitrary rainbow colors; they should be chosen conservatively and reused consistently across the figure
- each method name should subtly harmonize with the dominant color impression of its institution logo whenever possible
- venue and year text should use medium gray / neutral gray as secondary information
- do not render all method names in plain black; preserve a subtle but clear color hierarchy
- if node dots or small markers are colored, let them match or softly echo the corresponding method-name accent color

Avoid:
straight-line timeline, venue logos, conference badges, journal marks, generic method icons, generic document icons, generic network icons, generic chart icons, unrelated icons, decorative illustrations, cluttered layout, overlapping labels, screenshots, excessive ornament, photorealism, 3D effects, title text, caption text, written institution names, fully black method-name text everywhere, overly saturated rainbow palettes, tiny text

Negative constraints:
blurry text, unreadable labels, distorted spelling, chaotic layout, inconsistent typography, excessive visual noise, random graphics, disconnected path segments, harsh color contrast, visually flat monochrome styling, undersized venue text, undersized year labels

Output format:
4:3 wide landscape composition, high resolution, crisp edges, vector-like precision, suitable for a top-tier AI/ML survey paper figure."""


TIMELINE_CAPTION_PROMPT = (
    "CAPTION GENERATION: You MUST generate a highly concise, self-explanatory academic caption for this chronological timeline figure. "
    "Strictly follow this structure: [What is presented (e.g., 'Timeline of...')] + [Temporal/context overview] + [A brief evolutionary trend]. "
    "Use top-tier academic survey paper vocabulary. "
    "Strictly limit to 2-3 short sentences. "
    "CRITICAL CONSTRAINTS: DO NOT include 'Figure X:' or 'Figure:' at the beginning. Output PURE TEXT ONLY, NO markdown formatting (like ** or bullet points), and NO line breaks.\n"
)


def extract_citation_key(text):
    """
    Extract the first citation key from a method-name cell.
    """
    if not text:
        return None

    match = re.search(r'\\cite(?:t|p)?\{([^}]+)\}', text)
    if not match:
        return None

    keys = [k.strip() for k in match.group(1).split(',') if k.strip()]
    return keys[0] if keys else None


def load_metadata_by_citation_key(citation_key):
    """
    Resolve citation key -> metadata JSON -> metadata dict.
    New retrieval mode is handled by tools.get_metadata_json_path_by_pid().
    """
    if not citation_key:
        return None

    citation_key = canonicalize_paper_id(citation_key)
    metadata_path = get_metadata_json_path_by_pid(citation_key)

    if not metadata_path or not os.path.exists(metadata_path):
        print(f"  ⚠️ Metadata not found for citation_key={citation_key}")
        return None

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"  ⚠️ Failed to read metadata for {citation_key}: {e}")
        return None


def read_md_prefix_from_metadata(metadata, char_limit=AFFILIATION_CONTEXT_CHAR_LIMIT):
    """
    Read the first N characters from metadata.basic_info.file_path.
    This avoids feeding the whole paper to the LLM.
    """
    if not metadata:
        return ""

    basic_info = metadata.get("basic_info", {})
    file_path = basic_info.get("file_path", "")

    if not file_path or not os.path.exists(file_path):
        return ""

    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read(char_limit)
    except Exception as e:
        print(f"  ⚠️ Failed to read md prefix: {file_path}, error={e}")
        return ""


def normalize_affiliation_output(text):
    """Normalize LLM output. Empty / unknown / not found should become empty string."""
    if not text:
        return ""

    text = text.strip()
    text = re.sub(r"^```.*?\n", "", text, flags=re.DOTALL)
    text = re.sub(r"\n```$", "", text).strip()
    text = text.strip('"').strip("'").strip()

    lower = text.lower()
    if lower in {"", "none", "null", "unknown", "not found", "not_found", "n/a", "na"}:
        return ""

    # Keep only the first line to prevent explanatory text from entering the figure prompt.
    text = text.splitlines()[0].strip()
    return text


def fetch_first_author_institution_from_md(citation_key, method_name="", retries=3):
    """
    Extract first-author institution from the original MinerU markdown prefix using LLM.
    Return empty string if the institution is not explicitly recoverable.
    """
    if not citation_key:
        return ""

    citation_key = canonicalize_paper_id(citation_key)

    if citation_key in AFFILIATION_CACHE:
        return AFFILIATION_CACHE[citation_key]

    metadata = load_metadata_by_citation_key(citation_key)
    if not metadata:
        AFFILIATION_CACHE[citation_key] = ""
        return ""

    basic_info = metadata.get("basic_info", {})
    title = basic_info.get("title", "")
    authors = basic_info.get("authors", [])
    first_author = authors[0] if authors else ""

    md_prefix = read_md_prefix_from_metadata(metadata)
    if not md_prefix:
        AFFILIATION_CACHE[citation_key] = ""
        return ""

    sys_prompt = (
        "You are an expert academic metadata extractor. "
        "Your task is to identify the first author's institution from the provided paper markdown prefix. "
        "Use only explicit affiliation information in the text. "
        "If the first author's institution is absent, ambiguous, or cannot be reliably inferred, return an empty string. "
        "Output only the institution name, with no explanation, no markdown, and no punctuation outside the name."
    )

    user_prompt = f"""Paper ID: {citation_key}
Method name: {method_name}
Title: {title}
First author: {first_author}

=== PAPER MARKDOWN PREFIX ===
{md_prefix}
=== END PAPER MARKDOWN PREFIX ===

Return the first author's institution only. If not found, return an empty string."""

    institution = ""
    try:
        text = call_llm_without_thinking(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            retries=retries,
            error_prefix=f"Affiliation extraction API Error for {citation_key}",
        )
        institution = normalize_affiliation_output(text or "")
    except Exception as e:
        print(f"  ⚠️ Affiliation extraction failed for {citation_key}: {e}")

    AFFILIATION_CACHE[citation_key] = institution
    return institution


def enrich_timeline_entries_with_institutions(entries):
    """Add first_author_institution to timeline entries using small parallel LLM calls."""
    if not entries:
        return entries

    print(f"🏛️ Extracting first-author institutions from the first {AFFILIATION_CONTEXT_CHAR_LIMIT} MinerU markdown characters...")

    with ThreadPoolExecutor(max_workers=AFFILIATION_LLM_WORKERS) as executor:
        future_to_item = {
            executor.submit(
                fetch_first_author_institution_from_md,
                item.get("citation_key"),
                item.get("method", "")
            ): item
            for item in entries
            if item.get("citation_key")
        }

        for future in as_completed(future_to_item):
            item = future_to_item[future]
            try:
                institution = future.result()
            except Exception as e:
                institution = ""
                print(f"  ⚠️ Institution extraction crashed for {item.get('method')}: {e}")

            item["first_author_institution"] = institution

            if institution:
                print(f"  ✅ {item.get('method')} -> {institution}")
            else:
                print(f"  ⚠️ {item.get('method')} -> institution not found")

    for item in entries:
        item.setdefault("first_author_institution", "")

    return entries


def generate_caption_from_md(md_text, figure_hint="academic figure", caption_prompt=None, fallback_caption=None):
    caption_prompt = caption_prompt or TIMELINE_CAPTION_PROMPT
    messages = [
        {
            "role": "system",
            "content": "You are an expert academic writing assistant for AI/ML papers."
        },
        {
            "role": "user",
            "content": (
                f"{caption_prompt}"
                f'This figure is a {figure_hint}.\n\n'
                "Below is the full structured content of the figure:\n"
                f"{md_text}\n"
            )
        }
    ]

    last_error = None
    for attempt in range(3):
        try:
            text = call_llm_without_thinking(
                messages,
                retries=1,
                error_prefix="Caption generation API Error",
            )
            text = clean_generated_caption(text)
            if text:
                return text
            raise ValueError("Empty caption returned by model after post-cleaning.")
        except Exception as e:
            last_error = e
            if attempt < 2:
                sleep_time = 3 + random.uniform(1.0, 2.0)
                print(f"⚠️ Caption generation failed; retry {attempt + 1}: {e}")
                time.sleep(sleep_time)

    print(f"⚠️ Caption generation failed; using fallback caption: {last_error}")
    return fallback_caption or (
        "Overview of representative methods organized by their structural or temporal relationships. "
        "The figure summarizes the methodological landscape and highlights major organizing patterns."
    )

def parse_venue_year(text):
    """
    Extract venue and year from a table cell.

    Supported examples:
    - NeurIPS'23
    - ICLR 24
    - ICML 2021
    - [AAAI 21]
    """
    text = clean_latex_cell(text)
    if not text:
        return None, None

    text = text.replace('[', ' ').replace(']', ' ')
    text = text.replace('(', ' ').replace(')', ' ')
    text = text.replace('’', "'").replace('‘', "'")
    text = re.sub(r'\s+', ' ', text).strip()

    patterns = [
        r"(?P<venue>[A-Za-z][A-Za-z0-9&/\-\. ]*?)\s*['’](?P<yy>\d{2})\b",
        r"(?P<venue>[A-Za-z][A-Za-z0-9&/\-\. ]*?)\s+(?P<year>20\d{2})\b",
        r"(?P<venue>[A-Za-z][A-Za-z0-9&/\-\. ]*?)\s+(?P<yy>\d{2})\b",
    ]

    for pattern in patterns:
        m = re.search(pattern, text)
        if m:
            venue = m.group("venue").strip(" ,;:-")
            year = m.groupdict().get("year")
            yy = m.groupdict().get("yy")

            if year:
                return venue, year
            if yy:
                return venue, f"20{yy}"

    return None, None

def select_timeline_entries_balanced(
    entries,
    target_total=20,
    min_year=2020,
    max_year=2026,
    min_per_nonempty_year=1,
):
    """
    Select a compact, year-balanced set of representative methods.

    Goals:
    - Keep about target_total methods in total.
    - Guarantee at least one method for every year that has available candidates.
    - Prefer non-arXiv venues and entries with citation keys.
    - Avoid random sampling for reproducibility.
    """
    if not entries:
        return []

    def venue_rank(item):
        venue = str(item.get("venue", "")).strip().lower()
        if venue in {"", "arxiv", "arxiv preprint"}:
            return 3
        top_venues = {
            "neurips", "nips", "iclr", "icml", "acl", "emnlp", "naacl",
            "aaai", "ijcai", "cvpr", "iccv", "eccv", "sigir", "kdd", "www",
            "tacl", "tmlr", "tpami", "ijcv",
        }
        if any(v in venue for v in top_venues):
            return 0
        return 1

    def score_key(item):
        return (
            venue_rank(item),
            0 if item.get("citation_key") else 1,
            len(str(item.get("method", ""))),
            str(item.get("method", "")).lower(),
        )

    year_to_items = {}
    for item in entries:
        year = item.get("year")
        if year is None or year < min_year or year > max_year:
            continue
        year_to_items.setdefault(year, []).append(item)

    for year in year_to_items:
        year_to_items[year].sort(key=score_key)

    selected = []
    selected_keys = set()

    def item_key(item):
        if item.get("citation_key"):
            return f"CITE::{item['citation_key']}"
        return f"NO_CITE::{str(item.get('method', '')).lower()}"

    # First pass: guarantee one representative method for every non-empty year.
    for year in range(min_year, max_year + 1):
        candidates = year_to_items.get(year, [])
        if not candidates:
            print(f"  ⚠️ Timeline: no table-derived candidate for year {year}")
            continue

        for item in candidates:
            k = item_key(item)
            if k not in selected_keys:
                selected.append(item)
                selected_keys.add(k)
                break

    # Second pass: fill remaining slots by round-robin over years.
    year_ptr = {year: 0 for year in year_to_items}
    while len(selected) < target_total:
        added = False
        for year in range(min_year, max_year + 1):
            candidates = year_to_items.get(year, [])
            while year_ptr.get(year, 0) < len(candidates):
                item = candidates[year_ptr[year]]
                year_ptr[year] += 1
                k = item_key(item)
                if k in selected_keys:
                    continue
                selected.append(item)
                selected_keys.add(k)
                added = True
                break

            if len(selected) >= target_total:
                break

        if not added:
            break

    selected.sort(key=lambda x: (x["year"], x["venue"].lower(), x["method"].lower()))

    print("📊 Timeline year distribution after balanced selection:")
    year_count = {}
    for item in selected:
        year_count[item["year"]] = year_count.get(item["year"], 0) + 1
    for year in range(min_year, max_year + 1):
        print(f"  {year}: selected={year_count.get(year, 0)}, candidates={len(year_to_items.get(year, []))}")

    return selected


def extract_timeline_entries_from_tex(filepath):
    """
    Extract method, venue, and year records for the timeline figure.
    """
    entries = []

    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    for line in content.split('\n'):
        line = line.strip()

        if not line or line.startswith('%'):
            continue

        if '\\caption' in line or '\\multicolumn' in line:
            continue
        if '\\textbf{Method}' in line or '\\textbf{Highlight}' in line:
            continue
        if '\\textbf' in line and '&' not in line:
            continue

        if '&' not in line:
            continue

        clean_line = re.sub(r'\\rowcolor\{.*?\}', '', line).strip()
        cols = [c.strip() for c in clean_line.split('&')]

        if len(cols) < 2:
            continue

        method_cell = cols[0]
        citation_key = extract_citation_key(method_cell)
        method_name = clean_latex_cell(method_cell).rstrip('\\').strip()
        if not method_name:
            continue

        venue, year = None, None
        for cell in cols[1:]:
            venue, year = parse_venue_year(cell)
            if venue and year:
                break

        if venue and year:
            entries.append({
                "method": method_name,
                "venue": venue,
                "year": int(year),
                "citation_key": citation_key,
                "first_author_institution": ""
            })

    return entries

def generate_timeline_markdown():
    if not os.path.exists(TABLE_DIR):
        print(f"❌ Table directory not found: {TABLE_DIR}")
        return

    os.makedirs(FIGURE_DIR, exist_ok=True)

    tex_files = [f for f in os.listdir(TABLE_DIR) if f.startswith("Table_") and f.endswith(".tex")]

    def sort_key(filename):
        match = re.search(r'Table_(\d+\.\d+)', filename)
        if match:
            parts = match.group(1).split('.')
            return [int(p) for p in parts]
        return [0]

    tex_files.sort(key=sort_key)

    all_entries = []
    print(f"📥 Parsing {len(tex_files)} LaTeX table files for the timeline...")

    for filename in tex_files:
        filepath = os.path.join(TABLE_DIR, filename)
        entries = extract_timeline_entries_from_tex(filepath)
        all_entries.extend(entries)
        print(f"  ✅ Extracted {filename}: {len(entries)} timeline entries")

    deduped_entries = []
    seen = set()
    for item in all_entries:
        if item.get("citation_key"):
            key = f"CITE::{item['citation_key']}"
        else:
            key = f"NO_CITE::{item['method'].lower()}"

        if key not in seen:
            seen.add(key)
            deduped_entries.append(item)

    deduped_entries.sort(key=lambda x: (x["year"], x["venue"].lower(), x["method"].lower()))

    deduped_entries = select_timeline_entries_balanced(
        deduped_entries,
        target_total=20,
        min_year=2020,
        max_year=2026,
        min_per_nonempty_year=1,
    )

    deduped_entries.sort(key=lambda x: (x["year"], x["venue"].lower(), x["method"].lower()))

    deduped_entries = enrich_timeline_entries_with_institutions(deduped_entries)

    institution_count = sum(1 for x in deduped_entries if x.get("first_author_institution"))
    print(f"🏛️ Timeline institution hints available: {institution_count}/{len(deduped_entries)}")

    if institution_count == 0:
        print("⚠️ No first-author institution was recovered. Timeline cannot render institution-specific logos; check metadata file_path / MinerU markdown prefix / affiliation extraction.")


    structured_lines = ["timeline_items:"]

    for idx, item in enumerate(deduped_entries, start=1):
        row_id = (idx - 1) // 4 + 1
        col_id = (idx - 1) % 4 + 1

        structured_lines.append(f'- method: "{escape_structured_value(item["method"])}"')
        structured_lines.append(f'  venue: "[{escape_structured_value(item["venue"])}]"')
        structured_lines.append(f'  first_author_institution: "{escape_structured_value(item.get("first_author_institution", ""))}"')
        structured_lines.append(f'  row: {row_id}')
        structured_lines.append(f'  column: {col_id}')
        structured_lines.append(f'  year: {item["year"]}')
    structured_content = "\n".join(structured_lines).strip()
    print("\n========== TIMELINE HARDCODED DATA BEGIN ==========")
    print(structured_content)
    print("========== TIMELINE HARDCODED DATA END ==========\n")

    final_text = f"{TIMELINE_PROMPT1}\n\n{structured_content}\n\n{TIMELINE_PROMPT2}"

    with open(OUTPUT_TIMELINE_MD_PATH, 'w', encoding='utf-8') as f:
        f.write(final_text)

    print(f"\n🎉 Timeline prompt saved to: {OUTPUT_TIMELINE_MD_PATH}")

    generate_figure_timeline_tex()
    
def generate_figure_timeline_tex():
    if not os.path.exists(OUTPUT_TIMELINE_MD_PATH):
        print(f"❌ Markdown file not found: {OUTPUT_TIMELINE_MD_PATH}")
        return

    with open(OUTPUT_TIMELINE_MD_PATH, 'r', encoding='utf-8') as f:
        md_text = f.read()

    caption = escape_latex_cell(
        generate_caption_from_md(
            md_text,
            figure_hint="chronological academic timeline figure",
            caption_prompt=TIMELINE_CAPTION_PROMPT,
            fallback_caption=(
                "Timeline of representative methods, organized by publication venue and year across the surveyed literature. "
                "The figure traces the chronological evolution of the methodological landscape and highlights the emergence of major research directions."
            )
        )
    )

    folder_name = os.path.basename(GLOBAL_OUTPUT_DIR)

    tex_content = (
        "\\begin{figure}[tp]\n"
        "    \\centering\n"
        f"    \\includegraphics[width=\\columnwidth]{{{folder_name}/figure/Figure_timeline.png}}\n"
        f"    \\caption{{{caption}}}\n"
        "    \\label{fig:figure_timeline}\n"
        "\\end{figure}\n"
    )

    with open(OUTPUT_TIMELINE_TEX_PATH, 'w', encoding='utf-8') as f:
        f.write(tex_content)

    print(f"🎉 Figure timeline LaTeX snippet saved to: {OUTPUT_TIMELINE_TEX_PATH}")


if __name__ == "__main__":
    generate_timeline_markdown()
