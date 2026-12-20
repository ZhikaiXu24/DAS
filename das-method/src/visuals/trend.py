import os
import re
import json
import time
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import json_repair
from tqdm import tqdm

from das_method.visuals.formatting import escape_latex
from das_method.visuals.formatting import truncate_text, short_section_name, clean_json_string
from das_method.config import (
    GLOBAL_OUTPUT_DIR,
    GLOBAL_INPUT_CONFIG_PATH,
    GLOBAL_RETRIEVAL_RESULTS_PATH,
    GLOBAL_TREND_FIGURE_WORKERS,
)

from das_method.tools import get_node_properties, canonicalize_paper_id
from das_method.model_clients import call_llm_without_thinking
# Output paths
FIGURE_DIR = os.path.join(GLOBAL_OUTPUT_DIR, "figure")
OUTPUT_MD_PATH = os.path.join(FIGURE_DIR, "Figure_trend_prompt.md")
OUTPUT_TEX_PATH = os.path.join(FIGURE_DIR, "Figure_trend.tex")
OUTPUT_ROUTING_DEBUG_PATH = os.path.join(FIGURE_DIR, "Figure_trend_routing_debug.json")
# Runtime configs
TREND_TOP_K = int(os.environ.get("SURVEY_TREND_TOP_K", "1000"))
TREND_BATCH_SIZE = int(os.environ.get("SURVEY_TREND_BATCH_SIZE", "100"))
TREND_WORKERS = GLOBAL_TREND_FIGURE_WORKERS
TREND_MIN_YEAR = int(os.environ.get("SURVEY_TREND_MIN_YEAR", "2020"))
TREND_MAX_YEAR = int(os.environ.get("SURVEY_TREND_MAX_YEAR", str(datetime.now().year)))


PROMPT1 = """Create a publication-quality academic statistical infographic for a survey paper.

This figure is a clean scholarly trend figure, not a poster-like explanation board or a multi-panel dashboard. It must use a 16:9 wide landscape aspect ratio and focus on one dominant central quantitative chart, supported only by a compact legend and a small set of category-summary cards.

Overall composition:
- use a 16:9 wide landscape layout
- keep the figure clean, balanced, spacious, and suitable for direct inclusion in a top-tier academic survey paper
- do not add any visible figure title, chart title, subtitle, candidate-pool note, filtering note, relevant-count note, excluded-count note, or explanatory header sentence
- place exactly one global legend region near the top
- the legend must include ALL provided second-level Method categories and the yearly total line, with no omissions
- preserve the same category order across the legend, category cards, and stacked bars, and place the yearly total legend item last
- if the legend is too wide for one row, automatically wrap it into two neat rows rather than dropping or truncating any category
- below the legend, place compact rounded category-summary cards
- create one summary card for every second-level Method category provided in the data, typically 3 to 5 cards
- preserve the same category order across the legend, cards, and stacked bars
- make the central chart occupy most of the figure area and remain the dominant visual focus
- do not create any left-side rule panel, routing panel, taxonomy panel, counting-rule panel, bottom summary box, footer, or caption-like panel inside the figure

Main chart:
- use stacked bars to show yearly counts for second-level Method categories
- overlay one yearly-total line plot
- x-axis: arXiv submission year
- y-axis: number of papers
- use one consistent color family per second-level Method category
- the yearly-total line must use a warm golden-yellow color, close to #F2B134 or #F9C780, instead of black
The yearly-total line must be drawn as one continuous unbroken polyline connecting all provided years in chronological order. The line, markers, and total-value labels must be on the highest visual layer, fully visible above bars and annotations, with no gaps, breaks, occlusion, or hidden line segments.
- line markers must be quantitatively accurate: each marker must lie exactly at the corresponding yearly total value
- the yearly total must visually equal the sum of the stacked bar segments for that year
- show numeric labels for yearly-total line points
- show an internal stacked-bar label only when the segment is large enough for a clean, readable number
- all internal numeric labels inside stacked-bar segments must use solid black text, not white, gray, colored, outlined, or semi-transparent text
- do not place an extra legend inside the chart area
- keep axes, tick labels, gridlines, bar geometry, line geometry, and annotations clean and publication-ready

Top category cards:
- each card should contain the category name, total assigned paper count, and one short explanatory sentence
- each card may include a small abstract icon or schematic motif
- card colors should match the corresponding legend and chart colors
- cards should remain compact and secondary to the main chart
- automatically arrange cards in one or two rows depending on category count and available space

Content rules:
- visible semantic content should focus only on second-level Method categories
- third-level sections are internal routing cues only and must not appear as visible categories, legend items, side panels, or bullet lists
- do not visualize routing rules, counting rules, or long methodological explanations
- use only the second-level category title and concise description for visible card text

Visual style:
- academic survey-paper infographic
- clean white or very light gray background
- flat 2D vector-like rendering
- elegant rounded rectangles with clean outlines
- subtle shadows only
- crisp academic typography
- balanced negative space
- polished but restrained visual design

Color style:
- use a soft academic palette close to the earlier better-looking version and the reference figure
- prefer category colors from or near this palette: #93C8ED, #F9C780, #F7C1C1, #AEDBD2, #D8B4E2, #C5E0B4, #F9E4B7
- for 3 to 5 categories, prefer a harmonious subset such as soft teal, soft blue, soft lavender, soft coral / apricot, and soft sage green
- maintain strict hue consistency between legend, category cards, and stacked-bar segments
- use lighter, softer versions of the category colors for legend swatches and top cards
- use slightly deeper, richer, and more readable versions of the same category hues for the stacked bars so the bars look clearer and more polished while remaining in the same color family
- keep the bar colors muted and academic rather than overly pale or washed out
- avoid harsh saturation, rainbow-like inconsistency, excessive gradients, and decorative clutter
- do not use the exact yearly-total line color for any stacked-bar category; if a category uses an apricot or yellow-orange family color, make the bar fill softer and less saturated while keeping the yearly-total line more saturated and visually dominant

Now visualize the following structured figure content and data as the semantic structure of the figure:"""

PROMPT2 = """Important rendering constraints:

- Render the final figure in a 16:9 wide landscape aspect ratio.
- The figure must feel like one coherent academic statistical chart, not a poster, slide, dashboard, or collage of panels.
- The central stacked-bar chart with the yearly-total line must be the dominant visual component.
- The top legend and category cards should support the chart without competing with it.
- Do not add any visible figure title, chart title, subtitle, explanatory header, left-side rule panel, routing-cue panel, taxonomy panel, bottom summary panel, footer, or caption-like box.
- Use only one global legend region at the top; do not duplicate the legend inside the chart area.

Legend constraints:
- The legend must show every second-level Method category plus the yearly total line.
- Do not omit any category.
- Keep legend order exactly consistent with the stacked-bar order, and place the yearly total item last.
- If one row is too crowded, wrap the legend into two tidy rows while keeping all items visible and aligned.

Chart accuracy and layering:
- The yearly-total line must be warm golden-yellow, not black.
- The yearly-total line, markers, and total-value labels must stay on the highest visual layer inside the chart.
- Every line marker must align exactly with the reported yearly total value.
- The line value for each year must equal the sum of that year's stacked bar segments.
- Numeric labels for line points must be clearly associated with the correct markers.
- Keep bar widths, stack boundaries, axes, gridlines, tick labels, and annotations clean and precise.

Segment-label constraints:
- Do not use external arrow labels, pointer arrows, or callout labels for stacked-bar segments.
- Use internal numeric labels only for stacked-bar segments that are large enough to display cleanly.
- All internal stacked-bar numeric labels must be solid black.
- Do not use white, gray, colored, outlined, shadowed, or semi-transparent text for internal stacked-bar numeric labels.
- If a stacked-bar segment is too small for a readable internal label, omit the segment label.
- Keep only the yearly-total line labels mandatory.

Category-card constraints:
- Show one card for every second-level Method category in the provided data.
- Do not omit any category.
- Card order must match the legend order and stacked-bar order exactly.
- Cards may wrap into one or two rows, but must remain aligned, compact, and visually tidy.
- Keep card descriptions short and readable.

Information-design constraints:
- Visible figure content must focus only on second-level Method categories and yearly trends.
- Third-level Method themes are internal routing cues only; do not show them as visible categories or long textual cue lists.
- Do not visually explain the routing procedure or counting rules.
- Prioritize the publication-year trend itself.

Typography and visual quality:
- use refined academic typography
- keep all text crisp and readable
- make category-card titles and axis labels clear
- avoid dense paragraphs and text-heavy panels
- use a clean white or very light gray background
- use flat vector-like rendering
- use soft rounded boxes, thin clean outlines, and subtle shadows only
- keep colors muted, harmonious, and consistent across legend, cards, bars, and annotations
- use slightly deeper and more readable fills for stacked bars than for the corresponding top cards and legend swatches, while preserving the same hue family

Avoid:
missing legend items, duplicate legends, visible titles, subtitles, explanatory headers, left-side sidebars, bottom summaries, missing category cards, category-order inconsistency, showing multiple labels for one segment, visually inaccurate line placement, cluttered annotations, decorative overload, poster-like composition, slide-template look, excessive gradients, photorealism, 3D effects, harsh shadows, oversaturated colors, tiny labels, bloated text blocks, awkward empty space

Negative constraints:
blurry text, unreadable labels, chaotic composition, incorrect chart geometry, mismatched line values, missing categories, duplicated legends, malformed boxes, cluttered callouts, visual imbalance, low information density, decorative distractions

Output format:
16:9 wide landscape composition, high resolution, crisp edges, vector-like precision, elegant academic infographic quality, suitable for direct inclusion in a top-tier AI/ML survey paper figure."""
# Basic utilities


def safe_join(value, max_items=6):
    if isinstance(value, list):
        return ", ".join(str(x) for x in value[:max_items] if x)
    if value is None:
        return ""
    return str(value)

def parse_year(pid=""):
    """
    Parse arXiv submission year from arXiv ID.

    Examples:
    - 2001.00000 -> 2020
    - 2107.12345 -> 2021
    - 2601.03575 -> 2026

    This function intentionally ignores metadata publication_date,
    because publication_date may refer to venue/publication/release dates
    extracted by LLM and can shift papers across years.
    """
    canon = canonicalize_paper_id(pid)
    m = re.match(r"^(\d{2})(\d{2})\.", canon)
    if m:
        yy = int(m.group(1))
        return 2000 + yy

    return None


# Outline taxonomy extraction
def iter_nodes(node):
    if isinstance(node, list):
        for x in node:
            yield from iter_nodes(x)
        return

    if not isinstance(node, dict):
        return

    if "chapters" in node and isinstance(node["chapters"], list):
        for ch in node["chapters"]:
            yield from iter_nodes(ch)

    if "title" in node:
        yield node

    if "sub_sections" in node and isinstance(node["sub_sections"], list):
        for sub in node["sub_sections"]:
            yield from iter_nodes(sub)


def load_method_taxonomy():
    if not os.path.exists(GLOBAL_INPUT_CONFIG_PATH):
        raise FileNotFoundError(f"Outline config not found: {GLOBAL_INPUT_CONFIG_PATH}")

    with open(GLOBAL_INPUT_CONFIG_PATH, "r", encoding="utf-8") as f:
        outline = json.load(f)

    all_nodes = list(iter_nodes(outline))

    l2_nodes = []
    node_by_id = {}

    for node in all_nodes:
        props = get_node_properties(node)
        sec_id = props.get("sec_id")
        node_by_id[sec_id] = node
        if props.get("is_method_l2"):
            l2_nodes.append(node)

    taxonomy = {}

    for l2 in sorted(l2_nodes, key=lambda x: section_sort_key(x.get("section_id", ""))):
        l2_props = get_node_properties(l2)
        l2_id = l2_props["sec_id"]

        l3_items = []
        for child in l2.get("sub_sections", []):
            child_props = get_node_properties(child)
            if child_props.get("is_method_l3"):
                l3_items.append({
                    "section_id": child_props["sec_id"],
                    "title": child.get("title", ""),
                    "description": child.get("description", "")
                })

        taxonomy[l2_id] = {
            "section_id": l2_id,
            "title": l2.get("title", ""),
            "description": l2.get("description", ""),
            "l3_topics": l3_items
        }

    if not taxonomy:
        raise ValueError("No Method second-level sections found in outline config.")

    return taxonomy


def build_taxonomy_prompt(taxonomy):
    lines = []
    lines.append("METHOD TAXONOMY FOR ROUTING")
    lines.append("You must assign each topic-relevant paper to exactly ONE closest second-level category.")
    lines.append("Third-level sections are auxiliary cues only; do NOT count papers by third-level sections.")
    lines.append("Allowed second-level targets:")

    for l2_id, info in taxonomy.items():
        lines.append(f"\n[Target L2: {l2_id}] {info['title']}")
        lines.append(f"Description: {info.get('description', '')}")
        lines.append("Auxiliary third-level themes under this L2:")
        if info["l3_topics"]:
            for l3 in info["l3_topics"]:
                lines.append(f"- [{l3['section_id']}] {l3['title']}: {l3.get('description', '')}")
        else:
            lines.append("- None")

    return "\n".join(lines)
# Retrieval JSONL loading
def load_retrieval_candidates(max_papers=1000):
    if not os.path.exists(GLOBAL_RETRIEVAL_RESULTS_PATH):
        raise FileNotFoundError(f"Retrieval JSONL not found: {GLOBAL_RETRIEVAL_RESULTS_PATH}")

    records = []
    seen = set()

    with open(GLOBAL_RETRIEVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if len(records) >= max_papers:
                break

            if not line.strip():
                continue

            try:
                obj = json.loads(line)
                row = obj.get("result", obj) if isinstance(obj, dict) else {}

                source_metadata_file = row.get("source_metadata_file", "")
                if not source_metadata_file or not os.path.exists(source_metadata_file):
                    continue

                arxiv_id = str(row.get("arxiv_id", "") or "").strip()
                if not arxiv_id:
                    arxiv_id = canonicalize_paper_id(os.path.basename(source_metadata_file))

                arxiv_id = canonicalize_paper_id(arxiv_id)

                if not arxiv_id or arxiv_id in seen:
                    continue

                with open(source_metadata_file, "r", encoding="utf-8") as mf:
                    meta = json.load(mf)

                basic = meta.get("basic_info", {})
                cat = meta.get("categorization", {})
                tech = meta.get("technical_attributes", {})
                method = meta.get("method_details", {})

                publication_date = basic.get("publication_date", "")  # kept only for metadata/debugging
                year = parse_year(arxiv_id)

                record = {
                    "id": arxiv_id,
                    "year": year,
                    "publication_date": publication_date,
                    "title": truncate_text(basic.get("title", ""), 180),
                    "task_category": truncate_text(cat.get("task_category", ""), 120),
                    "keywords": truncate_text(safe_join(cat.get("keywords", []), max_items=8), 160),
                    "pipeline_type": truncate_text(tech.get("pipeline_type", ""), 120),
                    "learning_paradigm": truncate_text(tech.get("learning_paradigm", ""), 120),
                    "method_name": truncate_text(method.get("method_name", ""), 100),
                    "architecture_description": truncate_text(method.get("architecture_description", ""), 300),
                    "innovations": truncate_text(safe_join(method.get("innovations", []), max_items=3), 260),
                    "source_metadata_file": source_metadata_file,
                }

                records.append(record)
                seen.add(arxiv_id)

            except Exception as e:
                print(f"⚠️ Failed to load row {line_idx}: {e}")

    print(f"📚 Loaded {len(records)} retrieval candidates for trend routing.")
    return records
# LLM routing
def call_llm(messages, retries=3):
    return call_llm_without_thinking(
        messages,
        retries=retries,
        error_prefix="Trend figure routing API Error",
    )


def normalize_l2_target(target, allowed_l2):
    target = str(target or "").strip().lower()

    if target in {"", "none", "null", "n/a", "exclude", "excluded", "irrelevant"}:
        return "EXCLUDE"

    target = target.replace("-", "_").replace(" ", "_")

    if re.fullmatch(r"3\.\d+", target):
        target = "sec_" + target.replace(".", "_")

    if target.startswith("section_"):
        target = "sec_" + target[len("section_"):]

    if target in allowed_l2:
        return target

    return "EXCLUDE"

def route_batch(batch_idx, batch, taxonomy_prompt, taxonomy, max_retries=3):
    allowed_l2 = set(taxonomy.keys())
    allowed_l3_by_l2 = {
        l2_id: {x["section_id"] for x in info["l3_topics"]}
        for l2_id, info in taxonomy.items()
    }

    batch_payload = []
    for rec in batch:
        batch_payload.append({
            "id": rec["id"],
            "arxiv_submission_year": rec.get("year", ""),
            "title": rec.get("title", ""),
            "task_category": rec.get("task_category", ""),
            "keywords": rec.get("keywords", ""),
            "pipeline_type": rec.get("pipeline_type", ""),
            "learning_paradigm": rec.get("learning_paradigm", ""),
            "method_name": rec.get("method_name", ""),
            "architecture_description": rec.get("architecture_description", ""),
            "innovations": rec.get("innovations", ""),
        })

    system_prompt = (
        "You are an expert academic paper router for a survey trend figure.\n"
        "Your task is NOT to build the survey outline and NOT to write text.\n"
        "Your task is to classify each topic-relevant paper into exactly ONE closest second-level category for field-trend statistical counting.\n\n"
        "Hard rules:\n"
        "1. Use ONLY the allowed second-level targets listed below.\n"
        "2. Third-level sections are auxiliary evidence only. They help you decide the parent second-level section.\n"
        "3. Each paper must receive exactly one of: a valid second-level target ID, or EXCLUDE.\n"
        "4. Do NOT exclude a paper merely because it is benchmark, dataset, evaluation, survey-resource, or analysis oriented, as long as it is clearly relevant to the figure topic.\n"
        "5. For benchmark/dataset/evaluation/resource papers, assign the paper to the closest second-level category according to its main technical object, evaluated capability, data modality, or architectural focus.\n"
        "6. Output EXCLUDE only if the paper is clearly unrelated to the topic, purely generic background, or impossible to associate with any allowed second-level category.\n"
        "7. Prefer the paper's concrete contribution and technical focus over broad keywords.\n"
        "8. Do not route based on title keywords alone. Use method_name, architecture_description, innovations, pipeline_type, learning_paradigm, task_category, and keywords.\n"
        "9. Output ONLY valid JSON. Do not include markdown.\n\n"
        f"{taxonomy_prompt}\n\n"
        "Required JSON schema:\n"
        "{\n"
        "  \"2301.00000\": {\"target_l2\": \"sec_3_1\", \"supporting_l3\": \"sec_3_1_2\", \"confidence\": \"high\"},\n"
        "  \"2301.00001\": {\"target_l2\": \"EXCLUDE\", \"supporting_l3\": null, \"confidence\": \"low\"}\n"
        "}"
    )

    user_prompt = (
        "Classify the following paper batch for the field-trend statistical figure.\n"
        "Remember: assign each clearly topic-relevant paper to the closest second-level category; use EXCLUDE only for clearly unrelated papers.\n\n"
        f"{json.dumps(batch_payload, ensure_ascii=False, indent=2)}"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            out = call_llm(messages, retries=1)

            if not out:
                raise ValueError("Empty LLM output.")

            raw_data = json_repair.loads(clean_json_string(out))

            merged = {}
            if isinstance(raw_data, list):
                for item in raw_data:
                    if isinstance(item, dict):
                        merged.update(item)
            elif isinstance(raw_data, dict):
                merged = raw_data
            else:
                raise ValueError(f"Unexpected JSON type: {type(raw_data)}")

            missing_output_ids = [rec["id"] for rec in batch if rec["id"] not in merged]
            if missing_output_ids:
                raise ValueError(
                    f"Returned JSON missed {len(missing_output_ids)}/{len(batch)} paper IDs. "
                    f"Examples: {missing_output_ids[:8]}"
                )

            results = {}

            for rec in batch:
                pid = rec["id"]
                item = merged.get(pid, {})

                if not isinstance(item, dict):
                    item = {}

                target_l2 = normalize_l2_target(
                    item.get("target_l2", "EXCLUDE"),
                    allowed_l2
                )

                supporting_l3 = item.get("supporting_l3", None)
                if supporting_l3 is not None:
                    supporting_l3 = str(supporting_l3).strip().lower()
                    supporting_l3 = supporting_l3.replace("-", "_").replace(" ", "_").strip(".,;:")

                    if (
                        target_l2 == "EXCLUDE"
                        or supporting_l3 not in allowed_l3_by_l2.get(target_l2, set())
                    ):
                        supporting_l3 = None

                confidence = str(item.get("confidence", "medium")).strip().lower()
                if confidence not in {"high", "medium", "low", "failed", "parse_failed"}:
                    confidence = "medium"

                results[pid] = {
                    "target_l2": target_l2,
                    "supporting_l3": supporting_l3,
                    "confidence": confidence
                }

            return results

        except Exception as e:
            last_error = e
            print(f"⚠️ Batch {batch_idx} routing failed on attempt {attempt}/{max_retries}: {e}")

            if attempt < max_retries:
                sleep_time = 4 + random.random() * 3
                print(f"   ⏳ Retrying batch {batch_idx} in {sleep_time:.1f}s...")
                time.sleep(sleep_time)

    print(
        f"❌ Batch {batch_idx} failed after {max_retries} attempts. "
        f"Marking all papers as EXCLUDE. Last error: {last_error}"
    )

    return {
        rec["id"]: {
            "target_l2": "EXCLUDE",
            "supporting_l3": None,
            "confidence": "failed"
        }
        for rec in batch
    }
    
def classify_all_candidates(records, taxonomy):
    taxonomy_prompt = build_taxonomy_prompt(taxonomy)
    batches = [records[i:i + TREND_BATCH_SIZE] for i in range(0, len(records), TREND_BATCH_SIZE)]

    all_results = {}

    with ThreadPoolExecutor(max_workers=TREND_WORKERS) as executor:
        future_to_idx = {
            executor.submit(route_batch, i, batch, taxonomy_prompt, taxonomy): i
            for i, batch in enumerate(batches)
        }

        for future in tqdm(as_completed(future_to_idx), total=len(future_to_idx), desc="Trend routing batches"):
            idx = future_to_idx[future]
            try:
                batch_result = future.result()
                all_results.update(batch_result)
            except Exception as e:
                print(f"⚠️ Batch {idx} failed: {e}")

    return all_results

def section_sort_key(sec_id):
    """
    Sort section IDs like sec_3_1, sec_3_2, sec_3_10 by numeric hierarchy.
    """
    nums = re.findall(r"\d+", str(sec_id or ""))
    return tuple(int(x) for x in nums)
# Aggregation and prompt construction


def aggregate_trend_data(records, routing, taxonomy):
    counts = defaultdict(lambda: defaultdict(int))
    total_by_year = defaultdict(int)
    assigned_ids_by_year_l2 = defaultdict(lambda: defaultdict(list))

    min_year = TREND_MIN_YEAR
    max_year = TREND_MAX_YEAR

    for rec in records:
        pid = rec["id"]
        year = rec.get("year")
        if year is None or year < min_year or year > max_year:
            continue

        result = routing.get(pid, {})
        target_l2 = result.get("target_l2", "EXCLUDE")

        if target_l2 == "EXCLUDE":
            continue

        if target_l2 not in taxonomy:
            continue

        counts[year][target_l2] += 1
        total_by_year[year] += 1
        assigned_ids_by_year_l2[year][target_l2].append(pid)

    years = list(range(min_year, max_year + 1))
    l2_ids = list(taxonomy.keys())

    table_rows = []
    for y in years:
        row = {
            "year": y,
            "total": total_by_year.get(y, 0)
        }
        for l2 in l2_ids:
            row[l2] = counts[y].get(l2, 0)
        table_rows.append(row)

    return {
        "years": years,
        "l2_ids": l2_ids,
        "table_rows": table_rows,
        "counts": counts,
        "total_by_year": dict(total_by_year),
        "assigned_ids_by_year_l2": assigned_ids_by_year_l2
    }

def export_trend_debug_stats(records, routing, agg, taxonomy):
    """
    Export raw/routed/excluded yearly statistics to debug whether trend shape
    comes from retrieval sampling or LLM routing.
    """
    raw_by_year = defaultdict(int)
    routed_by_year = defaultdict(int)
    excluded_by_year = defaultdict(int)
    invalid_by_year = defaultdict(int)

    min_year = TREND_MIN_YEAR
    max_year = TREND_MAX_YEAR

    for rec in records:
        year = rec.get("year")
        if year is None or year < min_year or year > max_year:
            continue

        raw_by_year[year] += 1

        pid = rec["id"]
        result = routing.get(pid, {})
        target_l2 = result.get("target_l2", "EXCLUDE")

        if target_l2 == "EXCLUDE":
            excluded_by_year[year] += 1
        elif target_l2 in taxonomy:
            routed_by_year[year] += 1
        else:
            invalid_by_year[year] += 1

    rows = []
    for year in range(min_year, max_year + 1):
        raw = raw_by_year.get(year, 0)
        routed = routed_by_year.get(year, 0)
        excluded = excluded_by_year.get(year, 0)
        invalid = invalid_by_year.get(year, 0)
        route_rate = routed / raw if raw else 0.0

        row = {
            "year": year,
            "raw_candidates": raw,
            "routed_method_papers": routed,
            "excluded": excluded,
            "invalid": invalid,
            "route_rate": round(route_rate, 4),
            "l2_counts": {
                taxonomy[l2]["title"]: agg["counts"][year].get(l2, 0)
                for l2 in agg["l2_ids"]
            },
            "assigned_ids_by_l2": {
                taxonomy[l2]["title"]: agg["assigned_ids_by_year_l2"][year].get(l2, [])
                for l2 in agg["l2_ids"]
            },
        }
        rows.append(row)

    out_path = os.path.join(FIGURE_DIR, "Figure_trend_year_debug.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print(f"🧪 Trend year debug saved to: {out_path}")
    print("========== TREND YEAR DEBUG ==========")
    for row in rows:
        print(
            f"{row['year']}: raw={row['raw_candidates']}, "
            f"routed={row['routed_method_papers']}, "
            f"excluded={row['excluded']}, "
            f"route_rate={row['route_rate']}"
        )
    print("======================================")

def find_observation(table_rows):
    if not table_rows:
        return "The topic-relevant literature shows sparse yearly coverage in the current retrieval set."

    nonzero_rows = [r for r in table_rows if r["total"] > 0]
    if not nonzero_rows:
        return "No topic-relevant papers were confidently assigned under the current taxonomy."

    peak = max(nonzero_rows, key=lambda r: r["total"])
    growth_pairs = []
    prev = None
    for row in table_rows:
        if prev is not None:
            growth_pairs.append((row["year"], row["total"] - prev["total"], prev["total"], row["total"]))
        prev = row

    if growth_pairs:
        best_growth = max(growth_pairs, key=lambda x: x[1])
        if best_growth[1] > 0:
            return (
                f"The largest year-over-year increase appears in {best_growth[0]}, "
                f"rising from {best_growth[2]} to {best_growth[3]} topic-relevant papers. "
                f"The peak yearly count occurs in {peak['year']} with {peak['total']} papers."
            )

    return f"The peak yearly count occurs in {peak['year']} with {peak['total']} topic-relevant papers."


def build_data_table_markdown(agg, taxonomy):
    l2_ids = agg["l2_ids"]
    header = ["Year", "Total"] + [short_section_name(taxonomy[l2]["title"]) for l2 in l2_ids]
    lines = []
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")

    for row in agg["table_rows"]:
        vals = [str(row["year"]), str(row["total"])]
        for l2 in l2_ids:
            vals.append(str(row.get(l2, 0)))
        lines.append("| " + " | ".join(vals) + " |")

    return "\n".join(lines)

def build_taxonomy_summary_for_prompt(taxonomy, agg):
    totals_by_l2 = {}
    for l2 in agg["l2_ids"]:
        totals_by_l2[l2] = sum(row.get(l2, 0) for row in agg["table_rows"])

    lines = []

    lines.append("Second-level Method categories for legend, stacked bars, and top category cards:")
    lines.append("The visible figure should show ONLY these second-level categories. Third-level sections are not visible figure categories.")

    for l2 in agg["l2_ids"]:
        info = taxonomy[l2]
        name = short_section_name(info["title"])
        desc = truncate_text(info.get("description", ""), 150)
        total = totals_by_l2[l2]
        lines.append(f"- {l2}: {name}. Total assigned papers: {total}. Description: {desc}")

    lines.append("")
    lines.append("Top category cards:")
    lines.append("Create one compact card for EVERY second-level Method category below, preserving exactly this order:")
    for l2 in agg["l2_ids"]:
        info = taxonomy[l2]
        name = short_section_name(info["title"])
        desc = truncate_text(info.get("description", ""), 110)
        total = totals_by_l2[l2]
        lines.append(f"- Card: {name}. Total assigned papers: {total}. Summary: {desc}")

    return "\n".join(lines)


def build_prompt_tendency(taxonomy, agg, total_candidates, routing):
    relevant_count = sum(row["total"] for row in agg["table_rows"])
    excluded_count = sum(1 for x in routing.values() if x.get("target_l2") == "EXCLUDE")

    observation = find_observation(agg["table_rows"])
    table_md = build_data_table_markdown(agg, taxonomy)
    taxonomy_summary = build_taxonomy_summary_for_prompt(taxonomy, agg)

    line_values = "\n".join(
        f"- {row['year']}: total line y-value = {row['total']}"
        for row in agg["table_rows"]
    )

    prompt_tendency = f"""
# Structured Figure Content: Method-Trend Statistical Infographic

## Figure Topic
Internal topic only: arXiv-submission-year distribution of topic-relevant papers across second-level categories in the retrieved survey corpus. Do not render this as visible title or subtitle text in the figure.

## Internal Data Notes for Rendering Logic Only
- Candidate pool: top {total_candidates} retrieved papers from the retrieval JSONL.
- Topic-relevant papers after filtering: {relevant_count}.
- Excluded papers: {excluded_count}.
- Each topic-relevant paper is assigned to at most one closest second-level category under Chapter 3.
- Third-level sections are used only as internal classification cues and must not appear as visible figure categories.
- The stacked bars show yearly counts by second-level category.
- The line plot shows the yearly total count of all topic-relevant papers after filtering.
- These notes are for internal rendering guidance only and must not be displayed as visible title text, subtitle text, or header text in the final figure.

## Main Chart Specification
- x-axis: arXiv submission year
- Y-axis: number of papers.
- Use stacked bars for second-level Method categories.
Overlay one prominent warm golden-yellow continuous line plot for yearly total topic-relevant paper count; every adjacent pair of yearly total markers must be visibly connected by a clear line segment.
- The line marker for each year must be placed at that year's total count and should visually sit at the top-center edge of the corresponding stacked bar, because the stacked-bar height equals the yearly total.
- The total line value must equal the sum of all stacked bar segments for the same year.
- Show numeric labels for the yearly total line.
- Show internal stack labels only when there is sufficient space.
- All internal stack labels must use solid black text.
- Do not use white, gray, colored, outlined, shadowed, or semi-transparent text for internal stack labels.
- If a stack segment is too small to hold a readable internal numeric label, omit that segment label.
- Use one consistent color per second-level Method category.
- Do not place an additional legend inside the chart area.

## Quantitative Data Table
{table_md}

## Exact Total-Line Values
{line_values}

## Method Category Semantics and Card Content
{taxonomy_summary}

## Observation Callout
{observation}

## Visual Emphasis
- The central chart should dominate the figure.
- The single global legend should include all second-level Method categories and the yearly total line.
- Create one compact top card for every second-level Method category, preserving the same order as the legend and stacked bars.
- Do not create any left-side counting-rule panel, routing-cue panel, taxonomy panel, or auxiliary explanation panel.
- Do not create any bottom summary panel or footer caption inside the figure.
- Keep all category descriptions short and visually secondary to the chart.
- Do not render any figure title, chart title, subtitle, candidate-pool note, relevant-count note, excluded-count note, or explanatory header sentence inside the final figure.
"""
    return prompt_tendency.strip()


def write_prompt_md(prompt_tendency):
    os.makedirs(FIGURE_DIR, exist_ok=True)
    full_prompt = PROMPT1 + "\n\n" + prompt_tendency + "\n\n" + PROMPT2

    with open(OUTPUT_MD_PATH, "w", encoding="utf-8") as f:
        f.write(full_prompt)

    print(f"🎉 Trend figure prompt saved to: {OUTPUT_MD_PATH}")


def generate_trend_tex(taxonomy):
    os.makedirs(FIGURE_DIR, exist_ok=True)

    caption = (
        "Distribution of topic-relevant papers by arXiv submission year across second-level categories in the retrieved survey corpus. "
        "Stacked bars show the yearly counts of papers assigned to each closest second-level category, and the overlaid line shows the yearly total. "
        "Benchmark, dataset, evaluation, and method papers are included when they are clearly relevant to the surveyed topic."
    )

    folder_name = os.path.basename(GLOBAL_OUTPUT_DIR)

    tex_content = (
        "\\begin{figure*}[t]\n"
        "    \\centering\n"
        f"    \\includegraphics[width=\\textwidth]{{{folder_name}/figure/Figure_trend.png}}\n"
        f"    \\caption{{{escape_latex(caption)}}}\n"
        "    \\label{fig:method_trend_statistics}\n"
        "\\end{figure*}\n"
    )

    with open(OUTPUT_TEX_PATH, "w", encoding="utf-8") as f:
        f.write(tex_content)

    print(f"🎉 Trend figure LaTeX reference saved to: {OUTPUT_TEX_PATH}")

def main():
    os.makedirs(FIGURE_DIR, exist_ok=True)

    print("📌 Loading Method taxonomy from outline...")
    taxonomy = load_method_taxonomy()
    print(f"✅ Loaded {len(taxonomy)} second-level Method categories.")

    print("📌 Loading retrieval candidates...")
    records = load_retrieval_candidates(max_papers=TREND_TOP_K)
    if not records:
        raise RuntimeError("No retrieval candidates loaded.")

    print("📌 Routing papers to second-level Method categories...")
    routing = classify_all_candidates(records, taxonomy)

    debug_payload = {
        "retrieval_jsonl": GLOBAL_RETRIEVAL_RESULTS_PATH,
        "outline_config": GLOBAL_INPUT_CONFIG_PATH,
        "trend_top_k": TREND_TOP_K,
        "batch_size": TREND_BATCH_SIZE,
        "workers": TREND_WORKERS,
        "taxonomy": taxonomy,
        "routing": routing,
    }

    with open(OUTPUT_ROUTING_DEBUG_PATH, "w", encoding="utf-8") as f:
        json.dump(debug_payload, f, indent=2, ensure_ascii=False)

    print(f"📝 Routing debug saved to: {OUTPUT_ROUTING_DEBUG_PATH}")

    print("📌 Aggregating yearly trend data...")
    agg = aggregate_trend_data(records, routing, taxonomy)
    export_trend_debug_stats(records, routing, agg, taxonomy)
    prompt_tendency = build_prompt_tendency(
        taxonomy=taxonomy,
        agg=agg,
        total_candidates=len(records),
        routing=routing
    )

    write_prompt_md(prompt_tendency)
    generate_trend_tex(taxonomy)

    print("✅ Trend figure prompt generation completed.")


if __name__ == "__main__":
    main()
