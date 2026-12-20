"""Judge manuscript artifact reliability from sampled page images."""

from __future__ import annotations

import argparse
import base64
import json
import re
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import TOPIC_TITLES, api_result_dir_name, check_output, save_result
from .judge import _json_unescape_string, extract_first_json_object, request_judgment
from .prepare import page_images

DIMENSIONS = [
    "Citation and Reference Presentation Integrity",
    "Figure/Table Quality and Textual Integration",
    "Layout and Formatting Professionalism",
    "Manuscript Component Completeness",
]

DIAGNOSTIC_FIELDS = [
    "citation_reference_presentation_errors",
    "figure_table_artifact_issues",
    "layout_formatting_defects",
    "missing_manuscript_components",
    "visual_readability_problems",
]

DIAGNOSTIC_LEVELS = {"none", "mild", "moderate", "severe"}


MAR_JUDGE_PROMPT = """You are an expert reviewer evaluating the visible artifact quality of an anonymous academic survey manuscript.

You will be given page-level PNG images rendered from one survey PDF. Evaluate only visible manuscript artifact quality. Do not evaluate scientific correctness, citation support, taxonomy quality, writing depth, novelty, or research-space coverage. Do not infer or reward the generating method.

Use only the supplied page images. Do not use external knowledge. Do not reward document length, page count, citation count, figure count, visual ornament, or a generally polished first impression.

Topic:
{topic}

QWEN CALIBRATION VERSION: 20260726-v3

STRICT EVIDENCE-GATED CALIBRATION
Use the full 1-5 scale for each dimension. Start at 3 when the visible function is competently present.
5 = Visually excellent and close to submission-ready for this dimension. At least roughly 90% of applicable inspected pages must show stable, professional, clear quality, all necessary components for the dimension must be present, and there must be no material or recurring defect. A few attractive pages, a polished first page, document length, or the mere presence of figures is never enough.
4 = Strong and professional overall, with identifiable minor or localized defects that do not substantially harm use.
3 = Adequate and readable, but recurring or material presentation problems require revision.
2 = Weak; serious defects substantially reduce readability, traceability, integration, or completeness.
1 = Failed, absent, or unusable for the dimension.

A 5 rationale must identify representative early, middle, late, visual, and ending/reference page regions as applicable, name the strongest checked counterexample, and explain why it is negligible. If the input does not permit that audit, do not award 5. When relevant, a severe diagnostic caps the corresponding score at 2, a moderate recurring diagnostic caps it at 3, and a mild recurring diagnostic caps it at 4. Scores and diagnostics must be consistent. Do not force score differences between manuscripts and never tune scores to an expected method ranking.

MANDATORY VISUAL AUDIT
Inspect the first page/front matter, representative early, middle, and late body pages, pages containing figures or tables, and the reference/ending pages when supplied. Look actively for counterexamples: unreadable text, clipping, overflow, duplicated or broken headings, inconsistent typography, malformed citations, low-resolution figures, cramped tables, excessive blank space, orphaned captions, missing components, and unfinished fragments. Each rationale must cite representative page numbers and state both the strongest evidence and the most important limitation. If assigning 5, state which page regions were checked and why any observed imperfection is negligible. If pages are sampled, judge only visible pages and state that limitation.

OBJECTIVE HARD CAPS
Apply every relevant cap and use the lowest applicable maximum:
- Citation/reference presentation: if many visible reference entries omit essential scholarly metadata such as authors and year or venue/link, or if recurring entries are title-only, the score is at most 3; when this dominates the reference list, it is at most 2. Repeated undefined markers, broken entries, or unreadable wrapping also cap it at 3 or 2 according to severity.
- Figure/table quality: for a substantial technical survey whose architectures, taxonomies, benchmarks, or method comparisons visibly call for synthesis aids, complete absence of meaningful figures and tables caps the score at 2. Decorative visuals or raw counts without comparative value do not satisfy the dimension. Recurring unreadable, clipped, orphaned, or unreferenced visuals cap it at 3; widespread defects cap it at 2.
- Layout: systematic duplicate headings, repeated title blocks, broken hierarchy, overflow, clipping, or assembly artifacts across many pages cap the score at 2. A recurring but less severe pattern caps it at 3; a localized issue caps it at 4.
- Component completeness: absence of one essential manuscript component such as an abstract/summary, substantive conclusion, or references caps the score at 3. Absence of multiple essential components, an abrupt ending, placeholders, or clearly incomplete front/back matter caps it at 2. Missing keywords alone is minor and caps at 4 only when keywords are expected by the visible format.
- Any stated diagnostic and score must agree. A severe defect cannot coexist with 4 or 5 in the affected dimension; a moderate recurring defect cannot coexist with 4 or 5. If the rationale says one essential component is missing, Component Completeness cannot exceed 3; if it says multiple essential components are missing, it cannot exceed 2.

NECESSARY CONDITIONS FOR 5
- Citation/reference integrity: body citations and representative entries throughout the reference pages are consistently readable, traceable, and visibly complete. Before awarding 4 or 5, transcribe visible author, year, and venue/link tokens from at least three representative entries; never infer that metadata is present from spacing or citation style.
- Figure/table quality: meaningful visuals are legible, captioned, numbered, referenced in nearby prose, and provide genuine synthesis or comparison.
- Layout: at least roughly 90% of inspected pages are visually stable, professional, and clear, with consistent hierarchy and no recurring artifact. Before awarding 4 or 5, transcribe representative heading number/title pairs from at least three early/middle/late pages and explicitly check whether a full numbered heading is printed twice.
- Component completeness: title/front matter, abstract or clearly separated summary, introduction, substantive body, conclusion or outlook, and references are all visibly present and finished. A title followed directly by Introduction is not an abstract. Name the pages on which the abstract/summary and conclusion/outlook are visibly present.

Evaluate these four dimensions independently with integer scores from 1 to 5.

1. Citation and Reference Presentation Integrity
Evaluate visible in-text citation presentation and the reference list for readability, consistency, completeness of visible entries, and traceability.
5: Citations and references are consistently readable and professionally formatted throughout the inspected body and reference pages, with no undefined markers, visibly broken entries, or material inconsistency.
4: Presentation is reliable overall, with a few localized spacing, style, wrapping, or consistency issues.
3: Citations and references remain usable but show recurring inconsistency, awkward wrapping, weak traceability, or several visibly incomplete entries.
2: Serious missing, undefined, broken, or unreadable citation/reference presentation is common.
1: Citations or references are absent, largely unreadable, or unusable.
Do not judge whether a citation scientifically supports its claim.

2. Figure/Table Quality and Textual Integration
Evaluate whether meaningful figures and tables are readable, captioned, numbered, placed appropriately, and visibly linked to nearby discussion.
5: Applicable figures/tables are consistently crisp, legible, well-sized, professionally captioned and numbered, and clearly integrated with the text; no material clipping, overlap, or orphaning is visible.
4: Strong overall, with a few localized readability, sizing, placement, caption, or linkage issues.
3: Figures/tables are useful but recurring problems in legibility, density, captioning, numbering, placement, or textual integration require revision.
2: Most visual elements are hard to read, poorly formatted, weakly connected, or substantially clipped.
1: Meaningful figures/tables are absent where the manuscript visibly depends on them, or supplied visual elements are unusable.
Do not award 5 solely because many figures or tables are present.

3. Layout and Formatting Professionalism
Evaluate page geometry, headings, spacing, typography, columns, equations, tables, alignment, overflow, consistency, and visual stability.
5: The inspected pages show stable, publication-quality academic layout with consistent typography and hierarchy, strong readability, and no material visual defect.
4: Layout is professional overall, with only minor localized defects such as uneven spacing, isolated dense pages, or small alignment inconsistencies.
3: Readable, but recurring crowding, sparse pages, unstable hierarchy, awkward page breaks, inconsistent formatting, or small text requires revision.
2: Layout defects substantially affect readability or visual coherence.
1: The manuscript is visually broken or not usable as an academic paper.

4. Manuscript Component Completeness
Evaluate visible presence and completion of expected survey components: title/front matter, abstract or summary, introduction, substantive body, conclusion or outlook, and references.
5: All major components are visibly present, internally complete, and professionally terminated; no unfinished placeholder, abrupt ending, or materially missing component is evident.
4: The manuscript is essentially complete, with a minor omission or localized incomplete presentation.
3: Several major components are present, but one material component is missing, thin, abruptly terminated, or visibly unfinished.
2: Multiple essential components are missing or the output resembles a partial draft.
1: Most essential components are absent.

OUTPUT REQUIREMENTS
Return only valid JSON with no markdown or extra explanation. Each rationale should be concise but evidence-based, include representative page numbers, state the strongest positive evidence and most important limitation, and identify any active cap. Scores must be integers from 1 to 5. mar_raw_20 must equal the sum of the four scores. Diagnostic values must be exactly one of: none, mild, moderate, severe.

Return this exact schema:
{
  "MAR": {
    "Citation and Reference Presentation Integrity": {"score": 0, "rationale": ""},
    "Figure/Table Quality and Textual Integration": {"score": 0, "rationale": ""},
    "Layout and Formatting Professionalism": {"score": 0, "rationale": ""},
    "Manuscript Component Completeness": {"score": 0, "rationale": ""}
  },
  "mar_raw_20": 0,
  "diagnostics": {
    "citation_reference_presentation_errors": "none | mild | moderate | severe",
    "figure_table_artifact_issues": "none | mild | moderate | severe",
    "layout_formatting_defects": "none | mild | moderate | severe",
    "missing_manuscript_components": "none | mild | moderate | severe",
    "visual_readability_problems": "none | mild | moderate | severe",
    "duplicate_heading_or_layout_pattern": "none | mild | moderate | severe",
    "incomplete_reference_metadata": "none | mild | moderate | severe"
  },
  "applied_score_caps": ["dimension: cap and visible trigger"],
  "overall_assessment": "State the most consequential visible strengths/defects and every cap applied."
}

PNG page images:
"""


class MARError(RuntimeError):
    pass


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def png_dir_for(args: argparse.Namespace, topic_id: str) -> Path:
    return Path(args.cache_root) / args.method / "png" / topic_id


def result_path_for(args: argparse.Namespace, topic_id: str) -> Path:
    return Path(args.results_root) / args.method / "mar" / api_result_dir_name(args.api_mode) / f"{topic_id}.json"


def discover_topic_ids(args: argparse.Namespace) -> List[str]:
    png_root = Path(args.cache_root) / args.method / "png"
    if not png_root.exists():
        raise FileNotFoundError(f"PNG root not found: {png_root}")
    topic_ids = []
    for path in sorted(png_root.iterdir()):
        if path.is_dir() and re.fullmatch(r"\d{3}", path.name):
            if any(path.glob("*.png")):
                topic_ids.append(path.name)
    return topic_ids


def sample_pages_for_mar(
    pages: List[Any],
    max_pages: int = 50,
    strategy: str = "uniform",
) -> Tuple[List[Any], Dict[str, Any]]:
    if max_pages <= 0:
        raise ValueError("--max-pages must be positive")
    if strategy != "uniform":
        raise ValueError(f"Unsupported page sampling strategy: {strategy}")

    num_pages = len(pages)
    front_pages = int(max_pages * 0.20)
    back_pages = int(max_pages * 0.10)
    middle_pages = max_pages - front_pages - back_pages

    if num_pages <= max_pages:
        selected_indices = list(range(num_pages))
        return list(pages), {
            "total_pages": num_pages,
            "selected_pages": len(selected_indices),
            "max_pages": max_pages,
            "front_ratio": 0.20,
            "back_ratio": 0.10,
            "front_pages": front_pages,
            "back_pages": back_pages,
            "middle_pages": middle_pages,
            "strategy": strategy,
            "sampled": False,
            "selected_page_numbers_1based": [i + 1 for i in selected_indices],
        }

    front = list(range(min(front_pages, num_pages)))
    back_start = max(0, num_pages - back_pages)
    back = list(range(back_start, num_pages))
    fixed = set(front) | set(back)
    middle_pool = [i for i in range(num_pages) if i not in fixed]

    if middle_pages <= 0:
        middle = []
    elif len(middle_pool) <= middle_pages:
        middle = list(middle_pool)
    elif middle_pages == 1:
        middle = [middle_pool[round((len(middle_pool) - 1) / 2)]]
    else:
        positions = [round(i * (len(middle_pool) - 1) / (middle_pages - 1)) for i in range(middle_pages)]
        middle = [middle_pool[pos] for pos in positions]

    selected_indices = sorted(set(front + middle + back))
    if len(selected_indices) > max_pages:
        selected_indices = selected_indices[:max_pages]
    selected_pages = [pages[i] for i in selected_indices]
    return selected_pages, {
        "total_pages": num_pages,
        "selected_pages": len(selected_pages),
        "max_pages": max_pages,
        "front_ratio": 0.20,
        "back_ratio": 0.10,
        "front_pages": front_pages,
        "back_pages": back_pages,
        "middle_pages": middle_pages,
        "strategy": strategy,
        "sampled": True,
        "selected_page_numbers_1based": [i + 1 for i in selected_indices],
    }


def encode_png_data_url(path: Path) -> str:
    # Normalize image bytes in memory before sending them to vLLM. Some PNGs
    # produced by PDF renderers are valid for PIL but trigger backend decoder
    # failures in multimodal serving. Re-encoding preserves pixels and avoids
    # mutating the cached PNG files on disk.
    try:
        from PIL import Image

        with Image.open(path) as image:
            image = image.convert("RGB")
            buffer = BytesIO()
            image.save(buffer, format="PNG", optimize=True)
            raw = buffer.getvalue()
    except Exception:
        raw = path.read_bytes()
    data = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{data}"


def build_mar_prompt(topic: str) -> str:
    return MAR_JUDGE_PROMPT.replace("{topic}", topic)


def build_multimodal_content(prompt: str, pages: List[Path]) -> List[Dict[str, Any]]:
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    for page in pages:
        content.append({"type": "text", "text": f"Page image: {page.name}"})
        content.append({"type": "image_url", "image_url": {"url": encode_png_data_url(page)}})
    return content


def parse_mar_loose_response(response: str) -> Optional[Dict[str, Any]]:
    """Recover common MAR JSON mistakes from local multimodal judges.

    Some models place mar_raw_20/diagnostics inside the MAR object or miss one
    closing brace. For MAR we can safely recover because dimension names are
    fixed and scores are scalar integers.
    """
    text = response.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    mar: Dict[str, Dict[str, Any]] = {}
    for dim in DIMENSIONS:
        pattern = (
            r'"' + re.escape(dim) + r'"\s*:\s*\{\s*'
            r'"score"\s*:\s*(\d+)\s*,\s*'
            r'"rationale"\s*:\s*"((?:\\.|[^"\\])*)"'
        )
        match = re.search(pattern, text, flags=re.S)
        if not match:
            return None
        mar[dim] = {
            "score": int(match.group(1)),
            "rationale": _json_unescape_string(match.group(2)),
        }
    diagnostics: Dict[str, str] = {}
    for field in DIAGNOSTIC_FIELDS:
        match = re.search(r'"' + re.escape(field) + r'"\s*:\s*"([^"]+)"', text)
        if match:
            diagnostics[field] = match.group(1)
    raw_match = re.search(r'"mar_raw_20"\s*:\s*(\d+)', text)
    overall_match = re.search(r'"overall_assessment"\s*:\s*"((?:\\.|[^"\\])*)"', text, flags=re.S)
    return {
        "MAR": mar,
        "mar_raw_20": int(raw_match.group(1)) if raw_match else sum(item["score"] for item in mar.values()),
        "diagnostics": diagnostics,
        "overall_assessment": _json_unescape_string(overall_match.group(1)) if overall_match else "",
    }


def parse_llm_json_response(response: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    text = response.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text), None
    except Exception as exc1:
        obj = extract_first_json_object(response)
        if obj:
            try:
                return json.loads(obj), None
            except Exception as exc2:
                loose = parse_mar_loose_response(response)
                if loose is not None:
                    return loose, None
                return None, f"JSON parse failed: {exc1}; extracted object parse failed: {exc2}"
        loose = parse_mar_loose_response(response)
        if loose is not None:
            return loose, None
        return None, f"JSON parse failed: {exc1}"


def validate_scores(parsed: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    warnings: List[str] = []
    mar = parsed.get("MAR")
    if not isinstance(mar, dict):
        raise MARError("LLM output missing MAR object")
    total = 0
    normalized_mar: Dict[str, Dict[str, Any]] = {}
    for dim in DIMENSIONS:
        item = mar.get(dim, {})
        if not isinstance(item, dict):
            item = {}
        score = item.get("score", 1)
        try:
            score_int = int(score)
        except Exception:
            score_int = 1
            warnings.append(f"Invalid score for {dim}; coerced to 1")
        if score_int < 1 or score_int > 5:
            warnings.append(f"Score for {dim} out of range; clipped to 1-5")
            score_int = max(1, min(5, score_int))
        normalized_mar[dim] = {"score": score_int, "rationale": str(item.get("rationale", ""))}
        total += score_int
    parsed["MAR"] = normalized_mar
    if parsed.get("mar_raw_20") != total:
        warnings.append("mar_raw_20 did not equal sum of dimension scores; recomputed locally")
    parsed["mar_raw_20"] = total
    diagnostics = parsed.get("diagnostics")
    if not isinstance(diagnostics, dict):
        diagnostics = {}
    normalized_diag = {}
    for field in DIAGNOSTIC_FIELDS:
        value = str(diagnostics.get(field, "none")).strip().lower()
        if value not in DIAGNOSTIC_LEVELS:
            warnings.append(f"Invalid diagnostic level for {field}; set to none")
            value = "none"
        normalized_diag[field] = value
    parsed["diagnostics"] = normalized_diag
    parsed["overall_assessment"] = str(parsed.get("overall_assessment", ""))
    return parsed, warnings


def make_result_base(args: argparse.Namespace, topic_id: str, topic: str, png_dir: Path, pages: List[Path], page_sampling: Dict[str, Any], model_name: str = "") -> Dict[str, Any]:
    return {
        "method": args.method,
        "topic_id": topic_id,
        "topic": topic,
        "metric": "MAR",
        "evaluated_at": now_iso(),
        "input_png_dir": str(png_dir),
        "num_pages": page_sampling.get("total_pages", len(pages)),
        "num_pages_sent_to_llm": page_sampling.get("selected_pages", len(pages)),
        "page_sampling": page_sampling,
        "model_name": model_name,
        "api_mode": args.api_mode,
        "scores": {},
        "mar_raw_20": None,
        "diagnostics": {},
        "overall_assessment": "",
        "warnings": [],
        "status": "unknown",
    }


def evaluate_topic(args: argparse.Namespace, topic_id: str, topics: Dict[str, str]) -> Dict[str, Any]:
    topic_id = str(topic_id).zfill(3)
    topic = topics.get(topic_id, f"Topic {topic_id}")
    png_dir = png_dir_for(args, topic_id)
    result_path = result_path_for(args, topic_id)
    check_output(result_path, args.overwrite)
    pdf_path = args.pdf or args.root / "eval_inputs" / args.method / f"{topic_id}.pdf"
    all_pages = page_images(pdf_path, png_dir, args.settings["llm_api"].get("api_off", {}), overwrite=args.overwrite)
    pages, page_sampling_info = sample_pages_for_mar(
        all_pages,
        max_pages=args.max_pages,
        strategy="uniform",
    )
    result = make_result_base(args, topic_id, topic, png_dir, pages, page_sampling_info)
    raw_response, model_name, api_config_key = request_judgment(
        build_multimodal_content(build_mar_prompt(topic), pages),
        args.settings, args.api_mode, args.model_name,
    )
    parsed, parse_error = parse_llm_json_response(raw_response)
    result["model_name"] = model_name
    result["api_config_key"] = api_config_key
    if parsed is None:
        raise MARError(parse_error or "Empty judge response")
    parsed, warnings = validate_scores(parsed)
    result.update(
        {
            "scores": parsed["MAR"],
            "mar_raw_20": parsed["mar_raw_20"],
            "diagnostics": parsed["diagnostics"],
            "overall_assessment": parsed.get("overall_assessment", ""),
            "warnings": warnings,
            "status": "success",
        }
    )
    save_result(result_path, result, overwrite=args.overwrite)
    return result


def run(args: argparse.Namespace) -> None:
    args.cache_root = args.cache_root or args.root / "eval_cache"
    args.results_root = args.results_root or args.root / "results"
    topic_ids = discover_topic_ids(args) if args.all else [args.topic_id]
    if not topic_ids:
        raise SystemExit(f"No topics found for {args.method}.")
    outputs = []
    for topic_id in topic_ids:
        try:
            result = evaluate_topic(args, topic_id, TOPIC_TITLES)
        except Exception as exc:
            outputs.append({"topic_id": topic_id, "status": "failed", "error": str(exc)})
            continue
        outputs.append(
            {
                "topic_id": topic_id,
                "status": result.get("status"),
                "result": str(result_path_for(args, topic_id)),
                "model_name": result.get("model_name"),
                "mar_raw_20": result.get("mar_raw_20"),
            }
        )
    print(json.dumps(outputs[0] if len(outputs) == 1 else outputs, ensure_ascii=False))
    if not outputs or any(row["status"] != "success" for row in outputs):
        raise SystemExit(1)
