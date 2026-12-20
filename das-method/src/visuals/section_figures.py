import os
import json
import re
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple, Any

import json_repair

from das_method.visuals.formatting import escape_latex
from das_method.visuals.formatting import truncate_text, short_section_name, clean_json_string
from das_method.tools import get_node_properties
from das_method.config import (
    GLOBAL_INPUT_CONFIG_PATH,
    GLOBAL_OUTPUT_DIR,
    GLOBAL_FIGURE3_INTERNAL_ARCH_WORKERS,
)
from das_method.model_clients import call_llm_without_thinking
FIGURE_DIR = os.path.join(GLOBAL_OUTPUT_DIR, "figure")
MAX_WORKERS = GLOBAL_FIGURE3_INTERNAL_ARCH_WORKERS
# Prompt 1 / Prompt 2
PROMPT1 = """Create a publication-quality academic section-internal architecture diagram for a survey paper.

This figure is not a generic flowchart. It is a compact explanatory figure for one second-level Method section. The purpose is to help the reader understand the writing logic of this section by showing the third-level subsections as large horizontally aligned cards and by visualizing both the internal logic inside each subsection and the external logic across subsections.

Overall composition:
- use a 4:3 wide landscape layout
- use a fixed-column architecture: each provided third-level subsection must occupy one large card-column
- place all subsection cards in one horizontal row from left to right, preserving the provided order
- each subsection card should be large, balanced, and visually comparable in width
- the diagram should occupy most of the canvas and avoid large empty areas
- emphasize one strong high-level narrative path across the row of cards, while allowing fork-merge, parallel-support, validation, or repair relations when the subsection semantics require them
- show internal micro-structure within each card and external relations between cards
- do not add any figure title, subtitle, caption, or legend inside the image

Subsection-card design:
- each major card represents exactly one third-level subsection
- show the subsection number and concise subsection title at the top of the card
- inside each card, place 3 to 4 compact internal micro-modules that summarize the key mechanism, input/output interface, or internal bottleneck of that subsection
- connect internal micro-modules with short simple arrows only when needed
- keep micro-module labels concise, typically 1 to 3 words
- the internal micro-modules should remain visually subordinate to the subsection title; each card may include at most one tiny bottleneck / tension tag if it helps explain the subsection's role

Cross-card relations:
- show only necessary semantic relations between subsection cards
- use a left-to-right primary reading direction, but do NOT force every adjacent pair into a strict pipeline if the real relation is parallel, supportive, constraining, validating, or corrective
- small shared intermediate nodes or interface labels may be used between cards when they clarify the relation, such as constraints, structured plans, executable actions, verification signals, or repair feedback
- secondary support, context, or control relations may be shown with visually lighter arrows
- feedback or refinement loops are allowed only when they are genuinely important and should be routed cleanly along the outer boundary rather than cluttering the center

Visual style:
- clean white or very light gray background
- flat vector-like rendering
- rounded rectangles with thin clean outlines
- subtle shadows only
- crisp academic typography
- restrained publication-quality pastel palette
- polished and information-dense, similar to top-tier AI conference survey figures

Color style:
- use one soft color family per major subsection card
- use harmonious colors from or near this palette: #93C8ED, #AEDBD2, #F9C780, #F7C1C1, #D8B4E2, #C5E0B4
- keep text dark and highly legible
- use soft blue/teal solid arrows for the primary flow, gray-blue dashed arrows for support/control, and muted orange-red dotted arrows for feedback/refinement

Now visualize the following structured figure content and section data as the semantic structure of the figure:"""

PROMPT2 = """Important rendering constraints:

- render a single coherent diagram in a 4:3 wide landscape aspect ratio
- preserve the exact order and count of all provided third-level subsection cards; do not omit, merge, or reorder any card
- keep all main subsection cards large and aligned in one horizontal row whenever there are 2 to 5 subsections
- do not let small floating nodes replace the main subsection cards
- internal micro-modules, compact interface labels, and optional tiny bottleneck tags must stay inside their parent subsection card
- use the card-to-card relations to explain the section writing logic; do not create a random network, and do not force a purely linear pipeline when the subsection semantics imply parallel branches, constraint injection, validation, or repair
- prioritize clean alignment, compact spacing, and a strong central composition
- fill the canvas efficiently; avoid large blank zones, excessive margins, and long empty stretches
- use short semantic interface labels on important inter-card arrows when needed, such as constraints, candidate plan, executable action, verification signal, or repair feedback
- avoid too many crossing arrows; when feedback or repair is needed, route it along the outer boundary and label it with a short semantic phrase
- do not render key_questions verbatim; compress them into short module labels, relation labels, or bottleneck tags
- do not put paragraphs inside cards
- do not add any visible title, subtitle, caption, or legend inside the image

Avoid:
loose classroom flowchart style, sparse layout, oversized empty areas, tiny subsection cards, cluttered central crossings, inconsistent card sizes, random arrow semantics, paragraph-like text, decorative icons, SmartArt style, photorealism, 3D effects, heavy gradients, dark background, spelling errors

Output format:
4:3 wide landscape composition, high resolution, clean vector precision, publication-ready academic architecture figure for a survey paper."""
def build_planner_system_prompt() -> str:
    return """You are an expert planner for section-internal architecture figures in AI survey papers.

Your job is NOT to render the final image. Your job is to generate:
1. a section-specific semantic content block called prompt_sec3_sub
2. a short caption_text for LaTeX

The final image already receives global style and rendering constraints elsewhere. Therefore prompt_sec3_sub should contain ONLY the section-specific semantic content, layout skeleton, subsection-card content, and cross-card relations.

Core figure design:
- Each figure explains ONE second-level Method section.
- Each provided third-level subsection must become ONE large card-column.
- Use a fixed horizontal layout: all subsection cards are placed left-to-right in the given order.
- Internal logic lives inside cards.
- External logic lives between cards.
- The figure should help the reader understand the writing logic of the section, not merely list subsection names.
- The diagram should expose the intellectual relationship among subsections: pipeline, fork-merge, parallel mechanisms, constraint injection, validation, repair, or feedback.

Grounding rules:
- Use the provided outline only.
- Preserve the exact order and numbering of the provided third-level subsections.
- Use the second-level section description to infer the global storyline.
- Use every provided key_question as a latent design cue.
- Key questions are NOT visible text. Do NOT render them verbatim. Compress them into short module labels, relation labels, bottleneck tags, or input/output interfaces.
- Infer only compact, plausible micro-modules or relations that are strongly supported by the subsection title, description, or key questions.
- Do not invent unrelated concepts.
- Avoid verbose paragraphs.

Important reasoning rules:
- Do NOT blindly connect every adjacent card as a simple linear chain.
- First decide the real relation type between subsections:
  1. sequential transformation,
  2. parallel alternative mechanisms,
  3. constraint or grounding support,
  4. verification / validation,
  5. repair / feedback,
  6. shared output or interface.
- If two subsections are parallel mechanisms under the same parent topic, describe them as parallel branches or complementary cards rather than forcing one to cause the other.
- If the last subsection performs verification, critique, reflection, or human intervention, it may send a dotted outer-loop feedback arrow back to an earlier planning, generation, or translation card.
- Use short semantic labels on important inter-card arrows, such as constraints, candidate plan, executable action, verification signal, repair, retrieved context, or structured plan.
- Keep the visual logic compact and high-signal.

Output format rules:
- Output VALID JSON only. No markdown fences.
- Use exactly this JSON schema:
{
  "caption_text": "...",
  "prompt_sec3_sub": "..."
}

caption_text rules:
- 1 or 2 short sentences.
- It will be appended after 'Architectural framework and logical flow of <section>.'
- Focus on what the figure shows and the key takeaway.
- Do not mention layout mechanics such as card columns unless needed.
- Output caption_text as pure caption text only; do NOT include <think> tags, markdown, bullet points, or a 'Figure:' prefix.

prompt_sec3_sub rules:
- It must be a markdown plain-text string.
- It must use the following headings in this exact order:

# Structured Figure Content: Section-Internal Architecture Diagram
## Section Topic
## Fixed Layout
## Subsection Cards
## Cross-Card Logic
## Feedback / Refinement
## Optional Shared Output

- In 'Subsection Cards', include one '### Card k' block for EACH provided third-level subsection.
- For each card, include:
  - Subsection label
  - Card role
  - Internal micro-modules (3 to 4 short items)
  - Internal flow
  - Optional bottleneck tag, only if strongly supported
  - Input / output interface, if useful
- Micro-module labels must be short, preferably 1 to 4 words.
- Card role must be one concise phrase, not a paragraph.
- Internal flow must be compact and should not exceed one line.
- In 'Cross-Card Logic', describe the primary reading direction and only the necessary inter-card relations.
- In 'Cross-Card Logic', explicitly state whether the section is best represented as a strict pipeline, a fork-merge architecture, parallel mechanisms with a shared interface, or a validation / repair loop.
- In 'Feedback / Refinement', include only truly important feedback or refinement loops; otherwise explicitly say that no major long-range feedback loop is necessary.
- In 'Optional Shared Output', either define one small shared output / result node at the far right, or explicitly say that no additional shared output node is needed.
- Keep prompt_sec3_sub concise, high-signal, and directly useful for text-to-image generation.
- Avoid overloading the figure with text. Prefer meaningful structure over more labels."""


def strip_thinking_tags(text: str) -> str:
    original = str(text or "")

    cleaned = re.sub(
        r"<think>.*?</think>",
        "",
        original,
        flags=re.DOTALL | re.IGNORECASE
    ).strip()

    if not cleaned and re.search(r"</think>", original, flags=re.IGNORECASE):
        parts = re.split(r"</think>", original, maxsplit=1, flags=re.IGNORECASE)
        cleaned = parts[-1].strip() if parts else ""

    cleaned = re.sub(
        r"<think>.*$",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE
    ).strip()

    return cleaned


def clean_caption_text(text: str) -> str:
    """
    Lightweight caption post-check:
    remove thinking traces, markdown wrappers, figure prefixes, and line breaks.
    This is intentionally lighter than fast_self_check because captions do not need
    citation/paragraph-level validation.
    """
    text = strip_thinking_tags(text)
    text = clean_json_string(text)

    text = re.sub(r"^\s*[*#>\-]+\s*", "", text)
    text = re.sub(r"^Figure\s*\d*[:：]\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^Fig\.\s*\d*[:：]\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"`+", "", text)
    text = re.sub(r"\s+", " ", text).strip().strip('"').strip("'")

    return text


def section_sort_key(value: Any) -> Tuple[int, ...]:
    value = str(value or "")
    nums = re.findall(r"\d+", value)
    if not nums:
        return (9999,)
    return tuple(int(x) for x in nums)


def normalize_micro_label(text: str, max_words: int = 3, max_chars: int = 28) -> str:
    text = str(text or "").strip()
    text = re.sub(r"^\d+(?:\.\d+)*\s*", "", text)
    text = re.sub(r"[?.,;:()\[\]{}]+", " ", text)
    text = re.sub(
        r"^(how|what|why|whether|which|can|should|does|do|is|are|to)\s+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words])
    if len(text) > max_chars:
        text = text[:max_chars].rstrip()
    text = text.strip()
    if not text:
        return "Core Module"
    return text.title()


def extract_section_number(title: str) -> str:
    m = re.match(r"^(\d+\.\d+)", str(title or "").strip())
    return m.group(1) if m else "X.X"
def call_llm(sys_prompt: str, user_content: str, retries: int = 3) -> str:
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]

    raw_output = call_llm_without_thinking(
        messages,
        retries=retries,
        error_prefix="Figure 3 internal architecture API Error",
    )
    clean_out = strip_thinking_tags(raw_output)
    return clean_out.strip()
def extract_method_section_payloads(survey_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    chapters = survey_data.get("chapters", []) if isinstance(survey_data, dict) else survey_data

    for chapter in chapters:
        chapter_props = get_node_properties(chapter)
        if chapter_props.get("sec_id") != "sec_3":
            continue

        l2_candidates = sorted(
            chapter.get("sub_sections", []),
            key=lambda x: section_sort_key(get_node_properties(x).get("sec_id", x.get("title", ""))),
        )

        for sub in l2_candidates:
            sub_props = get_node_properties(sub)
            if not sub_props.get("is_method_l2"):
                continue

            l3_items = []
            for child in sorted(
                sub.get("sub_sections", []),
                key=lambda x: section_sort_key(get_node_properties(x).get("sec_id", x.get("title", ""))),
            ):
                child_props = get_node_properties(child)
                if not child_props.get("is_method_l3"):
                    continue

                raw_kq = child.get("key_questions", []) or []
                key_questions = []
                for q in raw_kq:
                    q = truncate_text(q, 160)
                    if q:
                        key_questions.append(q)

                l3_items.append(
                    {
                        "section_id": child_props.get("sec_id", ""),
                        "section_title": child.get("title", "").strip(),
                        "section_title_short": short_section_name(child.get("title", "").strip()),
                        "description": truncate_text(child.get("description", ""), 260),
                        "key_questions": key_questions,
                    }
                )

            if not l3_items:
                continue

            payloads.append(
                {
                    "section_id": sub_props.get("sec_id", ""),
                    "section_title": sub.get("title", "").strip(),
                    "section_title_short": short_section_name(sub.get("title", "").strip()),
                    "description": truncate_text(sub.get("description", ""), 320),
                    "section_key_questions": [
                        truncate_text(q, 160)
                        for q in (sub.get("key_questions", []) or [])
                        if str(q).strip()
                    ],
                    "l3_subsections": l3_items,
                }
            )
                        

    payloads.sort(key=lambda x: section_sort_key(x.get("section_id", x.get("section_title", ""))))
    return payloads
def build_planner_user_content(section_payload: Dict[str, Any]) -> str:
    instruction = (
        "Generate the section-specific content block 'prompt_sec3_sub' and a concise 'caption_text'.\n"
        "Remember:\n"
        "1. Each third-level subsection becomes one large card-column.\n"
        "2. All card-columns must be placed in one horizontal row, preserving the exact order.\n"
        "3. Internal logic is shown inside cards; external logic is shown between cards.\n"
        "4. Use only grounded information from the outline below.\n"
        "5. Treat all key_questions as latent design cues, not visible text.\n"
        "6. Use those questions to infer compact micro-modules, input/output interfaces, bottleneck tags, and cross-card relations.\n"
        "7. Do not copy any key_question verbatim into the visual prompt.\n"
        "8. Keep the result concise and highly usable for text-to-image generation.\n\n"
        "Section outline data:\n"
    )
    return instruction + json.dumps(section_payload, ensure_ascii=False, indent=2)
def parse_planner_output(raw_output: str) -> Tuple[str, str]:
    raw_output = clean_json_string(raw_output)
    if not raw_output:
        return "", ""

    try:
        obj = json_repair.loads(raw_output)
        if isinstance(obj, dict):
            caption_text = clean_caption_text(obj.get("caption_text", "") or "")
            prompt_sec3_sub = str(obj.get("prompt_sec3_sub", "") or "").strip()
            return prompt_sec3_sub, caption_text
    except Exception:
        pass

    return "", ""
def derive_micro_nodes(l3_item: Dict[str, Any]) -> List[str]:
    nodes: List[str] = []

    for q in l3_item.get("key_questions", []):
        label = normalize_micro_label(q)
        if label and label not in nodes:
            nodes.append(label)
        if len(nodes) >= 3:
            break

    if len(nodes) < 1:
        title_hint = short_section_name(l3_item.get("section_title", ""))
        title_hint = normalize_micro_label(title_hint, max_words=3, max_chars=24)
        if title_hint not in nodes:
            nodes.append(title_hint)

    if len(nodes) < 2:
        nodes.append("Core Mechanism")

    if len(nodes) < 3:
        if re.search(r"verify|validation|check|critic|reflect|error", l3_item.get("section_title", ""), re.IGNORECASE):
            nodes.append("Quality Check")
        elif re.search(r"execute|action|decode|solve|reason|plan|program|chain", l3_item.get("section_title", ""), re.IGNORECASE):
            nodes.append("Action Output")
        else:
            nodes.append("Final Output")

    return nodes[:3]


def guess_relation_label(left_item: Dict[str, Any], right_item: Dict[str, Any]) -> str:
    """
    Deterministic fallback helper.

    This function is used ONLY when the thinking model fails to generate a valid
    prompt_sec3_sub and the script falls back to build_fallback_prompt_sec3_sub().
    It guesses a short semantic arrow label between two adjacent third-level
    subsection cards from their titles and descriptions.

    It does NOT affect normal successful LLM-generated figure prompts.
    """
    left_title = (left_item.get("section_title", "") + " " + left_item.get("description", "")).lower()
    right_title = (right_item.get("section_title", "") + " " + right_item.get("description", "")).lower()

    if "retrieval" in left_title or "memory" in left_title or "search" in left_title:
        return "retrieved context"
    if "reason" in left_title or "thought" in left_title or "plan" in left_title or "selection" in left_title:
        return "structured plan"
    if "program" in right_title or "execution" in right_title or "tool chain" in right_title:
        return "execution plan"
    if "critique" in right_title or "reflection" in right_title or "human" in right_title:
      return "feedback signal"
    if "formal" in left_title or "predicate" in left_title or "logic" in left_title:
        return "formal constraints"
    if "constraint" in left_title or "solver" in left_title or "asp" in left_title:
        return "constraint signal"
    if "decoding" in left_title or "executable" in left_title or "action" in left_title:
        return "executable action"
    if "verification" in right_title or "checker" in right_title:
        return "verification signal"
    return "intermediate result"


def guess_feedback_lines(l3_items: List[Dict[str, Any]]) -> List[str]:
    if len(l3_items) < 2:
        return []

    lines = []
    titles = [x.get("section_title", "") for x in l3_items]

    reflective_idx = None
    planning_idx = None
    execution_idx = None

    for idx, title in enumerate(titles):
        tl = title.lower()
        if reflective_idx is None and re.search(r"reflect|critique|verify|human|feedback|validation|check", tl):
            reflective_idx = idx
        if planning_idx is None and re.search(r"plan|thought|selection|decomposition|translation", tl):
            planning_idx = idx
        if execution_idx is None and re.search(r"program|execution|decoding|action|tool chaining|decomposition", tl):
            execution_idx = idx

    if reflective_idx is not None and planning_idx is not None and reflective_idx > planning_idx:
        lines.append(
            f"Use a dotted outer-loop feedback arrow from "
            f"'{short_section_name(titles[reflective_idx])}' back to "
            f"'{short_section_name(titles[planning_idx])}'. Label: refinement."
        )

    if reflective_idx is not None and execution_idx is not None and reflective_idx > execution_idx:
        lines.append(
            f"Use a dotted outer-loop feedback arrow from "
            f"'{short_section_name(titles[reflective_idx])}' back to "
            f"'{short_section_name(titles[execution_idx])}'. Label: critique."
        )

    return lines[:2]


def guess_output_label(last_item: Dict[str, Any]) -> str:
    title = (last_item.get("section_title", "") + " " + last_item.get("description", "")).lower()
    if re.search(r"verify|validation|formal|check", title):
        return "Validated Result"
    if re.search(r"human|collaboration|feedback", title):
        return "Final Decision"
    if re.search(r"execution|action|decode|grounded", title):
        return "Executable Output"
    if re.search(r"program|tool chaining|synthesis", title):
        return "Execution Output"
    return "Final Output"


def build_fallback_prompt_sec3_sub(section_payload: Dict[str, Any]) -> str:
    sec_title = section_payload["section_title"]
    sec_short = section_payload["section_title_short"]
    l3_items = section_payload["l3_subsections"]

    lines: List[str] = []
    lines.append("# Structured Figure Content: Section-Internal Architecture Diagram")
    lines.append("")
    lines.append("## Section Topic")
    lines.append(f"- Internal topic only: {sec_title}. Do not render this as a separate figure title.")
    lines.append(
        f"- This figure explains the internal writing logic of {sec_short} "
        f"through its third-level subsections and their major interactions."
    )
    lines.append("")
    lines.append("## Fixed Layout")
    lines.append(
        f"- Use one horizontal row of {len(l3_items)} large subsection cards, preserving the exact left-to-right order below."
    )
    lines.append("- Each subsection card occupies one main column.")
    lines.append("- Each card contains 2 to 3 compact internal micro-modules and a simple internal flow.")
    lines.append("- Show the main storyline as a left-to-right progression across the cards.")
    lines.append("- Add only necessary secondary support or feedback relations.")
    lines.append("")
    lines.append("## Subsection Cards")

    for idx, item in enumerate(l3_items, start=1):
        micro_nodes = derive_micro_nodes(item)
        flow = " -> ".join(micro_nodes)

        lines.append(f"### Card {idx}")
        lines.append(f"- Subsection label: {item['section_title']}")
        lines.append(
            f"- Card role: {truncate_text(item.get('description') or item.get('section_title_short', ''), 180)}"
        )
        lines.append(f"- Internal micro-modules: {', '.join(micro_nodes)}")
        lines.append(f"- Internal flow: {flow}")

        if item.get("key_questions"):
            bottleneck = normalize_micro_label(item["key_questions"][-1], max_words=2, max_chars=24)
            lines.append(f"- Optional bottleneck tag: {bottleneck}")

    lines.append("")
    lines.append("## Cross-Card Logic")
    lines.append("- Primary storyline: preserve a left-to-right reading direction, but use relation labels to show whether adjacent cards form a pipeline, parallel support, constraint injection, validation, or repair.")
    for i in range(len(l3_items) - 1):
        left_item = l3_items[i]
        right_item = l3_items[i + 1]
        left_name = short_section_name(left_item["section_title"])
        right_name = short_section_name(right_item["section_title"])
        relation_label = guess_relation_label(left_item, right_item)
        lines.append(
            f"- Cross-card relation: {left_name} -> {right_name}. "
            f"Semantic label: {relation_label}. Use a solid blue/teal arrow only if this is a true forward transformation; otherwise use a lighter dashed support/control arrow."
        )

    lines.append("")
    lines.append("## Feedback / Refinement")
    feedback_lines = guess_feedback_lines(l3_items)
    if feedback_lines:
        for fb in feedback_lines:
            lines.append(f"- {fb}")
    else:
        lines.append("- No major long-range feedback loop is necessary.")

    lines.append("")
    lines.append("## Optional Shared Output")
    output_label = guess_output_label(l3_items[-1])
    lines.append(
        f"- Place one small shared terminal node at the far right labelled '{output_label}', "
        f"connected from the final subsection card with a solid arrow."
    )

    return "\n".join(lines).strip()


def build_default_caption(section_payload: Dict[str, Any]) -> str:
    sec_short = section_payload["section_title_short"]
    return (
        f"The figure organizes the third-level subsections of {sec_short} into a fixed left-to-right architecture, "
        f"showing the internal logic of each subsection and the main cross-subsection flow."
    )
def generate_prompt_sec3_sub_and_caption(
    section_payload: Dict[str, Any],
    planner_system_prompt: str,
    semantic_retries: int = 3,
) -> Tuple[str, str]:
    base_user_content = build_planner_user_content(section_payload)
    last_error = ""

    for attempt in range(1, semantic_retries + 1):
        user_content = base_user_content

        if last_error:
            user_content += (
                "\n\nSYSTEM REPAIR NOTICE:\n"
                f"Your previous output was invalid because: {last_error}\n"
                "You MUST output valid JSON only, with exactly two fields: "
                "`caption_text` and `prompt_sec3_sub`. "
                "The `prompt_sec3_sub` field MUST include the required headings: "
                "`# Structured Figure Content: Section-Internal Architecture Diagram`, "
                "`## Section Topic`, `## Fixed Layout`, `## Subsection Cards`, "
                "`## Cross-Card Logic`, `## Feedback / Refinement`, and `## Optional Shared Output`."
            )

        raw_output = call_llm(planner_system_prompt, user_content, retries=3)

        if not raw_output:
            last_error = "empty model output"
            continue

        prompt_sec3_sub, caption_text = parse_planner_output(raw_output)

        required_headings = [
            "# Structured Figure Content: Section-Internal Architecture Diagram",
            "## Section Topic",
            "## Fixed Layout",
            "## Subsection Cards",
            "## Cross-Card Logic",
            "## Feedback / Refinement",
            "## Optional Shared Output",
        ]

        if prompt_sec3_sub and all(h in prompt_sec3_sub for h in required_headings):
            if not caption_text:
                caption_text = build_default_caption(section_payload)
            return prompt_sec3_sub, caption_text

        last_error = "missing valid JSON fields or required prompt_sec3_sub headings"
        print(
            f"    ⚠️ Semantic validation failed for "
            f"{section_payload.get('section_title', '')} "
            f"(attempt {attempt}/{semantic_retries}). Retrying..."
        )
        time.sleep(2 + random.uniform(0.5, 1.5))

    print(
        f"    ⚠️ Falling back to deterministic prompt construction for section: "
        f"{section_payload.get('section_title', '')}"
    )
    return build_fallback_prompt_sec3_sub(section_payload), build_default_caption(section_payload)
def write_final_t2i_prompt(sec_title: str, prompt_sec3_sub: str, output_dir: str) -> None:
    sec_prefix = extract_section_number(sec_title)
    figure_dir = os.path.join(output_dir, "figure")
    os.makedirs(figure_dir, exist_ok=True)

    full_prompt = PROMPT1 + "\n\n" + prompt_sec3_sub + "\n\n" + PROMPT2
    out_path = os.path.join(figure_dir, f"Figure_{sec_prefix}_T2I_prompt.md")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(full_prompt)

    print(f"  ✅ Saved final T2I prompt to: {out_path}")
def save_latex_figure_code(sec_title: str, caption_text: str, figure_out_dir: str) -> None:
    sec_prefix = extract_section_number(sec_title)
    clean_title = re.sub(r"^\d+\.\d+\s*", "", sec_title).strip()

    caption_text = clean_caption_text(caption_text or "")
    if not caption_text:
        caption_text = "The figure summarizes the section-internal architecture and cross-subsection logical flow."

    clean_title_latex = escape_latex(clean_title)
    caption_text_latex = escape_latex(caption_text)

    full_caption = (
        f"Architectural framework and logical flow of \\textbf{{{clean_title_latex}}}. "
        f"{caption_text_latex}"
    ).strip()

    folder_name = os.path.basename(GLOBAL_OUTPUT_DIR)
    image_filename = f"Figure_{sec_prefix}.png"

    latex_code = f"""\\begin{{figure}}[tp]
    \\centering
    \\includegraphics[width=\\columnwidth]{{{folder_name}/figure/{image_filename}}}
    \\caption{{{full_caption}}}
    \\label{{fig:figure_{sec_prefix.replace('.', '_')}}}
\\end{{figure}}
"""

    os.makedirs(figure_out_dir, exist_ok=True)
    out_path = os.path.join(figure_out_dir, f"Figure_{sec_prefix}.tex")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(latex_code)

    print(f"  📝 Saved LaTeX figure block to: {out_path}")


def process_single_section(
    section_payload: Dict[str, Any],
    planner_system_prompt: str,
    output_dir: str,
    figure_tex_dir: str,
) -> str:
    sec_title = section_payload["section_title"]
    print(f"\n  -> [Thread Started] Building local figure prompt for: {sec_title}")

    prompt_sec3_sub, caption_text = generate_prompt_sec3_sub_and_caption(
        section_payload,
        planner_system_prompt,
    )

    write_final_t2i_prompt(sec_title, prompt_sec3_sub, output_dir)
    save_latex_figure_code(sec_title, caption_text, figure_tex_dir)

    return sec_title
def main() -> None:
    os.makedirs(GLOBAL_OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)

    print(f"📥 Loading outline config from: {GLOBAL_INPUT_CONFIG_PATH}")
    with open(GLOBAL_INPUT_CONFIG_PATH, "r", encoding="utf-8") as f:
        survey_data = json.load(f)

    print("\n🔎 Extracting sec_3 method section payloads...")
    section_payloads = extract_method_section_payloads(survey_data)

    if not section_payloads:
        raise ValueError("The outline has no valid methods subsections for the figures.")

    print(f"✅ Found {len(section_payloads)} method L2 sections for local-figure generation.")

    planner_system_prompt = build_planner_system_prompt()

    print(f"\n🚀 Starting concurrent processing with {MAX_WORKERS} workers...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(
                process_single_section,
                payload,
                planner_system_prompt,
                GLOBAL_OUTPUT_DIR,
                FIGURE_DIR,
            )
            for payload in section_payloads
        ]

        for future in as_completed(futures):
            completed_title = future.result()
            print(f"Finished generating the figure prompt for {completed_title}")

    print("\n✅ All local section-internal figure prompts have been generated.")


if __name__ == "__main__":
    main()
