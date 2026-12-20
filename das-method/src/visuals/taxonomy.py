#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the taxonomy overview figure prompt and LaTeX snippet."""

import json
import os
import random
import re
import time

from das_method.visuals.formatting import escape_latex_cell
from das_method.visuals.formatting import clean_latex_cell, escape_structured_value, clean_generated_caption
from das_method.model_clients import call_llm_without_thinking
from das_method.tools import normalize_section_heading

from das_method.config import GLOBAL_OUTPUT_DIR, GLOBAL_INPUT_CONFIG_PATH

TABLE_DIR = os.path.join(GLOBAL_OUTPUT_DIR, "table")
FIGURE_DIR = os.path.join(GLOBAL_OUTPUT_DIR, "figure")
CONFIG_PATH = GLOBAL_INPUT_CONFIG_PATH
OUTPUT_MD_PATH = os.path.join(FIGURE_DIR, "Figure_taxonomy_prompt.md")
OUTPUT_TEX_PATH = os.path.join(FIGURE_DIR, "Figure_taxonomy.tex")
CENTER_TEXT = "Taxonomy of Methods"

PROMPT1 = """Create a publication-quality academic method tree for a survey paper.

The figure should visualize a logic-aware taxonomy of methods as a clean tree-shaped academic diagram with a sense of methodological evolution and directional flow:
- one abstract central trunk rising from the bottom center as a stable visual anchor
- smooth flowing branch paths extending from the trunk into the upper canopy, suggesting methodological progression rather than a static outline
- all major branches and leaf clusters positioned in the upper canopy area, with the number of major branches determined strictly by the provided logic plan; automatically distribute 3, 4, or 5 branches across the canopy to keep the whole tree visually balanced, avoiding bottom-heavy or center-overcrowded layouts
- Each second-level methodological section must occupy one separate, non-overlapping canopy region. Do not merge sections, split one section across multiple regions, or place clusters or method labels in another section’s canopy. Each region should visibly display its section identifier and section title, and its position and footprint should be automatically adjusted according to the number of sections and local content density.
- 2-4 latent method clusters inside each major branch
- compact representative method labels inside each cluster, with the number, size, and local spacing of method nodes automatically adjusted to fit the available space cleanly
- use subtle curved arrows, tapered branch strokes, and small directional annotations to convey local methodological movement, while keeping the hierarchy primary

This is not a literal section-outline diagram.
Do not simply reproduce chapter titles, subsection titles, table rows, or table headers.
Instead, use the provided logic plan to show how methods are organized by their underlying mechanisms and local methodological progression.

The figure should emphasize:
- section-level methodological families as major branches
- internally inferred latent clusters rather than explicit subsection numbering
- one concise local storyline inside each major branch, such as planning → augmentation → refinement
- representative methods grouped into compact local neighborhoods
- sparse cross-branch conceptual links only when they clarify genuinely shared mechanisms
- a modest sense of dynamic evolution through curved branch trajectories and single-headed flow arrows

Visual style:
- academic survey-paper figure
- clean white or very light gray background
- flat 2D vector-like rendering
- abstract, controlled tree geometry rather than a cartoon tree
- smooth flowing branch curves with restrained motion cues
- translucent pastel canopy regions around major branches
- compact but readable method labels
- balanced, elegant, publication-quality composition with automatic layout balancing, collision avoidance, and proportion control across all branches and clusters

Important:
- Preserve a clear overall tree silhouette, with a stable trunk and a well-balanced upper canopy rather than a large bottom panel or visually sagging branch.
- The trunk must stay at the bottom center, but it should be a clean abstract academic trunk/flow spine, not a realistic bark texture or anime-style tree.
- All major branches, clusters, and method leaves must stay above the trunk/root level, and no major branch region should occupy the root zone or appear as a hanging block below the canopy.
- Do not place any canopy, branch tip, or leaf-like cluster below the tree base.
- Do not create a radial hub-and-cluster diagram.
- Do not create a generic mind map.
- Do not include table-column labels, venues, years, citations, legends, ranking panels, or decorative icons.
- Do not use cartoon, anime, fantasy-tree, glowing magical-tree, realistic bark, or childish illustration styles.

Now visualize the following logic-enhanced method tree plan as the semantic structure of the figure:"""
PROMPT2 = """Important rendering constraints:
- This is a scholarly logic-aware method tree, not a poster, not a slide template, and not a generic mind map.
- Use a central trunk / root at the bottom center as the visual anchor.
- The trunk should look like a clean abstract flow spine with smooth academic vector geometry, not a literal cartoon tree, anime tree, realistic tree, or decorative fantasy tree.
- All major branches must fan out into the upper canopy of the figure through smooth curved trajectories, with their positions automatically adjusted according to the actual number of branches: use a compact triangular canopy for 3 branches, a balanced left-right canopy for 4 branches, and a broad arc-like canopy for 5 branches; always balance left-right width, vertical height, and overall visual weight.
- Each second-level methodological section should become one major tree branch.
- Each inferred latent method cluster should become a compact local subregion attached to its parent branch, with cluster box size automatically adjusted according to the number and length of representative methods.
- Each selected representative method should appear as a compact label or small rounded method node inside its corresponding cluster, with node size automatically adapted to text length so that labels remain readable without overlap or excessive empty space.
- Preserve the hierarchy and logic described in the provided method tree plan.
- Inside each major branch, show one simple local progression only.
- Use at most 2-3 subtle single-headed arrows inside each major branch to indicate directional progression.
- Internal arrows must be one-way, simple, and minimal.
- Use curved, tapered, or gently arcing arrows where appropriate to add a modest sense of movement, but avoid excessive swirling or decorative motion.
- Do not use double-headed arrows.
- Do not use mirrored left-right curved arrows around clusters.
- Do not render raw axis-pair labels such as 'Control Loop ↔ Context Source' or similar table-header-style text.
- If relation text is shown, it must be a short mechanism phrase such as 'decompose', 'augment', 'refine', 'verify', or 'coordinate', not a table field name.
- Keep cross-branch links sparse, dashed, curved, and visually secondary.
- Maintain strong readability, balanced spacing, and publication-quality visual hierarchy through automatic layout optimization, preventing overlaps, uneven crowding, oversized leaves, or undersized clusters.

Visual style requirements:
- clean white background
- pastel academic palette
- translucent colored canopy regions around major branches
- smooth organic but controlled tree geometry
- flat vector-like rendering
- subtle outlines and soft shadows only
- refined typography-like text rendering
- compact but readable method labels
- thin connectors and restrained annotations
- polished scientific-paper illustration style
- no heavy gradients, no photorealism, no 3D objects

Avoid:
third-level subsection numbering inside clusters, table-like layout, table columns, raw classification-axis labels, venues, years, citation ranking, color ranking, ranking legends, decorative icons, realistic bark texture, excessive leaves, childish doodles, cartoon style, anime style, fantasy tree style, glossy effects, neon palette, cluttered composition, random floating words, messy label placement, illegible text, infographic template look, slide-deck appearance, double-headed arrows, symmetric side arrows

Negative constraints:
blurry text, unreadable labels, spelling distortions, chaotic branching, overly dense arrows, cluttered local relations, decorative overload, visual imbalance, arbitrary icons, screenshots, UI panels, overly realistic tree, cartoon tree, anime tree, magical glowing tree, disconnected clusters

Output format:
wide landscape composition with a 16:9 aspect ratio, high resolution, crisp edges, vector-like precision, and automatically balanced global layout suitable for a top-tier AI/ML survey paper figure."""
TAXONOMY_CAPTION_PROMPT = (
    "CAPTION GENERATION: You MUST generate a highly concise, self-explanatory academic caption for this taxonomy diagram. "
    "Strictly follow this structure: [What is presented (e.g., 'Taxonomy of...')] + [Macro-categories overview] + [A brief core insight/trend]. "
    "Use top-tier academic survey paper vocabulary. "
    "Strictly limit to 2-3 short sentences. "
    "CRITICAL CONSTRAINTS: DO NOT include 'Figure X:' or 'Figure:' at the beginning. Output PURE TEXT ONLY, NO <think> tags, NO markdown formatting (like ** or bullet points), and NO line breaks.\n"
)

TAXONOMY_LOGIC_PROMPT = """You are an expert AI/ML survey-taxonomy analyst and academic figure planner.

Your task is to convert compact table-derived evidence into a logic-aware method tree plan for a text-to-image model.

The input contains:
- center_text
- second-level section identifiers, such as 3.1 or 3.2
- second-level section titles
- second-level section descriptions
- all table methods under each section
- two table-derived classification axes for each method
- one highlight sentence for each method

You must infer a compact visual taxonomy, not a table and not a chapter outline.

Core goal:
Construct a method tree in which second-level sections become major branches, while internal method clusters are inferred from method mechanisms and organized into a simple local progression. The plan should support an automatically balanced tree layout for any actual branch count, especially 3, 4, or 5 sections, with all major branches remaining in the upper canopy and no branch becoming an oversized bottom-centered block.

The plan should also support a modest sense of methodological motion:
- major branches should feel like smooth evolutionary trajectories from the trunk into the canopy
- internal clusters should form a clear one-way local progression
- relation labels should be concise mechanism phrases suitable for small curved arrows
- cross-branch links should be sparse, secondary, and only used when they reveal genuinely shared mechanisms

Critical requirements:
1. Use only the provided section descriptions, method names, classification-axis values, and highlights.
2. Do not use metadata, venues, years, citations, authors, datasets, evaluation results, or key questions.
3. Do not preserve explicit third-level subsection structure unless it is implicitly useful; the final plan should organize methods into latent mechanism-based clusters.
4. Select representative methods for visualization instead of forcing all methods into the final figure.
5. Prefer 3 latent clusters per major branch; 2-4 are allowed.
6. Prefer 2 representative methods per latent cluster; 2-3 are allowed when necessary.
7. If a section contains many methods, choose representative methods that best cover different mechanisms and highlight patterns.
8. Do NOT expose raw table headers or raw field names as visual logic text. Convert them into concise mechanism-level phrases.
9. For each major branch, infer one dominant local storyline, such as 'decompose → augment → refine' or 'perceive → plan → control', while keeping the branch compact and suitable for a clean canopy layout.
10. Internal relations inside one major branch must be simple and directional, suitable for single-headed arrows only, and the implied cluster ordering should help the renderer place clusters compactly and clearly within one balanced branch region.
11. Do NOT use double-headed relations or symmetric left-right mirrored relations inside a branch.
12. Cross-branch links must be sparse and evidence-grounded. Include at most 2 cross-branch links, and do not let them force unstable or cluttered global layout.
13. Do not invent new methods or unsupported technical relationships.
14. Do not use serial numbers in titles or cluster names.
15. The number of major_branches must exactly match the number of second-level sections in the input; preserve each section identifier exactly as provided, and ensure each major branch is explicitly associated with and visibly labeled by its section identifier. The display_label must combine the section identifier and the clean section title, such as "3.1 Prompt-Driven Tool Orchestration"; do not invent extra branches, and do not merge sections unless a section is empty or invalid.
16. For each branch, provide a branch_flow phrase describing the intended visual motion of the branch, such as 'curved upward flow', 'leftward rising trajectory', 'rightward arcing trajectory', or 'compact canopy flow'. This should guide the renderer without changing the taxonomy.
17. Output only a concise YAML-like visual planning specification. No markdown code fences. No explanation.

Required output structure:

root:
  title:
  central_message:
  trunk_logic:
  visual_motion:

major_branches:
  - section_id:
    title:
    display_label:
    branch_role:
    section_description_summary:
    suggested_position:
    branch_flow:
    branch_storyline:
    cluster_layout:
    latent_clusters:
      - title:
        cluster_role:
        representative_methods:
          - method_name
        transition_to_next:
        visual_relation_notes:

cross_branch_links:
  - from:
    to:
    relation_label:
    evidence:
    visual_style:

global_layout_notes:
  - note:
"""

PALETTE = ["#93C8ED", "#F9C780", "#F7C1C1", "#AEDBD2", "#D8B4E2", "#C5E0B4", "#F9E4B7"]


def is_discussion_heading(title: str) -> bool:
    return normalize_section_heading(title) in {"discussion", "discussions"}


def get_config_description(target_prefix):
    """Read the section description for a prefix such as 3.1 from the outline config."""
    if not os.path.exists(CONFIG_PATH):
        return "N/A"

    try:
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)

        chapters = data.get("chapters", []) if isinstance(data, dict) else data

        def search_tree(nodes, prefix):
            for node in nodes:
                title = str(node.get("title", ""))
                if title.startswith(prefix + " ") or title == prefix:
                    return node
                if "sub_sections" in node:
                    res = search_tree(node["sub_sections"], prefix)
                    if res:
                        return res
            return None

        node = search_tree(chapters, target_prefix)
        if node:
            return node.get("description", "N/A")

    except Exception as e:
        print(f"    ⚠️ Config parse error for {target_prefix}: {e}")

    return "N/A"


def extract_section_prefix_from_table_filename(filename):
    """Extract a section prefix such as 3.1 from a Table_3.1.tex filename."""
    match = re.search(r'Table_(\d+\.\d+)', filename)
    return match.group(1) if match else None


def clean_table_row_line(line):
    """Clean one LaTeX table data row."""
    line = re.sub(r'\\rowcolor\{.*?\}', '', line).strip()
    line = re.sub(r'\\\\\s*$', '', line).strip()
    return line


def extract_figure_1_section_from_tex(filepath, section_prefix):
    """
    Extract compact second-level evidence for the taxonomy figure.

    Third-level section structure is intentionally not preserved.
    """
    section_title = "Unknown Methodological Section"
    section_description = get_config_description(section_prefix)
    axis_1_name = "Axis 1"
    axis_2_name = "Axis 2"
    methods = []

    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    for line in content.split('\n'):
        line = line.strip()

        if not line or line.startswith('%'):
            continue

        if '\\caption' in line:
            match = re.search(r'\\textbf\{([^}]+)\}', line)
            if match:
                section_title = clean_latex_cell(match.group(1)).strip()
            continue

        if '\\textbf{Method}' in line and '\\textbf{Venue}' in line and '&' in line:
            header_line = clean_table_row_line(line)
            cols = [clean_latex_cell(c) for c in re.split(r'(?<!\\)&', header_line)]

            if len(cols) >= 5:
                axis_1_name = cols[2].strip() or "Axis 1"
                axis_2_name = cols[3].strip() or "Axis 2"
            continue

        if '\\multicolumn' in line:
            continue

        if any(token in line for token in [
            '\\toprule', '\\midrule', '\\bottomrule',
            '\\begin{', '\\end{', '\\label', '\\vspace',
            '\\renewcommand', '\\setlength'
        ]):
            continue

        if '&' not in line:
            continue

        clean_line = clean_table_row_line(line)
        cols = [c.strip() for c in re.split(r'(?<!\\)&', clean_line)]

        if len(cols) < 5:
            continue

        method_name = clean_latex_cell(cols[0]).rstrip('\\').strip()
        axis_1_value = clean_latex_cell(cols[2]).strip()
        axis_2_value = clean_latex_cell(cols[3]).strip()
        highlight = clean_latex_cell(" ".join(cols[4:])).strip()

        if not method_name:
            continue

        methods.append({
            "method": method_name,
            "axis_1_name": axis_1_name,
            "axis_1_value": axis_1_value,
            "axis_2_name": axis_2_name,
            "axis_2_value": axis_2_value,
            "highlight": highlight
        })

    if is_discussion_heading(section_title):
        return None

    return {
        "section_prefix": section_prefix,
        "section_title": section_title,
        "section_description": section_description,
        "axis_1_name": axis_1_name,
        "axis_2_name": axis_2_name,
        "methods": methods
    }


def normalize_logic_output(text):
    """Remove thinking traces / code fences and keep only the final logic specification."""
    if not text:
        return ""

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"^```(?:yaml|yml|text)?\s*", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text.strip())
    return text.strip()


def strip_logic_numbering(text):
    """Remove numbering prefixes such as 1., 2., 1.1 from logic titles / references."""
    if not text:
        return ""

    text = re.sub(
        r'(^\s*(?:-\s*)?title:\s*["\']?)\d+(?:\.\d+)*\s*',
        r'\1',
        text,
        flags=re.MULTILINE
    )
    text = re.sub(
        r'(^\s*(?:from|to):\s*["\']?)\d+(?:\.\d+)*\s*',
        r'\1',
        text,
        flags=re.MULTILINE
    )
    return text

def generate_taxonomy_logic_from_structured_content(structured_content, retries=3):
    """
    Use an LLM to infer chapter-level and method-level logic
    before constructing the final prompt for the taxonomy figure.
    """
    messages = [
        {
            "role": "system",
            "content": TAXONOMY_LOGIC_PROMPT
        },
        {
            "role": "user",
            "content": (
                "Convert the following taxonomy content into a logic-enhanced method-tree specification. "
                "Preserve the section identifiers, section titles, and selected method names, but reorganize them into a visual logic plan for a tree-style academic infographic. "
                "Do not expose raw table headers as visual labels. Instead, translate them into concise mechanism storylines and simple one-way local flows. "
                "Do not use arbitrary numbering or third-level subsection numbering in cluster titles, but keep the provided second-level section identifiers in major-branch display labels. Do not use bidirectional internal relations. Keep each major branch visually simple and logically progressive.\n\n"
                "=== TAXONOMY INPUT ===\n"
                f"{structured_content}\n"
                "=== END TAXONOMY INPUT ==="
            )
        }
    ]

    last_error = None
    for attempt in range(retries):
        try:
            text = call_llm_without_thinking(
                messages,
                retries=1,
                error_prefix="Taxonomy logic generation API Error",
            )
            logic_text = normalize_logic_output(text or "")
            logic_text = strip_logic_numbering(logic_text)
            if logic_text:
                return logic_text
            raise ValueError("Empty taxonomy logic returned by model.")
        except Exception as e:
            last_error = e
            if attempt < retries - 1:
                sleep_time = 3 + random.uniform(1.0, 2.0)
                print(f"⚠️ Taxonomy logic generation failed; retry {attempt + 1}: {e}")
                time.sleep(sleep_time)

    print(f"⚠️ Taxonomy logic generation failed; using fallback structure: {last_error}")
    return (
        "root:\n"
        f"  title: {CENTER_TEXT}\n"
        "  central_message: Compact method landscape derived from table-level taxonomy evidence\n"
        "  trunk_logic: Second-level methodological sections branch from the central taxonomy and expand into mechanism-based method clusters.\n"
        "major_branches:\n"
        "  - title: Table-derived methodological sections\n"
        "    branch_role: Fallback branch grouping when logic planning fails\n"
        "    internal_axis: Organize methods by table-derived classification axes and highlights\n"
        "    latent_clusters: []\n"
        "cross_branch_links: []\n"
        "global_layout_notes:\n"
        "  - Render as an organic academic method tree with a central trunk, major branches, local method clusters, and sparse relation labels.\n"
        "source_evidence:\n"
        f"{structured_content}\n"
    )


def generate_caption_from_md(md_text, figure_hint="academic figure", caption_prompt=None, fallback_caption=None):
    caption_prompt = caption_prompt or TAXONOMY_CAPTION_PROMPT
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
def generate_taxonomy_tex():
    if not os.path.exists(OUTPUT_MD_PATH):
        print(f"❌ Markdown file not found: {OUTPUT_MD_PATH}")
        return

    with open(OUTPUT_MD_PATH, 'r', encoding='utf-8') as f:
        md_text = f.read()

    caption = escape_latex_cell(
        generate_caption_from_md(
            md_text,
            figure_hint="logic-enhanced tree taxonomy diagram",
            caption_prompt=TAXONOMY_CAPTION_PROMPT,
            fallback_caption=(
                "Taxonomy of methods in agentic systems research, organized into major methodological groups, subgroups, and representative methods. "
                "The figure highlights the structural organization of the field and clarifies the main technical families."
            )
        )
    )
    folder_name = os.path.basename(GLOBAL_OUTPUT_DIR)

    tex_content = (
        "\\begin{figure*}[t]\n"
        "    \\centering\n"
        f"    \\includegraphics[width=\\textwidth]{{{folder_name}/figure/Figure_taxonomy.png}}\n"
        f"    \\caption{{{caption}}}\n"
        "    \\label{fig:taxonomy_of_methods}\n"
        "\\end{figure*}\n"
    )

    with open(OUTPUT_TEX_PATH, 'w', encoding='utf-8') as f:
        f.write(tex_content)

    print(f"🎉 Figure LaTeX snippet saved to: {OUTPUT_TEX_PATH}")


def generate_taxonomy_markdown():
    if not os.path.exists(TABLE_DIR):
        print(f"❌ Table directory not found: {TABLE_DIR}")
        return
        
    os.makedirs(FIGURE_DIR, exist_ok=True)

    tex_files = [
        f for f in os.listdir(TABLE_DIR)
        if f.startswith("Table_")
        and f.endswith(".tex")
    ]
    
    def sort_key(filename):
        match = re.search(r'Table_(\d+\.\d+)', filename)
        if match:
            parts = match.group(1).split('.')
            return [int(p) for p in parts]
        return [0]
    
    tex_files.sort(key=sort_key)

    parsed_sections = []

    print(f"📥 Parsing {len(tex_files)} LaTeX table files for the taxonomy figure...")
    
    for filename in tex_files:
        section_prefix = extract_section_prefix_from_table_filename(filename)
        if not section_prefix:
            continue

        filepath = os.path.join(TABLE_DIR, filename)
        section_info = extract_figure_1_section_from_tex(filepath, section_prefix)

        if not section_info:
            print(f"  ⏭️ Skipping discussion or invalid table: {filename}")
            continue

        if not section_info["methods"]:
            print(f"  ⚠️ No method rows extracted: {filename}")
            continue

        parsed_sections.append(section_info)
        print(
            f"  ✅ Parsed {filename}: "
            f"{section_info['section_title']} | "
            f"{section_info['axis_1_name']} / {section_info['axis_2_name']} | "
            f"{len(section_info['methods'])} methods"
        )

    evidence_lines = [f'center_text: "{CENTER_TEXT}"', "sections:"]

    for idx, section in enumerate(parsed_sections):
        color = PALETTE[idx % len(PALETTE)]

        evidence_lines.append(f'  - section_id: "{escape_structured_value(section["section_prefix"])}"')
        evidence_lines.append(f'    section_title: "{escape_structured_value(section["section_title"])}"')
        evidence_lines.append(f'    section_color: "{color}"')
        evidence_lines.append(f'    section_description: "{escape_structured_value(section["section_description"])}"')
        evidence_lines.append("    classification_axes:")
        evidence_lines.append(f'      - "{escape_structured_value(section["axis_1_name"])}"')
        evidence_lines.append(f'      - "{escape_structured_value(section["axis_2_name"])}"')
        evidence_lines.append("    methods:")

        for method in section["methods"]:
            evidence_lines.append(f'      - method: "{escape_structured_value(method["method"])}"')
            evidence_lines.append("        axis_1:")
            evidence_lines.append(f'          name: "{escape_structured_value(method["axis_1_name"])}"')
            evidence_lines.append(f'          value: "{escape_structured_value(method["axis_1_value"])}"')
            evidence_lines.append("        axis_2:")
            evidence_lines.append(f'          name: "{escape_structured_value(method["axis_2_name"])}"')
            evidence_lines.append(f'          value: "{escape_structured_value(method["axis_2_value"])}"')
            evidence_lines.append(f'        highlight: "{escape_structured_value(method["highlight"])}"')

    structured_content = "\n".join(evidence_lines).strip()

    print("\n========== FIGURE_3 COMPACT EVIDENCE BEGIN ==========")
    print(structured_content)
    print("========== FIGURE_3 COMPACT EVIDENCE END ==========\n")

    print("\n🧠 Generating taxonomy logic plan...")
    prompt_logic = generate_taxonomy_logic_from_structured_content(structured_content)

    print("\n========== FIGURE_3 PROMPT_LOGIC BEGIN ==========")
    print(prompt_logic)
    print("========== FIGURE_3 PROMPT_LOGIC END ==========\n")

    final_text = f"{PROMPT1}\n\n{prompt_logic}\n\n{PROMPT2}"
    
    with open(OUTPUT_MD_PATH, 'w', encoding='utf-8') as f:
        f.write(final_text)
        
    print(f"\n🎉 Taxonomy figure prompt saved to: {OUTPUT_MD_PATH}")
    generate_taxonomy_tex()


if __name__ == "__main__":
    generate_taxonomy_markdown()
