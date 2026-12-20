import os
import re
import time
import random
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from das_method.config import GLOBAL_OUTPUT_DIR, GLOBAL_INTEGRATE_VISUAL_REFS_WORKERS
from das_method.model_clients import LLM_MODEL_NAME, LLM_PROFILE, get_llm_client


def request_visual_sentence(messages):
    options = {}
    if LLM_PROFILE != "minimal":
        options.update(temperature=0.7, max_tokens=512)
    if LLM_PROFILE == "qwen":
        options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return get_llm_client().chat.completions.create(
        model=LLM_MODEL_NAME, messages=messages, **options
    )


def read_text(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def write_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def extract_tag(text, tag_name):
    pattern = rf"<{tag_name}>(.*?)</{tag_name}>"
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1).strip() if match else None


def strip_markdown_fence(text):
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\n", "", text)
    text = re.sub(r"\n```$", "", text)
    return text.strip()


def extract_label_commands(tex_text):
    return re.findall(r"\\label\{([^}]+)\}", tex_text)


def extract_cite_commands(tex_text):
    return re.findall(r"\\cite\{([^}]+)\}", tex_text)


def extract_ref_labels(tex_text):
    labels = []
    for cmd in ["cref", "Cref", "ref", "autoref"]:
        for content in re.findall(rf"\\{cmd}\{{([^}}]+)\}}", tex_text):
            labels.extend([x.strip() for x in content.split(",") if x.strip()])
    return labels


def extract_latex_command_args(tex_text, command_name):
    """
    Extract braced LaTeX command arguments, including nested braces.
    """
    results = []
    prefix = "\\" + command_name + "{"
    start = 0

    while True:
        idx = tex_text.find(prefix, start)
        if idx == -1:
            break

        brace_start = idx + len(prefix) - 1
        arg_start = brace_start + 1
        depth = 1
        i = arg_start

        while i < len(tex_text):
            ch = tex_text[i]

            if ch == "\\" and i + 1 < len(tex_text) and tex_text[i + 1] in "{}":
                i += 2
                continue

            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    results.append(tex_text[arg_start:i].strip())
                    start = i + 1
                    break

            i += 1
        else:
            break

    return results

def extract_includegraphics_paths(tex_text):
    """Extract image paths from LaTeX \\includegraphics{...} commands."""
    return re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_text)


def resolve_existing_png_path(output_dir, asset_tex_path, tex_text):
    """
    Resolve a PNG path referenced by a figure tex file.
    """
    candidates = []

    for raw_path in extract_includegraphics_paths(tex_text):
        raw_path = raw_path.strip()
        if not raw_path:
            continue

        if not raw_path.lower().endswith(".png"):
            continue

        if os.path.isabs(raw_path):
            candidates.append(raw_path)
        else:
            candidates.append(os.path.join(output_dir, raw_path))
            candidates.append(os.path.join(os.path.dirname(output_dir), raw_path))
            candidates.append(os.path.join(os.path.dirname(asset_tex_path), os.path.basename(raw_path)))

    fallback_png = os.path.splitext(os.path.basename(asset_tex_path))[0] + ".png"
    candidates.append(os.path.join(os.path.dirname(asset_tex_path), fallback_png))

    seen = set()
    for path in candidates:
        norm_path = os.path.normpath(path)
        if norm_path in seen:
            continue
        seen.add(norm_path)

        if os.path.exists(norm_path):
            return norm_path

    return ""

def split_subsection_header(section_tex):
    """
    Split sec_3_x.tex into subsection header and body.

    Default generated form:
    \\subsection{...}\\label{sec_3_x}
    Body...
    """
    lines = section_tex.splitlines(keepends=True)
    if not lines:
        return "", ""

    first_line = lines[0]
    if "\\subsection" in first_line and "\\label{" in first_line:
        return first_line, "".join(lines[1:])

    m = re.search(r"(\\subsection\{.*?\\label\{sec_3_\d+\}\s*)", section_tex, re.DOTALL)
    if m:
        return m.group(1), section_tex[m.end():]

    return "", section_tex


def target_refs_exist(tex_text, expected_ref_labels):
    """Return whether text already contains all target cref/ref labels."""
    if not expected_ref_labels:
        return False
    existing_refs = set(extract_ref_labels(tex_text))
    return all(label in existing_refs for label in expected_ref_labels)


def method_l2_opening_has_refs(section_tex, expected_ref_labels):
    """
    Check whether a Methods L2 opening sentence already contains target refs.
    """
    _, body = split_subsection_header(section_tex)
    body = body.lstrip()
    if not body:
        return False

    first_sentence_match = re.search(r"\.(?:\s+|$)", body)
    first_sentence = body[:first_sentence_match.end()] if first_sentence_match else body[:500]
    return target_refs_exist(first_sentence, expected_ref_labels)


def sec_2_2_opening_paragraph_has_refs(section_tex, expected_ref_labels):
    """
    Check whether sec_2_2 opening prose before the first run-in heading has refs.
    """
    _, body = split_subsection_header(section_tex)
    body = body.lstrip()
    if not body:
        return False

    opening_region = body.split(r"\textbf{", 1)[0].strip()
    return target_refs_exist(opening_region, expected_ref_labels)


def survey_pipeline_paragraph_has_refs(section_tex, expected_ref_labels):
    """
    Check whether the Introduction Survey Pipeline paragraph has target refs.
    """
    m = re.search(
        r"(\\textbf\{Survey Pipeline\.\}.*?)(?=\n\s*\\textbf\{|$)",
        section_tex,
        re.DOTALL
    )
    if not m:
        return False

    return target_refs_exist(m.group(1), expected_ref_labels)


def extract_subsection_title_and_label(section_tex):
    header, _ = split_subsection_header(section_tex)

    title_match = re.search(r"\\subsection\{(.*?)\}", header, re.DOTALL)
    label_match = re.search(r"\\label\{(sec_\d+(?:_\d+)*)\}", header)

    section_title = title_match.group(1).strip() if title_match else "Unknown Subsection"
    section_label = label_match.group(1).strip() if label_match else ""

    return section_title, section_label

def clean_for_prompt(text, max_chars=12000):
    text = text.strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) > max_chars:
        return text[:max_chars] + "\n\n...[TRUNCATED FOR PROMPT]..."
    return text


def load_table_assets_for_section(output_dir, sec_num):
    """
    sec_num: "3.1", "3.2", ...
    table path: GLOBAL_OUTPUT_DIR/table/Table_3.1.tex
    """
    table_dir = os.path.join(output_dir, "table")
    table_path = os.path.join(table_dir, f"Table_{sec_num}.tex")

    if not os.path.exists(table_path):
        return {
            "path": table_path,
            "labels": [],
            "captions": [],
            "exists": False,
        }

    table_tex = read_text(table_path)

    labels = extract_label_commands(table_tex)
    labels = [x for x in labels if x.startswith("tab:")]

    captions = extract_latex_command_args(table_tex, "caption")

    return {
        "path": table_path,
        "labels": labels,
        "captions": captions,
        "exists": True,
    }


def load_figure_assets_for_section(output_dir, sec_num):
    """
    sec_num: "3.1", "3.2", ...
    figure path: GLOBAL_OUTPUT_DIR/figure/Figure_3.1.tex
    """
    figure_dir = os.path.join(output_dir, "figure")
    figure_path = os.path.join(figure_dir, f"Figure_{sec_num}.tex")

    if not os.path.exists(figure_path):
        return {
            "path": figure_path,
            "labels": [],
            "captions": [],
            "exists": False,
            "png_exists": False,
            "png_path": "",
        }

    figure_tex = read_text(figure_path)

    labels = extract_label_commands(figure_tex)
    labels = [x for x in labels if x.startswith("fig:")]

    captions = extract_latex_command_args(figure_tex, "caption")
    png_path = resolve_existing_png_path(output_dir, figure_path, figure_tex)

    return {
        "path": figure_path,
        "labels": labels,
        "captions": captions,
        "exists": True,
        "png_exists": bool(png_path),
        "png_path": png_path,
    }

def load_figure_asset_by_filename(output_dir, filename):
    """
    Load a specific figure tex asset by filename under GLOBAL_OUTPUT_DIR/figure/.
    Example:
    - Figure_taxonomy.tex
    - Figure_trend.tex
    - Figure_timeline.tex
    """
    figure_dir = os.path.join(output_dir, "figure")
    figure_path = os.path.join(figure_dir, filename)

    if not os.path.exists(figure_path):
        return {
            "path": figure_path,
            "labels": [],
            "captions": [],
            "exists": False,
            "png_exists": False,
            "png_path": "",
        }

    figure_tex = read_text(figure_path)

    labels = extract_label_commands(figure_tex)
    labels = [x for x in labels if x.startswith("fig:")]

    captions = extract_latex_command_args(figure_tex, "caption")
    png_path = resolve_existing_png_path(output_dir, figure_path, figure_tex)

    return {
        "path": figure_path,
        "labels": labels,
        "captions": captions,
        "exists": True,
        "png_exists": bool(png_path),
        "png_path": png_path,
    }


def format_expected_ref_groups(expected_ref_groups):
    return " and ".join(
        [f"\\cref{{{','.join(group)}}}" for group in expected_ref_groups]
    )


def validate_special_figure_sentence(sentence, expected_ref_groups):
    if not sentence:
        return False, "empty output"

    if "\n" in sentence:
        return False, "output contains newline"

    if "\\cite{" in sentence:
        return False, "sentence must not contain \\cite{}"

    if "\\label{" in sentence:
        return False, "sentence must not create \\label{}"

    if "\\section" in sentence or "\\subsection" in sentence or "\\subsubsection" in sentence:
        return False, "sentence must not contain section commands"

    lower = sentence.lower()
    if "below" in lower or "above" in lower:
        return False, "do not use positional words such as below or above"

    if "\\Cref{" in sentence or "\\ref{" in sentence or "\\autoref{" in sentence:
        return False, "use only lowercase \\cref{...}"

    cref_matches = re.findall(r"\\cref\{([^}]+)\}", sentence)

    if len(cref_matches) != len(expected_ref_groups):
        return (
            False,
            f"sentence must contain exactly {len(expected_ref_groups)} \\cref{{...}} command(s)"
        )

    actual_groups = [
        [x.strip() for x in content.split(",") if x.strip()]
        for content in cref_matches
    ]

    for idx, expected in enumerate(expected_ref_groups):
        if actual_groups[idx] != expected:
            return (
                False,
                f"wrong cref labels at position {idx + 1}. "
                f"Expected exactly \\cref{{{','.join(expected)}}}, "
                f"but got \\cref{{{','.join(actual_groups[idx])}}}"
            )

    if len(sentence.split()) > 80:
        return False, "sentence is too long"

    if not sentence.endswith("."):
        return False, "sentence must end with a period"

    return True, ""


def fallback_special_figure_sentence(special_key, expected_ref_groups):
    refs = [f"\\cref{{{','.join(group)}}}" for group in expected_ref_groups]

    if special_key == "sec_2_2":
        if len(refs) >= 2:
            return (
                f"The chronological progression in {refs[0]} and the yearly distributional statistics in {refs[1]} "
                f"jointly contextualize the technological roadmap developed in this subsection."
            )

        return (
            f"The visual evidence in {refs[0]} contextualizes the technological roadmap developed in this subsection."
        )
    if special_key == "sec_1_survey_pipeline":
        return (
            f"The taxonomy in {refs[0]} provides the structural map for this pipeline, connecting perception, "
            f"planning, coordination, and communication domains across the survey."
        )

    return f"The visual overview in {' and '.join(refs)} provides structural context for the following discussion."


def extract_runin_heading_body(section_tex, heading_regex):
    """
    Extract only the paragraph body after a run-in bold heading such as:
    \\textbf{Survey Pipeline.}
    """
    m = re.search(heading_regex, section_tex)
    if not m:
        return ""

    after = section_tex[m.end():]

    next_heading = re.search(r"\n\s*\\textbf\{[^}]+\}", after)
    if next_heading:
        body = after[:next_heading.start()]
    else:
        body = after

    return body.strip()


def generate_special_figure_sentence_with_llm(
    special_key,
    section_title,
    section_label,
    target_body,
    figure_items,
    insertion_target,
):
    """
    Generate one sentence for special figure-only insertion cases.
    figure_items: list of dicts, each with labels/captions/path.
    """
    expected_ref_groups = [item["labels"] for item in figure_items]
    expected_refs_text = format_expected_ref_groups(expected_ref_groups)

    figure_caption_lines = []
    for item in figure_items:
        ref = f"\\cref{{{','.join(item['labels'])}}}"
        caption_text = " ".join(item.get("captions", [])) if item.get("captions") else "No caption extracted."
        figure_caption_lines.append(f"- {ref}: {caption_text}")

    figure_caption_text = "\n".join(figure_caption_lines)
    target_body = clean_for_prompt(target_body, max_chars=10000)

    system_prompt = (
        "You are an academic LaTeX revision assistant. "
        "Your task is to write exactly ONE natural sentence that introduces the provided figure reference(s). "
        "The sentence must read like a natural part of the paragraph, not a post-hoc inserted pointer. "
        "Use the section title, target paragraph/body, and figure caption(s) to make the sentence specific. "
        "Do not rewrite the surrounding text. Do not add paper citations. Do not create labels. "
        "Use only lowercase \\cref{...} for figure references. "
        "Do not mention positional words such as below or above."
    )

    if special_key == "sec_2_2":
        if len(figure_items) >= 2:
            special_instruction = (
                "This sentence will be inserted at the beginning of the Technological History and Roadmap subsection. "
                "It should connect the chronological timeline figure and the yearly method-trend statistics to the historical roadmap. "
                "Do not repeat the first paragraph's specific claims about locomotion modes, morphing chassis, or individual platforms."
            )
        else:
            special_instruction = (
                "This sentence will be inserted at the beginning of the Technological History and Roadmap subsection. "
                "Only one valid figure is available, so introduce that figure as visual evidence for the historical roadmap. "
                "Do not imply that another missing figure is also present. "
                "Do not repeat the first paragraph's specific claims about locomotion modes, morphing chassis, or individual platforms."
            )
    elif special_key == "sec_1_survey_pipeline":
        special_instruction = (
            "This sentence will be inserted immediately after the run-in heading \\textbf{Survey Pipeline.}. "
            "It should explain that the taxonomy figure provides the structural map behind the survey pipeline. "
            "Do not repeat the paragraph's existing claim that the paper proceeds from foundational concepts to implementation strategies."
        )
    else:
        special_instruction = "Write a compact bridge that introduces the figure reference(s) naturally."

    user_prompt = f"""
Section title:
{section_title}

Section label:
{section_label}

Insertion target:
{insertion_target}

Existing target text:
{target_body}

Required figure references:
{expected_refs_text}

Figure captions:
{figure_caption_text}

Special instruction:
{special_instruction}

Requirements:
1. Output exactly ONE sentence.
2. The sentence MUST contain exactly these figure references in this order: {expected_refs_text}
3. Use only lowercase \\cref{{...}}.
4. Do NOT add any \\cite{{...}}.
5. Do NOT create any \\label{{...}}.
6. Do NOT mention "below" or "above".
7. Do NOT rewrite, quote, or summarize the surrounding paragraph.
8. Avoid formulaic openings such as "To provide", "To frame", or "This figure".
9. The sentence must end with a period.
10. Output only the sentence wrapped in:
<VISUAL_REF_SENTENCE>
...
</VISUAL_REF_SENTENCE>
""".strip()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    last_error = ""
    for attempt in range(3):
        try:
            res = request_visual_sentence(messages)

            raw_text = res.choices[0].message.content.strip()
            sentence = normalize_model_sentence(raw_text)

            ok, err = validate_special_figure_sentence(sentence, expected_ref_groups)
            if ok:
                return sentence, "llm"

            last_error = err
            messages.append({"role": "assistant", "content": raw_text})
            messages.append({
                "role": "user",
                "content": (
                    f"Format Error: {err}\n"
                    f"Please regenerate exactly ONE valid sentence. "
                    f"It MUST contain exactly {expected_refs_text}, no citations, no labels, no markdown."
                )
            })

        except Exception as e:
            last_error = type(e).__name__
            print(f"    ⚠️ Special-figure LLM attempt {attempt + 1}/3 failed: {type(e).__name__}")
            if attempt < 2:
                sleep_time = 3 + random.uniform(1.0, 2.0)
                print(f"      ⏳ API congestion detected. Retrying in {sleep_time:.2f} seconds...")
                time.sleep(sleep_time)

    print(f"    ⚠️ Falling back to deterministic special-figure sentence. Last error: {last_error}")
    return fallback_special_figure_sentence(special_key, expected_ref_groups), "fallback"


def insert_sentence_after_runin_heading(section_tex, heading_regex, sentence, watched_labels=None):
    """
    Insert or replace the first sentence immediately after a run-in heading.
    Used for:
    \\textbf{Survey Pipeline.}
    """
    watched_labels = set(watched_labels or [])

    m = re.search(heading_regex, section_tex)
    if not m:
        return None

    prefix = section_tex[:m.start()]
    heading_text = section_tex[m.start():m.end()].rstrip()
    suffix = section_tex[m.end():]

    suffix_stripped = suffix.lstrip()
    leading_space = suffix[:len(suffix) - len(suffix_stripped)]

    if suffix_stripped:
        first_sentence_match = re.search(r"\.(?:\s+|$)", suffix_stripped)
        if first_sentence_match:
            first_sentence_end = first_sentence_match.end()
            first_sentence = suffix_stripped[:first_sentence_end].strip()
            rest_body = suffix_stripped[first_sentence_end:].lstrip()

            if watched_labels and any(label in first_sentence for label in watched_labels):
                return prefix + heading_text + " " + sentence + (" " + rest_body if rest_body else "\n")

        return prefix + heading_text + " " + sentence + " " + suffix_stripped

    return prefix + heading_text + " " + sentence + "\n"

def fallback_visual_sentence(table_labels, figure_labels=None):
    table_cref = ",".join(table_labels)
    figure_labels = figure_labels or []

    if figure_labels:
        figure_cref = ",".join(figure_labels)
        return (
            f"To situate the following discussion, \\cref{{{table_cref}}} summarizes representative methods, "
            f"core attributes, and methodological highlights, while \\cref{{{figure_cref}}} illustrates the "
            f"architectural flow and logical organization of this subsection."
        )

    return (
        f"To situate the following discussion, the representative-method taxonomy in "
        f"\\cref{{{table_cref}}} summarizes core attributes and methodological highlights for this subsection."
    )


def normalize_model_sentence(text):
    tagged = extract_tag(text, "VISUAL_REF_SENTENCE")
    if not tagged:
        tagged = extract_tag(text, "TABLE_REF_SENTENCE")

    if tagged:
        text = tagged

    text = strip_markdown_fence(text)
    text = text.strip()

    text = re.sub(r"\s+", " ", text).strip()

    text = text.strip('"').strip("'").strip()

    return text


def validate_visual_sentence(sentence, table_labels, figure_labels=None):
    figure_labels = figure_labels or []

    if not sentence:
        return False, "empty output"

    if "\n" in sentence:
        return False, "output contains newline"

    if "\\cite{" in sentence:
        return False, "sentence must not contain \\cite{}"

    if "\\label{" in sentence:
        return False, "sentence must not create \\label{}"

    if "\\section" in sentence or "\\subsection" in sentence or "\\subsubsection" in sentence:
        return False, "sentence must not contain section commands"

    lower = sentence.lower()
    if "below" in lower or "above" in lower:
        return False, "do not use positional words such as below or above"

    if "\\Cref{" in sentence or "\\ref{" in sentence or "\\autoref{" in sentence:
        return False, "use only lowercase \\cref{...}"

    cref_matches = re.findall(r"\\cref\{([^}]+)\}", sentence)

    expected_groups = [table_labels]
    if figure_labels:
        expected_groups.append(figure_labels)

    if len(cref_matches) != len(expected_groups):
        return (
            False,
            f"sentence must contain exactly {len(expected_groups)} \\cref{{...}} command(s)"
        )

    actual_groups = [
        [x.strip() for x in content.split(",") if x.strip()]
        for content in cref_matches
    ]

    for idx, expected in enumerate(expected_groups):
        if actual_groups[idx] != expected:
            return (
                False,
                f"wrong cref labels at position {idx + 1}. "
                f"Expected exactly \\cref{{{','.join(expected)}}}, "
                f"but got \\cref{{{','.join(actual_groups[idx])}}}"
            )

    if len(sentence.split()) > 75:
        return False, "sentence is too long"

    if not sentence.endswith("."):
        return False, "sentence must end with a period"

    return True, ""


def generate_visual_sentence_with_llm(
    section_title,
    section_label,
    section_body,
    table_labels,
    table_captions,
    figure_labels=None,
    figure_captions=None,
):
    figure_labels = figure_labels or []
    figure_captions = figure_captions or []

    expected_table_cref = f"\\cref{{{','.join(table_labels)}}}"
    expected_figure_cref = f"\\cref{{{','.join(figure_labels)}}}" if figure_labels else ""

    if figure_labels:
        expected_refs_text = f"{expected_table_cref} and {expected_figure_cref}"
        reference_requirement = (
            f"The sentence MUST contain exactly these two references, in this order:\n"
            f"1. Table reference: {expected_table_cref}\n"
            f"2. Figure reference: {expected_figure_cref}"
        )
    else:
        expected_refs_text = expected_table_cref
        reference_requirement = (
            f"The sentence MUST contain exactly this table reference: {expected_table_cref}"
        )

    table_caption_text = "\n".join([f"- {c}" for c in table_captions]) if table_captions else "No table caption extracted."
    figure_caption_text = "\n".join([f"- {c}" for c in figure_captions]) if figure_captions else "No figure caption extracted."
    section_body = clean_for_prompt(section_body, max_chars=12000)

    system_prompt = (
        "You are an academic LaTeX revision assistant. "
        "Your task is to write exactly ONE natural opening sentence for a Methods subsection. "
        "The sentence must briefly guide the reader to the provided table and figure while reading like a natural first sentence of the subsection, not a post-hoc inserted pointer. "
        "Use the subsection title, existing subsection body, table caption, and figure caption to make the sentence specific to this subsection. "
        "Avoid formulaic openings such as repeated 'To frame...', 'To provide...', or 'This section...'. "
        "Do not echo the wording of the existing first sentence; instead, write a compact bridge that complements it. "
        "The inserted sentence must NOT repeat the main proposition of the existing first sentence. "
        "Do not reuse long phrases from the existing first sentence. "
        "If the existing first sentence already defines the section scope, the inserted sentence should only introduce how the table and figure organize the taxonomy and workflow, without restating the section's research objective. "
        "Do not rewrite the section. Do not add paper citations. Do not create labels. "
        "Use only lowercase \\cref{...} for all table and figure references."
    )

    user_prompt = f"""
Section title:
{section_title}

Section label:
{section_label}

Existing subsection body:
{section_body}

Reference requirement:
{reference_requirement}

Table captions:
{table_caption_text}

Figure captions:
{figure_caption_text}

Write exactly ONE sentence to insert at the beginning of this subsection body.

Requirements:
1. The sentence MUST contain exactly the required table and figure references: {expected_refs_text}
2. It should read naturally before the existing first sentence and should not feel like a mechanically inserted template.
3. Do NOT start the sentence directly with \\cref unless it is grammatically necessary.Also avoid overused lead-ins such as "To frame", "To provide", "To organize", "Before detailing", or "As a compact overview" unless no better wording fits.
4. Write the sentence as a smooth conceptual bridge: the table should be introduced as a taxonomy/comparison of methods, while the figure should be introduced as a structural or process-level view of the subsection.
5. Be specific to this subsection by using concrete concepts from the table and figure captions. Avoid generic phrases such as "representative methods, core attributes, taxonomy dimensions, and methodological highlights" unless the caption itself requires them.
6. Avoid repeating key nouns or verbs from the existing first sentence. If the next sentence already says "This section examines" or "The following analysis begins", your sentence should not repeat "discussion", "analysis", or "section" unnecessarily.
7. Do NOT mention "below" or "above".
8. Do NOT add any \\cite{{...}}.
9. Do NOT rewrite, quote, or summarize the existing subsection body.
10. Do NOT repeat the main proposition or long phrases from the existing first sentence. If the first sentence already defines the section scope, only explain how the table and figure organize the taxonomy and workflow.
11. Output only the sentence wrapped in:
<VISUAL_REF_SENTENCE>
...
</VISUAL_REF_SENTENCE>
""".strip()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    last_error = ""
    for attempt in range(3):
        try:
            res = request_visual_sentence(messages)

            raw_text = res.choices[0].message.content.strip()
            sentence = normalize_model_sentence(raw_text)

            ok, err = validate_visual_sentence(sentence, table_labels, figure_labels)
            if ok:
                return sentence, "llm"

            last_error = err
            messages.append({"role": "assistant", "content": raw_text})
            messages.append({
                "role": "user",
                "content": (
                    f"Format Error: {err}\n"
                    "Please regenerate exactly ONE valid natural opening sentence. "
                    f"It MUST contain exactly {expected_refs_text}, no citations, no labels, no markdown. "
                    "Do not start directly with \\cref unless unavoidable, and avoid generic template wording. "
                    "Do not repeat the existing first sentence's main proposition or reuse long phrases from it."
                )
            })

        except Exception as e:
            last_error = type(e).__name__
            print(f"    ⚠️ Visual-reference LLM attempt {attempt + 1}/3 failed: {type(e).__name__}")
            if attempt < 2:
                sleep_time = 3 + random.uniform(1.0, 2.0)
                print(f"      ⏳ API congestion detected. Retrying in {sleep_time:.2f} seconds...")
                time.sleep(sleep_time)

    print(f"    ⚠️ Falling back to deterministic visual-reference sentence. Last error: {last_error}")
    return fallback_visual_sentence(table_labels, figure_labels), "fallback"
    
def insert_sentence_after_subsection_header(section_tex, sentence, table_labels=None, figure_labels=None, separate_paragraph=False):
    header, body = split_subsection_header(section_tex)

    watched_labels = set((table_labels or []) + (figure_labels or []))

    if not header:
        return sentence + "\n" + section_tex

    body_stripped = body.lstrip()
    leading_space = body[:len(body) - len(body_stripped)]
    separator = "\n\n" if separate_paragraph else " "

    if body_stripped:
        first_sentence_match = re.search(r"\.(?:\s+|$)", body_stripped)
        if first_sentence_match:
            first_sentence_end = first_sentence_match.end()
            first_sentence = body_stripped[:first_sentence_end].strip()
            rest_body = body_stripped[first_sentence_end:].lstrip()

            if watched_labels and any(label in first_sentence for label in watched_labels):
                return header + leading_space + sentence + (separator + rest_body if rest_body else "\n")

        return header + leading_space + sentence + separator + body_stripped

    return header + leading_space + sentence + "\n"


def validate_final_section(original_tex, revised_tex, expected_ref_labels):
    """
    Lightweight safety check: citations and labels remain unchanged, new refs exist.
    """
    original_cites = extract_cite_commands(original_tex)
    revised_cites = extract_cite_commands(revised_tex)
    if original_cites != revised_cites:
        return False, "Original \\cite{...} commands changed."

    original_labels = extract_label_commands(original_tex)
    revised_labels = extract_label_commands(revised_tex)
    if original_labels != revised_labels:
        return False, "Original \\label{...} commands changed."

    revised_refs = set(extract_ref_labels(revised_tex))
    missing = [x for x in expected_ref_labels if x not in revised_refs]
    if missing:
        return False, f"Missing inserted visual references: {missing}"

    return True, ""


def find_method_l2_section_files(output_dir):
    """
    Identify Methods Level-2 section files by filename:
    sec_3_1.tex, sec_3_2.tex, ...
    """
    files = []
    for name in os.listdir(output_dir):
        m = re.fullmatch(r"sec_3_(\d+)\.tex", name)
        if m:
            idx = int(m.group(1))
            files.append((idx, os.path.join(output_dir, name)))

    files.sort(key=lambda x: x[0])
    return files


def integrate_one_section(section_path, output_dir, dry_run=False, use_llm=True):
    basename = os.path.basename(section_path)
    m = re.fullmatch(r"sec_3_(\d+)\.tex", basename)
    if not m:
        return "SKIP", f"{basename}: not a Methods L2 section."

    sec_idx = m.group(1)
    sec_num = f"3.{sec_idx}"

    table_assets = load_table_assets_for_section(output_dir, sec_num)
    if not table_assets["exists"]:
        return "SKIP", f"{basename}: table file not found: {table_assets['path']}"

    table_labels = table_assets["labels"]
    if not table_labels:
        return "SKIP", f"{basename}: no table labels found in {table_assets['path']}"

    figure_assets = load_figure_assets_for_section(output_dir, sec_num)
    if not figure_assets["exists"]:
        return "SKIP", f"{basename}: figure tex file not found: {figure_assets['path']}"

    if not figure_assets["png_exists"]:
        return "SKIP", f"{basename}: figure png file not found for {figure_assets['path']}"

    figure_labels = figure_assets["labels"]
    if not figure_labels:
        return "SKIP", f"{basename}: no figure labels found in {figure_assets['path']}"
    expected_refs = table_labels + figure_labels

    original_tex = read_text(section_path)

    if method_l2_opening_has_refs(original_tex, expected_refs):
        return "SKIP", f"{basename}: opening sentence already references all table/figure labels {expected_refs}"
    section_title, section_label = extract_subsection_title_and_label(original_tex)
    _, section_body = split_subsection_header(original_tex)

    print(f"\n[VisualRef] Processing {basename}")
    print(f"  Section: {section_title}")
    print(f"  Table: {table_assets['path']}")
    print(f"  Table Labels: {table_labels}")
    print(f"  Figure: {figure_assets['path']}")
    print(f"  Figure PNG: {figure_assets['png_path']}")
    print(f"  Figure Labels: {figure_labels}")

    if use_llm:
        sentence, source = generate_visual_sentence_with_llm(
            section_title=section_title,
            section_label=section_label,
            section_body=section_body,
            table_labels=table_labels,
            table_captions=table_assets["captions"],
            figure_labels=figure_labels,
            figure_captions=figure_assets["captions"],
        )
    else:
        sentence = fallback_visual_sentence(table_labels, figure_labels)
        source = "fallback"

    ok, err = validate_visual_sentence(sentence, table_labels, figure_labels)
    if not ok:
        return "ERROR", f"{basename}: generated sentence invalid even after fallback: {err}"

    revised_tex = insert_sentence_after_subsection_header(
        original_tex,
        sentence,
        table_labels=table_labels,
        figure_labels=figure_labels,
        separate_paragraph=(os.path.basename(section_path) == "sec_2_2.tex"),
    )

    ok, err = validate_final_section(original_tex, revised_tex, expected_refs)
    if not ok:
        return "ERROR", f"{basename}: final validation failed: {err}"

    if dry_run:
        return "DRY_RUN", f"{basename}: would insert/replace [{source}] sentence:\n  {sentence}"

    write_text(section_path, revised_tex)

    return "OK", f"{basename}: inserted/replaced [{source}] sentence:\n  {sentence}"

def integrate_sec_2_2_figures(output_dir, dry_run=False, use_llm=True):
    section_path = os.path.join(output_dir, "sec_2_2.tex")
    basename = "sec_2_2.tex"

    if not os.path.exists(section_path):
        return "SKIP", f"{basename}: section file not found."

    figure_filenames = ["Figure_timeline.tex", "Figure_trend.tex"]
    figure_items = []

    for filename in figure_filenames:
        asset = load_figure_asset_by_filename(output_dir, filename)

        if not asset["exists"]:
            print(f"  ⚠️ [SKIP FIGURE] {basename}: figure tex file not found: {asset['path']}")
            continue

        if not asset["png_exists"]:
            print(f"  ⚠️ [SKIP FIGURE] {basename}: figure png file not found for {asset['path']}")
            continue

        if not asset["labels"]:
            print(f"  ⚠️ [SKIP FIGURE] {basename}: no figure labels found in {asset['path']}")
            continue

        figure_items.append(asset)

    if not figure_items:
        return "SKIP", f"{basename}: no valid figure png files found for Figure_timeline/Figure_trend."

    expected_ref_groups = [item["labels"] for item in figure_items]
    expected_refs = [label for group in expected_ref_groups for label in group]

    original_tex = read_text(section_path)

    if sec_2_2_opening_paragraph_has_refs(original_tex, expected_refs):
        return "SKIP", f"{basename}: opening paragraph already references all history/trend figure labels {expected_refs}"
    
    section_title, section_label = extract_subsection_title_and_label(original_tex)
    _, section_body = split_subsection_header(original_tex)

    print(f"\n[SpecialFigureRef] Processing {basename}")
    print(f"  Section: {section_title}")
    for item in figure_items:
        print(f"  Figure: {item['path']}")
        print(f"  Figure PNG: {item['png_path']}")
        print(f"  Labels: {item['labels']}")

    if use_llm:
        sentence, source = generate_special_figure_sentence_with_llm(
            special_key="sec_2_2",
            section_title=section_title,
            section_label=section_label,
            target_body=section_body,
            figure_items=figure_items,
            insertion_target="Beginning of sec_2_2 subsection body",
        )
    else:
        sentence = fallback_special_figure_sentence("sec_2_2", expected_ref_groups)
        source = "fallback"

    ok, err = validate_special_figure_sentence(sentence, expected_ref_groups)
    if not ok:
        return "ERROR", f"{basename}: generated sentence invalid even after fallback: {err}"

    revised_tex = insert_sentence_after_subsection_header(
        original_tex,
        sentence,
        table_labels=[],
        figure_labels=expected_refs,
        separate_paragraph=True,
    )

    ok, err = validate_final_section(original_tex, revised_tex, expected_refs)
    if not ok:
        return "ERROR", f"{basename}: final validation failed: {err}"

    if dry_run:
        return "DRY_RUN", f"{basename}: would insert/replace [{source}] sentence:\n  {sentence}"

    write_text(section_path, revised_tex)

    return "OK", f"{basename}: inserted/replaced [{source}] sentence:\n  {sentence}"


def integrate_sec_1_survey_pipeline_figure(output_dir, dry_run=False, use_llm=True):
    section_path = os.path.join(output_dir, "sec_1.tex")
    basename = "sec_1.tex"

    if not os.path.exists(section_path):
        return "SKIP", f"{basename}: section file not found."

    asset = load_figure_asset_by_filename(output_dir, "Figure_taxonomy.tex")
    if not asset["exists"]:
        return "SKIP", f"{basename}: figure tex file not found: {asset['path']}"

    if not asset["png_exists"]:
        return "SKIP", f"{basename}: figure png file not found for {asset['path']}"

    if not asset["labels"]:
        return "SKIP", f"{basename}: no figure labels found in {asset['path']}"

    figure_items = [asset]
    expected_ref_groups = [asset["labels"]]
    expected_refs = [label for group in expected_ref_groups for label in group]

    original_tex = read_text(section_path)

    if survey_pipeline_paragraph_has_refs(original_tex, expected_refs):
        return "SKIP", f"{basename}: Survey Pipeline paragraph already references all taxonomy figure labels {expected_refs}"
    
    heading_regex = r"\\textbf\{Survey Pipeline\.\}\s*"
    target_body = extract_runin_heading_body(original_tex, heading_regex)

    if not target_body:
        return "SKIP", f"{basename}: cannot find \\textbf{{Survey Pipeline.}} paragraph."

    print(f"\n[SpecialFigureRef] Processing {basename} / Survey Pipeline")
    print(f"  Figure: {asset['path']}")
    print(f"  Figure PNG: {asset['png_path']}")
    print(f"  Labels: {asset['labels']}")

    if use_llm:
        sentence, source = generate_special_figure_sentence_with_llm(
            special_key="sec_1_survey_pipeline",
            section_title="Introduction",
            section_label="sec_1",
            target_body=target_body,
            figure_items=figure_items,
            insertion_target="Immediately after \\textbf{Survey Pipeline.}",
        )
    else:
        sentence = fallback_special_figure_sentence("sec_1_survey_pipeline", expected_ref_groups)
        source = "fallback"

    ok, err = validate_special_figure_sentence(sentence, expected_ref_groups)
    if not ok:
        return "ERROR", f"{basename}: generated sentence invalid even after fallback: {err}"

    revised_tex = insert_sentence_after_runin_heading(
        original_tex,
        heading_regex=heading_regex,
        sentence=sentence,
        watched_labels=expected_refs,
    )

    if revised_tex is None:
        return "ERROR", f"{basename}: failed to insert after \\textbf{{Survey Pipeline.}}"

    ok, err = validate_final_section(original_tex, revised_tex, expected_refs)
    if not ok:
        return "ERROR", f"{basename}: final validation failed: {err}"

    if dry_run:
        return "DRY_RUN", f"{basename}: would insert/replace [{source}] sentence after Survey Pipeline heading:\n  {sentence}"

    write_text(section_path, revised_tex)

    return "OK", f"{basename}: inserted/replaced [{source}] sentence after Survey Pipeline heading:\n  {sentence}"

def integrate_visual_references(
    output_dir,
    dry_run=False,
    use_llm=True,
    workers=GLOBAL_INTEGRATE_VISUAL_REFS_WORKERS,
):
    print(f"[VisualRef] output_dir={output_dir}")
    print(f"[VisualRef] dry_run={dry_run}, use_llm={use_llm}, workers={workers}")

    stats = {"OK": 0, "SKIP": 0, "ERROR": 0, "DRY_RUN": 0}
    jobs = []

    section_files = find_method_l2_section_files(output_dir)
    if not section_files:
        print(f"[VisualRef] No sec_3_x.tex files found in {output_dir}")
    else:
        print(f"[VisualRef] Found {len(section_files)} Methods L2 section files.")
        for _, section_path in section_files:
            jobs.append({
                "name": os.path.basename(section_path),
                "func": integrate_one_section,
                "kwargs": {
                    "section_path": section_path,
                    "output_dir": output_dir,
                    "dry_run": dry_run,
                    "use_llm": use_llm,
                },
            })

    jobs.append({
        "name": "sec_2_2.tex",
        "func": integrate_sec_2_2_figures,
        "kwargs": {
            "output_dir": output_dir,
            "dry_run": dry_run,
            "use_llm": use_llm,
        },
    })

    jobs.append({
        "name": "sec_1.tex / Survey Pipeline",
        "func": integrate_sec_1_survey_pipeline_figure,
        "kwargs": {
            "output_dir": output_dir,
            "dry_run": dry_run,
            "use_llm": use_llm,
        },
    })

    if not jobs:
        print("[VisualRef] No jobs to process.")
        return stats

    max_workers = max(1, int(workers))
    print(f"[VisualRef] Total jobs to process: {len(jobs)}")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_job = {
            executor.submit(job["func"], **job["kwargs"]): job
            for job in jobs
        }

        for future in as_completed(future_to_job):
            job = future_to_job[future]
            job_name = job["name"]

            try:
                status, msg = future.result()
            except Exception as e:
                status, msg = "ERROR", f"{job_name}: crashed during integration: {e}"

            stats[status] = stats.get(status, 0) + 1
            print(f"[{status}] {msg}")

    print("\n[VisualRef Summary]")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    return stats

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Post-process Methods L2 sections by inserting table and figure references."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=GLOBAL_OUTPUT_DIR,
        help="Directory containing sec_3_x.tex, table/Table_3.x.tex, and figure/Figure_3.x.tex files.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=GLOBAL_INTEGRATE_VISUAL_REFS_WORKERS,
        help="Number of concurrent section-level reference insertion workers. Default reads config.GLOBAL_INTEGRATE_VISUAL_REFS_WORKERS.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Preview changes without modifying files.",
    )
    parser.add_argument(
        "--no_llm",
        action="store_true",
        help="Disable LLM generation and use deterministic fallback sentences.",
    )

    args = parser.parse_args()

    stats = integrate_visual_references(
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        use_llm=not args.no_llm,
        workers=args.workers,
    )

    if stats["ERROR"]:
        raise SystemExit(f"Visual reference updates failed in {stats['ERROR']} jobs.")
