import os
import json
import re
from das_method.config import (
    GLOBAL_OUTPUT_DIR,
    GLOBAL_KEY_INFO_DIR,
    GLOBAL_PDF_EXTRACT_DIR,
    GLOBAL_RETRIEVAL_RESULTS_PATH,
    resolve_project_path,
)
from das_method.model_clients import call_llm_without_thinking


META_INFO_DIR = GLOBAL_KEY_INFO_DIR
PDF_EXTRACT_DIR = GLOBAL_PDF_EXTRACT_DIR


# In-memory metadata cache populated by pre_load_paper_metadata().
# Stage 2 already loads the metadata for assigned papers; Stage 2.5 can reuse it
# to obtain basic_info.file_path without reading the same JSON again.
METADATA_CACHE = {}

# arxiv_id -> source_metadata_file
METADATA_PATH_INDEX = None


CJK_OR_FULLWIDTH_PATTERN = re.compile(
    r'[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\u3000-\u303F\uFF00-\uFFEF]'
)


def _strip_latex_protected_spans_for_language_check(text: str) -> str:
    """
    Remove citation/ref/math protected spans before language checks.
    """
    if not text:
        return ""

    safe_text = str(text)

    safe_text = re.sub(
        r'\\(?:cite|Cref|cref|ref|autoref|label|url)\{[^{}]*\}',
        ' ',
        safe_text
    )

    safe_text = re.sub(r'\$\$.*?\$\$', ' ', safe_text, flags=re.DOTALL)
    safe_text = re.sub(r'(?<!\\)\$.*?(?<!\\)\$', ' ', safe_text, flags=re.DOTALL)
    safe_text = re.sub(r'\\\[.*?\\\]', ' ', safe_text, flags=re.DOTALL)
    safe_text = re.sub(
        r'\\begin\{([a-zA-Z*]+)\}.*?\\end\{\1\}',
        ' ',
        safe_text,
        flags=re.DOTALL
    )

    return safe_text


def find_non_english_fragments(text: str, max_hits: int = 5, window: int = 35):
    """
    Return non-English fragments so fast_self_check can give precise feedback.
    """
    check_text = _strip_latex_protected_spans_for_language_check(text)
    fragments = []

    for match in CJK_OR_FULLWIDTH_PATTERN.finditer(check_text):
        start = max(0, match.start() - window)
        end = min(len(check_text), match.end() + window)
        snippet = check_text[start:end]
        snippet = re.sub(r'\s+', ' ', snippet).strip()

        if snippet and snippet not in fragments:
            fragments.append(snippet)

        if len(fragments) >= max_hits:
            break

    return fragments


def language_purity_errors(draft_text: str):
    """
    Shared language-purity check for generated English survey text.
    """
    fragments = find_non_english_fragments(draft_text)

    if not fragments:
        return []

    return [
        "Language Error: Your draft contains non-English / Chinese / full-width characters. "
        "This is a strictly English academic survey. You MUST rewrite every offending fragment "
        "into fluent academic English and remove all Chinese or full-width characters. "
        f"Offending fragment(s): {fragments}"
    ]


def extract_citation_ids_from_text(text: str):
    """Extract citation IDs from all \\cite{...} commands."""
    ids = set()
    if not text:
        return ids

    for cite_content in re.findall(r'\\cite\{([^}]+)\}', text):
        for item in cite_content.split(","):
            cid = item.strip()
            if cid:
                ids.add(cid)

    return ids


def citation_integrity_errors(draft_text: str, valid_ids=None, require_metadata_exists=True):
    """
    Global citation integrity checks for format, whitelist, and metadata.
    """
    errors = []
    citation_ids = extract_citation_ids_from_text(draft_text)

    if not citation_ids:
        return errors

    invalid_format_ids = sorted([
        cid for cid in citation_ids
        if not re.match(r'^\d{4}\.\d{4,5}$', cid)
    ])
    if invalid_format_ids:
        errors.append(
            f"Citation Format Error: Found invalid citation IDs {invalid_format_ids}. "
            "Every citation must be a real arXiv-style ID such as 2303.09014."
        )

    if valid_ids is not None:
        valid_canon_ids = {canonicalize_paper_id(x) for x in valid_ids}
        fake_ids = sorted([
            cid for cid in citation_ids
            if canonicalize_paper_id(cid) not in valid_canon_ids
        ])
        if fake_ids:
            errors.append(
                f"Citation Hallucination Error: Found citations not in the global outline/retrieval whitelist: {fake_ids}. "
                "These IDs must be deleted or replaced with real assigned papers."
            )

    if require_metadata_exists:
        missing_metadata_ids = []
        for cid in citation_ids:
            if re.match(r'^\d{4}\.\d{4,5}$', cid):
                json_path = get_metadata_json_path_by_pid(cid)
                if not json_path or not os.path.exists(json_path):
                    missing_metadata_ids.append(cid)

        if missing_metadata_ids:
            errors.append(
                f"Citation Metadata Error: These cited paper IDs cannot be resolved to metadata JSON: {sorted(set(missing_metadata_ids))}. "
                "They are likely hallucinated and must not appear in the final draft."
            )

    return errors

def final_draft_integrity_check(draft_text: str, valid_ids=None, node=None, p_id="final"):
    """
    Final gate before writing .tex files.
    """
    errors = []
    props = get_node_properties(node) if isinstance(node, dict) else {}

    errors.extend(language_purity_errors(draft_text))
    errors.extend(
        citation_integrity_errors(
            draft_text=draft_text,
            valid_ids=valid_ids,
            require_metadata_exists=True
        )
    )

    if props.get("is_problem_def"):
        if "$$" in draft_text or r"\[" in draft_text:
            errors.append(
                "Math Numbering Error: Core formulas in Problem Definition must use numbered "
                "`\\begin{equation}\\label{...} ... \\end{equation}` blocks; `$$...$$` and `\\[...\\]` are forbidden."
            )
        errors.extend(display_math_linebreak_errors(draft_text, line_limit=78))

    return errors


def final_language_purity_check(draft_text: str, node=None, p_id="final"):
    """
    Backward-compatible wrapper for language-only checks.
    """
    return language_purity_errors(draft_text)

def normalize_section_heading(title: str) -> str:
    """
    Normalize a section title for exact heading classification.

    Examples:
    - "0 Abstract" -> "abstract"
    - "3.1.6 Discussion" -> "discussion"
    - "3.1.5 Hierarchical Task Abstraction" -> "hierarchical task abstraction"
    """
    title = str(title or "").strip().lower()
    title = re.sub(r"^\d+(?:\.\d+)*\s+", "", title)
    title = re.sub(r"\s+", " ", title)
    return title

def get_node_properties(node):
    """
    Return section routing properties derived from the Stage 1 section_id/title tree.
    """
    sec_id = str(node.get('section_id', '')).strip().lower()
    title = str(node.get('title', '')).strip()
    title_lower = title.lower()
    heading_name = normalize_section_heading(title)
    level = node.get('level', 1)
    sub_sections = node.get('sub_sections', [])

    sec_parts = sec_id.split("_")
    method_l2_sec_id = ""

    is_method_chapter = sec_id == "sec_3"
    is_discussion_heading = heading_name == "discussion"
    is_method_l2 = bool(re.fullmatch(r"sec_3_\d+", sec_id)) and level == 2 and not is_discussion_heading
    is_method_l3 = bool(re.fullmatch(r"sec_3_\d+_\d+", sec_id)) and level == 3 and not is_discussion_heading

    if is_method_l2:
        method_l2_sec_id = sec_id
    elif is_method_l3:
        method_l2_sec_id = "_".join(sec_parts[:3])
    
    props = {
        "is_abstract": heading_name == "abstract",
        "is_intro_main": sec_id == "sec_1",
        "is_intro_p1": "introduction (part 1" in title_lower,
        "is_intro_p2": "introduction (part 2" in title_lower,
        "is_problem_def": sec_id == "sec_2_1",
        "is_local_discussion": is_discussion_heading and level > 1,
        "is_global_conclusion": sec_id == "sec_5",
        "is_challenge_sub": sec_id.startswith("sec_4_1") and level >= 3,
        "is_prospect_sub": sec_id.startswith("sec_4_2") and level >= 3,
        "is_method_chapter": is_method_chapter,
        "is_method_l2": is_method_l2,
        "is_method_l3": is_method_l3,
        "is_method_scope_node": is_method_l2 or is_method_l3,
        "method_l2_sec_id": method_l2_sec_id,
        "is_parent_node": len(sub_sections) > 0 and sec_id != "sec_1",
        "is_leaf_node": len(sub_sections) == 0,
        "sibling_context": node.get("sibling_context", ""),
        "sec_id": sec_id,
        "level": level,
        "evidence_search_mode": node.get("_evidence_search_mode", "off"),
        "length_profile": node.get("_length_profile", "long")
    }
    
    
    props["is_reflective"] = props["is_local_discussion"] or props["is_global_conclusion"]
    
    props["needs_global_context"] = (
        props["is_intro_main"] or 
        props["is_problem_def"] or 
        props["is_challenge_sub"] or 
        props["is_prospect_sub"] or 
        props["is_global_conclusion"]
    )
    
    props["is_forbidden_route_a"] = (
        props["is_intro_main"] or props["is_intro_p1"] or props["is_intro_p2"] or 
        props["is_reflective"] or props["is_prospect_sub"] or props["is_challenge_sub"] or
        props["is_problem_def"]
    )
    
    return props

def canonicalize_paper_id(pid):
    """Extract a canonical arXiv ID from a local ID, path, or filename."""
    pid = str(pid).strip()
    m = re.search(r'\d{4}\.\d{4,5}', pid)
    return m.group(0) if m else pid

def resolve_retrieval_results_path():
    """
    Resolve the query_plan_hybrid_results.jsonl path from retrieval output.

    Do not read this path from outline_config because old outline files can
    contaminate new runs.
    """
    if GLOBAL_RETRIEVAL_RESULTS_PATH and os.path.exists(GLOBAL_RETRIEVAL_RESULTS_PATH):
        return GLOBAL_RETRIEVAL_RESULTS_PATH

    if os.path.isfile(GLOBAL_KEY_INFO_DIR) and GLOBAL_KEY_INFO_DIR.endswith(".jsonl"):
        return GLOBAL_KEY_INFO_DIR

    if os.path.isdir(GLOBAL_KEY_INFO_DIR):
        preferred = os.path.join(GLOBAL_KEY_INFO_DIR, "query_plan_hybrid_results.jsonl")
        if os.path.exists(preferred):
            return preferred

        jsonl_files = [
            os.path.join(GLOBAL_KEY_INFO_DIR, f)
            for f in os.listdir(GLOBAL_KEY_INFO_DIR)
            if f.endswith(".jsonl")
        ]
        if jsonl_files:
            return sorted(jsonl_files)[0]

    return None


def build_metadata_path_index():
    """
    Build an arxiv_id -> source_metadata_file index from retrieval JSONL.
    """
    index = {}
    retrieval_jsonl = resolve_retrieval_results_path()

    if not retrieval_jsonl or not os.path.exists(retrieval_jsonl):
        print("⚠️ Retrieval JSONL not found. Metadata loading will fall back to old directory mode.")
        return index

    total_rows = 0
    indexed_rows = 0

    try:
        with open(retrieval_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                total_rows += 1

                try:
                    obj = json.loads(line)
                    row = obj.get("result", obj) if isinstance(obj, dict) else {}

                    arxiv_id = str(row.get("arxiv_id", "")).strip()
                    source_metadata_file = str(row.get("source_metadata_file", "")).strip()

                    if not arxiv_id or not source_metadata_file:
                        continue

                    source_metadata_file = resolve_project_path(source_metadata_file)

                    if not os.path.exists(source_metadata_file):
                        continue

                    canon = canonicalize_paper_id(arxiv_id)
                    index[arxiv_id] = source_metadata_file
                    index[canon] = source_metadata_file
                    indexed_rows += 1

                except Exception:
                    continue

        print(
            f"📚 [Metadata Index] Loaded {indexed_rows} metadata paths "
            f"from retrieval JSONL: {retrieval_jsonl} "
            f"(total rows scanned: {total_rows})"
        )

    except Exception as e:
        print(f"⚠️ Failed to build metadata path index from retrieval JSONL: {e}")

    return index


def get_metadata_json_path_by_pid(pid):
    """
    Resolve a metadata JSON path for a paper ID.
    """
    global METADATA_PATH_INDEX

    pid = str(pid).strip()
    canon = canonicalize_paper_id(pid)

    if METADATA_PATH_INDEX is None:
        METADATA_PATH_INDEX = build_metadata_path_index()

    if pid in METADATA_PATH_INDEX:
        return METADATA_PATH_INDEX[pid]
    if canon in METADATA_PATH_INDEX:
        return METADATA_PATH_INDEX[canon]

    old_path_candidates = [
        os.path.join(META_INFO_DIR, f"{pid}_processed.json"),
        os.path.join(META_INFO_DIR, f"{canon}_processed.json"),
    ]

    for path in old_path_candidates:
        if os.path.exists(path):
            return path

    if os.path.isdir(META_INFO_DIR):
        for root_dir, _, files in os.walk(META_INFO_DIR):
            for file in files:
                if file.endswith(".json") and canon in file:
                    return os.path.join(root_dir, file)

    return None


def format_metadata_slim(data):
    """
    [Stage 1: Macro Planning] 
    Slim metadata for macro planning.
    """
    basic = data.get("basic_info", {})
    cat = data.get("categorization", {})
    tech = data.get("technical_attributes", {})
    method = data.get("method_details", {})
    logic = data.get("research_logic", {})
    
    file_path = basic.get('file_path', '')
    pid = basic.get('arxiv_id', '')
    if not pid and file_path:
        pid = os.path.basename(file_path).split('.md')[0]
    pid = canonicalize_paper_id(pid) if pid else 'N/A'
    
    task = cat.get("task_category", "")
    tech_tags = [v for k, v in tech.items() if v and isinstance(v, str)]
    tags = [task] + tech_tags if task else tech_tags
    tags_str = " | ".join([t for t in tags if t])
    
    return f"""
[Paper: {basic.get('title', 'Unknown')}]
- ID: {pid}
- Method Name: {method.get('method_name', 'N/A')}
- Tags: {tags_str}
- Key Innovation: {"; ".join(method.get('innovations', []))}
- Core Insight: {logic.get('key_insights', 'N/A')}
"""
def format_metadata_full(data):
    """
    [Stage 2: Meso Planning] 
    Full metadata for method analysis and critical discussion.
    """
    basic = data.get("basic_info", {})
    tech = data.get("technical_attributes", {})
    method = data.get("method_details", {})
    eval_info = data.get("evaluation", {})
    logic = data.get("research_logic", {})
    
    file_path = basic.get('file_path', '')
    pid = basic.get('arxiv_id', '')
    if not pid and file_path:
        pid = os.path.basename(file_path).split('.md')[0]
    pid = canonicalize_paper_id(pid) if pid else 'N/A'
    
    tech_stack = f"Backbone: {tech.get('backbone_model', 'N/A')} | Paradigm: {tech.get('learning_paradigm', 'N/A')} | Pipeline: {tech.get('pipeline_type', 'N/A')}"
    
    results_str = ""
    if "main_results" in eval_info and eval_info["main_results"]:
        for res in eval_info["main_results"]:
            dataset = res.get('dataset', 'Unknown Task')
            metric = res.get('metric', 'Metric')
            value = res.get('value', 'N/A')
            comparison = res.get('comparison', '')
            comp_str = f" ({comparison})" if comparison else ""
            results_str += f"  * {dataset}: {metric} = {value}{comp_str}\n"
    else:
        results_str = "  * N/A\n"

    return f"""
[Paper: {basic.get('title', 'Unknown')}]
- ID: {pid}
- Method Name: {method.get('method_name', 'N/A')}
- Tech Stack: {tech_stack}
- Key Innovation: {"; ".join(method.get('innovations', []))}
- Architecture Details: {method.get('architecture_description', 'N/A')}
- Motivation & Insights: {logic.get('motivation', 'N/A')} -> {logic.get('key_insights', 'N/A')}
- Evaluation Metrics:
{results_str.rstrip()}
- Limitations: {eval_info.get('limitations', 'N/A')}
"""
def pre_load_paper_metadata(paper_ids, mode="slim"):
    """Load metadata in slim or full mode."""
    if not paper_ids:
        return "No papers assigned."

    combined_text = []
    for pid in paper_ids:
        pid = str(pid).strip()

        data, err = load_metadata_json_by_pid(pid)

        if err or not data:
            combined_text.append(f"[ID: {pid}] Metadata not found. Error: {err}")
            continue

        try:
            text = format_metadata_slim(data) if mode == "slim" else format_metadata_full(data)
            combined_text.append(text)
        except Exception as e:
            combined_text.append(f"[ID: {pid}] Error while formatting metadata: {str(e)}")
            
    return "\n".join(combined_text)

def load_metadata_json_by_pid(pid):
    """
    Load one metadata JSON file, using retrieval JSONL paths first.
    """
    pid = str(pid).strip()
    canon = canonicalize_paper_id(pid)

    if pid in METADATA_CACHE:
        return METADATA_CACHE[pid], None
    if canon in METADATA_CACHE:
        return METADATA_CACHE[canon], None

    json_path = get_metadata_json_path_by_pid(pid)
    if not json_path or not os.path.exists(json_path):
        return None, f"metadata_not_found: {pid}"

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Cache both requested id and canonical arXiv id.
        METADATA_CACHE[pid] = data
        METADATA_CACHE[canon] = data

        # Also cache IDs inferred from metadata.basic_info.file_path if available.
        file_path = data.get("basic_info", {}).get("file_path", "")
        if file_path:
            local_from_path = os.path.basename(file_path).split(".md")[0]
            METADATA_CACHE[local_from_path] = data
            METADATA_CACHE[canonicalize_paper_id(local_from_path)] = data

        return data, None

    except Exception as e:
        return None, f"metadata_read_error: {pid}: {e}"


def clean_and_trim_markdown(content):
    """
    Clean long markdown before evidence search.
    """
    SAFE_CHAR_LIMIT = 220000
    HARD_CHAR_LIMIT = 300000
    EXTREME_CHAR_LIMIT = 400000

    if not content:
        return content

    content = re.sub(
        r'<table.*?>.*?</table>',
        '\n...[TABLE OMITTED FOR SPEED]...\n',
        content,
        flags=re.DOTALL | re.IGNORECASE
    )

    content = re.sub(r'!\[.*?\]\(.*?\)', '', content)

    if len(content) <= SAFE_CHAR_LIMIT:
        return content

    tail_section_pattern = re.compile(
        r'^\s*(?:#{1,6}\s*|\*\*?\s*)?'
        r'(?:\d+(?:\.\d+)*\.?\s*|[IVXLCDM]+\.?\s*)?'
        r'(?:References?|Bibliography|Works\s+Cited|\u53c2\u8003\u6587\u732e)(?:\s+(?:and\s+notes|[A-Z]|[IVX]+|\d+))?'
        r'(?:\s*[:：.-]\s*.*)?'
        r'\**\s*$',
        re.IGNORECASE | re.MULTILINE
    )

    matches = list(tail_section_pattern.finditer(content))
    if matches:
        threshold = len(content) * 0.4
        valid_matches = [m for m in matches if m.start() > threshold]

        if valid_matches:
            cut_idx = valid_matches[0].start()
            content = content[:cut_idx] + "\n\n...[REFERENCES & APPENDICES OMITTED BY PREPROCESSOR]..."

    if len(content) > EXTREME_CHAR_LIMIT:
        return (
            content[:HARD_CHAR_LIMIT]
            + "\n\n...[Content exceeded 400k characters after cleaning; kept first 300k characters for evidence search]..."
        )

    if len(content) > HARD_CHAR_LIMIT:
        return content[:HARD_CHAR_LIMIT] + "\n\n...[Content truncated to 300k characters for evidence search]..."

    return content
def load_paper_content_from_file_path(file_path):
    """Load markdown directly from metadata.basic_info.file_path."""
    if not file_path:
        return None

    if not os.path.exists(file_path):
        print(f"❌ MD file not found: {file_path}")
        return None

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return clean_and_trim_markdown(f.read())
    except Exception as e:
        print(f"❌ Error reading {file_path}: {e}")
        return None


def ask_llm_for_evidence(content, query, pid):
    """Ask the LLM to read the source text and extract a precise answer."""
    sys_prompt = (
        "You are an expert academic data extractor. "
        "Your task is to answer a specific query based ONLY on the provided paper content. "
        "1. Be extremely precise. If asked for exact values, extract the exact numbers or equations. "
        "2. Keep the answer concise (about 100 words). "
        "3. If the requested information is absolutely NOT present in the text, you MUST reply with exactly: 'NOT_FOUND'."
    )
    user_prompt = f"=== PAPER CONTENT ===\n{content}\n=== END CONTENT ===\n\nQUERY: {query}\n\nDirect factual answer:"
    
    try:
        return call_llm_without_thinking(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            retries=1,
            error_prefix=f"Evidence extraction API Error for {pid}",
        )
    except Exception as e:
        return f"Error analyzing paper {pid}: {e}"

def search_evidence_by_file_path(paper_id, file_path, query):
    """Run evidence lookup for a single paper using an explicit file path."""
    print(f"\n[Tools] Starting single-paper evidence lookup: paper={paper_id}, query='{query}' ...")

    content = load_paper_content_from_file_path(file_path)
    if not content:
        return None, False

    print(f"   -> 🧠 Analyzing full text for {paper_id}...")
    ans = ask_llm_for_evidence(content, query, paper_id)

    if ans.strip().upper() == "NOT_FOUND":
        return None, True

    return f"[Source: {paper_id}] Extracted Answer: {ans}", True

def run_lite_evidence_search(evidence_request, allowed_paper_ids, max_requests=1):
    """
    Lightweight Stage 2.5 source-text lookup for missing metadata details.
    """
    if not evidence_request:
        return "", 0

    if isinstance(evidence_request, dict):
        evidence_request = [evidence_request]

    allowed_raw = {str(pid).strip() for pid in allowed_paper_ids}
    allowed_canon_map = {canonicalize_paper_id(pid): str(pid).strip() for pid in allowed_paper_ids}

    results = []
    executed_count = 0

    for req in evidence_request:
        if executed_count >= max_requests:
            break

        if not isinstance(req, dict):
            continue

        req_pid = str(req.get("paper_id", "") or req.get("pid", "")).strip()
        query = str(req.get("query", "")).strip()
        reason = str(req.get("reason", "")).strip()

        if not req_pid or not query:
            continue

        req_canon = canonicalize_paper_id(req_pid)

        if req_pid in allowed_raw:
            actual_pid = req_pid
        elif req_canon in allowed_canon_map:
            actual_pid = allowed_canon_map[req_canon]
        else:
            results.append(f"[Skipped] Evidence request for unauthorized paper_id: {req_pid}")
            continue

        meta, err = load_metadata_json_by_pid(actual_pid)
        if err or not meta:
            results.append(f"[Skipped] {actual_pid}: {err}")
            continue

        file_path = meta.get("basic_info", {}).get("file_path", "")
        if not file_path:
            results.append(f"[Skipped] {actual_pid}: missing metadata.basic_info.file_path")
            continue

        evidence, did_execute = search_evidence_by_file_path(actual_pid, file_path, query)
        if did_execute:
            executed_count += 1

        if evidence:
            reason_str = f"\nReason: {reason}" if reason else ""
            results.append(f"{evidence}{reason_str}")

    if not results:
        return "", executed_count

    return "\n\n".join(results), executed_count

def display_math_linebreak_errors(draft_text, line_limit=78):
    """
    Check display math for two-column overflow risks.
    """
    errors = []

    display_math_blocks = []

    display_math_blocks.extend(re.findall(r'\$\$(.*?)\$\$', draft_text, re.DOTALL))

    display_math_blocks.extend(re.findall(r'\\\[(.*?)\\\]', draft_text, re.DOTALL))

    env_pattern = (
        r'\\begin\{'
        r'(equation\*?|align\*?|gather\*?|multline\*?|flalign\*?|eqnarray\*?)'
        r'\}'
        r'(.*?)'
        r'\\end\{\1\}'
    )
    display_math_blocks.extend([m[1] for m in re.findall(env_pattern, draft_text, re.DOTALL)])

    for math_content in display_math_blocks:
        raw = math_content.strip()
        if not raw:
            continue

        content = re.sub(r'\\label\{[^}]+\}', '', raw).strip()

        has_aligned_like = bool(
            re.search(r'\\begin\{(?:aligned|alignedat|split|array)\*?\}', content)
        )

        has_real_linebreak = bool(re.search(r'(?<!\\)\\\\(?![a-zA-Z])', content))
        has_alignment_mark = bool(re.search(r'(?<!\\)&', content))

        inner = re.sub(r'\\begin\{(?:aligned|alignedat|split|array)\*?\}', '', content)
        inner = re.sub(r'\\end\{(?:aligned|alignedat|split|array)\*?\}', '', inner)

        physical_lines = [
            x.strip()
            for x in re.split(r'(?<!\\)\\\\(?![a-zA-Z])', inner)
            if x.strip()
        ]

        if has_aligned_like and not has_alignment_mark:
            errors.append(
                "Math Formatting Error: You used an `aligned/split` environment without any `&` alignment points. "
                "Add `&` at logical breakpoints such as equals signs or plus signs."
            )

        compact_total = re.sub(r'\s+', '', inner)
        if has_aligned_like and not has_real_linebreak and len(compact_total) > line_limit:
            errors.append(
                "Math Formatting Error: You used `aligned/split` without real `\\\\` line breaks. "
                "In a two-column paper, split long formulas manually at `=`, `+`, `-`, `\\sum`, or `\\mathbb{E}`."
            )

        for line in physical_lines:
            line_no_spacing = re.sub(r'\s+', '', line)

            line_no_spacing = re.sub(r'\\(?:quad|qquad|,|;|:|!)', '', line_no_spacing)

            if len(line_no_spacing) > line_limit:
                errors.append(
                    f"Math Formatting Error: A display-math line is too long after whitespace removal "
                    f"({len(line_no_spacing)} > {line_limit}). Use `aligned`/`split` and `\\\\` line breaks."
                )
                break

    return errors
    
def repair_repeated_intro_mini_heading(draft_text: str) -> str:
    """
    Remove duplicated Introduction Part 2 mini-headings.

    Examples:
    \\textbf{Survey Pipeline.} \\textbf{Survey Pipeline.} The structural map ...
    -> \\textbf{Survey Pipeline.} The structural map ...

    \\textbf{Survey Pipeline.} Survey Pipeline. The structural map ...
    -> \\textbf{Survey Pipeline.} The structural map ...
    """
    if not draft_text:
        return draft_text

    fixed = str(draft_text)

    heading_patterns = [
        r"Survey Pipeline",
        r"Contributions?",
        r"Scope",
    ]

    for heading_pattern in heading_patterns:
        pattern = (
            rf'^(\\textbf\{{\s*(?:\d\.\s*)?{heading_pattern}\s*\.?\}}\s*[:\.]?\s*)'
            rf'(?:\s*\\textbf\{{\s*(?:\d\.\s*)?{heading_pattern}\s*\.?\}}\s*[:\.]?\s*|\s*{heading_pattern}\s*[\.:：-]\s*)+'
        )
        fixed = re.sub(pattern, r'\1', fixed, count=1, flags=re.IGNORECASE)

    return fixed


def fast_self_check(draft_text, point_plan_text, previous_paragraphs_context, node, p_id, global_valid_ids=None, check_phase="MICRO_DRAFTING"):
    """
    Python-driven fast objective self-check.
    """
    errors = []
    clean_draft = draft_text.strip()

    is_micro_revision = str(check_phase).upper() == "MICRO_REVISION"
    
    props = get_node_properties(node)
    title = node.get("title", "")
    is_intro_p1 = props.get("is_intro_p1")
    is_intro_p2 = props.get("is_intro_p2")
    is_challenge_sub = props.get("is_challenge_sub")
    is_reflective = props.get("is_reflective")
    is_navigational_parent = props.get("is_parent_node")
    is_prospect_sub = props.get("is_prospect_sub")

    is_no_bold_allowed = is_navigational_parent or is_reflective or is_intro_p1 or is_prospect_sub
    if clean_draft and not clean_draft.endswith(('.', '$$', '?', '!', r'\end{enumerate}', r'\end{itemize}')):
        errors.append(
            "Paragraph Completeness Error: The paragraph does not end with a sentence terminator or closing environment. "
            "It may be truncated; output a complete paragraph with a normal ending."
        )
        
    if is_navigational_parent and re.search(r'\\cite\{', draft_text):
        errors.append("Citation Error: Navigational parent chapters must not contain any `\\cite{...}` citations. Remove all citations.")

    if is_challenge_sub:
        if r"\begin{enumerate}" not in clean_draft or r"\end{enumerate}" not in clean_draft:
            errors.append("Formatting Error: 4.1 subsections must use `\\begin{enumerate}[label=\\textbf{\\textit{\\arabic*)}}]` for challenge items; do not manually type `1) 2)` numbering.")
        else:
            parts = clean_draft.split(r"\begin{enumerate}")
            if len(parts) == 1 or len(parts[0].strip()) < 50:
                 errors.append("Formatting Error: Add an overarching summary paragraph before `\\begin{enumerate}`.")
                 
            items_text = parts[1] if len(parts) > 1 else ""
            points_list = re.split(r'\\item', items_text)[1:]
            
            if len(points_list) < 2:
                errors.append("Formatting Error: The enumerate environment must contain at least two `\\item` challenge points.")
                
            for idx, pt in enumerate(points_list):
                pt = pt.replace(r"\end{enumerate}", "").strip()
                sentences = [s for s in re.split(r'[.!?]+(?=\s|$)', pt) if len(s.strip()) > 5]
                if len(sentences) > 5:
                    errors.append(f"Length Error: Challenge item {idx+1} is too long ({len(sentences)} sentences). Compress it to 1-2 focused sentences.")
    else:
        normalized_draft = re.sub(r'\n\s*\n', '\n\n', clean_draft)
        
        text_for_newline_check = re.sub(r'\\begin\{.*?\}.*?\\end\{.*?\}', '', normalized_draft, flags=re.DOTALL)
        
        if "\n\n" in text_for_newline_check:
            errors.append("Singularity Error: The draft contains blank lines (`\\n\\n`) and creates physical paragraph breaks. "
                          "Output exactly one continuous paragraph and remove extra blank lines.")
        if is_no_bold_allowed:
            if r"\textbf{" in clean_draft:
                errors.append(f"Formatting Error: Section ({title}) must not use bold mini-headings. Output plain academic prose and remove `\\textbf{{...}}`.")
        else:
            if not is_intro_p2 and clean_draft.count(r"\textbf{") > 1:
                errors.append("Singularity Error: The draft contains multiple `\\textbf{...}` mini-headings. Keep only the heading for the assigned theme.")
    
    planned_ids_raw = set()
    for match in re.findall(r'\\cite\{([^}]+)\}', point_plan_text):
        planned_ids_raw.update([c.strip() for c in match.split(',') if c.strip()])
        
    draft_ids = set()
    for match in re.findall(r'\\cite\{([^}]+)\}', draft_text):
        draft_ids.update([c.strip() for c in match.split(',') if c.strip()])

    planned_ids = set()

    if global_valid_ids is not None:
        valid_canon_ids = {canonicalize_paper_id(pid) for pid in global_valid_ids}

        planned_ids = {
            pid for pid in planned_ids_raw
            if canonicalize_paper_id(pid) in valid_canon_ids
        }

        errors.extend(
            citation_integrity_errors(
                draft_text=draft_text,
                valid_ids=global_valid_ids,
                require_metadata_exists=True
            )
        )
    else:
        planned_ids = planned_ids_raw
        errors.extend(
            citation_integrity_errors(
                draft_text=draft_text,
                valid_ids=None,
                require_metadata_exists=True
            )
        )

    is_intro = props.get("is_intro_main") or props.get("is_intro_p1") or props.get("is_intro_p2")
    if not is_intro and not is_micro_revision:
        missing = planned_ids - draft_ids
        if missing:
            errors.append(f"Missing Citation: The <point_plan> required citations {missing}, but the draft omitted them.")
    
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', draft_text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    for i in range(len(sentences) - 1):
        cites_1_raw = re.findall(r'\\cite\{([^}]+)\}', sentences[i])
        cites_1 = set([c.strip() for match in cites_1_raw for c in match.split(',') if c.strip()])
        
        cites_2_raw = re.findall(r'\\cite\{([^}]+)\}', sentences[i+1])
        cites_2 = set([c.strip() for match in cites_2_raw for c in match.split(',') if c.strip()])
        
        if cites_1 and cites_2 and cites_2.issubset(cites_1):
            errors.append(
                f"Duplicate Citation: Two adjacent sentences repeat redundant citations {cites_2}.\n"
                "Action: Remove the duplicate citation from the later sentence; do not merge the sentences into a run-on sentence."
            )
            break

    if not (is_intro_p2 and "Contributions" in clean_draft):
        for idx, s in enumerate(sentences):
            word_count = len(s.split())
            limit = 150 if is_intro else 80
            if word_count > limit:
                snippet = s[:40] + " ... " + s[-40:] if len(s) > 60 else s
                errors.append(
                    f"Run-on Sentence: This sentence is too long ({word_count} words): '{snippet}'.\n"
                    f"Action: Split it into 2-3 shorter sentences and reduce chained subordinate clauses."
                )
                break

    if is_intro:
        max_sentences = 35
    elif is_challenge_sub:
        max_sentences = 30
    elif is_navigational_parent:
        max_sentences = 6
    elif props.get("is_prospect_sub"):
        max_sentences = 7
    else:
        max_sentences = 12

    if len(sentences) < 1 and not is_challenge_sub and not is_intro_p2:
        errors.append("Paragraph Scope: The paragraph is too short and lacks synthesis; expand it.")
    elif len(sentences) > max_sentences:
        errors.append(
            f"Paragraph Scope: The paragraph is too long ({len(sentences)} sentences; limit {max_sentences}). "
            f"Remove redundancy and keep only core technical content."
        )
    
    
    is_strict_ban = (
        props.get("is_abstract") or is_intro or 
        str(props.get("sec_id", "")).startswith("sec_4") or 
        props.get("is_global_conclusion")
    )
    
    is_problem_def = props.get("is_problem_def")
    
    if is_intro_p1:
        if draft_text.strip().startswith(r"\textbf{"):
            errors.append(f"Formatting Error: Introduction (Part 1) paragraphs must not start with `\\textbf{{...}}`; start directly with prose.")
    elif is_intro_p2:
        clean_draft = draft_text.strip()
        plan_lower = point_plan_text.lower()

        repaired_intro_heading = repair_repeated_intro_mini_heading(clean_draft)
        if repaired_intro_heading != clean_draft:
            errors.append(
                "Redundant Mini-Heading Error: Introduction (Part 2) contains a repeated mini-heading. "
                "Keep exactly one leading mini-heading, such as `\\textbf{Survey Pipeline.}`, "
                "and start the body directly after it."
            )
        
        if re.match(r'^\\textbf\{\s*(\d\.\s*)?Survey Pipeline\s*\.?\}[:\.]?\s*', clean_draft, re.IGNORECASE):
            if not re.search(r'(?:[Ss]ection|\\c?ref|\\Cref)', clean_draft):
                errors.append("Content Error: The Survey Pipeline paragraph must explicitly navigate upcoming sections using `\\cref{...}`.")
                    
        elif re.match(r'^\\textbf\{\s*(\d\.\s*)?Contributions?\s*\.?\}[:\.]?\s*', clean_draft, re.IGNORECASE):
            pass 
            
        elif re.match(r'^\\textbf\{\s*(\d\.\s*)?Scope\s*\.?\}[:\.]?\s*', clean_draft, re.IGNORECASE):
            pass
            
        else:
            if "contribution" in plan_lower:
                errors.append("Formatting Error: This paragraph must start exactly with `\\textbf{Contributions.} `.")
            elif "scope" in plan_lower:
                errors.append("Formatting Error: This paragraph must start exactly with `\\textbf{Scope.} `.")
            elif "pipeline" in plan_lower or "structure" in plan_lower or "roadmap" in plan_lower:
                errors.append("Formatting Error: This paragraph must start exactly with `\\textbf{Survey Pipeline.} `.")
            else:
                errors.append("Formatting Error: Introduction (Part 2) must start with one of `\\textbf{Contributions.} `, `\\textbf{Scope.} `, or `\\textbf{Survey Pipeline.} `.")
    if is_strict_ban:
        text_to_check = re.sub(r'\\begin\{(enumerate|itemize|description)\}|\\end\{(enumerate|itemize|description)\}|\\item', '', draft_text)
        
        if re.search(r'\$.+?\$', text_to_check) or r"\(" in text_to_check or r"\[" in text_to_check or r"\begin{" in text_to_check:
            errors.append("Math Formatting Error: Abstract, Introduction, Challenges/Prospects, and Conclusion sections must not contain LaTeX formulas. Express concepts in plain academic English.")
            
    elif is_problem_def:
        
        if "$$" in draft_text or r"\[" in draft_text:
            errors.append(
                "Math Numbering Error: Core formulas must use numbered equation environments.\n"
                "-> Replace forbidden unnumbered `$$...$$` or `\\[...\\]` with `\\begin{equation}\\label{eq:your_label} ... \\end{equation}`."
            )
            
        if previous_paragraphs_context:
            if re.search(r'\\[a-zA-Z]+\s*_{?t}?\s*=', draft_text) and re.search(r'\\[a-zA-Z]+\s*_{?t}?\s*=', previous_paragraphs_context):
                errors.append("Math Duplication Error: The current paragraph redefines a core time-indexed variable already defined earlier.")
                
        display_math_blocks = []
        display_math_blocks.extend(re.findall(r'\$\$(.*?)\$\$', draft_text, re.DOTALL))
        display_math_blocks.extend(re.findall(r'\\\[(.*?)\\\]', draft_text, re.DOTALL))
        
        env_maths = re.findall(r'\\begin\{([a-zA-Z*]+)\}(.*?)\\end\{\1\}', draft_text, re.DOTALL)
        display_math_blocks.extend([m[1] for m in env_maths])
        
        for math_content in display_math_blocks:
            math_content = math_content.strip()
            if not math_content:
                continue
            
            if previous_paragraphs_context and math_content in previous_paragraphs_context:
                errors.append("Math Duplication: This display equation exactly repeats an earlier equation; merge the logic or remove it.")

        errors.extend(display_math_linebreak_errors(draft_text, line_limit=78))
                
    else:
        if "$$" in draft_text or r"\[" in draft_text or r"\begin{equation}" in draft_text or r"\begin{align" in draft_text:
            errors.append("Math Formatting Error: This section only allows inline math (`$...$`); convert display math into inline math or prose.")
    draft_no_cite = re.sub(r'\\cite\{[^}]+\}', '', clean_draft)
    bold_texts = re.findall(r'\\textbf\{([^}]+)\}', draft_no_cite)
    for bt in bold_texts:
        if len(bt.split()) > 15:
            errors.append(f"Formatting Error: Bold text is too long ({len(bt.split())} words). Use `\\textbf{{...}}` only for short mini-headings.")
    prohibited_tags = [r"\subsection", r"\section", "###", "<draft>", "</draft>", r"\begin{draft}", r"\end{draft}"]
    for tag in prohibited_tags:
        if tag in draft_text:
            errors.append(f"Formatting Error: Prohibited tag '{tag}' remains in the body. Output clean LaTeX prose only.")

    placeholders = ["[Detail]", "Point 1:", "[Core argument]", "Point 2:", "xxxx", "xxxxx", "XXXX"]
    for ph in placeholders:
        if ph in draft_text:
            errors.append(f"Placeholder Error: Generated placeholder '{ph}' remains. Replace it with real academic text or a real arXiv ID.")

    cites = re.findall(r'\\cite\{([^}]+)\}', draft_text)
    for cite_content in cites:
        if not cite_content.strip():
            errors.append("Citation Format Error: Empty citation tag `\\cite{}` found.")
            continue
            
        if 'x' in cite_content.lower():
            errors.append(f"Citation Placeholder Error: Citation `\\cite{{{cite_content}}}` contains placeholder letter 'x'. Use a real assigned numeric arXiv ID.")
            continue

        individual_cites = [c.strip() for c in cite_content.split(',')]
        for c in individual_cites:
            if not c: continue
            if not re.match(r'^\d{4}\.\d{4,5}$', c):
                errors.append(f"Citation Format Error: Citation '\\cite{{{c}}}' is invalid. Use only numeric arXiv IDs with no extra text or punctuation.")
                break

    text_without_valid_cites = re.sub(r'\\cite\{[^}]+\}', '', draft_text)
    rogue_ids = re.findall(r'\b\d{4}\.\d{4,5}\b', text_without_valid_cites)
    if rogue_ids:
        errors.append(f"Citation Format Error: Bare paper IDs {rogue_ids} found. Every paper ID must be wrapped as `\\cite{{ID}}`.")

    if re.search(r'[\(\[]?Cite:\s*\\cite', draft_text, re.IGNORECASE):
        errors.append("Citation Format Error: Do not prefix citations with mechanical '(Cite: )' or '[Cite: ]' text.")

    if r"\end{enumerate}." in draft_text:
        errors.append("LaTeX Formatting Error: Do not add a period immediately after `\\end{enumerate}`.")
    errors.extend(language_purity_errors(draft_text))
    if re.search(r'\\end\{draft\}', draft_text) or re.search(r'\\begin\{draft\}', draft_text) or "<draft>" in draft_text:
        errors.append("XML Tag Error: `<draft>` or LaTeX-style draft tags remain in the body. The draft body must not contain system wrapper tags.")
    safe_text = draft_text
    
    safe_text = re.sub(r'\\(?:[a-zA-Z]*ref|label|cite)\{[^}]+\}', '', safe_text)
    
    safe_text = re.sub(r'\$\$.*?\$\$', '', safe_text, flags=re.DOTALL)
    safe_text = re.sub(r'(?<!\\)\$.*?(?<!\\)\$', '', safe_text, flags=re.DOTALL)
    safe_text = re.sub(r'\\\[.*?\\\]', '', safe_text, flags=re.DOTALL)
    
    safe_text = re.sub(r'\\begin\{(equation|align|eqnarray|gather|multline|flalign|math|displaymath)\*?\}.*?\\end\{\1\*?\}', '', safe_text, flags=re.DOTALL) 
    
    dangerous_chars = re.findall(r'(?<!\\)[%&_^#]', safe_text)
    if dangerous_chars:
        unique_chars = set(dangerous_chars)
        errors.append(
            f"LaTeX Compilation Error: Unescaped or non-math special characters found: {unique_chars}.\n"
            "-> Variables with superscripts/subscripts, such as `C^3` or `loss_func`, must be in math mode: `$C^3$`, `$loss_{func}$`.\n"
            "-> Literal special characters in text must be escaped: `\\%`, `\\&`, `\\_`, `\\#`."
        )
    
    left_braces = draft_text.count('{')
    right_braces = draft_text.count('}')
    if left_braces != right_braces:
        errors.append(
            f"LaTeX Syntax Error: Unbalanced braces: {left_braces} '{{' but {right_braces} '}}'.\n"
            "Action: Check for unclosed LaTeX commands such as `\\cite{...}`, `\\cref{...}`, `\\textbf{...}`, or math environments."
        )

    begin_tags = re.findall(r'\\begin\{([^}]+)\}', draft_text)
    end_tags = re.findall(r'\\end\{([^}]+)\}', draft_text)
    
    if len(begin_tags) != len(end_tags):
        errors.append(
            f"LaTeX Syntax Error: Environment declarations are unbalanced.\n"
            f"Opened {len(begin_tags)} environments {begin_tags}, but closed {len(end_tags)} environments {end_tags}.\n"
            "Action: Close every LaTeX environment one-to-one, especially nested aligned/equation blocks."
        )
    return errors
 
def repair_unescaped_ampersands_outside_math(text):
    """
    Escape bare ampersands outside math environments.
    """
    if not text:
        return text

    protected = []

    def protect(match):
        protected.append(match.group(0))
        return f"__LATEX_PROTECTED_BLOCK_{len(protected) - 1}__"

    env_pattern = re.compile(
        r"\\begin\{(?:equation|align|aligned|gather|multline|flalign|eqnarray|array|tabular|tabularx)\*?\}"
        r".*?"
        r"\\end\{(?:equation|align|aligned|gather|multline|flalign|eqnarray|array|tabular|tabularx)\*?\}",
        re.DOTALL
    )

    text = env_pattern.sub(protect, text)
    text = re.sub(r"\$\$.*?\$\$", protect, text, flags=re.DOTALL)
    text = re.sub(r"\\\[.*?\\\]", protect, text, flags=re.DOTALL)
    text = re.sub(r"(?<!\\)\$.*?(?<!\\)\$", protect, text, flags=re.DOTALL)

    text = re.sub(r"(?<!\\)&", r"\\&", text)

    for i, block in enumerate(protected):
        text = text.replace(f"__LATEX_PROTECTED_BLOCK_{i}__", block)

    return text

def fix_unicode_math_in_draft(text):
    """
    Convert bare Unicode math symbols before checking and compilation.
    """
    if not text: return text
    text = re.sub(r'(?<=[a-zA-Z])\s+-\s+(?=[a-zA-Z])', '-', text)
    
    text = re.sub(r'\\([Cc]?ref)\{([^\}]+)\}', lambda m: '\\' + m.group(1) + '{' + m.group(2).replace('\\', '') + '}', text)
    unicode_math_map = {
        'α': r'\ensuremath{\alpha}', 'β': r'\ensuremath{\beta}', 'γ': r'\ensuremath{\gamma}', 'δ': r'\ensuremath{\delta}',
        'ε': r'\ensuremath{\epsilon}', 'ζ': r'\ensuremath{\zeta}', 'η': r'\ensuremath{\eta}', 'θ': r'\ensuremath{\theta}',
        'ι': r'\ensuremath{\iota}', 'κ': r'\ensuremath{\kappa}', 'λ': r'\ensuremath{\lambda}', 'μ': r'\ensuremath{\mu}',
        'ν': r'\ensuremath{\nu}', 'ξ': r'\ensuremath{\xi}', 'ο': r'\ensuremath{\omicron}', 'π': r'\ensuremath{\pi}',
        'ρ': r'\ensuremath{\rho}', 'σ': r'\ensuremath{\sigma}', 'τ': r'\ensuremath{\tau}', 'υ': r'\ensuremath{\upsilon}',
        'φ': r'\ensuremath{\phi}', 'χ': r'\ensuremath{\chi}', 'ψ': r'\ensuremath{\psi}', 'ω': r'\ensuremath{\omega}',
        'Δ': r'\ensuremath{\Delta}', 'Γ': r'\ensuremath{\Gamma}', 'Θ': r'\ensuremath{\Theta}', 'Λ': r'\ensuremath{\Lambda}',
        'Ξ': r'\ensuremath{\Xi}', 'Π': r'\ensuremath{\Pi}', 'Σ': r'\ensuremath{\Sigma}', 'Φ': r'\ensuremath{\Phi}',
        'Ψ': r'\ensuremath{\Psi}', 'Ω': r'\ensuremath{\Omega}',
        '≤': r'\ensuremath{\le}', '≥': r'\ensuremath{\ge}', '×': r'\ensuremath{\times}', '≈': r'\ensuremath{\approx}',
        '±': r'\ensuremath{\pm}', '≠': r'\ensuremath{\neq}'
    }
    
    for k, v in unicode_math_map.items():
        text = text.replace(k, v)
        
    return text
