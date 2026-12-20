import os
import json
import re
import time
import random
import json_repair
from collections import defaultdict
import concurrent.futures
from das_method.visuals.formatting import escape_latex_cell
from das_method.tools import load_metadata_json_by_pid, normalize_section_heading
from das_method.config import (
    GLOBAL_OUTPUT_DIR,
    GLOBAL_INPUT_CONFIG_PATH,
    GLOBAL_KEY_INFO_DIR,
    GLOBAL_TABLE_GEN_WORKERS,
)
from das_method.model_clients import call_llm_without_thinking


DRAFT_DIR = GLOBAL_OUTPUT_DIR
CONFIG_PATH = GLOBAL_INPUT_CONFIG_PATH
META_INFO_DIR = GLOBAL_KEY_INFO_DIR
TABLE_OUT_DIR = os.path.join(DRAFT_DIR, "table")

MIN_METHODS_PER_SUBSECTION = 3
MAX_METHODS_PER_SUBSECTION = 6
MAX_LINES_PER_TABLE = 62

def is_discussion_heading(title: str) -> bool:
    return normalize_section_heading(title) in {"discussion", "discussions"}

def get_config_info(target_prefix):
    """Read description and key questions for a section prefix."""
    if not os.path.exists(CONFIG_PATH): return "N/A", ""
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
                    if res: return res
            return None
        
        node = search_tree(chapters, target_prefix)
        if node:
            desc = node.get("description", "N/A")
            kqs = " ".join(node.get("key_questions", [])) if isinstance(node.get("key_questions"), list) else str(node.get("key_questions", ""))
            return desc, kqs
    except Exception as e:
        print(f"    ⚠️ Config parse error: {e}")
    return "N/A", ""


def get_section_title_from_config(target_prefix):
    """Read the section title for compact filenames such as sec_3_2_4.tex."""
    if not os.path.exists(CONFIG_PATH):
        return ""

    try:
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)

        chapters = data.get("chapters", []) if isinstance(data, dict) else data

        def search_tree(nodes, prefix):
            for node in nodes:
                title = str(node.get("title", ""))
                if title.startswith(prefix + " ") or title == prefix:
                    return title
                if "sub_sections" in node:
                    res = search_tree(node["sub_sections"], prefix)
                    if res:
                        return res
            return ""

        title = search_tree(chapters, target_prefix)
        if title:
            return re.sub(r'^[\d\.]+\s*', '', title).strip()

    except Exception as e:
        print(f"    ⚠️ Config title parse error: {e}")

    return ""


def extract_first_author_lastname(authors_list):
    if not authors_list or len(authors_list) == 0: return "Unknown et al."
    return f"{authors_list[0].strip().split()[-1]} et al."


def extract_latex_section_title(file_path):
    """Extract section headings from tex content to detect special sections."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        match = re.search(r'\\(?:sub)*section\*?\{([^{}]+)\}', content)
        if match:
            return match.group(1).strip()

    except Exception as e:
        print(f"❌ Read Error [{file_path}]: {e}")

    return ""


def extract_citations_from_tex(file_path):
    cited_ids = set()
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            matches = re.findall(r'\\cite\{([^}]+)\}', f.read())
            for match in matches:
                cited_ids.update([i.strip() for i in match.split(',')])
    except Exception as e:
        print(f"❌ Read Error [{file_path}]: {e}")
    return cited_ids

def extract_json_from_text(text):
    match = re.search(r'<JSON_OUTPUT>(.*?)</JSON_OUTPUT>', text, re.DOTALL)
    if match:
        json_str = match.group(1).strip()
    else:
        json_str = text
        
    json_str = json_str.replace('```json', '').replace('```', '').strip()
    
    try:
        return json_repair.loads(json_str)
    except Exception as e:
        print(f"    ⚠️ JSON Parse Error: {e}")
        return None

def filter_papers_with_llm(sub_label, pids):
    """Select representative methods with retry-based validation."""
    paper_context = ""
    
    bib_path = os.path.join(GLOBAL_OUTPUT_DIR, "main.bib")
    bib_content = ""
    if os.path.exists(bib_path):
        with open(bib_path, 'r', encoding='utf-8') as f:
            bib_content = f.read()

    for pid in pids:
        venue = "arXiv"
        year = "20" + pid[:2]
        if bib_content:
            entry_match = re.search(rf'@[^{{]+\{{{pid},[\s\S]*?(?=\n@|$)', bib_content)
            if entry_match:
                entry_text = entry_match.group(0)
                book_match = re.search(r'booktitle\s*=\s*{([^}]+)}', entry_text)
                jour_match = re.search(r'journal\s*=\s*{([^}]+)}', entry_text)
                if book_match:
                    venue = book_match.group(1)
                elif jour_match:
                    venue = jour_match.group(1)
                
                year_match = re.search(r'year\s*=\s*{([^}]+)}', entry_text)
                if year_match:
                    year = year_match.group(1)

        d, err = load_metadata_json_by_pid(pid)
        if d:
            title = d.get('basic_info', {}).get('title', 'N/A')
            insights = d.get('research_logic', {}).get('key_insights', 'N/A')
            innovations = "; ".join(d.get('method_details', {}).get('innovations', []))
            results = d.get('evaluation', {}).get('main_results', [])
            paper_context += f"ID: {pid} | Venue: {venue} | Year: {year} | Title: {title} | Innovations: {innovations} | Insight: {insights} | Results: {results}\n"
        else:
            print(f"    ⚠️ Missing metadata for {pid}: {err}")
    sys_prompt = (
        "You are an expert Area Chair for a top-tier computer science conference. "
        f"Your task is to review papers for the subsection '{sub_label}'. "
        "CRITICAL RULES:\n"
        "1.  STRICT FILTERING: Include a work ONLY if it is clearly a critical representative. Returning fewer works is preferred over adding marginal ones.\n"
        f"2. Select EXACTLY {MIN_METHODS_PER_SUBSECTION} to {MAX_METHODS_PER_SUBSECTION} of the MOST CRITICAL REPRESENTATIVE works from the provided list.\n"
        "3. Selection Criteria: HIGHLY PRIORITIZE papers that have been officially published in top-tier venues (refer to the 'Venue' field) over pure arXiv preprints. SECONDARILY, prioritize more recent/newer papers (refer to the explicit 'Year' field). Combine this publication prestige and recency with technical merit (breakthrough architecture, SOTA results). IGNORE minor incremental tweaks.\n"
        "4. You MUST output your selection as a JSON array of strings (Paper IDs) wrapped in <JSON_OUTPUT> tags. "
        "Example: <JSON_OUTPUT>[\"2501.12345\", \"2412.54321\"]</JSON_OUTPUT>"
    )
    
    messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": paper_context}]
    
    allowed_pids = set(pids)
    ordered_pids = sorted(allowed_pids)

    for attempt in range(3):
        try:
            text = call_llm_without_thinking(
                messages,
                retries=1,
                error_prefix=f"Table representative selection API Error for {sub_label}",
            )

            selected_raw = extract_json_from_text(text)
            if not isinstance(selected_raw, list):
                raise ValueError("LLM did not return a JSON array.")

            selected = []
            seen = set()
            for pid in selected_raw:
                pid = str(pid).strip()
                if pid in allowed_pids and pid not in seen:
                    selected.append(pid)
                    seen.add(pid)

            target_min = min(MIN_METHODS_PER_SUBSECTION, len(ordered_pids))
            if len(selected) < target_min:
                for pid in ordered_pids:
                    if pid not in seen:
                        selected.append(pid)
                        seen.add(pid)
                    if len(selected) >= target_min:
                        break

            if selected:
                return selected[:MAX_METHODS_PER_SUBSECTION]

        except Exception as e:
            print(f"    ⚠️ Selection attempt {attempt+1} failed: {e}")
            if attempt < 2:
                sleep_time = 3 + random.uniform(1.0, 2.0)
                print(f"      ⏳ API congestion detected. Retrying in {sleep_time:.2f} seconds...")
                time.sleep(sleep_time)

    return ordered_pids[:MAX_METHODS_PER_SUBSECTION]

def generate_table_schema(sec_prefix, sec_name, pids):
    """Infer table-wide columns, objective paper attributes, and captions."""
    desc, _ = get_config_info(sec_prefix)
    
    paper_context = f"=== Section Focus ===\n{desc}\n\n=== Papers Objective Data ===\n"
    for pid in pids:
        d, err = load_metadata_json_by_pid(pid)
        if d:
            tech = d.get('technical_attributes', {})
            method_desc = d.get('method_details', {}).get('architecture_description', 'N/A')
            task_cat = d.get('categorization', {}).get('task_category', 'N/A')
            keywords = d.get('categorization', {}).get('keywords', [])
            kw_str = ", ".join(keywords) if isinstance(keywords, list) else "N/A"

            paper_context += f"[ID: {pid}] Task: {task_cat} | Keywords: {kw_str} | Tech: {tech} | Architecture: {method_desc}\n"
        else:
            print(f"    ⚠️ Missing metadata for {pid}: {err}")
    sys_prompt = (
        f"You are a top-tier survey reviewer establishing the taxonomy for the major section: '{sec_name}'.\n"
        "CRITICAL 'ANTI-AI' WRITING RULES:\n"
        "- Tone: Objective, precise, and academically rigorous. NO exaggerated claims or emotional rendering.\n"
        "- Banned Words/Cliches: STRICTLY AVOID terms like leverage, delve into, tapestry, pivotal, paradigm shift, seamlessly, cutting-edge, intricate, overarching, underscore, or accentuate.\n"
        "1. Abstract EXACTLY 2 highly discriminative technical dimensions to compare ALL papers in this section. These will be the column headers. MUST be extremely short (strictly 1 to 2 words max) to prevent table header wrapping.\n"
        "2. For EACH paper ID provided, extract the CORE ESSENCE for these 2 columns based on its objective data. MUST be ultra-concise keywords (strictly 1-3 words). DO NOT write phrases or sentences.\n"
        "3. Write a caption_summary of about 18-22 words in EXACTLY ONE sentence. It MUST start exactly with 'This table'. Follow this compact pattern: This table presents [taxonomy/comparison] of [methods/tasks], shows [key dimensions or limitations], and highlights [one concise takeaway]. DO NOT exceed 25 words or add secondary details.\n"
        "4. UNDER NO CIRCUMSTANCES should you use 'N/A', 'None', or 'Unknown'. If the exact information is missing, you MUST infer a generalized academic descriptor based on the context.\n"
        "OUTPUT FORMAT MUST BE A VALID JSON WRAPPED IN <JSON_OUTPUT>:\n"
        "<JSON_OUTPUT>\n"
        "{\n"
        "  \"dynamic_columns\": [\"Dimension 1\", \"Dimension 2\"],\n"
        "  \"caption_summary\": \"One compact sentence covering content, background, and one key insight...\",\n"
        "  \"global_attributes\": {\n"
        "    \"2501.12345\": {\"Dimension 1\": \"Value\", \"Dimension 2\": \"Value\"}\n"
        "  }\n"
        "}\n"
        "</JSON_OUTPUT>"
    )
    
    for attempt in range(3):
        try:
            text = call_llm_without_thinking(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": paper_context}],
                retries=1,
                error_prefix="Table schema generation API Error",
            )
            matrix = extract_json_from_text(text)
            if matrix and "global_attributes" in matrix: return matrix
        except Exception as e:
            print(f"    ⚠️ Schema generation failed: {e}")
            if attempt < 2:
                sleep_time = 3 + random.uniform(1.0, 2.0)
                print(f"      ⏳ API congestion detected. Retrying in {sleep_time:.2f} seconds...")
                time.sleep(sleep_time)
    return {"dynamic_columns": ["Key Feature 1", "Key Feature 2"], "caption_summary": "", "global_attributes": {pid: {"Key Feature 1": "N/A", "Key Feature 2": "N/A"} for pid in pids}}

def generate_subsection_data(sub_label, pids):
    """Write subsection-specific highlights for selected papers."""
    sub_prefix = sub_label.split(' ')[0]
    desc, kqs = get_config_info(sub_prefix)
    
    paper_context = f"=== Subsection Context ===\nFocus: {desc}\nKey Questions: {kqs}\n\n=== Papers Subjective Data ===\n"
    for pid in pids:
        d, err = load_metadata_json_by_pid(pid)
        if d:
            method = d.get('method_details', {})
            logic = d.get('research_logic', {})

            architecture = method.get('architecture_description', 'N/A')
            innovations = '; '.join(method.get('innovations', []))
            insights = logic.get('key_insights', 'N/A')

            paper_context += f"[ID: {pid}] Architecture: {architecture} | Innovations: {innovations} | Insight: {insights}\n\n"
        else:
            print(f"    ⚠️ Missing metadata for {pid}: {err}")
    sys_prompt = (
         f"You are a top-tier survey reviewer evaluating papers specifically for the subsection: '{sub_label}'.\n"
        f"You MUST evaluate these papers strictly through the lens of this subsection's specific Focus and Key Questions.\n"
        "CRITICAL 'ANTI-AI' WRITING RULES:\n"
        "- Tone: Objective, precise, and academically rigorous. NO exaggerated claims or emotional rendering.\n"
        "- Banned Words/Cliches: STRICTLY AVOID terms like leverage, delve into, tapestry, pivotal, paradigm shift, seamlessly, cutting-edge, intricate, overarching, underscore, or accentuate.\n"
        "- Verbs: Use specific, varied academic verbs (e.g., proposes, integrates, bounds, formulates, derives). DO NOT overuse the word 'enabling' or 'enables'. Force yourself to use a diverse range of result-oriented verbs (e.g., achieving, yielding, ensuring, facilitating, fostering, driving, or simply use 'to [verb]').\n"
        "TASK: For EACH paper ID, extract a compact highlight of roughly 10-15 words focusing EXCLUSIVELY on its core innovation or unique breakthrough IN THE CONTEXT OF THIS SUBSECTION. Preserve the key mechanism and subsection relevance, but remove auxiliary motivation, broad background, and generic impact claims. Use precise, mechanism-focused language. If the paper appears in other sections, focus ONLY on what makes it relevant here.\n"
        "OUTPUT FORMAT MUST BE A VALID JSON WRAPPED IN <JSON_OUTPUT>:\n"
        "<JSON_OUTPUT>\n"
        "{\n"
        "  \"paper_highlights\": {\n"
        "    \"2501.12345\": \"Compact mechanism-focused highlight of roughly 10-15 words...\"\n"
        "  }\n"
        "}\n"
        "</JSON_OUTPUT>"
    )
    
    for attempt in range(3):
        try:
            text = call_llm_without_thinking(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": paper_context}],
                retries=1,
                error_prefix="Table subsection highlight API Error",
            )
            matrix = extract_json_from_text(text)
            if matrix and "paper_highlights" in matrix:
                return matrix["paper_highlights"]
        except Exception as e:
            print(f"    ⚠️ Subsection highlight generation failed: {e}")
            if attempt < 2:
                sleep_time = 3 + random.uniform(1.0, 2.0)
                print(f"      ⏳ API congestion detected. Retrying in {sleep_time:.2f} seconds...")
                time.sleep(sleep_time)
    return {pid: "N/A" for pid in pids}

def load_venue_info_with_llm():
    """Normalize verbose venue names from main.bib into short venue labels."""
    bib_path = os.path.join(GLOBAL_OUTPUT_DIR, "main.bib")
    venue_map = {}
    if not os.path.exists(bib_path): 
        print("⚠️ [Warning] main.bib not found! Venue abbreviations will fallback to arXiv.")
        return venue_map

    with open(bib_path, 'r', encoding='utf-8') as f:
        content = f.read()

    raw_venues = {}
    entries = content.split('@')[1:]
    for entry in entries:
        id_match = re.match(r'^[^{]+{([^,]+),', entry)
        if not id_match: continue
        pid = id_match.group(1).strip()

        year_match = re.search(r'year\s*=\s*{([^}]+)}', entry)
        year_str = year_match.group(1)[-2:] if year_match else pid[:2]

        book_match = re.search(r'booktitle\s*=\s*{([^}]+)}', entry)
        jour_match = re.search(r'journal\s*=\s*{([^}]+)}', entry)
        venue_raw = book_match.group(1) if book_match else (jour_match.group(1) if jour_match else "")
        
        if "arxiv" in venue_raw.lower() or not venue_raw:
            venue_map[pid] = f"arXiv'{year_str}"
        else:
            raw_venues[pid] = {"raw_name": venue_raw, "year": year_str}

    if not raw_venues: return venue_map

    print(f"🧠 Activating LLM to standardize {len(raw_venues)} venue abbreviations...")
    CHUNK_SIZE = 40
    raw_venue_items = list(raw_venues.items())
    chunks = [dict(raw_venue_items[i:i+CHUNK_SIZE]) for i in range(0, len(raw_venue_items), CHUNK_SIZE)]
    
    sys_prompt = (
        "You are an expert in academic publishing across all scientific domains.\n"
        "Your task is to convert raw, messy journal/conference names into their globally recognized standard acronyms or short names, appended with a 2-digit year.\n"
        "RULES:\n"
        "1. Identify the standard acronym for the venue. Examples:\n"
        "   - 'Annual Meeting of the Association for Computational Linguistics' -> 'ACL'\n"
        "   - 'The Web Conference' -> 'WWW'\n"
        "   - 'International Conference on Learning Representations' -> 'ICLR'\n"
        "2. If it's a famous journal without a strict acronym, use a recognizable short name (e.g., 'Nature Machine Intelligence' -> 'Nat. Mach. Intell.').\n"
        "3. Format the output as: [Acronym]'[Year]. Example: ACL'23, WWW'24.\n"
        "4. IN EXTREMELY RARE CASES where you absolutely do not know the abbreviation, DO NOT hallucinate or guess randomly. Strictly use the first major word of the venue name appended with the year (e.g., 'Trans'23').\n"
        "5. Output EXACTLY a valid JSON object mapping the Paper ID to the formatted string. Wrapped in <JSON_OUTPUT>.\n"
    )

    for i, chunk_dict in enumerate(chunks):
        prompt_data = json.dumps(chunk_dict, ensure_ascii=False, indent=2)
        chunk_success = False
        
        for attempt in range(3):
            try:
                text = call_llm_without_thinking(
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt_data}],
                    retries=1,
                    error_prefix=f"Venue abbreviation API Error for chunk {i + 1}",
                )
                llm_response = extract_json_from_text(text)
                
                if llm_response and isinstance(llm_response, dict):
                    for pid, info in chunk_dict.items():
                        short_name = llm_response.get(pid, "")
                        clean_name = str(short_name).strip()
                        
                        if not clean_name or len(clean_name) > 16:
                            first_word = info['raw_name'].split()[0][:10]
                            clean_name = f"{first_word}'{info['year']}"
                            
                        venue_map[pid] = clean_name
                        
                    print(f"  ✅ Venue chunk {i+1}/{len(chunks)} processed successfully.")
                    chunk_success = True
                    break
                else:
                    raise ValueError("LLM returned malformed JSON.")
                    
            except Exception as e:
                print(f"  ⚠️ Chunk {i+1} attempt {attempt+1} failed: {e}")
                if attempt < 2:
                    sleep_time = 3 + random.uniform(1.0, 2.0)
                    print(f"      ⏳ API congestion detected. Retrying in {sleep_time:.2f} seconds...")
                    time.sleep(sleep_time)
                    
        if not chunk_success:
            print(f"  ❌ Chunk {i+1} all 3 attempts failed. Applying Python Fallback.")
            for pid, info in chunk_dict.items():
                first_word = info['raw_name'].split()[0][:10]
                venue_map[pid] = f"{first_word}'{info['year']}"

    return venue_map


def main():
    os.makedirs(TABLE_OUT_DIR, exist_ok=True)
    
    global bib_venue_map
    bib_venue_map = load_venue_info_with_llm()
    
    print(f"\n🔍 [Debug] Target Draft Directory: {DRAFT_DIR}")
    if not os.path.exists(DRAFT_DIR):
        print("❌ [Debug] Directory does not exist!")
        return
    all_files = os.listdir(DRAFT_DIR)
    print(f"🔍 [Debug] Found {len(all_files)} total files in directory.\n")
    
    section_groups = defaultdict(lambda: defaultdict(set))
    section_names = {}
    discussion_prefixes = set()
    
    for filename in sorted(all_files):
        print(f"  -> Checking: {filename}")
        
        if not filename.endswith(".tex") or ("3." not in filename and "sec_3" not in filename): 
            print("    ⏭️ Skipped (Not a Chapter 3 .tex file)")
            continue
        
        file_path = os.path.join(DRAFT_DIR, filename)

        match = re.match(r'^sec_(3(?:_\d+){1,2})(?:_.*)?\.tex$', filename)
        if not match:
            continue

        full_num = match.group(1).replace('_', '.')
        depth = len(full_num.split('.'))

        name_part = get_section_title_from_config(full_num)
        tex_title = extract_latex_section_title(file_path)

        if not name_part:
            name_part = tex_title if tex_title else f"Section {full_num}"

        if is_discussion_heading(name_part) or is_discussion_heading(tex_title):
            print(f"  ⏭️ Skipping Discussion section for table generation: {full_num} {name_part or tex_title}")
            if depth == 2:
                discussion_prefixes.add(full_num)
            continue

        print(f"    ✅ Matched Section: {full_num} {name_part}")

        if depth == 2:
            section_names[full_num] = name_part
            continue

        if depth < 3:
            continue

        sec_prefix = ".".join(full_num.split('.')[:2])

        parent_title = get_section_title_from_config(sec_prefix)
        if sec_prefix in discussion_prefixes or is_discussion_heading(parent_title):
            discussion_prefixes.add(sec_prefix)
            print(f"  ⏭️ Skipping child section under Discussion: {full_num} {name_part}")
            continue

        if sec_prefix not in section_names:
            section_names[sec_prefix] = parent_title if parent_title else f"Section {sec_prefix}"

        sub_label = f"{full_num} {name_part}"
        section_groups[sec_prefix][sub_label].update(extract_citations_from_tex(file_path))
        
    print(f"\n✅ [Debug] Total valid section groups found: {len(section_groups)}")
    if not section_groups:
        print("❌ [Debug] No valid sections mapped. Pipeline stopped.")
        return
            
    def shorten_method_name_with_llm(raw_name):
        """Shorten long method names with retry feedback."""
        sys_prompt = (
            "You are an expert academic editor. Your task is to shorten a method/model name to be STRICTLY LESS THAN 26 characters.\n"
            "RULES:\n"
            "1. Acronyms: If the name contains an acronym in parentheses, output ONLY the acronym. (e.g., 'Query-Guided Compressor (QGC)' -> 'QGC').\n"
            "2. Suffixes/Configs: Strip out configuration details or secondary modifiers in parentheses. (e.g., 'Honesty-Oriented SFT (ABSOLUTE, CONFIDENCE)' -> 'Honesty-Oriented SFT').\n"
            "3. Descriptive phrases: Keep only the core noun phrase.\n"
            "4. FORMAT: Output NOTHING ELSE but the shortened name string. Do not use quotes or markdown."
        )
        messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": raw_name}]
        
        for attempt in range(3):
            try:
                text = call_llm_without_thinking(
                    messages,
                    retries=1,
                    error_prefix="Method name shortening API Error",
                )
                shortened_name = text.strip().strip("'\"")
                
                if len(shortened_name) <= 25:
                    return shortened_name
                else:
                    err_msg = f"Original method name: {raw_name}. Your shortened name, {shortened_name}, is still longer than 25 characters. Shorten it further."
                    messages.append({"role": "assistant", "content": shortened_name})
                    messages.append({"role": "user", "content": err_msg})
                    
            except Exception as e:
                print(f"    ⚠️ Method shortening attempt {attempt+1} failed: {e}")
                if attempt < 2:
                    sleep_time = 3 + random.uniform(1.0, 2.0)
                    time.sleep(sleep_time)
                    
        return ""

    def process_single_section(sec_prefix, subsections):
        print(f"\n📊 Processing Section {sec_prefix} ...")
        
        all_selected_pids = set()
        final_subsections = {}
        
        for sub_label, pids in subsections.items():
            if not pids: continue
            
            if len(pids) >= 3:
                print(f"  🔍 Subsection '{sub_label}' has {len(pids)} unique papers. Activating Selection Agent...")
                selected = filter_papers_with_llm(sub_label, pids)
                print(f"     -> Selected {len(selected)} representative papers.")
            else:
                print(f"  📌 Subsection '{sub_label}' has only {len(pids)} paper(s). Keeping all without LLM filtering.")
                selected = sorted(list(pids))
            
            selected = list(selected)[:MAX_METHODS_PER_SUBSECTION]
                
            final_subsections[sub_label] = selected
            all_selected_pids.update(selected)
            
        if not all_selected_pids:
            print(f"  ⏭️ Section {sec_prefix} has 0 citations. Skipping table generation.")
            return
        
        sec_full_name = section_names.get(sec_prefix, f"Section {sec_prefix}")
        print(f"  🧠 Activating Global Schema Agent for Section {sec_prefix}...")
        schema_data = generate_table_schema(sec_prefix, sec_full_name, all_selected_pids)
        dyn_cols = schema_data.get("dynamic_columns", ["Key Feature 1", "Key Feature 2"])
        caption_summary_raw = schema_data.get("caption_summary", "")
        global_attributes = schema_data.get("global_attributes", {})
        
        rows_latex = []    
        row_counter = 0    
        
        METHOD_WIDTH = 1.8
        VENUE_WIDTH = 1.4
        
        dyn_col_widths = []
        for col_name in dyn_cols:
            char_length = len(col_name)
            if char_length > 16:
                estimated_width = min(2.2, char_length * 0.16)
            else:
                estimated_width = max(1.6, char_length * 0.16)
            dyn_col_widths.append(estimated_width)
            
        dyn_col_format_str = " ".join([f">{{\\raggedright\\arraybackslash}}m{{{w:.1f}cm}}" for w in dyn_col_widths])
        if dyn_col_format_str:
            col_format = f">{{\\raggedright\\arraybackslash}}m{{{METHOD_WIDTH:.1f}cm}} >{{\\raggedright\\arraybackslash}}m{{{VENUE_WIDTH:.1f}cm}} {dyn_col_format_str} X"
        else:
            col_format = f">{{\\raggedright\\arraybackslash}}m{{{METHOD_WIDTH:.1f}cm}} >{{\\raggedright\\arraybackslash}}m{{{VENUE_WIDTH:.1f}cm}} X"
        
        total_cols = 2 + len(dyn_cols) + 1
        header_cols = [f"\\textbf{{{escape_latex_cell('Method')}}}", f"\\textbf{{{escape_latex_cell('Venue')}}}"]
        for col_name in dyn_cols:
            header_cols.append(f"\\textbf{{{escape_latex_cell(col_name)}}}")
        header_cols.append(f"\\multicolumn{{1}}{{>{{\\centering\\arraybackslash}}X}}{{\\textbf{{{escape_latex_cell('Highlight')}}}}}")
        header_str = "\\rowcolor{gray!30}\n      " + " & ".join(header_cols) + " \\\\"
        
        
        tables_to_render = []
        current_rows = []
        current_line_count = 0
        
        for sub_label in sorted(final_subsections.keys()):
            raw_pids = sorted(list(final_subsections[sub_label]))
            if not raw_pids: 
                continue 
            
            print(f"    🔍 Extracting highlights for Subsection: {sub_label}...")
            sub_highlights = generate_subsection_data(sub_label, raw_pids)
            
            parts = sub_label.split(' ', 1)
            sec_num = parts[0]
            sec_title = parts[1] if len(parts) > 1 else ""
            formatted_sub_label = f"{sec_title} (Sec. {sec_num})"
            
            valid_sub_rows = []
            for pid in raw_pids:
                d, err = load_metadata_json_by_pid(pid)
                if not d:
                    print(f"    ⚠️ Missing metadata for {pid}: {err}, skipping.")
                    continue

                p_attrs = global_attributes.get(pid, {})
                highlight_val = sub_highlights.get(pid, "N/A")
                
                if str(highlight_val).strip().upper() == "N/A" or not highlight_val:
                    continue

                basic = d.get("basic_info", {})
                method_name_raw = d.get("method_details", {}).get("method_name", "").strip()
                
                is_invalid = not method_name_raw or method_name_raw.lower() in ["none", "n/a", "not specified", "unknown"]
                
                if not is_invalid and len(method_name_raw) > 25:
                    print(f"    ✂️ Method name too long ({len(method_name_raw)} chars), activating LLM to shorten...")
                    shortened = shorten_method_name_with_llm(method_name_raw)
                    if shortened:
                        method_name_raw = shortened
                    else:
                        is_invalid = True
                        
                if is_invalid:
                    method_name_raw = extract_first_author_lastname(basic.get("authors", []))
                
                method_name_raw = method_name_raw.lstrip("- ")
                method_name = f"{{{escape_latex_cell(method_name_raw)}}} \\cite{{{pid}}}"
                venue_val = escape_latex_cell(bib_venue_map.get(pid, f"arXiv'{pid[:2]}"))
                
                dyn_cells = [escape_latex_cell(str(p_attrs.get(col, 'N/A'))) for col in dyn_cols]
                highlight_val_escaped = escape_latex_cell(highlight_val)
                highlight_cell = f"{highlight_val_escaped}"
                
                row_content = " & ".join([method_name, venue_val] + dyn_cells + [highlight_cell]) + " \\\\"
                
                estimated_row_lines = max(1, len(highlight_val_escaped) // 65) + 1
                valid_sub_rows.append((row_content, estimated_row_lines))

            if not valid_sub_rows:
                print(f"    ⏭️ Subsection {sub_label} has no valid papers with JSON. Skipping its header entirely.")
                continue
                
            if current_line_count + 2 > MAX_LINES_PER_TABLE and current_rows:
                tables_to_render.append(current_rows)
                current_rows = []
                current_line_count = 0
                
            current_rows.append(f"      \\midrule\n      \\rowcolor{{gray!20}} \\multicolumn{{{total_cols}}}{{c}}{{\\textbf{{\\textit{{{escape_latex_cell(formatted_sub_label)}}}}}}} \\\\\n      \\midrule")
            current_line_count += 2
            
            row_counter = 0 
            for row_content, estimated_row_lines in valid_sub_rows:
                if row_counter % 2 == 1:
                    final_row_str = f"      \\rowcolor{{gray!10}} {row_content}"
                else:
                    final_row_str = f"      {row_content}"
                
                if current_line_count + estimated_row_lines > MAX_LINES_PER_TABLE and current_rows:
                    tables_to_render.append(current_rows)
                    current_rows = []
                    current_line_count = 0
                    
                    continued_label = f"{formatted_sub_label} (Cont.)"
                    current_rows.append(f"      \\midrule\n      \\rowcolor{{gray!20}} \\multicolumn{{{total_cols}}}{{c}}{{\\textbf{{\\textit{{{escape_latex_cell(continued_label)}}}}}}} \\\\\n      \\midrule")
                    current_line_count += 2
                
                current_rows.append(final_row_str)
                current_line_count += estimated_row_lines
                row_counter += 1

        if current_rows:
            tables_to_render.append(current_rows)

        if tables_to_render:
            sec_full_name = section_names.get(sec_prefix, f"Section {sec_prefix}")
            caption_summary_raw = schema_data.get("caption_summary", "")
            caption_summary_tex = f" {escape_latex_cell(caption_summary_raw)}" if caption_summary_raw else ""
            
            out_filepath = os.path.join(TABLE_OUT_DIR, f"Table_{sec_prefix}.tex")
            final_multi_table_str = ""
            
            for idx, rows in enumerate(tables_to_render):
                if len(tables_to_render) > 1:
                    safe_label = f"tab:taxonomy_{sec_prefix.replace('.', '_')}_part{idx+1}"
                    if idx == 0:
                        cap = f"Taxonomy of representative methods in \\textbf{{{escape_latex_cell(sec_full_name)}}} (Part 1).{caption_summary_tex}"
                    else:
                        cap = f"Taxonomy of representative methods in \\textbf{{{escape_latex_cell(sec_full_name)}}} (Continued)."
                else:
                    safe_label = f"tab:taxonomy_{sec_prefix.replace('.', '_')}"
                    cap = f"Taxonomy of representative methods in \\textbf{{{escape_latex_cell(sec_full_name)}}}.{caption_summary_tex}"
                
                table_header = f"""\\begin{{table*}}[t!p]
  \\centering
  \\footnotesize
  \\caption{{{cap}}} 
  \\vspace{{-0.5em}}
  \\renewcommand{{\\arraystretch}}{{0.7}}
  \\setlength\\tabcolsep{{3.5pt}}
  \\setlength{{\\aboverulesep}}{{0pt}}
  \\setlength{{\\belowrulesep}}{{0pt}}
  \\setlength{{\\heavyrulewidth}}{{1.0pt}} 
  \\setlength{{\\lightrulewidth}}{{0.5pt}} 
  \\renewcommand{{\\tabularxcolumn}}[1]{{m{{#1}}}}
  \\begin{{tabularx}}{{\\linewidth}}{{{col_format}}}
      \\toprule
      {header_str}"""

                table_footer = f"""
      \\bottomrule
      \\end{{tabularx}}%
  \\vspace{{-0.5em}}
  \\label{{{safe_label}}}%
\\end{{table*}}
"""
                final_multi_table_str += table_header + "\n" + "\n".join(rows) + "\n" + table_footer + "\n\n"
                            
            with open(out_filepath, 'w', encoding='utf-8') as f:
                f.write(final_multi_table_str)
            print(f"  💾 Taxonomy Matrix saved to {out_filepath} (Split into {len(tables_to_render)} parts)")

    print(f"\n🚀 Generating tables for {len(section_groups)} top-level method sections in parallel...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=GLOBAL_TABLE_GEN_WORKERS) as executor:
        futures = [
            executor.submit(process_single_section, k, v)
            for k, v in section_groups.items()
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()
            
if __name__ == "__main__":
    main()
