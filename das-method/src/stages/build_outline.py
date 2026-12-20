"""Generate the survey outline and route retrieved papers to sections."""
import re
import json
import os
import time
import random
import json_repair
from tqdm import tqdm
from das_method.tools import normalize_section_heading
from das_method.config import (
    GLOBAL_KEY_INFO_DIR,
    GLOBAL_PROMPT_DIR,
    GLOBAL_INPUT_CONFIG_PATH,
    GLOBAL_OUTLINE_TOP_K,
    GLOBAL_STRUCTURE_ROUTER_WORKERS,
    GLOBAL_RUN_RETRIEVAL_DIR,
    GLOBAL_RUN_DRAFT_DIR,
    GLOBAL_RUN_LOG_DIR,
    is_explicit_run_context,
    resolve_project_path,
)
from das_method.model_clients import ModelConfigurationError, call_llm_with_thinking, call_llm_without_thinking

# Text LLM API configuration and request logic are centralized in model_clients.py.


KEY_INFO_DIR = GLOBAL_RUN_RETRIEVAL_DIR if is_explicit_run_context() else GLOBAL_KEY_INFO_DIR
PROMPT_DIR = GLOBAL_PROMPT_DIR
OUTPUT_FILE = (
    os.path.join(GLOBAL_RUN_DRAFT_DIR, "outline_config.json")
    if is_explicit_run_context()
    else GLOBAL_INPUT_CONFIG_PATH
)

USER_QUERY = None

def clean_json_string(text: str) -> str:
    """
    Strip Markdown JSON fences from LLM output.
    """
    if not isinstance(text, str):
        return text
        
    text = re.sub(r'^```json\s*', '', text.strip(), flags=re.IGNORECASE)
    text = re.sub(r'^```\s*', '', text.strip())
    text = re.sub(r'\s*```$', '', text.strip())
    
    return text.strip()

SPECIAL_HEADING_NAMES = {
    "abstract",
    "abstracts",
    "discussion",
    "discussions",
    "conclusion",
    "conclusions",
    "reference",
    "references",
}


def is_special_heading(title: str) -> bool:
    return normalize_section_heading(title) in SPECIAL_HEADING_NAMES


def is_discussion_heading(title: str) -> bool:
    return normalize_section_heading(title) in {"discussion", "discussions"}


def is_conclusion_heading(title: str) -> bool:
    return normalize_section_heading(title) in {"conclusion", "conclusions"}


def load_prompt(filename):
    path = os.path.join(PROMPT_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Prompt file not found: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

def resolve_retrieval_run_paths(input_path):
    """
    Supported inputs:
    1. retrieval run directory
    2. retrieval result jsonl file
    3. old metadata directory

    Returns:
    retrieval_jsonl_path, retrieval_meta_path

    Old metadata directories return None, None.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"❌ Input path not found: {input_path}")

    if os.path.isfile(input_path) and input_path.endswith(".jsonl"):
        jsonl_path = input_path
        meta_path = os.path.splitext(jsonl_path)[0] + ".meta.json"
        return jsonl_path, meta_path if os.path.exists(meta_path) else None

    if os.path.isdir(input_path):
        preferred_jsonl = os.path.join(input_path, "query_plan_hybrid_results.jsonl")
        preferred_meta = os.path.join(input_path, "query_plan_hybrid_results.meta.json")

        if os.path.exists(preferred_jsonl):
            return preferred_jsonl, preferred_meta if os.path.exists(preferred_meta) else None

        jsonl_files = [
            os.path.join(input_path, f)
            for f in os.listdir(input_path)
            if f.endswith(".jsonl")
        ]
        meta_files = [
            os.path.join(input_path, f)
            for f in os.listdir(input_path)
            if f.endswith(".meta.json")
        ]

        if jsonl_files:
            jsonl_path = sorted(jsonl_files)[0]
            meta_path = sorted(meta_files)[0] if meta_files else None
            return jsonl_path, meta_path

    return None, None


def load_user_query_from_retrieval_meta(input_path):
    """
    Read query from retrieval meta.json, with SURVEY_USER_QUERY as fallback.
    """
    _, meta_path = resolve_retrieval_run_paths(input_path)

    if meta_path and os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        query = str(meta.get("query", "")).strip()
        if query:
            print(f"✅ Loaded USER_QUERY from retrieval meta: {query}")
            return query

    env_query = os.environ.get("SURVEY_USER_QUERY", "").strip()
    if env_query:
        print(f"✅ Loaded USER_QUERY from SURVEY_USER_QUERY: {env_query}")
        return env_query

    raise ValueError(
        "❌ Cannot determine USER_QUERY. "
        "Please provide a retrieval run directory containing query_plan_hybrid_results.meta.json, "
        "or set SURVEY_USER_QUERY."
    )
    
def load_inventory(input_path):
    """
    Load paper inventory and preformat Step 1 / Step 2 prompt text.
    """
    inventory = []

    if not os.path.exists(input_path):
        print(f"❌ Input path not found: {input_path}")
        return []

    def extract_arxiv_id_from_path(path):
        name = os.path.basename(str(path))
        m = re.search(r'(\d{4}\.\d{4,5})(?:v\d+)?', name)
        if m:
            return m.group(1)
        return os.path.splitext(name.replace("_processed", ""))[0]

    def safe_join_list(value):
        if isinstance(value, list):
            return "; ".join([str(x) for x in value if x])
        if value is None:
            return ""
        return str(value)

    def build_inventory_record(pid, data, source_metadata_file=None, retrieval_row=None):
        basic_info = data.get("basic_info", {})
        categorization = data.get("categorization", {})
        tech_attrs = data.get("technical_attributes", {})
        res_logic = data.get("research_logic", {})
        evaluation = data.get("evaluation", {})
        method_details = data.get("method_details", {})
        dataset_info = data.get("dataset_info", {})

        attrs_str = ", ".join([f"{k}={v}" for k, v in tech_attrs.items() if v])

        retrieval_rank = "N/A"
        retrieval_score = "N/A"
        matched_routes = "N/A"

        if isinstance(retrieval_row, dict):
            retrieval_rank = retrieval_row.get("rank", "N/A")
            retrieval_score = retrieval_row.get("rrf_score", "N/A")
            matched_routes = safe_join_list(retrieval_row.get("matched_routes", []))

        retrieval_hint = (
            f"Retrieval Rank: {retrieval_rank}\n"
            f"Retrieval RRF Score: {retrieval_score}\n"
            f"Matched Routes: {matched_routes}\n"
        )

        step1_str = (
            f"Paper ID: {pid}\n"
            f"{retrieval_hint}"
            f"Title: {basic_info.get('title', 'N/A')}\n"
            f"Year: {basic_info.get('publication_year', 'N/A')}\n"
            f"Task: {categorization.get('task_category', 'N/A')}\n"
            f"Keywords: {safe_join_list(categorization.get('keywords', []))}\n"
            f"Attributes: {attrs_str}\n"
            f"Motivation: {res_logic.get('motivation', 'N/A')}\n"
            f"Key Insights: {res_logic.get('key_insights', 'N/A')}\n"
            f"Limitations: {evaluation.get('limitations', 'N/A')}\n"
        )

        innovations_str = safe_join_list(method_details.get("innovations", []))

        ds_str = "None"
        if dataset_info:
            contrib = dataset_info.get("contributed_new_dataset", False)
            ds_str = (
                f"Contributed: {contrib}, "
                f"Name: {dataset_info.get('new_dataset_name', 'N/A')}, "
                f"Eval Datasets: {safe_join_list(dataset_info.get('datasets_used_for_eval', []))}"
            )

        step2_str = (
            f"[ID: {pid}] {basic_info.get('title', 'N/A')}\n"
            f"{retrieval_hint}"
            f"Date: {basic_info.get('publication_date', 'N/A')}\n"
            f"Task: {categorization.get('task_category', 'N/A')}\n"
            f"Keywords: {safe_join_list(categorization.get('keywords', []))}\n"
            f"Attributes: {attrs_str}\n"
            f"Dataset Info: {ds_str}\n"
            f"Method Name: {method_details.get('method_name', 'N/A')}\n"
            f"Architecture: {method_details.get('architecture_description', 'N/A')}\n"
            f"Innovations: {innovations_str}\n"
            f"Motivation: {res_logic.get('motivation', 'N/A')}\n"
            f"Key Insights: {res_logic.get('key_insights', 'N/A')}\n"
            f"Limitations: {evaluation.get('limitations', 'N/A')}\n"
            f"Conclusion: {res_logic.get('conclusion', 'N/A')}"
        )

        return {
            "id": str(pid),
            "source_metadata_file": source_metadata_file,
            "retrieval_rank": retrieval_rank,
            "retrieval_score": retrieval_score,
            "step1_inventory": step1_str,
            "step2_inventory": step2_str
        }
    retrieval_jsonl_path, _ = resolve_retrieval_run_paths(input_path)

    if retrieval_jsonl_path:
        print(f"📚 Loading retrieval candidates from JSONL: {retrieval_jsonl_path}")

        seen_ids = set()
        total_rows = 0
        skipped = 0

        with open(retrieval_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                total_rows += 1

                try:
                    obj = json.loads(line)
                    row = obj.get("result", obj) if isinstance(obj, dict) else {}

                    source_metadata_file = row.get("source_metadata_file")
                    if not source_metadata_file:
                        skipped += 1
                        continue
                    source_metadata_file = resolve_project_path(source_metadata_file)

                    arxiv_id = row.get("arxiv_id") or extract_arxiv_id_from_path(source_metadata_file)
                    arxiv_id = str(arxiv_id).strip()

                    if not arxiv_id or arxiv_id in seen_ids:
                        skipped += 1
                        continue

                    if not os.path.exists(source_metadata_file):
                        print(f"⚠️ Metadata file not found: {source_metadata_file}")
                        skipped += 1
                        continue

                    with open(source_metadata_file, "r", encoding="utf-8") as mf:
                        data = json.load(mf)

                    inventory.append(
                        build_inventory_record(
                            pid=arxiv_id,
                            data=data,
                            source_metadata_file=source_metadata_file,
                            retrieval_row=row
                        )
                    )

                    seen_ids.add(arxiv_id)

                except Exception as e:
                    print(f"⚠️ Error loading retrieval row {total_rows}: {e}")
                    skipped += 1

        print(f"📚 Loaded {len(inventory)} unique papers from retrieval JSONL.")
        print(f"📌 Total rows: {total_rows}, skipped: {skipped}")
        return inventory

    if not os.path.isdir(input_path):
        print(f"❌ Input path is neither a retrieval JSONL/run folder nor a metadata directory: {input_path}")
        return []

    files = [f for f in os.listdir(input_path) if f.endswith("_processed.json")]
    print(f"📚 Loading {len(files)} papers from metadata directory: {input_path}")

    seen_ids = set()

    for f in files:
        try:
            source_metadata_file = os.path.join(input_path, f)

            with open(source_metadata_file, "r", encoding="utf-8") as file:
                data = json.load(file)

            pid = extract_arxiv_id_from_path(f)

            if pid in seen_ids:
                continue

            inventory.append(
                build_inventory_record(
                    pid=pid,
                    data=data,
                    source_metadata_file=source_metadata_file,
                    retrieval_row=None
                )
            )

            seen_ids.add(pid)

        except Exception as e:
            print(f"⚠️ Error loading {f}: {e}")

    print(f"📚 Loaded {len(inventory)} unique papers from metadata directory.")
    return inventory

def select_outline_inventory(inventory, top_k):
    """
    Select the top-k retrieval candidates for outline construction and routing.
    """
    if not inventory:
        return []

    if top_k is None or int(top_k) <= 0:
        return inventory

    top_k = int(top_k)

    def rank_key(index_and_item):
        original_idx, item = index_and_item
        rank = item.get("retrieval_rank", None)

        try:
            rank_int = int(rank)
        except Exception:
            rank_int = 10**9 + original_idx

        return rank_int, original_idx

    sorted_inventory = [
        item
        for _, item in sorted(
            enumerate(inventory),
            key=rank_key
        )
    ]

    return sorted_inventory[:top_k]


def select_step1_skeleton_inventory(inventory, cap=500, keep_top=300, random_sample=200):
    """
    Select a bounded Step 1 inventory while preserving top-ranked papers.
    """
    if not inventory:
        return []

    if len(inventory) <= cap:
        return inventory

    head = inventory[:keep_top]
    tail_pool = inventory[keep_top:]

    sample_size = min(random_sample, len(tail_pool))
    sampled_indices = sorted(random.sample(range(len(tail_pool)), sample_size))
    sampled_tail = [tail_pool[i] for i in sampled_indices]

    selected = head + sampled_tail

    return selected[:cap]
def sanitize_and_rebuild_outline(nodes, valid_ids, prefix=""):
    """
    Rebuild section numbering, IDs, levels, and assigned-paper whitelist.
    """
    valid_nodes = []
    for i, node in enumerate(nodes):
        if not isinstance(node, dict) or 'title' not in node:
            continue
        
        clean_title = re.sub(r'^[\d\.]+\s*', '', node['title']).strip()
        new_num = f"{prefix}{i+1}"
        
        clean_heading = normalize_section_heading(clean_title)
        if clean_heading in {"conclusion", "conclusions"}:
            clean_title = "Conclusion"
        elif clean_heading in {"discussion", "discussions"} and i == len(nodes) - 1 and (new_num.startswith('2.') or new_num.startswith('3.')):
            clean_title = "Discussion"
        
        if clean_title.lower() == "abstract":
            node['title'] = clean_title
        else:
            node['title'] = f"{new_num} {clean_title}" 
            
        node['section_id'] = f"sec_{new_num.replace('.', '_')}"
        
        node['level'] = len(new_num.split('.'))
        
        existing_papers = node.get('assigned_paper_ids', [])
        if not isinstance(existing_papers, list): existing_papers = []
        node['assigned_paper_ids'] = [pid for pid in existing_papers if str(pid) in valid_ids]
        
        if 'sub_sections' in node:
            if isinstance(node['sub_sections'], list):
                node['sub_sections'] = sanitize_and_rebuild_outline(
                    node['sub_sections'], valid_ids, prefix=f"{new_num}."
                )
            else:
                node['sub_sections'] = []
                
        valid_nodes.append(node)
        
    return valid_nodes

def format_outline_with_descriptions(chapters_data):
    """
    Convert the JSON tree into flat prompt text.
    """
    lines = []
    FORBIDDEN_HEADINGS = SPECIAL_HEADING_NAMES

    def traverse(node):
        if isinstance(node, list):
            for item in node:
                traverse(item)
            return
        if not isinstance(node, dict):
            return
            
        if "chapters" in node and isinstance(node["chapters"], list):
            for ch in node["chapters"]:
                traverse(ch)
            return

        sec_id = node.get('section_id', 'unknown_id')
        title = node.get('title', 'Untitled')
        desc = node.get('description', 'No description provided.') 
        sub_sections = node.get('sub_sections', [])
        
        kq = node.get('key_questions', [])
        sp = node.get('strategic_perspectives', [])
        tasks_str = ""
        if kq:
            tasks_str += f" | Key Questions: {' '.join(kq)}"
        if sp:
            tasks_str += f" | Strategic Perspectives: {' '.join(sp)}"

        heading_name = normalize_section_heading(title)
        is_parent = len(sub_sections) > 0
        is_forbidden = heading_name in FORBIDDEN_HEADINGS
        
        if sec_id == 'unknown_id' and title == 'Untitled':
            pass
        elif is_parent or is_forbidden:
            line = f"\n=== CONTEXT ONLY (NO ID): {title} ===\nDescription: {desc}"
            if is_parent:
                line += f"\n(Contains {len(sub_sections)} assignable sub-topics below:)"
            lines.append(line)
        else:
            line = f"[ID: {sec_id}] {title} | Description: {desc}{tasks_str}"
            lines.append(line)
        
        for child in sub_sections:
            traverse(child)
    
    traverse(chapters_data)
    return "\n".join(lines)

MAX_OUTLINE_RETRY = 6


def _normalize_title(title):
    """
    Normalize titles for structural validation only.
    """
    return normalize_section_heading(title)


def _is_discussion_title(title):
    """
    Check whether a title is a real Discussion node.
    """
    return _normalize_title(title) in {"discussion", "discussions"}


def _strip_json_fence(text):
    """
    Strip possible Markdown code fences from LLM output.
    """
    if not isinstance(text, str):
        return text

    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def validate_methods_outline_requirements(outline):
    """
    Validate the required Methods outline shape:
    1. exactly five Level-1 chapters;
    2. Level-1 chapter flow:
       1 Introduction
       2 Background
       3 Methods
       4 Challenges and Prospects
       5 Conclusion
    3. Chapter 3 has 3-5 methodological Level-2 nodes before the final Discussion;
    4. the final Chapter 3 Level-2 node is Discussion with no Level-3 children;
    5. each non-Discussion Level-2 node has Level-3 children;
    6. each non-Discussion Level-2 node has 4-6 non-Discussion technical variants.
    """
    if isinstance(outline, str):
        try:
            outline = json.loads(_strip_json_fence(outline))
        except Exception:
            return False, "The generated outline is not valid JSON."

    if not isinstance(outline, dict):
        return False, "The generated outline must be a JSON object."

    chapters = outline.get("chapters")
    if not isinstance(chapters, list):
        return False, "The generated outline must contain a chapters list."

    if len(chapters) != 5:
        return False, "The outline must contain exactly five Level-1 chapters."

    expected_level1_numbers = ["1", "2", "3", "4", "5"]

    for chapter, expected_number in zip(chapters, expected_level1_numbers):
        # Check numbering before heading normalization removes it.
        title = str(chapter.get("title", "")).strip()
        if not re.match(rf"^{expected_number}\.?(?:\s|$)", title):
            return False, f"Level-1 chapter {expected_number} is missing or incorrectly ordered."

    methods_l2 = chapters[2].get("sub_sections", [])
    if not isinstance(methods_l2, list) or len(methods_l2) == 0:
        return False, "Chapter 3 Methods must contain Level-2 sections."

    final_l2 = methods_l2[-1]
    final_l2_title = final_l2.get("title", "")

    if not _is_discussion_title(final_l2_title):
        return False, "The last Level-2 node of Chapter 3 Methods must be the global Discussion node."

    final_l2_sub_sections = final_l2.get("sub_sections", [])
    if isinstance(final_l2_sub_sections, list) and len(final_l2_sub_sections) > 0:
        return False, "The final global 3.x Discussion node must not contain Level-3 sub_sections."

    methodological_l2_nodes = methods_l2[:-1]

    if not (3 <= len(methodological_l2_nodes) <= 5):
        return False, "Chapter 3 Methods must contain 3 to 5 Level-2 methodological paradigm nodes, excluding the final global Discussion."

    for l2_node in methodological_l2_nodes:
        l2_title = l2_node.get("title", "")
        l3_nodes = l2_node.get("sub_sections", [])

        if not isinstance(l3_nodes, list) or len(l3_nodes) == 0:
            return False, f"The Level-2 methodological paradigm '{l2_title}' must contain Level-3 sub_sections."

        technical_l3_nodes = [
            node for node in l3_nodes
            if not _is_discussion_title(node.get("title", ""))
        ]

        if not (4 <= len(technical_l3_nodes) <= 6):
            return False, (
                f"The Level-2 methodological paradigm '{l2_title}' must contain "
                "4 to 6 Level-3 technical variants, excluding Discussion."
            )

    return True, ""

def step1_generate_skeleton(query, inventory):
    print("\n🏗️  Stage 1: Generating Architecture (Global Context)...")

    inventory_context = ""
    for p in inventory:
        inventory_context += f"{p['step1_inventory']}\n\n"

    base_prompt = load_prompt("generate_skeleton.txt")
    base_user_input = (
        f"User Query: {query}\n\n"
        f"Paper Inventory:\n{inventory_context}\n\n"
        "Generate JSON outline."
    )

    validation_hint = ""
    last_validation_error = ""

    for retry_idx in range(1, MAX_OUTLINE_RETRY + 1):
        print(f"\n🧠 Step 1 Outline Attempt {retry_idx}/{MAX_OUTLINE_RETRY}: thinking mode enabled.")

        if validation_hint:
            user_input = f"{validation_hint}\n\n{base_user_input}"
        else:
            user_input = base_user_input

        messages = [
            {"role": "system", "content": base_prompt},
            {"role": "user", "content": user_input}
        ]

        try:
            raw_output = call_llm_with_thinking(
                messages,
                stream=True,
                retries=1,
                error_prefix="Step 1 outline API Error",
            )

            clean_out = re.sub(r'<think>.*?</think>', '', raw_output, flags=re.DOTALL).strip()
            if not clean_out:
                clean_out = raw_output

            clean_out = clean_json_string(clean_out)

            print(f"\n🔍 [Debug JSON Preview - Attempt {retry_idx}]:\n{clean_out[:500]}...\n")

            skeleton = json_repair.loads(clean_out)

            is_valid, error_message = validate_methods_outline_requirements(skeleton)
            if is_valid:
                print("✅ Step 1 outline structure validation passed.")
                return skeleton

            last_validation_error = error_message
            print(f"⚠️ Step 1 outline structure validation failed: {error_message}")

            validation_hint = (
                f"Previous outline generation failed structural validation: {error_message} "
                "Regenerate the entire survey outline while strictly satisfying this structural requirement."
            )

        except ModelConfigurationError:
            raise
        except Exception as e:
            last_validation_error = str(e)
            print(f"❌ Step 1 Attempt {retry_idx} Failed: {e}")

            validation_hint = (
                f"Previous outline generation failed because of this error: {e} "
                "Regenerate the entire survey outline and strictly output valid JSON only."
            )

        if retry_idx < MAX_OUTLINE_RETRY:
            time.sleep(3)

    print(
        f"❌ Step 1 Failed after {MAX_OUTLINE_RETRY} outline attempts. "
        f"Last error: {last_validation_error}"
    )
    return None

def step2_route_papers(inventory, outline_map_str):
    print("\n📮 Stage 2: Routing Papers (The Postman)...")
    
    base_prompt = load_prompt("assign_papers.txt")
    base_prompt = base_prompt.replace("[FULL_OUTLINE_WITH_DESCRIPTIONS]", outline_map_str)
    
    routing_table = {}
    batch_size = 10 
    
    def process_single_batch(batch_idx, batch, attempt=1):
        local_routing = {}
        batch_str = ""
        for p in batch:
            batch_str += f"{p['step2_inventory']}\n\n"
            
        final_system_prompt = base_prompt.replace("[CANDIDATE_PAPERS_STR]", batch_str)
        user_msg = "Please generate the routing JSON for the above papers."
        try:
            print(f"🧠 Step 2 Batch {batch_idx + 1}: non-thinking mode enabled.")
            messages = [
                {"role": "system", "content": final_system_prompt},
                {"role": "user", "content": user_msg}
            ]

            raw_output = call_llm_without_thinking(
                messages,
                retries=1,
                error_prefix=f"Step 2 routing batch {batch_idx + 1} API Error",
            )
            
            clean_out = re.sub(r'<think>.*?</think>', '', raw_output, flags=re.DOTALL).strip()
            if not clean_out: 
                clean_out = raw_output 
                
            clean_out = clean_json_string(clean_out)
            result = json_repair.loads(clean_out)
            
            if isinstance(result, list):
                temp_dict = {}
                for item in result:
                    if isinstance(item, dict): temp_dict.update(item)
                result = temp_dict

            if isinstance(result, dict):
                def flatten_dict(d):
                    res = {}
                    for k, v in d.items():
                        if isinstance(v, dict) and "targets" not in v: 
                            res.update(flatten_dict(v))
                        else: 
                            res[k] = v
                    return res
                
                flat_result = flatten_dict(result)
                valid_batch_pids = {p['id'] for p in batch}
                
                for key, values in flat_result.items():
                    key_str = str(key).strip()
                    
                    if key_str in valid_batch_pids:
                        if isinstance(values, dict):
                            local_routing[key_str] = values
                        else:
                            if not isinstance(values, list): values = [values]
                            clean_ids = [str(sid).strip() for sid in values]
                            local_routing.setdefault(key_str, []).extend(clean_ids)
                    else:
                        if not isinstance(values, list): values = [values]
                        for val in values:
                            val_str = str(val).strip()
                            if val_str in valid_batch_pids:
                                local_routing.setdefault(val_str, []).append(key_str)
                            
        except Exception as e:
            if attempt >= 3 or isinstance(e, ModelConfigurationError):
                raise RuntimeError(f"Paper assignment failed for batch {batch_idx + 1}") from e
            print(f"⚠️ Batch {batch_idx + 1} failed: {e}. Retrying in 5 seconds...")
            time.sleep(5)
            return process_single_batch(batch_idx, batch, attempt + 1)
            
        return local_routing

    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    batches = [inventory[i : i + batch_size] for i in range(0, len(inventory), batch_size)]
    
    with ThreadPoolExecutor(max_workers=GLOBAL_STRUCTURE_ROUTER_WORKERS) as executor:
        future_to_batch = {
            executor.submit(process_single_batch, i, batch): i
            for i, batch in enumerate(batches)
        }

        for future in tqdm(
            as_completed(future_to_batch),
            total=len(batches),
            desc=f"Routing Batches (Workers={GLOBAL_STRUCTURE_ROUTER_WORKERS})"
        ):
            batch_result = future.result()
            for pid, targets_data in batch_result.items():
                if isinstance(targets_data, dict):
                    routing_table[pid] = targets_data
                else:
                    routing_table.setdefault(pid, []).extend(targets_data)
                    
    return routing_table

def step3_merge_to_skeleton(chapters, routing_table):
  
    total_assigned = 0
    
    if isinstance(chapters, dict):
        chapters = [chapters]
        
    for ch in chapters:
        if isinstance(ch, list):
            total_assigned += step3_merge_to_skeleton(ch, routing_table)
            continue
        if not isinstance(ch, dict):
            continue

        sec_id = str(ch.get('section_id', '')).lower().strip()
        title = str(ch.get('title', '')).lower().strip()
        
        sec_id = str(ch.get('section_id', '')).lower().strip()
        
        matched_papers = []
        for pid, route_data in routing_table.items():
            if isinstance(route_data, dict) and "targets" in route_data:
                target_sec_ids = route_data["targets"]
            elif isinstance(route_data, list):
                target_sec_ids = route_data
            else:
                target_sec_ids = [str(route_data)]
                
            if not isinstance(target_sec_ids, list):
                continue
                
            for target_id in target_sec_ids:
                t_id = str(target_id).strip().lower()
                
                if re.match(r'^[\d\.]+$', t_id):
                    t_id = "sec_" + t_id.strip('.').replace('.', '_')
                elif t_id.startswith("section_"):
                    t_id = "sec_" + t_id[8:]
                t_id = re.sub(r'[-\s]+', '_', t_id)

                if t_id == sec_id:
                    matched_papers.append(pid)
                    break
        
        existing = ch.get('assigned_paper_ids', [])
        new_list = list(set(existing + matched_papers))
        ch['assigned_paper_ids'] = new_list
        
        if len(new_list) > 0:
            total_assigned += len(matched_papers)
            
        if ch.get('sub_sections'):
            total_assigned += step3_merge_to_skeleton(ch['sub_sections'], routing_table)
            
    return total_assigned


def main():
    USER_QUERY = load_user_query_from_retrieval_meta(KEY_INFO_DIR)

    all_inventory = load_inventory(KEY_INFO_DIR)
    if not all_inventory:
        return

    total_retrieved_papers = len(all_inventory)

    if total_retrieved_papers == 0:
        print("❌ Inventory is empty. Exiting.")
        return

    routing_inventory = select_outline_inventory(all_inventory, GLOBAL_OUTLINE_TOP_K)
    skeleton_inventory = select_step1_skeleton_inventory(
        routing_inventory,
        cap=500,
        keep_top=300,
        random_sample=200
    )

    total_papers = len(routing_inventory)
    total_skeleton_papers = len(skeleton_inventory)

    print(
        f"📚 Retrieval candidates loaded: {total_retrieved_papers}. "
        f"Using top {total_papers} papers for routing "
        f"(GLOBAL_OUTLINE_TOP_K={GLOBAL_OUTLINE_TOP_K}). "
        f"Using {total_skeleton_papers} papers for Step 1 skeleton generation."
    )

    def extract_chapters_list(data):
        if isinstance(data, list):
            if len(data) > 0 and isinstance(data[0], dict) and ('title' in data[0] or 'section_id' in data[0]):
                return data
            for item in data:
                res = extract_chapters_list(item)
                if res: return res
        elif isinstance(data, dict):
            if 'chapters' in data and isinstance(data['chapters'], list):
                return data['chapters']
            for v in data.values():
                res = extract_chapters_list(v)
                if res: return res
        return []

    def clear_hallucinated_papers(nodes):
        if not isinstance(nodes, list): return
        for node in nodes:
            if isinstance(node, dict):
                node['assigned_paper_ids'] = []  
                clear_hallucinated_papers(node.get('sub_sections', []))

    def get_all_assigned_ids(nodes):
        unique_ids = set()
        if isinstance(nodes, dict): nodes = [nodes]
        if not isinstance(nodes, list): return unique_ids
            
        for node in nodes:
            if isinstance(node, list):
                unique_ids.update(get_all_assigned_ids(node))
                continue
            if not isinstance(node, dict): continue
                
            unique_ids.update(node.get('assigned_paper_ids', []))
            if node.get('sub_sections'):
                unique_ids.update(get_all_assigned_ids(node['sub_sections']))
        return unique_ids

    def final_citation_sweep(nodes):
        for node in nodes:
            if 'assigned_paper_ids' in node:
                node['assigned_paper_ids'] = [pid for pid in node['assigned_paper_ids'] if str(pid) in valid_paper_ids]
            if node.get('sub_sections'):
                final_citation_sweep(node['sub_sections'])

    MAX_PIPELINE_RETRIES = 5
    TARGET_COVERAGE_RATIO = 0.60
    
    final_output = None
    best_coverage = 0
    best_output = None

    for attempt in range(1, MAX_PIPELINE_RETRIES + 1):
        print(f"\n{'='*50}")
        print(f"🚀 [Pipeline Attempt {attempt}/{MAX_PIPELINE_RETRIES}] Starting Survey Generation...")
        print(f"{'='*50}")


        skeleton = step1_generate_skeleton(USER_QUERY, skeleton_inventory)
        if not skeleton:
            print("⚠️ Step 1 (Skeleton Generation) failed. Retrying pipeline...")
            time.sleep(5)
            continue
        
        chapters_data = extract_chapters_list(skeleton)
        if not chapters_data:
            print("⚠️ Could not extract valid chapters structure. Retrying pipeline...")
            time.sleep(5)
            continue

        clear_hallucinated_papers(chapters_data)
        valid_paper_ids = {p['id'] for p in routing_inventory}
        chapters_data = sanitize_and_rebuild_outline(chapters_data, valid_paper_ids)
        
        outline_map_str = format_outline_with_descriptions(chapters_data)
        routing_table = step2_route_papers(routing_inventory, outline_map_str)
        if is_explicit_run_context():
            debug_router_dir = os.path.join(GLOBAL_RUN_LOG_DIR, "router")
        else:
            output_parent = os.path.dirname(OUTPUT_FILE) or "."
            debug_router_dir = os.path.join(output_parent, "debug", "router")
        os.makedirs(debug_router_dir, exist_ok=True)
        run_name = os.path.basename(os.path.normpath(KEY_INFO_DIR))
        debug_router_file = os.path.join(debug_router_dir, f"{run_name}_routing_table_attempt_{attempt}.json")
        with open(debug_router_file, 'w', encoding='utf-8') as f:
            json.dump(routing_table, f, indent=4, ensure_ascii=False)
        print(f"📝 [Debug] Routing table with reasoning saved to: {debug_router_file}")
        
        print("\n🔗 Stage 3: Merging & Reducing (with Rules)...")
        
        total_links = step3_merge_to_skeleton(chapters_data, routing_table)
        
        final_citation_sweep(chapters_data)
        final_assigned_pids = get_all_assigned_ids(chapters_data)
        coverage = len(final_assigned_pids)
        coverage_ratio = coverage / total_papers if total_papers > 0 else 0
        
        print(f"\n📊 Attempt {attempt} Result: Coverage {coverage} / {total_papers} ({coverage_ratio*100:.1f}%) | Total Citations: {total_links}")

        current_output = {
            "survey_title": skeleton.get("survey_title", USER_QUERY) if isinstance(skeleton, dict) else USER_QUERY,
            "original_user_query": USER_QUERY,
            "retrieval_candidate_count": total_retrieved_papers,
            "outline_candidate_top_k": GLOBAL_OUTLINE_TOP_K,
            "outline_candidate_count": total_papers,
            "step1_skeleton_candidate_count": total_skeleton_papers,
            "chapters": chapters_data
        }

        if coverage > best_coverage:
            best_coverage = coverage
            best_output = current_output

        if coverage_ratio >= TARGET_COVERAGE_RATIO:
            print(f"🎉 Coverage target ({TARGET_COVERAGE_RATIO*100}%) met! Breaking loop.")
            final_output = current_output
            break
        else:
            if attempt < MAX_PIPELINE_RETRIES:
                print(f"📉 Coverage too low ({coverage_ratio*100:.1f}% < {TARGET_COVERAGE_RATIO*100}%). Discarding outline and starting over...")
                time.sleep(10)
            else:
                print(f"⚠️ Reached max retries ({MAX_PIPELINE_RETRIES}). Saving the best outline achieved (Coverage: {best_coverage}/{total_papers}).")
                final_output = best_output

    if final_output and best_coverage > 0:
        os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(final_output, f, indent=4, ensure_ascii=False)
        print(f"\n💾 Final Pipeline Saved to: {OUTPUT_FILE} (Final Coverage: {best_coverage}/{total_papers})")
    else:
        print(f"\n❌ 🚨 Fatal error: paper coverage is still 0 after {MAX_PIPELINE_RETRIES} attempts. Outline generation failed; check Step 2 routing or paper-topic match quality.")

if __name__ == "__main__":
    main()
