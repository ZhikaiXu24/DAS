import os
import re
import json
import time
import argparse
import random
from copy import deepcopy
import json_repair
from prompt_builder import build_scholar_prompt
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from config import (
    GLOBAL_OUTPUT_DIR,
    GLOBAL_INPUT_CONFIG_PATH,
    GLOBAL_SURVEY_LENGTH_PROFILE,
    GLOBAL_MAIN_WRITING_WORKERS,
    GLOBAL_EVIDENCE_SEARCH_MODE,
    GLOBAL_EVIDENCE_SEARCH_MAX_PER_PARAGRAPH,
    GLOBAL_EVIDENCE_SEARCH_MAX_PER_SECTION,
    GLOBAL_RUN_LOG_DIR,
    GLOBAL_REVIEW_MAX_LOOPS,
    GLOBAL_REVIEW_MAX_DIRECT_EDITS_PER_PARAGRAPH,
    GLOBAL_REVIEW_MAX_PARAGRAPH_REPLANS,
    GLOBAL_REVIEW_MAX_SECTION_REPLANS,
    GLOBAL_REVIEW_ESCALATE_ON_FAST_CHECK_REJECTION,
    GLOBAL_REVIEW_SAVE_EVENTS,
)
from model_clients import call_llm_without_thinking
import sys
from datetime import datetime
from threading import Lock
from tools import (
    pre_load_paper_metadata,
    run_lite_evidence_search,
    fast_self_check,
    fix_unicode_math_in_draft,
    get_node_properties,
    normalize_section_heading,
    canonicalize_paper_id,
    repair_unescaped_ampersands_outside_math,
    repair_repeated_intro_mini_heading,
    final_language_purity_check,
)
class DualLogger:
    def __init__(self, log_path, stream):
        self.terminal = stream
        self.log = open(log_path, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        if not message.startswith('\r'):
            self.log.write(message)
            self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return hasattr(self.terminal, 'isatty') and self.terminal.isatty()

GLOBAL_VALID_IDS = set()
EVIDENCE_REQUEST_TOTAL = 0
EVIDENCE_REQUEST_LOCK = Lock()
REVIEW_EVENT_LOCK = Lock()

def log_review_event(event):
    """Append one structured reviewer event without mixing worker output."""
    if not GLOBAL_REVIEW_SAVE_EVENTS or not GLOBAL_RUN_LOG_DIR:
        return
    os.makedirs(GLOBAL_RUN_LOG_DIR, exist_ok=True)
    event_path = os.path.join(GLOBAL_RUN_LOG_DIR, "review_events.jsonl")
    payload = dict(event)
    payload.setdefault("timestamp", datetime.now().isoformat(timespec="seconds"))
    with REVIEW_EVENT_LOCK:
        with open(event_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

# === Fixed Evidence Search Budget ===
# Evidence search is intentionally sparse: it is only used after Stage 2 when indispensable details are missing from Metadata.
MAX_EVIDENCE_SEARCH_PER_PARAGRAPH = GLOBAL_EVIDENCE_SEARCH_MAX_PER_PARAGRAPH
MAX_EVIDENCE_SEARCH_PER_SECTION = GLOBAL_EVIDENCE_SEARCH_MAX_PER_SECTION

def call_llm(messages, retries=3):
    """Call the non-thinking text LLM; API settings are centralized in model_clients.py."""
    return call_llm_without_thinking(
        messages,
        retries=retries,
        error_prefix="API Error",
    )
         
def extract_tag(text, tag_name):
    if not isinstance(text, str):
        return None

    pattern = rf"<{tag_name}>(.*?)</{tag_name}>"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()

    closing_tag = f"</{tag_name}>"
    if closing_tag in text and f"<{tag_name}>" not in text:
        rescued = text.split(closing_tag, 1)[0].strip()
        if rescued and not re.search(r'<(?!/?draft\b)[^>]+>', rescued):
            return rescued

    return None

def clean_json_string(json_str):
    """Strip Markdown fences that the model may add."""
    json_str = json_str.strip()
    if json_str.startswith("```json"): json_str = json_str[7:]
    elif json_str.startswith("```"): json_str = json_str[3:]
    if json_str.endswith("```"): json_str = json_str[:-3]
    return json_str.strip()

def escape_latex_section_title(text):
    """
    Escape LaTeX section/subsection/subsubsection titles only.
    """
    if not text:
        return ""

    text = str(text)

    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }

    return "".join(replacements.get(ch, ch) for ch in text)

def log_evidence_request_count(executed_count, section_title="", para_id=""):
    """Thread-safe counter for executed Stage 2.5 evidence requests."""
    global EVIDENCE_REQUEST_TOTAL
    if executed_count <= 0:
        return

    with EVIDENCE_REQUEST_LOCK:
        EVIDENCE_REQUEST_TOTAL += executed_count
        tqdm.write(
            f"🔎 [Evidence Request Counter] +{executed_count} | "
            f"TOTAL={EVIDENCE_REQUEST_TOTAL} | "
            f"Section='{section_title}' | Para={para_id}"
        )

def extract_abstract_context(node, include_refs=False, skeleton_only=False):
    """Extract the outline skeleton, optionally omitting Focus descriptions."""
    tree_lines = []
    survey_title = node.get("survey_title", "Unknown Title")

    if "chapters" in node:
        for chapter in node["chapters"]:
            c_title = chapter.get("title", "")
            c_desc = chapter.get("description", "")
            
            c_id = chapter.get("section_id", "")
            tree_lines.append(f"- {c_title} (ID: {c_id})")
            if c_desc and not skeleton_only:
                tree_lines.append(f"  [Focus]: {c_desc}")
                
            if "sub_sections" in chapter:
                for sub in chapter["sub_sections"]:
                    s_title = sub.get("title", "")
                    s_desc = sub.get("description", "")
                    
                    s_ref_str = ""
                    if include_refs and not skeleton_only:
                        s_papers = sub.get("assigned_paper_ids", [])
                        if s_papers:
                            sampled = random.sample(s_papers, min(2, len(s_papers)))
                            s_ref_str = f" (Refs: {', '.join(sampled)})"
                    
                    s_id = sub.get("section_id", "")
                    tree_lines.append(f"  * {s_title} (ID: {s_id}){s_ref_str}")
                    if s_desc and not skeleton_only:
                        tree_lines.append(f"    [Focus]: {s_desc}")
                    
                    if "sub_sections" in sub:
                        for subsub in sub["sub_sections"]:
                            ss_title = subsub.get("title", "")
                            ss_desc = subsub.get("description", "")
                            
                            ss_ref_str = ""
                            if include_refs and not skeleton_only:
                                ss_papers = subsub.get("assigned_paper_ids", [])
                                if ss_papers:
                                    sampled = random.sample(ss_papers, min(2, len(ss_papers)))
                                    ss_ref_str = f" (Refs: {', '.join(sampled)})"
                            
                            ss_id = subsub.get("section_id", "")
                            tree_lines.append(f"    + {ss_title} (ID: {ss_id}){ss_ref_str}")
                            if ss_desc and not skeleton_only:
                                tree_lines.append(f"      [Focus]: {ss_desc}")
                        
    return survey_title, "\n".join(tree_lines)

def extract_local_context(global_context, current_title):
    """
    Extract preceding sibling context for the current Discussion node.
    """
    match = re.search(r'^(\d+(?:\.\d+)*)', current_title.strip())
    if not match:
        return global_context
    
    sec_num = match.group(1)
    parts = sec_num.split('.')
    if len(parts) < 2:
        return global_context
        
    parent_parts = parts[:-1] # "3.1.5" -> ['3', '1']
    current_last_idx = int(parts[-1]) # "3.1.5" -> 5
    
    local_lines = []
    keep_line = False
    
    for line in global_context.split('\n'):
        if line.startswith("###"):
            local_lines.append(line)
            keep_line = False
            continue
            
        num_match = re.match(r'^(?:\s*[-*+]\s+|\[)(\d+(?:\.\d+)*)', line)
        if num_match:
            line_num = num_match.group(1)
            line_parts = line_num.split('.')
            
            if len(line_parts) > len(parent_parts) and line_parts[:len(parent_parts)] == parent_parts:
                sibling_idx = int(line_parts[len(parent_parts)])
                if sibling_idx < current_last_idx:
                    keep_line = True
                else:
                    keep_line = False
            else:
                keep_line = False
        
        if keep_line:
            local_lines.append(line)
            
    return "\n".join(local_lines) if len(local_lines) > 2 else global_context

def run_scholar_pipeline(section_data, output_dir=None):
    evidence_search_mode = section_data.get("_evidence_search_mode", "off")
    title = section_data.get('title', 'Unknown Section')
    
    base_desc = section_data.get('description', '')
    section_id = str(section_data.get('section_id', 'unknown_sec')).strip() or "unknown_sec"
    expected_output_dir = output_dir or GLOBAL_OUTPUT_DIR
    expected_output_path = os.path.join(expected_output_dir, f"{section_id}.tex")
    last_reviewer_critique = "N/A: Reviewer stage has not returned a non-PASS critique yet."
    assigned_ids = section_data.get('assigned_paper_ids', [])
    
    desc_stage1 = section_data.get('desc_stage1', base_desc)
    desc_stage2 = section_data.get('desc_stage2', base_desc)
    desc_stage3 = section_data.get('desc_stage3', base_desc)
    
    kq_list = section_data.get('key_questions', [])
    sp_list = section_data.get('strategic_perspectives', [])
    tasks = kq_list + sp_list
    core_tasks_str = ""
    if tasks:
        tasks_formatted = "\n".join([f"- {task}" for task in tasks])
        core_tasks_str = f"[Core Academic Tasks to Address]:\n{tasks_formatted}"
        
    props = get_node_properties(section_data)

    if props.get("is_parent_node") and "sub_sections" in section_data:
        roadmap_lines = []
        for sub in section_data["sub_sections"]:
            s_title = sub.get("title", "")
            s_desc = sub.get("description", "")
            s_id = sub.get("section_id", "")
            
            if normalize_section_heading(s_title) in {"discussion", "discussions"}:
                continue
            roadmap_lines.append(f"- {s_title} (ID: {s_id}): {s_desc}")
            
        if roadmap_lines:
            roadmap_str = "\n\n[UPCOMING SUBSECTIONS ROADMAP (Use for \\ref{...} cross-referencing)]:\n" + "\n".join(roadmap_lines)
            desc_stage1 += roadmap_str
            desc_stage2 += roadmap_str
            desc_stage3 += roadmap_str

    print(f"\n[Pipeline Start] Section: {title}")

    # === Stage 1: Decision Gate & Macro Planning ===
    print("   [Stage 1] Decision Gate & Macro Planning...")
    slim_context_all = pre_load_paper_metadata(assigned_ids, mode="slim")
    
    prompt_stage1 = build_scholar_prompt("DECISION_GATE_AND_MACRO", title, desc_stage1, core_tasks_str, slim_context_all, props=props)
    
    messages_stage1 = [{"role": "system", "content": prompt_stage1}, {"role": "user", "content": "Start. Output <draft> OR <para_plan>."}]
    
    para_plan = None
    stage1_draft = None
    draft_states = {} 
    macro_loop = 0
    section_search_count = 0
    last_valid_draft_states = {}
    direct_edit_attempts = {}
    direct_edit_failures = {}
    paragraph_replan_counts = {}
    section_replan_count = 0
    while macro_loop < GLOBAL_REVIEW_MAX_LOOPS:
        macro_loop += 1
        
        if not para_plan:
            for attempt in range(3):
                out_stage1 = call_llm(messages_stage1)
                stage1_draft = extract_tag(out_stage1, "draft")
                
                if stage1_draft:
                    if props["is_forbidden_route_a"]:
                        print("   Route A triggered illegally! Forcing Agent to use <para_plan>.")
                        messages_stage1.append({"role": "assistant", "content": out_stage1})
                        messages_stage1.append({
                            "role": "user", 
                            "content": "SYSTEM ALERT: You used Route A (`<draft>`) for a section that STRICTLY requires Route B (`<para_plan>`). Even if there are 0 papers assigned, you MUST output a detailed `<para_plan>` JSON array. Do NOT output `<draft>` directly."
                        })
                        continue 
                    
                    stage1_draft_clean = stage1_draft.replace("<draft>", "").replace("</draft>", "").strip()
                    stage1_draft_clean = fix_unicode_math_in_draft(stage1_draft_clean)
                    
                    route_a_errors = fast_self_check(stage1_draft_clean, "", "", section_data, "RouteA", global_valid_ids=GLOBAL_VALID_IDS)
                    
                    if route_a_errors:
                        print(f"   Route A Fast Self-Check Failed: {len(route_a_errors)} errors detected.")
                        messages_stage1.append({"role": "assistant", "content": out_stage1})
                        error_msg = "SYSTEM ALERT: Your direct draft failed the formatting/content check. Please fix the following errors and output the corrected `<draft>`:\n"
                        for err in route_a_errors:
                            print(f"      -> Violation detail: {err}")
                            error_msg += f"- {err}\n"
                        messages_stage1.append({"role": "user", "content": error_msg})
                        continue
                    
                    print("   Agent decided to write an overview directly (Route A) and passed validation.")
                    return stage1_draft_clean
                    
                plan_str = extract_tag(out_stage1, "para_plan")
                if plan_str:
                    clean_str = clean_json_string(plan_str)
                    try:
                        temp_plan = json_repair.loads(clean_str)
                        
                        planned_pids = []
                        for p in temp_plan:
                            planned_pids.extend(p.get("paper_ids", []))
                        
                        context_ids = re.findall(r'\b\d{4}\.\d{4,5}\b', desc_stage1)
                        allowed_pids = set(assigned_ids) | {canonicalize_paper_id(pid) for pid in assigned_ids} | set(context_ids)

                        hallucinated_pids = {
                            pid for pid in planned_pids
                            if pid not in allowed_pids and canonicalize_paper_id(pid) not in allowed_pids
                        }
                                                
                        if hallucinated_pids:
                            print(f"   Macro Plan Verification Failed: Hallucinated fake papers {list(hallucinated_pids)}")
                            messages_stage1.append({"role": "assistant", "content": out_stage1})
                            messages_stage1.append({
                                "role": "user", 
                                "content": f"SYSTEM ALERT: Your plan failed verification. You hallucinated these fake papers: {list(hallucinated_pids)}. You can ONLY use papers from the provided Current Context. Please output the corrected <para_plan> JSON."
                            })
                            continue
                                      
                        if props["is_intro_p1"] and len(temp_plan) != 4:
                            print(f"   Macro Plan Verification Failed: Intro Part 1 has {len(temp_plan)} paragraphs instead of 4.")
                            messages_stage1.append({"role": "assistant", "content": out_stage1})
                            messages_stage1.append({"role": "user", "content": "SYSTEM ALERT: You MUST generate EXACTLY 4 paragraphs for Introduction Part 1. Please output the corrected <para_plan> JSON."})
                            continue
                            
                        elif props["is_intro_p2"] and len(temp_plan) != 3:
                            print(f"   Macro Plan Verification Failed: Intro Part 2 has {len(temp_plan)} paragraphs instead of 3.")
                            messages_stage1.append({"role": "assistant", "content": out_stage1})
                            messages_stage1.append({"role": "user", "content": "SYSTEM ALERT: You MUST generate EXACTLY 3 paragraphs for Introduction Part 2. Please output the corrected <para_plan> JSON."})
                            continue
                        
                        if (props["is_challenge_sub"] or props["is_reflective"] or props["is_parent_node"]) and len(temp_plan) != 1:
                            print(f"   Macro Plan Verification Failed: This specific section type requires EXACTLY 1 item, but got {len(temp_plan)}.")
                            messages_stage1.append({"role": "assistant", "content": out_stage1})
                            messages_stage1.append({"role": "user", "content": "SYSTEM ALERT: You MUST generate EXACTLY 1 item in your `<para_plan>` JSON for this specific section type. All points must be consolidated into this single item. Please output the corrected <para_plan> JSON."})
                            continue

                        if props["is_prospect_sub"] and len(temp_plan) < 2:
                            print(f"   Macro Plan Verification Failed: 4.2.x requires 2-3 paragraphs, but got {len(temp_plan)}.")
                            messages_stage1.append({"role": "assistant", "content": out_stage1})
                            messages_stage1.append({"role": "user", "content": "SYSTEM ALERT: You MUST plan 2 to 3 distinct paragraphs in your `<para_plan>` for this Future Prospects section to cover different aspects of the vision. DO NOT merge everything into a single item. Please output the corrected `<para_plan>` JSON."})
                            continue
                        
                        para_plan = temp_plan
                        print(f"   Macro Plan parsed successfully. Total Paragraphs: {len(para_plan)}")
                        draft_states = {
                            str(p["para_id"]): {
                                "theme": p["theme"],
                                "pids": p.get("paper_ids", []),
                                "point_plan": "",
                                "evidence_context": "",
                                "draft": ""
                            }
                            for p in para_plan
                        }
                        break
                        
                    except json.JSONDecodeError as e:
                        print(f"   JSON Parse Error on attempt {attempt+1}: {e}")
                        messages_stage1.append({"role": "assistant", "content": out_stage1})
                        messages_stage1.append({"role": "user", "content": f"JSON Format Error: {str(e)}. Please fix the syntax and output <para_plan> again."})
                        
            if not para_plan:
                print("   [WARNING] Failed to generate valid macro plan in this macro loop.")
                continue

        previous_paragraphs_context = ""
        full_macro_plan_str = json.dumps(para_plan, indent=2, ensure_ascii=False) if para_plan else ""

        for p_id, state in draft_states.items():
            if state["draft"]:
                previous_paragraphs_context += f"\n\n{state['draft']}"
                continue 
                
            para_theme = state["theme"]
            para_pids = state["pids"]
            
            print(f"\n   --- Processing Paragraph {p_id}: {para_theme} (Papers: {len(para_pids)}) ---")
            
            # === Stage 2: Meso Planning ===
            if not state["point_plan"]:
                print("      [Stage 2] Point Planning...")
                tqdm.write(f"      🔎 [Stage 2 Debug] Para {p_id}, Theme='{para_theme}', Papers={para_pids}")
                accumulated_point_plans = ""
                for prev_id, prev_state in draft_states.items():
                    if int(prev_id) < int(p_id) and prev_state["point_plan"]:
                        accumulated_point_plans += f"\n[Para {prev_id} Theme: {prev_state['theme']}]\n{prev_state['point_plan']}\n"

                full_context_para = pre_load_paper_metadata(para_pids, mode="full")
                tqdm.write(f"      🔎 [Stage 2 Debug] Loaded full metadata chars={len(full_context_para)}")
                assigned_paper_ids_note = (
                    str(para_pids)
                    if para_pids
                    else r"NONE: This paragraph has zero assigned papers. Do NOT generate any \cite{} commands for this paragraph."
                )

                stage2_extra_info = (
                    f"### CURRENT PARAGRAPH ASSIGNED PAPER IDS (CRITICAL)\n"
                    f"{assigned_paper_ids_note}\n\n"
                    f"### GLOBAL MACRO PLAN FOR THIS SECTION (Context Only)\n"
                    f"Understand the overall structure. DO NOT extract points that belong to the themes of other paragraphs:\n"
                    f"{full_macro_plan_str}\n\n"
                    f"### PREVIOUSLY PLANNED POINTS (CRITICAL)\n"
                    f"DO NOT extract any mechanisms, keywords, or concepts that overlap with these prior plans:\n"
                    f"{accumulated_point_plans if accumulated_point_plans else 'None (This is the first paragraph).'}"
                )
                
                if state.get("replan_critique"):
                    stage2_extra_info += (
                        f"\n\n### REVIEWER CRITIQUE FOR REPLANNING (CRITICAL)\n"
                        f"Your previous point plan for this paragraph was REJECTED. You MUST read this critique and fix the logical flaws in your new <point_plan>:\n"
                        f"{state['replan_critique']}"
                    )

                if evidence_search_mode == "on":
                    stage2_extra_info += (
                        "\n\n### OPTIONAL ORIGINAL-TEXT SEARCH REQUEST PROTOCOL\n"
                        "You MUST first generate the normal <point_plan> based on the provided Metadata.\n"
                        "The Metadata is the primary source and is sufficient in most cases. DO NOT request original-text search frequently.\n"
                        "DO NOT request original-text search to verify values, comparisons, datasets, limitations, architecture details, or method descriptions already present in the Metadata.\n"
                        "Only if ONE critical and indispensable detail is completely missing from Metadata, you may append ONE optional <evidence_request> JSON object after <point_plan>.\n"
                        "The request must target exactly one assigned paper and exactly one missing detail. Choose only the most important missing detail for this paragraph.\n"
                        "Format:\n"
                        "<evidence_request>\n"
                        "{\"paper_id\": \"exact paper ID from this paragraph\", \"query\": \"specific missing detail to find\", \"reason\": \"why this detail is indispensable and absent from Metadata\"}\n"
                        "</evidence_request>\n"
                        "If no indispensable missing detail exists, OMIT <evidence_request> entirely."
                    )
                
                prompt_stage2 = build_scholar_prompt("MESO_PLANNING", title, f"Paragraph Theme: {para_theme}\n\n[Section Context]:\n{desc_stage2}", core_tasks_str, metadata_context=full_context_para, extra_info=stage2_extra_info, props=props)
                                
                stage2_user_instruction = (
                    "Generate <point_plan>. If and only if one indispensable detail is missing from Metadata, optionally append one <evidence_request>."
                    if evidence_search_mode == "on"
                    else "Generate <point_plan>."
                )
                messages_stage2 = [{"role": "system", "content": prompt_stage2}, {"role": "user", "content": stage2_user_instruction}]
                point_plan = None
                stage2_raw_output = ""
                for attempt in range(3):
                    out_stage2 = call_llm(messages_stage2)
                    stage2_raw_output = out_stage2
                    point_plan = extract_tag(out_stage2, "point_plan")
                    evidence_req_preview = extract_tag(out_stage2, "evidence_request")
                    tqdm.write(f"      🔎 [Stage 2 Debug] Raw output chars={len(out_stage2)}, has_point_plan={bool(point_plan)}, has_evidence_request={bool(evidence_req_preview)}")

                    if evidence_req_preview:
                        tqdm.write(f"      🔎 [Stage 2 Debug] evidence_request raw:\n{evidence_req_preview[:1000]}")
                    if not point_plan:
                        print(f"       Missing <point_plan> tag on attempt {attempt+1}.")
                        
                        cleaned_out2 = out_stage2.strip()
                        cleaned_out2 = re.sub(r'^```.*?\n', '', cleaned_out2)
                        cleaned_out2 = re.sub(r'\n```$', '', cleaned_out2).strip()
                        
                        if cleaned_out2 and ("Point 1" in cleaned_out2 or "- " in cleaned_out2 or "para_id" in cleaned_out2):
                            print("       Rescuing point plan from raw text...")
                            point_plan = cleaned_out2
                            
                    if point_plan:
                        break 
                    else:
                        messages_stage2.append({"role": "assistant", "content": out_stage2})
                        messages_stage2.append({"role": "user", "content": "You must output your plan wrapped in <point_plan> tags. Please follow the SOP."})

                state["point_plan"] = point_plan if point_plan else out_stage2
                state["evidence_context"] = ""

                # === Stage 2.5: Optional Original-Text Search ===
                # Only used for indispensable missing details explicitly requested after point planning.
                if evidence_search_mode == "on" and section_search_count < MAX_EVIDENCE_SEARCH_PER_SECTION:
                    evidence_req_str = extract_tag(stage2_raw_output, "evidence_request")
                    if evidence_req_str:
                        try:
                            evidence_request = json_repair.loads(clean_json_string(evidence_req_str))
                            remaining_budget = MAX_EVIDENCE_SEARCH_PER_SECTION - section_search_count
                            max_req = min(MAX_EVIDENCE_SEARCH_PER_PARAGRAPH, remaining_budget)
                            tqdm.write(f"      🔎 [Stage 2.5 Debug] Parsed evidence_request={evidence_request}")
                            tqdm.write(f"      🔎 [Stage 2.5 Debug] remaining_budget={remaining_budget}, max_req={max_req}")
                            if max_req > 0:
                                tqdm.write(f"      [Stage 2.5] Optional Evidence Search triggered. Budget: {max_req}")
                                evidence_context, executed_count = run_lite_evidence_search(
                                    evidence_request=evidence_request,
                                    allowed_paper_ids=para_pids,
                                    max_requests=max_req
                                )
                                section_search_count += executed_count
                                log_evidence_request_count(executed_count, section_title=title, para_id=p_id)
                                state["evidence_context"] = evidence_context or ""
                                tqdm.write(f"      🔎 [Stage 2.5 Result] executed_count={executed_count}, section_search_count={section_search_count}")
                                tqdm.write(f"      🔎 [Stage 2.5 Result] evidence_context chars={len(state['evidence_context'])}")

                                if state["evidence_context"]:
                                    tqdm.write(f"      🔎 [Stage 2.5 Result Preview]\n{state['evidence_context'][:1200]}")
                        except Exception as e:
                            tqdm.write(f"      ⚠️ Stage 2.5 evidence request parse/search failed: {e}")
            
            current_point_plan = state["point_plan"]
            current_evidence_context = state.get("evidence_context", "")
            tqdm.write(f"      🔎 [Stage 3 Debug] evidence_context injected={bool(current_evidence_context)}, chars={len(current_evidence_context)}")
            # === Stage 3: Micro Drafting ===
            print("      [Stage 3] Drafting (Metadata is hidden from LLM now)...")
            combined_extra_info = (
                f"### Previously Generated Paragraphs in this Section (Do NOT repeat these! Ensure smooth transition from the last sentence):\n"
                f"{previous_paragraphs_context if previous_paragraphs_context else '(This is the first paragraph.)'}\n\n"
                f"### Current Paragraph Theme (Macro Goal)\n"
                f"{para_theme}\n\n"
                f"### Point Plan (Micro Details)\n"
                f"<point_plan>\n{current_point_plan}\n</point_plan>"
            )

            if current_evidence_context:
                combined_extra_info += (
                    f"\n\n### Optional Original-Text Evidence Retrieved for Missing Details\n"
                    f"Use this only when directly relevant. Do not introduce extra claims beyond the point_plan.\n"
                    f"{current_evidence_context}"
                )
            
            prompt_stage3 = build_scholar_prompt("MICRO_DRAFTING", title, desc_stage3, core_tasks_str, metadata_context="", extra_info=combined_extra_info, props=props)
            
            messages_stage3 = [{"role": "system", "content": prompt_stage3}, {"role": "user", "content": "Draft this paragraph. SYSTEM ALERT: You MUST wrap your ENTIRE output strictly inside <draft>...</draft> XML tags. Do not output any text outside these tags."}]
            loop = 0
            para_draft = None
            draft_text = None
            while loop < 6:
                loop += 1
                out_stage3 = call_llm(messages_stage3)
                
                if not out_stage3.strip():
                    tqdm.write("        ⚠️ LLM returned an empty string! Reminding Agent...")
                    messages_stage3.append({"role": "user", "content": "SYSTEM ALERT: Your previous response was completely empty. You MUST generate the `<draft>` text."})
                    continue
                    
                messages_stage3.append({"role": "assistant", "content": out_stage3})
                
                draft_text = extract_tag(out_stage3, "draft")
                
                if not draft_text:
                    tqdm.write(f"        ⚠️ LLM missed <draft> tags in Stage 3.")
                    tqdm.write(f"🤖 [LLM Stage 3 Raw Output]:\n{out_stage3}\n{'-'*40}")
                    
                    cleaned_out = out_stage3.strip()
                    cleaned_out = re.sub(r'^```.*?\n', '', cleaned_out) 
                    cleaned_out = re.sub(r'```$', '', cleaned_out).strip()

                    if cleaned_out.endswith("</draft>") and "<draft>" not in cleaned_out:
                        cleaned_out = cleaned_out.rsplit("</draft>", 1)[0].strip()
                    
                    if cleaned_out and not re.search(r'<[^>]+>', cleaned_out):
                        tqdm.write("        🛠️ Rescuing raw text into draft...")
                        draft_text = cleaned_out
                
                if draft_text:
                    draft_text = draft_text.replace("<draft>", "").replace("</draft>", "").strip()
                    draft_text = fix_unicode_math_in_draft(draft_text)
                    
                    tqdm.write("        🔍 Running Python Fast Self-Check...")
                    critiques = fast_self_check(draft_text, current_point_plan, previous_paragraphs_context, section_data, p_id, global_valid_ids=GLOBAL_VALID_IDS)
                    
                    if not critiques:
                        tqdm.write("         ✅ Paragraph Drafted and Passed Self-Check.")
                        para_draft = draft_text
                        break
                    else:
                        tqdm.write(f"         ⚠️ Self-Check Failed! {len(critiques)} rule(s) violated.")
                        for err_msg in critiques:
                            tqdm.write(f"            -> 🐛 Violation detail: {err_msg}")
                        error_msg = "SYSTEM ALERT: Your draft failed the automated self-check. You MUST fix the following issues and output a new <draft>:\n"
                        for idx, err in enumerate(critiques):
                            error_msg += f"{idx+1}. {err}\n"
                        messages_stage3.append({"role": "user", "content": error_msg})
                
                else:
                    tqdm.write("         ⚠️ No valid draft, reminding Agent...")
                    messages_stage3.append({"role": "user", "content": "SYSTEM ALERT: You must output your paragraph wrapped only in <draft>...</draft> tags."})
                    
            if para_draft:
                state["draft"] = para_draft 
            elif draft_text:
                residual_errors = fast_self_check(
                    draft_text,
                    current_point_plan,
                    previous_paragraphs_context,
                    section_data,
                    p_id,
                    global_valid_ids=GLOBAL_VALID_IDS
                )

                if residual_errors:
                    fatal_error_keywords = (
                        "LaTeX Syntax Error",
                        "LaTeX Compilation Error",
                        "XML Tag Error",
                        "Environment Balancing",
                        "Brace Balancing",
                        "Placeholder Error",
                    )
                    fatal_residual_errors = [
                        err for err in residual_errors
                        if any(keyword in err for keyword in fatal_error_keywords)
                    ]

                    if fatal_residual_errors:
                        tqdm.write(f"        🚨 Max loops reached, and the last draft still has fatal compile/structure errors. Blocking save for Para {p_id}.")
                        for err in fatal_residual_errors:
                            tqdm.write(f"            -> {err}")
                        return "Error: Failed to generate valid macro plan due to fatal fast self-check failures."

                    tqdm.write(f"        ⚠️ Max loops reached, but residual errors are non-fatal. Soft-saving the last draft for Para {p_id} to avoid missing sections.")
                    for err in residual_errors:
                        tqdm.write(f"            -> [NON-FATAL FALLBACK] {err}")
                    state["draft"] = draft_text
                else:
                    tqdm.write(f"        ⚠️ Max loops reached, but the last generated draft passed final fast check. Saving Para {p_id}.")
                    state["draft"] = draft_text
        
        # === Stage 4: Reviewer Evaluation & Routing ===
        # Transaction boundary: destructive replans can always return to
        # the latest complete section draft.
        review_snapshot = deepcopy(draft_states)
        last_valid_draft_states = deepcopy(draft_states)
        review_paragraphs = []
        for p_id, state in draft_states.items():
            parts = [
                f"[Para ID: {p_id}]",
                f"Draft:\n{state['draft']}",
                f"Point plan and source notes:\n{state['point_plan']}",
            ]
            if state.get("evidence_context"):
                parts.append(f"Original-text lookup:\n{state['evidence_context']}")
            review_paragraphs.append("\n".join(parts))

        review_draft = "\n\n".join(review_paragraphs)
        
        final_pure_draft = "\n\n".join([state["draft"] for p_id, state in draft_states.items()])
        
        print("\n   [Stage 4] Reviewer Evaluation...")
        
        prompt_review = build_scholar_prompt("REVIEWER_EVALUATION", title, desc_stage1, core_tasks_str, review_draft, props=props)   
        
        messages_review = [{"role": "system", "content": prompt_review}, {"role": "user", "content": "Evaluate the draft."}]
        
        review_data = None
        for attempt in range(3):
            review_out = call_llm(messages_review)
            
            clean_out = re.sub(r'<think>.*?</think>', '', review_out, flags=re.DOTALL).strip()
            if not clean_out: clean_out = review_out
            
            review_json_str = extract_tag(clean_out, "JSON_REVIEW_OUTPUT")
            
            if review_json_str:
                pure_json_str = clean_json_string(review_json_str)
                try:
                    review_data = json_repair.loads(pure_json_str)
                    
                    action_val = review_data.get("action", "PASS")
                    allowed_actions = {"PASS", "DIRECT_EDIT", "REPLAN_PARAGRAPH", "REPLAN_SECTION"}
                    if action_val not in allowed_actions:
                        raise ValueError(f"Unknown reviewer action: {action_val!r}")
                    
                    if action_val != "PASS":
                        has_critique = bool(review_data.get("critique", "").strip())
                        has_edits = bool(review_data.get("edits", []))
                        
                        if not has_critique and not has_edits:
                            raise ValueError("Missing 'critique' or 'edits' field. You MUST provide detailed reasoning when choosing an action other than PASS.")
                        if not str(review_data.get("reason_code", "")).strip():
                            raise ValueError("Every non-PASS action MUST include a reason_code.")
                        if action_val == "REPLAN_PARAGRAPH":
                            proposed_target = str(review_data.get("target_para_id", ""))
                            if proposed_target not in draft_states:
                                raise ValueError(f"REPLAN_PARAGRAPH target_para_id {proposed_target!r} does not exist.")
                        if action_val == "REPLAN_SECTION":
                            proposed_affected = [str(x) for x in review_data.get("affected_para_ids", [])]
                            if not proposed_affected:
                                raise ValueError("REPLAN_SECTION MUST include affected_para_ids.")
                            invalid_affected = [x for x in proposed_affected if x not in draft_states]
                            if invalid_affected:
                                raise ValueError(f"REPLAN_SECTION affected_para_ids do not exist: {invalid_affected}")
                        if has_edits:
                            for edit in review_data["edits"]:
                                edit_target = str(edit.get("target_para_id", ""))
                                if not edit_target or not edit.get("critique"):
                                    raise ValueError("Each item in the 'edits' array MUST have a 'target_para_id' and a 'critique'.")
                                if edit_target not in draft_states:
                                    raise ValueError(f"DIRECT_EDIT target_para_id {edit_target!r} does not exist.")
                    
                    break
                    
                except Exception as e:
                    review_data = None
                    tqdm.write(f"   ⚠️ Reviewer Validation Error on attempt {attempt+1}: {e}")
                    messages_review.append({"role": "assistant", "content": review_out})
                    messages_review.append({"role": "user", "content": f"JSON/Format Error: {str(e)}. Please output valid JSON inside <JSON_REVIEW_OUTPUT> tags and ensure ALL required fields are present."})
            else:
                tqdm.write(f"   ⚠️ Reviewer format error (No <JSON_REVIEW_OUTPUT> tag) on attempt {attempt+1}.")
                messages_review.append({"role": "assistant", "content": review_out})
                messages_review.append({"role": "user", "content": "You must output your evaluation wrapped EXACTLY in <JSON_REVIEW_OUTPUT> tags containing valid JSON."})
                
        if not review_data:
            tqdm.write("   ⚠️ Reviewer failed after 3 attempts. Forcing PASS.")
            return final_pure_draft

        action = review_data.get("action", "PASS")
        target_id = str(review_data.get("target_para_id", ""))
        critique = review_data.get("critique", "")

        if action != "PASS":
            if isinstance(critique, str) and critique.strip():
                last_reviewer_critique = critique.strip()
            elif review_data.get("edits"):
                last_reviewer_critique = " | ".join([
                    f"Para {str(edit.get('target_para_id', '')).strip()}: {str(edit.get('critique', '')).strip()}"
                    for edit in review_data.get("edits", [])
                    if str(edit.get("critique", "")).strip()
                ]) or "N/A: Reviewer returned non-PASS without critique text."
            else:
                last_reviewer_critique = "N/A: Reviewer returned non-PASS without critique text."
        
        if action != "PASS" and not str(critique).strip():
            critique = last_reviewer_critique

        original_action = action
        reason_code = str(review_data.get("reason_code", "UNSPECIFIED")).strip() or "UNSPECIFIED"
        affected_para_ids = [str(x) for x in review_data.get("affected_para_ids", [])]
        edits_for_routing = review_data.get("edits", []) or []
        if action == "DIRECT_EDIT" and not edits_for_routing and target_id and critique:
            edits_for_routing = [{"target_para_id": target_id, "critique": critique}]

        if action == "DIRECT_EDIT":
            over_limit_targets = []
            for edit in edits_for_routing:
                edit_target = str(edit.get("target_para_id", ""))
                if edit_target in draft_states:
                    direct_edit_attempts[edit_target] = direct_edit_attempts.get(edit_target, 0) + 1
                    if direct_edit_attempts[edit_target] > GLOBAL_REVIEW_MAX_DIRECT_EDITS_PER_PARAGRAPH:
                        over_limit_targets.append(edit_target)

            section_reason_codes = {
                "SECTION_ORTHOGONALITY",
                "SECTION_TAXONOMY_FAILURE",
                "MACRO_PLAN_FAILURE",
                "MULTI_PARAGRAPH_STRUCTURE",
            }
            if reason_code in section_reason_codes or len(over_limit_targets) >= 2:
                action = "REPLAN_SECTION"
                affected_para_ids = over_limit_targets or [
                    str(edit.get("target_para_id", "")) for edit in edits_for_routing
                ]
                critique = critique or "Automatic escalation: multiple paragraph roles require structural replanning."
            elif len(over_limit_targets) == 1:
                action = "REPLAN_PARAGRAPH"
                target_id = over_limit_targets[0]
                critique = critique or "Automatic escalation: repeated direct edits did not resolve this paragraph."

        log_review_event({
            "section_id": section_id,
            "section_title": title,
            "review_loop": macro_loop,
            "original_action": original_action,
            "executed_action": action,
            "reason_code": reason_code,
            "target_para_id": target_id,
            "affected_para_ids": affected_para_ids,
            "critique": last_reviewer_critique,
        })
        
        if action == "PASS":
            tqdm.write("   🎉🎉🎉 Section PASSED by Reviewer! 🎉🎉🎉")
            return final_pure_draft
            
        elif action == "REPLAN_PARAGRAPH" and target_id in draft_states:
            tqdm.write(f"   🔄 REPLAN PARAGRAPH: Plan and Draft for Para {target_id} needs rewrite.")
            tqdm.write(f"   -> Critique: {critique}") 
            
            paragraph_replan_counts[target_id] = paragraph_replan_counts.get(target_id, 0) + 1
            if paragraph_replan_counts[target_id] > GLOBAL_REVIEW_MAX_PARAGRAPH_REPLANS:
                tqdm.write("   ⚠️ Paragraph replan budget exhausted. Restoring the last valid section draft.")
                draft_states = deepcopy(review_snapshot)
                return "\n\n".join(state["draft"] for state in draft_states.values())
            if macro_loop >= GLOBAL_REVIEW_MAX_LOOPS:
                tqdm.write("   ⚠️ No review budget remains for paragraph replanning. Restoring the last valid draft.")
                draft_states = deepcopy(review_snapshot)
                return "\n\n".join(state["draft"] for state in draft_states.values())
                
            direct_edit_attempts[target_id] = 0
            direct_edit_failures[target_id] = 0
            draft_states[target_id]["point_plan"] = ""
            draft_states[target_id]["evidence_context"] = ""
            draft_states[target_id]["draft"] = ""
            draft_states[target_id]["replan_critique"] = critique
            continue 
            
        elif action == "REPLAN_SECTION":
            tqdm.write("   🚨 REPLAN_SECTION: Resetting entire section.")
            tqdm.write(f"   -> Critique: {critique}") 
            
            section_replan_count += 1
            if section_replan_count > GLOBAL_REVIEW_MAX_SECTION_REPLANS:
                tqdm.write("   ⚠️ Section replan budget exhausted. Restoring the last valid section draft.")
                draft_states = deepcopy(review_snapshot)
                return "\n\n".join(state["draft"] for state in draft_states.values())
            if macro_loop >= GLOBAL_REVIEW_MAX_LOOPS:
                tqdm.write("   ⚠️ No review budget remains for section replanning. Restoring the last valid draft.")
                draft_states = deepcopy(review_snapshot)
                return "\n\n".join(state["draft"] for state in draft_states.values())
                
            direct_edit_attempts.clear()
            direct_edit_failures.clear()
            paragraph_replan_counts.clear()
            messages_stage1.append({
                "role": "user",
                "content": f"SYSTEM ALERT: The Reviewer REJECTED your entire macro plan with the following critique:\n{critique}\n\nYou MUST completely restructure your <para_plan> to address these fatal issues."
            })
            para_plan = None
            continue
        
        elif action == "DIRECT_EDIT":
            edits = review_data.get("edits", [])
            if not edits and target_id and critique:
                edits = [{"target_para_id": target_id, "critique": critique}]
                
            if not edits:
                tqdm.write("   ⚠️ [WARNING] DIRECT_EDIT triggered but no 'edits' provided. Forcing PASS.")
                return final_pure_draft

            tqdm.write(f"   ✍️ BATCH DIRECT EDIT: Processing {len(edits)} paragraph(s)...")
            escalated_replan_target = None
            
            for edit_task in edits:
                current_target = str(edit_task.get("target_para_id", ""))
                current_critique = edit_task.get("critique", "")
                
                if current_target not in draft_states:
                    tqdm.write(f"   ⚠️ [WARNING] Skipping edit: target_para_id '{current_target}' not found.")
                    continue
                    
                tqdm.write(f"      -> Revising Para {current_target}: {current_critique[:500]}...")
                original_draft = draft_states[current_target]["draft"]
                
                target_previous_context = ""
                for p_id, state in draft_states.items():
                    try:
                        if int(p_id) < int(current_target):
                            target_previous_context += f"\n\n{state['draft']}"
                    except ValueError:
                        pass
                target_previous_context = target_previous_context.strip()
                
                edit_context = (
                    f"### Previously Generated Paragraphs (READ ONLY)\n"
                    f"{target_previous_context if target_previous_context else '(None. This is the first paragraph.)'}\n\n"
                    f"### Target Paragraph ID\n{current_target}\n\n"
                    f"### Reviewer Critique\n{current_critique}\n\n"
                    f"### Original Draft\n{original_draft}"
                )
                
                prompt_edit = build_scholar_prompt("MICRO_REVISION", title, desc_stage3, core_tasks_str, "", extra_info=edit_context, props=props)
                messages_edit = [{"role": "system", "content": prompt_edit}, {"role": "user", "content": "Fix the paragraph.SYSTEM ALERT: You must output <draft>."}]
                
                revised_draft = None
                for attempt in range(3):
                    edit_out = call_llm(messages_edit)
                    revised_draft = extract_tag(edit_out, "draft")
                    
                    if not revised_draft:
                        cleaned_out = edit_out.strip()
                        cleaned_out = re.sub(r'^```[a-zA-Z]*\n', '', cleaned_out)
                        cleaned_out = re.sub(r'\n```$', '', cleaned_out).strip()
                        if cleaned_out:
                            revised_draft = cleaned_out
                    
                    if revised_draft:
                        break
                
                candidate_revised_draft = revised_draft if revised_draft else edit_out
                candidate_revised_draft = fix_unicode_math_in_draft(candidate_revised_draft)

                edit_errors = fast_self_check(
                    candidate_revised_draft,
                    draft_states[current_target].get("point_plan", ""),
                    target_previous_context,
                    section_data,
                    current_target,
                    global_valid_ids=GLOBAL_VALID_IDS,
                    check_phase="MICRO_REVISION"
                )

                if edit_errors:
                    tqdm.write(f"   🚨 DIRECT_EDIT rejected by fast_self_check for Para {current_target}. Keeping original draft.")
                    for err in edit_errors:
                        tqdm.write(f"      -> {err}")
                    direct_edit_failures[current_target] = direct_edit_failures.get(current_target, 0) + 1
                    if (
                        GLOBAL_REVIEW_ESCALATE_ON_FAST_CHECK_REJECTION
                        and direct_edit_failures[current_target] >= GLOBAL_REVIEW_MAX_DIRECT_EDITS_PER_PARAGRAPH
                        and paragraph_replan_counts.get(current_target, 0) < GLOBAL_REVIEW_MAX_PARAGRAPH_REPLANS
                        and macro_loop < GLOBAL_REVIEW_MAX_LOOPS
                    ):
                        escalated_replan_target = current_target
                        break
                    continue

                draft_states[current_target]["draft"] = candidate_revised_draft
                direct_edit_failures[current_target] = 0

            if escalated_replan_target:
                current_count = paragraph_replan_counts.get(escalated_replan_target, 0) + 1
                paragraph_replan_counts[escalated_replan_target] = current_count
                tqdm.write(f"   🔄 Escalating repeated failed edits to REPLAN_PARAGRAPH for Para {escalated_replan_target}.")
                direct_edit_attempts[escalated_replan_target] = 0
                direct_edit_failures[escalated_replan_target] = 0
                draft_states[escalated_replan_target]["point_plan"] = ""
                draft_states[escalated_replan_target]["evidence_context"] = ""
                draft_states[escalated_replan_target]["draft"] = ""
                draft_states[escalated_replan_target]["replan_critique"] = (
                    "Repeated micro-revisions failed fast self-check; rebuild the paragraph plan and draft."
                )
                log_review_event({
                    "section_id": section_id,
                    "section_title": title,
                    "review_loop": macro_loop,
                    "original_action": "DIRECT_EDIT",
                    "executed_action": "REPLAN_PARAGRAPH",
                    "reason_code": "REPEATED_FAST_CHECK_REJECTION",
                    "target_para_id": escalated_replan_target,
                    "affected_para_ids": [escalated_replan_target],
                    "critique": draft_states[escalated_replan_target]["replan_critique"],
                })
            else:
                last_valid_draft_states = deepcopy(draft_states)
            
            continue
        else:
            tqdm.write(f"   ⚠️ [WARNING] Invalid action '{action}' or target_id '{target_id}' not found in draft_states. Forcing PASS.")
            return final_pure_draft

    tqdm.write(
        "\n   ⚠️ [WARNING] Maximum review loops reached.\n"
        f"      -> section_id: {section_id}\n"
        f"      -> expected_save_path: {expected_output_path}\n"
        f"      -> last_reviewer_critique: {last_reviewer_critique}"
    )
    rollback_states = last_valid_draft_states or draft_states
    return "\n\n".join([state["draft"] for p_id, state in rollback_states.items()])


def flatten_survey_tree(node, task_list=None):
    """Flatten all titled nodes from the survey JSON tree into a task list."""
    if task_list is None:
        task_list = []
        
    if "title" in node and node["title"]:
        task_list.append(node)
        
    if "chapters" in node and isinstance(node["chapters"], list):
        for chapter in node["chapters"]:
            flatten_survey_tree(chapter, task_list)
            
    if "sub_sections" in node and isinstance(node["sub_sections"], list):
        for sub in node["sub_sections"]:
            flatten_survey_tree(sub, task_list)
            
    return task_list

def normalize_outline_context_line_heading(line: str) -> str:
    """
    Normalize one outline-context line for exact special-heading checks.

    Examples:
    - "    + 3.1.6 Discussion (ID: sec_3_1_6)" -> "discussion"
    - "    + 3.1.5 Distribution Discussion (ID: sec_3_1_5)" -> "distribution discussion"
    """
    line = str(line or "").strip()
    line = re.sub(r"\(ID:\s*sec_[^)]+\).*$", "", line).strip()
    line = re.sub(r"^\s*[-*+]\s+", "", line).strip()
    return normalize_section_heading(line)


def extract_sibling_context(global_context, current_sec_id):
    """
    Extract sibling titles and Focus text under the same parent as current_sec_id.
    """
    if not current_sec_id or '_' not in current_sec_id:
        return ""
        
    parts = current_sec_id.split('_')
    parent_prefix = "_".join(parts[:-1]) + "_"
    current_depth = current_sec_id.count('_')
    
    siblings = []
    lines = global_context.split('\n')
    
    current_sibling_title = None
    current_sibling_focus = []
    is_capturing_focus = False
    
    for line in lines:
        if "(ID:" in line and parent_prefix in line:
            id_match = re.search(r'\(ID:\s*(sec_[^)]+)\)', line)
            if id_match:
                line_sec_id = id_match.group(1).strip().lower()
                
                if line_sec_id.startswith(parent_prefix) and line_sec_id.count('_') == current_depth:
                    if current_sibling_title and current_sibling_focus:
                        siblings.append(f"{current_sibling_title}\n  {' '.join(current_sibling_focus)}")
                        current_sibling_title = None
                        current_sibling_focus = []
                    
                    line_heading = normalize_outline_context_line_heading(line)
                    if (
                        line_sec_id == current_sec_id
                        or line_heading in {
                            "discussion",
                            "discussions",
                            "conclusion",
                            "conclusions",
                            "reference",
                            "references",
                        }
                    ):
                        is_capturing_focus = False
                        continue
                    
                    current_sibling_title = line.strip()
                    current_sibling_focus = []
                    is_capturing_focus = False
                    continue
            
        if current_sibling_title and "[Focus]:" in line:
            is_capturing_focus = True
            current_sibling_focus.append(line.strip())
            continue
            
        if is_capturing_focus:
            if "(ID:" in line or not line.strip() or line.strip().startswith("- ") or line.strip().startswith("* ") or line.strip().startswith("+ "):
                is_capturing_focus = False
            else:
                current_sibling_focus.append(line.strip())

    if current_sibling_title and current_sibling_focus:
        siblings.append(f"{current_sibling_title}\n  {' '.join(current_sibling_focus)}")

    return "\n".join(siblings)

def process_single_node(node, output_dir, ref_global_context, clean_global_context="", skeleton_global_context="", evidence_search_mode="off", length_profile="long"):
    try:
        if "title" not in node or not node["title"]:
            return False, "[Skipped] Node has no title."

        node['_evidence_search_mode'] = evidence_search_mode
        node['_length_profile'] = length_profile

        props = get_node_properties(node)
        base_desc = node.get('description', '')
        
        if props["is_leaf_node"] and not props.get("is_reflective", False):
            node['sibling_context'] = extract_sibling_context(clean_global_context, props["sec_id"])
        else:
            node['sibling_context'] = ""
        

        if props["is_abstract"]:
            return True, "[Skipped] Abstract is handled globally."

        elif props["is_intro_main"]:
            print("\n[Split Mechanism] Introduction detected. Splitting into Part 1 and Part 2.")
            
            node_p1 = dict(node)
            node_p1['title'] = "1. Introduction (Part 1: Context)"
            base_desc_p1 = node_p1.get('description', '')
            
            node_p1['desc_stage1'] = f"{base_desc_p1}\n\n[GLOBAL SURVEY CONTEXT for Taxonomy & Motivation]:\n{ref_global_context}"
            node_p1['desc_stage2'] = f"{base_desc_p1}\n\n[GLOBAL SURVEY CONTEXT for Taxonomy & Citation]:\n{ref_global_context}"
            node_p1['desc_stage3'] = base_desc_p1  
            draft1 = run_scholar_pipeline(node_p1, output_dir)
            
            node_p2 = dict(node)
            node_p2['title'] = "1. Introduction (Part 2: Structure)"
            node_p2['assigned_paper_ids'] = []  
            base_desc_p2 = "Use this GLOBAL SURVEY CONTEXT to deduce Contributions, Scope, and Survey Pipeline roadmap:"
            node_p2['desc_stage1'] = f"{base_desc_p2}\n{ref_global_context}"
            node_p2['desc_stage2'] = f"{base_desc_p2}\n{clean_global_context}"
            node_p2['desc_stage3'] = f"Use this SKELETON SURVEY CONTEXT strictly for ID cross-referencing:\n{skeleton_global_context}"
            draft2 = run_scholar_pipeline(node_p2, output_dir)
            
            draft = "% Error: Macro Plan failure in Introduction." if (draft1.startswith("% Error") or draft2.startswith("% Error")) else f"{draft1}\n\n{draft2}"

        elif props["is_problem_def"]:
            print("\n[Math Hub] Problem Definition detected. Injecting segregated contexts.")
            node_math = dict(node)
            node_math['desc_stage1'] = f"{base_desc}\n\n[GLOBAL SURVEY CONTEXT for Anticipating Variations]:\n{ref_global_context}"
            node_math['desc_stage2'] = f"{base_desc}\n\n[GLOBAL SURVEY CONTEXT for Taxonomy and Citation Mapping]:\n{ref_global_context}"
            node_math['desc_stage3'] = base_desc
            draft = run_scholar_pipeline(node_math, output_dir)

        elif props["needs_global_context"]:
            print(f"\n[Deep Inference] {node['title']} detected. Injecting segregated contexts.")
            node_chal = dict(node)
            node_chal['desc_stage1'] = f"{base_desc}\n\n[GLOBAL SURVEY CONTEXT for Deep Inference & Citation]:\n{ref_global_context}"
            node_chal['desc_stage2'] = f"{base_desc}\n\n[GLOBAL SURVEY CONTEXT for Taxonomy]:\n{clean_global_context}"
            node_chal['desc_stage3'] = base_desc
            draft = run_scholar_pipeline(node_chal, output_dir)

        elif props["is_local_discussion"]:
            print(f"\n[Short-term Memory] {node['title']} detected. Injecting LOCAL PARADIGM CONTEXT.")
            node_disc = dict(node)
            local_memory = extract_local_context(ref_global_context, node['title'])
            local_desc = f"{base_desc}\n\n[LOCAL PARADIGM CONTEXT for Synthesis & Citation]:\n{local_memory}"
            node_disc['desc_stage1'] = local_desc
            node_disc['desc_stage2'] = local_desc
            node_disc['desc_stage3'] = local_desc
            draft = run_scholar_pipeline(node_disc, output_dir)

        else:
            draft = run_scholar_pipeline(node, output_dir)
        
        sec_id = str(node.get('section_id', 'unknown_sec')).strip()
        clean_title = re.sub(r'^[\d\.]+\s*', '', node['title'])
        latex_title = escape_latex_section_title(clean_title)

        if not os.path.exists(output_dir): 
            os.makedirs(output_dir, exist_ok=True)
            
        output_path = os.path.join(output_dir, f"{sec_id}.tex")
        
        if node.get('level') == 1:
            latex_header = f"\\section{{{latex_title}}}\\label{{{sec_id}}}\n"
        elif node.get('level') == 2:
            latex_header = f"\\subsection{{{latex_title}}}\\label{{{sec_id}}}\n"
        else:
            latex_header = f"\\subsubsection{{{latex_title}}}\\label{{{sec_id}}}\n"
            
        if draft and not draft.startswith("Error: Failed to generate valid macro plan"):
            # Save-time deterministic repairs.
            # 1) Remove duplicated Introduction Part 2 mini-headings.
            # 2) Fix naked '&' in normal prose while preserving math/alignment environments.
            draft = repair_repeated_intro_mini_heading(draft)
            draft = repair_unescaped_ampersands_outside_math(draft)

            final_language_errors = final_language_purity_check(draft, node=node, p_id=sec_id)
            if final_language_errors:
                return False, (
                    f"[Blocked] Final language purity check failed for section '{node['title']}'. "
                    f"Errors: {final_language_errors}"
                )

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(latex_header + draft)
            return True, f"[Success] Saved to: {output_path}"
        else:
            return False, f"[Skipped] Section '{node['title']}' was not saved due to Macro Plan failure."
            
    except Exception as e:
        return False, f"[Crash] Exception in '{node.get('title', 'Unknown')}': {str(e)}"

if __name__ == "__main__":
 
    os.makedirs(GLOBAL_OUTPUT_DIR, exist_ok=True)
    log_filename = f"terminal_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    log_filepath = os.path.join(GLOBAL_OUTPUT_DIR, log_filename)
    
    sys.stdout = DualLogger(log_filepath, sys.stdout)
    sys.stderr = DualLogger(log_filepath, sys.stderr)
    
    print(f"📝 [System] Terminal output is now being mirrored to: {log_filepath}\n")

    parser = argparse.ArgumentParser(description="Multi-Agent Survey Generation Pipeline")
    parser.add_argument("--config", type=str, 
                        default=GLOBAL_INPUT_CONFIG_PATH, 
                        help="Path to the JSON outline config file")
    parser.add_argument("--output_dir", type=str, 
                    default=GLOBAL_OUTPUT_DIR, 
                    help="Directory to save the generated LaTeX drafts")
    parser.add_argument("--target", type=str, default="all", 
                        help="Target section(s) to generate, comma-separated (e.g., '0' for Abstract, '1,2.1' for Intro and 2.1, 'all' for everything)")
    parser.add_argument(
        "--workers",
        type=int,
        default=GLOBAL_MAIN_WRITING_WORKERS,
        help="Max number of concurrent workers. Default reads config.GLOBAL_MAIN_WRITING_WORKERS",
    )
    parser.add_argument("--evidence_search", type=str, default=GLOBAL_EVIDENCE_SEARCH_MODE, choices=["off", "on"],
                    help="Enable very limited Stage 2.5 original-text search only when indispensable details are missing from Metadata.")
    parser.add_argument("--length_profile", type=str, default=GLOBAL_SURVEY_LENGTH_PROFILE, choices=["long", "medium", "short"],
                    help="Control survey drafting density: long keeps current behavior, medium compresses paragraph expansion, short produces digest-style concise writing.")
    args = parser.parse_args()

    print(f"🔎 [Evidence Search] mode={args.evidence_search}, max_per_section={MAX_EVIDENCE_SEARCH_PER_SECTION}, max_per_paragraph={MAX_EVIDENCE_SEARCH_PER_PARAGRAPH}")
    print(f"📏 [Length Profile] mode={args.length_profile}")
    target_list = [t.strip() for t in args.target.split(',')]


    with open(args.config, 'r', encoding='utf-8') as f:
        survey_data = json.load(f)
    
    survey_title, clean_unified_tree = extract_abstract_context(survey_data, include_refs=False)
    clean_global_context = f"### Unified Survey Structure & Thematic Context\n{clean_unified_tree}"
    
    _, ref_unified_tree = extract_abstract_context(survey_data, include_refs=True)
    ref_global_context = f"### Unified Survey Structure & Thematic Context\n{ref_unified_tree}"

    _, skeleton_unified_tree = extract_abstract_context(survey_data, include_refs=False, skeleton_only=True)
    skeleton_global_context = f"### Unified Survey Structure (Skeleton Mode)\n{skeleton_unified_tree}"
    
    if "all" in target_list or "0" in target_list:
        print("\n🧠 [Global] Generating Abstract and Keywords (Target 0/all)...")
        abstract_prompt = build_scholar_prompt(
            phase="ABSTRACT_GENERATION", 
            section_title=survey_title, 
            description="", core_tasks_str="", metadata_context="", 
            extra_info=clean_global_context,
            props={"is_abstract": True}
        )
        messages_prompt = [{"role": "system", "content": abstract_prompt}, {"role": "user", "content": "Generate the <abstract> and <keywords> now."}]
        format_messages = list(messages_prompt)
        abs_text, kw_text = None, None

        for attempt in range(3):
            out_text = call_llm(format_messages)
            abs_text = extract_tag(out_text, "abstract")
            kw_text = extract_tag(out_text, "keywords")

            if abs_text and kw_text:
                break

            missing_tags = []
            if not abs_text:
                missing_tags.append("<abstract>...</abstract>")
            if not kw_text:
                missing_tags.append("<keywords>...</keywords>")

            print(
                f"⚠️ Abstract/Keywords format error "
                f"(Attempt {attempt + 1}/3). Missing: {', '.join(missing_tags)}"
            )

            format_messages.append({"role": "assistant", "content": out_text})
            format_messages.append({
                "role": "user",
                "content": (
                    "SYSTEM ALERT: Your previous response violated the required XML format. "
                    f"Missing required tag(s): {', '.join(missing_tags)}.\n\n"
                    "You MUST regenerate the COMPLETE output using EXACTLY this format, with no Markdown fences and no text outside the tags:\n"
                    "<abstract>\n"
                    "Your 150-250 word abstract here.\n"
                    "</abstract>\n"
                    "<keywords>\n"
                    "Keyword 1, Keyword 2, Keyword 3\n"
                    "</keywords>\n\n"
                    "The <keywords> block MUST contain exactly 3-5 concise, field-specific academic keywords. "
                    "Do NOT omit either XML tag."
                )
            })

        if not abs_text or not kw_text:
            raise RuntimeError(
                "Failed to generate valid <abstract> and <keywords> blocks after 3 attempts."
            )
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "0_Abstract.tex"), "w", encoding="utf-8") as f:
            f.write(abs_text)
        with open(os.path.join(args.output_dir, "0_Keywords.tex"), "w", encoding="utf-8") as f:
            f.write(kw_text)
        print("💾 [Success] Abstract and Keywords saved.")
    else:
        print(f"\n⏭️ [Global] Target is '{args.target}'. Skipping Abstract and Keywords generation.")
        
    raw_tasks = []
    if isinstance(survey_data, dict): 
        raw_tasks = flatten_survey_tree(survey_data)
    elif isinstance(survey_data, list): 
        for item in survey_data: 
            raw_tasks.extend(flatten_survey_tree(item))

    for node in raw_tasks:
        for pid in node.get("assigned_paper_ids", []):
            pid = str(pid).strip()
            GLOBAL_VALID_IDS.add(pid)
            GLOBAL_VALID_IDS.add(canonicalize_paper_id(pid))
    print(f"📚 [Citation WhiteList] Loaded {len(GLOBAL_VALID_IDS)} valid paper IDs from outline.")
            
    all_tasks = []
    for node in raw_tasks:
        title = node.get("title", "")
        if "all" in target_list:
            all_tasks.append(node)
        else:
            match = re.match(r'^([\d\.]+)', title)
            if match:
                sec_num = match.group(1).rstrip('.')
                for t in target_list:
                    if t == "0": 
                        continue
                    if sec_num == t or sec_num.startswith(t + "."):
                        all_tasks.append(node)
                        break
            
    total_tasks = len(all_tasks)
    
    if total_tasks == 0:
        print(f"\n✅ [FINISHED] No chapter tasks to process for target '{args.target}'. Pipeline stopped.")
    else:
        print(f"\n🚀 [INIT] Found {total_tasks} section(s) to process for target '{args.target}'.")
        
        print(f"⚡ [PARALLEL] Starting ThreadPool with {args.workers} workers...\n")

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_to_node = {
                executor.submit(
                    process_single_node,
                    node,
                    args.output_dir,
                    ref_global_context,
                    clean_global_context,
                    skeleton_global_context,
                    args.evidence_search,
                    args.length_profile
                ): node
                for node in all_tasks
            }
            with tqdm(total=total_tasks, desc="Survey Generation", unit="sec") as pbar:
                for future in as_completed(future_to_node):
                    node = future_to_node[future]
                    success, msg = future.result()
                    tqdm.write(msg)
                    pbar.update(1)
                    
        print("\n🎉 [FINISHED] Target sections processed successfully!")
        print(f"\n🔎 [Evidence Request Summary] Total executed evidence_request calls: {EVIDENCE_REQUEST_TOTAL}")
