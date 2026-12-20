"""Judge citation quality and aggregate the four BSC dimensions."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .bsc_evidence import (
    BSCError,
    as_list,
    build_topic_jsonl,
    citation_group_paper_ids,
    jsonl_path_for,
    md_path_for,
    ref_path_for,
    topic_ids_for_all,
)
from .config import api_result_dir_name, atomic_write, check_output, save_result
from .judge import extract_first_json_object, request_judgment

DIMENSIONS = [
    "Claim-Level Citation Support",
    "Reference Faithfulness and Attribution Accuracy",
    "Multi-Reference Synthesis Coverage and Quality",
    "Citation Distribution Balance and Non-Redundancy",
]

BSC_JUDGE_PROMPT = """Judge the citation quality of this survey from the supplied JSONL. Use the marked citation, its sentence and context, the cited papers' cards and original passages, and the full-body citation distribution. Evaluate the evidence for this manuscript independently of its source or expected rank.

1. Support. Identify what the survey asks the reader to believe. Credit both direct findings and defensible survey-level inferences: sources may jointly motivate a comparison, explanation, limitation or hypothesis without stating it verbatim. Ask whether the premises fit, the inferential step is reasonable and the certainty and scope match the evidence. A well-bounded synthesis can earn full credit. Distinguish a plausible implication from a measured effect. A changed comparator, an untested setting presented as demonstrated, or a causal claim supported only by an association is a substantive weakness. For example, two papers measuring accuracy and cost can support a proposed accuracy–cost trade-off; claiming they measured its size on a new dataset requires evidence for that dataset.

2. Faithfulness. Check what is actually attributed to each identifiable paper: method, population, setting, result, comparator and caveats. Joint evidence can have complementary roles; assign roles only when the wording identifies them. Give full credit for accurate assignments even when the author's larger conclusion is debatable. Use not_asserted when no distinct role is claimed. Penalize an incorrect paper-level attribution separately only if the text makes one. If the extracted manuscript prose and its number, sign or unit conflict, prefer a verified manuscript-PDF transcription when supplied; otherwise mark that detail indeterminate until checked. For disputed specifics inspect the cited original passage in context; missing passages or title overlap cannot establish an error.

For support and faithfulness, rate single and group citations separately. Judge assessable examples spanning substantive sections and different claims. 5: accurate and well bounded across the evidence examined; any imprecision is immaterial to interpretation. 4: generally reliable, with an identifiable, localized consequential qualification. 3: substantively mixed, or insufficient assessable evidence for a judgment (state which). 2: material mismatches repeatedly distort central conclusions. 1: pervasive or dominant misleading claims. A qualification is consequential if correcting it changes what a reader would believe about the result or its applicability. Use a best-fit anchor, weighing importance and recurrence; an isolated example need not characterize a whole stratum. Unrelated missing metadata does not lower a well-evidenced rating. A top score needs positive checks of the material assignments actually made; an unassigned role or an unresolvable citation supplies no positive evidence. Report limitations in the assessable sample without treating missing source material as an error. With too little positive evidence for confidence, use neutral 3. The program weights stratum scores.

3. Multi-reference synthesis. Read citation-bearing passages in context, including comparisons across adjacent singly cited sentences. Inspect comparison_passages when supplied: both comparative prose and cited body-table rows are eligible. Across prose or aligned table rows, identify the actual sources, the shared question, and the difference or boundary supported by the evidence. Credit an informative taxonomy, a comparison of methods, or a reconciliation of findings when a reader can trace that relationship to the studies. Apply the same test to adjacent sentences and tables. A label, checkmark, or contrast word alone establishes no relationship; when extracted cells or labels are unclear, use only legible comparisons. A table or a list of papers alone earns no credit; apply the same standard to prose. Treat missing or clipped passages as coverage limitations. Table context informs synthesis only; its rows do not add independent semantic observations. Look for a relationship that helps the reader understand why findings differ, when an approach applies, or how two pieces of evidence explain a common issue. Naming several methods, organizing them under a heading, or citing a large group alone shows little synthesis. Rate 5 when distinct substantive sections repeatedly deliver such informative, appropriately qualified relationships; give examples from at least two threads. Rate 4 when this strength coexists with an identifiable thread of loose grouping. Rate 3 for a substantive mixture of comparisons and listing, or indeterminate evidence; 2 for predominantly loose lists despite comparison opportunities; 1 when meaningful synthesis is effectively absent. Use the same test for a short and a long manuscript. Consider both recurring successes and weaknesses in the range of available excerpts.

4. Citation distribution and reuse. Give one holistic integer rating (1–5) for how well the survey organizes relevant sources across its scope and how purposefully it returns to them.

Organized breadth is a positive achievement. Use the number of distinct references cited in body prose, total mentions, top-five share, section counts and thread_examples. Locate at least two substantive threads when available. Show which bodies of evidence each thread needs and how sources are distributed or connected. Among otherwise comparable cases, favor the stronger rating when the text demonstrably integrates a larger, more varied body of relevant work while keeping reuse purposeful. This can justify 5 despite isolated echoes. Raw volume, low concentration or lists of names do not establish organized breadth. Judge a narrowly scoped survey against the coverage its question reasonably requires; it can earn 5.

Reuse: classify every sampled later mention in balance_audit.draw against all supplied earlier mentions of that numbered reference. For each id return added, repeated or indeterminate with a short concrete basis. A new finding, boundary, comparison, application, or joint inference can be added. A grouped citation can support a coherent synthesis collectively, including several related phenomena. When the surrounding text establishes the focal work's relevance to a new joint point, count that use as added even if the individual clauses are not assigned paper by paper. When that connection cannot be established from context, mark the individual draw indeterminate; this alone does not count as repetition or reduce the rating. Repeated requires affirmative evidence that substantially the same point is made again without a new purpose. An unproductive list can matter if the text shows a concrete coverage or organizational weakness. Assess factual correctness and paper-level attribution under their respective dimensions. Report reuse counts and judge in light of the sampled fraction; there is no fixed numerical threshold.

5: differentiated, relevant coverage across the substantive scope, with purposeful reuse or appropriate one-time use. Weigh the best evidence of organization and the strongest counterexample. 4: generally well organized, but a specific avoidable omission, concentration or repetition costs the reader something locally. 3: recurring problems materially weaken one substantive thread, or there is too little evidence overall to judge. 2: substantial imbalance or duplication across multiple threads. 1: pervasive imbalance or duplication. Explain the score with examples from the survey.

Use integer scores 1–5. Do not target frequencies. For each applicable dimension, justify the chosen anchor concisely with claim IDs, source IDs or global fields/context pairs. For each available stratum retain at least two distinct representative claim audits (all if fewer), checking across the sample for counterexamples. Split materially different propositions; use source-specific grounds for the support and individual attribution verdicts. Use insufficient for missing evidence. Omit zero-population strata; give a populated but unsampled stratum neutral 3 for both scores. Output only this JSON shape; replace placeholders with actual values:
{"strata":{"single":{"support":<integer>,"faithfulness":<integer>,"rationale":"..."},"group":{"support":<integer>,"faithfulness":<integer>,"rationale":"..."}},"synthesis":{"score":<integer>,"rationale":"..."},"balance":{"score":<integer>,"rationale":"...","reuse_judgments":[{"id":"...","verdict":"added|repeated|indeterminate","basis":"..."}]},"audits":[{"claim_id":"...","facts":[{"claim":"one checkable proposition","support":"supported|partial|contradicted|insufficient","basis":"...","attributions":[{"paper_id":"...","detail":"assignment or no specific assignment","verdict":"supported|partial|contradicted|insufficient|not_asserted","basis":"..."}]}]}]}
JSONL input:
"""


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def append_log(log_path: Path, lines: Sequence[str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write("\n" + "=" * 80 + "\n")
        for line in lines:
            f.write(str(line).rstrip() + "\n")


def build_bsc_prompt(jsonl_text: str) -> str:
    first, separator, remaining = jsonl_text.partition("\n")
    meta = json.loads(first)
    if "method" in meta:
        meta["method"] = "anonymous"
        first = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
    return BSC_JUDGE_PROMPT + "\n" + first + separator + remaining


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
                return None, f"JSON parse failed: {exc1}; extracted object parse failed: {exc2}"
        return None, f"JSON parse failed: {exc1}"


def validate_scores(parsed: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    warnings: List[str] = []
    if "scores" not in parsed and isinstance(parsed.get("BSC"), dict):
        parsed["scores"] = {}
        for dim in DIMENSIONS:
            item = parsed["BSC"].get(dim, {})
            if not item and dim == "Citation Distribution Balance and Non-Redundancy":
                item = parsed["BSC"].get("Citation Evidence Balance and Non-Redundancy", {})
            parsed["scores"][dim] = item if isinstance(item, dict) else {}
        warnings.append("Accepted LLM output schema 'BSC' and normalized it to 'scores'")
    scores = parsed.setdefault("scores", {})
    total = 0
    for dim in DIMENSIONS:
        item = scores.setdefault(dim, {})
        score = item.get("score", 1)
        if not isinstance(score, int):
            try:
                score = int(score)
            except Exception:
                warnings.append(f"Invalid score for {dim}; set to 1")
                score = 1
        if score < 1 or score > 5:
            warnings.append(f"Out-of-range score for {dim}: {score}; clipped")
            score = max(1, min(5, score))
        item["score"] = score
        item.setdefault("rationale", "")
        if "strong_examples" in item:
            item["strong_examples"] = as_list(item.get("strong_examples", []))[:5]
        if "weak_examples" in item:
            item["weak_examples"] = as_list(item.get("weak_examples", []))[:5]
        total += score
    if parsed.get("bsc_raw_20") != total:
        warnings.append(f"bsc_raw_20 recomputed from {parsed.get('bsc_raw_20')} to {total}")
        parsed["bsc_raw_20"] = total
    parsed.setdefault("diagnostics", {})
    if "overall_rationale" not in parsed and "overall_assessment" in parsed:
        parsed["overall_rationale"] = parsed.get("overall_assessment", "")
    parsed.setdefault("overall_rationale", "")
    return parsed, warnings


def summarize_balance_audit(balance_review, audit):
    expected = {item["id"] for item in audit["draw"]}
    judgments = balance_review.get("reuse_judgments")
    if not isinstance(judgments, list):
        raise BSCError("Missing complete reuse judgments")
    seen = set()
    counts = Counter()
    for entry in judgments:
        key, verdict = entry.get("id"), entry.get("verdict")
        if key not in expected or key in seen or verdict not in {"added", "repeated", "indeterminate"}:
            raise BSCError(f"Invalid reuse judgment {key!r}: {verdict!r}")
        if not isinstance(entry.get("basis"), str) or not entry["basis"].strip():
            raise BSCError(f"Missing evidence for reuse judgment {key}")
        counts[verdict] += 1
        seen.add(key)
    if seen != expected:
        raise BSCError("Not every sampled later mention was reviewed")
    determinate = counts["added"] + counts["repeated"]
    return {"total_mentions": audit["total_mentions"], "unique_references": audit["unique_references"],
            "top_five_mentions": audit["top_five_mentions"], "top_five_share": audit["top_five_share"],
            "eligible_reuses": audit["eligible_reuses"], "sampled": len(expected), "added": counts["added"],
            "repeated": counts["repeated"], "indeterminate": counts["indeterminate"],
            "assessable": determinate, "added_share": counts["added"]/determinate if determinate else None,
            "judgments": judgments}


def normalize_stratified_review(review, records):
    """Validate direct/API judge output and compute comparable integer BSC ratings."""
    meta = records[0]
    counts = meta["global_stratum_counts"]
    claims = {r["claim_id"]: r for r in records if r.get("record_type") == "bsc_claim_context"}
    sampled = Counter(r["citation_mode"] for r in claims.values())
    # Unsupported global syntax can still yield semantic contexts in the method-aware parser.
    # Only use the eligible population when the global parser cannot observe one sampled stratum.
    weight_source = "global_stratum_counts"
    if any(sampled[m] and not counts[m] for m in ("single", "group")):
        counts = meta["sampling_policy"]["eligible_stratum_counts"]
        weight_source = "eligible_stratum_counts (global parser missed sampled stratum)"
    active = {m for m in ("single","group") if counts[m]}
    if set(review["strata"]) != active:
        raise BSCError(f"Expected semantic strata {sorted(active)}")
    def integer(x):
        if type(x) is not int or not 1 <= x <= 5:
            raise BSCError(f"Expected integer rating 1..5, got {x!r}")
        return x
    def reason(x):
        if not isinstance(x, str) or not x.strip():
            raise BSCError("Missing review evidence or rationale")
        return x
    def check_verdict(x, attribution=False):
        valid = {"supported","partial","contradicted","insufficient"}
        if attribution:
            valid.add("not_asserted")
        if x not in valid:
            raise BSCError(f"Invalid verdict {x!r}")
    audited = set()
    for item in review["audits"]:
        cid = item["claim_id"]
        if cid not in claims or cid in audited or not item["facts"]:
            raise BSCError(f"Invalid or duplicate audited claim {cid}")
        audited.add(cid)
        paper_ids = set(citation_group_paper_ids(claims[cid]))
        for fact in item["facts"]:
            reason(fact["claim"])
            reason(fact["basis"])
            check_verdict(fact["support"])
            if not fact["attributions"]:
                raise BSCError(f"Missing attribution audit for {cid}")
            for attr in fact["attributions"]:
                if attr["paper_id"] not in paper_ids:
                    raise BSCError(f"Paper outside citation group for {cid}")
                reason(attr["detail"])
                reason(attr["basis"])
                check_verdict(attr["verdict"], attribution=True)
    for mode in ("single","group"):
        if sum(claims[c]["citation_mode"] == mode for c in audited) < min(2, sampled[mode]):
            raise BSCError(f"Too few audited {mode} claims")
    n = sum(counts[m] for m in active)
    scores = {}
    weighted = {}
    for dimension, key in zip(DIMENSIONS[:2], ("support","faithfulness")):
        numerator = 0
        rationales = []
        for mode in sorted(active):
            item = review["strata"][mode]
            score = integer(item[key])
            if not sampled[mode] and score != 3:
                raise BSCError(f"Unauditable {mode} stratum must be neutral")
            numerator += counts[mode]*score
            rationales.append(f"{mode} ({counts[mode]}/{n}; rating {score}): " + reason(item["rationale"]))
        weighted[key] = numerator/n if n else None
        scores[dimension] = {"score": (2*numerator+n)//(2*n) if n else 3,
                             "rationale": " ".join(rationales) or "No parseable citation events; indeterminate."}
    for dimension,key in zip(DIMENSIONS[2:], ("synthesis","balance")):
        item = review[key]
        scores[dimension] = {"score": integer(item["score"]), "rationale": reason(item["rationale"])}
    distribution = records[-1].get("global_citation_distribution", {})
    diagnostics = {}
    if "balance_audit" in distribution:
        diagnostics["balance_diagnostics"] = summarize_balance_audit(review["balance"], distribution["balance_audit"])
    return {**diagnostics, "scores": scores, "bsc_raw_20": sum(v["score"] for v in scores.values()),
            "stratum_population": counts, "weight_source": weight_source,
            "unrounded_semantic_scores": weighted, "strata": review["strata"], "atomic_audits": review["audits"]}


def result_path_for(args: argparse.Namespace, topic_id: str) -> Path:
    return Path(args.results_root) / args.method / "bsc" / api_result_dir_name(args.api_mode) / f"{topic_id}.json"


def make_result_base(args: argparse.Namespace, topic_id: str, diagnostics: Dict[str, Any], model_name: str = "") -> Dict[str, Any]:
    return {
        "method": args.method,
        "topic_id": topic_id,
        "metric": "BSC-v3",
        "evaluated_at": now_iso(),
        "input_ref_path": str(ref_path_for(args, topic_id)),
        "input_md_path": str(md_path_for(args, topic_id)),
        "cache_jsonl_path": str(jsonl_path_for(args, topic_id)),
        "model_name": model_name,
        "api_mode": args.api_mode,
        "scores": {},
        "bsc_raw_20": None,
        "diagnostics": diagnostics,
        "overall_rationale": "",
        "warnings": [],
        "status": "unknown",
    }


def evaluate_topic(args: argparse.Namespace, topic_id: str) -> Dict[str, Any]:
    log_path = Path(getattr(args, "evidence_root", None) or args.md_cache_root) / args.method / "logs" / "bsc_log.txt"
    result_path = result_path_for(args, topic_id)
    status = "failed"
    diagnostics: Dict[str, Any] = {}
    error = ""
    jsonl_path = jsonl_path_for(args, topic_id)
    try:
        if not args.build_only:
            check_output(result_path, args.overwrite)
        jsonl_text, diagnostics, _records = build_topic_jsonl(args, topic_id)
        if args.build_only:
            atomic_write(jsonl_path, jsonl_text, overwrite=args.overwrite)
            status = "build_only_success"
            result = make_result_base(args, topic_id, diagnostics)
            result["status"] = status
            return result

        raw_response, model_name, _ = request_judgment(
            build_bsc_prompt(jsonl_text), args.settings, args.api_mode, args.model_name
        )
        parsed, parse_error = parse_llm_json_response(raw_response)
        result = make_result_base(args, topic_id, diagnostics, model_name=model_name)
        if parsed is None:
            result.update(
                {
                    "status": "parse_error",
                    "parse_error": parse_error,
                    "raw_response": raw_response,
                }
            )
            error = parse_error or "Empty judge response"
            result["parse_error"] = error
            status = "parse_error"
            return result

        stratified = normalize_stratified_review(parsed, _records)
        parsed, warnings = validate_scores(stratified)
        result.update(stratified)
        result["raw_response"] = raw_response
        llm_diag = parsed.get("diagnostics", {}) if isinstance(parsed.get("diagnostics", {}), dict) else {}
        merged_diag = dict(diagnostics)
        for key, value in llm_diag.items():
            merged_diag[key] = value
        result.update(
            {
                "scores": parsed.get("scores", {}),
                "bsc_raw_20": parsed.get("bsc_raw_20"),
                "diagnostics": merged_diag,
                "overall_rationale": parsed.get("overall_rationale", ""),
                "warnings": warnings,
                "status": "success",
            }
        )
        # Publish validated evidence and scores only after a complete review.
        atomic_write(jsonl_path, jsonl_text, overwrite=args.overwrite)
        save_result(result_path, result, overwrite=args.overwrite)
        status = "success"
        return result
    except Exception as exc:
        error = str(exc)
        raise
    finally:
        append_log(
            log_path,
            [
                f"time: {now_iso()}",
                f"method: {args.method}",
                f"topic_id: {topic_id}",
                f"ref_path: {ref_path_for(args, topic_id)}",
                f"md_path: {md_path_for(args, topic_id)}",
                f"num_ref_entries: {diagnostics.get('num_ref_entries', 0)}",
                f"num_refs_after_year_filter: {diagnostics.get('num_refs_after_year_filter', 0)}",
                f"metadata_found: {diagnostics.get('num_evidence_cards_built', 0)}",
                f"num_evidence_cards_built: {diagnostics.get('num_evidence_cards_built', 0)}",
                f"num_missing_abstract: {diagnostics.get('num_missing_abstract', 0)}",
                f"num_missing_title: {diagnostics.get('num_missing_title', 0)}",
                f"num_skipped_no_evidence: {diagnostics.get('num_skipped_no_evidence', 0)}",
                f"evidence_tier_counts: {diagnostics.get('evidence_tier_counts', {})}",
                f"selected_evidence_tier_counts: {diagnostics.get('selected_evidence_tier_counts', {})}",
                f"num_claim_candidates: {diagnostics.get('num_claim_candidates', 0)}",
                f"num_selected_claims: {diagnostics.get('num_selected_claims_considered', 0)}",
                f"num_selected_single_claims: {diagnostics.get('num_selected_single_claims', 0)}",
                f"num_selected_multi_claims: {diagnostics.get('num_selected_multi_claims', 0)}",
                f"multi_citation_claim_ratio_all: {diagnostics.get('multi_citation_claim_ratio_all', 0)}",
                f"multi_citation_claim_ratio_selected: {diagnostics.get('multi_citation_claim_ratio_selected', 0)}",
                f"claim_group_size_distribution_all: {diagnostics.get('claim_group_size_distribution_all', {})}",
                f"claim_group_size_distribution_selected: {diagnostics.get('claim_group_size_distribution_selected', {})}",
                f"claim_scope_distribution_all: {diagnostics.get('claim_scope_distribution_all', {})}",
                f"claim_scope_distribution_selected: {diagnostics.get('claim_scope_distribution_selected', {})}",
                f"num_clause_scope_claims: {diagnostics.get('num_clause_scope_claims', 0)}",
                f"num_sentence_fallback_claims: {diagnostics.get('num_sentence_fallback_claims', 0)}",
                f"claim_type_distribution_all: {diagnostics.get('claim_type_distribution_all', {})}",
                f"claim_type_distribution_selected: {diagnostics.get('claim_type_distribution_selected', {})}",
                f"selected_other_claims: {diagnostics.get('selected_other_claims', 0)}",
                f"selected_other_claim_ratio: {diagnostics.get('selected_other_claim_ratio', 0)}",
                f"num_oversized_group_claims_skipped: {diagnostics.get('num_oversized_group_claims_skipped', 0)}",
                f"selection_stats: {diagnostics.get('selection_stats', {})}",
                f"num_selected_papers: {diagnostics.get('num_selected_papers_considered', 0)}",
                f"selected_contexts: {diagnostics.get('num_contexts_considered', 0)}",
                f"num_table_citations_skipped: {diagnostics.get('num_table_citations_skipped', 0)}",
                f"jsonl_chars: {diagnostics.get('jsonl_chars', 0)}",
                f"truncated_to_char_limit: {diagnostics.get('truncated_to_char_limit', False)}",
                f"result_path: {result_path}",
                f"status: {status}",
                f"error: {error}",
            ],
        )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ref-input-root", type=Path)
    parser.add_argument("--md-cache-root", type=Path)
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--metadata-root", type=Path)
    parser.add_argument("--mineru-root", type=Path)
    parser.add_argument("--max-papers", type=int, default=100)
    parser.add_argument("--max-claim-records", type=int, default=100)
    parser.add_argument("--max-single-claims", type=int, default=50)
    parser.add_argument("--max-multi-claims", type=int, default=50)
    parser.add_argument("--max-group-size", type=int, default=15)
    parser.add_argument("--jsonl-char-limit", type=int, default=1_000_000)
    parser.add_argument("--abstract-max-chars", type=int, default=1200)
    parser.add_argument("--evidence-root", help="Separate root for generated evidence and evaluation logs")
    parser.add_argument("--build-only", action="store_true", help="Validate and save evidence without a model call.")


def run(args: argparse.Namespace) -> None:
    args.ref_input_root = args.ref_input_root or args.root / "eval_inputs"
    args.md_cache_root = args.md_cache_root or args.root / "eval_cache"
    args.results_root = args.results_root or args.root / "results"
    args.metadata_root = args.metadata_root or args.root / "data/metadata_extract"
    args.mineru_root = args.mineru_root or args.root / "data/mineru_parsed_output"
    topic_ids = topic_ids_for_all(args) if args.all else [args.topic_id]
    if not topic_ids:
        raise SystemExit(f"No topics found for method {args.method}")
    failures = 0
    for topic_id in topic_ids:
        try:
            result = evaluate_topic(args, topic_id)
            if result.get("status") not in {"success", "build_only_success"}:
                failures += 1
            print(
                json.dumps(
                    {
                        "topic_id": topic_id,
                        "status": result.get("status"),
                        "jsonl": str(jsonl_path_for(args, topic_id)) if not result.get("parse_error") else None,
                        "result": str(result_path_for(args, topic_id)) if result.get("status") == "success" else None,
                        "error": result.get("parse_error"),
                        "diagnostics": result.get("diagnostics", {}),
                    },
                    ensure_ascii=False,
                )
            )
        except Exception as exc:
            failures += 1
            print(json.dumps({"topic_id": topic_id, "status": "failed", "error": str(exc)}, ensure_ascii=False))
    if failures:
        raise SystemExit(1)
