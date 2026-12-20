"""Build BSC claim, source, comparison and citation-distribution evidence."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from html import unescape
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .config import default_root, read_text


class BSCError(RuntimeError):
    pass


def normalize_arxiv_id(x: Any) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    if not s:
        return None
    s = s.replace("arXiv:", "").replace("arxiv:", "")
    s = s.split("/")[-1] if "/abs/" in s or "/pdf/" in s else s
    s = re.sub(r"\.pdf$", "", s, flags=re.I)
    s = re.sub(r"v\d+$", "", s, flags=re.I)
    m = re.search(r"(\d{4}\.\d{4,5})", s)
    if m:
        return m.group(1)
    digits = re.sub(r"\D", "", s)
    if len(digits) in (8, 9):
        return f"{digits[:4]}.{digits[4:]}"
    return None


def arxiv_year_month(arxiv_id: str) -> Tuple[int, str]:
    m = re.fullmatch(r"(\d{2})(\d{2})\.(\d{4,5})", arxiv_id)
    if not m:
        raise ValueError(f"Unsupported arXiv ID: {arxiv_id}")
    yy = int(m.group(1))
    year = 2000 + yy if yy <= 99 else yy
    month = m.group(2)
    return year, month


def load_ref_map(path: Path) -> Dict[str, str]:
    raw = json.loads(read_text(path))
    ref_map: Dict[str, str] = {}
    for key, value in raw.items():
        citation_index = str(key).strip()
        arxiv_id = normalize_arxiv_id(value)
        if citation_index and arxiv_id:
            ref_map[citation_index] = arxiv_id
    return ref_map


def filter_ref_map_by_year(
    ref_map: Dict[str, str], min_year: int = 2020, max_year: int = 2026
) -> Tuple[Dict[str, str], Dict[str, int]]:
    filtered: Dict[str, str] = {}
    stats = {"invalid_arxiv_id": 0, "outside_year_range": 0}
    for idx, paper_id in ref_map.items():
        try:
            year, _ = arxiv_year_month(paper_id)
        except ValueError:
            stats["invalid_arxiv_id"] += 1
            continue
        if min_year <= year <= max_year:
            filtered[idx] = paper_id
        else:
            stats["outside_year_range"] += 1
    return filtered, stats


def month_dir_for(arxiv_id: str, root: Path) -> Path:
    year, month = arxiv_year_month(arxiv_id)
    return root / f"{year}_new" / f"{year}-{month}"


def find_metadata_path(arxiv_id: str, metadata_root: Path) -> Optional[Path]:
    month_dir = month_dir_for(arxiv_id, metadata_root)
    if not month_dir.is_dir():
        return None
    matches = sorted(month_dir.glob(f"*{arxiv_id}*_processed.json"))
    if matches:
        return matches[0]
    compact = arxiv_id.replace(".", "")
    matches = sorted(month_dir.glob(f"*{compact}*_processed.json"))
    return matches[0] if matches else None


def load_metadata(arxiv_id: str, metadata_root: Path) -> Tuple[Optional[Dict[str, Any]], Optional[Path]]:
    metadata_path = find_metadata_path(arxiv_id, metadata_root)
    if not metadata_path:
        return None, None
    try:
        return json.loads(read_text(metadata_path)), metadata_path
    except Exception:
        return None, metadata_path


def nested_get(data: Dict[str, Any], keys: Sequence[str], default: Any = "") -> Any:
    cur: Any = data
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur if cur is not None else default


def as_list(value: Any) -> List[Any]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    return [value]


def candidate_base_names(arxiv_id: str, metadata_path: Optional[Path]) -> List[str]:
    bases: List[str] = []
    if metadata_path:
        stem = metadata_path.name
        stem = re.sub(r"_processed\.json$", "", stem)
        stem = re.sub(r"\.json$", "", stem)
        if stem:
            bases.append(stem)
    suffix = arxiv_id.split(".")[-1]
    bases.append(f"{suffix}_{arxiv_id}")
    bases.append(arxiv_id)
    seen = set()
    out = []
    for base in bases:
        if base not in seen:
            out.append(base)
            seen.add(base)
    return out


# Lexical source retrieval. Search results are evidence candidates, never verdicts.
_SOURCE_ROOTS = (default_root() / "data" / "mineru_parsed_output",)
_SOURCE_LIMIT = 8 * 1024 * 1024
_SOURCE_WINDOW = 640
_SOURCE_STOP = set("""
a an and are as at be been both by can could did do does each for from has have in into is it its of
on or our than that the their them then these they this those through to was were which while will with
within without we across other more many most may method methods approach approaches model models paper
papers results research proposed propose study studies using use used between shown show demonstrates
demonstrate example examples survey cite this respectively performance also system systems further
""".split())


def _source_safe_path(path, roots=_SOURCE_ROOTS):
    if not path:
        return None
    roots = tuple(Path(root).resolve() for root in roots)
    candidate = Path(path)
    if ".." in candidate.parts or not roots:
        return None
    if not candidate.is_absolute():
        candidate = roots[0] / candidate
    if not any(candidate == root or root in candidate.parents for root in roots):
        return None
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
        return None
    return resolved if any(resolved == root or root in resolved.parents for root in roots) else None


def resolve_bsc_source(arxiv_id, metadata_path, metadata, mineru_root, roots=_SOURCE_ROOTS):
    """Locate a paper, including flat migrated month directories and older nested layouts."""
    if not re.fullmatch(r"\d{4}\.\d{4,5}", arxiv_id):
        return None
    identity = re.compile(r"(?<![0-9])" + re.escape(arxiv_id) + r"(?:v\d+)?(?![0-9])", re.I)

    def check(path):
        p = _source_safe_path(path, roots)
        if p and p.suffix.lower() == ".md" and identity.search(str(p)) and p.is_file():
            return p
        return None

    metadata_p = _source_safe_path(nested_get(metadata or {}, ["basic_info", "file_path"], ""), roots)
    if metadata_p:
        explicit = check(metadata_p)
        if explicit:
            return explicit
    mineru_root = _source_safe_path(mineru_root, roots)
    if not mineru_root:
        return None
    month = _source_safe_path(month_dir_for(arxiv_id, mineru_root), roots)
    if not month:
        return None
    bases = candidate_base_names(arxiv_id, metadata_path)
    if metadata_p:
        bases += [metadata_p.stem]
    year, ym = arxiv_year_month(arxiv_id)
    fallback_month = _source_safe_path(mineru_root / f"{year}_sos" / f"{year}-{ym}", roots)
    for month in dict.fromkeys((month, fallback_month)):
        if not month or not month.is_dir():
            continue
        for base in dict.fromkeys(bases):
            if Path(base).name != base or not identity.search(base):
                continue
            for candidate in (month / (base + ".md"), month / base / "auto" / (base + ".md"),
                              month / base / base / "auto" / (base + ".md")):
                result = check(candidate)
                if result:
                    return result
        # No recursive glob. Resolve each directory before listing deeper entries.
        if month.is_dir():
            for named in sorted(month.glob("*" + arxiv_id + "*")):
                result = check(named)
                if result:
                    return result
                directory = _source_safe_path(named, roots)
                if directory and identity.search(directory.name) and directory.is_dir():
                    for sub in (directory, directory / "auto", directory / directory.name / "auto"):
                        sub = _source_safe_path(sub, roots)
                        if sub and sub.is_dir():
                            for item in sorted(sub.glob("*.md")):
                                result = check(item)
                                if result:
                                    return result
    return None


def _source_terms(text):
    import html
    text = html.unescape(text).lower()
    text = re.sub(r"<[^>]{1,512}>|!\[[^\]]*\]\([^)]*\)|\[cite_this\]|\[\d+(?:\s*[,–-]\s*\d+)*\]", " ", text)
    text = re.sub(r"\\(?:mathrm|mathbf|textit|textbf|operatorname|text|mathit)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\(?:[,;! ]|quad\b|qquad\b)", "", text).replace(r"\%", "%")
    # MinerU sometimes separates the digits of a single number inside LaTeX math.
    def math_number(match):
        inner = re.sub(r"(?<=\d)\s+(?=\d)", "", match.group(1))
        return " " + re.sub(r"\s*([.%])\s*", r"\1", inner) + " "
    text = re.sub(r"\$\s*([+-]?\d[0-9\s.%]*)\s*\$", math_number, text)
    text = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", text)
    text = re.sub(r"(?<=\d)\s+(?=%)", "", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    terms = set()
    for term in re.findall(r"[a-z][a-z0-9]*|\d+(?:\.\d+)?%?", text):
        if term in _SOURCE_STOP or (len(term) < 2 and not term.isdigit()):
            continue
        terms.add(term)
        if term.endswith("%"):
            terms.add(term[:-1])
    return terms


def _source_index(text):
    """Index short slices, retaining character offsets into the untouched decoded source."""
    line_starts = [0]
    line_starts.extend(m.end() for m in re.finditer("\n", text))
    windows, freq = [], Counter()
    section = ""
    references = False

    def index_range(start, end):
        left = start
        while left < end:
            right = min(left + _SOURCE_WINDOW, end)
            if right < end:
                split = text.rfind(" ", left + _SOURCE_WINDOW - 90, right)
                if split > left:
                    right = split
            raw = text[left:right]
            tokens = _source_terms(raw)
            if tokens:
                windows.append((left, right, section, tokens))
                freq.update(tokens)
            if right == end:
                break
            left = right - 160

    start = end = None
    def flush():
        if start is not None:
            index_range(start, end)

    for i, left in enumerate(line_starts):
        right = line_starts[i + 1] - 1 if i + 1 < len(line_starts) else len(text)
        line = text[left:right]
        stripped = line.strip()
        head = re.match(r"(?:#{1,6}\s+(.+)|\\(?:sub)*section\*?\{([^}]+)\})", stripped)
        if head or not stripped:
            flush()
            start = end = None
            if head:
                section = (head.group(1) or head.group(2)).strip()[:180]
                label = re.sub(r"^[\s\d.*#-]+|[\s:.*#-]+$", "", section).lower()
                if label in {"references", "bibliography", "literature cited", "works cited"}:
                    references = True
                elif re.match(r"(appendix|appendices|supplementary|supplemental)\b", label):
                    references = False
            continue
        if references or re.fullmatch(r"!\[[^\]]*\]\([^)]*\)", stripped):
            continue
        if start is not None and right - start > _SOURCE_WINDOW:
            flush()
            start = None
        if len(line) > _SOURCE_WINDOW:
            # A MinerU table can occupy an entire line. Split at physical row boundaries.
            breaks = [left] + [left+m.start() for m in re.finditer(r"<tr\b", line, re.I) if m.start()] + [right]
            for a, b in zip(breaks, breaks[1:]):
                index_range(a, b)
            start = end = None
        else:
            if start is None:
                start = left
            end = right
    flush()
    return text, line_starts, windows, freq


def _source_load(path, roots):
    p = _source_safe_path(path, roots)
    if not p or p.suffix.lower() != ".md":
        return None, None, False
    try:
        if not p.is_file():
            return None, None, False
        with p.open("rb") as stream:
            raw = stream.read(_SOURCE_LIMIT + 1)
        limited = len(raw) > _SOURCE_LIMIT
        raw = raw[:_SOURCE_LIMIT]
        return p, _source_index(raw.decode("utf-8-sig", errors="replace")), limited
    except (OSError, ValueError):
        return None, None, False


def _source_lookup(path, index, limited, query):
    import bisect
    import math
    if index is None:
        return {"status": "source_unavailable", "passages": []}
    text, lines, windows, freq = index
    query_terms = _source_terms(query)
    distinctive = {t for t in query_terms if re.search(r"[a-z]", t) and len(t) >= 3}
    weights = {t: (1 + math.log((1 + len(windows))/(1 + freq[t]))) *
               (2.8 if re.fullmatch(r"\d+(?:\.\d+)?%?", t) else 1)
               for t in query_terms if freq[t]}
    def numeric(t):
        return re.fullmatch(r"\d+(?:\.\d+)?%?", t) is not None
    candidates = []
    for a, b, section, tokens in windows:
        overlap = tokens & weights.keys()
        if not overlap:
            continue
        # A lone incidental integer (e.g. a section number) is not a source match.
        if not (overlap & distinctive or any(numeric(t) and ("." in t or "%" in t) for t in overlap)):
            continue
        # Count 34% and its search alias 34 only once.
        useful = {t for t in overlap if t + "%" not in overlap}
        score = sum(weights[t] for t in useful)
        candidates.append((-score, a, b, section, useful))
    chosen = []
    for _, a, b, section, overlap in sorted(candidates, key=lambda c:(c[0], c[1])):
        if any(min(b, end) - max(a, start) > 0 for start, end, *_ in chosen):
            continue
        chosen.append((a, b, section, overlap))
        if len(chosen) == 2:
            break
    out = []
    for a, b, section, overlap in chosen:
        i = bisect.bisect_right(lines, a) - 1
        j = bisect.bisect_right(lines, b-1) - 1
        out.append({"line_start": i+1, "column_start": a-lines[i]+1, "line_end": j+1,
                    "column_end": b-lines[j], "section": section, "matched_terms": sorted(overlap),
                    "text": text[a:b]})
    return {"status": "passages_found" if out else "no_lexical_match", "source_path": str(path),
            "search_truncated": limited, "passages": out}


def add_source_passages(records, cards, roots=_SOURCE_ROOTS):
    """Attach query-specific sources to each cited claim. Index one paper at a time."""
    by_paper = defaultdict(list)
    for claim in records:
        if claim.get("record_type") != "bsc_claim_context":
            continue
        query = claim.get("marked_sentence") or claim.get("original_sentence_with_citations") or ""
        for ref in claim.get("citation_group", []):
            by_paper[ref.get("paper_id")].append((ref, query))
    for pid, requests in by_paper.items():
        p, index, limited = _source_load((cards.get(pid) or {}).get("_source_path"), roots)
        for ref, query in requests:
            evidence = _source_lookup(p, index, limited, query)
            # Preserve line references without sending local directory names to the judge.
            if evidence.get("source_path"):
                source = Path(evidence["source_path"])
                evidence["source_path"] = next(
                    (source.relative_to(root).as_posix() for root in roots if root in source.parents),
                    source.name,
                )
            ref["source_evidence"] = evidence


def clean_abstract_text(text: str, max_chars: int) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            lines.append("")
            continue
        if stripped.count("|") >= 2:
            continue
        lines.append(stripped)
    text = "\n".join(lines)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[`*_{}]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars].strip()


def is_abstract_marker(line: str) -> Optional[str]:
    s = line.strip()
    s = re.sub(r"^#+\s*", "", s)
    s = re.sub(r"^\d+(?:\.\d+)*\s+", "", s)
    s = s.strip(" *:_-\t")
    compact = re.sub(r"\s+", "", s).lower()
    if compact == "abstract":
        return ""
    m = re.match(r"^(?:abstract|a\s*b\s*s\s*t\s*r\s*a\s*c\s*t)\s*[:.-]\s*(.+)$", s, flags=re.I)
    if m:
        return m.group(1).strip()
    return None


def is_abstract_stop(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    s = re.sub(r"^#+\s*", "", s)
    s = re.sub(r"^\d+(?:\.\d+)*\s+", "", s)
    s = s.strip(" *:_-\t").lower()
    if not s:
        return False
    stops = [
        "introduction",
        "keywords",
        "key words",
        "index terms",
        "background",
        "related work",
        "references",
        "acknowledg",
        "method",
    ]
    return any(s == stop or s.startswith(stop + ":") for stop in stops)


def extract_abstract_from_md(md_text: str, max_chars: int) -> str:
    lines = md_text.splitlines()
    start_idx: Optional[int] = None
    first_tail = ""
    for i, line in enumerate(lines[:250]):
        marker_tail = is_abstract_marker(line)
        if marker_tail is not None:
            start_idx = i + 1
            first_tail = marker_tail
            break
    if start_idx is None:
        return ""

    collected: List[str] = []
    if first_tail:
        collected.append(first_tail)
    for line in lines[start_idx : min(len(lines), start_idx + 160)]:
        if is_abstract_stop(line):
            break
        if re.match(r"^#{1,6}\s+", line.strip()) and collected:
            break
        collected.append(line)
    abstract = clean_abstract_text("\n".join(collected), max_chars)
    if len(abstract) < 30:
        return ""
    return abstract


def extract_title_from_md(md_text: str, max_chars: int = 300) -> str:
    for line in md_text.splitlines()[:80]:
        stripped = line.strip()
        if not stripped:
            continue
        heading = re.match(r"^#{1,3}\s+(.+?)\s*#*\s*$", stripped)
        if not heading:
            continue
        title = clean_sentence(heading.group(1), max_chars)
        normalized = re.sub(r"\s+", "", title).lower()
        if normalized not in {"abstract", "keywords", "introduction"}:
            return title
    return ""


def evidence_tier_name(card: Dict[str, Any]) -> str:
    has_metadata = bool(card.get("_has_metadata"))
    has_abstract = bool(card.get("_has_abstract"))
    has_title = bool(card.get("_has_title"))
    if has_metadata and has_abstract:
        return "metadata_and_abstract"
    if has_metadata:
        return "metadata_only"
    if has_abstract:
        return "abstract_only"
    if has_title:
        return "title_only"
    return "insufficient"


def evidence_tier_rank(card: Dict[str, Any]) -> int:
    order = {
        "metadata_and_abstract": 0,
        "metadata_only": 1,
        "abstract_only": 2,
        "title_only": 3,
    }
    return order.get(evidence_tier_name(card), 4)


EVIDENCE_ABSTRACT_MAX_CHARS = 900
EVIDENCE_METHOD_SUMMARY_MAX_CHARS = 600
EVIDENCE_KEY_INSIGHTS_MAX_CHARS = 450
EVIDENCE_CONCLUSION_MAX_CHARS = 350
EVIDENCE_LIMITATIONS_MAX_CHARS = 350
EVIDENCE_TITLE_MAX_CHARS = 220
EVIDENCE_TASK_CATEGORY_MAX_CHARS = 120
EVIDENCE_METHOD_NAME_MAX_CHARS = 160


def truncate_text(value: Any, max_chars: int) -> str:
    return clean_sentence(str(value or ""), max_chars)


def truncate_list_items(value: Any, max_items: int = 3, max_item_chars: int = 220) -> List[Any]:
    if value is None or value == "":
        items: List[Any] = []
    elif isinstance(value, list):
        items = value
    else:
        items = [value]
    out: List[Any] = []
    for item in items[:max_items]:
        if isinstance(item, dict):
            compact_item: Dict[str, Any] = {}
            for key in ["dataset", "metric", "value", "comparison"]:
                if key in item and item[key] not in (None, "", []):
                    compact_item[key] = truncate_text(item[key], max_item_chars)
            if compact_item:
                out.append(compact_item)
        else:
            text = truncate_text(item, max_item_chars)
            if text:
                out.append(text)
    return out


def compact_public_evidence_card(card: Dict[str, Any]) -> Dict[str, Any]:
    compact = {
        "paper_id": truncate_text(card.get("paper_id", ""), 80),
        "title": truncate_text(card.get("title", ""), EVIDENCE_TITLE_MAX_CHARS),
        "abstract": truncate_text(card.get("abstract", ""), EVIDENCE_ABSTRACT_MAX_CHARS),
        "task_category": truncate_text(card.get("task_category", ""), EVIDENCE_TASK_CATEGORY_MAX_CHARS),
        "method_name": truncate_text(card.get("method_name", ""), EVIDENCE_METHOD_NAME_MAX_CHARS),
        "method_summary": truncate_text(card.get("method_summary", ""), EVIDENCE_METHOD_SUMMARY_MAX_CHARS),
        "innovations": truncate_list_items(card.get("innovations", []), max_items=3, max_item_chars=180),
        "datasets_used_for_eval": truncate_list_items(card.get("datasets_used_for_eval", []), max_items=5, max_item_chars=120),
        "main_results": truncate_list_items(card.get("main_results", []), max_items=3, max_item_chars=180),
        "key_insights": truncate_text(card.get("key_insights", ""), EVIDENCE_KEY_INSIGHTS_MAX_CHARS),
        "conclusion": truncate_text(card.get("conclusion", ""), EVIDENCE_CONCLUSION_MAX_CHARS),
        "limitations": truncate_text(card.get("limitations", ""), EVIDENCE_LIMITATIONS_MAX_CHARS),
    }
    return {k: v for k, v in compact.items() if v not in (None, "", [])}


def build_evidence_card(
    arxiv_id: str,
    metadata: Dict[str, Any],
    abstract: str,
    title_override: str = "",
    has_metadata: bool = False,
) -> Dict[str, Any]:
    title = nested_get(metadata, ["basic_info", "title"], "") or title_override
    card = {
        "paper_id": arxiv_id,
        "title": title,
        "abstract": abstract or "",
        "task_category": nested_get(metadata, ["categorization", "task_category"], ""),
        "keywords": as_list(nested_get(metadata, ["categorization", "keywords"], [])),
        "method_name": nested_get(metadata, ["method_details", "method_name"], ""),
        "method_summary": nested_get(metadata, ["method_details", "architecture_description"], ""),
        "innovations": as_list(nested_get(metadata, ["method_details", "innovations"], [])),
        "datasets_used_for_eval": as_list(nested_get(metadata, ["dataset_info", "datasets_used_for_eval"], [])),
        "main_results": as_list(nested_get(metadata, ["evaluation", "main_results"], [])),
        "motivation": nested_get(metadata, ["research_logic", "motivation"], ""),
        "key_insights": nested_get(metadata, ["research_logic", "key_insights"], ""),
        "conclusion": nested_get(metadata, ["research_logic", "conclusion"], ""),
        "limitations": nested_get(metadata, ["evaluation", "limitations"], ""),
        "_has_metadata": has_metadata,
        "_has_abstract": bool(abstract),
        "_has_title": bool(title),
    }
    return {k: v for k, v in card.items() if v not in (None, "", [])}


SEPARATED_CITATION_RANGE_RE = re.compile(
    r"\[\s*(\d+)\s*\]\s*(?:-{1,2}|[–—])\s*\[\s*(\d+)\s*\]"
)

UNICODE_SOURCE_CITATION_RE = re.compile(
    r"【\s*(\d+)\s*†[^】]*】"
)


def normalize_numeric_citation_syntax(text: str) -> str:
    """Canonicalize split ranges such as [39]-[56] to [39-56]."""
    return SEPARATED_CITATION_RANGE_RE.sub(
        lambda match: f"[{int(match.group(1))}-{int(match.group(2))}]",
        text,
    )


def parse_numeric_citation_bracket(text: str) -> Optional[str]:
    s = text.strip()
    if re.fullmatch(
        r"\d+(?:\s*[-–—]\s*\d+)?(?:\s*[,;]\s*\d+(?:\s*[-–—]\s*\d+)?)*",
        s,
    ):
        return s
    return None


def expand_citation_numbers(citation_text: str) -> List[str]:
    numbers: List[str] = []
    for part in re.split(r"[,;]", citation_text):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)\s*[-–—]\s*(\d+)", part)
        if m:
            start, end = int(m.group(1)), int(m.group(2))
            if start <= end and end - start <= 500:
                numbers.extend(str(i) for i in range(start, end + 1))
            continue
        if re.fullmatch(r"\d+", part):
            numbers.append(str(int(part)))
    seen = set()
    out: List[str] = []
    for n in numbers:
        if n not in seen:
            out.append(n)
            seen.add(n)
    return out


CITATION_BRACKET_RE = re.compile(
    r"\[((?:\s*\d+\s*(?:[-–—]\s*\d+)?\s*)(?:[,;]\s*\d+\s*(?:[-–—]\s*\d+)?\s*)*)\]"
)


def has_supported_citation_marker(text: str) -> bool:
    normalized = normalize_numeric_citation_syntax(text)
    return bool(CITATION_BRACKET_RE.search(normalized) or UNICODE_SOURCE_CITATION_RE.search(normalized))


def iter_global_citation_matches(sentence: str) -> List[Tuple[List[str], int, int, str]]:
    """Return numeric reference groups and opaque deep-research source markers."""
    matches: List[Tuple[List[str], int, int, str]] = []
    for match in CITATION_BRACKET_RE.finditer(sentence):
        parsed = parse_numeric_citation_bracket(match.group(1))
        if not parsed:
            continue
        indices = expand_citation_numbers(parsed)
        if indices:
            style = "numeric_semicolon" if ";" in parsed else "numeric_bracket"
            matches.append((indices, match.start(), match.end(), style))
    for match in UNICODE_SOURCE_CITATION_RE.finditer(sentence):
        source_id = str(int(match.group(1)))
        matches.append(([f"source:{source_id}"], match.start(), match.end(), "unicode_source"))
    return sorted(matches, key=lambda item: item[1])


GEMINI_TRAILING_CITATION_RE = re.compile(
    r"(?<![\[\]\d./:#-])(?P<num>\d{1,3})\s*(?=\s*(?:[.,;:!?])?\s*$)"
)


def is_gemini_deep_research_method(method: str) -> bool:
    return (method or "").lower().replace("-", "_") == "gemini_deep_research"


def looks_like_trailing_link_number_after_bracket(sentence: str, start: int) -> bool:
    preceding = sentence[:start].rstrip()
    last_bracket = None
    for match in CITATION_BRACKET_RE.finditer(preceding):
        last_bracket = match
    if not last_bracket:
        return False
    return bool(re.fullmatch(r"[\s.,;:!?)]*", preceding[last_bracket.end() :]))


def probable_gemini_bare_citation_index(
    sentence: str,
    match: re.Match[str],
    ref_map: Dict[str, str],
    available_paper_ids: Iterable[str],
) -> Optional[str]:
    raw_num = match.group("num")
    citation_index = str(int(raw_num))
    paper_id = ref_map.get(citation_index)
    if not paper_id or paper_id not in available_paper_ids:
        return None
    start = match.start("num")
    end = match.end("num")
    if looks_like_trailing_link_number_after_bracket(sentence, start):
        return None
    before = sentence[:start]
    after = sentence[end:]
    if not re.fullmatch(r"\s*[.,;:!?]?\s*", after):
        return None
    if re.search(
        r"\b(?:figure|fig\.?|table|section|sec\.?|chapter|appendix|eq\.?|equation|algorithm|step|phase|version|rank|top)\s*$",
        before,
        flags=re.I,
    ):
        return None
    if re.search(
        r"\b(?:gpt|llama|claude|gemini|bert|vit|rt|dino|resnet|clip|yolo|mistral|mixtral|qwen|deepseek|palm|roberta|vgg)\s*[- ]*$",
        before,
        flags=re.I,
    ):
        return None
    return citation_index


def is_table_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.count("|") >= 2:
        return True
    if re.fullmatch(r"\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?", stripped):
        return True
    return False


def clean_sentence(text: str, max_chars: int = 500) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def split_sentences(paragraph: str) -> List[str]:
    paragraph = re.sub(r"\s+", " ", paragraph).strip()
    if not paragraph:
        return []
    parts = re.split(r"(?<=[.!?。！？])\s+(?=[A-Z0-9\[【])", paragraph)
    if len(parts) == 1:
        return [paragraph]
    return [p.strip() for p in parts if p.strip()]


def is_citation_only_sentence(sentence: str) -> bool:
    text = normalize_numeric_citation_syntax(sentence)
    text = CITATION_BRACKET_RE.sub(" ", text)
    text = UNICODE_SOURCE_CITATION_RE.sub(" ", text)
    text = re.sub(r"\b\d{1,3}\b", " ", text)
    text = re.sub(r"[\s.,;:!?()\[\]{}\-–—]+", "", text)
    return not text


def is_standalone_link_number_sentence(sentence: str) -> bool:
    return bool(re.fullmatch(r"\s*\d{1,3}\s*[.)]?\s*", sentence))


def attach_standalone_citation_sentences(sentences: Sequence[str]) -> Tuple[List[str], int, int]:
    attached = 0
    skipped = 0
    merged: List[str] = []
    for sentence in sentences:
        if is_citation_only_sentence(sentence):
            if merged:
                merged[-1] = f"{merged[-1]} {sentence}"
                attached += 1
            else:
                skipped += 1
            continue
        if is_standalone_link_number_sentence(sentence):
            skipped += 1
            continue
        merged.append(sentence)
    return merged, attached, skipped


def is_reference_entry_line(line: str) -> bool:
    stripped = line.strip()
    match = re.match(r"^\[(\d{1,4})\]\s+(.+)$", stripped)
    if not match:
        return False
    rest = match.group(2)
    if re.search(
        r"\b(?:arXiv|Proceedings|Conference|Journal|Transactions|Findings|Workshop|URL|doi|preprint|ICLR|NeurIPS|ACL|EMNLP|AAAI|CVPR|ICML|SIGDIAL|UAI)\b",
        rest,
        flags=re.I,
    ):
        return True
    if re.search(r"\b(?:19|20)\d{2}\b", rest) and ("," in rest[:160] or " and " in rest[:160]):
        return True
    return False


def infer_claim_type(sentence: str, section: str) -> str:
    text = f"{section} {sentence}".lower()
    if re.search(r"\b(prompt injection|attack|poisoning|adversarial|vulnerability|robustness|jailbreak|security|defense|threat|malicious)\b", text):
        return "security_or_robustness"
    if re.search(r"\b(latency|cost|token|compression|quantization|pruning|edge|deployment|throughput|memory|cache|serving|efficient|efficiency)\b", text):
        return "efficiency_or_deployment"
    if re.search(r"\b(taxonomy|categorize|paradigm|classify|survey|line of work|trend|convergence|trade[- ]?off|comparison|shared limitation|family|families|direction|research area|landscape)\b", text):
        return "taxonomy_or_synthesis"
    if re.search(r"\b(outperform|achieve|accuracy|success rate|result|performance|improve|gain|score|win rate|pass rate)\b", text):
        return "result_finding"
    if re.search(r"\b(benchmark|dataset|evaluation|leaderboard)\b", text):
        return "benchmark_role"
    if re.search(r"\b(limitation|challenge|fail|failure|struggle|brittle|weakness|risk|degrade|error|hallucination)\b", text):
        return "limitation"
    if re.search(r"\b(framework|method|model|architecture|pipeline|mechanism|approach|module|agent|retrieval|planning|tool|function calling|orchestration|fine[- ]?tuning)\b", text):
        return "method_description"
    if re.search(r"\b(dataset|task|corpus|benchmark)\b", text):
        return "dataset_or_task"
    if re.search(r"\b(introduction|background)\b", section.lower()):
        return "background"
    return "other"


def citation_group_paper_ids(claim: Dict[str, Any]) -> List[str]:
    return [x["paper_id"] for x in claim.get("citation_group", []) if x.get("paper_id")]


def group_size_bin(size: int) -> str:
    if size == 1:
        return "1"
    if size == 2:
        return "2"
    if size == 3:
        return "3"
    if size == 4:
        return "4"
    if size <= 8:
        return "5-8"
    if size <= 15:
        return "9-15"
    return "16+"


def citation_group_balance_stats(sizes: Sequence[int], max_group_size: int) -> Dict[str, Any]:
    total = len(sizes)
    if total == 0:
        return {
            "large_citation_group_ratio_all": 0.0,
            "oversized_citation_group_ratio_all": 0.0,
            "avg_citation_group_size_all": 0.0,
            "max_citation_group_size_observed": 0,
            "single_citation_claim_ratio_all": 0.0,
        }
    large = sum(1 for size in sizes if size >= 5)
    oversized = sum(1 for size in sizes if size > max_group_size)
    singles = sum(1 for size in sizes if size == 1)
    return {
        "large_citation_group_ratio_all": round(large / total, 4),
        "oversized_citation_group_ratio_all": round(oversized / total, 4),
        "avg_citation_group_size_all": round(sum(sizes) / total, 4),
        "max_citation_group_size_observed": max(sizes),
        "single_citation_claim_ratio_all": round(singles / total, 4),
    }


def claim_stats_balance_fields(claim_stats: Dict[str, Any]) -> Dict[str, Any]:
    sizes = [int(size) for size in claim_stats.get("citation_group_sizes_all", [])]
    max_group_size = int(claim_stats.get("max_group_size", 15))
    return citation_group_balance_stats(sizes, max_group_size)


def remove_numeric_citations(text: str) -> str:
    text = normalize_numeric_citation_syntax(text)
    return CITATION_BRACKET_RE.sub(" ", text)


def remove_supported_citations(text: str) -> str:
    text = remove_numeric_citations(text)
    return UNICODE_SOURCE_CITATION_RE.sub(" ", text)


def marker_free_claim_text(text: str) -> str:
    text = re.sub(r"\[CITE_(?:THIS|OTHER)(?:,\s*CITE_OTHER)?\]", " ", text)
    return clean_sentence(remove_numeric_citations(text), 700)


def has_evaluable_claim_text(text: str) -> bool:
    return any(ch.isalpha() for ch in marker_free_claim_text(text))


def normalize_clause_key(text: str) -> str:
    text = remove_numeric_citations(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clauses_are_similar(a: str, b: str) -> bool:
    ka = normalize_clause_key(a)
    kb = normalize_clause_key(b)
    if not ka or not kb:
        return False
    if ka == kb:
        return True
    shorter, longer = sorted((ka, kb), key=len)
    return len(shorter) >= 40 and shorter in longer


def extract_citation_attached_clause(sentence: str, citation_start: int, citation_end: Optional[int] = None) -> Tuple[str, str]:
    """
    Return the smallest reasonable clause before the citation bracket.

    Returns:
        clause_text: citation-attached clause without citation brackets
        extraction_unit: "clause" or "sentence_fallback"
    """
    before = sentence[:citation_start]
    candidate = before
    marker_re = re.compile(
        r"\b(however|therefore|consequently|whereas|while|although|but|by contrast|conversely|furthermore|moreover|nevertheless|in contrast)\b",
        flags=re.I,
    )
    markers = list(marker_re.finditer(candidate))
    if markers:
        candidate = candidate[markers[-1].start():]
    else:
        split_positions = []
        for token in (";", ":", "—", "–"):
            pos = candidate.rfind(token)
            if pos >= 0:
                split_positions.append(pos)
        if split_positions:
            candidate = candidate[max(split_positions) + 1 :]
        elif len(candidate) > 300:
            comma_pos = candidate.rfind(",")
            if comma_pos >= 0:
                tail = candidate[comma_pos + 1 :]
                if len(clean_sentence(remove_supported_citations(tail), 700)) >= 40:
                    candidate = tail
    clause_text = clean_sentence(remove_supported_citations(candidate), 700)
    extraction_unit = "clause"
    if len(clause_text) < 40:
        fallback_sentence = sentence
        if citation_end is not None and citation_end > citation_start:
            fallback_sentence = f"{sentence[:citation_start]} {sentence[citation_end:]}"
        clause_text = clean_sentence(remove_supported_citations(fallback_sentence), 500)
        extraction_unit = "sentence_fallback"
    if len(clause_text) > 500:
        clause_text = clean_sentence(clause_text, 500)
    return clause_text, extraction_unit


def mark_clause_with_cite_this(clause_text: str) -> str:
    text = clean_sentence(remove_supported_citations(clause_text), 700)
    text = text.rstrip()
    if not text:
        return "[CITE_THIS]"
    text = text.rstrip(".!?")
    return f"{text} [CITE_THIS]."



def summarize_global_citation_reuse(events: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize recurrence by group size, keeping context for human/LLM judgment."""
    by_group = defaultdict(list)
    for event in events:
        by_group[tuple(event["citation_indices"])].append(event)

    def normalized_proposition(event):
        # The existing citation-clause extractor can truncate long strings. A
        # shared prefix is insufficient to establish even a textual match.
        claim = event["claim_text"]
        if not claim or claim.endswith(("...", "…")):
            return ""
        return " ".join(claim.casefold().split()).rstrip(".!?。！？").strip()

    def excerpt(event):
        return {
            "event_id": event["event_id"],
            "section": event["section"],
            "extraction_unit": event["extraction_unit"],
            "text": event["claim_text"],
            "previous_sentence": event["previous_sentence"],
            "next_sentence": event["next_sentence"],
        }

    def summarize_group(group, group_events):
        sections = defaultdict(list)
        propositions = defaultdict(list)
        for event in group_events:
            sections[event["section"]].append(event)
            key = normalized_proposition(event)
            if key:
                propositions[key].append(event)
        beyond_first = sum(len(matches) - 1 for matches in propositions.values())
        return {
            "citation_indices": list(group),
            "num_occurrences": len(group_events),
            "num_sections": len(sections),
            "num_same_normalized_proposition_occurrences_beyond_first": beyond_first,
            "_sections": sections,
            "_propositions": propositions,
        }

    def pair_examples(item):
        sections, propositions = item["_sections"], item["_propositions"]
        examples = []
        section_groups = list(sections.values())
        if len(section_groups) > 1:
            examples.append(("cross_section", section_groups[0][0], section_groups[1][0]))
        within = next((values for values in section_groups if len(values) > 1), None)
        if within:
            examples.append(("within_section", within[0], within[1]))
        identical = next((values for values in propositions.values() if len(values) > 1), None)
        if identical:
            examples.append(("same_normalized_extracted_text", identical[0], identical[1]))
        different_text = list(propositions.values())
        if len(different_text) > 1:
            examples.append(("different_normalized_extracted_text", different_text[0][0], different_text[1][0]))
        pairs = {}
        for reason, a, b in examples:
            key = tuple(sorted((a["event_id"], b["event_id"])))
            pair = pairs.setdefault(key, {"selection_reason": [], "contexts": [excerpt(a), excerpt(b)]})
            pair["selection_reason"].append(reason)
        return list(pairs.values())

    result = {}
    for scope in ("singleton", "multi"):
        subset = [
            (group, members) for group, members in by_group.items()
            if (len(group) == 1) == (scope == "singleton")
        ]
        total = sum(len(members) for _, members in subset)
        repeated = [summarize_group(group, members) for group, members in subset if len(members) > 1]
        repeated.sort(key=lambda item: (-item["num_occurrences"], -item["num_sections"], item["citation_indices"]))
        involved = sum(item["num_occurrences"] for item in repeated)
        repeats = involved - len(repeated)
        lexical_repeats = sum(item["num_same_normalized_proposition_occurrences_beyond_first"] for item in repeated)
        # Select both cross-section reuse and within-section reuse when present.
        # Include an exact-text example when available, as well as common groups.
        selected = []
        selectors = (
            lambda item: item["num_sections"] > 1,
            lambda item: item["num_sections"] < item["num_occurrences"],
            lambda item: item["num_same_normalized_proposition_occurrences_beyond_first"] > 0,
        )
        for select in selectors:
            match = next((item for item in repeated if select(item)), None)
            if match is not None and match not in selected:
                selected.append(match)
        for item in repeated:
            if len(selected) >= 5:
                break
            if item not in selected:
                selected.append(item)
        result[scope] = {
            "num_events": total,
            "num_distinct_groups": len(subset),
            "num_recurring_groups": len(repeated),
            "num_events_in_recurring_groups_including_first": involved,
            "fraction_of_scope_events_in_recurring_groups_including_first": round(involved / total, 4) if total else None,
            "num_repeat_events_beyond_first": repeats,
            "fraction_of_scope_events_beyond_first": round(repeats / total, 4) if total else None,
            "num_same_normalized_proposition_occurrences_beyond_first": lexical_repeats,
            "representative_recurring_groups": [
                {**{k: v for k, v in item.items() if not k.startswith("_")}, "context_pairs": pair_examples(item)}
                for item in selected
            ],
        }
    result["interpretation"] = (
        "Each group is an order-independent set of citation indices. Denominators are all cited events in each scope. "
        "Same-normalized-proposition counts measure exact string recurrence within a group after citation removal, "
        "case folding, whitespace normalization and terminal punctuation trimming; truncated clauses are excluded. "
        "This is a lexical indicator, not a count of semantic redundancies. Paired excerpts are illustrative; "
        "assess whether reuse across or within sections introduces a new claim, function or comparison."
    )
    return result


def build_balance_audit(events, sample_limit=16):
    """Sample later paper mentions uniformly, including reuse in different citation groups."""
    by_reference = defaultdict(list)
    by_section = defaultdict(list)
    later = []
    for event in events:
        by_section[event["section"]].append(event)
        for ref in event["citation_indices"]:
            history = by_reference[ref]
            if history:
                later.append((ref, len(history), event))
            history.append(event)

    # Use a private RNG; independent of the semantic-claim sample and its budgets.
    positions = sorted(random.Random(BSC_SAMPLING_SEED).sample(range(len(later)), min(sample_limit, len(later))))
    contexts = {}

    def record(event):
        key = event["event_id"]
        if key not in contexts:
            contexts[key] = {k: event[k] for k in ("section", "citation_indices", "claim_text",
                                                   "previous_sentence", "next_sentence")}
            contexts[key]["sentence"] = event["sentence"]
        return key

    draw = []
    for i in positions:
        ref, earlier_count, event = later[i]
        draw.append({"id": event["event_id"] + "/" + ref, "reference": ref, "current": record(event),
                     "earlier": [record(item) for item in by_reference[ref][:earlier_count]]})
    # Spread the illustrative breadth evidence over cited sections in document order.
    sections = list(by_section)
    selected = sections if len(sections) <= 4 else [sections[round(i * (len(sections)-1)/3)] for i in range(4)]
    threads = []
    for section in selected:
        items = by_section[section]
        threads.append({"section": section, "distinct_references": len({r for e in items for r in e["citation_indices"]}),
                        "examples": [record(items[i]) for i in sorted({len(items)//3, 2*len(items)//3})]})
    top = sorted((len(v) for v in by_reference.values()), reverse=True)[:5]
    mentions = sum(map(len, by_reference.values()))
    return {"unit": "one numbered reference in one later cited proposition; body prose",
            "sampling_seed": BSC_SAMPLING_SEED, "sample_limit": sample_limit,
            "unique_references": len(by_reference), "total_mentions": mentions,
            "top_five_mentions": sum(top), "top_five_share": sum(top) / mentions if mentions else None,
            "eligible_reuses": len(later), "draw": draw, "contexts": contexts, "thread_examples": threads}


def extract_global_citation_distribution(
    survey_md_text: str,
    method: str = "",
) -> Dict[str, Any]:
    """Summarize supported body citation markers without using ref.json."""
    events: List[Dict[str, Any]] = []
    current_section = "Untitled"
    paragraph_section = current_section
    paragraph_lines: List[str] = []
    body_sections = set()
    in_code = False
    in_html_table = False
    skipped = {"table": 0, "code": 0, "caption": 0, "reference_entry": 0}
    syntax_counts: Counter[str] = Counter()

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if not paragraph_lines:
            return
        paragraph = " ".join(paragraph_lines)
        paragraph_lines = []
        body_sections.add(paragraph_section)
        sentences, _, _ = attach_standalone_citation_sentences(split_sentences(paragraph))
        for sentence_index, raw_sentence in enumerate(sentences):
            syntax_counts["separated_range_events"] += len(SEPARATED_CITATION_RANGE_RE.findall(raw_sentence))
            sentence = normalize_numeric_citation_syntax(raw_sentence)
            clause_groups: List[Dict[str, Any]] = []
            for indices, citation_start, citation_end, citation_style in iter_global_citation_matches(sentence):
                if citation_style.startswith("numeric_"):
                    syntax_counts["numeric_bracket_events"] += 1
                    if citation_style == "numeric_semicolon":
                        syntax_counts["semicolon_group_events"] += 1
                elif citation_style == "unicode_source":
                    syntax_counts["unicode_source_citation_events"] += 1
                clause_text, scope = extract_citation_attached_clause(sentence, citation_start, citation_end)
                if not clause_text or not has_evaluable_claim_text(clause_text):
                    continue
                target = None
                for existing in clause_groups:
                    if existing["scope"] == scope and clauses_are_similar(existing["clause_text"], clause_text):
                        target = existing
                        break
                if target is None:
                    target = {"clause_text": clause_text, "scope": scope, "citation_indices": []}
                    clause_groups.append(target)
                for citation_index in indices:
                    if citation_index not in target["citation_indices"]:
                        target["citation_indices"].append(citation_index)
            for group in clause_groups:
                # Brackets attached to the same proposition have already been merged
                # within this sentence. Separate occurrences in the manuscript
                # must survive, including exact repeats in the same section.
                citation_indices = sorted(set(group["citation_indices"]),
                                          key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
                events.append(
                    {
                        "section": paragraph_section,
                        "citation_indices": citation_indices,
                        "group_size": len(citation_indices),
                        "sentence": clean_sentence(sentence, 1100),
                        "claim_text": group["clause_text"],
                        "event_id": f"global-{len(events) + 1:05d}",
                        "extraction_unit": group["scope"],
                        "previous_sentence": clean_sentence(sentences[sentence_index - 1], 180) if sentence_index else "",
                        "next_sentence": clean_sentence(sentences[sentence_index + 1], 180) if sentence_index + 1 < len(sentences) else "",
                    }
                )

    for raw_line in survey_md_text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            if in_code and has_supported_citation_marker(stripped):
                skipped["code"] += 1
            flush_paragraph()
            in_code = not in_code
            continue
        if in_code:
            if has_supported_citation_marker(stripped):
                skipped["code"] += 1
            continue
        if is_reference_entry_line(stripped):
            flush_paragraph()
            skipped["reference_entry"] += 1
            continue
        if re.search(r"<table\b", stripped, flags=re.I):
            flush_paragraph()
            if has_supported_citation_marker(stripped):
                skipped["table"] += 1
            if not re.search(r"</table>", stripped, flags=re.I):
                in_html_table = True
            continue
        if in_html_table:
            if has_supported_citation_marker(stripped):
                skipped["table"] += 1
            if re.search(r"</table>", stripped, flags=re.I):
                in_html_table = False
            continue
        if is_table_line(stripped):
            flush_paragraph()
            if has_supported_citation_marker(stripped):
                skipped["table"] += 1
            continue
        if re.match(r"^(figure|fig\.|table)\s+\d+\b", stripped, flags=re.I):
            if has_supported_citation_marker(stripped):
                skipped["caption"] += 1
            continue
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", stripped)
        if heading:
            flush_paragraph()
            title = clean_sentence(heading.group(2), 180)
            current_section = title or current_section
            if re.fullmatch(r"references|bibliography", current_section, flags=re.I):
                current_section = "References"
            continue
        if re.fullmatch(r"references|bibliography", stripped, flags=re.I):
            flush_paragraph()
            current_section = "References"
            continue
        if current_section == "References":
            continue
        if not stripped:
            flush_paragraph()
            continue
        if not paragraph_lines:
            paragraph_section = current_section
        paragraph_lines.append(stripped)
    flush_paragraph()

    citation_use: Dict[str, Dict[str, Any]] = {}
    section_claims = Counter()
    section_mentions = Counter()
    section_unique: Dict[str, set] = defaultdict(set)
    group_use: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    group_sizes: List[int] = []
    for event in events:
        section = event["section"]
        indices = event["citation_indices"]
        section_claims[section] += 1
        section_mentions[section] += len(indices)
        section_unique[section].update(indices)
        group_sizes.append(len(indices))
        group_key = tuple(indices)
        group_info = group_use.setdefault(group_key, {"count": 0, "sections": set()})
        group_info["count"] += 1
        group_info["sections"].add(section)
        for citation_index in indices:
            info = citation_use.setdefault(citation_index, {"count": 0, "sections": set()})
            info["count"] += 1
            info["sections"].add(section)

    total_mentions = sum(info["count"] for info in citation_use.values())
    sorted_use = sorted(
        citation_use.items(),
        key=lambda item: (-item[1]["count"], (0, int(item[0])) if item[0].isdigit() else (1, item[0])),
    )
    top_reused = [
        {
            "citation_index": citation_index,
            "num_claims": info["count"],
            "num_sections": len(info["sections"]),
        }
        for citation_index, info in sorted_use[:20]
    ]
    repeated_groups = [
        {
            "citation_indices": list(group),
            "num_occurrences": info["count"],
            "num_sections": len(info["sections"]),
        }
        for group, info in group_use.items()
        if info["count"] > 1
    ]
    repeated_groups.sort(key=lambda item: (-item["num_occurrences"], -len(item["citation_indices"]), item["citation_indices"]))
    repeated_group_claims = sum(info["count"] for info in group_use.values() if info["count"] > 1)
    largest_groups = sorted(events, key=lambda event: (-event["group_size"], event["section"], event["citation_indices"]))[:10]
    group_balance = citation_group_balance_stats(group_sizes, max_group_size=15)
    sections_with_citations = set(section_claims)
    total_sections = len(body_sections)

    return {
        "balance_audit": build_balance_audit(events),
        "scope": "all supported citation markers parsed from the Markdown body; independent of ref.json and evidence cards",
        "citation_syntax_counts": dict(sorted(syntax_counts.items())),
        "total_body_sections": total_sections,
        "sections_with_citations": len(sections_with_citations),
        "section_citation_coverage_ratio": round(len(sections_with_citations) / max(1, total_sections), 4),
        "total_cited_claims": len(events),
        "total_citation_mentions": total_mentions,
        "num_unique_citation_indices": len(citation_use),
        "single_citation_claims": sum(1 for size in group_sizes if size == 1),
        "multi_citation_claims": sum(1 for size in group_sizes if size > 1),
        "multi_citation_claim_ratio": round(sum(1 for size in group_sizes if size > 1) / max(1, len(group_sizes)), 4),
        "citation_group_size_distribution": dict(sorted(Counter(group_size_bin(size) for size in group_sizes).items())),
        "avg_citation_group_size": group_balance["avg_citation_group_size_all"],
        "max_citation_group_size": group_balance["max_citation_group_size_observed"],
        "large_citation_group_ratio": group_balance["large_citation_group_ratio_all"],
        "oversized_citation_group_ratio": group_balance["oversized_citation_group_ratio_all"],
        "top_1_citation_mention_share": round((sorted_use[0][1]["count"] if sorted_use else 0) / max(1, total_mentions), 4),
        "top_5_citation_mention_share": round(sum(info["count"] for _, info in sorted_use[:5]) / max(1, total_mentions), 4),
        "num_repeated_exact_citation_groups": len(repeated_groups),
        "repeated_exact_group_claim_ratio": round(repeated_group_claims / max(1, len(events)), 4),
        "cited_claims_per_section": dict(sorted(section_claims.items())),
        "citation_mentions_per_section": dict(sorted(section_mentions.items())),
        "unique_citations_per_section": dict(sorted((section, len(indices)) for section, indices in section_unique.items())),
        "top_reused_citations": top_reused,
        "top_repeated_exact_citation_groups": repeated_groups[:10],
        "reuse_by_group_scope": summarize_global_citation_reuse(events),
        "largest_citation_groups": [{k: v for k, v in e.items() if k != "sentence"} for e in largest_groups],
        "skipped_non_body_citation_lines": skipped,
    }


def extract_claim_contexts(
    survey_md_text: str,
    ref_map: Dict[str, str],
    available_paper_ids: Iterable[str],
    topic_id: str,
    max_group_size: int = 15,
    method: str = "",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    available = set(available_paper_ids)
    claims: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {
        "table_citations_skipped": 0,
        "code_citations_skipped": 0,
        "caption_citations_skipped": 0,
        "oversized_citation_group_claims_skipped": 0,
        "citation_group_size_distribution_all": {},
        "claim_scope_distribution_all": {},
        "single_citation_claims": 0,
        "multi_citation_claims": 0,
        "num_clause_scope_claims": 0,
        "num_sentence_fallback_claims": 0,
        "gemini_bare_citations_detected": 0,
        "separated_range_citations_detected": 0,
        "semicolon_citation_groups_detected": 0,
        "standalone_citation_sentences_attached": 0,
        "citation_only_sentences_skipped": 0,
        "reference_entry_lines_skipped": 0,
        "low_information_claims_skipped": 0,
        "citation_group_sizes_all": [],
        "max_group_size": max_group_size,
    }
    current_section = "Untitled"
    paragraph_lines: List[str] = []
    paragraph_section = current_section
    paragraph_id = 0
    sentence_id = 0
    position = 0
    in_code = False
    in_html_table = False
    # Count occurrences at the same unit as the whole-body distribution. Adjacent
    # marker fragments on one clause and duplicate indices inside that clause are merged.
    coverage = {
        "parsed_claims_by_stratum": {"single": 0, "group": 0},
        "complete_candidates_by_stratum": {"single": 0, "group": 0},
        "oversize_exclusions_by_stratum": {"single": 0, "group": 0},
        "closure_exclusions_by_stratum": {"single": 0, "group": 0},
        "partially_resolved_claims_excluded": 0,
        "fully_unresolved_claims_excluded": 0,
        "claims_missing_filtered_ref_mapping": 0,
        "claims_missing_evidence_card": 0,
        "unmapped_index_mentions": 0,
        "mapped_index_mentions_without_evidence_card": 0,
    }
    stats["citation_closure_coverage"] = coverage

    def add_group_size(size: int) -> None:
        key = group_size_bin(size)
        dist = stats.setdefault("citation_group_size_distribution_all", {})
        dist[key] = dist.get(key, 0) + 1
        sizes = stats.setdefault("citation_group_sizes_all", [])
        if isinstance(sizes, list):
            sizes.append(int(size))

    def add_scope(scope: str) -> None:
        dist = stats.setdefault("claim_scope_distribution_all", {})
        dist[scope] = dist.get(scope, 0) + 1
        if scope == "clause":
            stats["num_clause_scope_claims"] = stats.get("num_clause_scope_claims", 0) + 1
        elif scope == "sentence_fallback":
            stats["num_sentence_fallback_claims"] = stats.get("num_sentence_fallback_claims", 0) + 1

    def flush_paragraph() -> None:
        nonlocal paragraph_lines, paragraph_id, sentence_id, position
        if not paragraph_lines:
            return
        paragraph_id += 1
        paragraph = " ".join(paragraph_lines)
        paragraph_lines = []
        sentences, attached, citation_only_skipped = attach_standalone_citation_sentences(split_sentences(paragraph))
        stats["standalone_citation_sentences_attached"] += attached
        stats["citation_only_sentences_skipped"] += citation_only_skipped
        for sentence_no, raw_sentence in enumerate(sentences):
            sentence_id += 1
            stats["separated_range_citations_detected"] += len(SEPARATED_CITATION_RANGE_RE.findall(raw_sentence))
            sentence = normalize_numeric_citation_syntax(raw_sentence)
            # Collect visible members before consulting filtered references or the evidence bank.
            # Opaque source markers use their own namespace; a numeric sibling cannot cover them.
            matches = list(iter_global_citation_matches(sentence))
            if is_gemini_deep_research_method(method):
                # Bare integers are ambiguous. Retain the existing lexical and known-index
                # checks, including for a known reference that has no usable evidence card.
                for match in GEMINI_TRAILING_CITATION_RE.finditer(sentence):
                    idx = probable_gemini_bare_citation_index(sentence, match, ref_map, ref_map.values())
                    if idx:
                        matches.append(([idx], match.start("num"), match.end("num"), "gemini_bare"))
                matches.sort(key=lambda item: item[1])
            if not matches:
                continue
            clause_groups: List[Dict[str, Any]] = []
            for indices, citation_start, citation_end, citation_style in matches:
                if citation_style == "gemini_bare":
                    stats["gemini_bare_citations_detected"] += 1
                elif citation_style == "numeric_semicolon":
                    stats["semicolon_citation_groups_detected"] += 1
                clause_text, scope = extract_citation_attached_clause(sentence, citation_start, citation_end)
                if not clause_text:
                    continue
                target = None
                for existing in clause_groups:
                    if existing["scope"] == scope and clauses_are_similar(existing["clause_text"], clause_text):
                        target = existing
                        break
                if target is None:
                    target = {"clause_text": clause_text, "scope": scope, "citation_indices": []}
                    clause_groups.append(target)
                for idx in indices:
                    if idx not in target["citation_indices"]:
                        target["citation_indices"].append(idx)
            for clause in clause_groups:
                indices = clause["citation_indices"]
                if not indices:
                    continue
                if not has_evaluable_claim_text(clause["clause_text"]):
                    stats["low_information_claims_skipped"] += 1
                    continue
                group_size = len(indices)
                citation_mode = "single" if group_size == 1 else "group"
                coverage["parsed_claims_by_stratum"][citation_mode] += 1
                position += 1
                add_group_size(group_size)
                add_scope(clause["scope"])
                if group_size > max_group_size:
                    stats["oversized_citation_group_claims_skipped"] += 1
                    coverage["oversize_exclusions_by_stratum"][citation_mode] += 1
                    continue
                unmapped = [idx for idx in indices if not ref_map.get(idx)]
                missing_card = [idx for idx in indices if ref_map.get(idx) and ref_map[idx] not in available]
                if unmapped or missing_card:
                    coverage["closure_exclusions_by_stratum"][citation_mode] += 1
                    coverage["claims_missing_filtered_ref_mapping"] += bool(unmapped)
                    coverage["claims_missing_evidence_card"] += bool(missing_card)
                    coverage["unmapped_index_mentions"] += len(unmapped)
                    coverage["mapped_index_mentions_without_evidence_card"] += len(missing_card)
                    if len(unmapped) + len(missing_card) == group_size:
                        coverage["fully_unresolved_claims_excluded"] += 1
                    else:
                        coverage["partially_resolved_claims_excluded"] += 1
                    continue
                coverage["complete_candidates_by_stratum"][citation_mode] += 1
                citation_group = [
                    {"citation_index": idx, "paper_id": ref_map[idx], "evidence_ref_id": ""}
                    for idx in indices
                ]
                if citation_mode == "single":
                    stats["single_citation_claims"] += 1
                else:
                    stats["multi_citation_claims"] += 1
                claim_text = clean_sentence(clause["clause_text"], 700)
                claims.append(
                    {
                        "record_type": "bsc_claim_context",
                        "claim_id": f"{topic_id}-C{position:04d}",
                        "citation_mode": citation_mode,
                        "section_title": paragraph_section,
                        "marked_sentence": mark_clause_with_cite_this(claim_text),
                        "original_sentence_with_citations": raw_sentence,
                        "previous_sentence": clean_sentence(sentences[sentence_no-1], 400) if sentence_no else "",
                        "next_sentence": clean_sentence(sentences[sentence_no+1], 400) if sentence_no+1 < len(sentences) else "",
                        "citation_group": citation_group,
                        "citation_group_size": group_size,
                        "citation_scope": clause["scope"],
                        "claim_type": infer_claim_type(claim_text, paragraph_section),
                        "paragraph_id": paragraph_id,
                        "sentence_id": sentence_id,
                        "position": position,
                    }
                )

    for raw_line in survey_md_text.splitlines():
        line = raw_line.rstrip("\n")
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            if in_code and CITATION_BRACKET_RE.search(stripped):
                stats["code_citations_skipped"] += 1
            flush_paragraph()
            in_code = not in_code
            continue
        if in_code:
            if CITATION_BRACKET_RE.search(stripped):
                stats["code_citations_skipped"] += 1
            continue
        if is_reference_entry_line(stripped):
            flush_paragraph()
            stats["reference_entry_lines_skipped"] += 1
            continue
        if re.search(r"<table\b", stripped, flags=re.I):
            flush_paragraph()
            if CITATION_BRACKET_RE.search(stripped):
                stats["table_citations_skipped"] += 1
            if not re.search(r"</table>", stripped, flags=re.I):
                in_html_table = True
            continue
        if in_html_table:
            if CITATION_BRACKET_RE.search(stripped):
                stats["table_citations_skipped"] += 1
            if re.search(r"</table>", stripped, flags=re.I):
                in_html_table = False
            continue
        if is_table_line(stripped):
            flush_paragraph()
            if CITATION_BRACKET_RE.search(stripped):
                stats["table_citations_skipped"] += 1
            continue
        if re.match(r"^(figure|fig\.|table)\s+\d+\b", stripped, flags=re.I):
            if CITATION_BRACKET_RE.search(stripped):
                stats["caption_citations_skipped"] += 1
            continue
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", stripped)
        if heading:
            flush_paragraph()
            title = clean_sentence(heading.group(2), 180)
            current_section = title or current_section
            if re.fullmatch(r"references|bibliography", current_section, flags=re.I):
                current_section = "References"
            continue
        if re.fullmatch(r"references|bibliography", stripped, flags=re.I):
            flush_paragraph()
            current_section = "References"
            continue
        if current_section == "References":
            continue
        if not stripped:
            flush_paragraph()
            continue
        if not paragraph_lines:
            paragraph_section = current_section
        paragraph_lines.append(stripped)
    flush_paragraph()
    stats["total_cited_claim_candidates"] = len(claims)
    stats["claim_scope_distribution_all"] = dict(sorted(Counter(c.get("citation_scope", "unknown") for c in claims).items()))
    stats["num_clause_scope_claims"] = stats["claim_scope_distribution_all"].get("clause", 0)
    stats["num_sentence_fallback_claims"] = stats["claim_scope_distribution_all"].get("sentence_fallback", 0)
    return claims, stats

def evidence_completeness_for_claim(claim: Dict[str, Any], cards: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    counts = {
        "metadata_and_abstract": 0,
        "metadata_only": 0,
        "abstract_only": 0,
        "title_only": 0,
        "missing": 0,
        "insufficient": 0,
    }
    for paper_id in citation_group_paper_ids(claim):
        card = cards.get(paper_id)
        if not card:
            counts["missing"] += 1
            continue
        tier = evidence_tier_name(card)
        if tier in counts:
            counts[tier] += 1
        else:
            counts["insufficient"] += 1
    counts["num_papers"] = len(citation_group_paper_ids(claim))
    counts["tier"] = claim_evidence_tier(claim, cards)
    return counts


def claim_evidence_tier(claim: Dict[str, Any], cards: Dict[str, Dict[str, Any]]) -> str:
    ranks = []
    for paper_id in citation_group_paper_ids(claim):
        card = cards.get(paper_id)
        if not card or evidence_tier_rank(card) >= 4:
            return "has_missing_or_insufficient"
        ranks.append(evidence_tier_rank(card))
    if not ranks:
        return "has_missing_or_insufficient"
    if max(ranks) == 0:
        return "all_metadata_and_abstract"
    if any(r == 1 for r in ranks):
        return "mixed_with_metadata_only"
    if any(r == 2 for r in ranks):
        return "mixed_with_abstract_only"
    return "title_only_or_weak"


def claim_evidence_tier_rank(claim: Dict[str, Any], cards: Dict[str, Dict[str, Any]]) -> int:
    order = {
        "all_metadata_and_abstract": 0,
        "mixed_with_metadata_only": 1,
        "mixed_with_abstract_only": 2,
        "title_only_or_weak": 3,
        "has_missing_or_insufficient": 4,
    }
    return order.get(claim_evidence_tier(claim, cards), 4)


BSC_SAMPLING_SEED = 42


def sampled_claim_counts(claims: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    modes = Counter(c["citation_mode"] for c in claims)
    types = Counter(c.get("claim_type", "other") for c in claims)
    return {
        "num_selected_claims": len(claims),
        "selected_single_claims": modes["single"],
        "selected_multi_claims": modes["group"],
        "selected_other_claims": types["other"],
        "selected_other_claim_ratio": round(types["other"] / max(1, len(claims)), 4),
        "selected_group_size_distribution": dict(Counter(group_size_bin(len(c["citation_group"])) for c in claims)),
        "selected_claim_type_distribution": dict(types),
        "selected_claim_scope_distribution": dict(Counter(c.get("citation_scope", "unknown") for c in claims)),
    }


def select_claims_for_bsc(
    claim_candidates: List[Dict[str, Any]],
    cards: Dict[str, Dict[str, Any]],
    max_claim_records: int = 100,
    max_unique_papers: int = 100,
    max_single_claims: int = 50,
    max_multi_claims: int = 50,
    max_group_size: int = 15,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, Any]]:
    """Randomize within strata, interleave toward target quotas and retain citation closure."""
    if min(max_claim_records, max_unique_papers, max_single_claims, max_multi_claims, max_group_size) < 0:
        raise BSCError("Sampling budgets must be nonnegative")
    rng = random.Random(BSC_SAMPLING_SEED)
    pools: Dict[str, List[Dict[str, Any]]] = {"single": [], "group": []}
    stats = {"skipped_budget": 0, "skipped_missing_or_insufficient": 0, "skipped_group_size": 0}
    seen_ids = set()
    for claim in claim_candidates:
        claim_id = claim.get("claim_id")
        if not claim_id or claim_id in seen_ids:
            raise BSCError(f"Missing or duplicated candidate claim ID: {claim_id!r}")
        seen_ids.add(claim_id)
        mode = claim["citation_mode"]
        size = len(claim["citation_group"])
        if mode not in pools or mode != ("single" if size == 1 else "group"):
            raise BSCError(f"Inconsistent citation mode for {claim_id}")
        if size > max_group_size:
            stats["skipped_group_size"] += 1
            continue
        if not size or claim_evidence_tier_rank(claim, cards) >= 4:
            stats["skipped_missing_or_insufficient"] += 1
            continue
        pools[mode].append(claim)
    eligible = {mode: len(pool) for mode, pool in pools.items()}
    for pool in pools.values():
        pool.sort(key=lambda c: c["claim_id"])
        rng.shuffle(pool)

    # A group quota is a hard maximum. Single-citation records can fill unused slots.
    targets = {"single": max_single_claims, "group": max_multi_claims}
    counts = {"single": 0, "group": 0}
    bank = set()
    selected = []
    while len(selected) < max_claim_records:
        available = [m for m in pools if pools[m] and counts[m] < targets[m]]
        if available:
            rng.shuffle(available)  # seeded tie-break, without always starting with groups
            mode = min(available, key=lambda m: (counts[m] + 0.5) / targets[m])
        elif pools["single"]:
            mode = "single"
        else:
            break
        claim = pools[mode].pop()
        ids = set(citation_group_paper_ids(claim))
        if len(bank | ids) > max_unique_papers:
            stats["skipped_budget"] += 1
            continue
        bank.update(ids)
        counts[mode] += 1
        selected.append({**claim, "evidence_completeness": evidence_completeness_for_claim(claim, cards)})

    stats.update(sampled_claim_counts(selected))
    stats.update({
        "sampling_seed": BSC_SAMPLING_SEED,
        "eligible_stratum_counts": eligible,
        "num_selected_papers": len(bank),
        "num_single_backfill_claims": max(0, counts["single"] - max_single_claims),
        "multi_claim_shortfall": max(0, max_multi_claims - counts["group"]),
        "max_single_claims": max_single_claims,
        "max_multi_claims": max_multi_claims,
        "max_group_size": max_group_size,
    })
    return selected, sorted(bank), stats


def build_evidence_card_bank(
    selected_paper_ids: Sequence[str],
    citation_index_by_paper: Dict[str, List[str]],
    cards: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    evidence_ref_id_by_paper: Dict[str, str] = {}
    papers = []
    for i, paper_id in enumerate(selected_paper_ids, start=1):
        evidence_ref_id = f"E{i:03d}"
        evidence_ref_id_by_paper[paper_id] = evidence_ref_id
        papers.append(
            {
                "evidence_ref_id": evidence_ref_id,
                "citation_indices": citation_index_by_paper.get(paper_id, []),
                "paper_id": paper_id,
                "title": cards[paper_id].get("title", ""),
                "evidence_tier": evidence_tier_name(cards[paper_id]),
                "evidence_card": compact_public_evidence_card(cards[paper_id]),
            }
        )
    return evidence_ref_id_by_paper, {"record_type": "evidence_card_bank", "num_papers": len(papers), "papers": papers}


def fill_claim_evidence_ref_ids(
    claims: Sequence[Dict[str, Any]],
    evidence_ref_id_by_paper: Dict[str, str],
    cards: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    filled = []
    for claim in claims:
        c = json.loads(json.dumps(claim, ensure_ascii=False))
        for key in list(c.keys()):
            if key.startswith("_"):
                c.pop(key, None)
        for key in (
            "paragraph_context",
            "claim_sentence",
            "section_path",
            "subsection_title",
            "selection_reason",
            "citation_evidence_preview",
        ):
            c.pop(key, None)
        for item in c.get("citation_group", []):
            paper_id = item.get("paper_id", "")
            item["evidence_ref_id"] = evidence_ref_id_by_paper.get(paper_id, "")
        filled.append(c)
    return filled


def build_balance_summary(
    selected_claims: Sequence[Dict[str, Any]],
    selected_paper_ids: Sequence[str],
    cards: Dict[str, Dict[str, Any]],
    all_claim_candidates: Sequence[Dict[str, Any]],
    claim_stats: Dict[str, Any],
    global_citation_distribution: Dict[str, Any],
) -> Dict[str, Any]:
    total_claims = len(all_claim_candidates)
    total_multi = sum(1 for c in all_claim_candidates if c.get("citation_mode") == "group")
    selected_total = len(selected_claims)
    selected_multi = sum(1 for c in selected_claims if c.get("citation_mode") == "group")
    selected_group_dist = Counter(group_size_bin(int(c.get("citation_group_size", 0))) for c in selected_claims)
    all_scope_dist = Counter(c.get("citation_scope", "unknown") for c in all_claim_candidates)
    selected_scope_dist = Counter(c.get("citation_scope", "unknown") for c in selected_claims)
    all_type_dist = Counter(c.get("claim_type", "other") for c in all_claim_candidates)
    selected_type_dist = Counter(c.get("claim_type", "other") for c in selected_claims)
    selected_other = selected_type_dist.get("other", 0)
    section_dist = Counter(c.get("section_title", "Untitled") for c in selected_claims)
    paper_use: Dict[str, Dict[str, Any]] = {}
    for claim in selected_claims:
        for paper_id in citation_group_paper_ids(claim):
            info = paper_use.setdefault(paper_id, {"sections": set(), "count": 0})
            info["count"] += 1
            info["sections"].add(claim.get("section_title", "Untitled"))
    top = []
    for paper_id, info in paper_use.items():
        top.append(
            {
                "paper_id": paper_id,
                "title": cards.get(paper_id, {}).get("title", ""),
                "num_selected_claim_contexts": info["count"],
                "num_sections_used": len(info["sections"]),
            }
        )
    top.sort(key=lambda x: (-x["num_selected_claim_contexts"], x["paper_id"]))
    balance_fields = claim_stats_balance_fields(claim_stats)
    return {
        "record_type": "balance_summary",
        "global_citation_distribution": global_citation_distribution,
        "total_cited_claim_candidates": len(all_claim_candidates),
        "total_single_citation_claims": sum(1 for c in all_claim_candidates if c.get("citation_mode") == "single"),
        "total_multi_citation_claims": total_multi,
        "multi_citation_claim_ratio_all": round(total_multi / max(1, total_claims), 4),
        "single_citation_claim_ratio_all": balance_fields["single_citation_claim_ratio_all"],
        "large_citation_group_ratio_all": balance_fields["large_citation_group_ratio_all"],
        "oversized_citation_group_ratio_all": balance_fields["oversized_citation_group_ratio_all"],
        "avg_citation_group_size_all": balance_fields["avg_citation_group_size_all"],
        "max_citation_group_size_observed": balance_fields["max_citation_group_size_observed"],
        "oversized_citation_group_claims_skipped": claim_stats.get("oversized_citation_group_claims_skipped", 0),
        "standalone_citation_sentences_attached": claim_stats.get("standalone_citation_sentences_attached", 0),
        "citation_only_sentences_skipped": claim_stats.get("citation_only_sentences_skipped", 0),
        "reference_entry_lines_skipped": claim_stats.get("reference_entry_lines_skipped", 0),
        "low_information_claims_skipped": claim_stats.get("low_information_claims_skipped", 0),
        "citation_closure_coverage": claim_stats.get("citation_closure_coverage", {}),
        "selected_claims": selected_total,
        "selected_single_citation_claims": sum(1 for c in selected_claims if c.get("citation_mode") == "single"),
        "selected_multi_citation_claims": selected_multi,
        "multi_citation_claim_ratio_selected": round(selected_multi / max(1, selected_total), 4),
        "num_unique_selected_papers": len(selected_paper_ids),
        "citation_group_size_distribution_all": claim_stats.get("citation_group_size_distribution_all", {}),
        "citation_group_size_distribution_selected": dict(sorted(selected_group_dist.items())),
        "claim_scope_distribution_all": dict(sorted(all_scope_dist.items())),
        "claim_scope_distribution_selected": dict(sorted(selected_scope_dist.items())),
        "num_clause_scope_claims": selected_scope_dist.get("clause", 0),
        "num_sentence_fallback_claims": selected_scope_dist.get("sentence_fallback", 0),
        "claim_type_distribution_all": dict(sorted(all_type_dist.items())),
        "claim_type_distribution_selected": dict(sorted(selected_type_dist.items())),
        "selected_other_claims": selected_other,
        "selected_other_claim_ratio": round(selected_other / max(1, selected_total), 4),
        "contexts_per_section_selected": dict(sorted(section_dist.items())),
        "top_reused_papers_selected": top[:20],
        "evidence_tier_counts_selected_papers": dict(sorted(Counter(evidence_tier_name(cards[pid]) for pid in selected_paper_ids).items())),
        "selection_notes": [
            "Random draws use separate single- and multi-citation strata. All mapped papers in a selected claim are retained; selected mode proportions are not population proportions.",
            "Citation groups larger than max_group_size are counted but excluded from the main evaluated claim sample.",
        ],
    }


def build_bsc_jsonl_records(
    method: str,
    topic_id: str,
    diagnostics: Dict[str, Any],
    selected_claims: Sequence[Dict[str, Any]],
    selected_paper_ids: Sequence[str],
    citation_index_by_paper: Dict[str, List[str]],
    cards: Dict[str, Dict[str, Any]],
    claim_stats: Dict[str, Any],
    selection_stats: Dict[str, Any],
    global_citation_distribution: Dict[str, Any],
    max_papers: int,
    max_claim_records: int,
    char_limit: int,
) -> List[Dict[str, Any]]:
    single_selected = sum(1 for c in selected_claims if c.get("citation_mode") == "single")
    multi_selected = sum(1 for c in selected_claims if c.get("citation_mode") == "group")
    total_claims = diagnostics.get("num_claim_candidates", 0)
    total_multi = diagnostics.get("num_multi_claim_candidates", 0)
    meta = {
        "record_type": "survey_meta",
        "method": method,
        "topic_id": topic_id,
        "metric": "BSC-v3",
        "evaluation_unit": "claim_context",
        "num_ref_entries": diagnostics.get("num_ref_entries", 0),
        "num_refs_after_year_filter": diagnostics.get("num_refs_after_year_filter", 0),
        "num_evidence_cards_built": diagnostics.get("num_evidence_cards_built", 0),
        "num_claim_candidates": diagnostics.get("num_claim_candidates", 0),
        "num_selected_claims": len(selected_claims),
        "num_selected_single_claims": single_selected,
        "num_selected_multi_claims": multi_selected,
        "multi_citation_claim_ratio_all": round(total_multi / max(1, total_claims), 4),
        "multi_citation_claim_ratio_selected": round(multi_selected / max(1, len(selected_claims)), 4),
        "claim_scope_distribution_all": diagnostics.get("claim_scope_distribution_all", {}),
        "claim_scope_distribution_selected": diagnostics.get("claim_scope_distribution_selected", {}),
        "num_clause_scope_claims": diagnostics.get("num_clause_scope_claims", 0),
        "num_sentence_fallback_claims": diagnostics.get("num_sentence_fallback_claims", 0),
        "num_selected_papers": len(selected_paper_ids),
        "num_global_cited_claims": global_citation_distribution.get("total_cited_claims", 0),
        "global_stratum_counts": {
            "single": global_citation_distribution.get("single_citation_claims", 0),
            "group": global_citation_distribution.get("multi_citation_claims", 0),
        },
        "num_global_unique_citation_indices": global_citation_distribution.get("num_unique_citation_indices", 0),
        "global_section_citation_coverage_ratio": global_citation_distribution.get("section_citation_coverage_ratio", 0.0),
        "max_papers": max_papers,
        "max_claim_records": max_claim_records,
        "jsonl_char_limit": char_limit,
        "truncated_to_char_limit": False,
        "sampling_policy": {
            "max_claim_records": max_claim_records,
            "max_unique_papers": max_papers,
            "target_single_citation_claims": selection_stats.get("max_single_claims", 50),
            "max_multi_citation_claims": selection_stats.get("max_multi_claims", 50),
            "single_backfill_when_multi_insufficient": True,
            "max_group_size": selection_stats.get("max_group_size", 15),
            "selection_strategy": "fixed-seed stratified random ordering by claim ID, interleaved by target; paper/character budgets can restrict inclusion",
            "sampling_seed": BSC_SAMPLING_SEED,
            "eligible_stratum_counts": selection_stats["eligible_stratum_counts"],
            "character_budget_policy": "longest fitting prefix of the stratified draw order",
        },
    }
    evidence_ref_id_by_paper, bank_record = build_evidence_card_bank(selected_paper_ids, citation_index_by_paper, cards)
    filled_claims = fill_claim_evidence_ref_ids(selected_claims, evidence_ref_id_by_paper, cards)
    balance = build_balance_summary(
        selected_claims,
        selected_paper_ids,
        cards,
        diagnostics.get("_claim_candidates", []),
        claim_stats,
        global_citation_distribution,
    )
    records: List[Dict[str, Any]] = [meta, bank_record]
    records.extend(filled_claims)
    records.append(balance)
    validate_claim_records(records, max_papers=max_papers, max_claim_records=max_claim_records, max_group_size=selection_stats.get("max_group_size", 15), max_single_claims=selection_stats.get("max_single_claims", 50), max_multi_claims=selection_stats.get("max_multi_claims", 50))
    return records


def serialize_jsonl(records: Sequence[Dict[str, Any]]) -> str:
    return "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in records) + "\n"


def validate_claim_records(records: Sequence[Dict[str, Any]], max_papers: int, max_claim_records: int, max_group_size: int, max_single_claims: int, max_multi_claims: int) -> None:
    banks = [r for r in records if r.get("record_type") == "evidence_card_bank"]
    if len(banks) != 1:
        raise BSCError("JSONL must contain exactly one evidence_card_bank record")
    bank_ids = {x.get("paper_id") for x in banks[0].get("papers", []) if x.get("paper_id")}
    claims = [r for r in records if r.get("record_type") == "bsc_claim_context"]
    used = set()
    if len(bank_ids) > max_papers:
        raise BSCError(f"Evidence bank exceeds max_papers: {len(bank_ids)} > {max_papers}")
    if len(claims) > max_claim_records:
        raise BSCError(f"Claim records exceed max_claim_records: {len(claims)} > {max_claim_records}")
    single_claims = sum(1 for c in claims if c.get("citation_mode") == "single")
    multi_claims = sum(1 for c in claims if c.get("citation_mode") == "group")
    if single_claims + multi_claims != len(claims):
        raise BSCError("Selected claims contain invalid citation_mode values")
    if multi_claims > max_multi_claims:
        raise BSCError("Selected multi-citation claims exceed quota")
    forbidden_claim_fields = {
        "paragraph_context",
        "claim_sentence",
        "section_path",
        "subsection_title",
        "selection_reason",
        "citation_evidence_preview",
    }
    for claim in claims:
        present_forbidden = forbidden_claim_fields.intersection(claim)
        if present_forbidden:
            raise BSCError(f"Claim {claim.get('claim_id')} contains redundant fields: {sorted(present_forbidden)}")
        if claim.get("citation_scope") not in {"clause", "sentence_fallback"}:
            raise BSCError(f"Invalid citation_scope in {claim.get('claim_id')}: {claim.get('citation_scope')}")
        if "[CITE_THIS]" not in claim.get("marked_sentence", ""):
            raise BSCError(f"Missing [CITE_THIS] in {claim.get('claim_id')}")
        if not has_evaluable_claim_text(claim.get("marked_sentence", "")):
            raise BSCError(f"Claim lacks evaluable text in {claim.get('claim_id')}")
        if not claim.get("original_sentence_with_citations"):
            raise BSCError(f"Missing original_sentence_with_citations in {claim.get('claim_id')}")
        group = claim.get("citation_group", [])
        if not group:
            raise BSCError(f"Empty citation group in {claim.get('claim_id')}")
        if claim.get("citation_group_size") != len(group):
            raise BSCError(f"Citation group size mismatch in {claim.get('claim_id')}")
        if len(group) > max_group_size:
            raise BSCError(f"Oversized selected claim {claim.get('claim_id')}")
        for item in group:
            paper_id = item.get("paper_id")
            used.add(paper_id)
            if paper_id not in bank_ids:
                raise BSCError(f"Claim {claim.get('claim_id')} references paper missing from evidence bank: {paper_id}")
            if not item.get("evidence_ref_id"):
                raise BSCError(f"Missing evidence_ref_id in {claim.get('claim_id')}")
        completeness = claim.get("evidence_completeness", {})
        if completeness.get("tier") == "has_missing_or_insufficient" or completeness.get("missing", 0) or completeness.get("insufficient", 0):
            raise BSCError(f"Selected claim has missing/insufficient evidence: {claim.get('claim_id')}")
    if used != bank_ids:
        raise BSCError(f"Evidence bank contains unused papers: {sorted(bank_ids - used)[:5]}")


def _rebuild_records_from_claims(records: List[Dict[str, Any]], claims: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    meta = dict(records[0])
    old_bank = next(r for r in records if r.get("record_type") == "evidence_card_bank")
    old_papers = {p["paper_id"]: p for p in old_bank.get("papers", [])}
    selected_ids = sorted({pid for c in claims for pid in citation_group_paper_ids(c)})
    ref_ids = {pid: f"E{i:03d}" for i, pid in enumerate(selected_ids, start=1)}
    papers = []
    for pid in selected_ids:
        paper = dict(old_papers[pid])
        paper["evidence_ref_id"] = ref_ids[pid]
        papers.append(paper)
    for claim in claims:
        for item in claim.get("citation_group", []):
            item["evidence_ref_id"] = ref_ids.get(item.get("paper_id"), "")
    meta["num_selected_claims"] = len(claims)
    meta["num_selected_single_claims"] = sum(1 for c in claims if c.get("citation_mode") == "single")
    meta["num_selected_multi_claims"] = sum(1 for c in claims if c.get("citation_mode") == "group")
    meta["multi_citation_claim_ratio_selected"] = round(
        meta["num_selected_multi_claims"] / max(1, meta["num_selected_claims"]), 4
    )
    meta["num_selected_papers"] = len(selected_ids)
    meta["truncated_to_char_limit"] = True
    bank_record = {"record_type": "evidence_card_bank", "num_papers": len(papers), "papers": papers}
    # Lightweight balance reconstruction for truncation.
    balance = next((r for r in records if r.get("record_type") == "balance_summary"), {"record_type": "balance_summary"})
    balance = dict(balance)
    balance["selected_claims"] = len(claims)
    balance["selected_single_citation_claims"] = sum(1 for c in claims if c.get("citation_mode") == "single")
    balance["selected_multi_citation_claims"] = sum(1 for c in claims if c.get("citation_mode") == "group")
    balance["multi_citation_claim_ratio_selected"] = round(
        balance["selected_multi_citation_claims"] / max(1, balance["selected_claims"]), 4
    )
    balance["num_unique_selected_papers"] = len(selected_ids)
    balance["citation_group_size_distribution_selected"] = dict(Counter(group_size_bin(int(c.get("citation_group_size", 0))) for c in claims))
    balance["claim_type_distribution_selected"] = dict(Counter(c.get("claim_type", "other") for c in claims))
    balance["selected_other_claims"] = balance["claim_type_distribution_selected"].get("other", 0)
    balance["selected_other_claim_ratio"] = round(balance["selected_other_claims"] / max(1, balance["selected_claims"]), 4)
    balance["contexts_per_section_selected"] = dict(Counter(c.get("section_title", "Untitled") for c in claims))

    scopes = Counter(c.get("citation_scope", "unknown") for c in claims)
    meta["claim_scope_distribution_selected"] = dict(scopes)
    meta["num_clause_scope_claims"] = scopes["clause"]
    meta["num_sentence_fallback_claims"] = scopes["sentence_fallback"]
    balance["claim_scope_distribution_selected"] = dict(scopes)
    balance["num_clause_scope_claims"] = scopes["clause"]
    balance["num_sentence_fallback_claims"] = scopes["sentence_fallback"]
    balance["evidence_tier_counts_selected_papers"] = dict(Counter(p["evidence_tier"] for p in papers))
    paper_mentions = Counter()
    paper_sections = defaultdict(set)
    for claim in claims:
        for pid in citation_group_paper_ids(claim):
            paper_mentions[pid] += 1
            paper_sections[pid].add(claim.get("section_title", "Untitled"))
    balance["top_reused_papers_selected"] = [
        {"paper_id": pid, "title": old_papers[pid].get("title", ""),
         "num_selected_claim_contexts": paper_mentions[pid], "num_sections_used": len(paper_sections[pid])}
        for pid in sorted(paper_mentions, key=lambda pid: (-paper_mentions[pid], pid))[:20]
    ]
    return [meta, bank_record] + claims + [balance]


def serialize_with_char_limit(
    records: List[Dict[str, Any]], char_limit: int,
    comparisons: Sequence[Dict[str, Any]] = (),
) -> Tuple[str, bool, List[Dict[str, Any]]]:
    working = json.loads(json.dumps(records, ensure_ascii=False))
    truncated = False
    while True:
        text = serialize_jsonl(working)
        if len(text) <= char_limit:
            if comparisons:
                add_comparison_passages(working, comparisons, char_limit)
                text = serialize_jsonl(working)
            return text, truncated, working
        truncated = True
        claims = [r for r in working if r.get("record_type") == "bsc_claim_context"]
        if not claims:
            raise BSCError(f"Cannot fit JSONL within char limit {char_limit}")
        # Preserve the stratified random draw order when payload size binds.
        claims.pop()
        working = _rebuild_records_from_claims(working, claims)

def _comparison_html_rows(block):
    """Align printed cells by their explicit spans and preserve original row numbers."""
    rows = []
    carry = {}
    header_rows = 1
    for raw in re.findall(r"<tr\b[^>]*>(.*?)</tr\s*>", block, re.I | re.S):
        cells = re.findall(r"<t([dh])\b([^>]*)>(.*?)</t\1\s*>", raw, re.I | re.S)
        if not cells:
            continue
        occupied = {col: value for col, (value, left) in carry.items()}
        carry = {col: (value, left - 1) for col, (value, left) in carry.items() if left > 1}
        col = 0
        printed = []
        first_row_depth = 1
        for tag, attrs, content in cells:
            spans = {}
            for name, value in re.findall(r"""\s(rowspan|colspan)\s*=\s*["']?(\d+)""", attrs, re.I):
                spans[name.lower()] = max(1, min(int(value[:4]), 128))
            height, width = spans.get("rowspan", 1), spans.get("colspan", 1)
            while any(i in occupied for i in range(col, col + width)):
                col += 1
            value = " ".join(unescape(re.sub(r"<[^>]+>", " ", content)).split())
            printed.append(value)
            for i in range(col, col + width):
                occupied[i] = value
                if height > 1:
                    carry[i] = (value, height - 1)
            col += width
            first_row_depth = max(first_row_depth, height)
        if not rows:
            header_rows = first_row_depth
        elif len(rows) == header_rows and all(tag.lower() == "h" for tag, _, _ in cells):
            header_rows += 1
        rows.append(([occupied.get(i, "") for i in range(max(occupied) + 1)], printed))
    if not rows:
        return [], []
    # Some PDFs encode a header cell as spanning into the first data row.
    # A printed citation in that row is direct evidence it belongs to the data.
    for i in range(1, min(header_rows, len(rows))):
        if has_supported_citation_marker(" ".join(rows[i][1])):
            header_rows = i
            break
    headers = [grid for grid, _ in rows[:header_rows]]
    width = max(map(len, headers))
    columns = []
    for i in range(width):
        labels = list(dict.fromkeys(row[i] for row in headers if i < len(row) and row[i]))
        columns.append(" / ".join(labels))
    return columns, [(i, grid, printed) for i, (grid, printed) in enumerate(rows[header_rows:], header_rows)]


def comparison_passages(markdown: str) -> List[Dict[str, Any]]:
    """Compact, evenly spaced comparison evidence, separate from single/group claim counts."""
    def spaced(items, cap):
        if len(items) <= cap:
            return items
        return [items[round(i * (len(items) - 1) / (cap - 1))] for i in range(cap)]

    table_pattern = r"<table\b[^>]*>.*?</table\s*>"
    body = re.split(r"(?im)^\s*(?:#{1,6}\s*)?(?:\d+[.)]?\s+)?(?:references|bibliography|works cited)\s*$", markdown, maxsplit=1)[0]
    body = re.sub(r"(?ms)^\s*(`{3,}|~{3,})[^\n]*\n.*?^\s*\1\s*$", "", body)
    blocks = re.split(r"\n[ \t]*\n", re.sub(table_pattern, lambda match: "\n\n" + match[0] + "\n\n", body, flags=re.I | re.S))
    multi_paper_text = []
    cited_tables = []
    section = ""
    preceding = ""
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if block.startswith("#") and "\n" not in block:
            section = block.lstrip("# ").strip()
            preceding = ""
            continue
        html = bool(re.match(r"<table\b", block, re.I))
        lines = block.splitlines()
        pipe_table = len(lines) >= 3 and bool(re.fullmatch(r"[\s|:\-]+", lines[1])) and "|" in lines[1]
        if html or pipe_table:
            if html:
                header, data = _comparison_html_rows(block)
            else:
                rows = [[s.strip() for s in line.strip().strip("|").split("|")] for line in [lines[0], *lines[2:]]]
                header = rows[0]
                data = [(i, row, row) for i, row in enumerate(rows[1:], 1)]
            # An inherited cell can supply the other axis of a comparison.
            # Only printed citation markers establish eligibility for this row.
            cited_rows = [(i, row, printed) for i, row, printed in data
                          if (len(printed) > 1 or len(set(row) - {""}) > 1)
                          and has_supported_citation_marker(" ".join(printed))]
            eligible = [(i, row) for i, row, _ in cited_rows]
            unique_ids = {idx for _, _, printed in cited_rows
                          for ids, *_ in iter_global_citation_matches(normalize_numeric_citation_syntax(" ".join(printed))) for idx in ids}
            if len(eligible) >= 2 and len(unique_ids) >= 2:
                cited_tables.append({"type": "table", "section": section[:160], "caption_or_preceding_text": preceding[-340:],
                    "columns": [v[:85] for v in header[:14]], "cited_row_count": len(eligible),
                    "sampled_rows": [{"row": i, "cells": [v[:190] for v in row[:14]]} for i, row in spaced(eligible, 4)]})
            preceding = ""
            continue
        text = " ".join(block.split())
        if len(text) >= 100 and not text.startswith(("![", "<", "|")):
            sentences = split_sentences(text)
            for i in range(0, len(sentences), 3):
                window = " ".join(sentences[i:i+3])
                groups = iter_global_citation_matches(normalize_numeric_citation_syntax(window))
                if len({idx for ids, *_ in groups for idx in ids}) >= 2:
                    snippet = window[:1800]
                    if len({idx for ids, *_ in iter_global_citation_matches(normalize_numeric_citation_syntax(snippet)) for idx in ids}) >= 2:
                        multi_paper_text.append({"type": "prose", "section": section[:160], "text": snippet})
        preceding = text
    result = []
    prose, tables = spaced(multi_paper_text, 8), spaced(cited_tables, 5)
    for i in range(max(len(prose), len(tables))):
        if i < len(prose):
            result.append(prose[i])
        if i < len(tables):
            result.append(tables[i])
    return result


def add_comparison_passages(records, passages, char_limit):
    """Use spare space only: existing semantic samples and distribution stay intact."""
    if not passages:
        return
    size = len(serialize_jsonl(records))
    retained = []
    summary = records[-1]
    previous = len(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
    for item in passages:
        proposed = dict(summary, comparison_passages=retained + [item])
        if size + len(json.dumps(proposed, ensure_ascii=False, separators=(",", ":"))) - previous <= char_limit:
            retained.append(item)
    if retained:
        summary["comparison_passages"] = retained


def ref_path_for(args: argparse.Namespace, topic_id: str) -> Path:
    return Path(args.ref_input_root) / args.method / f"ref_{topic_id}.json"


def md_path_for(args: argparse.Namespace, topic_id: str) -> Path:
    return Path(args.md_cache_root) / args.method / "md" / f"{topic_id}.md"


def jsonl_path_for(args: argparse.Namespace, topic_id: str) -> Path:
    root = getattr(args, "evidence_root", None)
    if root:
        return Path(root) / args.method / "inputs" / topic_id / "bsc_evidence.jsonl"
    return Path(args.md_cache_root) / args.method / "ref" / f"{topic_id}.jsonl"


def topic_ids_for_all(args: argparse.Namespace) -> List[str]:
    root = Path(args.ref_input_root) / args.method
    ids = []
    for p in sorted(root.glob("ref_*.json")):
        m = re.fullmatch(r"ref_(\d{3})\.json", p.name)
        if m:
            ids.append(m.group(1))
    return ids


def build_topic_jsonl(args: argparse.Namespace, topic_id: str) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]]]:
    ref_path = ref_path_for(args, topic_id)
    md_path = md_path_for(args, topic_id)
    jsonl_path = jsonl_path_for(args, topic_id)
    if not ref_path.is_file():
        raise BSCError(f"Missing ref file: {ref_path}")
    if not md_path.is_file():
        raise BSCError(f"Missing markdown file: {md_path}")
    if jsonl_path.exists() and not args.overwrite:
        raise BSCError(f"JSONL exists; pass --overwrite: {jsonl_path}")

    ref_map = load_ref_map(ref_path)
    filtered_ref_map, year_stats = filter_ref_map_by_year(ref_map)
    citation_index_by_paper: Dict[str, List[str]] = defaultdict(list)
    for idx, paper_id in filtered_ref_map.items():
        citation_index_by_paper[paper_id].append(idx)
    for idxs in citation_index_by_paper.values():
        idxs.sort(key=lambda x: int(x) if x.isdigit() else x)

    metadata_root = Path(args.metadata_root)
    mineru_root = Path(args.mineru_root).expanduser().resolve()
    cards: Dict[str, Dict[str, Any]] = {}
    missing_metadata = 0
    metadata_load_failed = 0
    missing_abstract = 0
    missing_mineru_md = 0
    missing_title = 0
    skipped_no_evidence = 0

    for paper_id in sorted(set(filtered_ref_map.values())):
        metadata, metadata_path = load_metadata(paper_id, metadata_root)
        has_metadata = metadata is not None
        if metadata is None:
            if metadata_path is None:
                missing_metadata += 1
            else:
                metadata_load_failed += 1
            metadata = {}
        md_candidate = resolve_bsc_source(paper_id, metadata_path, metadata, mineru_root, roots=(mineru_root,))
        abstract = ""
        title_from_md = ""
        if md_candidate and md_candidate.is_file():
            md_text = read_text(md_candidate)
            abstract = extract_abstract_from_md(md_text, int(args.abstract_max_chars))
            title_from_md = extract_title_from_md(md_text)
        else:
            missing_mineru_md += 1
        if not abstract:
            missing_abstract += 1
        card = build_evidence_card(
            paper_id,
            metadata,
            abstract,
            title_override=title_from_md,
            has_metadata=has_metadata,
        )
        if not card.get("_has_title"):
            missing_title += 1
        if evidence_tier_rank(card) >= 4:
            skipped_no_evidence += 1
            continue
        card["_source_path"] = str(md_candidate) if md_candidate else None
        cards[paper_id] = card

    survey_md = read_text(md_path)
    global_citation_distribution = extract_global_citation_distribution(survey_md, method=args.method)
    claim_candidates, claim_stats = extract_claim_contexts(
        survey_md,
        filtered_ref_map,
        cards.keys(),
        topic_id,
        max_group_size=int(args.max_group_size),
        method=args.method,
    )
    selected_claims, selected_paper_ids, selection_stats = select_claims_for_bsc(
        claim_candidates,
        cards,
        max_claim_records=int(args.max_claim_records),
        max_unique_papers=int(args.max_papers),
        max_single_claims=int(args.max_single_claims),
        max_multi_claims=int(args.max_multi_claims),
        max_group_size=int(args.max_group_size),
    )
    selection_stats["max_single_claims"] = int(args.max_single_claims)
    selection_stats["max_multi_claims"] = int(args.max_multi_claims)
    selection_stats["max_group_size"] = int(args.max_group_size)

    group_size_all = claim_stats.get("citation_group_size_distribution_all", {})
    group_size_selected = dict(Counter(group_size_bin(int(c.get("citation_group_size", 0))) for c in selected_claims))
    claim_scope_distribution_all = dict(sorted(Counter(c.get("citation_scope", "unknown") for c in claim_candidates).items()))
    claim_scope_distribution_selected = dict(sorted(Counter(c.get("citation_scope", "unknown") for c in selected_claims).items()))
    claim_type_distribution_all = dict(sorted(Counter(c.get("claim_type", "other") for c in claim_candidates).items()))
    claim_type_distribution_selected = dict(sorted(Counter(c.get("claim_type", "other") for c in selected_claims).items()))
    selected_other_claims = claim_type_distribution_selected.get("other", 0)
    balance_fields_all = claim_stats_balance_fields(claim_stats)
    total_claim_candidates = len(claim_candidates)
    total_multi_claim_candidates = sum(1 for c in claim_candidates if c.get("citation_mode") == "group")
    selected_multi_claims = sum(1 for c in selected_claims if c.get("citation_mode") == "group")
    evidence_tier_counts = Counter(evidence_tier_name(card) for card in cards.values())
    selected_evidence_tier_counts = Counter(evidence_tier_name(cards[pid]) for pid in selected_paper_ids)

    diagnostics = {
        "num_ref_entries": len(ref_map),
        "num_refs_after_year_filter": len(filtered_ref_map),
        "num_unique_refs_after_year_filter": len(set(filtered_ref_map.values())),
        "num_evidence_cards_built": len(cards),
        "num_claim_candidates": total_claim_candidates,
        "num_single_claim_candidates": sum(1 for c in claim_candidates if c.get("citation_mode") == "single"),
        "num_multi_claim_candidates": total_multi_claim_candidates,
        "multi_citation_claim_ratio_all": round(total_multi_claim_candidates / max(1, total_claim_candidates), 4),
        "single_citation_claim_ratio_all": balance_fields_all["single_citation_claim_ratio_all"],
        "large_citation_group_ratio_all": balance_fields_all["large_citation_group_ratio_all"],
        "oversized_citation_group_ratio_all": balance_fields_all["oversized_citation_group_ratio_all"],
        "avg_citation_group_size_all": balance_fields_all["avg_citation_group_size_all"],
        "max_citation_group_size_observed": balance_fields_all["max_citation_group_size_observed"],
        "multi_citation_claim_ratio_selected": round(selected_multi_claims / max(1, len(selected_claims)), 4),
        "num_selected_claims_considered": len(selected_claims),
        "num_selected_single_claims": sum(1 for c in selected_claims if c.get("citation_mode") == "single"),
        "num_selected_multi_claims": selected_multi_claims,
        "num_selected_papers_considered": len(selected_paper_ids),
        "num_contexts_considered": len(selected_claims),
        "claim_group_size_distribution_all": group_size_all,
        "claim_group_size_distribution_selected": group_size_selected,
        "claim_scope_distribution_all": claim_scope_distribution_all,
        "claim_scope_distribution_selected": claim_scope_distribution_selected,
        "num_clause_scope_claims": claim_scope_distribution_selected.get("clause", 0),
        "num_sentence_fallback_claims": claim_scope_distribution_selected.get("sentence_fallback", 0),
        "claim_type_distribution_all": claim_type_distribution_all,
        "claim_type_distribution_selected": claim_type_distribution_selected,
        "selected_other_claims": selected_other_claims,
        "selected_other_claim_ratio": round(selected_other_claims / max(1, len(selected_claims)), 4),
        "num_oversized_group_claims_skipped": claim_stats.get("oversized_citation_group_claims_skipped", 0),
        "selection_stats": selection_stats,
        "num_missing_metadata": missing_metadata,
        "num_metadata_load_failed": metadata_load_failed,
        "num_missing_mineru_md": missing_mineru_md,
        "num_missing_abstract": missing_abstract,
        "num_missing_title": missing_title,
        "num_skipped_no_evidence": skipped_no_evidence,
        "evidence_tier_counts": dict(sorted(evidence_tier_counts.items())),
        "selected_evidence_tier_counts": dict(sorted(selected_evidence_tier_counts.items())),
        "num_table_citations_skipped": claim_stats.get("table_citations_skipped", 0),
        "num_code_citations_skipped": claim_stats.get("code_citations_skipped", 0),
        "num_caption_citations_skipped": claim_stats.get("caption_citations_skipped", 0),
        "num_gemini_bare_citations_detected": claim_stats.get("gemini_bare_citations_detected", 0),
        "num_standalone_citation_sentences_attached": claim_stats.get("standalone_citation_sentences_attached", 0),
        "num_citation_only_sentences_skipped": claim_stats.get("citation_only_sentences_skipped", 0),
        "num_reference_entry_lines_skipped": claim_stats.get("reference_entry_lines_skipped", 0),
        "num_low_information_claims_skipped": claim_stats.get("low_information_claims_skipped", 0),
        "citation_closure_coverage": claim_stats.get("citation_closure_coverage", {}),
        "year_filter_stats": year_stats,
        "global_citation_distribution": global_citation_distribution,
        "jsonl_chars": 0,
        "truncated_to_char_limit": False,
        "_claim_candidates": claim_candidates,
    }

    records = build_bsc_jsonl_records(
        args.method,
        topic_id,
        diagnostics,
        selected_claims,
        selected_paper_ids,
        dict(citation_index_by_paper),
        cards,
        claim_stats,
        selection_stats,
        global_citation_distribution,
        int(args.max_papers),
        int(args.max_claim_records),
        int(args.jsonl_char_limit),
    )
    add_source_passages(records, cards, roots=(mineru_root,))
    diagnostics.pop("_claim_candidates", None)
    jsonl_text, truncated, final_records = serialize_with_char_limit(
        records, int(args.jsonl_char_limit), comparison_passages(survey_md)
    )
    diagnostics["jsonl_chars"] = len(jsonl_text)
    diagnostics["truncated_to_char_limit"] = truncated
    final_claims = [r for r in final_records if r.get("record_type") == "bsc_claim_context"]
    final_bank = next((r for r in final_records if r.get("record_type") == "evidence_card_bank"), {"papers": []})
    diagnostics["num_selected_claims_considered"] = len(final_claims)
    diagnostics["num_selected_single_claims"] = sum(1 for c in final_claims if c.get("citation_mode") == "single")
    diagnostics["num_selected_multi_claims"] = sum(1 for c in final_claims if c.get("citation_mode") == "group")
    diagnostics["multi_citation_claim_ratio_selected"] = round(
        diagnostics["num_selected_multi_claims"] / max(1, len(final_claims)), 4
    )
    diagnostics["num_selected_papers_considered"] = len(final_bank.get("papers", []))
    diagnostics["num_contexts_considered"] = len(final_claims)
    diagnostics["claim_group_size_distribution_selected"] = dict(Counter(group_size_bin(int(c.get("citation_group_size", 0))) for c in final_claims))
    diagnostics["claim_scope_distribution_selected"] = dict(sorted(Counter(c.get("citation_scope", "unknown") for c in final_claims).items()))
    diagnostics["num_clause_scope_claims"] = diagnostics["claim_scope_distribution_selected"].get("clause", 0)
    diagnostics["num_sentence_fallback_claims"] = diagnostics["claim_scope_distribution_selected"].get("sentence_fallback", 0)
    diagnostics["claim_type_distribution_selected"] = dict(sorted(Counter(c.get("claim_type", "other") for c in final_claims).items()))
    diagnostics["selected_other_claims"] = diagnostics["claim_type_distribution_selected"].get("other", 0)
    diagnostics["selected_other_claim_ratio"] = round(diagnostics["selected_other_claims"] / max(1, len(final_claims)), 4)
    diagnostics["selected_evidence_tier_counts"] = dict(Counter(p.get("evidence_tier", "") for p in final_bank.get("papers", [])))
    final_selection = diagnostics["selection_stats"]
    final_selection.update(sampled_claim_counts(final_claims))
    final_selection["num_selected_papers"] = len(final_bank.get("papers", []))
    final_selection["num_removed_by_char_limit"] = len(selected_claims) - len(final_claims)
    final_selection["num_single_backfill_claims"] = max(0, final_selection["selected_single_claims"] - int(args.max_single_claims))
    final_selection["multi_claim_shortfall"] = max(0, int(args.max_multi_claims) - final_selection["selected_multi_claims"])
    validate_claim_records(final_records, int(args.max_papers), int(args.max_claim_records), int(args.max_group_size),
                           int(args.max_single_claims), int(args.max_multi_claims))
    return jsonl_text, diagnostics, final_records
