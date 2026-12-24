import os
import glob
import urllib.request
import xml.etree.ElementTree as ET
import re
import time
import json
from tqdm import tqdm
import requests
import urllib.error
from datetime import date
from das_method.config import GLOBAL_OUTPUT_DIR
from das_method.tools import (
    load_metadata_json_by_pid,
)

PREFER_PUBLISHED_VENUE = True
KEEP_ARXIV_URL_FOR_PUBLISHED = False

KEEP_FORMAL_DOI_FOR_PUBLISHED = False

def is_arxiv_doi(doi):
    return bool(doi) and doi.lower().startswith("10.48550/arxiv.")

def is_arxiv_like_name(name):
    name = (name or "").strip().lower()
    return name in {"", "arxiv", "arxiv.org", "arxiv preprint"}


def protect_latex_fragments(text):
    """
    Temporarily protect LaTeX fragments that should not be escaped character-by-character.
    The placeholder must not contain LaTeX-special characters such as _, %, &, #, $.
    """
    protected = []

    def protect_match(match):
        protected.append(match.group(0))
        return f"BIBPROTECTEDTOKEN{len(protected) - 1}BIB"

    text = re.sub(r"\\ensuremath\{[^{}]*\}", protect_match, text)

    text = re.sub(
        r"\\(?:textit|textbf|emph|texttt|textsc|mathrm|mathbf|mathcal|mathbb)\{[^{}]*\}",
        protect_match,
        text,
    )

    return text, protected


def restore_latex_fragments(text, protected):
    for i, block in enumerate(protected):
        text = text.replace(f"BIBPROTECTEDTOKEN{i}BIB", block)
    return text


def repair_bibtex_dollars(text):
    """
    Repair dollar signs in BibTeX text fields.

    In bibliography text, price expressions such as "$1$" and "$0.42"
    should be rendered as literal dollar amounts, not math mode.
    """
    if not text:
        return text

    # Already partially broken: \$1$ -> \$1, \$0.42$ -> \$0.42
    text = re.sub(
        r"\\\$(\d+(?:\.\d+)?)\$",
        lambda m: r"\$" + m.group(1),
        text,
    )

    # Raw price wrapped in math delimiters: $1$ -> \$1, $0.42$ -> \$0.42
    text = re.sub(
        r"(?<!\\)\$(\d+(?:\.\d+)?)\$",
        lambda m: r"\$" + m.group(1),
        text,
    )

    # Raw price prefix: $0.42 -> \$0.42
    text = re.sub(r"(?<!\\)\$(?=\d)", r"\\$", text)

    # Conservative fallback: any remaining bare dollar in BibTeX text becomes literal.
    text = re.sub(r"(?<!\\)\$", r"\\$", text)

    return text


def repair_bibtex_unicode_symbols(text):
    """
    Convert Unicode symbols that often appear in titles into safe LaTeX.
    This is BibTeX-field specific, not general draft-text processing.
    """
    if not text:
        return text

    unicode_map = {
        "∞": r"\ensuremath{\infty}",
        "≤": r"\ensuremath{\leq}",
        "≥": r"\ensuremath{\geq}",
        "×": r"\ensuremath{\times}",
        "≈": r"\ensuremath{\approx}",
        "±": r"\ensuremath{\pm}",
        "≠": r"\ensuremath{\neq}",
        "∑": r"\ensuremath{\sum}",
        "∏": r"\ensuremath{\prod}",
        "∂": r"\ensuremath{\partial}",
        "∇": r"\ensuremath{\nabla}",
        "√": r"\ensuremath{\sqrt{}}",
        "→": r"\ensuremath{\to}",
        "←": r"\ensuremath{\leftarrow}",
        "↔": r"\ensuremath{\leftrightarrow}",
        "⇒": r"\ensuremath{\Rightarrow}",
        "∈": r"\ensuremath{\in}",
        "∉": r"\ensuremath{\notin}",
        "⊂": r"\ensuremath{\subset}",
        "⊆": r"\ensuremath{\subseteq}",
        "∪": r"\ensuremath{\cup}",
        "∩": r"\ensuremath{\cap}",
        "∧": r"\ensuremath{\wedge}",
        "∨": r"\ensuremath{\vee}",
    }

    greek_map = {
        "α": r"\ensuremath{\alpha}",
        "β": r"\ensuremath{\beta}",
        "γ": r"\ensuremath{\gamma}",
        "δ": r"\ensuremath{\delta}",
        "ε": r"\ensuremath{\epsilon}",
        "ζ": r"\ensuremath{\zeta}",
        "η": r"\ensuremath{\eta}",
        "θ": r"\ensuremath{\theta}",
        "ι": r"\ensuremath{\iota}",
        "κ": r"\ensuremath{\kappa}",
        "λ": r"\ensuremath{\lambda}",
        "μ": r"\ensuremath{\mu}",
        "ν": r"\ensuremath{\nu}",
        "ξ": r"\ensuremath{\xi}",
        "ο": "o",  # LaTeX has no standard \omicron.
        "π": r"\ensuremath{\pi}",
        "ρ": r"\ensuremath{\rho}",
        "σ": r"\ensuremath{\sigma}",
        "τ": r"\ensuremath{\tau}",
        "υ": r"\ensuremath{\upsilon}",
        "φ": r"\ensuremath{\phi}",
        "χ": r"\ensuremath{\chi}",
        "ψ": r"\ensuremath{\psi}",
        "ω": r"\ensuremath{\omega}",
        "Δ": r"\ensuremath{\Delta}",
        "Γ": r"\ensuremath{\Gamma}",
        "Θ": r"\ensuremath{\Theta}",
        "Λ": r"\ensuremath{\Lambda}",
        "Ξ": r"\ensuremath{\Xi}",
        "Π": r"\ensuremath{\Pi}",
        "Σ": r"\ensuremath{\Sigma}",
        "Φ": r"\ensuremath{\Phi}",
        "Ψ": r"\ensuremath{\Psi}",
        "Ω": r"\ensuremath{\Omega}",
    }

    for k, v in {**unicode_map, **greek_map}.items():
        text = text.replace(k, v)

    return text


def repair_bibtex_math_commands(text):
    r"""
    Wrap raw math commands in BibTeX text fields with \ensuremath{...}.
    Example:
      \infty-former -> \ensuremath{\infty}-former
    """
    if not text:
        return text

    # Remove invalid omicron commands first.
    text = text.replace(r"\ensuremath{\omicron}", "o")
    text = re.sub(r"\\omicron\b", "o", text)

    math_cmds = [
        "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta",
        "eta", "theta", "vartheta", "iota", "kappa", "lambda", "mu", "nu",
        "xi", "pi", "rho", "varrho", "sigma", "tau", "upsilon", "phi",
        "varphi", "chi", "psi", "omega",
        "Delta", "Gamma", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Phi",
        "Psi", "Omega",
        "infty", "le", "leq", "ge", "geq", "times", "approx", "pm", "mp",
        "neq", "to", "rightarrow", "leftarrow", "Rightarrow", "Leftarrow",
        "leftrightarrow", "in", "notin", "subset", "subseteq", "cup", "cap",
        "sum", "prod", "partial", "nabla",
    ]

    protected, blocks = protect_latex_fragments(text)

    for cmd in math_cmds:
        protected = re.sub(
            rf"\\{cmd}\b",
            lambda m, c=cmd: r"\ensuremath{\%s}" % c,
            protected,
        )

    return restore_latex_fragments(protected, blocks)


def escape_bibtex_text_special_chars(text):
    r"""
    Escape LaTeX special characters in BibTeX text fields, while preserving
    known LaTeX fragments such as \ensuremath{...}.
    """
    if not text:
        return text

    text, protected = protect_latex_fragments(text)

    text = re.sub(r"(?<!\\)&", r"\\&", text)
    text = re.sub(r"(?<!\\)%", r"\\%", text)
    text = re.sub(r"(?<!\\)#", r"\\#", text)
    text = re.sub(r"(?<!\\)_", r"\\_", text)
    text = re.sub(r"(?<!\\)\^", r"\\textasciicircum{}", text)
    text = re.sub(r"(?<!\\)~", r"\\textasciitilde{}", text)

    return restore_latex_fragments(text, protected)

def clean_bib_field(text):
    """
    Clean BibTeX text fields such as title, author, journal, and booktitle.
    """
    if text is None:
        return ""

    text = str(text).replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()

    replacements = {
        "“": "``",
        "”": "''",
        "‘": "'",
        "’": "'",
        "–": "-",
        "—": "-",
        "−": "-",
        "…": "...",
        "\u00a0": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    # 1. Convert Unicode math/symbols first.
    text = repair_bibtex_unicode_symbols(text)

    # 2. Wrap raw LaTeX math commands such as \infty in \ensuremath{...}.
    text = repair_bibtex_math_commands(text)

    # 3. Repair dollar signs. This should happen before generic special-char escaping.
    text = repair_bibtex_dollars(text)

    # 4. Escape remaining LaTeX special characters in text mode.
    text = escape_bibtex_text_special_chars(text)

    # 5. Final safety pass for invalid commands introduced from any source.
    text = text.replace(r"\ensuremath{\omicron}", "o")
    text = re.sub(r"\\omicron\b", "o", text)

    return text

def looks_like_conference(name, pub_types):
    text = f"{name} {' '.join(pub_types or [])}".lower()

    journal_keywords = [
        "journal", "transactions", "trans.", "tacl", "tmlr",
        "monthly notices", "royal astronomical society",
        "nature", "science", "ijcv", "tpami",
        "information fusion", "information sciences"
    ]

    conference_keywords = [
        "conference", "proceedings", "annual meeting", "workshop",
        "association for computational linguistics",
        "empirical methods in natural language processing",
        "north american chapter",
        "international conference on learning representations",
        "learning representations",
        "neural information processing systems",
        "research and development in information retrieval",
        "sigir", "acl", "emnlp", "naacl", "iclr", "icml",
        "neurips", "nips", "aaai", "ijcai", "cvpr", "iccv",
        "eccv", "siggraph", "kdd", "www", "chi", "uist", "coling"
    ]

    if any(k in text for k in journal_keywords):
        return False

    if "conference" in " ".join(pub_types or []).lower():
        return True

    return any(k in text for k in conference_keywords)


def get_local_metadata_fallback(arxiv_id):
    """
    Level 3 emits an arXiv preprint. Generic publication dates may refer
    to a conference or journal, so only a v1 date can override the ID year.
    """
    title = f"Unknown Title for {arxiv_id}"
    author_str = "Unknown Author"
    year = "20" + arxiv_id[:2]

    data, err = load_metadata_json_by_pid(arxiv_id)
    if err or not data:
        return title, author_str, year

    try:
        basic_info = data.get("basic_info", {})
        if not basic_info:
            basic_info = data

        submitted = basic_info.get("arxiv_v1_date")
        if isinstance(submitted, str):
            try:
                year = str(date.fromisoformat(submitted).year)
            except ValueError:
                pass  # Keep the ID year for malformed dates in supplied records.

        if basic_info.get("title"):
            title = clean_bib_field(basic_info.get("title"))

        authors_list = basic_info.get("authors", [])
        if authors_list:
            author_str = clean_bib_field(" and ".join([str(a) for a in authors_list]))

    except Exception:
        pass

    return title, author_str, year

def fetch_s2_batch(arxiv_ids_chunk, max_retries=3):
    """Level 1: batch-query Semantic Scholar and prefer formal venue metadata."""
    
    url = 'https://api.semanticscholar.org/graph/v1/paper/batch?fields=title,authors,year,url,venue,journal,externalIds,publicationTypes'
    
    s2_ids = [f"ARXIV:{aid}" for aid in arxiv_ids_chunk]
    payload = json.dumps({"ids": s2_ids}).encode('utf-8')
    
    headers = {
        'User-Agent': 'SurveyAgent anonymous artifact',
        'Content-Type': 'application/json',
    }
    semantic_scholar_api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    if semantic_scholar_api_key:
        headers['x-api-key'] = semantic_scholar_api_key
    
    results = {}
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, data=payload, headers=headers, method='POST')
            with urllib.request.urlopen(req, timeout=20) as response:
                response_data = json.loads(response.read().decode('utf-8'))
                
            for i, data in enumerate(response_data):
                original_arxiv_id = arxiv_ids_chunk[i]
                if data is None: continue 
                    
                title = clean_bib_field(data.get('title', 'Unknown Title'))
                year = data.get('year') or ("20" + original_arxiv_id[:2])
                
                authors_list = data.get('authors', [])
                author_str = clean_bib_field(" and ".join([a.get('name', '') for a in authors_list])) if authors_list else "Unknown Author"                   
                venue = clean_bib_field(data.get('venue') or '')
                journal_obj = data.get('journal') or {}
                journal_name = clean_bib_field(journal_obj.get('name') or '')
                pub_types = data.get('publicationTypes') or []
                doi = ((data.get('externalIds') or {}).get('DOI', '') or '').strip()

                if is_arxiv_doi(doi):
                    doi = ""

                doi_str = f",\n  doi={{{doi}}}" if (doi and KEEP_FORMAL_DOI_FOR_PUBLISHED) else ""
                published_url_str = f",\n  url={{https://arxiv.org/abs/{original_arxiv_id}}}" if KEEP_ARXIV_URL_FOR_PUBLISHED else ""
                is_published = False
                published_name = ""

                if PREFER_PUBLISHED_VENUE:
                    if not is_arxiv_like_name(journal_name):
                        is_published = True
                        published_name = journal_name
                    elif not is_arxiv_like_name(venue):
                        is_published = True
                        published_name = venue
                    
                if is_published:
                    is_conference_pub = looks_like_conference(published_name, pub_types)

                    if is_conference_pub:
                        bib_str = f"""@inproceedings{{{original_arxiv_id},
                title={{{{{title}}}}},
                author={{{author_str}}},
                booktitle={{{published_name}}},
                year={{{year}}}{doi_str}{published_url_str}
                }}"""
                    else:
                        bib_str = f"""@article{{{original_arxiv_id},
                title={{{{{title}}}}},
                author={{{author_str}}},
                journal={{{published_name}}},
                year={{{year}}}{doi_str}{published_url_str}
                }}"""
                else:
                    bib_str = f"""@article{{{original_arxiv_id},
                        title={{{{{title}}}}},
                        author={{{author_str}}},
                        journal={{arXiv preprint arXiv:{original_arxiv_id}}},
                        year={{{year}}},
                        url={{https://arxiv.org/abs/{original_arxiv_id}}}
                        }}"""

                results[original_arxiv_id] = bib_str
            
            return results
            
        except urllib.error.HTTPError as e:
            if e.code == 429:
                sleep_time = 5 * (attempt + 1)
                tqdm.write(f"\n⚠️ S2 returned 429 rate limit; sleeping {sleep_time} seconds...")
                time.sleep(sleep_time)
            else:
                time.sleep(3)
        except Exception as e:
            time.sleep(3)
            
    return results

def fetch_arxiv_single_fallback(arxiv_id, max_retries=3):
    """Level 2: precise single-paper arXiv fallback."""
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0)'}
    mirrors = ["http://export.arxiv.org", "https://arxiv.org", "https://cn.arxiv.org"]
    
    for attempt in range(max_retries):
        for mirror in mirrors:
            try:
                url_arxiv = f'{mirror}/api/query?id_list={arxiv_id}'
                req = urllib.request.Request(url_arxiv, headers=headers)
                with urllib.request.urlopen(req, timeout=5) as response:
                    xml_data = response.read()
                    
                root = ET.fromstring(xml_data)
                ns = {'atom': 'http://www.w3.org/2005/Atom'}
                entry = root.find('atom:entry', ns)
                
                if entry is not None:
                    title_node = entry.find('atom:title', ns)
                    title = clean_bib_field(title_node.text) if title_node is not None else "Unknown Title"
                    
                    authors = []
                    for author in entry.findall('atom:author', ns):
                        name_node = author.find('atom:name', ns)
                        if name_node is not None:
                            authors.append(name_node.text.strip())
                    author_str = clean_bib_field(" and ".join(authors)) if authors else "Unknown Author"
                    
                    published_node = entry.find('atom:published', ns)
                    year = published_node.text.split('-')[0] if published_node is not None else ("20" + arxiv_id[:2])
                    
                    return f"""@article{{{arxiv_id},
  title={{{{{title}}}}},
  author={{{author_str}}},
  journal={{arXiv preprint arXiv:{arxiv_id}}},
  year={{{year}}},
  url={{https://arxiv.org/abs/{arxiv_id}}}
}}"""
            except Exception:
                continue
                
        if attempt < max_retries - 1:
            time.sleep(3)
            
    return None

def extract_ids_from_tex(folder_path):
    """Extract clean arXiv IDs from .tex citation commands."""
    all_ids = set()
    tex_files = glob.glob(os.path.join(folder_path, "*.tex"))
    if not tex_files: return []

    cite_pattern = re.compile(r'\\cite\{([^}]+)\}')
    for tex_path in tex_files:
        with open(tex_path, 'r', encoding='utf-8') as f:
            content = f.read()
            for match in cite_pattern.findall(content):
                for arxiv_id in [i.strip() for i in match.split(',')]:
                    match_obj = re.match(r'^(\d{4}\.\d{4,5})', arxiv_id)
                    if match_obj: all_ids.add(match_obj.group(1))
    return sorted(list(all_ids))

def diagnose_bibtex_file(path):
    """
    Print suspicious BibTeX lines that may break LaTeX compilation.
    This is diagnostic only; it does not modify the file.
    """
    if not os.path.exists(path):
        print(f"⚠️ Bib file does not exist: {path}")
        return

    patterns = [
        ("bare dollar", re.compile(r"(?<!\\)\$")),
        ("broken escaped price", re.compile(r"\\\$\d+(?:\.\d+)?\$")),
        ("bare ampersand", re.compile(r"(?<!\\)&")),
        ("bare percent", re.compile(r"(?<!\\)%")),
        ("bare hash", re.compile(r"(?<!\\)#")),
        ("bare underscore", re.compile(r"(?<!\\)_")),
        ("invalid omicron", re.compile(r"\\ensuremath\{\\omicron\}|\\omicron\b")),
        ("raw infty", re.compile(r"(?<!ensuremath\{)\\infty\b")),
    ]

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    total = 0
    for name, pat in patterns:
        hits = []
        for i, line in enumerate(lines, 1):
            if not line.lstrip().startswith("%") and pat.search(line):
                hits.append((i, line.rstrip()))
        if hits:
            total += len(hits)
            print(f"\n⚠️ Suspicious BibTeX pattern: {name}, count={len(hits)}")
            for i, line in hits[:20]:
                print(f"  {i}: {line}")

    if total == 0:
        print("✅ BibTeX diagnostic passed: no obvious dangerous patterns.")
    else:
        print(f"\n⚠️ BibTeX diagnostic found {total} suspicious lines.")

def generate_bib_from_drafts():
    folder_path = GLOBAL_OUTPUT_DIR
    output_bib_name = "main.bib"

    output_bib = os.path.join(folder_path, output_bib_name)
    
    unique_ids = extract_ids_from_tex(folder_path)
    if not unique_ids: return

    print(f"🔍 Starting 3-level robust bibliography pipeline for {len(unique_ids)} papers...")

    success_entries = []
    level_2_targets = []
    failed_ids = []
    
    CHUNK_SIZE = 50
    id_chunks = [unique_ids[i:i + CHUNK_SIZE] for i in range(0, len(unique_ids), CHUNK_SIZE)]
    fetched_dict = {}
    
    local_only = os.getenv("SURVEY_BIBLIOGRAPHY_OFFLINE") == "1"
    if local_only:
        id_chunks = []
    for chunk in tqdm(id_chunks, desc="Level 1 (S2 batch query)"):
        batch_results = fetch_s2_batch(chunk, max_retries=5) 
        fetched_dict.update(batch_results)
        
        time.sleep(1.5)

    for arxiv_id in unique_ids:
        if arxiv_id in fetched_dict:
            success_entries.append(fetched_dict[arxiv_id])
        elif local_only:
            failed_ids.append(arxiv_id)
        else:
            level_2_targets.append(arxiv_id)

    if level_2_targets:
        print(f"\n⚠️ Found {len(level_2_targets)} papers missed by S2; starting Level 2 single-paper fallback...")
        for arxiv_id in tqdm(level_2_targets, desc="Level 2 (ArXiv single fallback)"):
            bib_entry = fetch_arxiv_single_fallback(arxiv_id, max_retries=3)
            if bib_entry:
                success_entries.append(bib_entry)
            else:
                failed_ids.append(arxiv_id)
            time.sleep(1)
            

    with open(output_bib, "w", encoding="utf-8") as f:
        f.write("% Auto-generated Bibliography with 3-Tier Robust System\n\n")
        
        for bib in success_entries:
            f.write(bib + "\n\n")
            
        for arxiv_id in failed_ids:
            title, authors, year = get_local_metadata_fallback(arxiv_id)
            
            tqdm.write(f"Using local bibliography metadata: {arxiv_id}")
            
            fallback_entry = f"""@article{{{arxiv_id},
  title={{{{{title}}}}},
  author={{{authors}}},
  journal={{arXiv preprint arXiv:{arxiv_id}}},
  year={{{year}}},
  url={{https://arxiv.org/abs/{arxiv_id}}}
}}"""
            f.write(fallback_entry + "\n\n")

    diagnose_bibtex_file(output_bib)     
    print("\n" + "="*50)
    print(f"✅ Bibliography fetch complete. Total: {len(unique_ids)} papers")
    print(f"   🟢 Level 1 (S2) success: {len(fetched_dict)}")
    print(f"   🟡 Level 2 (ArXiv) recovered: {len(success_entries) - len(fetched_dict)}")
    print(f"   Level 3 local metadata: {len(failed_ids)}")

if __name__ == "__main__":
    generate_bib_from_drafts()
