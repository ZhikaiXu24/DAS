"""Shared formatting for visual and LaTeX content."""

import re


def escape_latex(text):
    if text is None:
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


def escape_latex_cell(text):
    if not text or not isinstance(text, str):
        return "N/A"

    latex_math_to_unicode = {
        r'\alpha': 'α', r'\beta': 'β', r'\gamma': 'γ', r'\delta': 'δ',
        r'\epsilon': 'ε', r'\zeta': 'ζ', r'\eta': 'η', r'\theta': 'θ',
        r'\kappa': 'κ', r'\lambda': 'λ', r'\mu': 'μ', r'\nu': 'ν',
        r'\xi': 'ξ', r'\pi': 'π', r'\rho': 'ρ', r'\sigma': 'σ',
        r'\tau': 'τ', r'\phi': 'φ', r'\chi': 'χ', r'\psi': 'ψ', r'\omega': 'ω',
        r'\Delta': 'Δ', r'\Gamma': 'Γ', r'\Theta': 'Θ', r'\Lambda': 'Λ',
        r'\Xi': 'Ξ', r'\Pi': 'Π', r'\Sigma': 'Σ', r'\Phi': 'Φ', r'\Psi': 'Ψ', r'\Omega': 'Ω'
    }
    for k, v in latex_math_to_unicode.items():
        text = text.replace(k, v)

    text = text.replace('\\', '\\textbackslash{}')
    text = text.replace('%', '\\%').replace('$', '\\$')
    text = text.replace('#', '\\#').replace('_', '\\_').replace('&', '\\&')
    text = text.replace('{', '\\{').replace('}', '\\}')
    text = text.replace('^', '\\textasciicircum{}')
    text = text.replace('~', '\\textasciitilde{}')

    unicode_math_map = {
        'α': '$\\alpha$', 'β': '$\\beta$', 'γ': '$\\gamma$', 'δ': '$\\delta$',
        'ε': '$\\epsilon$', 'ζ': '$\\zeta$', 'η': '$\\eta$', 'θ': '$\\theta$',
        'ι': '$\\iota$', 'κ': '$\\kappa$', 'λ': '$\\lambda$', 'μ': '$\\mu$',
        'ν': '$\\nu$', 'ξ': '$\\xi$', 'ο': '$\\omicron$', 'π': '$\\pi$',
        'ρ': '$\\rho$', 'σ': '$\\sigma$', 'τ': '$\\tau$', 'υ': '$\\upsilon$',
        'φ': '$\\phi$', 'χ': '$\\chi$', 'ψ': '$\\psi$', 'ω': '$\\omega$',
        'Δ': '$\\Delta$', 'Γ': '$\\Gamma$', 'Θ': '$\\Theta$', 'Λ': '$\\Lambda$',
        'Ξ': '$\\Xi$', 'Π': '$\\Pi$', 'Σ': '$\\Sigma$', 'Φ': '$\\Phi$',
        'Ψ': '$\\Psi$', 'Ω': '$\\Omega$',
        '≤': '$\\le$', '≥': '$\\ge$', '×': '$\\times$', '≈': '$\\approx$',
        '±': '$\\pm$', '≠': '$\\neq$'
    }
    for k, v in unicode_math_map.items():
        text = text.replace(k, v)

    text = text.replace('\n', ' ').strip()
    return text


def clean_latex_cell(text):
    """
    Clean a LaTeX table cell into plain text.
    """
    if not text:
        return ""

    text = re.sub(r'\\cite(?:t|p)?\{.*?\}', '', text)
    text = re.sub(r'\\textbf\{(.*?)\}', r'\1', text)
    text = re.sub(r'\\textit\{(.*?)\}', r'\1', text)
    text = re.sub(r'\\emph\{(.*?)\}', r'\1', text)
    text = re.sub(r'\\underline\{(.*?)\}', r'\1', text)
    text = text.replace(r'\textasciicircum{}', '^')
    text = text.replace(r'\textasciitilde{}', '~')
    text = text.replace(r'\&', '&')
    text = text.replace('{', '').replace('}', '')
    text = text.replace('\\\\', '')
    text = text.replace('\\', '')
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def escape_structured_value(text):
    """Escape text used inside the generated YAML-like timeline prompt."""
    if text is None:
        return ""
    return str(text).replace("\\", "\\\\").replace('"', '\\"').strip()


def clean_generated_caption(text):
    """
    Lightweight caption post-check for all T2I figure captions.
    Removes thinking traces, markdown wrappers, figure prefixes, and line breaks.
    """
    original = str(text or "")

    cleaned = re.sub(
        r"<think>.*?</think>",
        "",
        original,
        flags=re.DOTALL | re.IGNORECASE
    ).strip()

    if not cleaned and re.search(r"</think>", original, flags=re.IGNORECASE):
        cleaned = re.split(r"</think>", original, maxsplit=1, flags=re.IGNORECASE)[-1].strip()

    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:text|markdown|md)?\s*", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    cleaned = re.sub(r"^\s*[*#>\-]+\s*", "", cleaned)
    cleaned = re.sub(r"^Figure\s*\d*[:：]\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^Fig\.\s*\d*[:：]\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"`+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().strip('"').strip("'")

    return cleaned


def truncate_text(text, max_chars=280):
    text = "" if text is None else str(text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def short_section_name(title):
    title = str(title or "")
    title = re.sub(r"^\d+(?:\.\d+)*\s*", "", title).strip()
    return title


def clean_json_string(text):
    text = str(text or "").strip()
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()
