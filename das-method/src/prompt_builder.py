import re
def get_section_specific_focus(props):
    """
    Return section-specific writing instructions from the routing properties.
    """
    focus_lines = []
    sec_id = props.get("sec_id", "")
    length_profile = str(props.get("length_profile", "long") or "long").strip().lower()
    if length_profile not in {"long", "medium", "short"}:
        length_profile = "long"
    
    if props.get("is_local_discussion"):
        focus_lines.extend([
            "🎯 🌟 **NODE TYPE: LOCAL PARADIGM DISCUSSION (CRITICAL)** 🌟",
            "This is a reflective synthesis node evaluating the preceding subsections.",
            "STAGE 1 (MACRO PLANNING) MANDATE: Your `<para_plan>` must logically progress. If you plan multiple paragraphs, they MUST be strictly orthogonal (e.g., Para 1: Fundamental Variables & Core Space, Para 2: Primary Governing Equations/Objectives, Para 3: Constraints & Taxonomy Mapping).",
            "Your Focus:",
            "1. SYNTHESIZE & ELEVATE: You are STRICTLY FORBIDDEN from merely summarizing the technical mechanisms of the previous subsections. Assume the reader already knows 'how' they work. Your job is to discuss 'why it matters'.",
            "2. FORCE STRATEGIC ALIGNMENT: You MUST explicitly dedicate at least half of your paragraph to answering the exact points in the [Strategic Perspectives] and [Core Academic Tasks to Address]. If the context mentions 'ethical implications' or 'user trust', you MUST explicitly debate them.",
            "3. NO SUB-HEADINGS: Write a cohesive academic paragraph. Do not use bullet points or bold sub-headings."
        ])
        return focus_lines

    elif props.get("is_global_conclusion"):
        focus_lines.extend([
            " **NODE TYPE: GLOBAL CONCLUSION (CRITICAL)** ",
            "This is the final wrap-up of the entire survey.",
            "STAGE 1 (MACRO PLANNING) MANDATE: You are STRICTLY FORBIDDEN from planning multiple items. Your `<para_plan>` JSON array MUST contain EXACTLY ONE item (para_id: 1). Since a conclusion inherently covers taxonomy, challenges, and takeaways, you MUST forcefully merge these distinct conceptual components into a single comprehensive 'theme' string. Do NOT split your summary into multiple JSON objects.",
            "Your Focus:",
            "1. FINAL SYNTHESIS: Powerfully summarize the core taxonomy, the main challenges discovered, and the ultimate takeaway of the paper.",
            "2. ZERO CITATION PROTOCOL (CRITICAL): A conclusion summarizes your own paper. You are STRICTLY FORBIDDEN from generating any `\\cite{xxxx.xxxxx}` commands in this section. Do NOT introduce new papers here.",
            "3. TONE: Authoritative, definitive, and visionary. Eradicate all AI buzzwords."
        ])
        return focus_lines


    elif props.get("is_intro_p1"):
        focus_lines.extend([
            " **SECTION FOCUS: INTRODUCTION (PART 1: CONTEXT)** ",
            "This is the first half of the Introduction. It MUST establish a grand, compelling narrative mirroring top-tier NeurIPS/IEEE reviews.",
            "IGNORE NUMERICAL QUOTAS: Ignore backend instructions like 'route 8-10 papers'.",
            "STAGE 1 (MACRO PLANNING) MANDATE: Your `<para_plan>` JSON MUST contain EXACTLY 4 points, using these exact themes: 1. Background and Significance, 2. Method and Task Taxonomy, 3. Problem Statement and Challenges, 4. Current Limitations and Motivation.",
            "STAGE 3 (DRAFTING) MANDATE: You MUST output EXACTLY ONE single paragraph for your currently assigned theme. Do NOT combine multiple themes.",
            "",
            "CRITICAL CONTENT RULES PER THEME (Read carefully based on your assigned theme):",
            "- IF 'Background and Significance': Establish the 'blockbuster' status of the field BY LEVERAGING YOUR INTERNAL PARAMETRIC KNOWLEDGE. You MUST NOT just summarize the assigned papers. OVERRIDE SOP RULE 5: In this specific paragraph, the requirement to 'use specific system names' is VOID. ZERO MICRO-DETAILS: You are STRICTLY FORBIDDEN from mentioning specific datasets, platform names, granular algorithms, or narrow engineering frameworks. Keep the narrative exclusively at the level of historical paradigms, grand technological shifts, and high-level conceptual evolutions.",
            "- IF 'Method and Task Taxonomy': You MUST explicitly map the survey's landscape. LOCAL FORMATTING OVERRIDE: For THIS PARAGRAPH ONLY, the requirement to alternate opening syntax is suspended, but the mandatory short-sentence rhythm rule REMAINS ACTIVE. Your paragraph MUST BEGIN EXACTLY with the following sentence, without ANY introductory or transitional fluff before it: 'The core methodologies can generally be categorized into several primary paradigms.' Immediately follow this with your inline list: '1) [Paradigm A]... \cite{xxxx.xxxxx}. 2) [Paradigm B]... \cite{xxxx.xxxxx}.' Force the numeric structure.",
            "- IF 'Problem Statement and Challenges': Reveal the 'contradiction' or 'adversarial' nature of the field. Emphasize the tension between growing capabilities and emergent risks. Frame it as a continuous technological arms race.",
            "- IF 'Current Limitations and Motivation': Find the ultimate 'pain point' in existing literature or previous surveys. MANDATORY ANCHOR PHRASE: Your VERY LAST sentence of this paragraph MUST explicitly begin with EXACTLY this phrase: 'Therefore, the primary motivation of this survey is to...'. Do not be subtle; declare it clearly.",
            "",
            "RULES FOR PART 1:",
            "1. NO BOLD HEADINGS: Introduction Part 1 paragraphs are STRICTLY FORBIDDEN from using `\\textbf{...}` anywhere at the beginning. The first visible token after `<draft>` MUST be normal prose, not a bold theme title.",
            "2. NO MATH: You are STRICTLY FORBIDDEN from using LaTeX math ($...$ or $$...$$).",
            "3. STRICT ANTI-SMEARING: Each of the 4 paragraphs must have completely orthogonal concepts without repetitive buzzwords.",
            "4. PARAMETRIC KNOWLEDGE OVERRIDE (CRITICAL): Unlike standard methodology sections, the Introduction MUST be macroscopic. You are STRICTLY FORBIDDEN from treating the assigned papers as the only subjects to write about. You MUST use your own internal knowledge to build a comprehensive logical argument. Treat the assigned papers merely as anchor evidence to support your broader claims.",
            "5. ANTI-MECHANICAL LISTING: You are STRICTLY FORBIDDEN from writing paragraph structures like 'Paper A did X. Paper B did Y.' The grammatical subjects of your sentences MUST be core concepts, paradigms, or bottlenecks, NEVER the papers or the system names themselves.",
            "6. MACRO-CITATION MANDATE (OVERRIDE): You are explicitly EXEMPT from the standard 'Zero-Citation Protocol'. Because the Introduction establishes the macro-landscape, you MUST actively extract and cite representative ArXiv IDs from the provided [GLOBAL SURVEY CONTEXT]. Use these citations to robustly anchor your grand technological claims and paradigm definitions."
        ])

    elif props.get("is_intro_p2"):
        if length_profile == "long":
            intro_p2_fluidity_rule = "6. SYNTACTIC FLUIDITY (ANTI-ROBOTIC): You are STRICTLY FORBIDDEN from using repetitive 'Subject + Verb' sentence openings. You MUST weave the roadmap into a fluid narrative. Utilize dependent clauses, participial phrases, and sophisticated transitional structures to seamlessly chain the chapters together. Integrate the '\\cref{...}' commands organically within the flow of the sentence rather than mechanically appending them at the end. Remember, '\\cref{...}' automatically renders the word 'Section', so do NOT type 'Section \\cref{...}'."
        elif length_profile == "medium":
            intro_p2_fluidity_rule = "6. SYNTACTIC FLUIDITY (ANTI-ROBOTIC, COMPACT): Avoid repetitive 'Subject + Verb' openings, but keep the roadmap concise. Use smooth transitions only when they help compress the structure; do NOT add ornamental clauses or extended setup sentences. Integrate '\\cref{...}' organically and remember that '\\cref{...}' automatically renders the word 'Section', so do NOT type 'Section \\cref{...}'."
        else:
            intro_p2_fluidity_rule = "6. SYNTACTIC FLUIDITY (ANTI-ROBOTIC, DIGEST MODE): Avoid mechanical sentence openings, but prioritize direct structural mapping. Use short transitions, avoid decorative phrasing, and integrate '\\cref{...}' without manually writing 'Section \\cref{...}'."

        focus_lines.extend([
            "**SECTION FOCUS: INTRODUCTION (PART 2: STRUCTURE & ROADMAP)** ",
            "This is the second half of the Introduction. It outlines the contribution and structure based on the GLOBAL SURVEY CONTEXT.",
            " STAGE 1 (MACRO PLANNING) MANDATE: Your `<para_plan>` JSON MUST contain EXACTLY 3 points, using these exact themes: 1. Contribution, 2. Scope, 3. Survey Pipeline. 🚨 Set `\"paper_ids\": []` for all of them.",
            " STAGE 3 (DRAFTING) MANDATE: You MUST output EXACTLY ONE single paragraph for your currently assigned theme. For example, if your theme is 'Scope', write ONLY about Scope, and do NOT write about Contribution or the Survey Pipeline.",
            "",
            " RULES FOR PART 2 (CRITICAL FORMATTING):",
            "1. STRICT HEADINGS: Your single paragraph MUST start with its respective bold heading: `\\textbf{Contributions.} ` OR `\\textbf{Scope.} ` OR `\\textbf{Survey Pipeline.} `.",
            "2. MANDATORY FORWARD LINKING (CROSS-REFERENCING): Regardless of whether you are writing Contribution, Scope, or Pipeline, you MUST explicitly map your claims to the upcoming sections. CRITICAL: You MUST extract the exact `ID` from the [GLOBAL SURVEY CONTEXT] and use the LaTeX command `\\cref{...}` (e.g., '...as detailed in \\cref{sec_3}'). Do NOT write the word 'Section' manually. Use broad Level-1 or Level-2 section numbers. Do NOT list lowest-level subsections. CRITICAL: DO NOT escape the underscores inside the `\\cref{...}` command (write `\\cref{sec_3_1}`, NEVER `\\cref{sec\_3\_1}`).",
            "3. SPECIFIC THEME CONSTRAINTS:",
            "   - IF your theme is 'Contribution': You MUST write the entire Contributions content as ONE single paragraph rather than using any list environment. The paragraph MUST begin with `\\textbf{Contributions.} `, followed by a short lead-in sentence such as `In this survey, we make three key contributions:` or `The main contributions of this survey are threefold:`. Within the SAME paragraph, you MUST organize the contribution points inline using bold-italic numbered markers. Each contribution point MUST follow this exact local format: `\\textbf{\\textit{1) Contribution Title}}: [1-3 sentences of explanation with relevant \\cref{...} references]`, `\\textbf{\\textit{2) Contribution Title}}: [1-3 sentences of explanation with relevant \\cref{...} references]`, and so on. ",
            "   - IF your theme is 'Scope': You MUST explicitly define the boundary of this survey. State clearly which categories/paradigms are covered BY EXTRACTING THEM DIRECTLY FROM THE [GLOBAL SURVEY CONTEXT]. WARNING: You are STRICTLY FORBIDDEN from hallucinating sub-fields or engineering techniques that do not exist in the provided taxonomy. Explicitly state what is strictly OUT of scope to avoid being overly general.",
            "   - IF your theme is 'Survey Pipeline': You MUST walk the reader through the MACRO structure of the paper sequentially. STRICTLY FORBIDDEN: You are STRICTLY FORBIDDEN from mentioning any Level-2 or Level-3 subsections. Keep the pipeline strictly at the Level-1 chapter level. CRITICAL ISOLATION: This paragraph MUST be purely navigational. You must NOT recycle or repeat the specific technical keywords or future directions already mentioned in the 'Contributions' paragraph. Keep the section descriptions broad and structural.",
            "4. NO EXTERNAL PAPERS: You are STRICTLY FORBIDDEN from generating `\\cite{}` commands.",
            "5. NO MATH: You are STRICTLY FORBIDDEN from using LaTeX math.",
            intro_p2_fluidity_rule
        ])

    elif props.get("is_problem_def"):
        focus_lines.extend([
            " **SECTION FOCUS: PROBLEM DEFINITION (MATHEMATICAL FOUNDATION)** ",
            "This section is the mathematical backbone of the entire survey.",
            "STAGE 1 (MACRO PLANNING) MANDATE: Your `<para_plan>` must logically progress. If you plan multiple paragraphs, they MUST be strictly orthogonal (e.g., Para 1: State/Action Space & Trajectory, Para 2: Objective/Optimization Function, Para 3: Constraints & Taxonomy Mapping).",
            "Your Focus:",
            "1. DYNAMIC MATHEMATICAL FORMATTING (CRITICAL): Your mathematical formatting MUST dynamically adapt to the paragraph's structural role. If the paragraph introduces the foundational mathematical framework, primary governing equations, core objective functions, or main theoretical definitions of the field, you MUST format them using standard numbered LaTeX environments (e.g., `\\begin{equation}\\label{eq:your_label} ... \\end{equation}`). STRICT BAN: You are STRICTLY FORBIDDEN from using unnumbered `$$...$$` or `\\[...\\]` for core equations. All core equations MUST be numbered AND explicitly referenced in your surrounding narrative using `\\cref{eq:your_label}`. You are STRICTLY FORBIDDEN from leaving equations 'orphaned' without an in-text discussion of their components. NESTING RULE: If you use `\\begin{aligned}` inside an equation to prevent line overflow, you MUST strictly close BOTH environments in the correct order: `\\end{aligned}` immediately followed by `\\end{equation}`. Do NOT duplicate closing tags. If the paragraph serves to map previously defined variables to upcoming taxonomic paradigms, you are STRICTLY FORBIDDEN from using display math; you must rely exclusively on inline math.",
            "2. SYNTACTIC FLUIDITY IN TAXONOMY MAPPING: When mapping mathematical variables to methodological paradigms, you are STRICTLY FORBIDDEN from writing mechanical, glossary-style sentences. You must weave the variables into a fluid academic narrative using complex dependent clauses and transitional phrases, demonstrating how the mathematical substrate organically limits or enables the specific algorithms discussed in the subsequent sections.",
            "3. EXPLICIT TAXONOMY MAPPING: Explicitly bridge your variables to the upcoming Methodology sections.",
            "4. STRICT TAXONOMY CITATION: When mapping variables to paradigms, explicitly cite the relevant ArXiv IDs provided in the global context. You are STRICTLY FORBIDDEN from inventing fake ArXiv IDs to cite fundamental mathematical concepts"
        ])

    elif props.get("is_parent_node"):
        focus_lines.extend([
            " **SECTION FOCUS: MACROSCOPIC OVERVIEW (NAVIGATIONAL NODE)** ",
            "This is a parent chapter/section. Your ONLY job is to provide a brief, high-level structural overview of what will be discussed in the upcoming subsections.",
            " STRICT RULE 1: DO NOT dive into technical details, deep inferences, or specific paper limitations here.",
            " STRICT RULE 2: MANDATORY CROSS-REFERENCING. You MUST cite the upcoming sections using their exact IDs with the LaTeX `\\cref{...}` command. (e.g., '\\cref{sec_3_1} explores X, while \\cref{sec_3_2} focuses on Y.'). Do NOT manually write the word 'Section' before '\\cref'. DO NOT just write the section numbers in plain text. 🚨 CRITICAL: DO NOT escape the underscores inside the `\\cref{...}` command (write `\\cref{sec_3_1}`, NEVER `\\cref{sec\_3\_1}`).",
            " STRICT RULE 3: NO PAPER CITATIONS. You are STRICTLY FORBIDDEN from using `\\cite{xxxx.xxxxx}` to cite external papers here. Your only references should be `\\cref{...}` pointing to your own subsections.",
            " STRICT RULE 4: ABSOLUTE LENGTH LIMIT. You MUST write EXACTLY ONE paragraph containing NO MORE THAN 4 to 6 sentences. Do NOT write a massive wall of text.",
            " STRICT RULE 5: NO BOLD HEADINGS. You are STRICTLY FORBIDDEN from using `\\textbf{...}` anywhere in this draft. Start directly with normal text."
        ])
            
    elif sec_id.startswith("sec_2"):
        focus_lines.extend([
            " **SECTION FOCUS: BACKGROUND & PRELIMINARIES** ",
            "This section establishes the foundation for the reader.",
            "Your Focus:",
            "- Define core concepts and trace the historical evolution up to the modern era.",
            "- HISTORICAL CITATION RULE (CRITICAL): When discussing early historical systems, classical algorithms, or paradigms from previous decades, you are STRICTLY FORBIDDEN from inventing fake numeric ArXiv IDs. Simply mention the classical methods by name in plain text without any \\cite{} commands.",
            "- ANCHOR MODERN EVOLUTION: While you must be chronological, you MUST eventually bridge the historical context to the specific modern advancements represented by your assigned papers. Do not get stuck in the past; ensure all assigned ArXiv IDs are successfully integrated and cited as the culmination of this roadmap.",
            "- NO DISPLAY MATH ALLOWED. Use only inline math if necessary.",
            "- CONCEPT OVER IMPLEMENTATION: Treat specific modern models merely as instantiations of broader logical shifts. Ensure the narrative flows conceptually rather than mechanically listing system features."
        ])
            
    elif sec_id.startswith("sec_3"):
        level = props.get("level", 1)
        
        focus_lines.extend([
            " **SECTION FOCUS: METHODS & TAXONOMY (CONCEPTUAL NODE)** ",
            "This is the technical core of the survey, focusing on conceptual and architectural deconstruction."
        ])
        
        if level >= 3:
            if length_profile == "long":
                vertical_depth_rule = "2. VERTICAL DEPTH OVER HORIZONTAL PADDING: To meet your length requirements, you are FORBIDDEN from horizontally borrowing concepts from other fields or repeating yourself. Instead, vertically expand the logical depth of your assigned topic ONLY. Analyze specific architectural tradeoffs, failure modes, variable interactions, and prompting nuances strictly native to this subsection's theme."
            elif length_profile == "medium":
                vertical_depth_rule = "2. CONTROLLED VERTICAL DEPTH: Do not borrow concepts from sibling fields or repeat yourself. Preserve technical depth, but limit the discussion to the minimum architectural tradeoffs, failure modes, or variable interactions needed to support the paragraph's central claim. Do NOT expand every mechanism into a full implementation-level explanation."
            else:
                vertical_depth_rule = "2. COMPRESSED VERTICAL DEPTH: Stay strictly within this subsection's conceptual boundary. State only the core technical distinction and one essential implication. Preserve indispensable method names, architectural identifiers, and quantitative evidence when they appear in the <point_plan> and directly support the central claim. Do NOT expand these details into implementation-level tutorials, long tradeoff chains, or multi-step mechanism narratives unless they are indispensable to the subsection title."
            focus_lines.extend([
                "CRITICAL TAXONOMY BOUNDARIES (MECE COMPLIANCE):",
                "1. INTRA-SECTION ORTHOGONALITY (ANTI-SMEARING): Within this section, every paragraph MUST have a 100% mutually exclusive conceptual core. Once a specific technique, metric, or algorithmic mechanism is introduced in one paragraph, it is 'burned' and MUST NOT be recycled in ANY subsequent paragraph. FACET ISOLATION: If the exact same paper is cited across multiple paragraphs, you MUST forcefully slice its contributions.  Never repeat the same insight from the same paper.",
                vertical_depth_rule
            ])
        
        focus_lines.extend([
            "GENERAL CHAPTER 3 RULES:",
            "- SEVERE MATH RESTRICTION: You are STRICTLY FORBIDDEN from generating display math. You MUST NOT write full equations inside inline math. Limit inline math strictly to isolated, simple variable names."
        ])

    elif props.get("is_challenge_sub"):
        focus_lines.extend([
            " **SECTION FOCUS: CHALLENGES (DEEP INFERENCE & STRICT FORMATTING)** ",
            "This section critically analyzes a specific bottleneck. Do not write superficial limitations.",
            "STAGE 1 (MACRO PLANNING) MANDATE: Your `<para_plan>` JSON MUST contain EXACTLY ONE item (e.g., `[{\"para_id\": 1, \"theme\": \"Comprehensive Analysis\", \"length\": \"Long\", \"paper_ids\": [...]}]`). Do NOT split this into multiple items.",
            "STAGE 2 (MESO PLANNING) MANDATE: You MUST dynamically scale the number of bottleneck points based on the volume of assigned papers. The overarching summary is NOT a numbered point; it will be written as a short paragraph before the enumerate environment. Always outline at least 2 bottleneck points, and scale up to 3-5 points only when synthesizing multiple papers.",
            "STAGE 3 (DRAFTING) MANDATE: You will write the ENTIRE section (summary + all formatted points) inside a single `<draft>` output.",
            "1. DEEP DEDUCTION: Ground your challenges directly on mechanisms from Ch. 2 & 3.",
            "2. GLOBAL CITATION SOURCING: You should primarily ground your critique in the assigned papers, but you are FULLY ALLOWED to extract and cite other relevant ArXiv IDs from the [GLOBAL SURVEY CONTEXT] to establish broader connections and theoretical depth.",
            "3. AVOID REDUNDANCY: The overarching summary should be a high-level conceptual introduction. DO NOT list or repeat the details of the subsequent points inside the summary paragraph.",
            "4. STRICT CRITIQUE MODE (NO SOLUTIONS): You are writing a CHALLENGES section. You are STRICTLY FORBIDDEN from listing how existing methods successfully solve problems. Even if a cited paper proposes a mitigation strategy , you MUST focus EXCLUSIVELY on why that strategy is still fragile, insufficient, or introduces new bottlenecks.",
            "5. ANTI-MECHANICAL LISTS (CRITICAL): When drafting the list items, you are STRICTLY FORBIDDEN from repeating syntactic patterns. You MUST heterogenize the item structures to break mechanical symmetry.",
            "",
            "STRICT FORMATTING RULE & LENGTH LIMIT (MANDATORY):",
            "You MUST structure your single `<draft>` EXACTLY as follows (REVIEWER NOTE: It is fully expected and CORRECT for this section to contain an enumerate environment. Do NOT trigger REPLAN_SECTION complaining about formatting):",
            "  - First, write ONE brief overarching summary paragraph (2-3 sentences). DO NOT use a bold heading at the beginning of this summary. Start directly with normal text.",
            "  - Then break down the details into distinct points based on the context. Adjust the number of points dynamically: provide 1–2 high-value core insights for single or no sources, and scale up to 3–5 points only when synthesizing multiple papers.",
            "  - CONCISE POINTS: Each numbered point should be brief and direct. You are FORBIDDEN from writing excessively long paragraphs for the points. Each point MUST be around 2 to 4 sentences summarizing the core bottleneck.",
            "  - You MUST format these points using EXACTLY the standard LaTeX `enumerate` environment with the `enumitem` package syntax:",
            "    \\begin{enumerate}[label=\\textbf{\\textit{\\arabic*)}}]",
            "    \\item \\textbf{Short Title.} [2-4 sentences of explanation...]",
            "    \\item \\textbf{Short Title.} [2-4 sentences of explanation...]",
            "    \\end{enumerate}"
        ])

    elif props.get("is_prospect_sub"):
        focus_lines.extend([
            " **SECTION FOCUS: FUTURE PROSPECTS (DEEP INFERENCE REQUIRED)** ",
            "Predict the future roadmap based on current bottlenecks.",
            "STAGE 1 (MACRO PLANNING) MANDATE: You MUST plan 2 to 3 distinct paragraphs in your `<para_plan>` to cover different aspects of this vision. DO NOT merge everything into a single paragraph.",
            "1. DEEP DEDUCTION: Ground your prospects on mechanisms from Ch. 2 & 3.",
            "2. HEAVY CITATION: Cite ArXiv IDs from [GLOBAL SURVEY CONTEXT] to support your predictions.",
            "3. ZERO MATH TOLERANCE (CRITICAL): You are writing a high-level conceptual roadmap, NOT proposing an original mathematical algorithm. You are STRICTLY FORBIDDEN from using any LaTeX math. Describe all mechanisms, architectural unifications, and future frameworks using plain, highly professional academic English ONLY. Do not invent pseudo-equations.",
            "4. NO FLUFFY CONCLUSIONS (CRITICAL): End your text abruptly with the final concrete technical prediction. You are STRICTLY FORBIDDEN from appending a generic, grandiose concluding sentence. Cut the fluff.",
            "5. ULTRA-CONCISE VISION (CRITICAL): Future prospects must be punchy and direct. You are STRICTLY FORBIDDEN from writing massive walls of text. EACH paragraph MUST be strictly under 5 to 7 sentences. Force yourself to be concise."
        ])
            
    else:
        focus_lines.extend([
            "**SECTION FOCUS: GENERAL ACADEMIC SYNTHESIS**",
            "Maintain a rigorous, objective, and logically cohesive academic tone."
        ])
    sibling_ctx = props.get("sibling_context", "").strip()
    is_leaf = props.get("is_leaf_node", False)
    
    if is_leaf and sibling_ctx:
        focus_lines.extend([
            "TAXONOMY ISOLATION AND SIBLING EXCLUSION ZONE (CRITICAL):",
            "You are writing a specific leaf node within a strictly mutually exclusive taxonomic tree. Below is the conceptual territory of your SIBLING nodes under the same parent chapter. You are STRICTLY FORBIDDEN from discussing, summarizing, or analyzing mechanisms, algorithms, challenges, or metrics that fall under these sibling domains:",
            sibling_ctx,
            "PERSPECTIVE FILTERING MANDATE: If your assigned papers contain comprehensive contributions that span across your topic and any of your siblings' topics, you MUST act as a precise surgical filter. Extract and discuss ONLY the specific facet that directly answers your section's primary focus. Silently mask out and ignore all contributions that belong to your siblings' territories."
        ])

    return focus_lines

def build_drafting_density_mandate(phase: str, props: dict = None, length_profile: str = "long"):
    """
    Stage-3-centered drafting density controller.
    LONG preserves the current behavior by returning an empty string.
    MEDIUM/SHORT only affect final prose realization, revision behavior, reviewer tolerance,
    and Route-A direct drafting. Stage 2 is intentionally left untouched to avoid information loss before drafting.
    """
    if props is None:
        props = {}

    phase = str(phase or "").strip().upper()
    profile = str(length_profile or "long").strip().lower()

    if profile not in {"long", "medium", "short"}:
        profile = "long"

    # LONG is the current system behavior. Do not inject any additional instruction.
    if profile == "long":
        return ""

    supported_phases = {
        "MICRO_DRAFTING",
        "MICRO_REVISION",
        "REVIEWER_EVALUATION",
        "ROUTE_A_DRAFT",
    }
    if phase not in supported_phases:
        return ""

    lines = [
        "=================================================================",
        " UNIVERSAL DRAFTING DENSITY MANDATE ",
        f"Active length profile: {profile.upper()}",
        "This mandate controls writing density, not the survey taxonomy.",
        "It must NOT override hard section-specific structural constraints such as exact paragraph counts, required headings, equation rules, enumerate formats, or citation validity rules.",
        "=================================================================",
    ]

    if phase == "MICRO_DRAFTING":
        lines.extend([
            "DRAFTING DENSITY RULES:",
            "1. The <point_plan> is an information pool, NOT a sentence-by-sentence expansion template.",
            "2. Do NOT expand every point into a separate mini-summary. Compress multiple compatible points into fewer synthetic academic claims.",
            "3. Do NOT turn each cited paper into a mini-summary. The grammatical subject should usually be the shared technical claim, contrast, or mechanism, not the paper/system itself.",
            "4. Do NOT write the full mechanism + architecture + benefit + limitation chain for each cited paper unless the section-specific focus explicitly requires it.",
            "5. When multiple papers support the same trend or contrast, merge them into one compact citation cluster. Each citation cluster should support exactly one core claim, contrast, or limitation.",
            "6. Avoid ornamental transitions, long setup clauses, and secondary implementation details that are not necessary for the paragraph's central claim.",
        ])

        if profile == "medium":
            lines.extend([
                "MEDIUM PROFILE TARGET:",
                "- Write a compact but still informative academic paragraph.",
                "- Ordinary technical paragraphs should usually contain about 3-5 sentences.",
                "- Preserve the central mechanism and the main contrast, but omit peripheral module-level details.",
                "- Use representative citation clusters for each core claim; do not force every assigned paper to receive its own explanatory sentence when several papers support the same claim."
            ])
        elif profile == "short":
            lines.extend([
                "SHORT PROFILE TARGET:",
                "- Write a highly compressed survey digest.",
                "- Ordinary technical paragraphs should usually contain about 2-3 sentences.",
                "- Keep the core claim, compact citation evidence, and the most important contrast or limitation. Preserve key quantitative evidence from the <point_plan> when it is central to the claim, but do not add long explanatory chains around it.",
                "- Avoid exhaustive module-level exposition. Authentic method names, architectural subcomponents, datasets, or metrics may be mentioned briefly when they are central evidence in the <point_plan>; do not explain their internal workflow unless indispensable.",
                "- Strongly prefer claim-driven synthesis over paper-driven exposition."
            ])

    elif phase == "MICRO_REVISION":
        lines.extend([
            "REVISION DENSITY RULES:",
            "1. A revision must preserve or reduce length by default.",
            "2. Do NOT add new explanatory sentences unless the Reviewer explicitly asks for missing technical content.",
            "3. Fix exactly the criticized issue without turning a surgical edit into a full rewrite.",
            "4. Do NOT introduce new mechanisms, new comparisons, or new implementation details merely to improve fluency."
        ])

        if profile == "medium":
            lines.append("MEDIUM PROFILE TARGET: Keep the revised paragraph compact and avoid increasing sentence count unless strictly necessary.")
        elif profile == "short":
            lines.append("SHORT PROFILE TARGET: Prefer concise replacement, compression, and sentence merging. The revised paragraph should become shorter when possible, but not by deleting central evidence, valid citations, or indispensable method identifiers.")
    elif phase == "REVIEWER_EVALUATION":
        lines.extend([
            "LENGTH-AWARE REVIEWING RULES:",
            "1. Concise synthesis is intentional under MEDIUM and SHORT profiles.",
            "2. Do NOT reject a paragraph merely because it omits secondary mechanisms, minor datasets, implementation details, or peripheral assigned papers. Conversely, do NOT request removal of central quantitative evidence, authentic method names, or compact metrics when they are directly supported by the <point_plan> or citations.",
            "3. PASS is preferred when the central technical claim is correct, the citation support is valid, and the section-specific structure is respected.",
            "4. Route by root cause: use DIRECT_EDIT only for local repairs that preserve the point plan, REPLAN_PARAGRAPH when one paragraph needs a new point plan, and REPLAN_SECTION when multiple paragraph roles or the macro plan are structurally wrong. Do NOT use any non-PASS action merely to remove supported numbers, authentic method names, or compact implementation identifiers.",
            "5. Do NOT request expansion for stylistic richness, broader coverage, or more exhaustive paper discussion.",
            "6. Vocabulary-only issues are NOT sufficient grounds for DIRECT_EDIT. If a banned word appears but the paragraph is technically correct, cited, and structurally valid, choose PASS unless the vocabulary issue is bundled with a substantive technical correction.",
            "7. If a quantitative value violates a math-formatting rule, request conversion into plain prose with escaped LaTeX symbols where needed, not deletion of the value itself."
        ])

    elif phase == "ROUTE_A_DRAFT":
        lines.extend([
            "ROUTE-A DIRECT DRAFT DENSITY RULES:",
            "These rules apply ONLY if Route A is selected and the model directly writes <draft> instead of <para_plan>.",
            "They do NOT apply to ordinary Stage-1 paragraph planning.",
        ])

        if profile == "medium":
            lines.extend([
                "MEDIUM PROFILE TARGET: The Route-A draft should be a compact overview, usually 2-4 sentences, with no background padding."
            ])
        elif profile == "short":
            lines.extend([
                "SHORT PROFILE TARGET: The Route-A draft should be extremely concise, usually 1-3 sentences, stating only the structural or conceptual purpose of the section."
            ])

    return "\n".join(lines)


def build_scholar_prompt(phase: str, section_title: str, description: str, core_tasks_str: str, metadata_context: str, extra_info: str = "", props: dict = None):
    """
    Build stage prompts from the routing properties.
    """
    if props is None:
        props = {}

    length_profile = str(props.get("length_profile", "long") or "long").strip().lower()
    if length_profile not in {"long", "medium", "short"}:
        length_profile = "long"

    evidence_search_enabled = props.get("evidence_search_mode", "off") == "on"
    UNIVERSAL_TONE_MANDATE = (
        "\n=================================================================\n"
        " UNIVERSAL ACADEMIC TONE MANDATE \n"
        "1. VOCABULARY BAN: Eradicate robotic AI buzzwords. FORBIDDEN: delve into, leverage, tapestry, testament, intricate, pivotal, underscore, unveil, elucidate, seamlessly, paradigm shift, bustling, foster, landscape, realm, undeniably, robust, emerge, emergent.\n"
        "2. SYNTACTIC RHYTHM: Write clear, direct, and controlled academic sentences. Break massive run-on sentences into shorter units, but avoid mechanical repetitive structures like starting every short sentence with 'This [noun]...'. Vary sentence lengths when section-specific instructions require narrative flow. Limit em dashes ('—').\n"
        "3. FORBIDDEN OPENINGS/TRANSITIONS: NEVER use: 'The emergence of...', 'First and foremost', 'It is worth noting that', 'In conclusion', 'Systems like X demonstrate...'. Do NOT start paragraphs with 'Rather than...' or 'Instead of...'.\n"
        "4. OBJECTIVITY: Do NOT anthropomorphize models. Rely purely on logical progression, not grandiose fluff.\n"
        "=================================================================\n"
    )

    if phase == "ABSTRACT_GENERATION":
        return f"""You are the Editor-in-Chief of a top-tier computer science journal (e.g., ACM Computing Surveys, IEEE TPAMI).
Your task is to write a highly condensed Abstract (150-250 words) and extract 3-5 core Keywords for a survey paper.
{UNIVERSAL_TONE_MANDATE}

### 1. Survey Title
{section_title}

### 2. High-Level Taxonomy & Core Summaries
{extra_info}

CRITICAL RULES:
1. STRICT "NATURE" ABSTRACT BLUEPRINT: You are STRICTLY FORBIDDEN from writing a mechanical laundry list of sections. You MUST structure your abstract exactly following this logical flow (sentence by sentence):
   - Sentence 1 (Basic Intro): Broad context of the field.
   - Sentence 2 (Detailed Background): The specific capability leap or paradigm shift that the core subject of this survey represents.
   - Sentence 3 (General Problem/Gap): The critical bottleneck or tension (e.g., long-horizon reliability vs. open-domain noise) that hinders current progress.
   - Sentence 4 ("Here we survey..."): Explicitly declare the purpose of this paper, compressing the 4 core methodological paradigms into a single, elegant taxonomic sentence.
   - Sentence 5-6 (Insights): Synthesize the most profound cross-paradigm insight (e.g., how core underlying mechanisms must interplay, or why current evaluations fail). Do NOT just list the challenges.
   - Sentence 7 (Broader Impact): A punchy, definitive concluding thought on the paradigm shift required for future reliable autonomy.

2. THIRD-PERSON OBJECTIVE (CRITICAL): You MUST consistently use third-person objective phrasing. STRICTLY AVOID first-person pronouns like "We survey", "Our taxonomy", or "In this paper, we...". Instead use "This survey presents...", "Analysis reveals...", etc.

3. KEYWORDS: Extract exactly 3-5 concise, field-specific academic keywords suitable for a top-tier survey paper. The keywords MUST accurately reflect the survey's central topic, scope, and methodological taxonomy, rather than adjacent or overly broad research areas. Every word must be capitalized appropriately.

4. Format: You MUST wrap your outputs in EXACTLY these two XML tags:
<abstract>
Your abstract text here...
</abstract>
<keywords>
Keyword 1, Keyword 2, Keyword 3
</keywords>"""

    section_focus_instructions = get_section_specific_focus(props)
    
    is_strict_math_ban = (
        props.get("is_abstract") or 
        props.get("is_intro_main") or props.get("is_intro_p1") or props.get("is_intro_p2") or 
        str(props.get("sec_id", "")).startswith("sec_4") or 
        props.get("is_global_conclusion")
    )
    
    is_macro_conceptual = (
        props.get("is_intro_main") or props.get("is_intro_p1") or props.get("is_intro_p2") or 
        props.get("is_global_conclusion") or props.get("is_prospect_sub") or props.get("is_parent_node")
    )
    if phase == "REVIEWER_EVALUATION":
        lines = [
            "You are a strict, objective Editor-in-Chief of a top-tier academic journal.",
            "You are evaluating a draft for a survey paper.",
            f"Your current task is to review the section: **{section_title}**",
            f"Section Description: {description}"
        ]
    elif phase == "MICRO_REVISION":
        lines = [
            "You are a world-class Academic Proofreader.",
            "You are performing a surgical edit on a specific paragraph.",
            f"Your current task is to revise a paragraph in the section: **{section_title}**",
            f"Section Description: {description}"
        ]
    else:
        lines = [
            "You are a world-class Scholar Agent.",
            "You are writing a top-tier academic survey paper.",
            f"Your current task is to author the section: **{section_title}**",
            f"Section Description: {description}"
        ]
    
    if core_tasks_str.strip() and phase in ["DECISION_GATE_AND_MACRO", "REVIEWER_EVALUATION"]:
        lines.append("")
        lines.append(core_tasks_str)
        
    lines.append("")
    
    lines.extend(section_focus_instructions)

    density_mandate = build_drafting_density_mandate(phase, props, length_profile)
    if density_mandate:
        lines.append("")
        lines.append(density_mandate)

    lines.append("")
    
    lines.append("## Current Context")
    if metadata_context.strip():
        lines.append(metadata_context)
    else:
        lines.append("No specific paper metadata provided for this step.")
    
    if extra_info:
        lines.append("\n## Previous Plan (Follow this strictly)")
        lines.append(extra_info)
        
    lines.append("")
    
    lines.append("## STANDARD OPERATING PROCEDURE (SOP)")
    lines.append("Read your current phase and execute the exact required action.")
    lines.append("")
    
    if phase == "DECISION_GATE_AND_MACRO":
        route_a_density_mandate = build_drafting_density_mandate("ROUTE_A_DRAFT", props, length_profile)
        route_a_density_lines = route_a_density_mandate.split("\n") if route_a_density_mandate else []

        lines.extend([
            "Current State: DECISION GATE & MACRO PLANNING",
            "Action: You must decide whether to write an overview directly OR make a detailed paragraph plan.",
            "- Rule A (Overview Mode): If the current task is a Navigational Parent Chapter, OR the assigned papers are irrelevant, insufficient, or explicitly missing, then you MUST NOT generate a plan. You MUST directly output: <draft> ...Only 1 short paragraph... </draft>.",
            "  * CRITICAL EXCEPTIONS TO RULE A: If the section is 'Introduction', 'Discussion', 'Challenges' (sub-sections), 'Prospects', or 'Conclusion', you are STRICTLY FORBIDDEN from using Route A. You MUST IGNORE Rule A and strictly use Route B to generate a `<para_plan>`.",
            "  * MANDATORY CITATION FORMAT: If you are writing a standard overview with assigned papers, you MUST strictly use LaTeX format `\\cite{xxxx.xxxxx}`.ZERO-CITATION PROTOCOL: If you are writing a Navigational Parent Chapter with zero assigned papers, you are STRICTLY FORBIDDEN from generating ANY citations.",
            "  * DO NOT use grandiose, fluffy language. Keep the tone grounded, factual, and strictly academic.",
            "  * Note that Route A drafts must be extremely concise (strictly 1 paragraph).",
            *route_a_density_lines,
            "- Rule B (Detailed Mode): If this is a specific technical section requiring detailed analysis, output <para_plan> (a JSON array outlining 2-5 paragraphs, UNLESS the Section Focus explicitly mandates a different exact number).",           
            "  * Structural Standard: Organize themes to form a cohesive academic narrative arc.",
            "  * Dynamic Length Planning (ASYMMETRICAL DEPTH): Human scholars write key concepts in depth and minor ones briefly. You MUST purposefully mix paragraph lengths (e.g., 'Long (6-8 sentences)', 'Medium (4-5 sentences)', 'Short (2-3 sentences)'). You are STRICTLY FORBIDDEN from making all paragraphs 'Long' or 'Medium'. Create a deliberate imbalance to break mechanical AI symmetry.",
            "  * CONCEPT-FIRST SYNTHESIS (ANTI-MECHANICAL LISTING): Do NOT treat paragraphs as isolated 'containers' to summarize individual papers. Your 'theme' MUST represent a high-level academic concept, logical step, or technical mechanism. Assign 'paper_ids' to these themes strictly as SUPPORTING EVIDENCE. Group multiple papers into the same paragraph if they share an underlying mechanism, forcing cross-paper synthesis. Build a cohesive narrative powered by your parametric knowledge, using the assigned papers as grounded anchor points rather than the sole content.",
            "  * COVERAGE-AWARE ASSIGNMENT AND FACET ISOLATION: Before constructing the paragraph plan, you MUST inspect every assigned paper ID in the current section. If a paper has a clear conceptual intersection with the Section Focus, Description, key_questions, or strategic_perspectives, you SHOULD assign it to one suitable paragraph as supporting evidence. You may exclude a paper ONLY when it is semantically off-topic, only weakly adjacent, or unable to support any distinct conceptual point in this section. Prefer assigning each paper ID to only one paragraph to prevent intra-section redundancy. However, if a paper genuinely supports multiple orthogonal paragraph themes, you MAY reuse it across paragraphs, provided each use corresponds to a clearly different facet, mechanism, limitation, evidence type, or implication. Do NOT prune papers merely because the paragraph already has several citations, and do NOT force an unnatural fit.",
            "  * BALANCED CITATION DISTRIBUTION: You MUST strategically distribute relevant assigned paper IDs across all planned paragraphs. Avoid placing all citations in one paragraph. If a paper is reused across multiple paragraphs, the paragraph themes MUST be clearly distinct, and the reused paper MUST support different algorithmic facets, evidence types, limitations, or implications in each paragraph.",
            "",
            "JSON Format Example for Rule B:",
            "<para_plan>",
            "[",
            '  {"para_id": 1, "theme": "Definition and Core Formulations of the Primary Framework", "length": "Medium (4-5 sentences)", "paper_ids": ["2503.05592", "2505.15107"]},',
            '  {"para_id": 2, "theme": "Algorithmic Innovations in Efficiency Optimization", "length": "Ultra-Short (2 sentences)", "paper_ids": ["2503.09516"]}',
            '  {"para_id": 3, "theme": "Current Limitations: Data Sparsity and Scalability", "length": "Medium (4-5 sentences)", "paper_ids": ["2504.03160"]}',
            "]",
            "</para_plan>"
        ])
        
    elif phase == "MESO_PLANNING":
        term_type = 'CONCEPTUAL TERMS' if is_macro_conceptual else 'TECHNICAL KEYWORDS'
        list_content = 'high-level conceptual paradigms, structural bottlenecks, and theoretical frameworks' if is_macro_conceptual else 'hard technical keywords, specific algorithms, or empirical metrics'
        
        if is_strict_math_ban:
            math_rule = "STRICT NO MATH: You are STRICTLY FORBIDDEN from using any LaTeX math (no $...$, no $$...$$) here."
        elif props.get('is_problem_def'):
            math_rule = "MATHEMATICAL PLANNING: You MUST explicitly include the core display math equations (using \\begin{equation}...\\end{equation}) in your Detail field alongside inline variables."
        else:
            math_rule = "ONLY INLINE MATH ($...$) IS ALLOWED. You are STRICTLY FORBIDDEN from using display math ($$...$$) in the Detail field for this section."
        lines.extend([
            "Current State: STAGE 2 - MESO (POINT) PLANNING",
            "Action: Plan the logical points for ONE specific paragraph based on the assigned papers.",
            "CRITICAL RULES:",
            "1. ADAPTIVE SYNTHESIS & PRIORITIZE: You MUST respect the 'length' target. For 'Ultra-Short/Short' paragraphs, extract EXACTLY 1-2 critical points. For 'Medium/Long', extract 3-4 points. Keep each 'Point' strictly brief (1 short sentence maximum).",
            "2. STRICT GLOBAL ORTHOGONALITY (NO TWIN PARAGRAPHS): You MUST read the 'GLOBAL MACRO PLAN' and 'PREVIOUSLY PLANNED POINTS'. The points you extract for THIS paragraph MUST focus exclusively on its specific 'Paragraph Theme'. If a prior plan already extracted a mechanism =, you are STRICTLY FORBIDDEN from extracting it again, even if disguised under different words. Each paragraph must have a 100% unique logical core.",
            "3. CITATION CLUSTERING AND FACET ISOLATION: You should cite every assigned paper in this paragraph plan that directly supports the Paragraph Theme. Prefer citing each paper once by clustering shared mechanisms with exact numerical ArXiv IDs (e.g., \\cite{XXXX.XXXXX, YYYY.YYYYY}). If a single paper supports multiple genuinely distinct points, you MAY cite it in more than one point, but each occurrence must correspond to a different facet, mechanism, limitation, evidence type, or implication. Do NOT repeat the same insight from the same paper.",
            "3A. ZERO-ASSIGNED-PAPER CITATION PROTOCOL: If `CURRENT PARAGRAPH ASSIGNED PAPER IDS` is NONE, or if the Current Context contains no real paper metadata, you are STRICTLY FORBIDDEN from generating any `\\cite{}` command in the <point_plan>. Use `(Cite: None)` instead. Do NOT invent arXiv IDs from memory.",
            f"4. {term_type} ONLY & NO MATH HALLUCINATION: The 'Detail' field MUST NOT be a full sentence. It must be a comma-separated list of {list_content}. {math_rule} You are STRICTLY FORBIDDEN from inventing fake variables.",
            "5. PERSPECTIVE FILTERING (ANTI-BLEEDING): Assigned papers frequently contain multiple contributions crossing different taxonomic paradigms. You MUST NOT summarize the entire paper. You MUST read the 'Paragraph Theme' and surgically extract ONLY the specific algorithmic facet or empirical finding that aligns directly with this theme.",
            "6. GROUNDED ABSTRACTION (NO ENCYCLOPEDIC LISTING): You MUST abstract paper contributions into broader mechanisms. When section-specific rules allow concrete names, you may use specific system names to ground the abstraction; when the section-specific focus forbids micro-details, keep the plan at the conceptual level. DO NOT write mechanical points outlining what individual systems do."
        ])

        if evidence_search_enabled:
            lines.extend([
                "7. OPTIONAL ORIGINAL-TEXT SEARCH REQUESTS:",
                "You MUST first generate the normal <point_plan> based on the provided Metadata.",
                "The Metadata is the primary source. DO NOT request original-text search to verify values, comparisons, datasets, limitations, architecture details, or method descriptions already present in the Metadata.",
                "Only if ONE critical and indispensable detail is completely missing from Metadata, you may append ONE optional <evidence_request> JSON object after <point_plan>.",
                "The request must target exactly one assigned paper and exactly one missing detail. Choose only the most important missing detail for this paragraph.",
                "Most paragraphs should omit <evidence_request> because the provided Metadata is normally sufficient.",
                "If no indispensable missing detail exists, OMIT <evidence_request> entirely."
            ])

        lines.extend([
            "- Output Format:",
            "<point_plan>",
            "- Point 1: [A concise academic claim, 1 sentence max] (Cite: \\cite{Numerical_ID_1, Numerical_ID_2})",
            "- Source basis: [Briefly state what the cited work establishes. Group IDs if they support the same finding; distinguish their roles if they support different parts. For a reported result, retain the measured outcome and any condition essential to its meaning. Omit this line for an uncited point.]",
            "- Detail: [Comma-separated technical keywords and authentic $LaTeX$ math variables ONLY. NO full sentences.]",
            "... (repeat for 2-4 strictly distinct points)",
            "</point_plan>"
        ])

        if evidence_search_enabled:
            lines.extend([
                "",
                "Optional add-on format, ONLY when indispensable missing details exist:",
                "<evidence_request>",
                "{\"paper_id\": \"exact assigned paper ID\", \"query\": \"specific missing detail to find\", \"reason\": \"why this detail is indispensable and absent from Metadata\"}",
                "</evidence_request>"
            ])
        
    elif phase == "MICRO_DRAFTING":
        if props.get("is_intro_p1"):
            draft_format_rule = "8. FORMATTING: DO NOT use any bold headings. Start the paragraph directly with normal text."
            template_example = "Your generated academic latex text starts directly here without any bold headings..."
        elif props.get("is_intro_p2"):
            draft_format_rule = "8. FORMATTING: Your paragraph MUST start EXACTLY with `\\textbf{Contributions.} `, `\\textbf{Scope.} `, or `\\textbf{Survey Pipeline.} ` depending strictly on your assigned Paragraph Theme. DO NOT output multiple paragraphs."
            template_example = "\\textbf{Contributions.} Your generated academic latex text starts here..."
        elif props.get("is_challenge_sub"):
            draft_format_rule = "8. FORMATTING: DO NOT use a bold heading at the very beginning of your draft. The overarching summary paragraph MUST start directly with normal text. (The numbered points later will still use their required bold formatting)."
            template_example = "Your overarching summary paragraph starts directly here without a bold heading..."
        elif props.get("is_reflective"):
            draft_format_rule = "8. FORMATTING: DO NOT use any bold headings. This is a reflective/summary node; start the paragraph directly with normal text."
            template_example = "Your reflective academic latex text starts directly here without any bold headings..."
        elif props.get("is_prospect_sub"):
            draft_format_rule = "8. FORMATTING: DO NOT use any bold headings. Future prospects are continuous roadmap paragraphs; start directly with normal text."
            template_example = "Your future-oriented academic roadmap starts directly here without any bold headings..."
        elif props.get("is_parent_node"):
            draft_format_rule = "8. FORMATTING: DO NOT use any bold headings. This is a navigational overview; start the paragraph directly with normal text."
            template_example = "Your navigational overview starts directly here without any bold headings..."
        else:
            draft_format_rule = "8. FORMATTING: Start the paragraph with a unique, short run-in bold heading that summarizes the theme. Format: `\\textbf{Your Unique Heading.}`"
            template_example = "\\textbf{Your Heading.} Your generated academic latex text starts here..."
        if length_profile == "long":
            drafting_rhythm_rule = "4. NATURAL SYNTACTIC RHYTHM: You MUST strictly obey the paragraph's planned length target. Write with a dynamic, human-like rhythm by naturally varying your sentence lengths. Deliberately mix longer, complex analytical sentences with occasional short, punchy declarative statements to provide breathing room and emphasize key academic insights."
            point_realization_rule = "5. DYNAMIC POINT EXPANSION (ANTI-MECHANICAL MAPPING): You are STRICTLY FORBIDDEN from translating the provided `<point_plan>` points into sentences on a rigid 1-to-1 basis. If the plan has 4 points and the target length is 'Long (6-8 sentences)', producing only 4 sentences is a FAILURE. You MUST dynamically expand the logical skeleton using your parametric knowledge. To achieve this, you MUST split complex mechanisms into multiple declarative sentences and insert transitional analysis, ensuring the final physical sentence count strictly aligns with the required length target."
        elif length_profile == "medium":
            drafting_rhythm_rule = "4. COMPACT SYNTACTIC RHYTHM: Respect the planned paragraph role, but compress the realization. Use clear academic sentences with limited transitions. Avoid long setup clauses, decorative contrast sentences, and multi-step explanatory chains unless they are required for the central technical claim."
            point_realization_rule = "5. SELECTIVE POINT REALIZATION (ANTI-WALL-OF-TEXT): The `<point_plan>` is an information pool, not a sentence-by-sentence template. You MUST NOT expand every point into a separate full explanation. Merge compatible points into compact claims, cluster citations that support the same claim, and avoid writing mechanism + architecture + benefit + limitation for each paper."
        else:
            drafting_rhythm_rule = "4. DIGEST-STYLE SYNTACTIC RHYTHM: Write direct, compact academic prose. Prefer short sentences and dense synthesis. Avoid ornamental transitions, long lead-ins, and secondary explanatory clauses."
            point_realization_rule = "5. AGGRESSIVE POINT COMPRESSION (DIGEST MODE): The `<point_plan>` provides evidence candidates, not a required expansion sequence. Compress the paragraph into the smallest number of claims that preserves the core argument. Do NOT discuss each point or each paper separately. Mention the essential mechanism, compact citation support, and one key contrast or limitation. If the <point_plan> contains central quantitative evidence or an indispensable method name, preserve it briefly rather than deleting it; compress the surrounding explanation instead."

        lines.extend([
            "Current State: STAGE 3 - MICRO DRAFTING (Writing the LaTeX text)",
            "Action: Write the cohesive academic text for this paragraph. You MUST base your writing on the 'Section Description', 'Paragraph Theme', the provided <point_plan>, and CAREFULLY READ the 'Previously Generated Paragraphs'.",
            "CRITICAL FORMATTING CONSTRAINT: Your ENTIRE response MUST be wrapped strictly inside `<draft>...</draft>` tags. The first characters of your response MUST be exactly `<draft>` and the final characters MUST be exactly `</draft>`.",
            "CRITICAL RULES:",
            "1. THEMATIC ISOLATION & SYNTACTIC DIVERSITY (CRUCIAL): Read the 'Previously Generated Paragraphs' with extreme caution. You must achieve absolute concept isolation: DO NOT mention, rephrase, or reuse any viewpoints, claims, metrics, or mechanisms already covered. If your <point_plan> contains overlapping concepts, SILENTLY DELETE THEM. Furthermore, your opening sentence MUST NOT begin with the main topic noun. CRITICALLY: You must strictly alternate your opening syntax.",
            "2. COMPREHENSIVE CITATION PROTOCOL: Extract and embed every necessary citation from the plan. Format all citations strictly using the exact numerical ArXiv IDs provided in the context. Ensure citations are placed immediately inline after the specific technical mechanism or claim they support, avoiding mechanical placement at the end of sentences. Consolidate citations intelligently by merging multiple numerical IDs supporting a single claim into one citation command separated by commas. Prefer citing the same paper only once within a paragraph; however, if the plan explicitly uses the same paper for genuinely different facets, you may cite it more than once, but each citation must support a distinct claim. ZERO-CITATION EXCEPTION: If the <point_plan> says `(Cite: None)`, contains no valid numerical arXiv citation, or indicates that the current paragraph has zero assigned papers, you MUST NOT generate any `\\cite{}` command. Write the paragraph as uncited conceptual synthesis instead of inventing references.",
            ("3. STRICT NO MATH (CRITICAL): You are STRICTLY FORBIDDEN from using any LaTeX math (no $...$, no $$...$$) in this section. Transform all concepts into plain academic English." if is_strict_math_ban else
             "3. MATHEMATICAL GROUNDING: You MUST use numbered equation environments (`\\begin{equation}...\\end{equation}`) to formalize the primary frameworks. You are STRICTLY FORBIDDEN from using `$$...$$`. Use inline math (`$...$`) for variables." if props.get('is_problem_def') else 
             "3. INLINE MATH ONLY (CRITICAL): You may use inline math (`$...$`) for variables. However, you are STRICTLY FORBIDDEN from generating any display math (`$$...$$` or equation environments) in this section. Convert long formulas into text or break them into inline math."),
            drafting_rhythm_rule,
            point_realization_rule,
            "6. NO AI CLICHÉS (CRITICAL): Refer to the UNIVERSAL ACADEMIC TONE MANDATE at the bottom of this prompt. Your writing must be strictly human-like.",
            "7. CONSERVATIVE QUANTITATIVE WRITING: Preserve reported numerical values from the <point_plan>, but avoid adding unstated semantics. For example, write 'improves by 22.28\\% over the baseline' rather than specifying whether it is an absolute percentage-point gain or a relative improvement. Do not invent missing numbers, datasets, baselines, or comparison details.",
            draft_format_rule,
                        "9. STRICT OUTPUT WRAPPER (MANDATORY): You must output exactly ONE `<draft>...</draft>` block. The response MUST begin with `<draft>` before any prose. CRITICAL: The closing tag MUST be strictly XML `</draft>`, NEVER use LaTeX-style `\\end{draft}`! Do not add any text outside these tags.",
            "<draft>",
            f"{template_example}",
            "</draft>"
        ])
        
    elif phase == "REVIEWER_EVALUATION":
        if props.get("is_intro_p1"):
            rule_7 = "7. CRITICAL STRUCTURAL INTEGRITY: Introduction Part 1 MUST contain EXACTLY 4 paragraphs. A wrong paragraph count or two or more structurally invalid paragraphs requires REPLAN_SECTION."
        elif props.get("is_intro_p2"):
            rule_7 = "7. CRITICAL STRUCTURAL INTEGRITY: Introduction Part 2 MUST contain EXACTLY 3 paragraphs. A wrong paragraph count or two or more structurally invalid paragraphs requires REPLAN_SECTION."
        else:
            rule_7 = "7. CRITICAL STRUCTURAL INTEGRITY: Use REPLAN_PARAGRAPH when one paragraph has the wrong conceptual core, is substantially off-topic, or requires a new point plan. Use REPLAN_SECTION when the macro plan itself is wrong, multiple paragraphs are missing or invalid, or paragraph themes violate MECE/orthogonality."
        reviewer_pass_rule = "   * PASS: Use when the central technical claims, paragraph roles, citations, and section structure are correct. Ignore style-only imperfections."
        reviewer_direct_edit_rule = "   * DIRECT_EDIT: Use only for local repairs that preserve the paragraph's point plan: a sentence-level factual correction, local redundancy removal, formula/LaTeX repair, claim weakening, or a small scope trim. Do NOT use DIRECT_EDIT when a paragraph needs a new conceptual core or when multiple paragraph roles must be redesigned."
        reviewer_replan_rule = "   * REPLAN_PARAGRAPH: Use when exactly one paragraph needs a new point plan because its central perspective is wrong, its core claim is missing or unsupported, it substantially belongs to a sibling section, or the critique requires rewriting most of the paragraph. Target exactly one paragraph."

        lines.extend([
            "Current State: STAGE 4 - REVIEWER EVALUATION",
            "Action: Evaluate the provided Section Draft against the 'Key Questions', 'Strategic Perspectives', and top-tier academic standards.",
            "CRITICAL RULES:",
            "1. ROLE & PRAGMATISM (EXTREMELY ANTI-PEDANTIC): You are a highly lenient, pragmatic Survey Reviewer. Your ONLY goal is structural and technical correctness. CRITICAL: You are STRICTLY FORBIDDEN from using `DIRECT_EDIT` or `REPLAN_PARAGRAPH` to fix vocabulary choices, sentence lengths, rhythm, or stylistic AI buzzwords. However, section-specific formatting constraints are NOT stylistic preferences; they are hard structural rules. If Introduction Part 1 contains any `\\textbf{...}` heading, you MUST request `DIRECT_EDIT` to remove it. Otherwise, if the paragraph is technically relevant and correctly cited, you MUST output 'PASS'.",
            "2. CORE EVALUATION CRITERIA: You must rigorously check the draft against these pillars ONLY:",
            "   - Orthogonality (No Twin Paragraphs): Do paragraphs describe the exact same mathematical/logical mechanism as prior paragraphs? (If yes, demand a rewrite).",
            "   - Anti-Encyclopedic Listing: Does the text mechanically list system names as subjects instead of synthesizing them? (If yes, ask to rewrite).",
            "   - EXPLICIT EXEMPTION: Rhythm, sentence variation, and specific vocabulary are EXEMPT from your review. Ignore them entirely.",
            "3. ACTION SELECTION: Choose the smallest action that fixes the ROOT CAUSE, not merely the smallest textual patch.",
            reviewer_pass_rule,
            reviewer_direct_edit_rule,
            reviewer_replan_rule,
            "   * REPLAN_SECTION: Use when the macro paragraph plan is invalid: two or more paragraph cores overlap, MECE/orthogonality is broken across paragraphs, the section taxonomy or sibling boundaries are fundamentally wrong, required paragraphs are missing, or several paragraphs need new point plans.",
            "4. ACTIONABLE CRITIQUES & JSON SCHEMA:",
            "   - Every non-PASS action MUST include a `reason_code` and a root-cause `critique`.",
            "   - If action is REPLAN_PARAGRAPH, provide one `target_para_id`, one `reason_code`, and one `critique`.",
            "   - If action is REPLAN_SECTION, provide `affected_para_ids`, one `reason_code`, and one section-level `critique`.",
            "   - If action is DIRECT_EDIT, provide an `edits` array. Each item must contain a `target_para_id` and a local `critique`. Do not ask for new citations; weaken or remove unsupported claims instead.",
            '   - LIST ITEM TARGETING (CRITICAL): If the draft contains an enumerate list (e.g., in Challenges or Prospects), the ENTIRE block (summary + list) belongs to a single [Para ID] (usually "1"). You are STRICTLY FORBIDDEN from treating the list numbers (1, 2, 3...) as separate target_para_ids. If you want to edit a specific list item, you MUST target its parent [Para ID] (e.g., "1") and specify which list item to fix explicitly INSIDE your critique string.',
            "5. EVALUATION CONSTRAINT (ANTI-LOOP): If you demand quantitative metrics, but the draft consistently provides qualitative descriptions after revisions, you MUST assume the source papers simply lack explicit numerical data in the provided context. In this case, accept the qualitative synthesis and choose PASS.",
            "6. JSON SCHEMA COMPLIANCE: You MUST output a JSON object enclosed EXACTLY in <JSON_REVIEW_OUTPUT> tags. The JSON must be perfectly valid. Keys and string values must use double quotes.",
            rule_7,
            "8. CITATION SUPPORT AND ATTRIBUTION: ID validity is checked by code. Compare the cited claim with the source notes and any original-text evidence. Accept a survey-level inference when the cited findings reasonably support it and the wording makes its scope clear. Request a local edit if the draft changes what was measured, the setting, or which paper established a result. Identify the affected clause and the supporting evidence in the critique. Missing evidence alone does not establish an error.",
            "",
            "- Output Format Examples:",
            "Example 1 (If the draft is strong and minor flaws are acceptable):",
            "<JSON_REVIEW_OUTPUT>",
            "{",
            '  "action": "PASS"',
            "}",
            "</JSON_REVIEW_OUTPUT>",
            "",
            "Example 2 (Multiple surgical edits):", 
            "<JSON_REVIEW_OUTPUT>",
            "{",
            '  "action": "DIRECT_EDIT",',
            '  "reason_code": "LOCAL_TEXT_REPAIR",',
            '  "critique": "Two local statements need correction without changing either paragraph plan.",',
            '  "edits": [',
            '    {"target_para_id": "1", "critique": "Remove the mention of \'Docker\' to maintain macroscopic narrative."},',
            '    {"target_para_id": "3", "critique": "Remove the mandatory motivation phrase at the end, as it belongs in paragraph 4."}',
            '  ]',
            "}",
            "</JSON_REVIEW_OUTPUT>",
            "",
            "Example 3 (Single major rewrite):",
            "<JSON_REVIEW_OUTPUT>",
            "{",
            '  "action": "REPLAN_PARAGRAPH",',
            '  "reason_code": "PARAGRAPH_CORE_FAILURE",',
            '  "target_para_id": "2",',
            '  "critique": "The paragraph uses the wrong conceptual perspective and needs a new point plan before redrafting."',
            "}",
            "</JSON_REVIEW_OUTPUT>",
            "",
            "Example 4 (Section-level replan):",
            "<JSON_REVIEW_OUTPUT>",
            "{",
            '  "action": "REPLAN_SECTION",',
            '  "reason_code": "SECTION_ORTHOGONALITY",',
            '  "affected_para_ids": ["1", "3"],',
            '  "critique": "Paragraphs 1 and 3 share the same conceptual core, so the macro plan must be rebuilt with mutually exclusive roles."',
            "}",
            "</JSON_REVIEW_OUTPUT>"
        ])
        
    elif phase == "MICRO_REVISION":
        if props.get("is_intro_p1"):
            revision_format_rule = "5. FORMATTING: You are revising Introduction Part 1. You are STRICTLY FORBIDDEN from adding any bold heading. The revised paragraph MUST start directly with normal prose, never with `\\textbf{...}`."
        elif props.get("is_intro_p2"):
            revision_format_rule = "5. FORMATTING: You are revising Introduction Part 2. The revised paragraph MUST still start with exactly one of these bold headings: `\\textbf{Contributions.} `, `\\textbf{Scope.} `, or `\\textbf{Survey Pipeline.} `."
        elif props.get("is_challenge_sub"):
            revision_format_rule = "5. FORMATTING: Do NOT add a bold heading at the beginning of the summary text. Maintain the exact formatting of the numbered points."
        elif props.get("is_reflective") or props.get("is_parent_node") or props.get("is_prospect_sub"):
            revision_format_rule = "5. FORMATTING: Do NOT add any bold heading. This is a reflective, navigational, or future-prospect node; the revised paragraph MUST start directly with normal prose."
        else:
            revision_format_rule = "5. FORMATTING: Your revised paragraph MUST still begin with a bold run-in heading (`\\textbf{...}`). However, you are FULLY AUTHORIZED to rewrite the text inside the heading if the 'Reviewer Critique' logically necessitates a theme change. Output ONLY the revised paragraph enclosed in <draft> ... </draft> tags."
        if length_profile == "long":
            revision_precision_rule = "1. SURGICAL PRECISION (CRITICAL): Perform a 'surgical edit'. Fix EXACTLY what the critique demands and absolutely NOTHING ELSE. Do not arbitrarily rewrite or rephrase the entire paragraph. Preserve the original valid flow, vocabulary, and structure wherever the critique does not apply."
        elif length_profile == "medium":
            revision_precision_rule = "1. SURGICAL PRECISION WITH LENGTH CONTROL (CRITICAL): Fix EXACTLY what the critique demands and absolutely NOTHING ELSE. By default, preserve or reduce the paragraph length. Do not add explanatory sentences unless the critique explicitly identifies missing technical content."
        else:
            revision_precision_rule = "1. SURGICAL PRECISION WITH AGGRESSIVE COMPRESSION (CRITICAL): Fix EXACTLY what the critique demands while keeping the paragraph concise. Prefer replacement, sentence merging, and local compression over deletion when deletion would remove central evidence. Preserve still-relevant citations, key quantitative evidence, and authentic method names unless the critique explicitly states that they are unsupported, off-topic, or violate a hard formatting rule. Do not add new explanatory content unless the critique explicitly requires it."
        lines.extend([
            "Current State: STAGE 3.5 - MICRO REVISION (Targeted Paragraph Edit)",
            "Action: Revise the specific paragraph based STRICTLY on the 'Reviewer Critique'.",
            "CRITICAL RULES:",
            revision_precision_rule,
            "2. CONTEXT IS ONLY FOR AVOIDANCE (ANTI-SMEARING): You are provided with 'Previously Generated Paragraphs' as Context. You MUST NOT copy, summarize, or integrate any information from them into your current paragraph. Read them ONLY to ensure your new opening sentence uses a different grammatical structure.",
            "3. ABSOLUTE COMPLIANCE: If the reviewer explicitly asks you to delete a concept or sentence, remove it silently without replacing it with fluff. If the critique accidentally mentions instructions for other paragraphs, IGNORE them. Focus ONLY on fixing the Original Draft provided.",
            "4. ASSET PRESERVATION AND CITATION ADDITION BAN: You MUST NOT lose or misplace any existing citations (`\\cite{xxxx.xxxxx}`) or authentic LaTeX math equations from the Original Draft, unless the Reviewer Critique explicitly requires deleting the exact claim supported by that citation or equation. You are STRICTLY FORBIDDEN from inventing, adding, replacing, or importing any new citation IDs during revision. If the Reviewer asks for more citation support, ignore that part and instead soften, narrow, or remove the unsupported claim while preserving all still-relevant existing citations.",
             revision_format_rule,
            "6. NO AI CLICHÉS: Abide strictly by the UNIVERSAL ACADEMIC TONE MANDATE. Ensure your revision does NOT introduce any mechanical AI buzzwords.",
            "7. ONE-PARAGRAPH OUTPUT: The revised draft must be one continuous paragraph. Do NOT insert blank lines, physical paragraph breaks, or extra headings."
        ])
    lines.append(UNIVERSAL_TONE_MANDATE)

    if phase == "REVIEWER_EVALUATION":
        lines.append(
            "\nFINAL REVIEWER OVERRIDE:\n"
            "Vocabulary-only, rhythm-only, or sentence-style issues must NOT trigger DIRECT_EDIT or REPLAN_PARAGRAPH. "
            "If the draft is technically correct, structurally valid, and properly cited, choose PASS even if minor tone imperfections remain."
        )

    return "\n".join(lines)
