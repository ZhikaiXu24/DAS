import os
import re
import json
from das_method.visuals.formatting import escape_latex
from das_method.config import GLOBAL_OUTPUT_DIR, GLOBAL_INPUT_CONFIG_PATH


def load_survey_title():
    """
    Read survey_title from GLOBAL_INPUT_CONFIG_PATH.
    """
    if not os.path.exists(GLOBAL_INPUT_CONFIG_PATH):
        print(f"⚠️ Outline config not found; cannot read survey_title: {GLOBAL_INPUT_CONFIG_PATH}")
        return ""

    try:
        with open(GLOBAL_INPUT_CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            return str(data.get("survey_title", "") or "").strip()

        print("⚠️ Outline config is not a dict; cannot read survey_title.")
        return ""

    except Exception as e:
        print(f"⚠️ Failed to read survey_title: {e}")
        return ""


def hierarchical_sort_key(filename):
    """
    Sort section filenames by academic hierarchy, including sec_x_y names.
    """
    match = re.search(r'^(?:sec_)?((?:\d+[_\.])*\d+)', filename)
    if match:
        num_str = match.group(1).replace('_', '.')
        nums = [int(n) for n in num_str.split('.') if n.isdigit()]
        return (nums, filename.lower())
    else:
        return ([9999], filename.lower())

def generate_latex_inputs():
    folder_path = GLOBAL_OUTPUT_DIR
    out_filepath = os.path.join(folder_path, "latex_inputs.txt")
    
    if not os.path.exists(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        return

    files = [f for f in os.listdir(folder_path) if f.endswith('.tex') and os.path.isfile(os.path.join(folder_path, f))]
    
    files.sort(key=hierarchical_sort_key)

    folder_name = os.path.basename(folder_path)

    lines_to_write = []

    survey_title = load_survey_title()
    if survey_title:
        lines_to_write.append(f"\\title{{{escape_latex(survey_title)}}}")
        lines_to_write.append("")

    lines_to_write.append("% " + "="*50)
    lines_to_write.append("% Paste the following lines into the MAIN CONTENT area of main.tex")
    lines_to_write.append("% " + "="*50 + "\n")
    
    for filename in files:
        lines_to_write.append(f"\\input{{{folder_name}/{filename}}}")

        nums, _ = hierarchical_sort_key(filename)
        lower_filename = filename.lower()

        if nums == [1]:
            taxonomy_figure_path = os.path.join(folder_path, "figure", "Figure_taxonomy.tex")
            if os.path.exists(taxonomy_figure_path):
                lines_to_write.append(f"\\input{{{folder_name}/figure/Figure_taxonomy.tex}}")

        if nums == [2, 2]:
            trend_figure_path = os.path.join(folder_path, "figure", "Figure_trend.tex")
            if os.path.exists(trend_figure_path):
                lines_to_write.append(f"\\input{{{folder_name}/figure/Figure_trend.tex}}")

            timeline_figure_path = os.path.join(folder_path, "figure", "Figure_timeline.tex")
            if os.path.exists(timeline_figure_path):
                lines_to_write.append(f"\\input{{{folder_name}/figure/Figure_timeline.tex}}")
        if len(nums) == 2 and nums[0] != 9999 and "discussion" not in lower_filename:
            sec_prefix = f"{nums[0]}.{nums[1]}"
            
            figure_path = os.path.join(folder_path, "figure", f"Figure_{sec_prefix}.tex")
            if os.path.exists(figure_path):
                figure_input = f"\\input{{{folder_name}/figure/Figure_{sec_prefix}.tex}}"
                lines_to_write.append(figure_input)
            
            if nums[0] == 3:
                table_path = os.path.join(folder_path, "table", f"Table_{sec_prefix}.tex")
                if os.path.exists(table_path):
                    table_input = f"\\input{{{folder_name}/table/Table_{sec_prefix}.tex}}"
                    lines_to_write.append(table_input)
            
    lines_to_write.append("\n% " + "="*50 + "\n")

    with open(out_filepath, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines_to_write))

    print("✅ LaTeX input list generated.")
    print(f"📂 Saved to: {out_filepath}")
    
    print("-" * 40)
    print("\n".join(lines_to_write[:10]) + "\n...\n")

if __name__ == "__main__":
    generate_latex_inputs()
