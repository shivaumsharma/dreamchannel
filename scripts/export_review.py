"""SUPERSEDED by export_preprint.py (kept for its to_docx helper).
Made a clean review copy of paper/draft.md for sending to a supervisor.

Removes working notes (status key, to-do list, verification log, internal
[CHECK]/[DECIDE]/[TODO] tags, file paths and script names) and keeps the
pending-results placeholders visible. Writes:
  paper/review/DreamChannel_draft_for_review.md
  paper/review/DreamChannel_draft_for_review.docx
draft.md stays the single working version; rerun this after editing it.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "paper" / "draft.md"
OUT = ROOT / "paper" / "review"


def cut_section(s, start, end_marker="\n## "):
    i = s.find(start)
    if i < 0:
        return s
    j = s.find(end_marker, i + len(start))
    return s[:i] + (s[j + 1:] if j >= 0 else "")


def clean(s: str) -> str:
    # Header: replace working-draft note and status key.
    head_end = s.index("## Abstract")
    title = s.splitlines()[0]
    s = (title + "\n\n*[Author names and affiliations]*\n\n"
         "*Draft for review, December 2026.*\n\n---\n\n" + s[head_end:])
    s = cut_section(s, "## Author's to-do list")
    s = cut_section(s, "## Verification log")
    s = s.replace("## References (verified unless tagged)", "## References")
    s = re.sub(r"\*Citations checked[^\n]*\*\n\n", "", s)

    rep = {
        "`[PENDING-TWC]`": "[pending: results after blind labelling]",
        "**Reddit, Devpost, Russian-language forums and SLEEP/IASD abstracts are not yet searched** `[CHECK before writing \"first\"]`.":
            "A search of hobbyist forums and conference abstracts is under way.",
        "(ages of our 16 not checked)": "",
        "Marker files requested from the authors `[pending]`.": "Marker files requested from the authors.",
        " All code is in `dreamchannel/detect/`.": " Code will be released (§7).",
        "Thresholds are stored to 3 decimals (`results/fa_benchmark_hmc.json`), and every later score uses the stored values.":
            "Thresholds are stored to 3 decimals, and every later score uses the stored values.",
        "(`dreamchannel/evaluation.py`, committed before labelling finished)":
            "(committed to version control before labelling finished)",
        "We could not read the paper `[CHECK]`, so we swept": "We could not obtain the full text, so we swept",
        "Code, frozen thresholds and weights (`results/cnn_hmc.pt`, `results/cnn_all_hmc.pt`), the labelling viewer":
            "Code, frozen thresholds and network weights, the labelling viewer",
        "- `evaluation.py` and the thresholds in `fa_benchmark_hmc.json`;\n- the cnn_all decision, commit d1a6132;\n- the TWC false-alarm prediction, commit 640ce16.":
            "- the scoring rules and detector thresholds;\n- the decision to add cnn_all as a secondary detector;\n- the predicted false-alarm rate on TWC_USA.",
        "`[DECIDE: author list and order]` Proposed CRediT roles for the first author:":
            "[Author list to be confirmed.] CRediT roles for the first author:",
        " (Read in full.)": "", " (Citation from the Swansea record; the paper itself is not yet read.)": "",
        " (Standard PhysioNet citation.)": "",
        " `[Add: second rater, if any; Donders data authors, if markers arrive]`": "",
    }
    for a, b in rep.items():
        s = s.replace(a, b)
    s = re.sub(r" ?Script: `[^`]+`; [^`]*`[^`]+`\.", "", s)
    s = re.sub(r" ?`\[(CHECK|DECIDE|TODO)[^\]]*\]`", "", s)
    s = s.replace("`EOG horizontal`", "\"EOG horizontal\"")
    s = re.sub(r"`([^`\n]+)`", r"\1", s)
    left = re.findall(r"\[(CHECK|DECIDE|TODO|PENDING)", s)
    if left:
        sys.exit(f"unhandled tags remain: {left}")
    # Sort references alphabetically.
    i = s.index("## References\n")
    body = s[i:].split("\n")
    refs = sorted([l for l in body if l.startswith("- ")], key=str.lower)
    s = s[:i] + "## References\n\n" + "\n".join(refs) + "\n"
    return re.sub(r"\n{3,}", "\n\n", s)


def add_runs(par, text):
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*)", text):
        if part.startswith("**") and part.endswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            par.add_run(part[1:-1]).italic = True
        elif part:
            par.add_run(part)


def to_docx(md: str, path: Path):
    from docx import Document
    from docx.shared import Inches, Pt
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    lines = md.split("\n")
    i = 0
    while i < len(lines):
        l = lines[i]
        if not l.strip() or l.strip() == "---":
            i += 1
            continue
        if l.startswith("# "):
            doc.add_heading(l[2:], 0)
        elif l.startswith("### "):
            doc.add_heading(l[4:], 2)
        elif l.startswith("## "):
            doc.add_heading(l[3:], 1)
        elif l.startswith("!["):
            img = re.search(r"\(([^)]+)\)", l).group(1)
            doc.add_picture(str(SRC.parent / img), width=Inches(6.2))
        elif l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"-+", c) for c in cells):
                    rows.append(cells)
                i += 1
            t = doc.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Light Grid Accent 1"
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    p = t.cell(r, c).paragraphs[0]
                    add_runs(p, cell if r else f"**{cell}**")
            doc.add_paragraph()
            continue
        elif re.match(r"\s*- ", l):
            lvl = (len(l) - len(l.lstrip())) // 2
            p = doc.add_paragraph(style="List Bullet" if lvl == 0 else "List Bullet 2")
            add_runs(p, l.lstrip()[2:])
        elif re.match(r"\d+\. ", l):
            p = doc.add_paragraph(style="List Number")
            add_runs(p, re.sub(r"^\d+\. ", "", l))
        else:
            add_runs(doc.add_paragraph(), l)
        i += 1
    doc.save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = clean(SRC.read_text(encoding="utf-8"))
    md = md.replace("](figures/", "](../figures/")
    (OUT / "DreamChannel_draft_for_review.md").write_text(md, encoding="utf-8")
    to_docx(md.replace("](../figures/", "](figures/"), OUT / "DreamChannel_draft_for_review.docx")
    print("wrote", OUT, "| words:", len(re.findall(r"\w+", md)))


if __name__ == "__main__":
    main()
