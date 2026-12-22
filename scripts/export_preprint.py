"""Build the preprint from paper/draft.md (the single current version).

Writes paper/preprint/DreamChannel_preprint.{md,html,pdf,docx}.
- Strips repository file paths and script names (code availability is
  stated in section 7).
- Placeholders [OSF-LINK] and [CODE-AVAILABILITY] must be filled in
  draft.md before posting; the build lists any that remain.
- PDF is printed by headless Microsoft Edge from the HTML.
- The supplement is also appended to the preprint PDF.
Usage: python -E -P scripts/export_preprint.py
"""
import html
import re
import subprocess
import sys
import time
from pathlib import Path

from pypdf import PdfWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from export_review import to_docx  # noqa: E402

SRC = ROOT / "paper" / "draft.md"
OUT = ROOT / "paper" / "preprint"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
PLACEHOLDERS = ("[OSF-LINK]", "[CODE-AVAILABILITY]")


def clean(s: str) -> str:
    s = re.sub(r" ?Script: `[^`]+`;[^\n]*?`[^`]+`\.", "", s)
    s = re.sub(r" ?Script: `[^`]+`\.", "", s)
    s = s.replace(" (`results/fa_benchmark_hmc.json`)", "")
    s = s.replace("Both results are kept (`results/twc_prompt_check.json`, `results/twc_prompt_check_corrected.json`); the corrected one is reported below.",
                  "Both results are kept; the corrected one is reported below.")
    s = s.replace(" (§4.5; `dreamchannel/prompt_check.py`, `scripts/score_twc_prompts.py`)", " (§4.5)")
    s = s.replace("`EOG horizontal`", "\"EOG horizontal\"")
    s = re.sub(r"`([^`\n]+)`", r"\1", s)
    return re.sub(r"\n{3,}", "\n\n", s)


def inline(t: str) -> str:
    t = html.escape(t, quote=False)
    t = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*([^*\s][^*]*?)\*(?![\w*])", r"<i>\1</i>", t)
    for ph in PLACEHOLDERS:
        t = t.replace(html.escape(ph), f'<span class="ph">{html.escape(ph)}</span>')
    return t


def to_html(md: str) -> str:
    out, lines, i = [], md.split("\n"), 0
    stack = []  # open list tags

    def close_lists(depth=0):
        while len(stack) > depth:
            out.append(f"</{stack.pop()}>")

    while i < len(lines):
        l = lines[i]
        m = re.match(r"(\s*)(- |\d+\. )(.*)", l)
        if m:
            depth = len(m.group(1)) // 2 + 1
            tag = "ul" if m.group(2) == "- " else "ol"
            while len(stack) < depth:
                stack.append(tag); out.append(f"<{tag}>")
            close_lists(depth)
            out.append(f"<li>{inline(m.group(3))}</li>")
            i += 1
            continue
        if l.startswith("  ") and l.strip() and stack:
            out.append(f"<p class='cont'>{inline(l.strip())}</p>")
            i += 1
            continue
        close_lists()
        if not l.strip():
            pass
        elif l.strip() == "---":
            out.append("<hr>")
        elif l.startswith("#"):
            n = len(l) - len(l.lstrip("#"))
            out.append(f"<h{n}>{inline(l[n:].strip())}</h{n}>")
        elif l.startswith("!["):
            src = re.search(r"\(([^)]+)\)", l).group(1)
            out.append(f'<img src="../{src}">')
        elif l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            out.append("<table>")
            for r, row in enumerate(rows):
                tag = "th" if r == 0 else "td"
                out.append("<tr>" + "".join(f"<{tag}>{inline(c)}</{tag}>" for c in row) + "</tr>")
            out.append("</table>")
            continue
        else:
            para = [l]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"(\s*)(- |\d+\. |#|\||!\[|---)", lines[i + 1]):
                i += 1; para.append(lines[i])
            text = "<br>".join(inline(p.rstrip()) if p.endswith("  ") else inline(p) for p in para)
            out.append(f"<p>{text}</p>")
        i += 1
    close_lists()
    css = """
    @page { size: A4; margin: 22mm 20mm; }
    body { font-family: 'Cambria', 'Georgia', serif; font-feature-settings: 'ccmp' 0; font-size: 10.5pt; line-height: 1.42; color: #111; }
    h1 { font-size: 17pt; line-height: 1.25; margin: 0 0 10pt; }
    h2 { font-size: 13pt; margin: 16pt 0 6pt; border-bottom: 0.6pt solid #999; padding-bottom: 2pt; }
    h3 { font-size: 11pt; margin: 12pt 0 4pt; }
    h1, h2, h3 { break-after: avoid; page-break-after: avoid; }
    tr, img, li { break-inside: avoid; }
    p { margin: 0 0 7pt; text-align: justify; } p.cont { margin-left: 0; }
    ul, ol { margin: 0 0 7pt 0; padding-left: 18pt; } li { margin-bottom: 2pt; }
    table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 8.8pt; page-break-inside: avoid; }
    th, td { border: 0.5pt solid #bbb; padding: 3pt 4pt; vertical-align: top; text-align: left; }
    th { background: #f0f0f0; }
    img { max-width: 100%; display: block; margin: 8pt auto; page-break-inside: avoid; }
    hr { border: 0; border-top: 0.6pt solid #999; margin: 10pt 0; }
    .ph { background: #ffe58a; font-weight: bold; }
    a { color: #1a4d8f; }
    """
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>DreamChannel preprint</title><style>{css}</style></head><body>{''.join(out)}</body></html>"


def text_words(md: str) -> int:
    """Words of running text: before References, without tables and figure lines."""
    body = md.split("## References")[0]
    keep = [l for l in body.split("\n") if not l.startswith("|") and not l.startswith("![")]
    return len(" ".join(keep).split())


def wait_for_pdf(pdf: Path, timeout_s: float = 60):
    """Edge can exit before the PDF is written: wait for a complete file."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if pdf.exists() and b"%%EOF" in pdf.read_bytes()[-64:]:
            return
        time.sleep(0.3)
    raise TimeoutError(f"{pdf} was not written")


def build(src: Path, stem: str):
    md = clean(src.read_text(encoding="utf-8"))
    (OUT / f"{stem}.md").write_text(md.replace("](figures/", "](../figures/"), encoding="utf-8")
    h = OUT / f"{stem}.html"
    h.write_text(to_html(md), encoding="utf-8")
    to_docx(md, OUT / f"{stem}.docx")
    pdf = OUT / f"{stem}.pdf"
    pdf.unlink(missing_ok=True)
    subprocess.run([str(EDGE), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", h.resolve().as_uri()], check=True, timeout=120,
                   capture_output=True)
    wait_for_pdf(pdf)
    return md


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = build(SRC, "DreamChannel_preprint")
    sup = SRC.parent / "supplement.md"
    if sup.exists():
        smd = build(sup, "DreamChannel_supplement")
        w = PdfWriter()
        for stem in ("DreamChannel_preprint", "DreamChannel_supplement"):
            w.append(OUT / f"{stem}.pdf")
        w.write(OUT / "DreamChannel_preprint.pdf")
        print("supplement | text words:", text_words(smd))
    left = [p for p in PLACEHOLDERS if p in md]
    left += sorted(set(re.findall(r"«[^»]+»", md + (smd if sup.exists() else ""))))
    print("wrote", OUT, "| words:", len(re.findall(r"\w+", md)), "| text words:", text_words(md),
          "| NOT READY, fill in:" if left else "| ready", *left)


if __name__ == "__main__":
    main()
