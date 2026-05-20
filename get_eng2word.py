#!/usr/bin/env python3
"""
从 output/md_files/ 的 MD 报告中提取英文部分，输出到 output/word_outputs/
格式：12pt Times New Roman，适合截图粘到 PPT
"""

import re
from pathlib import Path

from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "output" / "md_files"
OUTPUT_DIR = ROOT / "output" / "word_outputs"

SECTION_TITLES = {
    2: "Article Content",
    3: "Core Innovations",
    4: "Inspirations & Takeaways",
}


def extract_english_sections(md_text: str) -> list[tuple[int, str]]:
    """Extract English translation sections from MD text.

    Strategy: find each 问题 section by its heading, then locate the English
    translation marker inside it, and grab everything until the next 问题 or EOF.
    Handles varying formats (bold vs plain headings, Chinese vs English markers).
    """
    results = []

    # Match "### 问题二" or "### **问题二：**" etc.
    section_pattern = re.compile(r"^###\s+\*{0,2}问题([二三四])[：:].*$", re.MULTILINE)
    # Match varied English translation markers:
    #   **英文翻译**  /  **English Translation**  /  **English Translation:**
    #   **英文翻译 (English Translation)**
    eng_marker = re.compile(
        r"\*\*(?:英文翻译(?: \(English Translation\))?|English Translation):?\*\*"
    )

    q_map = {"二": 2, "三": 3, "四": 4}

    # Find all section boundaries
    section_starts = [(m.start(), m.group(1)) for m in section_pattern.finditer(md_text)]
    if not section_starts:
        return results

    for i, (start, q_label) in enumerate(section_starts):
        q_num = q_map.get(q_label)
        if q_num is None:
            continue

        # End of this section = start of next section, or EOF
        if i + 1 < len(section_starts):
            end = section_starts[i + 1][0]
        else:
            end = len(md_text)

        section_body = md_text[start:end]

        # Find the English translation marker within this section
        marker_match = eng_marker.search(section_body)
        if not marker_match:
            continue

        # Extract text after the marker
        after_marker = section_body[marker_match.end():].strip()
        results.append((q_num, after_marker))

    return results


def clean_markdown(text: str) -> str:
    """Remove markdown bold markers and excess whitespace."""
    return re.sub(r"\*\*([^*]+)\*\*", r"\1", text)


def add_paragraphs(doc: Document, text: str):
    """Add text to doc, preserving basic structure."""
    # Split on double newlines
    blocks = re.split(r"\n\s*\n", text)
    for block in blocks:
        block = block.strip()
        if not block:
            continue

        # Handle bullet lists
        if re.match(r"^\s*[-*]\s", block):
            for line in block.split("\n"):
                line = line.strip().lstrip("-* ").strip()
                if not line:
                    continue
                p = doc.add_paragraph(style="List Bullet")
                run = p.add_run(clean_markdown(line))
                run.font.size = Pt(12)
                run.font.name = "Times New Roman"
            continue

        # Handle numbered lists
        if re.match(r"^\d+\.\s", block):
            lines = re.split(r"\n(?=\d+\.\s)", block)
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                line = re.sub(r"^\d+\.\s+", "", line)
                p = doc.add_paragraph(style="List Number")
                run = p.add_run(clean_markdown(line))
                run.font.size = Pt(12)
                run.font.name = "Times New Roman"
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        run = p.add_run(clean_markdown(block))
        run.font.size = Pt(12)
        run.font.name = "Times New Roman"


def build_doc(paper_name: str, sections: list[tuple[int, str]]) -> Document:
    doc = Document()

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)

    for section in doc.sections:
        section.top_margin = Pt(36)
        section.bottom_margin = Pt(36)
        section.left_margin = Pt(54)
        section.right_margin = Pt(54)

    # Title
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(paper_name)
    run.bold = True
    run.font.size = Pt(14)
    run.font.name = "Times New Roman"

    for q_num, text in sections:
        heading = doc.add_paragraph()
        heading.paragraph_format.space_before = Pt(18)
        run = heading.add_run(SECTION_TITLES.get(q_num, f"Section {q_num}"))
        run.bold = True
        run.font.size = Pt(13)
        run.font.name = "Times New Roman"

        add_paragraphs(doc, text)

    return doc


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    md_files = sorted(INPUT_DIR.glob("*.md"))
    if not md_files:
        print(f"No .md files found in {INPUT_DIR}")
        return

    print(f"Found {len(md_files)} MD file(s)\n")

    for md_path in md_files:
        paper_name = md_path.stem
        print(f"[{paper_name}] Processing...", end=" ", flush=True)

        try:
            text = md_path.read_text(encoding="utf-8")
            sections = extract_english_sections(text)

            if not sections:
                print("No English sections found, skipping.")
                continue

            doc = build_doc(paper_name, sections)
            docx_path = OUTPUT_DIR / f"{paper_name}.docx"
            doc.save(str(docx_path))
            print(f"OK ({len(sections)} sections -> {docx_path.name})")

        except Exception as e:
            print(f"FAILED: {e}")

    print(f"\nDone. Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
