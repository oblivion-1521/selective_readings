#!/usr/bin/env python3
"""
一键提取 papers/ 下的 PDF 为纯文本，输出到 output/original_texts/

使用 pymupdf (fitz) 替代 PyPDF2，对双栏 LaTeX 论文的文本顺序处理更好。
"""

from pathlib import Path

import fitz  # pymupdf

ROOT = Path(__file__).resolve().parent
PAPERS_DIR = ROOT / "papers"
OUTPUT_DIR = ROOT / "output" / "original_texts"


def extract_text(pdf_path: Path) -> str:
    doc = fitz.open(str(pdf_path))
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text()
        if text:
            pages.append(f"--- Page {i + 1} ---\n{text}")
    doc.close()
    return "\n\n".join(pages)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(PAPERS_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {PAPERS_DIR}")
        return

    print(f"Found {len(pdf_files)} PDF(s) in {PAPERS_DIR}\n")

    for pdf_path in pdf_files:
        stem = pdf_path.stem  # filename without .pdf
        txt_path = OUTPUT_DIR / f"{stem}.txt"
        if txt_path.exists():
            continue
        
        print(f"[{stem}] Extracting...", end=" ", flush=True)
        try:
            text = extract_text(pdf_path)
            txt_path.write_text(text, encoding="utf-8")
            print(f"OK ({len(text)} chars, {text.count(chr(10)) + 1} lines)")
        except Exception as e:
            print(f"FAILED: {e}")

    print(f"\nDone. Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
