#!/usr/bin/env python3
"""
一键提取 papers/ 下的 PDF 为纯文本，输出到 output/original_texts/
"""

import os
from pathlib import Path

from PyPDF2 import PdfReader

ROOT = Path(__file__).resolve().parent
PAPERS_DIR = ROOT / "papers"
OUTPUT_DIR = ROOT / "output" / "original_texts"


def extract_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            pages.append(f"--- Page {i + 1} ---\n{text}")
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
            print(f"[{stem}] Skipped (already extracted)")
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
