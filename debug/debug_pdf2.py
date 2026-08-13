"""
debug_pdf2.py
-------------
Tests text extraction using PyMuPDF (fitz) instead of pypdf, since
some PDFs use font encodings pypdf can't parse correctly.

Run with:
    python debug_pdf2.py
"""

import glob
import fitz  # PyMuPDF

pdf_files = glob.glob("data/*.pdf")

if not pdf_files:
    print("No PDF found in data/ folder!")
else:
    pdf_path = pdf_files[0]
    print(f"Inspecting: {pdf_path}\n")

    doc = fitz.open(pdf_path)
    print(f"Total pages: {len(doc)}\n")

    for i, page in enumerate(doc[:5], start=1):
        text = page.get_text()
        print(f"--- Page {i} ---")
        print(f"Characters extracted: {len(text)}")
        print(f"Preview: {text[:200]!r}")
        print()

    doc.close()