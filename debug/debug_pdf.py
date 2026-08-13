"""
debug_pdf.py
------------
Quick diagnostic: shows exactly what pypdf extracts from your PDF,
page by page, so we can see why ingest.py got 0 chunks.

Run with:
    python debug_pdf.py
"""

import glob
from pypdf import PdfReader

pdf_files = glob.glob("data/*.pdf")

if not pdf_files:
    print("No PDF found in data/ folder!")
else:
    pdf_path = pdf_files[0]
    print(f"Inspecting: {pdf_path}\n")

    reader = PdfReader(pdf_path)
    print(f"Total pages: {len(reader.pages)}")
    print(f"Is encrypted: {reader.is_encrypted}\n")

    for i, page in enumerate(reader.pages[:5], start=1):  # check first 5 pages
        text = page.extract_text() or ""
        print(f"--- Page {i} ---")
        print(f"Characters extracted: {len(text)}")
        print(f"Preview: {text[:200]!r}")
        print()