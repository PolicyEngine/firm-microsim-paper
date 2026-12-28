"""Fail if a built PDF prints a dollar sign next to a number.

The paper quotes no dollar amounts, so "$" before a digit means a pound sign was
set in a font that maps it to "$" (issue #61, item 7). Reads the PDF with
``pdftotext`` if it is installed, else with PyMuPDF.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys


def pdf_text(path: str) -> str:
    if shutil.which("pdftotext"):
        return subprocess.run(
            ["pdftotext", path, "-"], check=True, capture_output=True, text=True
        ).stdout
    try:
        import pymupdf
    except ImportError:
        sys.exit("install pdftotext (poppler) or pymupdf to check the PDF")
    with pymupdf.open(path) as doc:
        return "".join(page.get_text() for page in doc)


def main() -> int:
    text = pdf_text(sys.argv[1] if len(sys.argv) > 1 else "paper/main.pdf")
    if "\u00a3" not in text:
        print("no pound sign found: the text could not be read")
        return 1
    hits = re.findall(r".{0,25}\$\s?\d.{0,15}", text)
    for hit in hits:
        print("dollar sign:", hit)
    if "??" in text:
        print("unresolved reference: ??")
    print(f"{len(hits)} dollar signs next to a digit")
    return 1 if hits or "??" in text else 0


if __name__ == "__main__":
    sys.exit(main())
