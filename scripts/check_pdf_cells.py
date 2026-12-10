"""Check that the last words of every long table cell appear in the compiled PDF.

A table row taller than a page is clipped by LaTeX without an error, so the end of a long cell
can be missing from the PDF. This reads the table cells of `main.tex` and of the generated
files, expands the number macros, and looks for the last words of each long cell in the text
that `pdftotext` extracts from the PDF.

    python -m scripts.check_pdf_cells paper/main.pdf
"""

from __future__ import annotations

import re
import subprocess
import sys
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TABLES = ("tabular", "tabularx", "xltabular")
LONG_CELL = 60  # letters and digits; shorter cells are not checked
TAIL = 30  # letters and digits of the end of a cell that must be found
GROUP = r"\{((?:[^{}]|\{[^{}]*\})*)\}"


def alnum(text: str) -> str:
    """Letters and digits only, in lower case, with ligatures and accents folded."""
    folded = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text))
    return re.sub(r"[^a-z0-9]", "", folded.lower())


def macros(numbers: str) -> dict[str, str]:
    """The `\\newcommand{\\Name}{value}` pairs of numbers.tex."""
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}" + GROUP, numbers))


def plain(cell: str, values: dict[str, str]) -> str:
    """The text of a cell: macros expanded, other commands and math marks dropped."""
    for _ in range(4):
        cell = re.sub(
            r"\\([A-Za-z]+)(?:\{\})?",
            lambda m: values.get(m[1], m[0]),
            cell,
        )
    cell = re.sub(r"\\(?:texttt|textbf|emph|textit|mbox|ensuremath)" + GROUP, r"\1", cell)
    cell = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", cell)
    return re.sub(r"[{}$~\\]", " ", cell)


def cells(tex: str) -> list[str]:
    """Every cell of every table in a LaTeX source."""
    found: list[str] = []
    for name in TABLES:
        for body in re.findall(rf"\\begin\{{{name}\}}(.*?)\\end\{{{name}\}}", tex, flags=re.S):
            body = re.sub(r"^\s*(?:\{[^{}]*\}|\[[^\]]*\])*", "", body, count=1)
            for row in re.split(r"\\\\(?:\[[^\]]*\])?", body):
                found += re.split(r"(?<!\\)&", row)
    return found


def missing(tex: str, pdf_text: str, values: dict[str, str]) -> tuple[list[str], int]:
    """The long cells whose last words are not in the PDF text, and how many were checked."""
    haystack = alnum(pdf_text)
    absent: list[str] = []
    checked = 0
    for cell in cells(tex):
        text = " ".join(plain(cell, values).split())
        tail = alnum(text)
        if len(tail) < LONG_CELL:
            continue
        checked += 1
        if tail[-TAIL:] not in haystack:
            absent.append(text[-80:])
    return absent, checked


def main(argv: list[str]) -> int:
    pdf = Path(argv[1])
    paper = Path(argv[2]) if len(argv) > 2 else REPO / "paper"
    run = subprocess.run(
        ["pdftotext", "-raw", "-enc", "UTF-8", str(pdf), "-"],
        capture_output=True,
        check=True,
    )
    pdf_text = run.stdout.decode("utf-8")
    generated = paper / "generated"
    values = macros((generated / "numbers.tex").read_text(encoding="utf-8"))
    failed = 0
    total = 0
    for source in [paper / "main.tex", *sorted(generated.glob("*.tex"))]:
        absent, checked = missing(source.read_text(encoding="utf-8"), pdf_text, values)
        total += checked
        failed += len(absent)
        for end in absent:
            print(f"{source.name}: the end of a cell is not in the PDF: ...{end}")
    print(f"{total} long table cells checked, {failed} with a missing end")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
