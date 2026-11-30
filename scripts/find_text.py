"""Print every line of a KID that contains one of the given words, with its page."""

import sys
from pathlib import Path

import pdfplumber


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit("usage: find_text.py <kid_id> <word> [<word> ...]")
    kid_id, words = sys.argv[1], [w.lower() for w in sys.argv[2:]]
    with pdfplumber.open(Path("data/raw") / f"{kid_id}.pdf") as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            lines = (page.extract_text(x_tolerance=2) or "").splitlines()
            for i, line in enumerate(lines):
                if any(w in line.lower() for w in words):
                    following = lines[i + 1] if i + 1 < len(lines) else ""
                    print(f"p{number}: {line}\n     {following}")


if __name__ == "__main__":
    main()
