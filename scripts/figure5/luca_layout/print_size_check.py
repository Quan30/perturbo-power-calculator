#!/usr/bin/env python
"""Print-size check of the Letter pages (Luca's 16 Dec review: "check stars, prices and grid labels at print size").

Reads every text span of each PDF page as printed (Letter, 612 x 792 pt) and fails (exit 1) if any is smaller than
--min points. Lists the size histogram and every span below the minimum.

    print_size_check.py --min 5 Figure5_Letter_luca.pdf Figure5_Supplement_Letter_luca.pdf

Needs PyMuPDF (the layout venv).
"""
from __future__ import annotations

import argparse
import collections
import sys

import pymupdf as fitz


def spans(path: str) -> list[tuple[float, str, tuple[int, int]]]:
    page = fitz.open(path)[0]
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for s in line["spans"]:
                if s["text"].strip():
                    out.append((float(s["size"]), s["text"].strip(), (round(s["bbox"][0]), round(s["bbox"][1]))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min", type=float, default=5.0, help="smallest allowed printed size (pt)")
    ap.add_argument("pdfs", nargs="+")
    a = ap.parse_args()
    bad = 0
    for path in a.pdfs:
        sp = spans(path)
        small = sorted(s for s in sp if s[0] < a.min - 1e-6)
        hist = collections.Counter(round(s[0], 1) for s in sp)
        print(f"[print size] {path.split('/')[-1]}: {len(sp)} text spans, smallest {min(s[0] for s in sp):.2f} pt, "
              f"{len(small)} below {a.min:g} pt; sizes {dict(sorted(hist.items()))}")
        for size, text, (x, y) in small:
            print(f"  {size:.2f} pt at ({x}, {y}): {text[:60]}")
        bad += len(small)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
