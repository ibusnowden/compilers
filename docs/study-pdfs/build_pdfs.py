#!/usr/bin/env python3
"""Generate 10-411-style 2-page study reference PDFs for Weeks 2–11 (Week 1 is the original PDF)."""
from __future__ import annotations
import pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from template import render_week_html, html_to_pdf
import weeks_a, weeks_b

WEEKS = {
  2: weeks_a.week02,
  3: weeks_a.week03,
  4: weeks_a.week04,
  5: weeks_a.week05,
  6: weeks_a.week06,
  7: weeks_b.week07,
  8: weeks_b.week08,
  9: weeks_b.week09,
  10: weeks_b.week10,
  11: weeks_b.week11,
}

def check_pdf(path: pathlib.Path) -> tuple[int, str]:
  out = subprocess.check_output(["pdfinfo", str(path)], text=True)
  pages, size = 0, ""
  for line in out.splitlines():
    if line.startswith("Pages:"): pages = int(line.split(":")[1].strip())
    if line.startswith("Page size:"): size = line.split(":")[1].strip()
  return pages, size

def main():
  only = [int(a) for a in sys.argv[1:]] if len(sys.argv) > 1 else sorted(WEEKS)
  for w in only:
    p1, p2 = WEEKS[w]()
    html = render_week_html(w, p1, p2)
    out = HERE / f"week{w:02d}.pdf"
    html_to_pdf(html, out)
    pages, size = check_pdf(out)
    status = "OK" if pages == 2 else "BAD PAGES"
    print(f"[{status}] {out.name}: {pages} pages, {size}, {out.stat().st_size // 1024} KB")
    if pages != 2:
      sys.exit(1)

if __name__ == "__main__":
  main()
