#!/usr/bin/env python3
"""Refresh paper_sciadv/figures_v2/ (the PI review copy) from the figures v2 output folder.

Copies every fig*.png of the output folder and rewrites README.md: the header of the existing README is kept (text
before the first '## '), then one section per figure in the order of review.html: '## title', the image, and the
caption draft from review.html.

    python workflow/08_figures/paper_v2/readme.py --src /wd1/mdenolle_data/paper_plan/figures_v2 \
        --dest paper_sciadv/figures_v2
"""
from __future__ import annotations

import argparse
import html as H
import re
import shutil
from pathlib import Path


def sections(review_html: str):
    """(title, png, caption) per figure block of review.html."""
    out = []
    for m in re.finditer(r"<div class='fig' id='([^']+)'><h3>(.*?)</h3>.*?<div class='cap'>(.*?)</div>", review_html,
                         flags=re.S):
        fid, title, cap = m.group(1), H.unescape(m.group(2)), H.unescape(re.sub(r"<[^>]+>", "", m.group(3)))
        out.append((title.strip(), f"{fid}.png", " ".join(cap.split())))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="figures v2 output folder (review.html, PNGs)")
    ap.add_argument("--dest", required=True, help="paper_sciadv/figures_v2")
    a = ap.parse_args(argv)
    src, dest = Path(a.src), Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    secs = sections((src / "review.html").read_text())
    for _, png, _ in secs:
        shutil.copy2(src / png, dest / png)
    readme = dest / "README.md"
    old = readme.read_text() if readme.exists() else "# Paper figures v2 (draft for PI review)\n\n"
    header = old.split("\n## ", 1)[0].rstrip() + "\n"
    body = [header]
    for title, png, cap in secs:
        body.append(f"\n## {title}\n\n![{title}]({png})\n\n{cap}\n")
    readme.write_text("".join(body))
    print(f"wrote {readme} ({len(secs)} figures)")


if __name__ == "__main__":
    main()
