#!/usr/bin/env python3
"""Check every link and image on the published hub index and digest (D-B124 task 7), plus the hub figures and hub
links that the curated report pages reference. Expects HTTP 200 for each (redirects are followed and reported).

Usage: python link_check.py [site root, default https://denolle-lab.github.io/cascadia_obs_ensemble/]
Writes link_check.csv next to the b table and prints a summary.
"""
from __future__ import annotations

import csv
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urljoin

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hub_spec as S  # noqa: E402

SITE = sys.argv[1] if len(sys.argv) > 1 else "https://denolle-lab.github.io/cascadia_obs_ensemble/"
OUT = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/hub/link_check.csv")
ENV = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}   # system curl, not the pixi libraries


def get(url: str) -> tuple[int, str, str]:
    r = subprocess.run(["curl", "-s", "-L", "-o", "/dev/null", "-w", "%{http_code} %{url_effective} %{num_redirects}",
                        "--max-time", "60", url], capture_output=True, text=True, env=ENV)
    p = r.stdout.split()
    return (int(p[0]) if p else 0), (p[1] if len(p) > 1 else ""), (p[2] if len(p) > 2 else "")


def body(url: str) -> str:
    return subprocess.run(["curl", "-s", "-L", "--max-time", "60", url], capture_output=True, text=True, env=ENV).stdout


def links(html: str, page_url: str) -> list[tuple[str, str]]:
    m = re.search(r'<base\s+href="([^"]+)"', html)
    base = urljoin(page_url, m.group(1)) if m else page_url
    out = []
    for kind, attr in (("a", "href"), ("img", "src")):
        for u in re.findall(rf'<{kind}\b[^>]*\b{attr}="([^"#]+)', html):
            if u.startswith(("mailto:", "data:")):
                continue
            out.append((kind, urljoin(base, u)))
    return out


def main():
    rows, seen = [], set()
    reports = urljoin(SITE, "reports/")
    pages = [("index", urljoin(reports, "index.html")), ("index (no slash)", urljoin(SITE, "reports")),
             ("digest", urljoin(reports, "digest.html"))]
    for name, url in pages:
        code, eff, nred = get(url)
        rows.append(dict(source="(page)", kind="page", url=url, code=code, final=eff, redirects=nred))
        if name.startswith("index (no"):
            continue
        for kind, u in links(body(url), url):
            if (name, u) in seen:
                continue
            seen.add((name, u))
            code, eff, nred = get(u)
            rows.append(dict(source=name, kind=kind, url=u, code=code, final=eff, redirects=nred))
    # hub additions inside the curated pages: banner links and What-we-learned figures
    for pg in S.REPORTS:
        url = urljoin(reports, pg)
        h = body(url)
        hub_parts = "".join(re.findall(r'<(?:div|section|figure)[^>]*data-hub="D-B124".*?</(?:div|section|figure)>',
                                       h, re.S))
        for kind, u in links(hub_parts, url):
            if ("pages", u) in seen:
                continue
            seen.add(("pages", u))
            code, eff, nred = get(u)
            rows.append(dict(source=pg, kind=kind, url=u, code=code, final=eff, redirects=nred))
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["code"] != 200]
    print(f"{len(rows)} URLs checked, {len(bad)} not 200")
    for r in bad:
        print("  ", r["code"], r["source"], r["url"])


if __name__ == "__main__":
    main()
