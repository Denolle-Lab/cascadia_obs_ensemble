"""Turn the paper draft page into two LaTeX files for Overleaf (D-B233). The bullets are copied, not rewritten.
python html2tex.py PAGE.html REFERENCES.bib DOI_MAP.csv FIGURE_FOLDER OUT_FOLDER
Writes main.tex, supplement.tex, references.bib and figures/ (PNG without transparency)."""
import csv, re, sys, unicodedata
from pathlib import Path
from urllib.parse import unquote
from bs4 import BeautifulSoup, NavigableString
from PIL import Image

page, bib, dmap, figdir, out = [Path(a) for a in sys.argv[1:6]]
(out / "figures").mkdir(parents=True, exist_ok=True)
raw = re.sub(r'src="data:[^"]+"', 'src=""', page.read_text())
soup = BeautifulSoup(raw, "lxml")
KEY = {r["doi"].lower(): r["key"] for r in csv.DictReader(open(dmap))}
flat = lambda s: "".join(c for c in unicodedata.normalize("NFKD", s) if ord(c) < 128)

NAME0 = NAME = r"(?:van der )?[A-Z][\w’'\-]+(?: et al\.| & [A-Z][\w\-]+(?:-[A-Z]\w+)?)?"
ONE = re.compile(rf"(U\.S\. Geological Survey|{NAME}) ((?:19|20)\d\d)((?:, (?:19|20)\d\d)*)(?! sequence)")

# ---- citations: (first surname, year, one author?) -> key, from the reference list and from linked names in tables
CITE = {}
def learn(text, href):
    d = unquote(href.split("doi.org/")[-1]).lower()
    m = re.match(r"(?:van der )?([^\s,]+)(.*?)\b((?:19|20)\d\d)\b", text)
    if m and d in KEY:
        CITE.setdefault((flat(m[1]), m[3], not re.search(r"et al|&|,", m[2])), KEY[d])
for li in soup.select("ul.refs li"):
    learn(li.get_text(), li.a["href"])
for a in soup.find_all("a", href=re.compile("doi.org")):
    if ONE.fullmatch(a.get_text()):
        learn(a.get_text(), a["href"])
CITE[("Hutchinson", "2020", True)] = "Hutchinson2020thesis"
CITE[("Survey", "2020", True)] = "USGS2020"
MISS, SEEN = set(), {}

def keys_of(name, years):
    ks = []
    for y in years:
        n = "Survey" if name.startswith("U.S.") else flat(re.sub("^van der ", "", name).split()[0])
        k = CITE.get((n, y, not re.search(r"et al|&", name)))
        if not k:
            return None
        ks.append(k); SEEN.setdefault(k, set()).add(f"{name} {y}")
    return ks

ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
       "°": r"\textdegree{}", "†": r"\textdagger{}", "η": r"$\eta$", "τ": r"$\tau$", "σ": r"$\sigma$", "Δ": r"$\Delta$", "≥": r"$\geq$", "≤": r"$\leq$", "×": r"$\times$", "–": "--", "—": "---", "’": "'", "\u00a0": "~", "²": r"\textsuperscript{2}", "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}"}
esc = lambda s: "".join(ESC.get(c, c) for c in s)
SUPP = False            # which file is being written

def refs(s):            # on escaped text: cross-references of figures, tables, sections, texts inside the same file
    def grp(m):
        kind = "fig" if m[1].startswith("Fig") else "tab"
        def one(t):
            return rf"\ref{{{kind}:{t[0]}}}" if t[0].startswith("S") == SUPP and t[0] in LABELS[kind] else t[0]
        return m[1] + "~" + re.sub(r"S?\d+", one, m[2])
    s = re.sub(r"\b(Figures?|Tables?) (S?\d+(?:(?:, | and | to )S?\d+(?!\d*[ .]\d*\s*(?:km|%)))*)", grp, s)
    if SUPP:
        s = re.sub(r"\bText (S\d+)", lambda m: rf"Text~\ref{{text:{m[1]}}}", s)
    else:
        s = re.sub(r"\bsection (\d(?:\.\d)?)\b", lambda m: rf"section~\ref{{sec:{m[1]}}}", s)
    return s

def plain(s):           # text without citations
    s = re.sub(r"(?<![\w.\d\-])-(?=\d)", "\u0001", s)
    return refs(esc(s)).replace("\u0001", "$-$")

def prose(s, cite=True):
    s = re.sub(r"\s+", " ", s)
    if not cite:
        return plain(s)
    res, pos = "", 0
    par = re.compile(r"\(([^()]*)\)")
    def bare(t):
        r, p = "", 0
        for m in ONE.finditer(t):
            ks = keys_of(m[1], [m[2]] + re.findall(r"\d{4}", m[3]))
            if not ks:
                MISS.add(m[0]); continue
            r += plain(t[p:m.start()]) + rf"\work{{{','.join(ks)}}}"; p = m.end()
        return r + plain(t[p:])
    for m in par.finditer(s):
        parts, ks = m[1].split("; "), []
        for q in parts:
            f = ONE.fullmatch(q)
            k = keys_of(f[1], [f[2]] + re.findall(r"\d{4}", f[3])) if f else None
            if not k:
                ks = None; break
            ks += k
        if ks:
            res += bare(s[pos:m.start()]) + rf"\citep{{{','.join(ks)}}}"; pos = m.end()
    return res + bare(s[pos:])

TAG = {"holds": r"\holds", "suggestive": r"\suggestive", "not supported": r"\notsupported", "not decided": r"\notdecided"}
url = lambda h: h.replace("\\", "").replace("%", r"\%").replace("#", r"\#").replace("&", r"\&")

def inl(node, cite=True):
    if isinstance(node, NavigableString):
        return prose(str(node), cite)
    inner = lambda c=cite: "".join(inl(x, c) for x in node.children)
    n = node.name
    if n == "ul":
        return ""
    if n == "span" and "s" in node.get("class", []):
        return TAG[node.get_text()] + "{}"
    if n in ("b", "strong"):
        return rf"\textbf{{{inner()}}}"
    if n == "br":
        return r" \newline "
    if n == "code":
        return rf"\texttt{{{esc(node.get_text())}}}"
    if n == "sup":
        return rf"\textsuperscript{{{inner()}}}".replace("{-", "{$-$")
    if n == "sub":
        return rf"\textsubscript{{{inner()}}}"
    if n == "a":
        h, t = node["href"], node.get_text()
        d = unquote(h.split("doi.org/")[-1]).lower()
        if "doi.org" in h and d in KEY and ONE.fullmatch(t):
            SEEN.setdefault(KEY[d], set()).add(t)
            return rf"\work{{{KEY[d]}}}"
        return rf"\href{{{url(h)}}}{{{inner(False)}}}" if h.startswith("http") else inner()
    return inner()

def ul(node, depth=0):
    p = "  " * depth
    o = p + "\\begin{itemize}\n"
    for li in node.find_all("li", recursive=False):
        o += p + "\\item " + "".join(inl(c) for c in li.children).strip() + "\n"
        for u in li.find_all("ul", recursive=False):
            o += ul(u, depth + 1)
    return o + p + "\\end{itemize}\n"

# ---- figures and tables
FIGS, TABS, LABELS = {}, {}, {"fig": set(), "tab": set()}
import supplement_map as M          # page figure id -> file name
for f in soup.find_all("figure"):
    num = re.match(r"Figure (S?\d+)\. ", f.figcaption.b.get_text())[1]
    FIGS[num] = f; LABELS["fig"].add(num)
for t in soup.find_all("table"):
    m = re.match(r"Table (S?\d+)\. ", t.caption.get_text()) if t.caption else None
    if m:
        TABS[m[1]] = t; LABELS["tab"].add(m[1])

JOBS = []
def copy_figure(job):     # no transparency: pdfLaTeX then copies the image instead of re-encoding it
    im = Image.open(job[0])
    if im.mode != "RGB":
        r = im.convert("RGBA"); bg = Image.new("RGB", im.size, "white"); bg.paste(r, mask=r.split()[3]); im = bg
    im.save(job[1], optimize=True)

def figure(num):
    f = FIGS[num]; src = M.FILE[f.img["alt"]]
    name = f"Fig{num}_{src.split('_', 1)[1]}.png"
    JOBS.append((figdir / f"{src}.png", out / "figures" / name))
    h = 0.76 if len(f.figcaption.get_text()) < 420 else 0.70 if len(f.figcaption.get_text()) < 750 else 0.64
    title = prose(re.sub(r"^Figure S?\d+\. ", "", f.figcaption.b.get_text()), False)
    return (f"\\begin{{figure}}[!htbp]\n\\centering\n\\includegraphics[width=\\textwidth,height={h}\\textheight,keepaspectratio]{{figures/{name}}}\n"
            f"\\caption{{\\textbf{{{title}.}}}}\\label{{fig:{num}}}\n\\footnotesize\n{ul(f.figcaption.ul)}\\end{{figure}}\n\n")

def table(t, num=None, wide=False, size=r"\scriptsize"):
    rows = t.find_all("tr"); n = max(len(r.find_all(["td", "th"])) for r in rows)
    ln = [4] * n
    for r in rows:
        c = r.find_all(["td", "th"])
        if len(c) == n:
            for i, x in enumerate(c):
                w = x.get_text(" "); longest = max((len(q) for q in re.split(r"[\s/]", w)), default=0)
                ln[i] = max(ln[i], min(60, max(longest * 1.5, len(w) ** 0.8)))
    tot = sum(ln); w = [x / tot for x in ln]
    right = [all("r" in (r.find_all(["td", "th"])[i].get("class") or []) for r in rows[1:] if len(r.find_all(["td", "th"])) == n) for i in range(n)]
    L = r"\linewidth"
    spec = "".join(rf">{{\{'raggedleft' if right[i] else 'raggedright'}\arraybackslash}}p{{\dimexpr {w[i]:.4f}{L}-2\tabcolsep\relax}}" for i in range(n))
    def row(r, head=False):
        c = r.find_all(["td", "th"])
        if len(c) == 1 and c[0].get("colspan"):
            return rf"\midrule \multicolumn{{{n}}}{{l}}{{\textbf{{{inl(c[0]).strip()}}}}} \\ \midrule" + "\n"
        return " & ".join((rf"\textbf{{{inl(x).strip()}}}" if head else inl(x).strip()) for x in c) + r" \\" + "\n"
    hd = row(rows[0], True)
    o = "{" + size + "\\setlength{\\tabcolsep}{3pt}\\renewcommand{\\arraystretch}{1.25}\n\\begin{longtable}{@{}" + spec + "@{}}\n"
    if num:
        b = t.caption.b.get_text(); title = prose(re.sub(r"^Table S?\d+\. ", "", b), False).rstrip(".")
        rest = "".join(inl(c) for c in t.caption.children if c is not t.caption.b).strip()
        rest = rest if not rest or rest[0] in ",(" else rest
        o += f"\\caption{{\\textbf{{{title}{'' if rest[:1] in (',', '(') else '.'}}} {rest}}}\\label{{tab:{num}}}\\\\\n".replace("} ,", "},")
    o += "\\toprule\n" + hd + "\\midrule\n\\endfirsthead\n\\toprule\n" + hd + "\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n"
    o += "".join(row(r) for r in rows[1:]) + "\\end{longtable}}\n" + ("" if num else "\\addtocounter{table}{-1}\n") + "\n"
    return ("\\begin{landscape}\n" + o + "\\end{landscape}\n") if wide else o

WIDE = {"S4", "S5", "S6", "S7", "S8"}

def between(a, b):      # blocks of the page between two headings
    e = soup.find(id=a); r = []
    while True:
        e = e.find_next_sibling()
        if e is None or e.get("id") == b:
            return r
        r.append(e)

def block(e):
    if e.name == "ul":
        return ul(e) + "\n"
    if e.name == "figure":
        return figure(re.match(r"Figure (S?\d+)", e.figcaption.b.get_text())[1])
    if e.name == "div" and e.table:
        c = e.table.caption
        num = re.match(r"Table (S?\d+)", c.get_text())[1] if c else None
        return table(e.table, num, num in WIDE)
    raise SystemExit(f"unexpected block {e.name} {str(e)[:120]}")

PRE = r"""% !TEX program = pdflatex
% Draft of 19 December 2026. Bullet points on purpose; the prose comes later.
% The text was copied from https://denolle-lab.github.io/cascadia_obs_ensemble/shared/paper-draft/
% Science Advances uses numbered citations: set \numberedtrue below to switch.
\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\newif\ifnumbered
\numberedfalse
\usepackage{iftex}
\ifPDFTeX
  \usepackage[utf8]{inputenc}
  \usepackage[T1]{fontenc}
  \usepackage{lmodern}
  \usepackage{textcomp}
  \DeclareUnicodeCharacter{2010}{-}
  \DeclareUnicodeCharacter{2011}{-}
\else
  \usepackage{fontspec}
\fi
\usepackage{amsmath,amssymb,graphicx,xcolor,array,booktabs,longtable,pdflscape,placeins,enumitem,caption}
\ifnumbered
  \usepackage[numbers,sort&compress]{natbib}
  \newcommand{\work}[1]{\citet{#1}}
\else
  \usepackage[authoryear,round]{natbib}
  \setcitestyle{aysep={}}
  \newcommand{\work}[1]{\citealt{#1}}
\fi
\usepackage[hidelinks]{hyperref}
\usepackage{lineno}
\setlist[itemize]{nosep,leftmargin=1.3em}
\captionsetup{justification=raggedright,singlelinecheck=false,font=small,labelfont=bf,labelsep=period}
\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}\setlength{\emergencystretch}{3em}\sloppy
% strength of a result
\newcommand{\holds}{\textcolor[HTML]{0B6B2B}{\textbf{[holds]}}}
\newcommand{\suggestive}{\textcolor[HTML]{8A5A00}{\textbf{[suggestive]}}}
\newcommand{\notsupported}{\textcolor[HTML]{555555}{\textbf{[not supported]}}}
\newcommand{\notdecided}{\textcolor[HTML]{555555}{\textbf{[not decided]}}}
"""
title = prose(soup.h1.get_text(), False)
warn = "The earthquake catalog behind this draft is unpublished. Please do not redistribute or cite."
assert warn in soup.get_text()

# ------------------------------------------------------------------ main.tex
m = PRE + r"""\renewcommand{\thesubsection}{\arabic{subsection}}
\renewcommand{\thesubsubsection}{\thesubsection.\arabic{subsubsection}}
\setcounter{secnumdepth}{3}
\title{""" + title + r"""}
\author{[Author list and affiliations to be set]}
\date{Draft for discussion, 19 December 2026. Target: Science Advances.\\[4pt] \textbf{""" + warn + r"""}}
\begin{document}
\maketitle
\linenumbers

\section*{Abstract}
[To be written as prose by the authors. Key points:]
"""
key = between("key", "intro")
m += block(key[0])
m += "\n\\textbf{Teaser.} [To be written]\n\n\\section*{How strong is each result}\n[For co-authors; to be removed before submission]\n\n" + block(key[2])
m += "\\section*{Introduction}\n" + "".join(block(e) for e in between("intro", "s1")) + "\\section*{Results}\n"
for i in range(1, 7):
    h = soup.find(id=f"s{i}")
    name = prose(re.sub(r"^\d\. ", "", h.get_text()), False)
    m += f"\\FloatBarrier\n\\subsection{{{name}}}\\label{{sec:{i}}}\n"
    for e in between(f"s{i}", f"s{i+1}" if i < 6 else "disc"):
        if e.name == "h3":
            t = e.get_text(); q = re.match(r"(\d\.\d) (.*)", t)
            m += (f"\\FloatBarrier\n\\subsubsection{{{prose(q[2], False)}}}\\label{{sec:{q[1]}}}\n" if q else f"\\subsubsection*{{{prose(t, False)}}}\n")
        else:
            m += block(e)
m += "\\FloatBarrier\n\\section*{Discussion}\n" + "".join(block(e) for e in between("disc", "meth"))
m += "\\section*{Materials and Methods}\n" + "".join(block(e) for e in between("meth", "supp"))
m += r"""\section*{Acknowledgments}
\begin{itemize}
\item Funding: [to be written]
\item Author contributions: [to be written]
\item Competing interests: [to be written]
\item Data and materials availability: the catalog, picks and boundary lines will be released with the paper; release date to be set. Code: \url{https://github.com/Denolle-Lab/cascadia_obs_ensemble}
\end{itemize}

\section*{Still open}
[For co-authors; to be removed before submission]
""" + "".join(block(e) for e in between("open", "refs")) + "\n\\nocite{BCGS2026,MGL1211}\n\\bibliographystyle{plainnat}\n\\bibliography{references}\n\\end{document}\n"
(out / "main.tex").write_text(m)

# ------------------------------------------------------------------ supplement.tex
SUPP = True
s = PRE + r"""\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thetable}{S\arabic{table}}
\usepackage{titlesec}
\titleformat{\section}{\normalfont\large\bfseries}{Text \thesection.}{0.5em}{}
\title{Supplementary Materials for\\ """ + title + r"""}
\author{[Author list to be set]}
\date{Draft for discussion, 19 December 2026.\\[4pt] \textbf{""" + warn + r"""}}
\begin{document}
\maketitle
\linenumbers

\textbf{This file contains:} Supplementary Text S1 to S%d, Figures S1 to S%d, Tables S1 to S%d.

"""
T = soup.find_all("h4", id=re.compile(r"^ts\d+"))
sf = sorted((k for k in FIGS if k[0] == "S"), key=lambda k: int(k[1:])); st = sorted((k for k in TABS if k[0] == "S"), key=lambda k: int(k[1:]))
for i, h in enumerate(T):
    n = re.match(r"Text (S\d+)\. (.*)", h.get_text()); assert n[1] == f"S{i+1}"
    s += f"\\section{{{prose(n[2], False)}}}\\label{{text:{n[1]}}}\n" + ul(h.find_next_sibling("ul")) + "\n"
s = s.replace("S%d", "\u0002").replace("\u0002", f"S{len(T)+1}", 1).replace("\u0002", f"S{len(sf)}", 1).replace("\u0002", f"S{len(st)}", 1)
s += f"\\section{{Everything we tried, failures included}}\\label{{text:S{len(T)+1}}}\n" + ul(soup.find(id="tried").find_next_sibling("ul")) + "\\begin{itemize}\n\\item tests: Table~\\ref{tab:S6}; software and versions: Table~\\ref{tab:S7}\n\\end{itemize}\n\n\\clearpage\n"
for j, k in enumerate(sf):
    assert k == f"S{j+1}"
    s += figure(k) + ("\\clearpage\n" if j % 2 else "")
s += "\\clearpage\n"
for j, k in enumerate(st):
    assert k == f"S{j+1}"
    s += table(TABS[k], k, k in WIDE)
    u = TABS[k].find_parent("div").find_next_sibling()
    if u is not None and u.name == "ul":
        s += "\\vspace{6pt}\n" + ul(u) + "\n"
s += "\\bibliographystyle{plainnat}\n\\bibliography{references}\n\\end{document}\n"
(out / "supplement.tex").write_text(s)

# ------------------------------------------------------------------ references.bib: only what the two files cite
used = set()
for g in re.findall(r"\\(?:work|citep|nocite)\{([^}]+)\}", m + s):
    used |= set(g.split(","))
ent = {re.match(r"@\w+\{([^,]+),", e)[1]: e.strip() for e in re.split(r"\n(?=@)", bib.read_text()) if e.startswith("@")}
def clean(k, e):         # downloaded records: brace names, HTML, months, missing co-authors, year of the printed volume
    e = re.sub(r"<(i|b|sub|sup|scp)>(.*?)</\1>", lambda m: " " + m[2] + " ", e)
    e = re.sub(r"(?m)^\s*(month|ISSN|url|copyright|abstractNote|keywords)\s*=.*\n", "", e) if re.search(r"(?i)\bdoi ?=", e) else e
    e = e.replace("&amp;", "&").replace("\\&", "&").replace("&", r"\&")
    for a, b in (("\u2010", "-"), ("\u2011", "-"), ("\u2013", "--"), ("\u2014", "---"), ("\u2019", "'"), ("\u2009", " "), ("\u00a0", " "), ("\u2002", " ")):
        e = e.replace(a, b)
    au = re.search(r"author ?= ?\{(.*)\},?\s*\n", e)
    if au and "{" in au[1]:
        e = e.replace(au[0], "author={" + re.sub(r"[{}]", "", au[1]) + "},\n")
    for a, b in (("author={Wiemer, S.}", "author={Wiemer, S. and Wyss, M.}"), ("author={Zhang, H.}", "author={Zhang, H. and Thurber, C. H.}")):
        e = e.replace(a, b)
    e = re.sub(r"title ?= ?\{(.*?)\},?\s*\n(?=\s*\w+ ?=|\})", lambda m: "title={{" + re.sub(r"\s+", " ", m[1]).strip() + "}},\n  ", e, count=1, flags=re.S)
    ys = {t[-4:] for t in SEEN.get(k, ())}
    if len(ys) == 1:
        y = ys.pop(); old = re.search(r"year ?= ?\{?(\d{4})", e)[1]
        if y != old:
            print(f"year of {k}: record {old}, page {y}"); e = re.sub(r"year ?= ?\{?\d{4}\}?", f"year={{{y}}}", e)
    return re.sub(r",?\s*\}\s*$", "\n}", e)
ent = {k: clean(k, e) for k, e in ent.items()}
ent.update({re.match(r"@\w+\{([^,]+),", e)[1]: e.strip() for e in re.split(r"\n(?=@)", M.EXTRA) if e.startswith("@")})
for k, names in sorted(SEEN.items()):          # the label LaTeX prints must be the label on the page
    a = re.search(r"author ?= ?\{(.*)\}", ent[k])[1]; L = a.split(" and "); s1 = lambda x: (x.split(",")[0] if "," in x else x.split()[-1])
    lab = re.sub(r"[{}]", "", a) if a.startswith("{") else s1(L[0]) + ("" if len(L) == 1 else f" & {s1(L[1])}" if len(L) == 2 else " et al.")
    for nm in names:
        if flat(nm[:-5]).replace("\u2019", "'") != flat(lab):
            print("LABEL", k, "page:", nm, "| record:", lab)
assert used <= set(ent), used - set(ent)
(out / "references.bib").write_text("% Entries resolved from their DOIs at doi.org on 2026-12-19, except the three marked by hand\n\n" + "\n\n".join(ent[k] for k in sorted(used)) + "\n")
from concurrent.futures import ProcessPoolExecutor
with ProcessPoolExecutor(8) as ex:
    list(ex.map(copy_figure, JOBS))
print("figures", len(FIGS), "tables", len(TABS), "texts", len(T) + 1, "references", len(used), "main-only", len({x for g in re.findall(r"\\(?:work|citep)\{([^}]+)\}", m) for x in g.split(",")}))
print("names without a reference entry:", sorted(MISS))
