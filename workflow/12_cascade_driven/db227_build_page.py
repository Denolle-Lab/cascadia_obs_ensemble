import sys
"""Build the shareable paper draft (one self-contained HTML file). D-B223."""
import base64, csv, io, html
from PIL import Image
D = "/wd1/mdenolle_data/paper_plan/paper_draft_1218/"
R = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/"


def ul(items):
    out = "<ul>"
    for i in items:
        if isinstance(i, (tuple, list)):
            out += f"<li>{i[0]}{ul(i[1])}</li>"
        else:
            out += f"<li>{i}</li>"
    return out + "</ul>"


def fig(name, num, title, caps, width=1060):
    im = Image.open(D + f"figs/{name}.png").convert("RGB")
    b = io.BytesIO(); im.save(b, "JPEG", quality=88, optimize=True)
    u = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
    return (f'<figure id="{name.split("_")[0].lower()}"><img alt="{html.escape(title)}" width="{im.width}" height="{im.height}" style="max-width:min(100%,{width}px)" src="{u}">'
            f'<figcaption><b>{num}. {title}</b>{ul(caps)}</figcaption></figure>')


H = '<span class="s h">holds</span>'
S = '<span class="s g">suggestive</span>'
N = '<span class="s n">not supported</span>'
X = '<span class="s n">not decided</span>'

# ---------------------------------------------------------------- Table 1
NAME = [("ANSS ComCat", "ANSS ComCat", "land networks"), ("NRCan (Earthquakes Canada)", "Earthquakes Canada", "land network"), ("NCAeqDD v201112.1", "Northern California double difference (Waldhauser &amp; Schaff 2008)", "land network, relocated"),
        ("ISC Bulletin (two boxes)", "ISC Bulletin", "global"), ("ISC-EHB", "ISC-EHB", "global, relocated"), ("Morton et al. 2023", "Morton et al. 2023", "subduction zone, templates"),
        ("Morton et al. 2018 (Table S1)", "Morton et al. 2018", "subduction zone, templates"), ("Niksejel & Zhang 2026", "Niksejel &amp; Zhang 2026", "offshore Cascadia, machine learning"),
        ("Lange et al. 2026 (absolute)", "Lange et al. 2026", "Blanco array"), ("Zhou et al. 2024", "Zhou et al. 2024", "Blanco array"), ("Gong & Lee 2025", "Gong &amp; Lee 2025", "Mendocino triple junction"),
        ("Liu et al. 2026 (repeaters)", "Liu et al. 2026, repeaters", "Mendocino transform"), ("Liu et al. 2026 (2016 sequence)", "Liu et al. 2026, 2016 sequence", "Mendocino transform, templates"),
        ("Wilcock et al. 2016 (Axial, HI n8)", "Wilcock et al. 2016", "Axial cabled array"), ("OOI Axial catalog (Wilcock group)", "OOI Axial catalog", "Axial cabled array"),
        ("Axial MLDD v202112.2", "Wang et al. 2024", "Axial cabled array, machine learning"), ("Krauss et al. 2023 v2 (Endeavour)", "Krauss et al. 2023", "Endeavour cabled array")]
C = {x["catalog"]: x for x in csv.DictReader(open(R + "FINAL_DB218/catalog_compare/comparison_table.csv"))}
rows, more = "", 0
for k, n, w in NAME:
    x = C[k]; g = lambda c: int(float(x[c]))
    t, m, miss, o = g("n_theirs_in_overlap"), g("v4B_theirs_matched"), g("v4B_theirs_missed"), g("v4B_ours_in_overlap")
    assert t == m + miss, k
    more += o > t
    yr = f'{x["overlap_start"][:7]} to {x["overlap_end"][:7]}'
    rows += f'<tr><td>{n}</td><td>{w}</td><td>{yr}</td><td class="r">{t:,}</td><td class="r">{m:,}</td><td class="r"><b>{100*m/t:.1f}</b></td><td class="r">{miss:,}</td><td class="r">{o:,}</td></tr>'
assert more == 12, more
TAB1 = ('<div class="tw" id="t1"><table><caption><b>Table 1. This catalog against 17 others</b>, in the area and months that both cover</caption><tr><th>catalog</th><th>coverage</th><th>months compared</th><th>their events</th><th>matched</th><th>matched (%)</th><th>missed</th><th>our events</th></tr>' + rows + "</table></div>")

# ---------------------------------------------------------------- Table S1
F = [x for x in csv.DictReader(open(R + "minimal/FINAL_DB223/final_shares.csv")) if x["arm"] == "v4B_v4BM"]
cols = F[0].keys()
shuf = [c for c in cols if "shuf" in c.lower()]
SEG = [("GR", "Gorda Ridge"), ("AX", "Axial Seamount"), ("JR", "Juan de Fuca Ridge"), ("BL", "Blanco transform"), ("MFZ", "Mendocino transform"), ("GP", "Gorda plate"), ("EXP", "Explorer plate"), ("GS", "Gorda slab"), ("MTJ", "triple junction")]
sv = {}
for x in F:
    sv[x["seg"], x["rule"]] = x
print("shuffle columns", shuf)
f1 = lambda v: f"{100*float(v):.1f}"
SH = next(c for c in shuf if "swarm" in c and "lo" not in c and "hi" not in c) if any("swarm" in c for c in shuf) else shuf[0]
rows = ""
for s, n in SEG:
    a, b = sv[s, "1"], sv[s, "2"]
    cell = lambda z: f'{f1(z["swarm"])} [{f1(z["swarm_lo"])}, {f1(z["swarm_hi"])}]'
    rows += f'<tr><td>{n}</td><td class="r">{int(a["n_L"]):,}</td><td class="r">{cell(a)}</td><td class="r">{f1(a[SH])}</td><td class="r">{cell(b)}</td><td class="r">{f1(b[SH])}</td></tr>'
TABS1 = ('<div class="tw"><table><caption><b>Table S1. Swarm share by segment</b> (this catalog, its own magnitudes; % of labelled events, 95 % interval)</caption><tr><th>segment</th><th>labelled events</th><th>rule 1</th><th>rule 1, times shuffled</th><th>rule 2</th><th>rule 2, times shuffled</th></tr>' + rows + "</table></div>")

ON = {(x["section"], x["catalog"], x["bin_km"]): x for x in csv.DictReader(open("/wd1/mdenolle_data/paper_plan/plate_boundaries_north_1218/offsets_north.csv"))}
rows = ""
for s, n in [("JRS", "Juan de Fuca Ridge, south of Axial"), ("JRN", "Juan de Fuca Ridge, Axial to 47.5° N"), ("EN", "Endeavour and West Valley"), ("SOV", "Sovanco transform"), ("NOO", "Nootka fault zone (reference: Hasterok et al. 2022)")]:
    for c, cn in [("v4B p80", "this catalog, best-located 80 %"), ("v4B all", "this catalog, all events"), ("NRCan", "Earthquakes Canada"), ("Weekly 2013 (2003-2006)", "Weekly et al. 2013"), ("Krauss 2023 (2016 on)", "Krauss et al. 2023")]:
        x = ON.get((s, c, "5.0"))
        if not x or int(float(x["bins"])) < 5 or (s == "JRN" and c.startswith("Weekly")):
            continue
        g = lambda k: f'{float(x[k]):+.1f} [{float(x[k + "_lo"]):.1f}, {float(x[k + "_hi"]):.1f}]' if x.get(k) else "none"
        rows += f'<tr><td>{n}</td><td>{cn}</td><td class="r">{int(float(x["bins"]))}</td><td class="r">{g("off_pb2002")}</td><td class="r">{g("off_axis")}</td></tr>'
TABS2 = ('<div class="tw"><table><caption><b>Table S2. Northern boundaries: distance of the earthquake line from the plate model and from the seafloor axis</b> (km, 95 % interval; east + for ridges, north + for Sovanco and Nootka)</caption><tr><th>boundary</th><th>catalog</th><th>5 km bins</th><th>from PB2002</th><th>from the seafloor axis</th></tr>' + rows + "</table></div>")

SHD = list(csv.DictReader(open("/wd1/mdenolle_data/paper_plan/airgun_1218/airgun_flags_v4B.csv")))
rows = ""
for d, n in [("2012-07-03", "3 July 2012"), ("2012-07-04", "4 July"), ("2012-07-05", "5 July"), ("2012-07-06", "6 July")]:
    q = [x for x in SHD if x["time"].startswith(d)]; m = [float(x["magnitude"]) for x in q]; la = [float(x["lat"]) for x in q]; lo = [-float(x["lon"]) for x in q]; pr = sum("probable" in x["shot"] for x in q); t = sorted(x["time"][11:16] for x in q); st = sorted(int(float(x["n_sta"])) for x in q)
    rows += f'<tr><td>{d if not n else n}</td><td class="r">{len(q)}{f" ({pr} probable)" if pr else ""}</td><td>{t[0]}{"-" + t[-1] if len(q) > 1 else ""}</td><td>{min(la):.2f}{f"-{max(la):.2f}" if len(q) > 1 else ""}</td><td>{min(lo):.2f}{f"-{max(lo):.2f}" if len(q) > 1 else ""}</td><td>{min(m):.1f}{f"-{max(m):.1f}" if len(q) > 1 else ""}</td><td class="r">{st[0]}{f"-{st[-1]}" if len(q) > 1 else ""}</td></tr>'
assert len(SHD) == 72
TABS3 = ('<div class="tw"><table><caption><b>Table S3. Events removed as airgun shots</b> (72 events; the full list will come with the catalog)</caption><tr><th>day</th><th>events</th><th>time (UTC)</th><th>latitude N</th><th>longitude W</th><th>magnitude given</th><th>stations</th></tr>' + rows + "</table></div>")

REFS = [("Schorlemmer, Wiemer &amp; Wyss 2005, Nature 437, 539-542", "10.1038/nature04094"), ("Scholz 2015, Geophys. Res. Lett. 42, 1399-1402", "10.1002/2014GL062863"), ("van der Elst 2021, J. Geophys. Res. 126", "10.1029/2020JB021027"), ("Wiemer &amp; Wyss 2000, Bull. Seismol. Soc. Am. 90, 859-869", "10.1785/0119990114"), ("Braunmiller &amp; Nábělek 2002, J. Geophys. Res. 107", "10.1029/2001JB000220"), ("Carbotte et al. 2024, Sci. Adv. 10, eadl3198", "10.1126/sciadv.adl3198"), ("Cruise MGL1211, R/V Marcus G. Langseth, Rolling Deck to Repository", "10.7284/903113"),
        ("Goldfinger et al. 1992, Geology 20, 141", "10.1130/0091-7613(1992)020&lt;0141:TSTATO&gt;2.3.CO;2"), ("Goldfinger et al. 1997, J. Geophys. Res. 102, 8217-8243", "10.1029/96JB02655"), ("Hasterok et al. 2022, Earth-Sci. Rev. 231, 104069", "10.1016/j.earscirev.2022.104069"),
        ("Hutchinson et al. 2023, Sci. Rep. 13, 7873", "10.1038/s41598-023-33310-z"), ("Nolan et al. 2026, Seismica 2(4)", "10.26443/seismica.v2i4.1678"), ("Ristau, Rogers &amp; Cassidy 2007, Can. J. Earth Sci. 44, 127-148", "10.1139/E06-057"), ("Sautter et al. 2026, MAPRIDGES v2602, SEANOE (mapped ridge axes)", "10.17882/99981"),
        ("Tréhu, Braunmiller &amp; Nábělek 2008, Geology 36, 127", "10.1130/G24145A.1"), ("Tréhu, Blakely &amp; Williams 2012, Geology 40, 103-106", "10.1130/G32460.1"), ("Tréhu et al. 2018, Oceanography 31(1), 104-113", "10.5670/oceanog.2018.116"), ("U.S. Geological Survey, Quaternary fault and fold database", "10.5066/F7S75FJM"), ("Weekly et al. 2013, Geochem. Geophys. Geosyst. 14, 1375-1398", "10.1002/ggge.20105"),
        ("Bird 2003, Geochem. Geophys. Geosyst. 4 (plate model PB2002)", "10.1029/2001GC000252"),
        ("Gong &amp; Lee 2025, data set", "10.5281/zenodo.16996036"), ("Krauss et al. 2023, J. Geophys. Res. 128", "10.1029/2022JB025662"), ("Kuna, Nábělek &amp; Braunmiller 2019, Nat. Geosci. 12, 138-142", "10.1038/s41561-018-0287-1"),
        ("Lange, Ren &amp; Grevemeyer 2026, J. Geophys. Res. 131", "10.1029/2025JB031584"), ("Liu, Liu &amp; Tan 2026, Earth Planet. Sci. Lett. 697, 120421", "10.1016/j.epsl.2026.120421"),
        ("Materna, Taira &amp; Bürgmann 2018, Geophys. Res. Lett. 45, 699-707", "10.1002/2017GL075899"), ("McBrearty &amp; Beroza 2023, Bull. Seismol. Soc. Am. 113, 524-547 (GENIE)", "10.1785/0120220182"),
        ("McBrearty &amp; Beroza 2025, Earth Planets Space 77, 127 (GraphDD)", "10.1186/s40623-025-02251-4"), ("Morton, Bilek &amp; Rowe 2018, Geology 46, 943-946", "10.1130/G45354.1"), ("Morton, Bilek &amp; Rowe 2023, J. Geophys. Res. 128", "10.1029/2023JB026607"),
        ("Mousavi et al. 2020, Nat. Commun. 11, 3952", "10.1038/s41467-020-17591-w"), ("Niksejel &amp; Zhang 2026, data set", "10.5281/zenodo.19003903"), ("Stone et al. 2018, J. Geophys. Res. 123, 641-652", "10.1002/2017JB014966"),
        ("Toomey et al. 2014, Oceanography 27, 138-150", "10.5670/oceanog.2014.49"),
        ("Waldhauser &amp; Schaff 2008, J. Geophys. Res. 113", "10.1029/2007JB005479"), ("Wang et al. 2024, Seismol. Res. Lett. 95, 2651-2662", "10.1785/0220240086"), ("Wells &amp; Coppersmith 1994, Bull. Seismol. Soc. Am. 84, 974-1002", "10.1785/BSSA0840040974"),
        ("Wilcock et al. 2016, Science 354, 1395-1399", "10.1126/science.aah5563"), ("Woollam et al. 2022, Seismol. Res. Lett. 93, 1695-1709", "10.1785/0220210324"), ("Yuan et al. 2023, IEEE Trans. Geosci. Remote Sens. 61", "10.1109/TGRS.2023.3320148"),
        ("Zaliapin &amp; Ben-Zion 2013, J. Geophys. Res. 118, 2865-2877", "10.1002/jgrb.50178"), ("Han et al. 2016, J. Geophys. Res. 121, 1849-1872", "10.1002/2015JB012416"), ("Han et al. 2018, J. Geophys. Res. 123, 3122-3146", "10.1002/2017JB015059"), ("Horning et al. 2016, J. Geophys. Res. 121, 5859-5879", "10.1002/2016JB013228"), ("Zhu et al. 2020, J. Geophys. Res. 125", "10.1029/2019JB019239"), ("Nedimović et al. 2008, Geochem. Geophys. Geosyst. 9", "10.1029/2008GC002085"), ("Rathnayaka &amp; Gao 2019, Seismol. Res. Lett. 90, 294-304", "10.1785/0220180274"), ("Lucas et al. 2026, U.S. Geol. Surv. data release", "10.5066/P138BZRA"), ("Straume et al. 2019, Geochem. Geophys. Geosyst. 20, 1756-1772 (GlobSed)", "10.1029/2018GC008115"), ("Rychert, Harmon &amp; Tharimena 2018, Sci. Adv. 4, eaao1908", "10.1126/sciadv.aao1908"), ("Wong &amp; Grim 2015, U.S. Geol. Surv. Open-File Rep. 2015-1118 (sediment thickness grid)", "10.3133/ofr20151118"), ("Zaliapin &amp; Ben-Zion 2016, Geophys. J. Int. 207, 608-634", "10.1093/gji/ggw300"), ("Zhou et al. 2024, data set", "10.5281/zenodo.12569791")]

GH = "https://github.com/Denolle-Lab/cascadia_obs_ensemble/"
DEC = GH + "blob/tomo/tiles/workflow/10_tomography/DECISIONS.md"
cm = lambda h: f'<a href="{GH}commit/{h}"><code>{h[:8]}</code></a>'
VM = [("start", "CRESCENT model on land, 1-D ocean model offshore", "D-B005", "", "relocated the catalog", "22.3 | 3.1 | 13.4"),
      ("v0.1.0", "one coarse model of the whole margin; every tile starts from it", "D-B044", "1072aecc", "start of the tiles", ""),
      ("v0.3.0", "five tiles merged", "D-B046", "5844415f", "replaced: Vp/Vs down to 1.28 where S waves are few", ""),
      ("v0.3.1", "northern ridge tile left out; S velocities reset where S waves are few", "D-B049, D-B050, D-B051", "970f4b51", "relocated the catalog", "30.5 | 1.5 | 14.2"),
      ("v0.3.2", "water, air and slow shallow ocean crust added at the surface", "D-B076", "4c201288", "records the fields the locator used for the v0.3.1 relocation", "as v0.3.1"),
      ("v0.4.0", "inverted again with corrected pick times", "D-B077", "a9473766", "intermediate step", ""),
      ("v0.4.1", "events kept below the surface during the inversion", "D-B083", "94b084dc", "relocated the catalog", "34.2 | 1.4 | 18.9"),
      ("v0.4.2", "eight events paired with themselves removed; 100-member ensemble", "D-B099", "02871bbb", "best tiles at Blanco; used for the velocity results here", "33.4 | 1.1 | 17.1"),
      ("v0.4.3", "two ocean columns and one 1-D network model, tested on a subset", "D-B155, D-B157", "ab1aa69a", "ocean columns no better on moment tensors (15.4 and 16.1 km against 13.9 km); 1-D better (7.3 km) but fails on land; no version kept", ""),
      ("v0.4.4", "tiles rebuilt with a 1 km ray-tracing step", "D-B162", "210e484c", "failed the comparison with published velocity profiles; not used to relocate", ""),
      ("v0.5.0", "published ocean crust, mantle and sediment columns offshore", "D-B159", "531184a7", "pilot at Nootka and Blanco only", ""),
      ("v0.5.1", "same, on v0.4.4", "D-B162", "70d3c699", "agrees with published profiles at 10 of 10 places; wrong Vp/Vs in the wedge", ""),
      ("v0.5.2", "wedge Vp/Vs corrected", "D-B165", "f84ef9bc", "relocated the catalog; best at Nootka, worst at Blanco", "14.6 | 5.3 | 15.0"),
      ("v0.5.3", "published velocities of the wedge, shelf and slope sediment added; seven variants", "D-B172", "3134dbda", "best match to measured S delays; never used to relocate", "")]
TABS4 = ('<div class="tw"><table><caption><b>Table S4. Velocity models tried.</b> Depth errors are medians in km at Nootka | Blanco | offshore moment tensors; positive is too deep. Catalog used here: 0.5 | -0.1 | 5.9. Decision numbers point to the <a href="' + DEC + '">decision log</a>.</caption><tr><th>version</th><th>what changed</th><th>outcome</th><th>depth error (km)</th><th>decision</th><th>code</th></tr>'
         + "".join(f"<tr><td><b>{v}</b></td><td>{w}</td><td>{o}</td><td class='r'>{e or 'not scored'}</td><td>{d}</td><td>{cm(c) if c else ''}</td></tr>" for v, w, d, c, o, e in VM) + "</table></div>")
doi = lambda d, t=None: f'<a href="https://doi.org/{d}">{t or d}</a>'
SV = [("Han et al. 2016", "10.1002/2015jb012416", "reflection lines, ridge to trench, Oregon and Washington (2012)", "107", "0.07 to 3.46", "read from their figure", "compared"),
      ("Han et al. 2018", "10.1002/2017jb015059", "reflection line along the trench, Oregon and Washington (2012)", "80", "1.82 to 3.02", "read from their figure", "compared"),
      ("Zhu et al. 2020", "10.1029/2019jb019239", "seafloor seismometers on the same 2012 lines; also gives the S delay", "56", "0.02 to 3.01", "printed table", "compared; also the source of the sediment law in v0.5"),
      ("Rathnayaka &amp; Gao 2019", "10.1785/0220180274", "airgun refraction under seafloor stations, 44 to 48 N (2012)", "73", "0.08 to 4.96", "read from their figure", "compared; includes the wedge on the slope and shelf"),
      ("Nedimović et al. 2008", "10.1029/2008gc002085", "three reflection lines across the ridge flanks (2002)", "175", "travel time only", "read from their figure", "map only"),
      ("Lucas et al. 2026, data", "10.5066/P138BZRA", "frontal thrust picks on 19 reflection lines at the deformation front (2021)", "19", "2.21 to 8.12", "data file", "compared; whole column above the slab, not sediment alone"),
      ("Drill holes: DSDP 5, 18; ODP 139, 146, 168, 169; IODP 327", "", "ridge flanks, trench, slope, Middle Valley, Escanaba Trough", "28 of 36", "0.04 to 2.50", "site chapters", "compared; 8 holes give no basement depth"),
      ("Wong &amp; Grim 2015", "10.3133/ofr20151118", "grid from reflection lines of 1984, about 30 km apart", "grid", "to 2.4", "data file", "compared; too thin against the surveys above"),
      ("GlobSed, Straume et al. 2019", "10.1029/2018gc008115", "global compilation", "grid", "", "data file", "compared; good below 1 km, 35 % too thin above 2 km"),
      ("Horning et al. 2016", "10.1002/2016jb013228", "refraction model of the Oregon line (2012)", "none", "", "text", "sediment P velocity: 1.7 km/s at the seafloor, rising by 0.6 km/s per km"),
      ("Carbotte et al. 2024", "10.1126/sciadv.adl3198", "plate boundary off the whole margin (2021)", "grid", "", "text and data file", "not used as basement: off Oregon it lies 1.3 to 1.7 km above the crust")]
NR = [("Canales et al. 2017", "10.1038/ngeo3050"), ("Canales et al. 2005", "10.1029/2005jb003630"), ("Han et al. 2017", "10.1038/s41561-017-0007-2"), ("Nedimović et al. 2009", "10.1016/j.epsl.2009.04.013"), ("Gulick et al. 1998", "10.1029/98jb02526"), ("Flueh et al. 1998", "10.1016/s0040-1951(98)00091-2"), ("Gerdom et al. 2000", "10.1016/s0040-1951(00)00190-6")]
ND = [("top of the oceanic crust, 2021 survey", "10.60521/331666"), ("sediment and wedge velocities, 2021 survey", "10.60521/333185"), ("Oregon line velocities, 2012", "10.26022/IEDA/329887"), ("along-trench line velocities, 2012", "10.26022/IEDA/329891")]
TABS5 = ('<div class="tw"><table><caption><b>Table S5. Seismic surveys and drill holes that constrain the sediment thickness.</b> "Compared" means compared with the two grids; only 10 stations with a measured delay and 19 with a correction lie within 10 km of a point.</caption><tr><th>source</th><th>survey</th><th>values</th><th>thickness (km)</th><th>how read</th><th>use here</th></tr>'
         + "".join(f"<tr><td><b>{a}</b>{'<br>' + doi(d) if d else ''}</td><td>{w}</td><td class='r'>{n}</td><td class='r'>{t}</td><td>{h}</td><td>{u}</td></tr>" for a, d, w, n, t, h, u in SV) + "</table></div>"
         + "<ul><li>Not read yet, full text not open to us: " + "; ".join(doi(d, a) for a, d in NR) + "</li><li>Data not obtained yet, the repository did not serve the files on 19 December 2026: " + "; ".join(doi(d, a) for a, d in ND) + "</li><li>Gaps: the Gorda plate, the Explorer plate and the margin south of 44 N have only drill holes and thrust picks</li></ul>")

B = []
A = B.append
A('<p class="box warn"><b>Draft for discussion, 19 December 2026.</b> The earthquake catalog behind this draft is unpublished. Please do not redistribute or cite. The text is in bullet points on purpose; the prose comes later.</p>')
A("<h1>Where the boundaries of the Juan de Fuca plate system lie, and how they release their earthquakes</h1>")
A('<p class="sub">Target: Science Advances. Author list to be set.</p>')
A('<nav><a href="#key">Key points</a><a href="#intro">Introduction</a><a href="#s1">1 Catalog</a><a href="#s2">2 Positions</a><a href="#s3">3 Swarms</a><a href="#s4">4 Along strike</a><a href="#s5">5 Subduction margin</a><a href="#s6">6 Velocity</a><a href="#disc">Discussion</a><a href="#meth">Methods</a><a href="#supp">Supplement</a><a href="#open">Still open</a><a href="#refs">References</a></nav>')
A('<h2 id="key">Key points</h2>')
A(ul(["One seafloor and land array gives one catalog for the ridges, transforms, triple junction, plate interiors and subducting slab of one plate system: 171,459 events, 2010-2016.",
      "The boundaries drawn from the earthquakes lie up to 16 km from the global plate model PB2002. Along the ridges they follow the axis mapped on the seafloor.",
      "The Blanco transform is four strands joined by three step-overs. The largest, about 12 km, is at the Cascadia Depression.",
      "Swarms hold 26 % of the earthquakes on Blanco and 32 % on the Gorda Ridge, against 7 % in the Gorda plate, 2 % on the Mendocino transform and 1 % at the triple junction.",
      "Two transforms of the same plate system therefore release earthquakes differently.",
      "The b-value follows the same split: 1.5 to 1.6 on Blanco and the Gorda Ridge, 1.0 on the Mendocino transform and at the triple junction, 0.7 to 0.8 in the Juan de Fuca slab.",
      "Off central Oregon, a patch about 1 km long beyond the landward end of the Alvin Canyon fault was active in 2012 and again in 2015. It does not line up with the fault, and its first motions do not fit vertical slip on the mapped strike. S/P ratios lean towards thrust slip without proving it, and long-period waves do not decide.",
      "72 events on that shelf in July 2012 were airgun shots of a survey ship. They are removed."]))
A('<h3>How strong is each result</h3>')
A('<div class="tw"><table><tr><th>result</th><th>strength</th><th>why</th></tr>'
  f"<tr><td>One catalog across all boundary types</td><td>{H}</td><td>larger than 12 of the 17 catalogs compared; gaps listed in section 1</td></tr>"
  f"<tr><td>Blanco and Gorda Ridge offsets from PB2002</td><td>{H}</td><td>same sign in two location methods</td></tr>"
  f"<tr><td>Juan de Fuca Ridge follows the seafloor axis, 4 to 7 km east of PB2002</td><td>{H}</td><td>two gaps of about 40 km without enough events; agrees with the seafloor map within 1 to 2 km</td></tr>"
  f"<tr><td>Eastern Sovanco transform lies south of PB2002</td><td>{H} (sign), {S} (size)</td><td>14 km here, 8 km in the Canadian catalog; far from our stations</td></tr>"
  f"<tr><td>Mendocino transform lies north of PB2002</td><td>{H} (sign), {S} (size)</td><td>7 of 7 catalogs; 3.8 to 10.2 km</td></tr>"
  f"<tr><td>More swarms on Blanco and the Gorda Ridge</td><td>{H}</td><td>48 of 48 combinations of catalog, rule and label version</td></tr>"
  f"<tr><td>Blanco and Mendocino differ</td><td>{H}</td><td>all four label sets and both rules; one pair of faults, cause not tested</td></tr>"
  f"<tr><td>Blanco Ridge strand has the fewest swarms of Blanco</td><td>{S}</td><td>found after looking at the data</td></tr>"
  f"<tr><td>October 2012 Blanco swarm grew 3.3 km in 7 hours</td><td>{S}</td><td>one swarm; seen in three location sets</td></tr>"
  f"<tr><td>Compact cluster beyond the end of the Alvin Canyon fault, active in 2012 and 2015</td><td>{H}</td><td>both episodes appear in three other catalogs</td></tr>"
  f"<tr><td>That cluster is a swarm</td><td>{S}</td><td>rule 1 says yes, rule 2 says no</td></tr>"
  f"<tr><td>That cluster is the Alvin Canyon fault continuing landward</td><td>{N}</td><td>its trend differs from the fault by at least 30°; vertical slip on the mapped strike misfits 41 % of the first motions</td></tr>"
  f"<tr><td>That cluster is thrust slip near the plate boundary</td><td>{S}</td><td>fits 88 % of the first motions, but strike-slip on a strike turned by 22° fits about as well; S/P ratios lean the same way; long-period waveforms do not decide</td></tr>"
  f"<tr><td>b-value higher on Blanco than on the Mendocino transform</td><td>{H}</td><td>two magnitude scales, two estimators, and the same magnitude range; the reason is not tested</td></tr>"
  f"<tr><td>Low b-value in the Juan de Fuca slab</td><td>{H} (sign), {S} (size)</td><td>0.7 with the catalog magnitude, 0.8 with ours; below 1 in every version</td></tr>"
  f"<tr><td>New faults near the triple junction</td><td>{N}</td><td>4 candidates, none confirmed</td></tr>"
  f"<tr><td>Ridges swarm more than transforms</td><td>{N}</td><td>24 % against 23 %</td></tr></table></div>")

A('<h2 id="intro">Introduction</h2>')
A(ul(["Ridges, transforms, a triple junction and a subduction zone meet in one small plate system off western North America.",
      "Each was studied with its own array, catalog and method, so their earthquakes could not be compared directly.",
      "The Cascadia Initiative moved ocean-bottom stations over the whole plate between 2011 and 2015 (Toomey et al. 2014; Stone et al. 2018). Cabled stations cover Axial Seamount.",
      ("Questions", ["Where do the active boundaries lie?", "Do different boundaries release earthquakes the same way when one method looks at all of them?"]),
      "We give one catalog, the boundary positions, and the share of earthquakes in swarms on each boundary."]))

A('<h2 id="s1">1. One catalog for the whole plate system</h2>')
A(ul(["171,459 events from 2010 to 2016. ANSS ComCat has 29,683 for the same area and years (Table 1).",
      ("It contains most events of the recent offshore catalogs", ["92 % of Morton et al. 2023 along the subduction zone", "87 % of Lange et al. 2026 and 83 % of Zhou et al. 2024 at Blanco", "57 % of Niksejel &amp; Zhang 2026 and 56 % of ComCat over the region"]),
      "It has more events than 12 of the 17 catalogs compared. The other five each cover one segment.",
      ("Where it is incomplete", ["Axial: 20 to 28 % of the cabled-array events", "Explorer region: 2,590 of 3,123 Canadian network events on the plate are missed", "Large events: 64 of 172 ComCat events of M 4.5 or more are missed, including the M 6.6 of 8 December 2016",
                                  "Late 2016 is nearly empty", "2.4 % of events lie above the ground or seafloor: these are location errors, left as they are"]),
      ("Epicentre accuracy, checked with a survey ship (Figure S4)", ["68 airgun shots of July 2012 were in the catalog as earthquakes; the ship's position is known", "half are within 3 km of the ship and 90 % within 6 km, on the Oregon shelf", "they and 4 probable shots are now flagged as not earthquakes"]),
      "Offshore, only epicentres and times are used. Depths offshore are not resolved."]))
A(fig("F1_map", "Figure 1", "Earthquakes and stations, 2010-2016", ["Each event is coloured by its plate setting; 155,377 events are drawn. Events that are poorly recorded, have no magnitude or are not earthquakes are left out.", "Stations are those in our pick archive: 351 on the seafloor and 377 on land. They did not all run at the same time.", "Yellow lines: boundaries from the earthquakes (section 2). Red line: plate model PB2002 (Bird 2003)."], 860))
A(TAB1)
A(ul(["Matched: same event in both catalogs, one to one (Methods). Missed: in their catalog and not in ours.", "The Liu et al. 2016 sequence falls in our empty late-2016 period. Endeavour is compared only for July to December 2016, when our catalog holds 24 events there.", "Our event counts in this table still include the 72 airgun shots of July 2012."]))

A('<h2 id="s2">2. Where the boundaries lie</h2>')
A(ul([("Blanco transform", [f"5.8 km south of PB2002 [5.6, 5.9]; a second location method gives the same within 0.3 km. {H}", "Four strands, 45 to 145 km long, striking 292 to 296°", ("Three step-overs, perpendicular to the strands (Figure 4)", ["about 12 km at the Cascadia Depression (128.7° W, 43.8° N)", "7 km farther west (129.4° W, 44.1° N)", "5 km at the Gorda Depression: tentative"])]),
      ("Gorda Ridge", [f"15 km east of PB2002 in the far south, 12 km along the Escanaba Trough, 1.5 km farther north. {H}", "The seafloor axis agrees with the earthquakes, so the plate model is the line that is off."]),
      ("Mendocino transform", [f"North of PB2002 in 7 of 7 catalogs (Figure S3). {H}", f"5.9 km here [5.7, 6.1], 3.8 to 10.2 km in the others. {S}"]),
      ("Juan de Fuca Ridge (Figure 3)", [f"South of Axial: 7 km east of PB2002 [6.0, 7.4]. From Axial to 47.5° N: 4 km east [2.4, 4.5]. {H}", "It follows the axis mapped on the seafloor within 1 to 2 km, along the Cleft, Vance and Northern Symmetric segments.", "A sideways step of 8 km near 46.7° N, where two segments overlap, rests on two 5 km bins: tentative.", "Axial is left out of the line, because its earthquakes follow the caldera."]),
      ("Endeavour", ["At its south end (47.55-47.75° N) the earthquakes sit on the seafloor axis and 16 km west of PB2002, which follows the other of two overlapping segments there.", "Farther north our catalog has too few events. Local arrays put the earthquakes within 0.5 km of the seafloor axis (Weekly et al. 2013; Krauss et al. 2023)."]),
      ("Sovanco transform", [f"The eastern 55 km lies 14 km south-southwest of PB2002 [13.0, 15.4]; the Canadian catalog gives 8 km [4.8, 10.8]. {H} for the sign, {S} for the size.", "It strikes 305°, oblique to the line drawn from seafloor maps.", "Few earthquakes west of 129.8° W, as reported before (Braunmiller &amp; Nábělek 2002)."]),
      ("No line can be drawn", ["Nootka fault zone: the earthquakes spread over about 50 km across strike. Earlier work also describes a broad belt (Ristau et al. 2007).", "Explorer Ridge: 16 well-located events."]),
      "Along the Gorda and Juan de Fuca ridges the seafloor maps agree with the earthquakes, so it is the plate model that is off.",
      ("The new lines are a product of this work", ["20 lines: ridge segments, transform strands, step-overs and offsets, each with its length, strike and status (holds, tentative or drawn)", "GeoJSON and CSV, to be released with the catalog", "they are the yellow lines of Figures 1 to 4"]),
      "Offshore fault traces: 24 of 41 earthquake lines follow mapped faults, 13 are location artefacts and 4 are candidates. None of the 4 is shown to be a new fault."]))
A(fig("F2_boundaries", "Figure 2", "Southern plate boundaries from the earthquakes against PB2002", ["a: yellow lines are fitted to the earthquakes. The ends of the Gorda Ridge line are extended to meet the two transforms, for drawing only.", "b: distance from PB2002 with 95 % intervals. Positive is north for the transforms and east for the ridge.", "Comparison catalog: largely the same detections, located with NonLinLoc in a 3-D velocity model."], 960))
A(fig("N1_north", "Figure 3", "Northern plate boundaries from the earthquakes", ["a: yellow lines are fitted to the earthquakes and drawn only where there are enough of them. Dots at Endeavour: earthquake axis every 5 km, over too short a distance for a line.", "Blue-green lines: ridge axes and the Sovanco zone mapped on the seafloor (Sautter et al. 2026).", "b: distance of the earthquake line from PB2002 and from the nearest mapped axis, with 95 % intervals. Positive is east for the ridges and north for Sovanco.", "Where two mapped segments overlap, the nearer one is used, which favours small distances."], 1000))
A(fig("F3_blanco", "Figure 4", "The Blanco transform", ["a: strands fitted to the earthquakes. Step-overs are drawn perpendicular to the strands on either side.", "b: the same lines in a frame turned to the strands. Dots: densest earthquake line every 5 km, with 95 % intervals.", "c: share of labelled earthquakes in swarms, in 10 km bins. Dashed lines: step-overs. Crosses: bins with fewer than 20 events.",
                                                                  "The peak at 260-270 km is mostly the October 2012 swarm: 51 %, and 10 % without it. The peak at 180-190 km is 55 %, and 39 % without its largest swarm."], 860))

A('<h2 id="s3">3. How each boundary releases its earthquakes</h2>')
A(ul([("What is counted", ["Earthquakes are linked in time, distance and magnitude into clusters, then each cluster of five or more is typed as a swarm or a mainshock with aftershocks.", "<b>Rule 1</b>: a swarm meets two of three conditions: no dominant event (gap below 0.5 magnitude units), at least 20 % of events before the largest, and a branching cluster tree.", "<b>Rule 2</b>: a swarm has a long chain of linked events (mean depth of at least 5 links).", "<b>Swarm share</b>: percentage of labelled earthquakes that belong to swarms."]),
      (f"High shares (rule 1) {H}", ["Gorda Ridge 32 % [19, 44]", "Blanco 26 % [15, 38]"]),
      (f"Low shares (rule 1) {H}", ["Gorda plate 7 % [1, 18]", "Mendocino transform 2 % [0, 7]", "Gorda slab 2 % [1, 3]", "triple junction 1 % [0, 2]"]),
      "Blanco and the Gorda Ridge stay above the Gorda plate, the Mendocino transform and the triple junction in 48 of 48 combinations of catalog, magnitude, rule and label version.",
      ("Boundary type alone does not set the share", ["ridges together 24 % [12, 39], transforms together 23 % [13, 34]", "the two transforms differ by about a factor of ten: 26 % and 2 %"]),
      "Axial: 24 %, below the 47 % reached when its event times are shuffled. Its swarm share follows its high event rate, so it is not read as a contrast.",
      ("Not claimed", ["Juan de Fuca Ridge and Explorer plate: the share depends on the magnitude scale", "Explorer Ridge and Sovanco transform: fewer than 100 labelled events", "an effect of plate age: age, sediment and boundary type change together"]),
      ("Known answers are recovered", ["the 2015 Axial eruption day is typed as a swarm (601 of 645 events)", "the 2014 M 6.8 Gorda plate earthquake is typed as a mainshock with aftershocks in all four label sets"])]))
A(fig("F4_swarm_share", "Figure 5", "Share of earthquakes in swarms, by boundary type", ["Points: share with 95 % intervals. Large blue circles are the main result.", "Other symbols: the same labels with our local magnitudes, and with two NonLinLoc catalogs that use different velocity models.", "Orange bars: the share left after the event times are shuffled. A segment at or below its bar shows no more swarms than its event rate produces.", "Asterisk: the share depends on the magnitude scale, or is not supported."], 1060))
A(fig("F5_time", "Figure 6", "Labelled earthquakes through time along five boundaries", ["Each dot is one labelled earthquake, coloured by its cluster type.", "Blank periods offshore are months when too few stations recorded; they are left out of every share.", "Mendocino transform: the repeated line near 90 km is one cluster of 25 events over 868 days at one place, not a swarm. The cluster near 10 km is a sequence of 100 events from April 2015 (largest M 5.1).", "Gorda slab: the purple line is one 5 km spot near Fortuna that stayed active for a year (411 events). It is counted on its own, not as a swarm."], 900))

A('<h3 id="s32">Magnitude distributions</h3>')
A(ul(["The b-value says how fast earthquake numbers fall with magnitude. A high value means few large earthquakes for many small ones.",
      (f"High on the hot boundaries {H}", ["Gorda Ridge 1.62 [1.54, 1.70]", "Blanco 1.50 [1.48, 1.53]", "Juan de Fuca Ridge without Axial 1.29 [1.21, 1.39]"]),
      ("Near 1", ["Axial 1.07 [1.04, 1.09]", "Mendocino transform 1.04 [0.98, 1.10]", "triple junction 1.02 [0.99, 1.05]", "Gorda slab 1.10 [1.07, 1.14]"]),
      ("Low on the northern margin", [f"Juan de Fuca slab 0.66 [0.60, 0.73]; 0.79 [0.71, 0.89] with our local magnitudes. {H} for the sign, {S} for the size", f"plate interface zone 0.67 [0.63, 0.72]; 0.84 [0.78, 0.91] with ours. Counting only M 1.5 and above it is 0.87 and 0.96, close to the triple junction. {S}"]),
      (f"The two transforms differ {H}", ["1.50 against 1.04; with our local magnitudes 1.34 [1.31, 1.37] against 1.07 [1.00, 1.14]", "counting only M 2 and above on both: 1.75 against 1.05, and 1.20 against 0.96 with our magnitudes", "our magnitudes follow moment magnitude in the same way on both faults, so a stretched scale does not explain it"]),
      (f"High b-values and many swarms go together at Blanco and the Gorda Ridge {S}", ["Axial does not follow: 24 % of its earthquakes are in swarms, with a b-value of 1.0 to 1.1", "the swarm labels use magnitudes too, so the two results are not fully independent"]),
      (f"Swarms against mainshock sequences {S}", ["Blanco: 1.72 [1.58, 1.88] in swarms, 1.40 [1.17, 1.66] in sequences", "Axial: 0.83 [0.78, 0.88] and 0.71 [0.65, 0.80]", "same order in both places and with both magnitudes; the intervals overlap"]),
      ("Not claimed", ["a change along Blanco: the four strands have 1.59 to 1.71", "Gorda plate, Explorer plate, Sovanco transform and forearc: the value depends on the magnitude scale", "the dark blue patch off central Oregon in Figure 7a: 188 small events right under the cabled stations of Hydrate Ridge"]),
      "Published work links high b-values to low stress and low b-values to high stress (Schorlemmer et al. 2005; Scholz 2015). We do not test that here."]))
A(fig("B1_bvalue", "Figure 7", "Magnitude distributions and b-values", ["a: b-value around each point, from the nearest 300 earthquakes within 40 km. Shown only where the 95 % interval is narrower than 0.5. Yellow lines: boundaries from the earthquakes.", "b: b-value by boundary with 95 % intervals, for the two magnitude scales. Values come from the differences between successive magnitudes, which changes of the station network affect little (van der Elst 2021).", "c, d: number of earthquakes of each magnitude or larger. The flat left side is where small events are missed (Figure S6)."], 960))

A('<h2 id="s4">4. Along strike, and one swarm in detail</h2>')
A(ul([(f"Blanco, from east to west (rule 1) {S}", ["Blanco Ridge and Gorda Depression, 0-180 km: 8 % [1, 16]", "Cascadia Depression, 180-195 km: 46 % [26, 60]", "western strands, 195-352 km: 24 % [11, 38], or 16 % without the October 2012 swarm", "the eastern part is lowest in 3 of 3 catalogs", "this was found after looking at the data", "Kuna et al. 2019 report small mantle swarms under the Blanco Ridge; our labels do not recover them"]),
      "Gorda Ridge: swarms in the south (37 %) and the north (27 %); the intervals overlap, so no difference is shown.",
      "Mendocino transform: 2 % within 15 km of the fault; 3 % in the west and none in the east.",
      (f"October 2012 Blanco swarm {S}", ["the same 206 events in three location sets", "grew 3.3 km in about 7 hours, then stalled", "map view only; fluid, slow slip and a dike all remain possible"])]))
A(fig("F6_swarm_2012", "Figure 8", "The October 2012 swarm on Blanco, located three ways", ["Top: epicentres in the first 24 hours, coloured by time; the star is the start point.", "Bottom: distance from the start point. Diamonds: distance that holds 90 % of the events in each time step.", "The three location sets share their detections and most picks, so they are not fully independent.", "The growth shows on the 206 well-linked events; it does not show when all events of the swarm are used."], 1060))

A('<h2 id="s5">5. The subduction margin</h2>')
A('<h3 id="s51">5.1 A cluster at the landward end of the Alvin Canyon fault</h3>')
A(ul([("Where", ["The Alvin Canyon fault is a left-lateral fault that crosses the margin off central Oregon, striking 112° (Goldfinger et al. 1992, 1997; U.S. Geological Survey).", "Its mapped trace ends on the shelf. A cluster lies 11 km farther landward, close to the line of the fault.", "144 earthquakes within 12 km of it from 2010 to 2016, the largest M 3.4.", "The M 4.9 earthquake of July 2004 is 3 km from it, about the location error."]),
      (f"When {H}", ["12 March to 12 May 2012: 19 events, with M 3.0, 2.9 and 3.4 in the first eight days", "25 June to 29 August 2015: 24 events, with M 2.3 and 2.4 within 17 hours at the start", "both episodes appear in ComCat, Morton et al. 2018 and Niksejel &amp; Zhang 2026", "the two June 2015 earthquakes were studied by Tréhu et al. 2018"]),
      (f"Swarm or aftershocks {S}", ["both episodes are swarms by rule 1: no dominant event, and a quarter of the events come before the largest", "neither is a swarm by rule 2: the chains of linked events are short"]),
      (f"Shape, from waveform relocation {H}", ["33 events from both episodes form one patch, 1.2 km long and 0.5 km wide", "it trends 15° [-34, 55]; the fault strikes 112°, outside the interval", "the two episodes broke the same patch, as far as the data can tell"]),
      ("On the fault itself", ["eight earthquakes on 25 January 2013, the largest M 3.1, fall on the mapped trace, 4.5 km before its end", "the location error is about 3 km, so this is a position near the fault, not proof that it slipped"]),
      ("A second cluster, one fault to the north", ["29 km to the north, east of the end of the Daisy Bank fault", "97 earthquakes, the largest M 2.7; it was also active in 2012 and 2015", "its trend, 160° [103, 181], does not separate it from the strike of that fault"]),
      ("Published explanations, still open", ["a subducted seamount pushing on the upper plate (Tréhu et al. 2012; Morton et al. 2018; Nolan et al. 2026)", "motion on the Alvin Canyon fault, which may also cut the lower plate (Goldfinger et al. 1992; Carbotte et al. 2024)"]),
      ("Published mechanisms disagree", ["thrusts in 2004, March 2012 and April 2017 (Tréhu et al. 2008, 2018)", "ComCat lists one thrust and one strike-slip solution for each of the two 2004 earthquakes", "Morton et al. 2023 list strike-slip on 117° for one small event of June 2015, and other types for its neighbours"]),
      (f"Events removed from this area {H}", ["72 events of 3 to 6 July 2012, M 1.1 to 1.7, were airgun shots of R/V Marcus G. Langseth (cruise MGL1211)", "before that they looked like the strongest swarm on this shelf", "they had been placed in the forearc (62), the interface zone (6) and the slab (4)", "shots came every 62 to 65 seconds; on records they show a sharp P wave and no clear S wave (Figure S5)", "list by day in Table S3, positions in Figure S4"]),
      (f"First motions, 12 earthquakes (Figure 10) {S}", ["155 first motions at 37 stations, read twice by eye without knowing the station or the event", "fault-end cluster: down at almost every station to the east, on land, and at most seafloor stations to the west; up mainly to the south-southeast", "this means compression close to east-west",
        "slip on a vertical fault striking 112° misfits 41 % of them; strike-slip would need a strike of 134° [132, 140]", "a thrust misfits 12 %, strike-slip within 20° of the fault 13 %: first motions alone do not separate the two",
        "on the mapped trace, 25 January 2013: up at most land stations; 8 of 10 stations shared with the fault-end cluster have the opposite sign", "a vertical fault near that strike would need left-lateral slip at the fault end and right-lateral slip on the trace; thrusts need only a change of dip, about 45° to 27°",
        "northern cluster, one earthquake: all 16 first motions fit a thrust"]),
      (f"S/P amplitude ratios, same earthquakes (Figure 11) {S}", ["why: a thrust and a strike-slip fault send out different amounts of S and P waves to the same station", "at 12 of 13 shared stations the ratio is larger for the fault-end cluster than for the group on the mapped trace, about twice as large on median", "against what each station usually records, the fault end is high, by a factor of 2.0 [1.3, 2.5] at 8 stations; the group on the trace is normal, 0.9 [0.6, 1.3] at only 4 stations", "first motions and ratios together fit two thrusts better than slip on the mapped fault for both groups", "that rests on the overall level of the ratios: if the level is left free, the two types are not separated", "for the fault-end cluster alone they are not separated either way", "event size does not explain the level: the ratio hardly changes with magnitude"]),
      (f"Long-period waveforms (Figure 12): {X}", ["test on three earthquakes with published thrusts (July 2004, August 2004, April 2017): thrusts come back within 8 to 24° of the published ones, in one of three crust models", "in the published crust model itself the 2017 earthquake does not come back. By the rule we set beforehand the method is then not accepted, so what follows is exploratory", "largest earthquake of the cluster, 20 March 2012, M 3.4 here and 3.7 in ComCat: a thrust fits 0.33 of the signal and fault slip 0.22; the difference [-0.02, 0.15] includes zero", "in the published crust model the two fit that earthquake equally well, 0.19 and 0.20", "four smaller earthquakes are fitted poorly (0.16 to 0.29); two of them lean towards fault slip, one with 7 stations", "a fifth, of January 2013, has only 4 usable stations and is left out"]),
      ("What our result adds", ["the cluster is not a simple landward continuation of the strike-slip fault: wrong trend and wrong first motions", "a small patch that becomes active again after three years", "thrust slip near the plate boundary is the simplest reading: first motions, S/P ratios and the published thrusts next to it agree with it; none of them decides alone, and the waveforms do not add to it", "it agrees with a subducted seamount but does not prove one", "depths are not resolved, so the plate that slipped is not known", "the position at the fault end was noticed first and then studied; it is an observation, not a test"])]))
A(fig("A1_alvin", "Figure 9", "Earthquakes at the landward end of the Alvin Canyon fault", ["a: black dots are earthquakes; grey dots lie near the Hydrate Ridge cabled stations and are not discussed. Circles: relocated clusters. Stars: the two largest earthquakes since 1970 on this shelf, from ComCat.",
   "b, c: relocated events, sized by magnitude, with their uncertainty. Each year is centred on its own median, because the two years are shifted by the same amount in both clusters (0.7 km east, 0.5 km north). That points to the change of stations between years.", "d: crosses are the airgun shots taken out (Figure S4).", "e: number of seafloor stations in our archive. Quiet times before late 2011 and in mid-2013 and mid-2014 may only mean fewer stations."], 900))
A(fig("FM1_first_motions", "Figure 10", "First motions of the Alvin Canyon earthquakes", ["a, b: first motion at each station, all events of the group together. Star: the group. Shading: the sign expected if a vertical, left-lateral fault slipped on the mapped strike, 112°.", "c: vertical records of two earthquakes of similar size at the same five stations, starting 0.5 s before the pick; large swings are clipped.", "d, e: the same first motions on the lower half of the focal sphere, for a source at 12 km depth. Solid: published thrusts. Dashed: vertical planes on the fault strike.", "In d, many stations lie close to a plane of the thrust. The fit of the thrust therefore depends on depth, which is not resolved."], 900))
A(fig("SP1_sp_ratios", "Figure 11", "First motions and S/P ratios of the Alvin Canyon earthquakes", ["a, b: records of two earthquakes of similar size at the same four stations, vertical and two horizontals, 2-8 Hz. Blue: P window. Orange: S window. S/P is the largest amplitude in the S window over the largest in the P window.", "No first motion is given where it could not be read.", "c: median ratio of each group at the 13 stations that recorded both. Green: median over at least 10 other offshore earthquakes.", "d: difference in misfit between slip on the mapped fault and a thrust, first motions and ratios together. To the right of zero the thrust fits better. Offset left free: only the pattern between stations counts, not the overall level."], 900))
A(fig("W1_waveforms", "Figure 12", "Long-period waveforms of the largest earthquakes near Alvin Canyon", ["a: earthquake of 20 March 2012 at 9 of the 27 stations, with distance and direction. Each station may shift by up to 4 s.", "b: fit against the depth tried, in the crust model that fits best (thick lower crust). There the thrust fits better at every depth; in the published crust model the two are equal. The depth itself is not a result.", "c: best mechanism, and the difference in fit between a thrust and slip on the mapped fault. Green: earthquakes with a published thrust, used as a test. Black: the target. Grey: smaller earthquakes."], 960))
A('<h3 id="s52">5.2 Triple junction and southern forearc</h3>')
A(ul(["13 of 17 forearc traces sit around Cape Mendocino. One follows the aftershock zone of the January 2010 M 6.5 earthquake.", f"Narrow bands of events here can be location streaks. They are not read as faults. {N}", "The Oregon and Washington shelf has too few events to form a trace. How small an event could be detected there is not computed."]))
A(fig("F7_triple_junction", "Figure 13", "Triple junction and southern forearc", ["Thick lines: earthquake lines and their class. Dots: clustered earthquakes by type.", "Green lines match no mapped fault in our databases. None is shown to be a new fault."], 960))

A('<h2 id="s6">6. Velocity structure</h2>')
A(ul(["Vp/Vs shows no contrast across or along the five oceanic units tested. Every value is below 0.02 and within two standard deviations (Figure S2).", "Vp/Vs changes are seen on land only: across and along the Cascade arc, and weakly along Puget Sound.",
      ("Near the surface, from the station corrections of the relocation (Figure S7)", [f"on land S waves arrive late on basins and early on hard rock: Willapa Bay +0.9 s, Seattle and Tacoma basins +0.5 s, Willamette Valley +0.5 s, Klamath Mountains -0.3 s {H}", "this is a delay, not a velocity: a velocity also needs the thickness of the soft layer", f"on the seafloor the same site differs by 0.3 s between years on median, against 0.07 s for neighbouring land stations, so single seafloor stations are not read {N}", "corrections of P or S alone are not read, because a shift common to both trades off with the origin time"]),
      ("Velocity models tried, and their earthquake depths (Figure S8, Table S4)", ["five regional tiles and one model of the whole margin, inverted with tomoDD and merged; the northern ridge tile is not resolved and was left out", "the starting model, three versions of the merged tiles and one version with ocean columns were each used to relocate the catalog with NonLinLoc, then compared with published depths at Nootka (Hutchinson et al. 2023) and Blanco (Lange et al. 2026), and with offshore moment tensors",
        f"no model is best everywhere {H}", "best at Blanco: the last set of tiles (v0.4.2), 1.1 km too deep on median", "best at Nootka: the model with an ocean crust, mantle and sediment added (v0.5.2), still 14.6 km too deep; the tiles alone are 33.4 km too deep", "offshore moment tensors: every 3-D model is 13 to 19 km too deep; the starting model without tomography is the least deep (13.4 km)", "a 1-D model of the regional network does better on 110 moment tensors (median error 7.3 km against 13.9 km with the tiles), but it fits the picks worse and fails our test on land",
        f"none of them does better than the catalog used here (0.5, -0.1 and 5.9 km), so its positions are kept; offshore depth is not interpreted {H}"]),
      ("Marine sediment and S delays (Figure S9, Table S5)", [f"thickness read from seismic reflection records follows the S delay measured under seafloor stations: rank correlation 0.74 [0.53, 0.87], 42 sites {H}",
        "published reflection lines, airgun refraction under seafloor stations and drill holes give 363 more values (Table S5). Medians: 0.2 km on the ridge flanks, 0.7 km on the abyssal plain, 2.5 km at the trench.",
        f"the regional grid (Wong &amp; Grim 2015) has the same pattern as these surveys (rank correlation 0.94, 160 points) but is too thin: 23 % [18, 28] on median, and 36 % where sediment exceeds 2 km {H}", "a likely reason is the sediment velocity: the grid report prints 1.4 km/s, the refraction model of Horning et al. 2016 has 1.7 km/s at the seafloor and more below",
        "delay per km of sediment, with the grid corrected for this: 0.7 s [0.5, 0.9]; at the 56 sites of Zhu et al. 2020: 0.5 s [0.5, 0.6]. The rate is higher where sediment is thin.",
        f"only 19 stations with a correction lie within 10 km of a survey point, too few for a direct comparison (-0.14 [-0.69, 0.43]) {N}", "the tiles hold almost no marine sediment: their S minus P time over the first 5 km is 0.85 s on median, and does not follow the measured delays (0.10 [-0.17, 0.35], 64 sites)",
        "with published sediment velocities added (v0.5.3) the model follows them: 0.55 [0.36, 0.70], slope 0.9 [0.5, 1.2]. This model was never used to relocate.", f"the station corrections follow the sediment model on the shelf and slope: 0.57 [0.22, 0.82], slope 1.1 [0.5, 1.8], 32 sites {S}", f"in deep water they do not: -0.10 [-0.26, 0.06], 131 sites {N}", "candidate reasons, not tested: a delay shared by a whole array is taken up by the event positions; some S picks are converted waves", "sediment alone does not repair the depths: the model with ocean sediment is better at Nootka and worse at Blanco"]),
      (f"Wave speed near the boundary, against farther away at the same depth {S}", ["Mendocino transform: Vp and Vs both lower by 0.13 km/s (3.3 and 4.2 standard deviations)", "Gorda Ridge: Vp lower by 0.21 km/s (4.2 standard deviations); Vs not resolved", "Blanco: no difference"]),
      ("Limits", ["resolution is 40 km at best", "S waves do not resolve the Gorda Ridge, Axial, Endeavour or Explorer", "this model (v0.4.2) and its 100 ensemble members used a ray-tracing step of 10 km, which is too coarse", "the tiles were rebuilt with a 1 km step (v0.4.4). That model failed the comparison with published velocity profiles at the same four places as v0.4.2. The ensemble was not rerun."])]))

A('<h2 id="disc">Discussion</h2>')
A(ul(["PB2002 is 4 to 16 km from the earthquakes on parts of every boundary we could measure: Mendocino, Gorda Ridge, Blanco, Juan de Fuca Ridge, the south end of Endeavour and eastern Sovanco. Studies that assign offshore events to faults should use the updated lines.",
      "The way earthquakes are released changes from one boundary to the next, and between two transforms of one plate system.",
      "The magnitude distributions change in the same places: Blanco and the Gorda Ridge have few large earthquakes for their many small ones, the Mendocino transform and the margin have more.",
      ("Candidate reasons, none tested here", ["heat and fluids at young, broken-up boundaries", "step-overs: Blanco has three, and the Mendocino transform is drawn as one line", "creep: repeating earthquakes suggest creep at about 65 % of the plate rate on the eastern Mendocino transform (Materna et al. 2018), where we find few swarms, so creep alone is not enough"]),
      "At Blanco, the Cascadia Depression step-over has the highest share and many separate swarms. The western step-over peak rests on one swarm.",
      ("Swarm-like activity is not limited to the hot boundaries", ["the patch beyond the Alvin Canyon fault sits on the cold margin, and was active twice in seven years", "it holds 43 labelled events, against 1,875 in swarms at Blanco and 239 at the Gorda Ridge, so it does not change the contrast between segments"]),
      ("What the moving array allows", ["segments were recorded in different years, so each share describes its own recording period", "shares are compared, not event rates"])]))

A('<h2 id="meth">Methods</h2>')
A(ul([("Data and picks", ["continuous records from seafloor and land stations, 2010-2016", "P and S picks from an ensemble of five neural-network models (Yuan et al. 2023; Mousavi et al. 2020; Woollam et al. 2022)", "this catalog uses 2,502,107 picks at 696 stations, 333 on the seafloor"]),
      ("Catalog", ["association with a graph neural network, GENIE (McBrearty &amp; Beroza 2023)", "relocation with GraphDD (McBrearty &amp; Beroza 2025)", "21 origin times corrected by one day after checking the picks; 3,572 events flagged as not earthquakes, 72 of them airgun shots", "depth reference, velocity model and magnitude scale: to be documented before release"]),
      ("Matching between catalogs", ["one-to-one matching that maximizes a score in time and distance", "the same rule for every catalog in Table 1"]),
      ("Boundary positions", ["best-located 80 % of the events", "peak of earthquake density across the fault, every 5 km along it", "offset: median distance from PB2002; intervals from 300 resamples of whole days", "Blanco step-overs: placed between the fitted strands and drawn perpendicular to them; the Cascadia Depression step measures 11.2 km [10.5, 12.5] when the two eastern strands are treated as one line and 12.3 km as drawn"]),
      ("Northern boundaries", ["same method and settings, rules written before the first position was computed", "Juan de Fuca Ridge, Endeavour and Sovanco also measured from the mapped seafloor axis", "at Sovanco our epicentres agree with the Canadian catalog within 2 km across strike (207 common events)", "land-based epicentres in that region were found to lie tens of km off (Braunmiller &amp; Nábělek 2002), so the Sovanco offset may carry a shared error", "around Nootka our epicentres are 6 km from those of a local seafloor array, on median (Hutchinson et al. 2023; 405 common events)"]),
      ("Airgun shots", ["found because the July 2012 events near Alvin Canyon moved at ship speed, with nearly equal magnitudes, about one minute apart or a whole number of minutes", "confirmed with the one-minute track of R/V Marcus G. Langseth (cruise MGL1211): 68 events within 20 km of the ship, against 2 expected by chance", "a search of the whole catalog for moving sources found no other case; single shots or short bursts could remain"]),
      ("First motions at Alvin Canyon", ["the 12 largest earthquakes with P picks on 25 stations or more; vertical records, causal filters, signal at least 5 times the noise", "each record read twice in random order, with random sign changes: 163 of 164 pairs of readings agree", "station signs checked with three deep, distant earthquakes after removing the instrument response; B024, B031 and MPO are reversed; HBO and RER are left out; M08A and J25A are not checked", "takeoff angles from the Oregon margin model and two variants, source depths of 5 to 20 km", "each hypothesis may turn by up to 20°; intervals from resampled stations"]),
      ("S/P ratios", ["2-8 Hz, causal filter, three components; P at least 3 times the noise and S at least 2 times the level before it: 147 ratios from 12 earthquakes", "predicted from the same crust models and depths as the first motions, Vp/Vs of 1.75", "score: share of wrong first motions plus the mean ratio misfit; 95 % intervals from 1,000 resamples of stations", "usual ratio of a station: median over at least 10 other offshore earthquakes 60 to 250 km away"]),
      ("Long-period waveforms", ["open broadband land stations within 250 km (12-20 s), or 400 km and 15-40 s for the two 2004 earthquakes", "our own wave solver for a layered crust, checked against the exact solution for a uniform medium", "all double couples on a 5° grid, 11 depths, 3 crust models (Tréhu et al. 2018 and two variants)", "intervals from 500 resamples of stations"]),
      ("b-values", ["b-positive: from increases of at least 0.2 between successive magnitudes (van der Elst 2021); check with the maximum-likelihood value above the magnitude of completeness", "95 % intervals from 1,000 resamples; at least 50 increases", "rules written before the first value was computed"]),
      ("Station corrections", ["P and S corrections of the double-difference relocation at 703 stations", "only S minus P is read; stations with at least 50 P and 50 S picks"]),
      ("Alvin Canyon cluster", ["same cluster rules, all magnitudes; the result is the same above M 1.5", "waveform cross-correlation at 3 to 15 Hz, coefficient of at least 0.7, pairs within 8 km", "relocation with GrowClust3D, at least five links per merge, 1-D model of the Oregon margin (Tréhu et al. 2018); 121 of 324 events linked", "no burst has 20 relocated events, so growth with time is not tested"]),
      ("Segments", ["fixed distance rules to the ridge and transform traces, the triple junction (40 km) and the trench", "Mendocino transform: events within 15 km of that fault's own trace. An earlier version also took in 109 events on the Gorda Ridge, near a short offset of the ridge; they are now in the Gorda Ridge segment."]),
      ("Clusters and swarms", ["nearest-neighbour distance in time, space and magnitude (Zaliapin &amp; Ben-Zion 2013, 2016), one threshold per segment", "links longer than 10 km, or than the rupture length of the parent event if that is longer, are cut (Wells &amp; Coppersmith 1994)", "clusters of 2 to 4 events are not typed", "window January 2012 to August 2015; Axial November 2014 to December 2016"]),
      ("Completeness", ["estimated for each segment and station period from the magnitude distribution (maximum curvature plus 0.2; Wiemer &amp; Wyss 2000)", "maps by year in Figure S6", "only events above it are labelled", "days with fewer than half the usual stations, and the 10 days after them, are left out"]),
      ("Intervals and reference", ["95 % intervals from 1,000 resamples of whole clusters", "20 shuffles of event times within station periods give the level expected from the event rate alone", "the labels were set after seeing first results, so shares are descriptive; no significance test is made"]),
      ("Sensitivity to recording gaps", ["redefining the Mendocino segment changes which days count as gaps. One added gap day, 10 March 2014, is the day of the M 6.8 Gorda plate earthquake.", "with the new gaps the Mendocino share is 2.3 % [0, 6.5]; with the earlier gaps it is 3.5 % [0, 8.4]"])]))

A('<h2 id="supp">Supplement</h2>')
A(TABS1)
A(TABS2)
A(fig("S1_along_strike", "Figure S1", "Position and swarm share along the Gorda Ridge and the Mendocino transform", ["Top: distance of the earthquake line from PB2002 every 5 km. Isolated high points are bins where another group of events is denser than the boundary.", "Bottom: swarm share in 10 km bins. Crosses: fewer than 20 events."], 1000))
A(fig("S2_vpvs", "Figure S2", "Vp/Vs contrasts at each boundary", ["Bars are two standard deviations. A bar that crosses zero shows no contrast."], 1000))
A(fig("S3_mendocino_catalogs", "Figure S3", "Offset of the Mendocino transform from PB2002 in seven catalogs", ["All seven place the earthquakes north of PB2002. The size depends on the catalog."], 1000))
A(fig("S4_airgun", "Figure S4", "Airgun shots in the catalog, and what they say about the epicentres", ["a: track of the survey ship and the 68 events that match it. Thin lines join each event to the ship's position at that time. Open circles: four events one minute apart, probably shots too.", "b: distance from epicentre to ship. The shots are small, mostly recorded by 5 to 8 stations with few S waves, so better recorded earthquakes should be no worse."], 900))
A(TABS3)
A(fig("S5_airgun_records", "Figure S5", "Records of the removed events", ["a: vertical records, 2-12 Hz, at three coastal stations. Orange: origin times of the 5 removed events in this window. The stations recorded 13 shots, so most shots were never in the catalog.", "b, c: four removed events and two earthquakes of the Alvin Canyon cluster at the same station, each with its vertical (top) and one horizontal (bottom).", "The earthquakes have a strong S wave 8 to 9 seconds after the P wave. The shots do not."], 900))
A(fig("S6_mc_maps", "Figure S6", "Magnitude of completeness by year", ["Cells of 0.5° by 0.7° with at least 50 earthquakes in that year. Blank cells have fewer.", "Most offshore cells appear in 2012, with the seafloor array, and are nearly gone in 2016.", "Along the ridges and Blanco the values are mostly 2 to 3. They are lower under the cabled stations of Axial and Hydrate Ridge, and near the coast of northern California.", "Yellow lines: boundaries from the earthquakes."], 1060))
A(fig("S7_station_corrections", "Figure S7", "Station corrections of the relocation", ["a: S correction minus P correction. Orange: S waves late for the velocity model. Purple: early.", "b: median on land by geology, with 95 % intervals and number of stations.", "c: the same seafloor site in two years, and pairs of land stations within 1 km of each other. Land pairs agree to 0.07 s on median, seafloor sites to 0.26 s."], 960))
A(fig("S8_tiles_depth", "Figure S8", "Tiles of the velocity model, and earthquake depths by model", ["a: the five tiles. Stars: the two places with published depths from local seafloor arrays.", "b, c, d: median depth minus published depth. Blue: catalog used here. Orange: starting model and tiles. Green: tiles with an ocean crust, mantle and sediment added.", "The steps also differ in picks and settings, not only in the model. Moment tensors: 91 to 114 events per run."], 960))
A(TABS4)
A(fig("S9_sediment", "Figure S9", "Marine sediment against S delays", ["a: sediment thickness from seismic reflection records (Wong &amp; Grim 2015). White circles: seafloor stations with a measured S delay (Rychert et al. 2018). Diamonds, same colors: thickness from published lines and drill holes (Table S5); on the slope and shelf it includes the wedge. Thin black lines: profiles published in travel time only (Nedimović et al. 2008).", "b: the measured delay grows with the thickness, along the same curve for the stations in a (blue) and for the sites of Zhu et al. 2020 (purple).", "c: the same delays against two of our models. Dashed: slope of 1. The tiles (orange) have nearly the same value everywhere.", "d: station corrections of the catalog against the model with sediment. Dashed: slope of 1, set on the shelf and slope sites."], 980))
A(TABS5)
A('<h3 id="tried">Everything we tried, failures included</h3>')
sys.path.insert(0, "/wd1/mdenolle_data/paper_plan/traceability_1219/code"); import page_tables as PT
A(ul(["Each row gives the code version, the decision and the row of the technical report, where run folders, AI log entries and numbers are listed.", "Tests with no pull request are marked \"none\". No GitHub issue was opened for a relocation, depth or velocity test; the two issues of the repository are about magnitudes (<a href='https://github.com/Denolle-Lab/cascadia_obs_ensemble/issues/10'>#10</a>, open) and amplitudes (<a href='https://github.com/Denolle-Lab/cascadia_obs_ensemble/issues/19'>#19</a>, closed)."]))
A(PT.s6())
A(PT.s7())

A('<h2 id="open">Still open</h2>')
A(ul(["Catalog documentation, to be written with McBrearty: velocity model, depth reference, magnitude scale, and why 64 large events are missing.", "Release date of the catalog.", "Comments most useful now: is the swarm contrast convincing, which explanation should be tested first, and what is missing from the figures?"]))
A('<h2 id="refs">References</h2>')
import unicodedata
A("<ul class='refs'>" + "".join(f'<li>{a}. <a href="https://doi.org/{d.replace("&lt;", "%3C").replace("&gt;", "%3E")}">doi:{d}</a></li>' for a, d in sorted(REFS, key=lambda z: unicodedata.normalize("NFD", z[0]).encode("ascii", "ignore").lower())) + "</ul>")

CSS = """:root{color-scheme:light}body{font-family:Georgia,'Times New Roman',serif;font-size:21px;line-height:1.5;color:#1a1a1a;background:#fff;max-width:1100px;margin:auto;padding:1em 1.2em 4em}
h1{font-size:1.9em;line-height:1.2;margin:.6em 0 .2em}h2{font-size:1.5em;margin:2em 0 .4em;border-bottom:2px solid #ccc;padding-bottom:.15em}h3{font-size:1.2em;margin:1.4em 0 .4em}
li{margin:.28em 0}ul{padding-left:1.25em}.sub{color:#555;margin:.2em 0 1em}nav{font-family:Helvetica,Arial,sans-serif;font-size:18px;line-height:1.9;margin:1em 0}nav a{display:inline-block;margin-right:1.1em;white-space:nowrap}a{color:#0b5394}
.box{font-family:Helvetica,Arial,sans-serif;font-size:19px;border:1px solid #888;background:#f5f5f5;padding:.6em .9em}.warn{border:2px solid #b3541e;background:#fff4ec}
figure{margin:2.2em 0;text-align:center}figure img{height:auto;display:block;margin:auto}figcaption{text-align:left;margin-top:.6em;border-left:4px solid #ccc;padding-left:.9em}
.tw{overflow-x:auto;margin:1.4em 0}table{border-collapse:collapse;font-family:Helvetica,Arial,sans-serif;font-size:18px;line-height:1.35;width:100%}caption{text-align:left;padding-bottom:.5em;font-size:20px}th,td{border:1px solid #bbb;padding:6px 8px;text-align:left;vertical-align:top}th{background:#eee}.r{text-align:right;white-space:nowrap}
.s{font-family:Helvetica,Arial,sans-serif;font-size:.8em;font-weight:bold;padding:.08em .5em;border-radius:.5em;white-space:nowrap}.h{background:#d7ecd9;color:#0b4a1b}.g{background:#fdebc8;color:#6b4300}.n{background:#e6e6e6;color:#333}.tr{font-size:16px}.tr td,.tr th{padding:5px 6px}.tr code{font-size:14px}.tr td:nth-child(n+3) a{white-space:nowrap}.tr td:nth-child(5) a[href*='doi.org']{white-space:normal;overflow-wrap:anywhere}.grp{background:#dfe7ef;font-size:17px}.refs{font-size:.88em}.refs li{overflow-wrap:anywhere}
@media(max-width:700px){body{font-size:19px;padding:.7em}}"""
doc = ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>Juan de Fuca plate system: paper draft</title><style>' + CSS + "</style></head><body>" + "\n".join(B) + "</body></html>")
open(D + "page/index.html", "w").write(doc)
print("bytes", len(doc))
