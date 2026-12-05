"""Hub curation spec (decision D-B124): a name, status, date and group for every report; for science reports the
"What we learned" findings, each tied to a verbatim quote of the report (checked by make_hub.py), the key figures, and
the engineering sections collapsed below.

Quotes come from the read-only inventory of each report (inventory/<page>.json, made by reading the published page)
or are written here; make_hub.py refuses to run if a quote is not an exact substring of the page text at BASE or if a
number of a finding is missing from its quote.

Status vocabulary (matches DECISIONS.md on tomo/tiles):
  current             the latest result on the registered catalog v6.1 (or the latest engineering product)
  on hold until v6.2  offshore depth claims on v6.1: v0.4.2 has no oceanic mantle offshore (D-B119 study 2, D-B121, D-B122)
  draft rules         D-B119 scoping studies that end in draft rules for the PI; not part of the D-B121 plan
  plan                plans
  engineering         catalog, magnitude, model building and acceptance checks
  superseded          replaced by a later version; kept so old links work
"""
from __future__ import annotations

import json
from pathlib import Path

BASE = "ff1681e8"          # gh-pages commit the curated pages are read from
INV = Path(__file__).resolve().parent / "inventory"


def _inv(page: str) -> dict:
    return json.loads((INV / (page.replace("/", "_") + ".json")).read_text())


def F(page: str, i: int, text: str) -> dict:
    """Finding i of the inventory of page, restated as text (numbers must be in the quote)."""
    return dict(finding=text, quote=_inv(page)["findings"][i]["quote"])


def Q(text: str, quote: str) -> dict:
    """A finding with a quote written here (checked against the page like the others)."""
    return dict(finding=text, quote=quote)


def ENG(page: str, drop=()) -> list:
    return [h for h in _inv(page)["engineering_sections"] if h not in drop]


def cap_of(page: str, img: int) -> str:
    for k in _inv(page)["key_figures"]:
        if k["img"] == img:
            return k.get("caption_quote") or k.get("alt") or ""
    return ""


GROUPS = [
    ("story", "Paper storyline: earthquakes cascade at cold boundaries and are driven at hot ones",
     'The plan (<a href="cascade_plan.html">paper plan</a>, D-B121) and the reports it builds on. Stage S0 (catalog '
     'v6.2) and the S1 test rules are running; S2-S7 wait for a PI go.'),
    ("science", "Science results",
     "Results on catalog v6.1 and plate boundaries v2. Offshore depth claims wait for catalog v6.2 (D-B121, D-B122)."),
    ("building", "Catalog and model building (engineering log)",
     "How the catalog, magnitudes and velocity model were built and checked. Catalog v6.1 is registered (D-B085); "
     "model v0.4.2 and its 100-member ensemble are the current model."),
    ("old", "Superseded",
     "Replaced by a later catalog, model or plan. Kept so old links work; each page says what replaced it."),
]

# rows of pages added by other sessions after BASE: which group they go in (D-B125 briefs)
FOREIGN_GROUP = {"cascade_rules.html": ("story", 2), "v62_acceptance.html": ("building", 1),
                 "seismo_agents.html": ("building", 90)}   # D-B120 agentify page (264a49ba), before the site rows

STATUS_LEGEND = [
    ("current", "latest result or product"),
    ("on hold until v6.2", "offshore depths on v6.1 are biased deep"),
    ("draft rules", "scoping, awaits the PI"),
    ("engineering", "how a product was built or checked"),
    ("superseded", "replaced; kept for old links"),
]

SITE_ROWS = [
    '<tr><td class="nm"><a href="../">Atlas</a><div class="file">/cascadia_obs_ensemble/</div></td><td>Catalogs in '
    '3D with model v0.4.2: Vp, Vs, Vp/Vs on a depth slice, vertical cuts, isocontours.</td><td class="st">'
    '<span class="hub-chip cur">current</span></td><td class="dt"></td></tr>',
    '<tr><td class="nm"><a href="../decisions/">Decision map</a><div class="file">decisions/</div></td><td>Every '
    'recorded decision since 22 November and what it changed.</td><td class="st"><span class="hub-chip cur">current'
    '</span></td><td class="dt"></td></tr>',
    '<tr><td class="nm"><a href="../review/">Review pages</a><div class="file">review/</div></td><td>v5.1 location '
    'problems and station clock candidates, for human review.</td><td class="st"><span class="hub-chip eng">'
    'engineering</span></td><td class="dt"></td></tr>',
]

B_CAP = ("b-value per plate-boundary segment on catalog v6.1 with plate boundaries v2: Aki-Utsu above the segment Mc "
         "(filled) and b-positive (open), 95 % bootstrap intervals; hot and cold groups of D-B115 shaded. Descriptive "
         "only (computed for the hub, D-B124).")
B_FIG = dict(file="hub_figs/b_per_segment_v61.png", alt="b-value per segment, Aki-Utsu and b-positive", caption=B_CAP)

R = {}

# ======================================================================== paper storyline
R["q1_slip_style.html"] = dict(
    order=10, name="Which boundaries release slip in swarms", status="current", date="2026-11-27", group="story",
    kind="science", catalog_model="catalog v6.1, boundaries v2, D-B114 covariates",
    question="What sets whether a plate boundary releases slip in swarms or in mainshock-aftershock sequences?",
    index_text="Swarms hold 18-29 % of earthquakes on the ridges, Blanco and Mount St Helens, 0.7-2.8 % on the Gorda "
               "plate, Mendocino fault zone, triple junction and Gorda slab; the split holds under every control. "
               "Plate age and heat flow do not explain it within boundary types (inconclusive); Vp/Vs not testable.",
    findings=[
        F("q1_slip_style.html", 0, "Swarms hold 18-29 % of earthquakes above Mc on the ridges, Blanco and Mount St "
          "Helens, but 0.7-2.8 % on the Gorda plate, Mendocino fault zone, triple junction and Gorda slab."),
        F("q1_slip_style.html", 1, "The split holds at a uniform Mc of 2.15 (hot median 23.5 %, cold 1.5 %), in 12 "
          "clustering variants, in catalog v6.0 (18 of 18 runs) and against a time-shuffle null."),
        F("q1_slip_style.html", 2, "On the cold boundaries one mainshock dominates each family far more often than "
          "random magnitudes would give (Gorda plate swarm share 0.7 % against 57 % in the null)."),
        F("q1_slip_style.html", 3, "Plate age does not explain the split: swarm share falls with age across 45 cells "
          "(rho -0.43), but the block interval is -0.78 to +0.29 and the trend is +0.03 within boundary types."),
        F("q1_slip_style.html", 4, "Heat flow shows no significant relation with swarm share (rho +0.30 over 29 "
          "cells, Holm 0.2372)."),
        F("q1_slip_style.html", 5, "The fluid test (in-situ Vp/Vs) could not be run: 7 swarm and 18 "
          "mainshock-aftershock families have a valid Vp/Vs, and the test needs 20 of each."),
    ],
    key_figures=[dict(img=1, caption="Swarm share, b and productivity per segment (plate boundaries v2) with 95 % "
                      "bootstrap intervals; black ticks: 95th percentile of time-shuffled catalogs.")],
    collapse=ENG("q1_slip_style.html"),
    wl_note='b per segment with both estimators (Aki-Utsu and b-positive) is on the page '
            '<a href="b_per_segment.html">b-value per segment</a>.',
)

R["plate_boundaries_v2/index.html"] = dict(
    order=12, name="Where the offshore plate boundaries are", status="current", date="2026-11-27", group="story",
    kind="science", catalog_model="catalog v6.1 tier A-B, GMRT bathymetry; adopted D-B117",
    question="Where do relocated seismicity and bathymetry put the active offshore plate boundaries, and how far "
             "from PB2002?",
    index_text="Adopted as plate boundaries v2 (D-B117). Mendocino transform 8.6 km north of PB2002, Blanco 6.0 km "
               "south with two step-overs (12.4 and 3.1 km), southern Gorda Ridge in the axial valley; the offsets "
               "are larger than any location bias. 727 tier A-C events change segment.",
    findings=[
        F("plate_boundaries_v2/index.html", 0, "The active Mendocino transform lies 8.6 km (95 %: 8.0-8.8) north of "
          "the PB2002 trace, at the base of the Mendocino Ridge."),
        F("plate_boundaries_v2/index.html", 1, "Blanco seismicity lies 6.0 km (95 %: 5.9-6.9) south of PB2002 on "
          "average and up to 15 km."),
        F("plate_boundaries_v2/index.html", 2, "Blanco is three straight segments with two step-overs to the north: "
          "12.4 km at the Cascadia Depression and 3.1 km near the Surveyor Depression."),
        F("plate_boundaries_v2/index.html", 3, "Southern Gorda Ridge seismicity sits in the axial valley, 15-17 km "
          "east of PB2002 south of 41.7 N."),
        F("plate_boundaries_v2/index.html", 4, "The offsets are not location bias: catalog versions move the Blanco "
          "and Mendocino axes by 2.5 km or less."),
        F("plate_boundaries_v2/index.html", 5, "With the adopted boundaries, 727 of 135,433 earthquakes change "
          "segment."),
    ],
    key_figures=[dict(img=1, caption="Adopted plate boundaries v2 (solid) against PB2002 (dashed); dotted: "
                      "alternatives the segment rule does not use.")],
    collapse=ENG("plate_boundaries_v2/index.html"),
    wl_note="Sections 1-9 document the D-B116 proposal; section 6 gives proposal numbers (2,345 events moved), "
            "the adopted boundaries move 727.",
)

R["scoping_ridge_styles.html"] = dict(
    order=13, name="Why offshore depths came out too deep", status="current", date="2026-11-30", group="story",
    kind="science", catalog_model="catalog v6.1, model v0.4.2, boundaries v2",
    status_note="Root cause adopted as the basis of catalog v6.2 (D-B122); the Axial-Endeavour style rules are a draft.",
    question="Why do Gorda Ridge axis events locate too deep, and which along-ridge style comparisons can the data "
             "support?",
    index_text="Root cause of the deep offshore depths: model v0.4.2 keeps its starting model offshore and has no "
               "oceanic Moho (Vp 7.10 km/s at 12 km). A 7.9 km/s mantle moves Gorda Ridge axis events to the "
               "published 1.4-4.3 km below the seafloor. Fix = catalog v6.2 (D-B122). Ridge style: Axial against "
               "Endeavour only on external catalogs (2016-2021); draft rules.",
    findings=[
        F("scoping_ridge_styles.html", 0, "Offshore, model v0.4.2 kept its starting values (within 0.2 km/s) and has "
          "no oceanic Moho: Vp is 7.10 km/s at 12 km."),
        F("scoping_ridge_styles.html", 1, "In 1-D tests a faster mantle moves Gorda Ridge axis events up to about "
          "1.4-4.3 km below the seafloor, the published range."),
        F("scoping_ridge_styles.html", 2, "With a 7.9 km/s mantle the depth-reliable Gorda plate events behind the "
          "depth-limit claim move up to a median of 7.9 km."),
        F("scoping_ridge_styles.html", 3, "At Axial, events located with more than two picks beyond 20 km sit at "
          "about 11 km, against 1.9 km for events located by the caldera array alone."),
        F("scoping_ridge_styles.html", 4, "The fix is an oceanic crust and mantle in the model (Moho about 6-7 km "
          "below the seafloor, Vp near 7.8-8.0 km/s), new grids and relocation: catalog v6.2."),
        F("scoping_ridge_styles.html", 5, "Only Axial and Endeavour have overlapping cabled-network catalogs (66 "
          "common months, 2016-07 to 2021-12), so a ridge-style comparison is feasible there."),
    ],
    key_figures=[dict(img=4, caption="Model v0.4.2 under Gorda equals its starting model and has no oceanic Moho; "
                      "best depth of the same picks in five 1-D models."),
                 dict(img=5, caption="Depth below the seafloor of ridge-axis events grows with the distance to the "
                      "nearest station; grey band: published ridge-axis depths.")],
    collapse=ENG("scoping_ridge_styles.html"),
)

# ======================================================================== science results
R["plate_boundaries_v61.html"] = dict(
    name="Seismicity style and fault-zone structure, segment by segment", status="current", date="2026-11-27",
    group="science", kind="science", catalog_model="catalog v6.1, model v0.4.2 + ensemble, boundaries v2",
    status_note="Depth columns wait for v6.2.",
    question="How do the plate-boundary segments differ in seismicity style, and which of them does model v0.4.2 "
             "resolve for fault-zone structure?",
    index_text="Segment table (swarm share, b, family mix, depth) on boundaries v2. The model resolves "
               "plate-boundary-zone structure on a 40 km scale, not a fault damage zone; 28 velocity contrasts "
               "survive the 20-member null truth, none of Vp/Vs on an oceanic boundary. b per segment now shown "
               "instead of Mc per segment.",
    findings=[
        F("plate_boundaries_v61.html", 3, "Swarm share is 25 % at Blanco and 20 % on the Gorda Ridge, against 2.8 % "
          "or less at the Mendocino fault zone and the Gorda plate."),
        F("plate_boundaries_v61.html", 4, "b-values range from 0.74 in the Juan de Fuca slab and 0.80 at Axial to "
          "1.45 in the Puget crust."),
        F("plate_boundaries_v61.html", 0, "Near the segments the velocity model shows the plate-boundary zone on a "
          "40 km scale, not a fault damage zone."),
        F("plate_boundaries_v61.html", 1, "After the 20-member null-truth control, 28 of the 29 surviving velocity "
          "contrasts are claimed; the largest follow the onshore-offshore transition."),
        F("plate_boundaries_v61.html", 2, "No Vp/Vs contrast survives on an oceanic boundary; the few survivors are "
          "onshore (Puget, Cascade arc)."),
    ],
    key_figures=[B_FIG, dict(img=7, caption="Model v0.4.2 on resolved nodes across the Blanco and Mendocino "
                             "transforms, in 5 km bins of fault-normal distance.")],
    collapse=ENG("plate_boundaries_v61.html"),
    move_img=dict(img=6, summary="Methods: the fingerprint mock-up with Mc per segment (and b, family mix, depth); "
                  "moved here under D-B124, b per segment is shown above", before="bfig"),
    wl_note='The b figure was computed for the hub on the same catalog and boundaries; its Aki-Utsu values equal the '
            'b column of the table in section 4 (intervals differ in the second decimal: 1000 instead of 500 '
            'bootstrap draws). Details: <a href="b_per_segment.html">b-value per segment</a>.',
)

R["q2_depth_limit.html"] = dict(
    name="What limits earthquake depth offshore", status="on hold until v6.2", date="2026-11-27", group="science",
    kind="science", catalog_model="catalog v6.1, model v0.4.2 + ensemble, boundaries v2",
    status_note="Offshore v6.1 depths are biased deep (no oceanic mantle in v0.4.2); claims wait for v6.2 "
                "(D-B121, D-B122).",
    question="Is the base of offshore seismicity set by temperature or by composition?",
    index_text="On v6.1 depths: Gorda plate interior and Mendocino fault zone 9-12 km below the 800 °C isotherm; "
               "Blanco consistent with 600-800 °C using independent OBS depths; Gorda slab with 600-700 °C. No "
               "robust compositional control. On hold: the offshore depths are biased deep (ridge-styles scoping).",
    findings=[
        F("q2_depth_limit.html", 0, "On v6.1 depths, Gorda plate and Mendocino seismicity reaches 9-12 km below the "
          "800 C isotherm; a 350-800 C limit would need depths 6-9 km too deep."),
        F("q2_depth_limit.html", 1, "At Blanco, the OBS catalog's own depths put the base at the 600-800 C "
          "isotherms (+1.2 and -1.2 km): our deeper base there is a depth bias."),
        F("q2_depth_limit.html", 3, "The base lies 4.9 km below the 7.5 km/s level (19 bins) and 4.2 km above the "
          "8.0 km/s level (6 bins); the link is not claimed as robust."),
        F("q2_depth_limit.html", 4, "In the Gorda slab the base lies between two 600 C bounds (-2.5 and +2.8 km), "
          "consistent with a 600-700 C limit."),
        F("q2_depth_limit.html", 5, "Gorda Ridge depths (D90 10-28 km below the seafloor) are not trusted."),
    ],
    wl_note="Since 2026-11-30 the cause of the deep offshore depths is known (no oceanic mantle in model v0.4.2; "
            '<a href="scoping_ridge_styles.html">why offshore depths came out too deep</a>). The numbers above are '
            "what this report found on v6.1; they are re-evaluated on catalog v6.2.",
    key_figures=[dict(img=2, caption="Depth below the seafloor against plate age with the 350/600/800 C isotherms "
                      "(v6.1 depths, on hold until v6.2).")],
    collapse=ENG("q2_depth_limit.html"),
)

R["ngeo_gate_gorda.html"] = dict(
    name="Do independent depths put Gorda earthquakes below 800 °C", status="on hold until v6.2", date="2026-11-30",
    group="science", kind="science", catalog_model="catalog v6.1 depth-reliable set, Niksejel & Zhang 2026",
    status_note="Gate FAIL (inconclusive); depth comparison to redo on v6.2 (D-B122).",
    question="With an independent depth catalog, does the base of Gorda plate and Mendocino seismicity still lie "
             "below the 800 C isotherm?",
    index_text="Pre-registered gate (D-B118): INCONCLUSIVE (marginal), gate FAIL. Independent bases are 11.4-20.2 km "
               "below 800 °C in the Gorda plate but rest on the 2014 M6.8 aftershocks; Mendocino marginal. Our M≥4 "
               "depths are 20-23 km deeper than moment-tensor centroids.",
    findings=[
        F("ngeo_gate_gorda.html", 0, "The pre-registered gate ended INCONCLUSIVE (MARGINAL) and failed."),
        F("ngeo_gate_gorda.html", 1, "An independent OBS catalog puts the base of Gorda plate seismicity 11.4 to "
          "20.2 km below the 800 C isotherm."),
        F("ngeo_gate_gorda.html", 2, "Most of those events (881 of 988) belong to the 2014 Mw 6.8 aftershock "
          "sequence, so the base cannot be tested outside it."),
        F("ngeo_gate_gorda.html", 4, "In the Mendocino fault zone the independent base is 11.6 to 12.1 km below the "
          "two-sided 800 C geotherm but only 2.1 to 2.9 km below the old-side one."),
        F("ngeo_gate_gorda.html", 5, "Our depths of M 4 and larger events are 20-23 km deeper than moment-tensor "
          "centroids."),
    ],
    key_figures=[dict(img=5, caption="Cumulative depth distributions in the Gorda plate and Mendocino fault zone: "
                      "our depths, the independent OBS catalog, and the 800 C isotherm range.")],
    collapse=ENG("ngeo_gate_gorda.html"),
)

R["ngeo_gate_blanco.html"] = dict(
    name="Are Blanco step-overs richer in swarms", status="current", date="2026-11-30", group="science",
    kind="science", catalog_model="catalog v6.1, ZBZ clustering, boundaries v2",
    status_note="Inconclusive, low power; material for the Science Advances methods.",
    question="Do releasing step-overs on the Blanco transform release more of their earthquakes in swarms?",
    index_text="Pre-registered gate (D-B118): INCONCLUSIVE, low power. Releasing step-overs 7.9 pp below the rest "
               "(p 0.70); the sign comes from the swarm-poor Gorda Depression. Swarm share rises from east to west "
               "along the Blanco.",
    findings=[
        F("ngeo_gate_blanco.html", 0, "Releasing step-overs show no detectable difference in swarm share from the "
          "rest of the Blanco (-7.9 pp, one-sided p = 0.70)."),
        F("ngeo_gate_blanco.html", 1, "The negative estimate comes from the Gorda Depression, which is nearly free "
          "of swarms (1.0 %)."),
        F("ngeo_gate_blanco.html", 2, "Without the Gorda Depression the contrast is +2.2 pp."),
        F("ngeo_gate_blanco.html", 4, "Swarm share rises from east to west along the Blanco (Spearman rho 0.60)."),
        F("ngeo_gate_blanco.html", 5, "An effect of the expected size is not excluded: power at 10 pp was 0.20."),
    ],
    key_figures=[dict(img=1, caption="Swarm share per 5 km bin along the Blanco with the bathymetry and the "
                      "releasing zones.")],
    collapse=ENG("ngeo_gate_blanco.html"),
)

R["scoping_plate_ends.html"] = dict(
    name="Can Gorda be compared with the northern plate end", status="draft rules", date="2026-11-30",
    group="science", kind="plan", catalog_model="catalog v6.1, external catalogs and moment tensors",
    question="Can the Juan de Fuca plate near Endeavour serve as a second young plate to compare with Gorda?",
    index_text="No-go as posed: 232 v6.1 events in the plate interior near Endeavour, none depth-reliable. The "
               "northern analogue of Gorda is the Explorer plate and Nootka fault zone (147 usable moment-tensor "
               "centroids). Not part of the D-B121 plan.",
    findings=[
        F("scoping_plate_ends.html", 0, "Catalog v6.1 has only 232 events in the Juan de Fuca plate interior near "
          "Endeavour, 13 of them tier A-B, none depth-reliable."),
        F("scoping_plate_ends.html", 2, "The Q2 depth-reliable set has 0 northern events, against 134 in the Gorda "
          "plate."),
        F("scoping_plate_ends.html", 4, "The northern fragment that deforms like Gorda is the Explorer plate with "
          "the Nootka fault zone, with 147 usable moment-tensor centroid depths."),
        F("scoping_plate_ends.html", 5, "A reframed centroid-depth comparison would take about 2 days."),
    ],
    key_figures=[dict(img=1, caption="North end of the system: v6.1 epicentres by unit, stations and plate "
                      "boundaries v2.")],
    collapse=ENG("scoping_plate_ends.html"),
)

R["scoping_alvin_canyon.html"] = dict(
    name="Where the Alvin Canyon fault meets the seamount cluster", status="draft rules", date="2026-11-30",
    group="science", kind="plan", catalog_model="catalog v6.1, Slab2 and two other interface models",
    question="Can we test whether the cluster at the end of the Alvin Canyon fault is a subducted seamount or the "
             "end of a plate-crossing fault?",
    index_text="Testable, but not with the catalog as it is: depth relative to the interface is the cleanest test "
               "and needs the depth bias bounded first (1-2 days), then relocation and new mechanisms. Not part of "
               "the D-B121 plan.",
    findings=[
        F("scoping_alvin_canyon.html", 0, "The fault-or-seamount question can be tested, but not with the catalog "
          "as it is."),
        F("scoping_alvin_canyon.html", 1, "Depth relative to the plate interface is the cleanest test; zone S has 44 "
          "events with a depth error of 2 km or less."),
        F("scoping_alvin_canyon.html", 2, "A 3 km deep bias would send 40 % of interface cases to the slab."),
        F("scoping_alvin_canyon.html", 4, "No mechanism exists for any 2010-2016 event in the zones."),
        F("scoping_alvin_canyon.html", 5, "The study would first bound the depth bias at S (about 1-2 days), then "
          "register and run the depth test."),
    ],
    key_figures=[dict(img=1, caption="v6.1 epicentres with the Alvin Canyon fault, the magnetic anomaly and the "
                      "interface depth.")],
    collapse=ENG("scoping_alvin_canyon.html"),
)

R["figures_v2/index.html"] = dict(
    name="Paper figures v2, restyled on catalog v6.1", status="current", date="2026-11-30", group="science",
    kind="figures", catalog_model="catalog v6.1, model v0.4.2 + ensemble, boundaries v2",
    status_note="For PI choice (D-B114); drawn for the D-B109 framing.",
    question="What do the restyled paper figures look like on catalog v6.1, model v0.4.2 and boundaries v2?",
    index_text="Six main and four supplement figures in one Science Advances style, each next to the old figure. "
               "Fig. 2 (seismicity style per segment) still shows Mc as a row; the hub proposes b per segment there "
               "and Mc in the supplement (D-B152 proposed).",
    findings=[
        F("figures_v2/index.html", 1, "The seismicity-style figure compares 19 plate-boundary segments, grouped by "
          "boundary type."),
        F("figures_v2/index.html", 3, "In the Gorda slab the bottom of seismicity follows the Vp level from model "
          "column to column (rho = 0.53, p = 0.001)."),
        F("figures_v2/index.html", 4, "28 velocity contrasts pass the ensemble, synthetic and null-truth controls."),
        F("figures_v2/index.html", 5, "Burstiness is highest at Axial (0.88) and Blanco (0.67), lower at the "
          "Mendocino fault zone (0.61) and the Gorda plate (0.40)."),
    ],
    key_figures=[B_FIG],
    wl_note="Fig. 2 below shows Mc per segment as one of its rows. The b figure above is the proposed replacement "
            "for the Mc and b rows (Mc to the supplement figure &ldquo;Mc, three methods&rdquo;); the paper figure "
            "itself is left as drawn for the PI to choose (D-B114). Depth panels on v6.1 wait for v6.2.",
    collapse=ENG("figures_v2/index.html", drop=("Fig. S · Mc, three methods", "Fig. S · Mc by network period",
                                                "Fig. S · Catalog comparison")),
)

# ======================================================================== catalog and model building
def ENGPAGE(name, date, group="building", status="engineering", **kw):
    d = dict(name=name, status=status, date=date, group=group, kind="engineering")
    d.update(kw)
    return d


R["v61_acceptance.html"] = ENGPAGE(
    "Does catalog v6.1 pass its acceptance checks", "2026-11-27", order=2, status_note="Registered (D-B085).",
    index_text="Catalog v6.1 (model v0.4.2, SSST to 16 km + coherence, own magnitudes, 131 Mount St Helens analog "
               "events flagged): 0 events above the surface; Axial tier A-B within 2 km of the seafloor 72.7 % "
               "(target 85). Registered with the Axial depth limit stated (D-B085).",
    question="Is catalog v6.1 fit to register?")
R["v61_depth_test.html"] = ENGPAGE(
    "Which station-term recipe keeps depths right", "2026-11-26", status_note="Decided (D-B103).",
    index_text="Root cause of the SSST depth drift and the pre-registered test on Axial, Mount St Helens, western "
               "Blanco and the Gorda Depression: SSST to 16 km + coherence wins; adopted for v6.1 (D-B103).",
    question="Which station-term schedule gives the right relative fit and absolute depth?")
R["msh_analog_flags.html"] = ENGPAGE(
    "False Mount St Helens events from a weekly test pulse", "2026-11-26",
    index_text="131 false events from a weekly analog test pulse (Wednesdays, 2011-2013) flagged in v6.1 by a rule "
               "written before scoring; probable and waveform-only cases listed for v6.2 review.",
    question="Which events near Mount St Helens are an analog test pulse, not earthquakes?")
R["magnitudes_converged.html"] = ENGPAGE(
    "Why offshore magnitudes came out too high", "2026-11-25", status_note="Adopted (D-B091, D-B102).",
    index_text="Exact solution of the Route A station-term inversion: offshore ML drops (Blanco -0.67), offshore "
               "Mc 2.2 -> 1.7; the earlier offshore shift between versions was a solver artefact.",
    question="What do the magnitudes become when the station-term inversion is solved exactly?")
R["cc_all_families.html"] = ENGPAGE(
    "Waveform cross-correlation times for all families", "2026-11-25",
    index_text="Cross-correlation differential times for 114,410 events (family members and neighbours), quality "
               "by region and a station clock screen. Input to waveform double-difference (stage S2).",
    question="How many usable cross-correlation differential times exist for every family, and how good are they?")
R["pick_retiming.html"] = ENGPAGE(
    "Fixing the drifting analog pick times", "2026-11-25", status_note="Applied (D-B072, D-B075).",
    index_text="Picks re-timed from their own record headers: 218,809 of 2,503,627 picks corrected; checked "
               "against co-located GPS-timed stations.",
    question="Which picks carry day-merge timing errors and how large are they?")
R["v6_station_terms_test.html"] = ENGPAGE(
    "Which station terms to use for v6.0", "2026-11-25",
    index_text="Static terms against SSST, with and without coherence, scored on held-out stations; where to stop "
               "the SSST schedule. Refined by the v6.1 depth test (D-B103).",
    question="Which station-term recipe should the v6.0 relocation use?")
R["v6_prep.html"] = ENGPAGE(
    "Preparing the v6.0 relocation", "2026-11-25",
    index_text="v0.4.1 travel-time grids, SSST availability and the first cluster tests; run plan.",
    question="Are the grids and the NLL-SSST chain ready for v6.0?")
R["model_v0.4.2.html"] = ENGPAGE(
    "Velocity model v0.4.2: what changed", "2026-11-26", status="current",
    index_text="v0.4.1 without 8 self-paired differential times, with the patched tomoDD (D-B099): changes against "
               "the noise floor, identity test of the new build. The model of catalog v6.1.",
    question="What changed between v0.4.1 and v0.4.2?")
R["ensemble_v042.html"] = ENGPAGE(
    "How uncertain the velocity model is (100-member ensemble)", "2026-11-26", status="current",
    status_note="Registered as v0.4.2+ens.100.",
    index_text="Bayesian ensemble of model v0.4.2: 100 members, 0 failed; spreads inflated by the synthetic "
               "calibration (Vp x1.50, Vs x1.35); raw median spread on rock nodes Vp 0.175, Vs 0.109 km/s.",
    question="How large are the Vp and Vs uncertainties of model v0.4.2?")
R["model_v0.4.2_gallery.html"] = ENGPAGE(
    "Model v0.4.2 in slices and sections", "2026-11-26",
    index_text="Map slices at every depth to 55 km, 11 cross-sections, resolution slices; only resolved cells "
               "coloured. Exploration, not paper figures (overlays catalog v6.0).",
    question="What does model v0.4.2 look like everywhere it is resolved?")
R["model_v0.4.2_paper_figures.html"] = ENGPAGE(
    "Candidate model figures for the paper", "2026-11-26",
    index_text="Model v0.4.2 map, section, resolution and comparison candidates in colourblind-safe maps (D-B104); "
               "later framing (D-B107) shows velocity only near the segments.",
    question="Which model figures are candidates for the paper?")
R["model_palette_sheet.html"] = ENGPAGE(
    "Colour maps for the model figures", "2026-11-26",
    index_text="Crameri colour maps tested under colour-vision deficiency: batlow reversed (Vp, Vs), vik reversed "
               "(dVp, dVs), roma reversed centred on 1.75 (Vp/Vs).",
    question="Which colour maps should the model figures use?")
R["model_v0.4.0.html"] = ENGPAGE(
    "Velocity model v0.4.0 with re-timed picks", "2026-11-25",
    index_text="v0.3.1 re-inverted with the re-timed picks: fit at the re-timed stations, model change against the "
               "noise floor, hypocentre shifts. Base of v0.4.1 and v0.4.2.",
    question="What did the re-timed picks change in the velocity model?")

# ======================================================================== superseded
SUP = dict(group="old", status="superseded")
R["v60_clustering.html"] = dict(
    SUP, name="How catalog v6.0 earthquakes group into sequences and swarms", date="2026-11-26", kind="science",
    superseded_by="cascade_plan.html", superseded_by_name="v6.1 clustering counts in the paper plan",
    status_note="The v6.1 clustering (D-B106) has no page of its own; Q1 and the paper plan use it.",
    index_text="Nearest-neighbour clustering of v6.0: 2,101 families (975 mainshock-aftershock, 214 swarms, 912 "
               "multiplets), 59.6 % background; stability against v5.1 and v4.1.",
    question="How does catalog v6.0 split into background, sequences, swarms and multiplets?",
    findings=[F("v60_clustering.html", 0, "The 30,754 events above Mc form 2,101 families: 975 mainshock-aftershock "
                "sequences, 214 swarms and 912 multiplets; 59.6 % are background."),
              F("v60_clustering.html", 3, "Large families are stable: of 174 v5.1 families with 20 or more events, "
                "144 are kept and 5 dissolve."),
              F("v60_clustering.html", 4, "Only 11 of 433 families with 10 or more events migrate outward by the "
                "permutation test.")],
    key_figures=[dict(img=1, caption="Families with 5 or more events above Mc (mainshock-aftershock and swarm) "
                      "against the background, in the nine regions.")])
R["v6_acceptance.html"] = dict(
    SUP, kind="engineering", name="Does catalog v6.0 pass its acceptance checks", date="2026-11-26",
    superseded_by="v61_acceptance.html", superseded_by_name="catalog v6.1 acceptance",
    index_text="Catalog v6.0 (NLL-SSST + coherence on v0.4.1): fails the Axial depth target (66 %); registered as "
               "built with the bias stated (D-B100), fixed in v6.1.",
    question="Was catalog v6.0 fit to register?")
R["v6_1_plan.html"] = dict(
    SUP, kind="plan", name="Plan for catalog v6.1", date="2026-11-26",
    superseded_by="v61_acceptance.html", superseded_by_name="catalog v6.1 acceptance",
    index_text="Scope and order of the v6.1 build (station-term recipe, model v0.4.2, analog flags); done.",
    question="What goes into catalog v6.1, in what order?")
R["model_v0.4.1.html"] = dict(
    SUP, kind="engineering", name="Velocity model v0.4.1 (model of catalog v6.0)", date="2026-11-25",
    superseded_by="model_v0.4.2.html", superseded_by_name="model v0.4.2",
    index_text="v0.4.0 with the surface floor in the inversion; replaced by v0.4.2 (D-B099).",
    question="What did the surface floor change in the model?")
R["ensemble_v041_real.html"] = dict(
    SUP, kind="engineering", name="Velocity ensemble on v0.4.1 (dry run)", date="2026-11-25",
    superseded_by="ensemble_v042.html", superseded_by_name="ensemble v0.4.2",
    index_text="96 of 100 members; failures traced to two bugs (D-B099); rerun on v0.4.2.",
    question="Does the Bayesian ensemble run on real data?")
R["plate_boundaries_plan.html"] = dict(
    SUP, kind="plan", name="First plate-boundary plan on catalog v6.0", date="2026-11-26",
    superseded_by="plate_boundaries_v61.html", superseded_by_name="seismicity style and structure, segment by segment",
    index_text="D-B107 feasibility on the v6.0 stand-in with PB2002 segments; every number redone on v6.1 and "
               "boundaries v2.",
    question="Which segments does the model resolve, and what figures should the paper have?")
R["ngeo_figs_gorda.html"] = dict(
    SUP, kind="figures", name="Nature Geoscience figure drafts: Gorda depths", date="2026-11-30",
    superseded_by="cascade_plan.html", superseded_by_name="the Science Advances plan (D-B121)",
    status_note="Drafted for the D-B118 storyline; the gate failed and depths wait for v6.2.",
    index_text="Five main and eight Extended Data figures for the Gorda depth storyline; gate FAIL.",
    question="How would the Gorda depth claim be shown in a Nature Geoscience figure set?")
R["ngeo_figs_blanco.html"] = dict(
    SUP, kind="figures", name="Nature Geoscience figure drafts: Blanco step-overs", date="2026-11-30",
    superseded_by="cascade_plan.html", superseded_by_name="the Science Advances plan (D-B121)",
    status_note="Drafted for the D-B118 format; the Blanco test stays as methods material.",
    index_text="One main-text candidate (swarm share by segment) and ten Extended Data figures for the Blanco test.",
    question="How would the Blanco test be shown as Methods and Extended Data?")
R["paper_figures_converged.html"] = dict(
    SUP, kind="engineering", name="Converged magnitudes in the v4.1 paper figures", date="2026-11-25",
    superseded_by="figures_v2/index.html", superseded_by_name="paper figures v2 on catalog v6.1",
    status_note="The paper moved to catalog v6.1 (D-B109).",
    index_text="Each v4.1 paper figure before and after the converged magnitudes, with the manuscript change list.",
    question="Which paper figures and numbers change with the converged magnitudes?")
for pg, nm, dt, by, byn, txt, q in [
    ("v51_interpretation.html", "What the v5.1 locations changed, region by region", "2026-11-25",
     "q1_slip_style.html", "the v6.1 analyses",
     "Region by region: v5.1 depths, fault surfaces v1 and swarms against published studies.",
     "Which v5.1 depths, faults and swarms hold up?"),
    ("v51_clustering.html", "How catalog v5.1 earthquakes group into sequences and swarms", "2026-11-25",
     "v60_clustering.html", "v6.0 clustering", "Nearest-neighbour clustering of v5.1 with null tests.",
     "How does v5.1 split into background, sequences, swarms and multiplets?"),
    ("v51_structure_seismicity.html", "Do v5.1 earthquakes follow the velocity structure", "2026-11-25",
     "plate_boundaries_v61.html", "seismicity style and structure, segment by segment",
     "Vp, Vs, Vp/Vs on resolved nodes of v0.3.1 against v5.1 seismicity, with circularity controls.",
     "Do swarms, density, b and depth extent follow the resolved structure?"),
    ("v51_fault_surfaces.html", "Fault surfaces refit on catalog v5.1", "2026-11-25",
     "plate_boundaries_v61.html", "fault surfaces v1 on v6.1 (figures v2)",
     "Plane fits on tiers A-C, robustness tests and comparison with v0.", "How robust are fault surfaces on v5.1?"),
    ("v51_magnitudes.html", "Magnitudes on the v5.1 locations (unconverged)", "2026-11-25",
     "magnitudes_converged.html", "converged magnitudes",
     "Route A ML on the v5.1 hypocentres with the unconverged inversion.", "What do magnitudes become on v5.1?"),
]:
    R[pg] = dict(SUP, kind="science" if "interp" in pg or "structure" in pg or "clustering" in pg else "engineering",
                 name=nm, date=dt, superseded_by=by, superseded_by_name=byn, index_text=txt, question=q)

R["v51_interpretation.html"].update(
    findings=[F("v51_interpretation.html", 0, "At Axial, 81% of tier A-B v5.1 events lie within 2 km of the seafloor, "
                "against 90% in the published catalog."),
              F("v51_interpretation.html", 3, "The West Blanco Depression is the swarm-rich part of the margin, with "
                "45% of its events above Mc in swarms."),
              F("v51_interpretation.html", 5, "Of 67 resolvable swarm families, 4 pass the migration test at p < 0.01, "
                "against about 0.7 expected by chance.")])
R["v51_clustering.html"].update(
    findings=[F("v51_clustering.html", 0, "Above the regional Mc, 30,201 events enter the analysis and 62.3% are "
                "background singles."),
              F("v51_clustering.html", 2, "Time-shuffled catalogs reproduce 21-75% of the links, so clustered shares "
                "mix triggering with spatial concentration."),
              F("v51_clustering.html", 5, "Location errors (median 2.0 km for swarm members) are as large as most "
                "swarms, so migration is unresolved for most families.")])
R["v51_structure_seismicity.html"].update(
    findings=[F("v51_structure_seismicity.html", 0, "Only 11.0% of the 168,406 located earthquakes lie in cells "
                "with resolved Vp, and 2.9% where Vp/Vs can be read."),
              F("v51_structure_seismicity.html", 1, "Blanco swarm and mainshock-aftershock families have the same "
                "median Vp/Vs (1.727 against 1.729)."),
              F("v51_structure_seismicity.html", 4, "Smoothed to the resolved scale (sigma 20 km), the Blanco anomaly is "
                "-0.25% for Vp and -1.02% for Vs, both intervals including zero.")])

REPORTS = R

# pages written by make_hub.py (not curated from BASE)
EXTRA = {
    "cascade_plan.html": dict(order=1, name="Paper plan: earthquakes cascade at cold boundaries and are driven at hot ones",
                              status="plan", date="2026-12-05", group="story", kind="plan",
                              question="What is done in what order for the D-B121 paper?",
                              index_text="Hypotheses (cascades on cold boundaries, forcing on hot ones), what is "
                                         "already known, and stages S0-S8 with their gates. Rendered from PLAN.md "
                                         "(science/cascade-driven)."),
    "b_per_segment.html": dict(order=11, name="b-value per segment, hot and cold boundaries", status="current",
                               date="2026-12-05", group="story", kind="science",
                               catalog_model="catalog v6.1, boundaries v2",
                               question="What is the b-value of each plate-boundary segment, with uncertainties?",
                               index_text="Aki-Utsu above the segment Mc and b-positive (van der Elst 2021), 95 % "
                                          "bootstrap intervals, hot and cold groups marked. Descriptive only (the "
                                          "cascade tests are pre-registered separately, D-B123)."),
}

# ======================================================================== digest
# page, figure (img = n-th <img> of the page at BASE, or file = path under reports/), two caption lines, and the
# quotes of the page that hold every number of the two lines (checked like the findings).
DIGEST = [
    dict(page="q1_slip_style.html", img=1, alt="Swarm share, b and productivity per segment",
         line1="Hot boundaries release slip in swarms, cold ones in mainshock-aftershock sequences.",
         line2="Swarm share 18-29 % on the ridges, Blanco and Mount St Helens against 0.7-2.8 % on the Gorda plate, "
               "Mendocino, the triple junction and the Gorda slab, under every control.",
         quotes=[_inv("q1_slip_style.html")["findings"][0]["quote"]]),
    dict(page="figures_v2/index.html", file="figures_v2/fig6_temporal.jpg", alt="Temporal character: Axial, West "
         "Blanco swarm, Gorda plate source, Mendocino transform",
         line1="In time, Axial and Blanco release in the strongest bursts and the Gorda plate in the weakest.",
         line2="Burstiness 0.88 at Axial, 0.67 at Blanco, 0.61 on the Mendocino fault zone, 0.40 on the Gorda plate.",
         quotes=[_inv("figures_v2/index.html")["findings"][5]["quote"]]),
    dict(page="b_per_segment.html", file="hub_figs/b_per_segment_v61.png", alt="b-value per segment",
         line1="b-values do not follow the hot/cold split (descriptive).",
         line2="Aki-Utsu b from 0.80 at Axial to 1.41 on the Gorda Ridge and Juan de Fuca ridge; cold boundaries "
               "0.92-1.18; b-positive higher by about 0.15 at Blanco and the Gorda plate.",
         quotes=[]),
    dict(page="q1_slip_style.html", img=3, alt="Cell swarm share against plate age, heat flow, roughness, sediment",
         line1="Plate age and heat flow do not explain the split within boundary types.",
         line2="Swarm share against plate age over 45 cells: rho -0.43, block interval -0.78 to +0.29, +0.03 within "
               "types; heat flow rho +0.30 (Holm 0.2372).",
         quotes=[_inv("q1_slip_style.html")["findings"][3]["quote"], _inv("q1_slip_style.html")["findings"][4]["quote"]]),
    dict(page="plate_boundaries_v2/index.html", img=1, alt="Adopted plate boundaries v2 against PB2002",
         line1="The relocated seismicity redraws the offshore plate boundaries.",
         line2="Mendocino transform 8.6 km north of PB2002, Blanco 6.0 km south with step-overs of 12.4 and 3.1 km; "
               "727 of 135,433 earthquakes change segment.",
         quotes=[_inv("plate_boundaries_v2/index.html")["findings"][i]["quote"] for i in (0, 1, 2, 5)]),
    dict(page="ngeo_gate_blanco.html", img=1, alt="Swarm share along the Blanco transform",
         line1="Along the Blanco, swarm share does not follow the releasing step-overs; it rises from east to west.",
         line2="Step-overs -7.9 pp (one-sided p = 0.70), driven by the swarm-poor Gorda Depression (1.0 %); "
               "east-west trend rho 0.60; power at 10 pp only 0.20.",
         quotes=[_inv("ngeo_gate_blanco.html")["findings"][i]["quote"] for i in (0, 1, 4, 5)]),
    dict(page="plate_boundaries_v61.html", img=7, alt="Model v0.4.2 across the Blanco and Mendocino transforms",
         line1="The velocity model sees plate-boundary zones, not fault damage zones.",
         line2="Resolution near the segments is 40 km; 28 of 29 contrasts survive the null truth; no Vp/Vs contrast "
               "on an oceanic boundary.",
         quotes=[_inv("plate_boundaries_v61.html")["findings"][i]["quote"] for i in (0, 1, 2)]),
    dict(page="scoping_ridge_styles.html", img=4, alt="Model v0.4.2 under Gorda against its starting model",
         line1="Offshore depths on v6.1 are too deep because the model has no oceanic mantle there.",
         line2="Vp 7.10 km/s at 12 km under Gorda; in 1-D tests a faster mantle brings Gorda Ridge axis events up to "
               "about 1.4-4.3 km below the seafloor. Fixed in catalog v6.2.",
         quotes=[_inv("scoping_ridge_styles.html")["findings"][i]["quote"] for i in (0, 1)]),
    dict(page="scoping_ridge_styles.html", img=5, alt="Depth below seafloor against distance to the nearest station",
         line1="Ridge-axis events locate deeper the farther away the nearest station is.",
         line2="At Axial, events with more than two picks beyond 20 km sit at about 11 km, against 1.9 km with the "
               "caldera array alone.",
         quotes=[_inv("scoping_ridge_styles.html")["findings"][3]["quote"]]),
    dict(page="scoping_alvin_canyon.html", img=1, alt="Alvin Canyon fault and the central Oregon cluster",
         line1="Whether the central Oregon cluster is a seamount or a fault end can be tested once depths are bounded.",
         line2="Zone S has 44 events with depth error of 2 km or less; a 3 km deep bias would send 40 % of interface "
               "cases to the slab.",
         quotes=[_inv("scoping_alvin_canyon.html")["findings"][i]["quote"] for i in (1, 2)]),
]

BPAGE_INTRO = (
    '<section class="hub-wl"><h2 class="hub-h">What it shows</h2><ul>'
    "<li>Hot boundaries (D-B115): Aki-Utsu b is 0.80 at Axial, 1.19 at Blanco, 1.02 at Mount St Helens and 1.41 on "
    "the Gorda Ridge and the Juan de Fuca ridge; Endeavour and Sovanco have too few events.</li>"
    "<li>Cold boundaries: 0.92 at the triple junction, 1.00 on the Mendocino fault zone, 1.09 in the Gorda slab and "
    "1.18 on the Gorda plate.</li>"
    "<li>So b does not split along the hot and cold groups; the Q1 report reached the same reading on its b column "
    "(Axial 0.80, Gorda Ridge 1.41).</li>"
    "<li>b-positive, which needs no completeness threshold, agrees with Aki-Utsu within 0.1 on six of the nine hot "
    "and cold segments with both estimates; it is higher at Axial (1.02 against 0.80), Blanco (1.35 against 1.19) "
    "and the Gorda plate (1.33 against 1.18).</li>"
    "<li>On the large onshore segments (Puget, Cascades) b-positive is about 0.3 below Aki-Utsu; taking consecutive "
    "events within 0.2&deg; cells brings it back within 0.2. Consecutive events far apart mix areas of different "
    "completeness there.</li>"
    "</ul><p class=\"hub-note\">Descriptive only: no test, no correlation with covariates and no group statistic. "
    "The cascade-versus-driven tests are pre-registered separately (D-B123). Numbers are from "
    "b_per_segment_v61.csv (computed 2026-12-05).</p></section>")

BFIG_CAPTION = B_CAP

BPAGE_METHODS = (
    '<section><h2>Methods</h2>'
    "<p><b>Events.</b> Catalog v6.1 (registered, md5 {cat}...), located earthquakes (event flag empty: blasts, "
    "explosions and the Mount St Helens analog test signal are out), tiers A-C, not in the waveform-review set P1, "
    "magnitude present ({n} events). Magnitudes: converged Route A ML on the v6.1 hypocentres (D-B105).</p>"
    "<p><b>Segments.</b> Plate boundaries v2 (D-B117) with the segment rule of pb_common.py "
    "(events_segments_v61.parquet), checked row by row against the Q1 v2 event table.</p>"
    "<p><b>Aki-Utsu.</b> b = log10(e) / (mean(M) - Mc) over the events with M &ge; Mc. Mc per segment = maximum "
    "curvature of the 0.1-unit histogram + 0.2 (the convention of Q1 and the Mc maps). Mc is re-estimated in each "
    "of 1000 bootstrap resamples of the events, so the 95 % interval includes the Mc uncertainty; this is why some "
    "intervals are lopsided (Mc jumps by 0.1 between resamples). Mc per segment is listed in the table above; it "
    "is a method input, not a result. Also given: b above the uniform Mc 2.15 of Q1 (largest regional Mc of the "
    "v6.1 clustering) and the Shi and Bolt (1982) error (CSV).</p>"
    "<p><b>b-positive</b> (van der Elst 2021, JGR 126, e2020JB021027). Events of a segment in time order; "
    "differences dM between consecutive magnitudes, kept when dM &ge; 0.2; b+ = log10(e) / (mean(dM) - 0.2). "
    "The estimate only uses magnitude increases, so it is insensitive to the short-term incompleteness after large "
    "events. Variants in the CSV: thresholds 0.1 and 0.3, and consecutive events taken within each 0.2&deg; cell "
    "(pooled over the segment). Intervals: 1000 bootstrap resamples of the positive differences.</p>"
    "<p><b>Shown</b> when at least 50 events lie above Mc (Aki-Utsu) or 50 positive differences remain (b-positive). "
    "The Aki-Utsu point values equal the b column of the plate-boundary segment table and of Q1; the intervals "
    "differ in the second decimal (1000 draws here, 500 there, other seeds).</p>"
    "<p><b>Code.</b> workflow/12_cascade_driven/hub/b_per_segment.py on branch reports/curation (commit {commit}); "
    "table, figure and manifest (input and output md5) in /wd1/mdenolle_data/paper_plan/cascade_driven/hub/.</p>"
    "</section>")
