"""W1 (PRIVATE run folder): proposed priors rows for the wedge/shelf/slope unit, from W/s_delay_by_station.csv and
W/wedge_literature.csv. Writes W/priors_wedge_rows.csv (format of distill/consolidate/priors_cascadia.csv, for the main
session to merge; the shared table is not edited) and, for `seismo litpriors validate`, W/derived/priors_wedge_plugin.csv
(plugin schema) and W/derived/checks_wedge.csv, plus W/derived/w1_refs.bib for `seismo litpriors debt`.
Windows: default tolerances of the region's model priors (times -15/+15 % pass, -30/+30 % hard; MP-NE-top basis), applied
to the union of the published-column variants at the site (central Zhu Vp/Vs, fast Vp/Vs 1.9, alternative Vp column)."""
import csv
import math

import pandas as pd

W = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/W"
O = pd.read_csv(f"{W}/s_delay_by_station.csv").set_index("sta")
LIT = pd.read_csv(f"{W}/wedge_literature.csv", dtype=str, keep_default_na=False)


def litrows(*keys):
    out = []   # CSV line numbers (header = line 1), one range per contiguous block
    idx = [i + 2 for i, k in enumerate(LIT.paper_key) if any(k.startswith(x) for x in keys)]
    for i in idx:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return ", ".join(f"{a}-{b}" if b > a else f"{a}" for a, b in out)


def gamma(z):
    return 6.672 * math.exp(-7.299 * z) + 2.728 * math.exp(-0.09 * z)


SITES = {  # site label: (station, setting)
    "VI shelf (M01C)": ("M01C.7D", "shelf over the accretionary wedge, Vancouver Island"),
    "VI slope (NC89, ODP 889 / IODP U1327-U1328)": ("NC89.NV", "mid slope of the accretionary wedge, Vancouver Island"),
    "WA lower slope (M03C)": ("M03C.7D", "lower slope near the deformation front, northern Washington"),
    "OR slope (HYS11, Hydrate Ridge)": ("HYS11.OO", "Hydrate Ridge, accreted wedge, central Oregon"),
    "OR shelf (J25D)": ("J25D.7D", "central Oregon shelf"),
    "NCal slope (FS10D)": ("FS10D.7D", "slope north of Cape Mendocino"),
    "NCal shelf (FS14D)": ("FS14D.7D", "Eel River shelf"),
}
SRC = {"stone": "Stone et al. 2018 JGR 123:641 (doi 10.1002/2017JB014966), Data Set S3 zone models (from Flueh et al. 1998; Gerdom et al. 2000)",
       "zhu": "Zhu et al. 2020 JGR (doi 10.1029/2019JB019239), accepted manuscript eq. 3",
       "horning": "Horning et al. 2016 JGR (doi 10.1002/2016JB013228) sediment Vp 1.7 km/s + 0.6/s",
       "chen": "Chen & McGuire 2016 EPSL (doi 10.1016/j.epsl.2016.08.022) wedge Vp/Vs 1.9",
       "logs_vi": "IODP Exp. 311 wireline logs, LDEO LogDB data release, hole U1328C (doi 10.5281/zenodo.4627160)",
       "logs_or": "ODP Leg 204 wireline logs, LDEO LogDB data releases, holes 1247B (doi 10.5281/zenodo.3948729) and 1250F (doi 10.5281/zenodo.3948741)",
       "seajade": "Hutchinson et al. 2023 Sci. Rep. (doi 10.1038/s41598-023-33310-z), OSF start model (from Spence et al. 1985)",
       "or3": "Trehu et al. 2018 Oceanography (doi 10.5670/oceanog.2018.116), OR3 (Fig. S5)",
       "mccrory": "McCrory et al. 2012 (doi 10.1029/2012JB009407), USGS DS 633 slab grid (doi 10.3133/ds633)"}
cons, plug, checks = [], [], []


def win(lo, hi, p=0.15, h=0.30):
    return (round(lo * (1 - p), 2), round(hi * (1 + p), 2), round(lo * (1 - h), 2), round(hi * (1 + h), 2))


def add_prior(pid, gate, quantity, metric, ref, datum, pw, hw, basis, sources, loc, level, lrows, indep, conf, notes, kind, param, sitevals):
    cons.append(dict(prior_id=pid, stage="model", **{"class": "structure" if pid.startswith("STR") else "model-column"}, gate=gate, subregion="margin shelf and slope (forearc domain)",
                     setting="shelf/slope over the accretionary wedge", quantity=quantity, metric=metric, reference_value=ref,
                     datum=datum, pass_window=pw, hard_window=hw, tolerance_basis=basis, station_condition="OBS on the shelf and slope",
                     sources=sources, locators=loc, source_level=level, lit_priors_rows=f"W1 wedge_literature.csv lines {lrows}",
                     cited_in_project="2026-11-27 (Stone 2018 models); 2026-12-05 (Zhu 2020, Horning 2016); 2026-12-08 (drill logs)",
                     numbers_in_project="2026-12-08 (W1, this table)", independence_note=indep, confidence=conf, notes=notes,
                     verify="not checked by the verify stage"))
    plug.append(dict(prior_id=pid, gate=gate, stage="model", subregion="margin shelf and slope (forearc domain)",
                     setting="shelf/slope over the accretionary wedge", quantity=quantity, metric=metric, reference_value=ref,
                     datum=datum, pass_window=pw, hard_window=hw, tolerance_basis=basis, station_condition="OBS on the shelf and slope",
                     sources=sources, paper_locators=loc, source_level=level, independence_note=indep, confidence=conf,
                     verify_verdict="not checked"))
    for site, (lat, lon, w, note) in ({} if gate == "CONTEXT" else sitevals).items():
        checks.append(dict(check_id=f"{pid}@{site.split(' (')[0].replace(' ', '_')}", prior_id=pid, gate=gate, stage="model",
                           site=site, model_sites="", metric=kind, param=param, lat=lat, lon=lon, selection="", stratum="all",
                           datum="bsf", bound="range", pass_lo=w[0], pass_hi=w[1], hard_lo=w[2], hard_hi=w[3],
                           units="s" if kind.startswith("t") else "", sensitivity="", if_missing="ERROR", min_n="",
                           confidence=conf, source_level=level, notes=note))


# 1. vertical S time to 2 km below the seafloor
sv, refs = {}, []
for site, (sta, _) in SITES.items():
    r = O.loc[sta]
    lo, hi = r.b_tS_2_fast, r.b_tS_2
    alt = r.a_tS_2 + r.alt_dS_2 if pd.notna(r.get("alt_dS_2")) else None
    if alt is not None:
        lo, hi = min(lo, alt), max(hi, alt)
    sv[site] = (r.lat, r.lon, win(lo, hi), f"published-column range {lo:.2f}-{hi:.2f} s (central Zhu, fast Vp/Vs 1.9{', alternative Vp column' if alt else ''}); {r.b_column[:160]}; v0.5.2 here {r.a_tS_2:.2f} s")
    refs.append(f"{site}: {lo:.2f}-{hi:.2f} s")
add_prior("MP-WG-tS2", "EXPLAIN", "vertical one-way S time, seafloor to 2 km below it, under shelf/slope OBS",
          "tS_vert z=2 at the station column (field as the locator reads it, station-column variant)",
          "; ".join(refs), "bsf", "published range -15 %/+15 %", "published range -30 %/+30 %",
          "default model-prior time tolerances (MP-NE-top basis) on the union of the column variants",
          f"{SRC['logs_vi']}; {SRC['logs_or']}; {SRC['zhu']}; {SRC['horning']}; {SRC['stone']}; {SRC['chen']}; {SRC['seajade']}; {SRC['or3']}",
          "logs: LogDB standard processed ASCII files (dsi*, sdt*) of each hole, W1 statistics in W/derived/log_pooled.csv; Zhu eq. 3 pdf p. 17; Horning pdf p. 9; Stone Data Set S3; Chen p. 3; SeaJade OSF Tables C1/C2; OR3 Fig. S5",
          "data release (logs, Stone S3, SeaJade OSF) + full text / accepted manuscript (Zhu, Horning, Chen); the S part below the logs (0.3-2 km) rests on Vp/Vs of incoming sediment (Zhu) or one wedge value (Chen) applied to refraction Vp: an extrapolation",
          litrows("ldeo_logdb", "zhu2020", "horning2016", "stone2018", "chen2016", "hutchinson2023", "trehu2018_OR3"),
          "Independent of v0.5.2 (not used to build it). If v0.5.3 is built from these columns, this prior is NOT independent for v0.5.3; the independent checks are then track P (H/V f0, Ps-P under each OBS) and the local catalogs.",
          "medium",
          "Confidence: top 0.3 km high where a hole is within 30 km (5 of 71 stations: NC89, HYS11-14); 0.3-2 km low-medium (no measured wedge Vs). Proposed EXPLAIN (not STOP): no published S-wave model of the wedge body was read; CASIE21 S models are not published (Canales 2023 is a data paper). PI sets the class.",
          "tS_vert", "z=2", sv)
# 2. vertical P time to 5 km
sv, refs = {}, []
for site, (sta, _) in SITES.items():
    r = O.loc[sta]
    lo = hi = r.b_tP_5
    if pd.notna(r.get("alt_dP_5")):
        alt = r.a_tP_5 + r.alt_dP_5
        lo, hi = min(lo, alt), max(hi, alt)
    sv[site] = (r.lat, r.lon, win(lo, hi), f"published {lo:.2f}-{hi:.2f} s; v0.5.2 here {r.a_tP_5:.2f} s")
    refs.append(f"{site}: {lo:.2f}-{hi:.2f} s")
add_prior("MP-WG-tP5", "EXPLAIN", "vertical one-way P time, seafloor to 5 km below it, under shelf/slope OBS",
          "tP_vert z=5 at the station column", "; ".join(refs), "bsf (Stone layer tops read as bsf; SeaJade and OR3 converted from bsl with the station depth)",
          "published range -15 %/+15 %", "published range -30 %/+30 %", "default model-prior time tolerances (MP-NE-top basis)",
          f"{SRC['stone']}; {SRC['seajade']}; {SRC['or3']}; {SRC['logs_vi']}; {SRC['logs_or']}; {SRC['horning']}",
          "Stone Data Set S3 (files models/ciact/*.crh); SeaJade OSF C1/C2; OR3 Fig. S5 (digitised); logs as MP-WG-tS2",
          "data release + digitised supplement figure (OR3)", litrows("stone2018", "hutchinson2023", "trehu2018_OR3", "ldeo_logdb"),
          "as MP-WG-tS2", "medium", "Stone's datum is the Hypoinverse station surface (no water layer); read here as bsf: to check against Flueh 1998 / Gerdom 2000 (not read). No local N California column was read: Stone's Oregon zone models are borrowed there; Stone left events south of 41 N and north of 48.5 N out of location (Stone 2018 pdf p. 3), so 31 of the 60 margin columns use a zone model outside its domain (flag in wedge_literature.csv). SeaJade OSF nodes are read linearly between nodes (revision after verify_A).",
          "tP_vert", "z=5", sv)
# 3. top 0.2 km S time at drilled sites (diagnostic: below the 1 km cell size)
sv = {}
for site, sta in (("VI slope (NC89, ODP 889 / IODP U1327-U1328)", "NC89.NV"), ("OR slope (HYS11, Hydrate Ridge)", "HYS11.OO")):
    r = O.loc[sta]
    b = r.b_column
    vs = float(b.split("Vs ")[1].split(" ")[0]); top = float(b.split("over ")[1].split("-")[0])
    n = 2000
    t_top = sum((top / n) / ((1.7 + 0.6 * (k + .5) * top / n) / gamma((k + .5) * top / n)) for k in range(n))
    t = t_top + (0.2 - top) / vs
    sv[site] = (r.lat, r.lon, win(t, t), f"0-{top:.3f} km Horning Vp / Zhu Vp/Vs ({t_top:.3f} s) + {top:.3f}-0.2 km log harmonic Vs {vs} km/s: {t:.3f} s ({b[:60]})")
add_prior("MP-WG-tS02", "DIAGNOSTIC", "vertical S time through the top 0.2 km of slope sediment at drilled sites",
          "tS_vert z=0.2 (diagnostic: below the 1 km cell; read on the station column only)",
          "; ".join(f"{k}: {v[2][0] / 0.85:.2f} s" for k, v in sv.items()), "bsf", "-15/+15 %", "-30/+30 %",
          "default time tolerances", f"{SRC['logs_vi']}; {SRC['logs_or']}; {SRC['zhu']}; {SRC['horning']}",
          "LogDB dsi files (VS1, VS2) of U1328C and 1247B; Zhu eq. 3 pdf p. 17; Horning pdf p. 9",
          "data release (direct dipole shear measurements at the site) + accepted manuscript", litrows("ldeo_logdb", "zhu2020", "horning2016"),
          "independent of v0.5.2", "high",
          "Confidence high for 0.06-0.2 km bsf (measured at the site), medium for the unlogged top 0.06 km. Top 0.2 km alone carries about 0.5-0.6 s of vertical S time at these sites; a 1 km grid can carry it only through cell averaging (the NLL field's sub-sampled slowness).",
          "tS_vert", "z=0.2", sv)
# 4. wedge base (interface) for FMTOMO
sv = {}
for site, (sta, _) in SITES.items():
    r = O.loc[sta]
    sv[site] = (r.lat, r.lon, (round(r.wedge_base_bsf_km - 2, 2), round(r.wedge_base_bsf_km + 2, 2), round(r.wedge_base_bsf_km - 4, 2), round(r.wedge_base_bsf_km + 4, 2)),
                f"McCrory slab top minus station depth: {r.wedge_base_bsf_km} km bsf (context; manual metric)")
add_prior("STR-WG-base", "CONTEXT", "depth of the wedge base (plate interface) below shelf/slope OBS",
          "manual: depth below the seafloor of the model's slab top / wedge base", "; ".join(f"{k}: {O.loc[s].wedge_base_bsf_km} km" for k, (s, _) in SITES.items()),
          "bsf (McCrory grid bsl minus station depth)", "+-2 km", "+-4 km", "my choice for context; CASIE21 plate-boundary surfaces (Carbotte 2024, doi 10.60521/331666) not read",
          SRC["mccrory"], "DS 633 modelled slab XYZ grid via the v0.5.2 plate file (plate_top_slab_km)", "data release (compiled model)",
          litrows("mccrory2012"), "used to build v0.5.x (not independent)", "medium", "Interface for the FMTOMO test; CONTEXT only. Read but without a number (stay without a row): Canales et al. 2023 SRL (doi 10.1785/0220230010) is a data-set paper; Stephenson et al. 2025 USGS OFR (doi 10.3133/ofr20251045) assigns offshore velocities from the 1994-2002 active-source studies (full text p. 13).",
          "manual", "", sv)

# 5. sediment Vp/Vs (sediment unit only; not the crust below the wedge base)
HOLES = {"889A": "3945255", "889B": "3945257", "891C": "3945259", "1244E": "3948719", "1245E": "3948723", "1247B": "3948729",
         "1250F": "3948741", "1251H": "3948745", "U1325C": "3939465", "U1326D": "3939469", "U1327E": "3939476", "U1328C": "4627160"}
logsrc = "LDEO LogDB wireline-log data releases: " + "; ".join(f"{h} (doi 10.5281/zenodo.{d})" for h, d in HOLES.items())
sv = {}
for site, sta in (("VI slope (NC89, ODP 889 / IODP U1327-U1328)", "NC89.NV"), ("OR slope (HYS11, Hydrate Ridge)", "HYS11.OO")):
    r = O.loc[sta]
    sv[site] = (r.lat, r.lon, (3.0, 4.05, 2.47, 4.58), "sediment unit, top 1 km bsf: Zhu curve mean 3.52; Au & Clowes 3.6 (1 km); logs 3.7-5.0 over 0.05-0.3 km")
add_prior("MP-WG-sedVpVs", "DIAGNOSTIC", "mean Vp/Vs of the shelf/slope sediment unit, top 1 km below the seafloor",
          "vpvs_mean top=1 (km below the seafloor; sediment unit only)",
          "3.52 (Zhu curve, mean over 0-1 km bsf); 3.6 (Au & Clowes, 1 km sediment layer on the oceanic plate off Vancouver Island: incoming, not wedge); 3.7-5.0 (harmonic log Vp / log Vs, 9 holes with dipole shear, 0.05-0.3 km bsf)",
          "bsf", "3.0-4.05 (-15/+15 % of 3.52)", "2.47-4.58 (-30/+30 %)", "default tolerances on the Zhu mean",
          f"{SRC['zhu']}; Au & Clowes 1984 GJI 79:85 (doi 10.1111/j.1365-246X.1984.tb01927.x); {logsrc}",
          "Zhu eq. 3 pdf p. 17; Au & Clowes printed p. 114 and Table 1; LogDB dsi*/sdt* files, W1 statistics W/derived/log_pooled.csv",
          "accepted manuscript + full text (scan) + data release", litrows("zhu2020", "auclowes1984", "ldeo_logdb"),
          "independent of v0.5.2", "medium",
          "Applies to the sediment unit only. Do not use it to cap crust-top Vp/Vs below the sediment or in the wedge body (brief caution; EXP-127: an over-slow wedge is as wrong as none). Zhu's curve was fitted on incoming Juan de Fuca sediment, not on the wedge; the logs reach 0.3 km at most. At 1 km cells a model can only carry this through cell averaging.",
          "vpvs_mean", "top=1", sv)
# 6. wedge Vp/Vs, N California (single published value)
sv = {}
for site in ("NCal slope (FS10D)", "NCal shelf (FS14D)"):
    r = O.loc[SITES[site][0]]
    sv[site] = (r.lat, r.lon, (1.8, 2.0, 1.71, 2.09), "Chen & McGuire wedge Vp/Vs 1.9 over the wedge (whole-wedge value used in location)")
add_prior("MP-WG-vpvsNC", "DIAGNOSTIC", "mean Vp/Vs of the accretionary wedge, Mendocino / Gorda margin",
          "vpvs_mean top=5 (km below the seafloor)", "1.9 (inside the wedge; 1.732 elsewhere)", "unknown (one value for the wedge volume)",
          "1.80-2.00 (-5/+5 %)", "1.71-2.09 (-10/+10 %)", "my choice: one location-model value, no spread published",
          SRC["chen"], "full text p. 3", "full text", litrows("chen2016"),
          "independent of v0.5.2", "low",
          "One value chosen to fit OBS S-P times in a location model, not a measured profile; datum and wedge geometry not given. It is lower than the sediment unit (MP-WG-sedVpVs) and is the only wedge-body S constraint read for N California.",
          "vpvs_mean", "top=5", sv)
# 7. interfaces and units for FMTOMO (CONTEXT)
add_prior("STR-WG-sed", "CONTEXT", "sediment thickness / sediment base (interface)", "manual",
          "deformation front: Oregon 3.49 km (Han), 3.1-3.2 km (Horning), Washington 3.18 km (Han); oceanic plate off Vancouver Island 1 km sediment layer (Au & Clowes model; incoming, not wedge); Eel River basin onshore up to 4 km (Beaudoin 1996, 1998); Oregon shelf sediment body (Vp < 2.2 km/s) about 1.5 km thick (Ashraf)",
          "bsf at the front (Han, Horning, Au & Clowes); surface onshore (Beaudoin); Ashraf model depth (to check)", "", "", "",
          "Han et al. 2016 JGR (doi 10.1002/2015JB012416); Horning et al. 2016 JGR (doi 10.1002/2016JB013228); Au & Clowes 1984 (doi 10.1111/j.1365-246X.1984.tb01927.x); Beaudoin et al. 1996 Geology (doi 10.1130/0091-7613(1996)024<0195:tfstsr>2.3.co;2); Beaudoin et al. 1998 JGR (doi 10.1029/98JB02231); Ashraf et al. 2025 JGR (doi 10.1029/2024JB029525)",
          "Han pdf p. 8 and p. 13; Horning pdf p. 9; Au & Clowes printed p. 114; Beaudoin 1996 pdf p. 2; Beaudoin 1998 pdf p. 3; Ashraf accepted manuscript pdf p. 9",
          "full text / accepted manuscript", litrows("han2016", "horning2016", "auclowes1984", "beaudoin199", "ashraf2025"),
          "independent", "medium",
          "Incoming-sediment thickness at the front sets the lower-slope sediment column; shelf sediment thickness (other than the Oregon shelf body and the onshore Eel River basin) was not found in what was read. Gulick et al. 1998 (Gorda/Mendocino accreting sediment) read as abstract only: no number.",
          "manual", "", {})
add_prior("STR-WG-backstop", "CONTEXT", "backstop velocity / landward edge of the wedge", "manual",
          "Franciscan upper 15 km Vp 3.8-5.2 km/s; Siletzia upper 15 km Vp 5-5.5 km/s; 5.5 km/s iso-velocity used as the backstop (Ashraf); Siletzia edge where the column overlies more than 3 km of Vp >= 5.5 km/s (Nolan)",
          "model depth (to check)", "", "", "",
          "Ashraf et al. 2025 JGR (doi 10.1029/2024JB029525); Nolan et al. 2026 Seismica (doi 10.26443/seismica.v2i4.1678)",
          "Ashraf accepted manuscript pdf p. 7, p. 11, p. 16; Nolan pdf p. 7-8", "accepted manuscript + full text", litrows("ashraf2025", "nolan2026"),
          "independent of v0.5.2", "medium", "Oregon (Ashraf, Nolan). No backstop velocity read for Vancouver Island, Washington or N California offshore.",
          "manual", "", {})
add_prior("CTX-WG-hypo1d", "CONTEXT", "published 1-D location models on the Washington margin", "manual",
          "Morton et al. 2023 FL1, FL2, OW3 Vp layers (SI Fig. S9, digitised); Vp/Vs and datum not given",
          "not stated (Hypoinverse model)", "", "", "",
          "Morton et al. 2023 JGR (doi 10.1029/2023JB026607)", "SI Fig. S9 (vector line read from the PDF)", "digitised supplement figure",
          litrows("morton2023"), "independent", "low", "Context only; not used in the S-delay calculation.", "manual", "", {})

with open(f"{W}/priors_wedge_rows.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(pd.read_csv("/wd1/mdenolle_data/paper_plan/distill/consolidate/priors_cascadia.csv", nrows=0).columns))
    w.writeheader(); w.writerows(cons)
pd.DataFrame(plug).to_csv(f"{W}/derived/priors_wedge_plugin.csv", index=False)
pd.DataFrame(checks).to_csv(f"{W}/derived/checks_wedge.csv", index=False)
with open(f"{W}/derived/w1_refs.bib", "w") as f:
    for _, r in LIT.drop_duplicates("doi").iterrows():
        if not r.doi:
            continue
        key = r.paper_key
        au = {"stone2018": "Stone", "trehu2018": "Trehu", "morton2023": "Morton", "hutchinson2023": "Hutchinson", "ldeo": "LogDB",
              "zhu2020": "Zhu", "horning2016": "Horning", "han2016": "Han", "auclowes1984": "Au", "chen2016": "Chen",
              "ashraf2025": "Ashraf", "nolan2026": "Nolan", "beaudoin1996": "Beaudoin", "beaudoin1998": "Beaudoin",
              "canales2023": "Canales", "gulick1998": "Gulick", "mccrory2012": "McCrory", "stephenson_ofr2025": "Stephenson"}
        a = next((v for k, v in au.items() if key.startswith(k)), key.rstrip("0123456789"))
        f.write(f"@article{{{key},\n  author = {{{a}, X.}},\n  year = {{{'' if key.startswith('ldeo') else ''.join(c for c in key if c.isdigit())[:4]}}},\n  doi = {{{r.doi}}}\n}}\n")
print(len(cons), "priors;", len(checks), "checks")
