"""W1 (PRIVATE run folder): build W/wedge_literature.csv.

Rows come from (1) the start-model literature CSVs at study/depth-fix 6780325c (copied, read 2026-12-05/06 from full
text or data releases by earlier sessions; verified flags kept), (2) downhole logs computed here from the LDEO LogDB
data releases (derived/log_pooled.csv, derived/vsp_889B.txt; w1_logstats.py), (3) numbers read here from full texts
(locators in source_location). Rows whose source was not read carry verified = 'not read' and no number.
Columns: the start-model CSV format plus segment, unit, method, lat, lon, dist_from_front_km, water_depth_km,
layer_bottom_km. dist_from_front_km: east-west distance from the deformation front polyline used by the v0.5.x plate
(catalog_v6/v6.2_staging/model_inputs/deformation_front.csv) at the row's latitude, positive landward.
"""
import csv
import math
import re

import numpy as np
import pandas as pd

W = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/W"
LIT = "/home/mdenolle/wt_depth_fix/workflow/10_tomography/start_model/literature"
FRONT = pd.read_csv("/wd1/mdenolle_data/catalog_v6/v6.2_staging/model_inputs/deformation_front.csv")
COLS = ["paper_key", "doi", "region", "layer_top_km", "vp_kms", "vs_kms", "vpvs", "datum", "source_location", "verified",
        "segment", "unit", "method", "lat", "lon", "dist_from_front_km", "water_depth_km", "layer_bottom_km"]


def front_dist(lat, lon):
    if lat is None or lon is None or (isinstance(lat, float) and math.isnan(lat)):
        return ""
    lon_df = float(np.interp(lat, FRONT.lat.values, FRONT.lon_df.values))
    return round((lon - lon_df) * 111.32 * math.cos(math.radians(lat)), 1)


def seg(lat):
    return "VI_Nootka" if lat >= 48.3 else "Washington" if lat >= 46.2 else "Oregon" if lat >= 42.0 else "N_California"


rows = []


def add(**k):
    r = {c: "" for c in COLS}
    r.update(k)
    if r["lat"] != "" and r["dist_from_front_km"] == "":
        r["dist_from_front_km"] = front_dist(float(r["lat"]), float(r["lon"]))
    rows.append(r)


# ---------------------------------------------------------------- (1) copied from the start-model literature CSVs
STONE_ZONES = {  # zone name in Stone 2018 Data Set S3 -> (segments, unit note)
    "NWashington_Trench": "VI_Nootka;Washington", "NWashington_Shelf": "VI_Nootka;Washington",
    "NWashington_Shore": "VI_Nootka;Washington", "SWashington_Trench": "Washington", "SWashington_Shelf": "Washington",
    "SWashington_Shore": "Washington", "Oregon_Trench": "Oregon;N_California", "Oregon_Shelf": "Oregon;N_California",
    "Oregon_Shore": "Oregon;N_California"}
src = pd.read_csv(f"{LIT}/jdf_forearc_models.csv", dtype=str, keep_default_na=False)
for _, s in src.iterrows():
    zone = s.region.split(":")[0]
    if s.paper_key == "stone2018" and zone in STONE_ZONES:
        add(paper_key=f"stone2018_{zone}", doi=s.doi, region=s.region, layer_top_km=s.layer_top_km, vp_kms=s.vp_kms,
            vs_kms=s.vs_kms, vpvs=s.vpvs, datum=s.datum,
            source_location=s.source_location + " | W1: copied from start_model/literature/jdf_forearc_models.csv "
            "(6780325c); 1D zone model derived by Stone et al. from the 2-D refraction models of Flueh et al. 1998 "
            "(lines SO10, SO12) and Gerdom et al. 2000 (profile 7); Vp/Vs 1.78 is ASSUMED by Stone (PNSN value), not "
            "measured; W1 uses the layer tops as depth below the seafloor (model top = 1.8-1.9 km/s sediment, no "
            "water layer): to check against Flueh 1998 / Gerdom 2000 (not read)",
            verified=s.verified, segment=STONE_ZONES[zone],
            unit="column layer (sediment, wedge and backstop not separated by the source)",
            method="refraction-derived 1D location model (Hypoinverse CRH)")
    if s.paper_key == "trehu2018" and s.region.startswith("OR3"):
        add(paper_key="trehu2018_OR3", doi=s.doi, region=s.region, layer_top_km=s.layer_top_km, vp_kms=s.vp_kms,
            vs_kms=s.vs_kms, vpvs=s.vpvs, datum=s.datum,
            source_location=s.source_location + " | W1: copied from jdf_forearc_models.csv; stations normalised to sea "
            "level with 2.5 km/s corrections (water filled with 2.5 km/s 'sediment'), so the top layer includes the "
            "water column; Vp/Vs 1.77 ASSUMED by the authors ('low for marine sediments')",
            verified=s.verified, segment="Oregon", unit="column layer (shelf; units not separated by the source)",
            method="1D column extracted from the 2-D controlled-source model (Gerdom et al. 2000)",
            lat=44.5, lon=-124.6)
    if s.paper_key in ("morton2023_FL1", "morton2023_FL2", "morton2023_OW3"):
        add(paper_key=s.paper_key, doi=s.doi, region=s.region, layer_top_km=s.layer_top_km, vp_kms=s.vp_kms,
            vs_kms=s.vs_kms, vpvs=s.vpvs, datum=s.datum,
            source_location=s.source_location + " | W1: copied; datum not stated by Morton (context only, not used in "
            "the S-delay calculation)", verified=s.verified,
            segment="Washington" if "FL" in s.paper_key else "Oregon",
            unit="column layer (units not separated by the source)", method="1D location model (Hypoinverse)")
src = pd.read_csv(f"{LIT}/nootka_explorer_models.csv", dtype=str, keep_default_na=False)
for _, s in src.iterrows():
    if s.paper_key == "hutchinson2023_seajade_start" and float(s.layer_top_km) <= 16:
        add(paper_key=s.paper_key, doi=s.doi, region=s.region, layer_top_km=s.layer_top_km, vp_kms=s.vp_kms,
            vs_kms=s.vs_kms, vpvs=s.vpvs, datum=s.datum,
            source_location=s.source_location + " | W1: copied from nootka_explorer_models.csv; regional 1D start "
            "model of the SeaJade OBS tomography (Nootka fault zone and shelf); Vp/Vs 1.73 ASSUMED by the authors; "
            "the 2.3 km/s layer from -1.64 to 4 km bsl spans water, sediment and wedge alike (interface 2.3 -> 3.96 "
            "km/s between 4 and 5 km bsl)", verified=s.verified, segment="VI_Nootka",
            unit="column node (units not separated by the source)", method="1D start model of OBS local-earthquake tomography")

# ---------------------------------------------------------------- (2) downhole logs (data releases, computed here)
LOGDOI = {"889A": "10.5281/zenodo.3945255", "889B": "10.5281/zenodo.3945257", "891C": "10.5281/zenodo.3945259",
          "1244E": "10.5281/zenodo.3948719", "1245E": "10.5281/zenodo.3948723", "1247B": "10.5281/zenodo.3948729",
          "1250F": "10.5281/zenodo.3948741", "1251H": "10.5281/zenodo.3948745", "U1325C": "10.5281/zenodo.3939465",
          "U1326D": "10.5281/zenodo.3939469", "U1327E": "10.5281/zenodo.3939476", "U1328C": "10.5281/zenodo.4627160"}
SITECH = {"889A": "ODP 146 IR 'Sites 889 and 890' 10.2973/odp.proc.ir.146-1.008.1994 (not read)",
          "889B": "ODP 146 IR 'Sites 889 and 890' 10.2973/odp.proc.ir.146-1.008.1994 (not read)",
          "U1327E": "Proc. IODP 311 'Site U1327' 10.2204/iodp.proc.311.105.2006 (not read)",
          "1250F": "ODP 204 IR 'Site 1250' 10.2973/odp.proc.ir.204.109.2003 (not read)"}
UNIT = {"889A": "slope sediment over accreted wedge sediment (lower slope, Cascadia accretionary prism)",
        "889B": "slope sediment over accreted wedge sediment (lower slope)",
        "U1325C": "slope basin sediment (lower slope, near the deformation front)",
        "U1326D": "accreted sediment, frontal ridge (lower slope)", "U1327E": "accreted wedge sediment (mid-slope, near Site 889)",
        "U1328C": "accreted wedge sediment (cold vent, mid-slope)", "1244E": "accreted wedge sediment (Hydrate Ridge east flank)",
        "1245E": "accreted wedge sediment (Hydrate Ridge west flank)", "1247B": "accreted wedge sediment (Hydrate Ridge west flank)",
        "1250F": "accreted wedge sediment (Hydrate Ridge summit)", "1251H": "slope basin sediment (east of Hydrate Ridge)",
        "891C": "frontal thrust ridge sediment (deformation front, Oregon)"}
P = pd.read_csv(f"{W}/derived/log_pooled.csv")
for _, p in P.iterrows():
    mbrf = float(re.match(r"([\d.]+)", p.seafloor).group(1))
    zb = p.zbin.split("-")
    v = dict(vp_kms=p["median"]) if p.kind == "Vp" else dict(vs_kms=p["median"])
    add(paper_key=f"ldeo_logdb_{p.hole}", doi=LOGDOI[p.hole],
        region=f"Hole {p.hole} ({'ODP Leg 146' if p.hole[0] == '8' else 'ODP Leg 204' if p.hole[0] == '1' else 'IODP Exp. 311'})",
        layer_top_km=round(p.z_lo / 1000, 4), layer_bottom_km=round(p.z_hi / 1000, 4), datum="bsf", **v,
        source_location=(f"LDEO LogDB standard processed ASCII (downloaded 2026-12-08 to /wd4/mdenolle_depthfix/W/papers/"
                         f"ldeo_*{p.hole}*); W1 statistic over {p.z_lo:.0f}-{p.z_hi:.0f} m WMSF (bin {p.zbin} m), n {p.n} "
                         f"samples: median {p['median']}, p10 {p.p10}, p90 {p.p90}, harmonic mean {p.harmonic} km/s; "
                         f"{'sonic Vp (VP1/VCO/VELP)' if p.kind == 'Vp' else 'dipole shear VS1+VS2 pooled (Stoneley VST excluded)'}; "
                         f"site chapter {SITECH.get(p.hole, 'not read')}"),
        verified="yes (computed here from the data release)", segment=seg(p.lat), unit=UNIT[p.hole],
        method="wireline sonic log" if p.kind == "Vp" else "wireline dipole shear log",
        lat=p.lat, lon=p.lon, water_depth_km=round(mbrf / 1000, 4))
vsp = open(f"{W}/derived/vsp_889B.txt").read().split()
add(paper_key="ldeo_logdb_889B_vsp", doi=LOGDOI["889B"], region="Hole 889B (ODP Leg 146) WST check shots",
    layer_top_km=0.126, layer_bottom_km=0.243, vp_kms=float(vsp[-1]), datum="bsf",
    source_location="LDEO LogDB 889B VSP ASCII (146-889B_wst-stacks-summary.txt, 23 one-way transit times 126-243 mbsf); "
    "W1 least-squares interval velocity dz/dt", verified="yes (computed here from the data release)", segment="VI_Nootka",
    unit="slope sediment over accreted wedge sediment", method="VSP check shots", lat=48.6975, lon=-126.8732,
    water_depth_km=1.327)

# ---------------------------------------------------------------- (3) read here (or by the 12-05/06 sessions) from full text
ZHU = "10.1029/2019JB019239"
for z in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0):
    g = 6.672 * math.exp(-7.299 * z) + 2.728 * math.exp(-0.09 * z)
    add(paper_key="zhu2020", doi=ZHU, region="Cascadia Basin incoming sediments, 2012 Ridge-to-Trench OBS lines (WA, N OR, central OR)",
        layer_top_km=z, vpvs=round(g, 3), datum="bsf",
        source_location="accepted manuscript (NSF PAR 10173988) eq. 3, pdf p. 17 (interval Vp/Vs compaction curve, z km "
        "below seafloor; Vp/Vs evaluated here at the listed depth); also gamma_avg = 19.36 exp(-2.96 z) + 3.03 (eq. 2, p. 11). "
        "The conclusions (pdf p. 26) print 6.658/7.326/2.741/0.094 and 10.36: TO CHECK against the version of record "
        "(not read). Sites ~8-25 km and more seaward of the deformation front; valid within the sediment column (to ~3.5 km)",
        verified="yes (accepted manuscript); version of record not read", segment="Washington;Oregon",
        unit="incoming sediment (Cascadia Basin), seaward of the front", method="PS-converted waves (OBS + MCS shots)")
add(paper_key="horning2016", doi="10.1002/2016JB013228", region="JdF plate, Oregon OBS transect (incoming)", layer_top_km=0.0,
    vp_kms=1.7, datum="bsf", source_location="HAL full text (v6.2 literature table R38), pdf p. 9: sediment Vp ~1.7 km/s at "
    "the seafloor with a vertical gradient of 0.6 s-1", verified="yes (full text, read 2026-12-05; page checked 2026-12-08)",
    segment="Oregon", unit="incoming sediment", method="OBS refraction tomography")
add(paper_key="horning2016", doi="10.1002/2016JB013228", region="JdF plate, Oregon OBS transect, at the trench", layer_top_km=0.0,
    layer_bottom_km="3.1-3.2", datum="bsf", source_location="pdf p. 9: sediment 3.1-3.2 km thick at the trench (INTERFACE: sediment base)",
    verified="yes (full text)", segment="Oregon", unit="incoming sediment (interface)", method="OBS refraction tomography")
add(paper_key="han2016", doi="10.1002/2015JB012416", region="Oregon transect at the deformation front (44.6N)", layer_top_km=0.0,
    layer_bottom_km=3.49, datum="bsf", source_location="HAL full text pdf p. 8: sediment ~2430 ms TWTT (~3490 m) at the "
    "deformation front (INTERFACE: sediment base / top of oceanic crust)", verified="yes (full text)", segment="Oregon",
    unit="incoming sediment (interface)", method="MCS reflection", lat=44.6, lon=-125.35)
add(paper_key="han2016", doi="10.1002/2015JB012416", region="Washington transect at the deformation front (47.4N)", layer_top_km=0.0,
    layer_bottom_km=3.18, datum="bsf", source_location="pdf p. 13: ~3180 m at the deformation front (INTERFACE: sediment base)",
    verified="yes (full text)", segment="Washington", unit="incoming sediment (interface)", method="MCS reflection",
    lat=47.4, lon=-125.9)
add(paper_key="auclowes1984", doi="10.1111/j.1365-246X.1984.tb01927.x", region="JdF plate near the Nootka fault zone, 3 OBS sites (incoming)",
    layer_top_km=0.0, layer_bottom_km=1.0, vp_kms=1.8, vs_kms=0.5, vpvs=3.6, datum="bsf",
    source_location="scan (OUP), printed p. 114 (pdf p. 10): sediment Vp 1.8 km/s (after Davis et al. 1976), Poisson ~0.45 "
    "-> Vs 0.5 km/s, constant, 1.0 km thick (modelling assumption for synthetics); Table 1 (pdf p. 8): sediment Poisson "
    "0.45-0.46 (Vp/Vs 3.3-3.7 computed here); vpvs 3.6 = 1.8/0.5", verified="yes (full text scan, OCR)",
    segment="VI_Nootka", unit="incoming sediment", method="OBS PSS converted waves")
add(paper_key="chen2016", doi="10.1016/j.epsl.2016.08.022", region="Mendocino triple junction OBS array (CI 2012-13, FS/G stations)",
    vpvs=1.9, datum="unknown", source_location="full text p. 3 (pdf p. 3): Vp/Vs 1.9 within the accretionary wedge, 1.732 "
    "elsewhere, required to match OBS S-P times (Fig. S2, SI not read); wedge extent and Vp (3-D model of Hole et al. 2000) "
    "in SI Figs. S3-S4 (not read); events beneath the wedge 1-4 km shallower than with uniform 1.73",
    verified="yes (full text, read 2026-12-06; page checked 2026-12-08)", segment="N_California",
    unit="wedge body (whole wedge, one value)", method="S-P fit in tomoDD relocation")
ASH = "10.1029/2024JB029525"
for top, vp, unit, loc in [
        ("", "2-5", "shelf/slope sediment (undisturbed and deformed)", "pdf p. 9: offshore sediments (undisturbed and deformed) Vp 2-5 km/s along all profiles"),
        ("0", "<2.2", "shelf sediment body", "pdf p. 9: northern section, sediment body Vp < 2.2 km/s, ~1.5 km thick and ~50 km wide (Fig. 4a; depth datum of the model not checked)"),
        ("", "2-5.5", "wedge body (starting model)", "pdf p. 7: initial model Vp 2 to 5.5 km/s in the accretionary prism, > 5.5 in Siletz (after Gerdom 2000, Parsons 1999)"),
        ("0-15", "3.8-5.2", "backstop (Franciscan)", "pdf p. 11: upper 15 km of the Franciscan terrane Vp 3.8-5.2 km/s"),
        ("0-15", "5-5.5", "backstop (Siletzia)", "pdf p. 11: upper 15 km of the Siletz terrane Vp 5-5.5 km/s; 5.5 km/s iso-surface used as backstop (INTERFACE) pdf p. 16; backstops at 43.3-43.45N (surfacing) and 43.1-43.2N")]:
    add(paper_key="ashraf2025", doi=ASH, region="south-central Cascadia margin (southern Oregon, ~43.1-43.45N named in text)",
        layer_top_km=top, vp_kms=vp, datum="to check (model depth; figures not digitised)",
        source_location="NSF PAR accepted manuscript 10572287, " + loc, verified="yes (accepted manuscript); depths to check",
        segment="Oregon", unit=unit, method="3-D P traveltime tomography (shore-crossing wide-angle, CASIE21 shots)")
add(paper_key="nolan2026", doi="10.26443/seismica.v2i4.1678", region="central Oregon forearc 43.6-45.2N",
    vp_kms=">=5.5", datum="to check", source_location="full text pdf p. 7: Siletzia edge taken where the column overlies > 3 km of Vp >= 5.5 km/s "
    "(terrane boundary / backstop, INTERFACE); pdf p. 8: low velocities in the upper 3-5 km of the overriding plate or accretionary "
    "wedge, 0.5-1 km/s below the surroundings (Fig. S2, not read)", verified="yes (full text)", segment="Oregon",
    unit="backstop (Siletzia) / wedge", method="3-D P traveltime tomography (margin-crossing)")
for key, doi, pg in [("beaudoin1996", "10.1130/0091-7613(1996)024<0195:tfstsr>2.3.co;2", "pdf p. 2"),
                     ("beaudoin1998", "10.1029/98JB02231", "pdf p. 3")]:
    add(paper_key=key, doi=doi, region="Eel River basin, onshore north coastal California (Mendocino triple junction)",
        layer_top_km=0.0, layer_bottom_km="<=4", datum="surface (onshore)",
        source_location=f"{pg}: 'Onshore, the Eel River basin consists of up to 4 km of Miocene and younger sedimentary rocks' "
        "on Coastal and Central belt Franciscan (INTERFACE: basin base; statement cites Clarke 1992, not read); no offshore "
        "velocities in either paper", verified="yes (full text)", segment="N_California",
        unit="forearc basin sediment over Franciscan backstop (interface)", method="geology summary in a refraction paper")
add(paper_key="canales2023", doi="10.1785/0220230010", region="CASIE21-OBS, 10 margin-crossing profiles, N Vancouver Island to S Oregon",
    source_location="NSF PAR accepted manuscript 10458402: data-set paper; no velocity model and no velocity number; PSS and PPS "
    "converted arrivals recorded (pdf p. 10) 'will help constrain the Vs structure of the incoming and accreted sediments' "
    "(future work). No extracted number.", verified="yes (full text); no number",
    segment="VI_Nootka;Washington;Oregon", unit="(none)", method="data release (controlled-source OBS)")
add(paper_key="gulick1998", doi="10.1029/98jb02526", region="southern Cascadia margin north of the MTJ",
    layer_bottom_km="to check", datum="bsf", source_location="ABSTRACT ONLY (OpenAlex, v6.2 literature table R41): "
    "250-600 m of sediment subducting, 1500-3200 m accreting; full text not read -> frames only, no number used",
    verified="no (abstract only)", segment="N_California", unit="incoming / accreting sediment (interface)",
    method="MCS reflection")
add(paper_key="mccrory2012", doi="10.3133/ds633", region="Juan de Fuca slab top grid (USGS DS 633; paper 10.1029/2012JB009407)",
    datum="bsl", source_location="data release (modelled slab XYZ grid, in catalog_v6/v6.2_staging/model_inputs/mccrory2012); "
    "read per station through the v0.5.2 plate file (plate_top_slab_km): the WEDGE BASE (plate interface) depth in "
    "s_delay_by_station.csv", verified="yes (data release, used in the v0.5.x plate)", segment="VI_Nootka;Washington;Oregon;N_California",
    unit="wedge base (plate interface, INTERFACE)", method="compiled slab model")
add(paper_key="stephenson_ofr2025", doi="10.3133/ofr20251045", region="USGS Cascadia CVM v1.7",
    source_location="full text p. 13: offshore portions assigned from active-source studies published 1994-2002 "
    "(Stephenson 2007 compilation); not used for numbers (secondary compilation)", verified="yes (full text); no number used",
    segment="VI_Nootka;Washington;Oregon;N_California", unit="(compiled model)", method="compiled 3-D model")
NOTREAD = [
    ("yuan1994", "10.1029/93jb03203", "VI_Nootka", "wedge sediment velocities and porosities, Vancouver Island margin (MCS/refraction)", "publisher 403 from this server and from the fetch tool"),
    ("spence1985", "10.1029/jb090ib08p06754", "VI_Nootka", "VISP line I across the margin (origin of the SeaJade start model)", "publisher 403"),
    ("hyndman1990", "10.1139/e90-030", "VI_Nootka", "Vancouver Island margin seismic structure", "paywalled (CJES)"),
    ("drew1990", "10.4095/129021", "VI_Nootka", "GSC re-interpretation of VISP line I", "NRCan repository bitstream not reached in time"),
    ("dash2011", "10.1111/j.1365-246x.2011.05215.x", "VI_Nootka", "P and S velocity of slope sediments (OBS, IODP 311 area)", "OUP page 404 / paywall"),
    ("flueh1998", "10.1016/s0040-1951(98)00091-2", "Washington", "ORWELL lines SO10/SO12 (source of Stone WA models)", "Elsevier 403"),
    ("parsons1998", "10.1130/0091-7613(1998)026<0199:anvitc>2.3.co;2", "Washington", "Washington margin refraction", "not attempted (time)"),
    ("gerdom2000", "10.1016/s0040-1951(00)00190-6", "Oregon", "Oregon margin profile 7 (source of Stone OR and Trehu OR3)", "Elsevier 403"),
    ("trehu1994", "10.1126/science.266.5183.237", "Oregon", "Cascadia forearc crustal architecture (Siletzia backstop)", "not attempted (time)"),
    ("trehu2001", "10.1029/2000jb900390", "Oregon", "Hydrate Ridge seismic velocities (top 0.5 km)", "not attempted (time)"),
    ("hole2000", "10.1130/0091-7613(2000)028<1111:veotns>2.3.co;2", "N_California", "MTJ 3-D Vp (used by Chen & McGuire 2016)", "not attempted (time)"),
    ("clarke1992", "10.1306/bdff87ae-1718-11d7-8645000102c1865d", "N_California", "Eel River basin geology and thickness", "not attempted (time)")]
for key, doi, sg, what, why in NOTREAD:
    add(paper_key=key, doi=doi, region=what, source_location=f"NOT READ ({why}); no number taken", verified="not read",
        segment=sg, unit="(not read)", method="")

with open(f"{W}/wedge_literature.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=COLS)
    w.writeheader()
    w.writerows(rows)
print(len(rows), "rows;", pd.DataFrame(rows).groupby("paper_key").size().to_string())
