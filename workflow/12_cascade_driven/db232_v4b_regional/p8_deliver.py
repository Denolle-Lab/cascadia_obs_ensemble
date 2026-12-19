"""Delivery folder of the regional relocation: one table, the station terms, a README."""
from p0 import *
import shutil
D=pd.read_parquet(PR+"relocated.parquet"); z=pd.read_parquet(PR+"loc/final.parquet",columns=["grp","ID","time"]).rename(columns=dict(grp="reg",ID="event_ID",time="n_time")); n0=len(D); D=D.merge(z,on=["reg","event_ID"],how="left"); assert len(D)==n0; V=PR+"v4B_regional_relocation/"; os.makedirs(V+"station_terms",exist_ok=True); N={"AX":"Axial","NK":"Nootka","GO":"Mendocino"}
o=pd.DataFrame(dict(event_id_v4B=D.event_ID,region=D.reg.map(N),time_v4B=D.time.astype(str),latitude_v4B=D.lat.round(5),longitude_v4B=D.lon.round(5),magnitude_v4B=D.mag,time=D.n_time.astype(str).where(D.n_time.notna(),""),latitude=D.n_lat.round(5),longitude=D.n_lon.round(5),depth_km_not_resolved=D.n_dep.round(2),velocity_model=D.reg.map(MODEL),n_P=D.nP.astype(int),n_S=D.nS.astype(int),rms_s=D.rms.round(3),azimuthal_gap_deg=D.gap,share_of_picks_with_term=D.share.round(2),km_to_nearest_anchor_event=D.near.round(1),anchor_event=D.anchor,located=D.located,in_reach=D.in_reach,recommended=D.use)).sort_values(["region","time_v4B"]); o.to_csv(V+"v4B_regional_relocation.csv",index=False)
for r in REGS: t=pd.read_csv(PR+f"terms/final_{r}.csv").rename(columns={"sta":"station","n":"observations","T":"term_s","med":"median_residual_s"}); t.round(4).to_csv(V+f"station_terms/station_terms_{N[r]}.csv",index=False)
g=o.groupby("region")[["located","in_reach","recommended"]].sum(); g.insert(0,"events",o.groupby("region").size()); print(g); print(o.columns.tolist())
tab="\n".join(f"| {r} | {MODEL[k]} | {g.events[r]:,} | {g.located[r]:,} | {g.in_reach[r]:,} | {g.recommended[r]:,} |" for k,r in N.items())
open(V+"README.md","w").write(f"""# Regional relocation of catalog v4B: Axial, Nootka, Mendocino
Supplementary data. The catalog of the paper stays v4B; this file does not replace it. Map view only.

- Events: v4B earthquakes in three boxes (Axial 45.7-46.2 N, 130.3-129.7 W; Nootka 48.4-50.2 N, 130.0-126.2 W; Mendocino 39.9-41.0 N, 125.1-123.3 W). Airgun shots and other non-earthquakes are left out.
- Method: NonLinLoc, v4B picks, one 3-D velocity model per region (the one that did best there), 1 km travel-time grids.
- Station terms: from v4B events found in a published catalog, held at the published epicentre and depth. Axial: cabled-array double-difference catalog (Axial MLDD v202112.2). Nootka: Hutchinson et al. 2023. Mendocino: Gong and Lee 2025.

| region | model | events | located | in reach | recommended |
|---|---|---|---|---|---|
{tab}

- in_reach: located, at least 80 % of the picks at stations with a term, and an anchor event within 5 km (Axial), 50 km (Nootka) or 30 km (Mendocino).
- recommended: in reach and, at Mendocino, west of 124.6 W (v4B longitude). East of that line the v4B position agrees better with two catalogs that were not used here, so use v4B there. The line was chosen after seeing that comparison.
- depth_km_not_resolved: written for completeness. Do not interpret it.
- Positions inherit any shift of the published catalog used for the station terms.
- Velocity models v0.5.2 and v0.5.3-B: see the velocity-model table of the paper.
- Made 2026-12-19.
""")
os.makedirs(PR+"zip",exist_ok=True); z=shutil.make_archive(PR+"zip/v4B_regional_relocation","zip",PR,"v4B_regional_relocation"); print(z,os.path.getsize(z)/1e6,"MB")
