# Blanco bends gate (D-B118, test 2): pre-registration rules

Finalised Mon Nov 30 06:50:48 PST 2026 (clock read with `date`) by the finalising stage of the D-B118 workflow, worktree
/home/mdenolle/wt_blanco, branch science/ngeo-blanco-bends (from science/q1-slip-style 7fe62ca1). Draft:
RULES_draft.md (Mon Nov 30 06:18 PST 2026), kept for the record; this file replaces it.

Status: BINDING from the commit that adds this file. Any later change is entered in section 17 with the time from
`date` and the word "post-hoc", and the report lists every such entry. No test statistic, paired offset, swarm share,
family type or class label of any test unit has been computed or looked at while writing the draft or this file
(section 2 lists everything that was seen, by anyone). The only seismicity quantities computed before this commit are
counts (events per bin per control), positions (location check against Zhou et al. 2024) and the region-level swarm
share already in regions_zbz.csv.

Code before this commit (label-free): workflow/11_paper_plan/ngeo_blanco_prereg_geom.py (geometry),
ngeo_blanco_prereg_inventory.py (counts, stations, Mc, ComCat tensors), ngeo_blanco_common.py (class maps, event
sets, controls, circular shift), ngeo_blanco_prereg_final.py (eligibility per control, valid configurations, arc
length, location check, published extents). Small tables: data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry/.
Large files: /wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/prereg/.

---------------------------------------------------------------------------------------------------------------------

## 1. Question and hypotheses

Question (D-B118, test 2): on the Blanco transform, is earthquake release swarmier in releasing step-overs
(pull-apart basins and intra-transform spreading centres at right steps of this right-lateral fault) than on the
strike-slip stretches between them?

* H1: releasing units have a higher swarm share (Q1 metric M1) than non-releasing units.
* H0: swarm share does not depend on the class beyond what the along-strike structure of the fault produces (tested
  by moving the class pattern along strike, section 6).
* Direction fixed in advance: one-sided, releasing > non-releasing.
* The hypothesis was formed after the Q1 segment-level contrast (Blanco about 20 % swarms, Mendocino about 1 %). That
  contrast is not part of this test. The test is the along-strike contrast within the Blanco.
* This is a confirmatory re-test, not a blind first look. The direction of H1 is already in the Science Advances
  draft from catalog v4 and v5.1 strand numbers, and Journeau et al. (2026) report more earthquakes and bursts at the
  Blanco step-overs (sections 2 and 11). A PASS shows that the contrast holds on catalog v6.1 under pre-fixed geometry,
  a spatial null, rate adjustment, completeness and coverage controls. It does not make the hypothesis out-of-sample.
* A PASS cannot separate lower fault-normal stress (clamping) from fluid or magmatic explanations (section 10.3).

## 2. What has already been seen (bias register)

By the PI and the coordinator (stated as a limitation in the report and in any manuscript Methods):
1. Q1 segment-level results (report_q1.html, RESUME.md): BL swarm share about 25 %, hot group 18.3-29.2 %, cold group
   0.7-2.8 %, MFZ and Gorda plate low. The Q1 report maps, which colour 0.2 degree cells along the Blanco by swarm
   share. The PI and the coordinator have therefore seen the along-strike pattern at 0.2 degree resolution.
2. Earlier strand and segment numbers from catalogs v4 and v5.1 (workflow/06_analysis/v4_clusters_zbz_report.py,
   v51_struct_text.py, v51_interp_tables.py, v51_interp_report.py; paper_sciadv/main.tex lines 186-195, 227-228,
   318-322, 340; DECISIONS.md D-B048; workflow/05_magnitude/mag_converged_paper.py): West Blanco strand into the EBD
   45 % of events above Mc in swarms; Surveyor, the strand near the JdF ridge end and the Cascadia Depression normal
   fault 33-35 %; the 1 June 2015 West Blanco swarm (755 events over 64 days in v5.1).
3. The public 3D atlas (v6.1, gh-pages) shows the v6.1 clustering.
4. Clustering validation list (v51_clusters_zbz.py KNOWN): 2015-06-01 Blanco triplet and 2012 Blanco events expected
   "swarm or multiplet".
5. Depth comparison against Lange et al. (2026) by Blanco segment: our depths deeper on the Blanco Ridge and GD.

By the drafting stage (Mon Nov 30 05:58-06:18 PST 2026):
6. Read Q1 RESUME.md and Q1 code. Did not open events_q1_v61.parquet contents (only schema and row count 171,997), Q1
   cells tables, Q1 figures or report_q1.html.
7. Read regions_zbz.csv of the v6.1 clustering: region BL 9,105 analysis-set events, Mc 1.75, pct_swarm 23.9, 100
   swarm families (region level). This value is the power-simulation base rate s0 (section 7).
8. Found the item 2 statements by text search before fixing the class rule.
9. Event counts per 5 km bin and class (section 15). The densest bin (260-265 km, 791 primary events) lies in the EBD
   zone; R bins hold more events per bin than N bins.
10. ComCat moment-tensor classes per zone (section 4.5), used as a geometry cue.
11. Literature with swarm statements on Blanco sub-segments: Ren et al. (2023) "Most of the local events at the EBD
    occur in swarms" (2-3 Oct 2012); Kuna et al. (2019) mantle swarms on the Blanco Ridge; Journeau et al. (2026)
    bursts at step-overs and on the Blanco Ridge.

By this finalising stage (Mon Nov 30 06:34 PST 2026 to the commit time):
12. Read the reviewer report (R1-R12 and recommendations), which quotes counts only (bin 260-265: 794 events in all
    years; R bins 214 events per bin on average, N bins 92) and no swarm values.
13. Read full texts of Braunmiller & Nabelek (2008), Ren et al. (2023) and Dziak et al. (1996). Dziak et al. (1996)
    report a T-wave earthquake swarm at the EBD in January 1994 (seismicity; prior knowledge that the EBD hosts
    swarms). Embley & Wilson (1992) is closed access and was not read; it is coded from the three texts that cite it.
    Journeau et al. (2026): abstract and the Figure 1 caption (catalog repository page) only.
14. Computed label-free inventories (ngeo_blanco_prereg_final.py): events per bin for every control, eligible R and N
    bins per control, valid circular-shift configurations of the primary, arc length, and the along-strike location
    difference to Zhou et al. (2024) for 2,051 common events (positions only). No cls, family_type, family_id or swarm
    column of any table was read.
15. Chose option (a) of reviewer item R1 (section 4.2). The choice follows the coding table. It removes the EBD, the
    zone with the densest bin and with published swarm reports (items 11, 13), from the primary contrast; EBD-as-R and
    EBD-as-N are reported (section 4.4), and option (b) is evaluated and reported as an alternative verdict.
16. The PI's confirmation was not obtained before this commit (section 4.2, PI record). The PI has seen the Q1 0.2
    degree cells along the Blanco (item 1), so any PI confirmation of the class rule would not be blind.

## 3. Data (read only)

| input | path | md5 |
|---|---|---|
| catalog v6.1 | /wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv | 1cd909b59cb8493bc823ad60a07fbcde |
| clustering v6.1, events | /wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters/events_zbz_v61.csv.gz | cb071b1d9f44afebdea9236829befe84 |
| clustering v6.1, families | .../clusters/families_zbz_v61.csv | 63834d48877603628f5d571ef2709b7b |
| clustering v6.1, regions | .../clusters/regions_zbz.csv | recorded at run time |
| clustering variants (12) | .../clusters/variants/events_<v>.csv.gz, families_<v>.csv | recorded at run time |
| Q1 time-shuffle swarm IDs (100 catalogs) | /wd1/mdenolle_data/paper_plan/q1_slip_style/nulls/tshuf_swarm_ids.parquet | 74e8cc8c3806b500892c39d99e3e29d6 |
| Q1 magnitude-shuffle swarm IDs (200 draws) | .../q1_slip_style/nulls/mshuf_swarm_ids.parquet | f6039f8be0d72266df276f2cf1f9c9a6 |
| Q1 uniform-Mc reclustering | .../q1_slip_style/nulls/recluster_mcu/events.csv.gz, families.csv | 31477c299a6d75e3d362ad49e93418c2 (events) |
| Q1 event table (secondary S8 only) | /wd1/mdenolle_data/paper_plan/q1_slip_style/tables/events_q1_v61.parquet | 6e548ba3ee74e142738834ffddcdbfaf |
| segments v6.1 (S8 MFZ) | /wd1/mdenolle_data/paper_plan/v6.1/events_segments_v61.parquet | recorded at run time |
| Mc map v6.1 | /wd1/mdenolle_data/magnitude_converged/mc_maps_v61/mc_grid.csv | recorded at run time |
| catalog v6.0 + clustering (C24) | /wd1/mdenolle_data/catalog_v6/v6.0/cascadia_catalog_v6.0.csv, v6.0_analysis/clusters | recorded at run time |
| plate boundaries v2 (adopted) | data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv | 4c2797e9920fc416ef002ebadfd68b10 |
| GMRT tile (Blanco box) | /wd1/mdenolle_data/reloc_v5/topo/gmrt/gmrt_-130.6_-126.6_42.6_45.3_med.nc | 9145fd1d13d7d2c0301596b44207fbb1 |
| MAPRIDGES v2602 transform strands | /wd1/mdenolle_data/external_geo/pbv2_mapridges/MAPRIDGESv2602_TF.gpkg | 716b62a44236aab4bb3155be229a1af3 |
| ComCat moment tensors | /home/mdenolle/wt_figs2/data/focal/comcat_mt.csv | a244bb6faf1f7e7e34a9656369ce2aa9 |
| stations | data/station_coverage_review_2026-09-30.csv | recorded at run time |
| Zhou et al. (2024) catalog 2012-2013 (location check) | /wd1/mdenolle_data/external_geo/pbv2_zhou2024_blanco/Blanco_EQ_2012to2013.csv | 85fc998ce2e11c6385c0eff45554e1af |
| literature PDFs (coding table) | /wd1/mdenolle_data/external_geo/ngeo_blanco_literature/ (B&N 2008, Ren 2023, Dziak 1996) | 00211b1e..., f7bef8c9..., d98933af... (PROVENANCE.csv) |

No new data download. The three literature PDFs are public copies, recorded in PROVENANCE.csv (06:36-06:37 PST).
Datums: depth in km below sea level; s and u in km in the BL frame; times UTC.

## 4. Geometry, classes and units (no seismicity labels)

### 4.1 Along-strike frame

* Frame: pbv2_common.SECTIONS["BL"] (azimuthal equidistant, WGS84): p0 (-126.60, 43.00) at the Gorda Ridge corner,
  p1 (-130.45, 44.52); s = km along the straight line p0 -> p1 (westward), u = km across, positive north.
* The task asks for distance along the v2 trace. We use s on the straight frame line, as drafted. Check
  (arc_vs_s.csv): arc length along the non-step v2 sections exceeds s by at most 0.86 km over 0-351.64 km, and the
  difference changes by at most 0.026 km within any 5 km bin, so bin membership is the same to within 0.03 km. An arc
  length through the two step connectors would add their across-strike lengths, 11.8 km at s = 190 and 0.4 km at
  s = 235; s does not count these, so the steps do not stretch the along-strike axis.
* v2 trace: s = 0 to L = 351.64 km (Cleft corner); step-overs at s = 190 km (Cascadia Depression) and 235 km. The v2
  trace was fitted to v6.1 epicentres (D-B116/D-B117) and is used only for s, the across-strike window and the
  bathymetric band, never for the classes.

### 4.2 Class rule (reviewer R1) and coding table

Coding rule. For each named depression and source: YES if the source calls the depression a pull-apart basin, an
extensional basin or step-over, or an intra-transform spreading centre on the basis of morphology or mechanisms; NO if
it calls it a transform, strike-slip or transfer segment, or says it is neither pull-apart nor spreading; NOT
ADDRESSED otherwise. Statements based on seismicity rate, bursts or swarms do not count. A source whose class
statement cannot be shown to rest on morphology or mechanisms (rather than on its own seismicity) is listed but not
counted.

Counted sources: Embley & Wilson (1992) (morphology; coded from the texts that cite it, see note), Braunmiller &
Nabelek (2008) (B&N; regional moment tensors and morphology), Ren et al. (2023) (local OBS mechanisms, morphology).
Listed, not counted: Journeau et al. (2026) (its step-over result is a seismicity result and the basis of its
step-over list is not in the text we could read); Dziak et al. (1996) (restates Embley & Wilson for the EBD; the
paper reports a swarm).

| basin | source | verbatim quote | where | basis | code |
|---|---|---|---|---|---|
| GD | E&W 1992 | "The smaller Gorda, Surveyor, and East Blanco depressions appear to be oceanic analogs to pull-apart structures found along divergent continental wrench-fault systems [Embley and Wilson, 1992]." (quoted by B&N) | B&N 2008 para 3, p. 2 | morphology | YES |
| GD | B&N 2008 | "The eastern segment from Gorda Ridge to Gorda Depression is a pull-apart basin." / "The basin, based on its overall rhomb-shaped geometry, appears to be a mature pull-apart" / "The T axes are oriented about 245-260 obliquely to the plate motion direction." | abstract p. 1; section 3.5.1 para 40, pp. 16-18 | morphology + mechanisms | YES |
| GD | Ren 2023 | "extensional strike-slip and normal faulting dominate this region, which is consistent with previous indications that the GD shows features of a pull-apart basin (Embley & Wilson, 1992)" / "suggest the CAS and GD are intra-transform spreading centers" | section 5.1.1, p. 8; section 6 (Conclusions) item 5, p. 16 | mechanisms + morphology | YES |
| GD | Journeau 2026 | "The four step-over of BTF (EBD, SUD, CAD, and GD) are highlighted with gray rectangles." | Figure 1 caption (catalog repository page) | not stated | YES, not counted |
| CAS | E&W 1992 | "Basement doming inferred from seismic reflection data indicates active seafloor spreading [DeCharon, 1989; Embley and Wilson, 1992]." (B&N) / "Seismic reflection data revealed the presence of igneous intrusions within the sediments, suggesting the CAS is an intra-transform spreading center (Embley & Wilson, 1992)." (Ren) | B&N para 3, p. 2; Ren section 2, p. 4 | morphology, reflection seismics | YES |
| CAS | B&N 2008 | "Interpretation of Cascadia Depression as spreading ridge is supported by plate motion parallel normal faulting T axes." | abstract p. 1; section 3.5.3 para 47, pp. 18-19 | mechanisms + morphology | YES |
| CAS | Ren 2023 | "we also observe normal faulting dominating the axis of the CAS (Figure 6), supporting it is a spreading segment" | section 5.1.2, p. 9 | mechanisms | YES |
| CAS | Journeau 2026 | "CAD" among "The four step-over of BTF" | Figure 1 caption | not stated | YES, not counted |
| SUR | E&W 1992 | as for GD (B&N para 3) | B&N 2008 para 3, p. 2 | morphology | YES |
| SUR | B&N 2008 | "A short transform connects to the pull-apart Surveyor Depression." / "T axis orientations in the Surveyor Depression are consistent with structural lineaments within the basin and indicate pull-apart deformation." | abstract p. 1; section 3.5.3 para 46, p. 18 | mechanisms + morphology | YES |
| SUR | Ren 2023 | "three extensional basins (SUR, CAS, and GD) showing features resembling continental pull-apart basins" / "The SUR seems like a small pull-apart basin, as the northern and southern walls are discernible from seafloor morphology" / but "the SUR does not show typic seismological pull-apart features as no extensional faulting occurred within the central basin and instead reverse faulting is notable" | section 5, p. 7; section 2, p. 4; section 5.1.3, p. 11 | morphology YES, mechanisms NO | YES (morphology) |
| SUR | Journeau 2026 | "SUD" among the four step-overs | Figure 1 caption | not stated | YES, not counted |
| EBD | E&W 1992 | as for GD (B&N para 3); "The East Blanco Depression, a pull-apart basin in the western third of the BTFZ (Figure 1), exhibits extensional fabric oblique to the trend of the strike-slip fault segments." (Dziak et al. 1996, citing E&W) | B&N para 3; Dziak 1996 p. 873 | morphology | YES |
| EBD | B&N 2008 | "The basins are the pull-apart East Blanco Depression centered near 129.6W and the West Blanco Depression (WBD)" / "Seismic slip in extensional areas, the Gorda, Surveyor, Cascadia, and East Blanco depressions, accounts for only up to about 15% of plate motions" / same segment: "Observed earthquakes are shallow (4-6 km centroids), have strike-slip mechanisms" | section 3.5.4 para 48, p. 19; para 55, p. 20 | morphology (after E&W); B&N's own mechanisms in this segment are strike-slip | YES (morphology, not independent of E&W) |
| EBD | Ren 2023 | "our local seismicity catalog suggests dividing the BTFS into five strike-slip or transfer segments (i.e., WBD, EBD, SUR, BR, and GT)" / "the SUR and EBD are short segments and comparable to non-transform offsets" / "neither EBD nor SUR is corresponding to the formation of oceanic crust"; the EBD is not among the "three extensional basins (SUR, CAS, and GD)" | section 5, p. 7; section 5.1.3, pp. 10-11; section 6 item 5, p. 16 | mechanisms (strike-slip definition) + seismicity location | NO |
| EBD | Journeau 2026 | "EBD" among the four step-overs | Figure 1 caption | not stated | YES, not counted |
| WBD | E&W 1992 | "The WBD differs morphologically from other BTFZ basins [Embley and Wilson, 1992]" (B&N) | B&N para 50, p. 20 | morphology | NO |
| WBD | B&N 2008 | "is neither a pull-apart nor a spreading ridge. ... no normal-faulting earthquakes have been identified here." | section 3.5.4 para 50, p. 20 | morphology + mechanisms | NO |
| WBD | Ren 2023 | "the WBD shows characteristic features on OTFs" | section 5.1.3, p. 10 | seismicity location + one extensional event | NO |
| WBD | Journeau 2026 | not among the four step-overs | Figure 1 caption | not stated | NO, not counted |
| Blanco Ridge (restraining?) | Ren 2023 | "Pockalny et al. (1997) suggested that such ridge-like features may form by compression caused by changes in plate motion. However, our seismic record provides little evidence to support such a scenario." | section 5.1.1, p. 9 | mechanisms | not restraining |

Note on Embley & Wilson (1992): closed access, not read; every E&W entry is a quotation of E&W by B&N, Ren or Dziak.
B&N's EBD entry restates E&W morphology, so for the EBD the YES side rests on one morphological study (E&W) and the
NO side on one local mechanism study (Ren 2023). The reviewer's reading that B&N do not mention the EBD came from
the abstract; the full text does call it a pull-apart (para 48). The phrase "ridges and right-stepping
depressions" for the whole zone (E&W abstract as quoted by the reviewer; not verified) does not make the WBD a
pull-apart: B&N cite E&W for the WBD being morphologically different.

Counts (counted sources): GD 3 of 3, CAS 3 of 3, SUR 3 of 3 (Ren: morphology yes, mechanisms no), EBD 2 of 3, WBD
0 of 3.

Final class rule (option (a) of R1):
* RELEASING (R): every counted source codes the depression YES: GD, CAS, SUR.
* AMBIGUOUS (X, excluded from both classes in the primary): counted sources disagree: EBD.
* NON-RELEASING (N): every other stretch, including the WBD (0 of 3) and the Blanco Ridge.
* No restraining class: no counted source identifies a restraining bend; Ren et al. (2023) argue against compression
  at the Blanco Ridge.

Geological reason for (a): the EBD's releasing status rests on morphology alone (Embley & Wilson 1992, restated by
B&N), while the only local mechanism study (Ren et al. 2023) finds it a strike-slip transfer segment and not an
extensional basin; B&N's own mechanisms in the West Blanco segment are strike-slip. Its half-relief extent (262.5-286
km) also covers mostly the transform valley along MAPRIDGES strand B (reviewer R2). A depression whose releasing
character is disputed on mechanisms is not a clean test unit for "releasing geometry", so it is excluded from both
classes and reported both ways. Option (b) (keep EBD = R and require the EBD = N variant to pass) is evaluated with
the same code and reported as an alternative verdict (section 8.3).

PI record (reviewer R10):
* Options fixed before any PI confirmation: (a) [applied], (b), or the draft primary (EBD = R, no extra condition).
* PI confirmation: NOT obtained before this commit. The workflow runs non-interactively; the PI's request was "run
  both tests in parallel: gorda depths, blanco bends". Option (a) is the finalising stage's choice, with the reason
  above, not the PI's. The PI has seen the Q1 0.2 degree swarm-share cells along the Blanco (item 1).
* If the PI later picks (b) or the draft primary, the entry goes into section 17 with the time from `date`, the PI's
  geological reason, and the label "PI choice after results" (post-hoc) if the results commit already exists. Any
  other change by the PI is labelled post-hoc.

### 4.3 Basin extents (GMRT, full width at half relief) and checks (reviewer R2)

Procedure (ngeo_blanco_prereg_geom.py): GMRT sampled every 0.5 km in s and u (nearest node); band = |u - u_trace(s)|
<= 6 km, widened within 15 km of a v2 step-over to cover both sides of the step +-6 km; profile = deepest point of
the band, 3 km running median. Search windows for the deepest point of each basin (fixed in the code, now written
here): GD from s = 0 to the midpoint of the MAPRIDGES E|D gap (84.18 km); CAS, SUR and EBD each +-15 km around the
midpoint of their MAPRIDGES gap (D|C 189.62 km: 174.62-204.62; C|B 227.72 km: 212.72-242.72; B|A 279.90 km:
264.90-294.90); WBD from 290 km to L. Sills = shallowest profile value within 25 km east and west; half level =
deepest + 0.5 x (lower sill - deepest); extent = contiguous s-range at or below the half level.

| basin | s deepest (km) | deepest (m) | relief (m) | extent s (km) | length (km) | lon east / deepest / west |
|---|---|---|---|---|---|---|
| GD | 41.0 | -4436 | 925 | 32.0-52.0 | 20.0 | -126.945 / -127.041 / -127.158 |
| CAS | 185.5 | -3518 | 149 | 182.0-192.0 | 10.0 | -128.632 / -128.673 / -128.677 |
| SUR | 227.5 | -3305 | 388 | 225.5-230.5 | 5.0 | -129.054 / -129.077 / -129.111 |
| EBD (X) | 283.0 | -3635 | 435 | 262.5-286.0 | 23.5 | -129.456 / -129.678 / -129.710 |
| WBD (N) | 311.0 | -4871 | 1497 | 300.5-324.5 | 24.0 | -129.868 / -129.982 / -130.129 |

Source: prereg_geometry/basin_extents.csv (md5 6a277731d3a5cc5cc1d958a26cd4d5fd).

Comparison with published extents (published_extents.csv; longitudes converted to s on the v2 trace):
* GD: Ren et al. (2023) give about 20 km length and 4.4 km central depth: match. MISMATCH with B&N 2008, whose GD
  basin runs "immediately north and west of the Gorda Ridge-BTFZ intersection (near 43.0N, 126.6W)" to "127.2W"
  (s -0.6 to 56.0 km; centre "near 127.1W", s 46.6). Our zone omits s 0-29.5 km, which B&N include in the pull-apart.
* CAS: B&N put the west end of the Blanco Ridge segment, at the SE corner of the CAS, "near 128.6W" (s 179.2): our east
  edge 182.0 km, match within 3 km. MISMATCH in width: B&N's normal-faulting "Cascadia and Surveyor" segment spans
  128.5-129.2 W (s 170.5-238.8), with the CAS-to-SUR change of T axes near 129 W (s 220.7). Our CAS (182-192) and SUR
  (225.5-230.5) zones are much narrower, and the stretch 195-223 km between them is N under our rule.
* SUR: B&N's West Blanco segment begins "west of 129.2W" (s 238.8); our SUR west edge is 230.5 km (233.0 with buffer).
* EBD: B&N centre "near 129.6W" (s 275.8) lies inside our extent but 7 km east of our deepest point (283.0); our
  extent reaches 13 km east of the B&N centre. The reviewer's point stands: the GMRT profile between 264 and 282 km
  stays below the half level along the strand-B valley.
* These mismatches are the reason for variant V4 (published extents, section 4.4) and controls N11 and N12. They do
  not change the primary.

Location check (recommendation; positions only, loccheck_zhou2024.csv): 2,051 of our 2,946 E0 events in the Zhou et
al. (2024) period match a Zhou event within 3 s and 50 km. Along-strike difference s_v6.1 - s_Zhou: median +0.50 km,
16-84 % range -1.39 to +1.22 km, 5-95 % range -2.93 to +1.79 km, robust SD 0.89 km; 8.3 % differ by more than 2.5 km
and 2.0 % by more than 5 km; 96.5 % fall in the same primary class (R, N or X) in both catalogs. The 2.5 km buffer
is kept: it covers about 90 % of the differences between two independent locations. The empirical distribution of
these differences is the location jitter of the power simulation (section 7).

### 4.4 Units and class maps

* Unit = 5 km bin in s: [0, 5), ..., [340, 345), [345, 351.64] (70 bins).
* Zone = basin extent +- 2.5 km. Bin class by its centre, closed interval. Primary map (class_maps.csv, column
  primary, md5 of the file 78854a452a9c9ee9f293189d9c3db188): R = 10 bins (GD 30-55 km: 5; CAS 180-195: 3; SUR
  225-235: 2), X = 6 bins (EBD 260-290), N = 54 bins.
* Maps used by the controls (section 9): steplim (each of CAS, SUR, EBD extent intersected with its MAPRIDGES gap
  +-5 km; GD keeps its extent; only the EBD changes, to 270.5-286.0 km, so bins 260-270 become N), edgex (bins whose
  centre lies within 5 km of any zone edge are dropped: R keeps 4 bins, GD 35-50 and CAS 185-190; SUR has no bin left),
  buffer0, buffer5, nortis (bins within 10 km of either ridge-transform intersection dropped), lozo_GD, lozo_CAS,
  lozo_SUR (that zone set to X), surebd (wording rule, section 10.3: R = SUR and EBD, GD and CAS set to X).
* Class variants (reported, never used for the verdict):
  * ebdR = the draft primary (EBD releasing; 16 R bins); base map of option (b).
  * ebdN = V1 (EBD non-releasing; 10 R bins, EBD bins N).
  * V2 = all five named depressions releasing (adds the WBD).
  * V3 = MAPRIDGES right-step gaps +-5 km only (E|D, D|C, C|B, B|A), no basin rule.
  * V4 = published extents: GD s -0.6 to 56.0 and the Cascadia-Surveyor normal-faulting segment s 170.5-238.8 (B&N
    2008 longitudes) as R; EBD X.

### 4.5 Class check from ComCat tensors (already looked at; not a test)

101 ComCat tensors (1996-2026, M 4.0-6.3) lie within 25 km of the v2 trace; 100 have 0 <= s <= L. Frohlich (1992)
class from the moment tensor (normal: P plunge >= 60 deg; thrust: T plunge >= 50 deg; strike-slip: B plunge >= 60 deg;
else oblique). Under the draft map: normal 9 of 35 in R zones, 11 of 65 in N zones. The median |u| of these
epicentres is 15.2 km. B&N found a northeast bias of routine locations; for a trace trending about 290 degrees a
northeast bias has an along-strike component of roughly 40 % of its size, so S1 can move whole zones (reviewer
recommendation). S1 is recomputed under the primary map in the analysis stage.

## 5. Event set and metrics (Q1 definitions, unchanged)

* E0 = Q1 event set (located, event_flag empty, tier A-C, not in waveform-review set P1, in_analysis of the v6.1
  clustering) AND distance to the v2 Blanco trace <= 15 km AND 0 <= s <= 351.64 km: 8,395 events.
* Primary event set (recommendation taken): E0 AND origin time in [2012-09-01, 2015-10-01) UTC, the two OBS
  deployments (X9 and Z5): 7,902 events (R 1,833; N 4,608; X 1,461). Reason: no station lay within 50 km of the
  trace before 2012-09 or after 2015-10 (station_coverage_quarterly.csv), so along-strike errors outside the OBS years
  are likely larger than the 5 km bin. All years (E0) is control C4.
* Event bin from the epicentre s (v6.1 location). Each event counts in its own bin, also when its family spans bins.
* M1 per bin = 100 x (primary-set events of the bin with cls == "swarm") / (primary-set events of the bin), cls from
  events_zbz_v61.csv.gz (v51_clusters_zbz build: ZBZ nearest-neighbour clustering; families with n >= 5 are swarms
  when >= 2 of S1 no dominant event (M1 - M2 < 0.5), S2 >= 20 % of events before the largest, S3 mean leaf depth
  >= 2 and < 50 % direct offspring of the largest; n = analysis-set members of the family).
* Eligible bin: >= 30 primary-set events. Inventory: R 9 of 10 eligible (bin 180-185 has 28 events), N 45 of 54.
* Family-level unit (S3, power simulation): families placed in the bin holding most of their primary-set members (ties:
  lowest bin index).
* Seed: 20261130 for every random draw.

## 6. Primary test

* Statistic: Delta = mean M1 over eligible R bins - mean M1 over eligible N bins (percentage points, pp; bins weighted
  equally). X bins are in neither mean.
* Null (spatial): configurations = the 70 circular shifts of the 70-bin label vector (R, N, X) and the 70 circular
  shifts of its reversal (140, observed first). Eligibility and M1 stay with the bins; labels move. A configuration is
  valid when it has >= 7 eligible R and >= 20 eligible N bins. Inventory: 127 of 140 valid (shift_configs_primary.csv),
  so the smallest attainable p is 1/127 = 0.0079.
* p (one-sided, upper) = share of valid configurations with Delta_k >= Delta_obs (observed included).
  p_lower = share with Delta_k <= Delta_obs. Two-sided p = min(1, 2 x min(p, p_lower)).
* Null sensitivity (reported, not for the verdict): p recomputed without the configurations whose R bins overlap the
  observed R bins by more than 50 % (other than the observed one); 7 configurations overlap by more than 50 %.
* Uncertainty, two-level bootstrap (2,000 draws; used by PASS and FAIL): level 1, resample the eligible R bins with
  replacement within R and the eligible N bins within N; level 2, within each drawn bin resample its blocks with
  replacement, where a block is the bin's members of one family (family_id > 0: swarm, mainshock-aftershock and
  multiplet families alike) and every background or linked_to_single event is its own block; M1 of the drawn bin from
  the resampled blocks; Delta from the drawn bins. 95 % interval = 2.5-97.5 percentiles (LB, UB). Eligibility is fixed
  from the observed counts.
* Reported only: one-level family bootstrap (2,000 draws; whole families across bins and single events as blocks,
  drawn from the primary set; eligible bins fixed; a bin left with no events drops out of that draw).
* Rate adjustment (reviewer R3; PASS condition): over all eligible bins of any label (R, N, X), fit a class-free
  quasi-binomial logit model logit(M1/100) = a + c log(n_b), weights n_b. Residual r_b = M1_b - 100 x fitted_b (pp).
  Residual Delta = mean r over eligible R - mean r over eligible N; its p from the same 140 configurations (fit fixed).
  Also reported: the GLM with a class term, logit(M1/100) ~ class + log(n_b) over eligible R and N bins (q1_tests.glm_qb
  code path), coefficient and quasi-SE.
* Time shuffle (PASS condition): for each of the 100 Q1 time-shuffled catalogs (tshuf_swarm_ids.parquet), cls_shuf of
  an event = swarm if its ID is in that catalog's swarm IDs, else not swarm. Same event IDs (primary set), same bins
  (real epicentres), eligibility fixed from the observed counts; Delta_shuf by the same formula. Rule: Delta_obs > 95th
  percentile of the 100 Delta_shuf. Report the mean Delta_shuf next to the 95th percentile. The Q1 time shuffle permutes
  times over 2010-2016 within the clustering region, so it may produce few swarms; that is why the rate adjustment is a
  separate condition.

## 7. Power (label-free; run, written and committed before any script reads the real cls column)

* Inputs: primary set (bins, family_id), family size n from families_zbz_v61.csv (columns family_id and n only),
  location-check differences (loccheck_zhou2024_pairs.csv). No cls, family_type or type column.
* s0 = 23.9 % (regions_zbz.csv, BL pct_swarm, region level, item 7). Read from that file; no cls column is read.
* Swarm-capable families: family_id > 0 and n >= 5. Background, linked_to_single and families with n < 5 are never
  swarms. Each family takes the class of its majority bin (X families use p_N).
* Along-strike random effect (reviewer R5): b_j for the 70 bins, stationary AR(1) with correlation exp(-5/15) between
  neighbouring 5 km bins (15 km correlation length), marginal SD sigma in {0, 0.5, 1.0} (logit units).
  P(family is a swarm) = expit(logit(p_class) + b_majority-bin).
* (p_R, p_N) solve, without the random effect, expected event-weighted share over the primary set = s0 and expected
  Delta = delta. If no solution in [0, 1], the largest attainable delta is used and reported.
* Location jitter: every event's s gets an independent draw from the empirical s_v6.1 - s_Zhou differences (2,051
  values) before binning; eligibility and bin classes stay fixed.
* delta in {0, 5, 10, 15, 20} pp; 1,000 draws per (delta, sigma). Power(delta, sigma) = share of draws with Delta > 0
  and circular-shift p <= 0.05 (validity as in section 6). Also reported: share with p <= 0.05 and Delta >= 10 pp, and
  the false-positive rate at delta = 0.
* POW = min over sigma of power(10 pp, sigma). Smallest effect of interest delta* = 10 pp (= the PASS threshold).
* If POW < 0.80, FAIL cannot be reached and the gate is PASS versus not PASS.
* Power results cannot change bins, classes, thresholds, controls or the decision rule. power.csv (with s0) is
  committed and pushed as its own commit before any script reads the real cls column.

## 8. Decision rule (alpha = 0.05, one-sided)

### 8.1 Definitions

D = Delta_obs (pp); p = one-sided circular-shift p; p2 = two-sided p; LB, UB = two-level bootstrap 2.5 and 97.5
percentiles; POW (section 7); TS = Delta_obs > 95th percentile of time-shuffle Delta; RATE = residual Delta > 0 with
its circular-shift p <= 0.05; NEC = Delta > 0 in every necessary check (section 9.1); SIGN = Delta > 0 in >= 20 of
the 25 counted controls (section 9.2; 80 %).

### 8.2 Truth table, in order of precedence (the first row that holds gives the verdict)

| order | verdict | condition |
|---|---|---|
| 1 | NOT TESTABLE | < 7 eligible R bins, or < 20 eligible N bins, or < 100 valid configurations |
| 2 | FAIL (reversed) | D < 0 and p2 <= 0.05 |
| 3 | PASS | D >= 10 and p <= 0.05 and LB > 0 and TS and RATE and NEC and SIGN |
| 4 | FAIL (equivalence) | p > 0.05 and POW >= 0.80 and UB < 10 |
| 5 | INCONCLUSIVE, small effect | p <= 0.05 and 0 < D < 10 |
| 6 | INCONCLUSIVE, not stable | p <= 0.05 and D >= 10, but one or more of LB > 0, TS, RATE, NEC, SIGN fails (each failure listed) |
| 7 | INCONCLUSIVE, low power | p > 0.05 and POW < 0.80 |
| 8 | INCONCLUSIVE, effect not excluded | p > 0.05 and POW >= 0.80 and UB >= 10 |
| 9 | INCONCLUSIVE, anomalous null | p <= 0.05 and D <= 0 |

Every combination falls in one row: after rows 1-2, p <= 0.05 leads to rows 3, 5, 6 or 9 and p > 0.05 to rows 4, 7
or 8.

### 8.3 Gate reading and alternative verdicts

* Only PASS counts as "passes cleanly" for D-B118. Thresholds are not changed after results are seen.
* Gate-level error (recommendation): D-B118 moves the paper if either of two gate tests passes, which roughly doubles
  the chance of a false PASS at the gate (up to about 0.10 at alpha 0.05 per test). The verdict stays at alpha = 0.05
  as D-B118 set it; the report states whether p <= 0.025 (a Bonferroni level for two gate tests) and labels a PASS
  with 0.025 < p <= 0.05 "PASS at alpha 0.05 only, not at the gate-corrected 0.025".
* Option (b) (reported, not binding): verdict by the same table on map ebdR (16 R bins; validity >= 11 eligible R and
  >= 20 eligible N), with the extra PASS condition that map ebdN gives Delta > 0 and circular-shift p <= 0.10.
* Draft primary (reported): map ebdR without that condition.

## 9. Controls

Labels: main-run cls with an event-level filter (time window, magnitude, distance, h_max), no reclustering, except N2
(uniform-Mc reclustering), C5-C16 (the variant's own run) and C24 (v6.0's own run). The event filter always applies to
the Q1 event-set rule of that run (its own in_analysis). Eligibility: >= 15 events per bin for subset and variant
controls, >= 30 for controls on the primary set (and for 10 km bins); thresholds per row below. A control is runnable
when its observed map has at least min_R eligible R bins and min_N eligible N bins. Counts from
eligibility_controls.csv (md5 0626a402d8b3e50136602ff0a90bf956); every control is runnable, so none is removed.

### 9.1 Necessary checks (each must give Delta > 0 for PASS; reviewer R7 and R2)

| id | check | map | events | eligibility | runnable at commit (eligible R / N) |
|---|---|---|---|---|---|
| N1 | X9 window only, 2012-09-01 to 2013-10-31 (only window with OBS coverage of the whole fault) | primary | E0 in window, 3,199 | >= 15; min 5 R, 15 N | 10 / 38 |
| N2 | uniform-Mc reclustering (Q1 recluster_mcu, Mc 2.15 everywhere) | primary | its event set in the OBS window, 2,310 | >= 15; 5 / 15 | 8 / 34 |
| N3 | leave out zone GD | lozo_GD | primary | >= 30; 2 / 20 | 4 / 45 |
| N4 | leave out zone CAS | lozo_CAS | primary | >= 30; 2 / 20 | 7 / 45 |
| N5 | leave out zone SUR | lozo_SUR | primary | >= 30; 2 / 20 | 7 / 45 |
| N6-N10 | leave out each of the 5 largest families (ranked by primary-set members over all bins; ties: smaller family_id) | primary | primary minus that family | fixed from the primary counts | 9 / 45 |
| N11 | step-limited zones | steplim | primary | >= 30; 5 / 20 | 9 / 47 |
| N12 | edge-bin exclusion (centres within 5 km of a zone edge dropped) | edgex | primary | >= 30; 2 / 15 | 4 / 38 |

There are 3 R zones in the primary; N3-N5 make every zone dispensable. N12 leaves only GD and CAS bins.

### 9.2 Counted controls (SIGN: Delta > 0 in >= 20 of 25)

| id | control | map | event filter | eligibility (min R / N) | eligible R / N at commit |
|---|---|---|---|---|---|
| C1 | uniform Mc count, M >= 2.15 | primary | primary & M >= 2.15 (2,310) | 15 (5/15) | 8 / 34 |
| C2 | local Mc, M >= mc_best of the 0.1 degree node | primary | primary & M >= mc_map (7,455) | 15 (5/15) | 10 / 51 |
| C3 | Z5 window only, 2013-11-01 to 2015-09-30 | primary | E0 in window (4,703) | 15 (5/15) | 9 / 47 |
| C4 | all years 2010-2016 | primary | E0 (8,395) | 30 (5/15) | 10 / 49 |
| C5-C16 | the 12 v6.1 clustering variants d3, d3q, df1.3, df2.0, df_est, eta0_shuf5, mc+0.3, mc_best, mc_year, noM_floor, storedM, tierABC | primary | the variant's event set in the OBS window (3,224-14,740) | 15 (5/15) | 9-10 / 43-53 |
| C17 | 10 km bins (class by centre) | primary at 10 km | primary | 30 (3/10) | 4 / 27 |
| C18 | zone buffer 0 km | buffer0 | primary | 30 (5/15) | 6 / 49 |
| C19 | zone buffer 5 km | buffer5 | primary | 30 (5/15) | 11 / 42 |
| C20 | eligibility N >= 50 | primary | primary | 50 (5/15) | 9 / 38 |
| C21 | event-pooled Delta (all R events vs all N events of eligible bins) | primary | primary | 30 (5/15) | 9 / 45 |
| C22 | across-strike window 7.5 km | primary | primary & d <= 7.5 km (7,686) | 15 (5/15) | 10 / 52 |
| C23 | ridge-transform intersections removed | nortis | primary | 30 (5/15) | 9 / 43 |
| C24 | catalog v6.0 with its own clustering | primary | v6.0 event set in window (8,202) | 30 (5/15) | 9 / 45 |
| C25 | h_max <= 2 km (location tier) | primary | primary & h_max <= 2 (5,005) | 15 (5/15) | 10 / 45 |

Tier A-B alone (1,209 E0 events in all years) is not tested: with 70 bins it leaves too few bins at >= 15 events;
C25 is the tier control.

### 9.3 Reported, not counted

Class variants ebdR, ebdN, V2, V3, V4; option (b) verdict; GLM class coefficient; one-level bootstrap; null
sensitivity; per-zone mean M1 for GD, CAS, SUR and EBD next to Delta (recommendation).

## 10. Secondary analyses (none changes the verdict; some limit the wording)

BH correction (q = 0.05) over the p values of S2, S3, S4, S6.

### 10.1 Secondaries

* S1 class check (not blind, section 4.5): ComCat normal-faulting share in R zones vs N zones under the primary map,
  all tensors and tensors before 2010; Fisher exact two-sided. If R is not higher, the report says the classes are not
  confirmed by ComCat mechanisms (zone assignment coarse, median |u| 15.2 km).
* S2 magnitude ordering: per bin d_b = M1_obs - mean M1 over the 200 Q1 magnitude-shuffled draws (mshuf; membership
  and trees kept, magnitudes permuted within region; same event IDs, bins and eligibility). S2 = mean d over eligible R
  - mean d over eligible N; circular-shift p. Per class: observed class-mean M1 against the 200 class-mean values from
  the shuffles (5th and 95th percentiles). S2 = Delta minus the shuffle Delta, so a positive S2 follows partly from a
  positive Delta by construction.
* S3 families: swarm fraction = swarm / (swarm + mainshock-aftershock) among families with n >= 5 whose majority bin is
  an eligible R or N bin; R minus N, circular-shift p (families stay in their bins; labels move); needs >= 10 such
  families per class, else not testable. If its sign is opposite to Delta, a PASS is labelled "event-weighted only".
* S4 distance decay: Spearman rho between M1 and the distance from the bin centre to the nearest R zone (0 inside) over
  eligible R and N bins, predicted < 0; p from the 140 configurations (distances recomputed per configuration).
* S5 Blanco Ridge (descriptive): N bins with centre in s 89.8-185.5 km (MAPRIDGES strand D) against the other N bins.
  Kuna et al. (2019) report mantle swarms there.
* S6 b and productivity per class: Aki-Utsu b of the class's tier A-C earthquakes in the OBS window (all magnitudes)
  above Mc by maximum curvature + 0.2, 500 bootstraps; productivity = mean direct offspring of primary-set parents with
  M - Mc_region in [1, 2) (Q1 M5). Predicted b_R > b_N and productivity_R < productivity_N; bootstrap p for each.
* S7 depth (X9 window, depth_good only): crust = depth below the seafloor <= 6 km, mantle > 6 km (variants 5 and 7
  km); Delta per layer, eligibility >= 15 events. If the crust-only Delta <= 0, no text may attribute the contrast to
  crustal clamping. Our Blanco depths are deeper than Lange et al. (2026) on the Blanco Ridge and GD, so the split is
  uncertain.
* S8 Mendocino transform (descriptive): Q1 event set of segment MFZ in the OBS window, M1 per 10 km bin along the MFZ
  frame (pbv2_common SECTIONS["MFZ"]), bins >= 30 events. No literature class map was built for the MFZ in this run;
  the prediction "restraining sections low" is not tested. Sovanco (44 Q1 event-set events) and Nootka are below the Q1
  minimum of 100 events: not testable.
* E1 exploratory: obliquity of each MAPRIDGES strand A-E against the length-weighted mean strand azimuth (taken as the
  slip direction); Spearman rho with strand-mean M1 (5 points, no test).

### 10.2 Wording rule for magnitude ordering (reviewer R12)

The paper may say releasing units release "closer to random magnitude ordering" only when both hold: (i) the R
class-mean observed M1 lies inside the 5-95 % band of its magnitude-shuffle distribution, and (ii) the N class-mean
observed M1 lies below the 5th percentile of its distribution (the Q1 diagnostic). S2 > 0 alone is not enough.

### 10.3 Wording rule for "releasing geometry / clamping" (reviewer R8)

* The R class mixes two kinds of basin. Ren et al. (2023): "the CAS and GD are intra-transform spreading centers",
  while "neither EBD nor SUR is corresponding to the formation of oceanic crust". Q1 already found ridges swarmy, so a
  PASS driven by CAS and GD would repeat the ridge (magmatic) result.
* Rule: "releasing geometry" or "clamping" wording is allowed only if the gate PASSes and Delta(SUR + EBD vs N) > 0
  (map surebd; validity >= 5 eligible R and >= 20 eligible N; reported with its circular-shift p). Otherwise the
  wording is limited to "spreading-centre step-overs are swarmy".
* In every case the text states that the result cannot separate lower fault-normal stress from fluid circulation or
  magmatism at step-overs (Journeau et al. 2026 propose fluids at extensional step-overs).

## 11. Novelty: what is known and what a PASS would add (reviewer R9)

Prior knowledge of the direction of H1:
* Journeau et al. (2026) (abstract read; full text not available to us) use the same 2012-2013 OBS deployment:
  "Seismicity concentrates near structural step-overs, which host ~2.4 times more earthquakes than intervening
  transform segments"; "Extension at step-overs likely enhances fluid circulation within networks of normal faults,
  sustaining high microearthquake rates and seismic bursts"; they classify the step-overs as "intra-transform
  spreading centers (ITSCs) or amagmatic pull-apart basins" from thermal models.
* Ren et al. (2023): the 2-3 October 2012 EBD swarm. Dziak et al. (1996): a 1994 T-wave swarm at the EBD, interpreted
  as an intrusion. Kuna et al. (2019): mantle swarms under the Blanco Ridge (an N stretch here), crustal
  mainshock-aftershock sequences, swarms preceding large earthquakes. B&N (2008): low seismic coupling (<= 15 %) in
  the extensional areas against 35-100 % on transform segments.
* Elsewhere: McGuire et al. (2005) foreshock-rich EPR transforms; McGuire et al. (2012) rupture barriers with swarms on
  Gofar; Roland & McGuire (2009) swarms on EPR and southern California transforms driven by aseismic slip; Gong et al.
  (2026) Gofar barriers made of multistrand faults and transtensional step-overs of 100-400 m with intense
  microseismicity before mainshocks; continental step-overs: Salton Trough and Brawley swarms driven by aseismic creep
  (Lohman & McGuire 2007); swarms favoured in extensional, high heat-flow settings (Vidale & Shearer 2006; Zaliapin &
  Ben-Zion 2013, 2016).

What a PASS would add:
* Swarm share (release style), not event rate, and a rate-adjusted contrast.
* Geometry classes fixed in advance from morphology and mechanisms, with a spatial (circular-shift) null.
* Two OBS deployments (2012-2015, X9 and Z5) instead of one year, and the same metric as Q1, which links the
  Blanco step-overs to the plate-scale split (ridges swarmy, Gorda plate and MFZ not).

What it would not add:
* It is not out-of-sample: same fault, same OBS data as Journeau et al. (2026) for 2012-2013, and a hypothesis
  formed after Q1.
* It cannot separate clamping from fluids or magmatism (section 10.3).

## 12. Out of scope (next steps)

* Out-of-sample transforms with OBS catalogs: Gofar and Discovery (EPR; McGuire et al. 2012; Gong et al. 2026),
  Romanche, St Paul, Siqueiros; Salton Trough and Brawley as continental step-over analogues.
* Catalog-independence check (recommendation, not run here): the public 2012-2013 catalogs of Zhou et al. (2024) and
  Journeau et al. (2026) clustered with ZBZ. Not run in this stage because it needs ZBZ parameters (b, fractal
  dimension, eta0 threshold) fitted to a catalog with another magnitude scale, choices that would be made after our
  labels are known; it should get its own short pre-registration.
* Waveform double-difference relocation of the Blanco families (D-B048 path).
* A literature class map for the MFZ (restraining sections).

## 13. Known risks and limitations

1. Prior exposure (section 2): the direction of H1 is in the manuscript draft and in Journeau et al. (2026); the PI
   saw the Q1 0.2 degree cells. Report in Methods.
2. Rate: R bins average 183 primary events per bin (1,833 in 10), N bins 85 (4,608 in 54). The swarm rule needs
   n >= 5 and its tree-depth criterion depends on density. Addressed by RATE, TS and the GLM.
3. Coverage: no station within 50 km before 2012-09 or after 2015-10 (primary excludes these years); Z5 has no
   station within 25 km of the 10 km bins centred at 25, 35, 45 (GD), 75, 145, 205, 215, 265, 275 (EBD), 335 and
   345 km. N1 (X9) is necessary for this reason.
4. Few independent units: 3 R zones and 10 R bins (9 eligible). N3-N5 and the power simulation with random effects
   address this.
5. Large single families can dominate bins; N6-N10.
6. Class rule rests on three counted sources, one of them (E&W 1992) read only through citing texts; the EBD is
   ambiguous and excluded; extents differ from B&N's longitudes (section 4.3; V4, N11, N12).
7. CAS relief along the band is small (149 m); its extent (10 km) is shorter than B&N's normal-faulting segment.
8. Depth bias and no waveform double-difference catalog; S7 uncertain.
9. Families shift between catalog versions (D-B111); C24.
10. ComCat class check uses offset epicentres.
11. Competing work: Journeau et al. (2026) step-over result on the same data; their EGU25 abstract announces a
    multi-year catalog for recurring swarms in the western Blanco.
12. PI confirmation not obtained before commit (section 4.2).

## 14. Execution order (analysis stage) and outputs

1. Commit and push this file with prereg_geometry/ and the prereg scripts (this commit).
2. ngeo_blanco_power.py (section 7): writes power.csv and power_info.json (s0); reads no cls. Commit and push
   power.csv as its own commit.
3. ngeo_blanco_test.py (sections 6, 8, 9, 10) and ngeo_blanco_report.py, tested on synthetic labels only (labels drawn
   as in the power simulation; a flag makes the script refuse the real cls column). Commit and push the code before the
   real run. Any later diff to these files is listed in section 17 as post-hoc.
4. Real run (driver run_ngeo_blanco.sh: nice -n 10, at most 4 processes, waits while MemAvailable < 150 GB).
5. Report: /wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/report.html (self-contained; every number read from
   the tables; sections 2 and 17 printed). Small tables to data/paper_plan/ngeo_gates/blanco_bends/.

## 15. Inventory (from files; no value comparison)

* Catalog v6.1: 172,342 rows, 171,997 located; 2010-01-01 00:16 to 2016-12-31 23:38 UTC.
* E0: 8,395 events, 2010-01-09 to 2016-12-23; per year 2010 47, 2011 97, 2012 1,649, 2013 2,335, 2014 2,755, 2015
  1,481, 2016 31. Tiers A 181, B 1,028, C 7,186; median h_max A 0.48, B 1.34, C 1.77 km. depth_good 2,944 (all in the
  X9 window). M 1.75-5.95; M >= 2.15: 2,737.
* Primary (OBS window): 7,902 events; R 1,833, N 4,608, X 1,461. Per R zone (bins): GD 460 (52, 74, 137, 125, 72),
  CAS 1,125 (28, 359, 738), SUR 248 (106, 142); X (EBD) 791, 243, 142, 97, 90, 98.
* Stations within 75 km of the trace: X9 27, Z5 19, 7D 14 (7D none within 30 km).
* Tables: prereg_geometry/{inventory_counts_bins5km.csv, inventory_counts_bins10km.csv, bins5km_classes.csv (draft map),
  class_maps.csv, counts_bins5km_controls.csv, eligibility_controls.csv, shift_configs_primary.csv, arc_vs_s.csv,
  loccheck_zhou2024.csv, published_extents.csv, station_coverage_quarterly.csv, station_coverage_bins10km_periods.csv,
  mc_along_trace_bins10km.csv, comcat_mt_blanco.csv, mapridges_blanco_strands_su.csv, gmrt_profile_band.csv,
  basin_extents.csv}. Map: /wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/prereg/class_map_primary.png (draft
  map; bathymetry, trace, strands, zones; no seismicity).

## 16. Reviewer changes: applied and rejected

Applied: R1 (coding table, option (a)); R2 (step-limited and edge-exclusion checks made necessary, search windows,
published extents compared); R3 (rate-adjusted PASS condition, time-shuffle definition); R4 (truth table, two-sided p,
PASS threshold = delta* = 10 pp); R5 (random effects, location jitter, two-level bootstrap, PASS vs not-PASS when
power is low); R6 (filters, label sources, eligibility, runnable table; all 25 counted controls runnable; rule 20 of
25); R7 (X9, uniform-Mc reclustering, leave-one-zone-out, leave-one-family-out necessary); R8 (wording rule); R9
(novelty section, bias register); R10 (PI record; confirmation not obtained); R11 (bootstrap units, fixed eligibility,
family ranking, majority bin, commit order); R12 (S2 wording rule).
Recommendations taken: gate-level error stated with a 0.025 flag; location check against Zhou et al. (2024) (buffer
kept, jitter in power); primary = OBS windows; arc length reported; h_max <= 2 km tier control; null sensitivity;
full texts of B&N and Ren read (E&W closed access); per-zone M1; S1 offset note; manuscript WBD wording (a bullet in
the report, whatever the outcome).
Recommendation not taken: the catalog-independence run on Zhou or Journeau catalogs (section 12, reason given).
Changed from the draft beyond the reviewer list: the reversed-configuration validity threshold went from >= 8 R
(16 R bins) to >= 7 R (10 R bins); the old controls 4 and 6 became N1 and the primary; the old control 5 became C3.

## 17. Post-hoc changes and implementation notes

Entries added Mon Nov 30 07:04:28 PST 2026 (clock read with `date`), after the real run. Commits: RULES ddb13e26 (Mon Nov 30 06:50:53 PST
2026), power b1f18883 (06:53:11), analysis code tested on synthetic labels 13496b09 (06:57:51); real run started
06:58:01.

Implementation notes made BEFORE any real label was read (not post-hoc):
1. ngeo_blanco_power.py: the first run (06:51) clipped p_R and p_N independently when the target delta was not
   attainable. Corrected to section 7 (p_R at its bound, p_N from s0, attained delta reported) before power.csv was
   committed. Result: largest attainable delta 2.9 pp under s0 = 23.9 %; power at 10 pp 0.000-0.001; FAIL unreachable.
2. ngeo_blanco_common.py (code commit 13496b09): option (b) base map and label modes added; class maps checked
   identical to class_maps.csv.
3. Not fixed in sections 4.4 and 8.3, fixed in the code commit 13496b09: validity of the reported class variants
   (at least 70 % of their R bins eligible; ebdR 11 as in 8.3; surebd 5 as in 10.3) and, for option (b) controls on
   the 16-bin map, at least 8 eligible R bins where the option (a) control needs 5.

Post-hoc (after the real results were seen; do not change the verdict):
4. ngeo_blanco_posthoc.py: swarm share per zone split by OBS window (posthoc_zone_windows.csv) and the EBD swarm
   families of the X9 year (posthoc_ebd_x9_swarm_families.csv), to read N1 (X9 only, Delta > 0) against C3 (Z5 only,
   Delta < 0).
5. Report wording and figures (ngeo_blanco_report.py) were written after the results; every number is read from the
   tables. No threshold, class, bin, control or decision rule was changed.

Post-hoc, verification stage (entries added Mon Nov 30 07:27:47 PST 2026, clock read with `date`, after three adversarial
verification lenses ran 07:08-07:15 PST; none refuted the result; the verdict under the registered rule is unchanged:
INCONCLUSIVE, low power; the gate does not pass):
6. Procedure (statistics lens): section 14 step 3 asked for ngeo_blanco_report.py to be committed with the analysis code
   before the real run. It and the driver run_ngeo_blanco.sh were first committed with the results (7a070cf3, 07:04:57).
   ngeo_blanco_test.py and ngeo_blanco_common.py did not change between 13496b09 and 7a070cf3, and the report reads only
   committed tables, so no number used by the verdict depends on either file.
7. Implementation fix (data lens): lon_to_s in ngeo_blanco_common.py used np.interp on a trace that is not monotonic in
   longitude (3 section junctions, up to 0.07 deg). Replaced by an explicit crossing search that raises on an ambiguous
   longitude. It returns the same s (difference < 1e-9 km) at all 8 longitudes used (V4 and published_extents.csv);
   the class maps are identical. The real run was repeated (07:19 PST): every table is byte-identical and the stored
   draws are identical.
8. Verification-stage analyses (ngeo_blanco_verify.py; verification.json, verification_power.csv,
   verification_trend.csv; driver step "verify"): null spread, label-free PASS ceiling, zone-block bootstrap (3 R zones
   and contiguous N stretches as units), zone-weighted Delta, empirical power on the real M1 field, local contrasts
   against N bins within 15/20/30 km, Delta after a label-free 30/50/80 km running mean, east-west structure, E1 exact
   permutation p. Event-level numbers (frame and edge jitter, bootstrap seeds, clustering decomposition, GD location
   quality, OBS windows, family-level fractions, window slices) are copied from the lens outputs with md5; lens scripts
   in workflow/11_paper_plan/ngeo_blanco_verify_lenses/, small outputs in verification_lenses/. All are post-hoc and
   none enters the truth table of section 8.2.
9. Report revision after verification: verdict box, summary, claims (section 5), novelty (section 6), manuscript
   bullets (section 7), limitations, deviations, a Verification section and a Nature Geoscience assessment. The verdict
   is stated under the registered rule first. Citations added after a Crossref or meeting-page check: Lange et al.
   (2026, JGR, already in section 18), Materna, Taira & Burgmann (2018, GRL 45, 699-707, doi:10.1002/2017GL075899),
   Journeau et al. (EGU25-14331), Liu, Liu & Tan (EGU26-3364).

## 18. References (checked against Crossref or the publisher record, Mon Nov 30 2026)

* Braunmiller, J., & Nabelek, J. (2008). Segmentation of the Blanco Transform Fault Zone from earthquake analysis:
  Complex tectonics of an oceanic transform fault. JGR 113, B07108. doi:10.1029/2007JB005213 (full text read)
* Dziak, R. P., Fox, C. G., Embley, R. W., Lupton, J. E., Johnson, G. C., Chadwick, W. W., & Koski, R. A. (1996).
  Detection of and response to a probable volcanogenic T-wave event swarm on the western Blanco Transform Fault Zone.
  GRL 23, 873-876. doi:10.1029/96GL00240 (full text read)
* Dziak, R., Fox, C., Embley, R., Nabelek, J., Braunmiller, J., & Koski, R. (2000). Recent tectonics of the Blanco
  Ridge, eastern Blanco transform fault zone. Marine Geophysical Researches 21, 423-450. doi:10.1023/A:1026545910893
* Embley, R., & Wilson, D. (1992). Morphology of the Blanco Transform Fault Zone-NE Pacific: Implications for its
  tectonic evolution. Marine Geophysical Researches 14, 25-45. doi:10.1007/BF01674064 (closed access; not read)
* Escartin, J., et al. (2026). Global geometry of mid-ocean and back-arc ridge systems. Earth-Science Reviews 281,
  105633. doi:10.1016/j.earscirev.2026.105633; MAPRIDGES v2602, SEANOE doi:10.17882/99981
* Frohlich, C. (1992). Triangle diagrams. PEPI 75, 193-198. doi:10.1016/0031-9201(92)90130-N
* Gong, J., et al. (2026). Predictable seismic cycles result from structural rupture barriers on oceanic transform
  faults. Science 392, 718-723. doi:10.1126/science.ady6190 (abstract read)
* Journeau, C., Thomas, A. M., Abercrombie, R. E., Hirao, B. W., Liu, M., & Kuna, V. (2026). OBS data mining reveals
  seismic structure and dynamics of the oceanic Blanco Transform Fault, Northeast Pacific. JGR Solid Earth 131,
  e2025JB032982. doi:10.1029/2025JB032982 (abstract and Figure 1 caption read)
* Kuna, V. M., Nabelek, J. L., & Braunmiller, J. (2019). Mode of slip and crust-mantle interaction at oceanic transform
  faults. Nature Geoscience 12, 138-142. doi:10.1038/s41561-018-0287-1
* Lange, D., Ren, Y., & Grevemeyer, I. (2026). Seismicity, repeating earthquakes, and tomographic imaging of the Blanco
  Transform Fault System, Northeast Pacific. JGR Solid Earth 131, e2025JB031584. doi:10.1029/2025JB031584
* Lohman, R., & McGuire, J. (2007). Earthquake swarms driven by aseismic creep in the Salton Trough, California. JGR
  112, B04405. doi:10.1029/2006JB004596
* McGuire, J., Boettcher, M., & Jordan, T. (2005). Foreshock sequences and short-term earthquake predictability on East
  Pacific Rise transform faults. Nature 434, 457-461. doi:10.1038/nature03377
* McGuire, J., et al. (2012). Variations in earthquake rupture properties along the Gofar transform fault, East Pacific
  Rise. Nature Geoscience 5, 336-341. doi:10.1038/ngeo1454
* Ren, Y., Lange, D., & Grevemeyer, I. (2023). Seismotectonics of the Blanco Transform Fault System, Northeast Pacific:
  Evidence for an immature plate boundary. JGR Solid Earth 128, e2022JB026045. doi:10.1029/2022JB026045 (full text read)
* Roland, E., & McGuire, J. (2009). Earthquake swarms on transform faults. GJI 178, 1677-1690.
  doi:10.1111/j.1365-246X.2009.04214.x
* Vidale, J., & Shearer, P. (2006). A survey of 71 earthquake bursts across southern California. JGR 111, B05312.
  doi:10.1029/2005JB004034
* Zaliapin, I., & Ben-Zion, Y. (2013). Earthquake clusters in southern California II. JGR Solid Earth 118, 2865-2877.
  doi:10.1002/jgrb.50178
* Zaliapin, I., & Ben-Zion, Y. (2016). A global classification and characterization of earthquake clusters. GJI 207,
  608-634. doi:10.1093/gji/ggw300
* Zhou, P., Zhang, F., Zhang, J., Lin, J., & Yang, B. (2024). Earthquake catalog at the Blanco Transform Fault Zone
  between 2012 and 2013. Zenodo. doi:10.5281/zenodo.12569791
* Not verified: Pockalny et al. (1997), cited through Ren et al. (2023).
