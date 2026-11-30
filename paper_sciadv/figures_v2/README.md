# Paper figures v2 (draft for PI review)

Catalog v6.1, model v0.4.2, plate boundaries v2 (D-B117), 20-member null truth (D-B112). Built by
`bash workflow/08_figures/run_figures_v2.sh workflow/08_figures/paper_figures_v2.yaml`; full-resolution PDF and PNG in
`/wd1/mdenolle_data/paper_plan/figures_v2/`. These are drafts next to the current `paper_sciadv/figures/`; nothing there is replaced
until the PI picks. Open choices: Fig. 6E (keep or drop), Fig. 3 omissions (CAS, surface v1_ON028).

## Fig. 1 · Plate boundaries and data

![Fig. 1 · Plate boundaries and data](fig1_overview.png)

Caption draft. Plate boundaries and data. (A) 135,317 tier A-C earthquakes of catalog v6.1 (flagged events and the waveform-review P1 set left out), coloured by the type of their segment; symbol size scales with magnitude (events without a magnitude drawn at M 0); grey: events outside the plate-boundary segments. Labels: segment codes; label fill gives the structure class of model v0.4.2 near the segment (black resolved, grey marginal, white not resolved). Black lines: plate boundaries v2 (D-B117): Gorda Ridge on its axial valley, Juan de Fuca Ridge on its bathymetric axis (Endeavour from MAPRIDGES), Blanco and Mendocino transforms as straight segments fitted to the relocated seismicity with their step-overs, Mendocino joined to the PB2002 triple junction by a connector; subduction trace PB2002, teeth on the upper plate; thin dashed grey: PB2002 ridges and transforms for reference. Arrows: NNR-MORVEL56 relative plate motions. Relief: GMRT. (B) 351 ocean-bottom stations (inverted triangles, colour = first year, 2009-2014) and 377 land stations (open triangles) with picks in the catalog. (C) Depth against longitude for the 104,642 depth-good events, same colours; lines: Slab2 at 42, 45 and 48°N. (D) Events per week (7-day bins). (E) Ocean-bottom and land stations operating per week.

## Fig. 2 · Seismicity-style fingerprint

![Fig. 2 · Seismicity-style fingerprint](fig2_fingerprint.png)

Caption draft. Seismicity style of 19 plate-boundary segments of catalog v6.1 (tier A-C earthquakes; flagged events and the waveform-review P1 set left out), grouped by boundary type (colour and marker). Events: number of events. Mc: maximum curvature + 0.2; b: Aki-Utsu estimate above Mc; bars: 95 % intervals over 500 bootstrap draws. Family mix: shares of the events above the clustering Mc that are background, in mainshock-aftershock families, in swarms and in multiplets (nearest-neighbour clustering of the catalog); swarm share with its 95 % bootstrap interval over units. Depth below the solid surface (ground or seafloor) of depth-good events: p10-p90 bar and median (open symbol: depth class fair, median σz 3-6 km; no symbol: fewer than 50 depth-good events). Burstiness (σ − μ)/(σ + μ) of the inter-event times of events above the segment Mc. Square at the right of each label: structure class of model v0.4.2 near the segment (filled resolved, grey marginal, open not resolved). Segments: AX, JR, EN, EXR, GR, BL, MFZ, SOV, JP, GP, EXP, MTJ, GS, FA, SIF, IS, PU, MSH, CAS.

## Fig. 3 · Fault geometry per boundary

![Fig. 3 · Fault geometry per boundary](fig3_fault_geometry.png)

Caption draft. Fault surfaces v1 refit on catalog v6.1 by plate-boundary segment (95 surfaces in 8 segments). Top of each panel: plan view in the segment frame (x along the strike of the segment's epicentres, y across, north arrow), GMRT relief, depth-good tier A-C events (dark grey: fit members of a surface); steep surfaces (dip ≥ 80°) as their top edge, dipping surfaces as their map footprint, coloured by dip; the across direction is exaggerated where printed. Bottom: depth against along-strike distance with each surface's along-strike extent over the 2-98 % depth range of its depth-good members; VE = vertical exaggeration. 1 surface of the suspect Mount St Helens deep population (members deeper than 30 km) is left out. GR: 13 surfaces, 1,373 events; BL: 30 surfaces, 18,796 events; MFZ: 8 surfaces, 2,515 events; GP: 7 surfaces, 356 events; MTJ: 6 surfaces, 10,335 events; GS: 7 surfaces, 11,831 events; PU: 22 surfaces, 10,941 events; MSH: 2 surfaces, 7,568 events.

## Fig. 4 · Fault-zone tomography

![Fig. 4 · Fault-zone tomography](fig4_fault_zone_sections.png)

Caption draft. Fault-zone structure of model v0.4.2 at the resolved plate-boundary segments. Each panel pair is a section normal to the segment (BL, MFZ, GP, MTJ, PU, MSH), stacked along strike over the extent of the segment's events (length above each panel) and binned at 5 km in distance (MTJ 10 km: few resolved nodes per 5 km bin) and by depth layer. Top: Vp; bottom: Vp/Vs. Colour: the mean of the resolved nodes of a bin (at least 2; rock and checkerboard-resolved or DWS ≥ 100; P for Vp, P and S for Vp/Vs). Opacity: 1σ of the same bin mean over the 100 ensemble members (× 1.5 for Vp, × 1 for Vp/Vs); full colour at ≤ 0.05 km/s and ≤ 0.01, faintest at ≥ 0.25 km/s and ≥ 0.05. Hatched: rock bins without resolved nodes. Pale blue: water. Dots: depth-good tier A-C events of the segment (catalog v6.1). Solid line: Vp 7.5 km/s (closed loops around a single bin left out); dashed: Slab2. Text: depth-matched contrasts of the segment that pass the controls (2σ of the ensemble, synthetic S95 and the null truth N95; D-B111, D-B112). Frames: the transform strands of the plate boundaries v2 (D-B117; distance from the nearest strand, step-overs and connectors left out) re-centred on the seismicity (BL, MFZ), the strike line of the segment's epicentres (GP, PU, MSH), a line through the PB2002 triple junction along the trench azimuth (344.5°; triple junction and Gorda slab). Vertical exaggeration 1.5. The model resolves structure on a 40 km scale, not a fault damage zone.

## Fig. 5 · Structure against seismicity

![Fig. 5 · Structure against seismicity](fig5_structure_seismicity.png)

Caption draft. Structure against seismicity. (A-D) Seismicity bottom against the Vp 7.5 km/s level per model column (0.125° × 0.1°, at least 20 depth-good tier A-C events and a resolved level): D90, the 90th percentile of event depth, against the depth of the first Vp crossing of 7.5 km/s between two resolved nodes; symbol size grows with the number of events; grey line 1:1. ρ: Spearman rank correlation; p: share of 1000 permutations of the levels among the segment's columns with a smaller spread of D90 − level (GS: ρ = 0.53, p = 0.001). (E) Share of the depth-good events below the 7.5 km/s level, segments with a resolved level for at least 30 % of their events; bar: 5-95 % over the ensemble members, each with its own level. (F-H) Depth-matched contrasts of Vp, Vs and Vp/Vs of model v0.4.2 for the resolved and marginal segments: near−far (nodes within 5 km of the segment's faults and seismicity minus nodes 10-20 km away), across (the two sides of the segment's strike line) and along (the two ends of the segment); bar: ±2σ of the same contrast over the 100 ensemble members (× 1.50 Vp, × 1.35 Vs, × 1.00 Vp/Vs); grey band: ±S95, the 95th percentile of |recovered − true| contrast over the 100 members of the synthetic calibration ensemble (D-B111); hatched band: ±N95 over the null-truth members (D-B112); filled: |Δ| ≥ 2σ, ≥ S95 and ≥ N95; 28 contrasts pass. Colour and marker of the segment type as in Fig. 2.

## Fig. 6 · Temporal character

![Fig. 6 · Temporal character](fig6_temporal.png)

Caption draft. Temporal character of four boundary types, catalog v6.1 with its nearest-neighbour clustering. (A) Axial Seamount, October 2014 to June 2015: events at or above the regional clustering Mc (0.65) per week and swarm families per month (32 families); red line: 24 April 2015 eruption. (B) West Blanco swarm family of June 2015: distance along 111° against time, first 12 days (507 of 854 events); stars: M ≥ 5. (C) Gorda plate source near 41.85°N 126.1°W: tier A-C events (597) coloured by time, fault surfaces v1 (top edges, 3), ComCat moment tensors (dark: 2010-2016, grey: other years; labels: year). (D) Mendocino transform between 40.25 and 40.62°N, 2012-2016: longitude against time (3,911 events); shading: weeks with ocean-bottom stations within 120 km; stars: ComCat Mw ≥ 5 (6). (E) Largest swarm family within 25 km of the Mount St Helens summit, 20.7 km NW of it (379 tier A-C events): distance along its long axis (123°) against time on a log scale. Symbol size scales with magnitude; colours by boundary type as in Fig. 1 (C: time). Burstiness of the segment (events ≥ segment Mc, whole period; 0 = Poisson, 1 = most bursty): AX 0.88, BL 0.67, GP 0.40, MFZ 0.61, MSH 0.14.

## Fig. S · Mc, three methods

![Fig. S · Mc, three methods](figS_mc_methods.png)

Caption draft. Magnitude of completeness of catalog v6.1 at 0.1° nodes (the 250 nearest events within 50 km; flagged events left out; 200 bootstrap draws), by three methods: (A) maximum curvature + 0.2, (B) MBS, (C) GFT at 95 % goodness of fit, else 90 %, else maximum curvature (Woessner and Wiemer, 2005). Nodes with Mc: 4,422; median Mc (C) 1.40. Inverted triangles: 351 ocean-bottom stations; small triangles: 377 land stations.

## Fig. S · Mc by network period

![Fig. S · Mc by network period](figS_mc_periods.png)

Caption draft. Magnitude of completeness of catalog v6.1 by network period (mc_best: GFT 95/90, else maximum curvature; the 150 nearest events within 50 km): (A-D) 2010 (1,100 nodes), 2011-2012 (2,524 nodes), 2013-2015 (4,289 nodes), 2016 (655 nodes); (E) largest minus smallest Mc at nodes with a value in at least two periods (2,563 nodes, median 0.20). Triangles: stations operating in the period (E: all).

## Fig. S · Catalog comparison

![Fig. S · Catalog comparison](figS_catalog_compare.png)

Caption draft. Catalog versions compared region by region against the reference v4.1 (v4.1, v5.1, v6.0, v6.1). (A) Depth below sea level: median (symbol) and 10th-90th percentiles (bar). (B) Depth minus the ANSS depth for events with a station within max(depth, 5 km): median and median absolute deviation, regions with at least 10 such events. (C) Share of events above the local solid surface. (D) Depth change and (E) horizontal shift of v6.1 against v4.1 for the 171,996 events located in both (linked by the v4 event id); values beyond ±20 km in the end bins.

## Fig. S · Mendocino perspective view

![Fig. S · Mendocino perspective view](figS_perspective_mendocino.png)

Caption draft. Perspective view of the Mendocino region (125.6° to 123.2°W, 39.6° to 41.4°N, to 40 km depth) from azimuth 210°, elevation 26°, vertical exaggeration 1.5:1. Relief: GMRT (gmrt_-125.6_-123.2_39.6_41.4_med.nc). Fault surfaces v1 refit on catalog v6.1 (24 surfaces with their centre in the box): rectangle and top edge, coloured by dip. Tier A-C events of the catalog (29,632; dark grey: fit members of a surface); symbol size scales with magnitude.
