"""Supplementary Text of the paper draft: bullet points only (D-B233, 2026-12-19).
TEXT = [(number, title, items)]; items as in build_page.ul. H, S, N, X are the strength tags of the page.
Sources: METHODS_SUPPLEMENT_DB215.md where still valid, and the rules, deviations and records of D-B223 to D-B232."""


def text(H, S, N, X):
    return [
("S1", "Data, stations and picks", [
    "continuous records of 2010-2016 from seafloor and land stations, kept as day files",
    ("Picker", ["ensemble of five EQTransformer models (Mousavi et al. 2020): original, ETHZ, INSTANCE, SCEDC and STEAD, from SeisBench (Woollam et al. 2022)", "combined with ELEP (Yuan et al. 2023): 4-15 Hz, windows of 60 s every 30 s, semblance over 0.5 s", "a pick is the largest semblance of a stretch above 0.05"]),
    "73.6 million picks on 509,249 station-days, made in four rounds (39.6, 9.9, 11.4 and 12.7 million)",
    ("Picks used by this catalog", ["2,502,107 at 696 stations: 1,274,747 P and 1,227,360 S", "333 seafloor stations with 989,107 picks, 363 land stations with 1,513,000", "2,439,948 of them found again in our own pick table, same station, phase and time"]),
    ("Timing errors, known and not corrected", ["clock and sample-time corrections found later are not in this catalog", "13,901 events have a pick with a missing correction above 0.1 s; the largest is 0.77 s"]),
    ("Gaps", ["52 network-months hold less than 10 % of the usual picks of that network", "among them: northern California network, 11 months of 2010; Cascadia Initiative, 8 months between August 2011 and June 2014; Canadian network, 9 months of 2016", "gaps near a boundary are left out of the swarm shares (Text S6)"])]),

("S2", "The catalog and the events left out", [
    "171,459 events: association with GENIE (McBrearty &amp; Beroza 2023), relocation with GraphDD (McBrearty &amp; Beroza 2025)",
    "to be written before release: settings of both steps, velocity model, depth reference, magnitude scale, definition of the location spread",
    "21 origin times moved by one day, after checking the picks. Nothing else in the catalog was changed.",
    ("3,572 events flagged as not earthquakes", ["1,571 in the area of the Texada quarries, British Columbia", "1,724 within 3 s and 20 km of an event that ANSS lists as a blast, landslide or other non-earthquake", "123 instrument test signals at Mount St. Helens", "some events meet two rules; with flags carried over from the comparison catalog the total is 3,500", "72 airgun shots (Text S15)"]),
    ("Events above the ground or seafloor", ["4,189 (2.4 %), if depths are read below sea level", "they are location errors; they are counted and not moved"]),
    ("Two selections", ["boundaries and fault traces: the 80 % of events with the smallest location spread given by the catalog (22 km or less), 133,989 earthquakes. The spread is used to select, not as a location error.", "swarm shares: at least 6 picks, a magnitude above completeness, inside the recording window (Text S6)"]),
    ("Epicentres, checked", ["Blanco: 1.6 km from Lange et al. 2026 on median, 11,539 events in common", "Oregon shelf: within 3 km of the ship for half of the airgun shots (Figure S4)", "Axial: 2.5 and 2.9 km from two cabled-array catalogs (Figure S17)", "other regions: Table S9"])]),

("S3", "Comparison catalogs", [
    "17 published or agency catalogs: Table 1",
    ("Comparison catalog (NonLinLoc)", ["172,342 events from an earlier association of the same picks; 172,021 located", "NonLinLoc (Lomax et al. 2000) with station terms that depend on the source (Lomax &amp; Savvaidis 2022), velocity model v0.5.2 (Table S4)", "it shares detections and most picks with this catalog: it tests the locations, not the detections", "its offshore depths are not used"]),
    "an older version in model v0.4.2 is used in the swarm shares as a second check (Figure 5)"]),

("S4", "Magnitudes", [
    ("Main", ["the catalog's own magnitude, read as a moment magnitude; its scale is to be documented", "531 events have none"]),
    ("Our local magnitudes, as a check", ["Wood-Anderson amplitudes of each pick, kept at 3 times the noise or more", "distance term of Hutton &amp; Boore 1987, stations within 150 km, one term per station, phase and instrument period", "at least 8 station values; values beyond 4 median deviations are left out", "tied to 3,410 ComCat local magnitudes (spread 0.17)", "above M 4.5, regional moment magnitudes replace them"]),
    ("How they differ", ["ours are lower by 0.6 to 0.9 offshore", f"against the moment magnitudes of Lange et al. 2026 at Blanco, 11,653 events: the catalog -0.04 on median, ours -0.84 {H}", "changing one ingredient at a time (Blanco, Juan de Fuca Ridge, Explorer plate): the distance and station correction explains the whole gap; amplitudes, positions and averaging each act the other way, by 1 to 12 % of it", "Axial, 24 April 2015: the catalog gives M 5.0 to 5.85 to events that ComCat does not list. Those magnitudes are too high."]),
    ("Larger events", ["our amplitudes saturate above about M 4.5", "lowering the filter from 1 to 0.5 Hz did not help: still too low, and 21 % fewer events"]),
    f"swarm shares are given with both scales. At the Juan de Fuca Ridge and the Explorer plate they change with the scale, so they are not read. {N}"]),

("S5", "Segments", [
    ("Map rules, first match wins", ["Axial, Blanco and Endeavour: boxes", "triple junction: within 40 km of it", "Mendocino transform: within 15 km of that fault's own trace", "Gorda Ridge, Juan de Fuca Ridge and Explorer Ridge: within 15 km of the axis", "Sovanco: within 15 km of the transform; the rest of that region is the Explorer plate", "Gorda and Juan de Fuca plates: seaward of the trench, south and north of 43° N", "Mount St. Helens: within 25 km of the summit; the rest of the Cascades apart"]),
    ("Under land, by depth against Slab2 (Hayes et al. 2018)", ["Juan de Fuca slab: at least 5 km below the slab surface; interface zone: within 5 km; forearc: above", "Gorda slab: south of 41.5° N, deeper than 10 km above the slab surface", "this is the only use of depth in the labels"]),
    ("Change made on 18 December 2026", ["109 events near a short offset of the Gorda Ridge had been counted with the Mendocino transform; they are now in the Gorda Ridge segment", "the Mendocino share went from 6.7 % to 2.3 %"])]),

("S6", "Completeness and recording periods", [
    "completeness describes the data, not the Earth: it is used to select events and is not a result",
    "a station serves a segment when it is within 100 km of at least one of its events",
    ("Recording gaps", ["days with fewer than half of the usual stations", "events in a gap, or in the 10 days after it, are left out"]),
    ("Station periods", ["a new period starts when the seafloor stations of the 15 days before and of the 15 days after have fewer than half in common", "periods closer than 60 days are joined", "most changes fall between May and October, when the array was moved"]),
    ("Magnitude of completeness", ["fullest 0.1 magnitude bin plus 0.2 (Wiemer &amp; Wyss 2000), for each segment and station period with at least 50 events; otherwise the largest value of that segment", "largest value by segment: Mount St. Helens 0.35; Axial 1.15; triple junction and Gorda slab 1.45; Gorda plate, Juan de Fuca plate and Mendocino transform 2.05; Blanco 2.65; Gorda Ridge 2.75; Juan de Fuca Ridge 2.85; Sovanco 2.95; Explorer plate and Explorer Ridge 3.05", "Endeavour: too few events, no share given"]),
    "recording windows: January 2012 to August 2015; Axial November 2014 to December 2016",
    "maps by year: Figure S6"]),

("S7", "From earthquakes to clusters", [
    ("Link between two earthquakes (Baiesi &amp; Paczuski 2004; Zaliapin &amp; Ben-Zion 2013, 2016)", ["each event is linked to the earlier one with the smallest η = t r<sup>1.6</sup> 10<sup>-M</sup>", "t: years between them; r: distance between epicentres in km, at least 0.5; M: magnitude of the earlier one", "depth is not used; the year before the window supplies earlier events only"]),
    ("Threshold", ["where the two parts of a two-part normal fit to log<sub>10</sub> η cross, one value for each segment", "Axial -6.43; Juan de Fuca Ridge -6.28; Blanco -6.00; Gorda Ridge -5.22; triple junction -5.10; Mendocino -4.94; Gorda plate -4.89; Gorda slab -4.21"]),
    ("Longest link", ["10 km, or the rupture length of the earlier event if that is longer", "rupture length: log<sub>10</sub> L = -2.44 + 0.59 M (Wells &amp; Coppersmith 1994); it passes 10 km at M 5.8"]),
    "events joined by links form a cluster",
    f"earlier version, not kept: one threshold for all segments and no limit on length. Blanco then had no more swarms than with shuffled times (50 % against 48 %). {N}"]),

("S8", "Swarm, or mainshock with aftershocks", [
    "clusters of 2 to 4 events: not typed",
    ("Rule 1: a swarm meets two of three conditions", ["the largest event is less than 0.5 above the second", "at least 20 % of the events come before the largest", "the chain of links is at least 2 deep on average, and fewer than half of the events are linked directly to the largest"]),
    "Rule 2: a swarm has a chain of links at least 5 deep on average",
    "both rules are shown; neither is preferred",
    ("One spot counted on its own", ["near Fortuna, 5 km around 40.59° N, 124.09° W, February 2014 to January 2015: 411 events at a nearly steady rate", "neither a swarm nor an aftershock sequence; it is in the Gorda slab segment"])]),

("S9", "Intervals and checks on the swarm shares", [
    "intervals: 1,000 resamples of whole clusters, 95 %",
    "shuffled times: 20 shuffles inside each station period, then the same links and rules. This gives the share that the event rate alone produces.",
    ("Known cases", ["Axial eruption, 24 April 2015: 601 of 645 events in swarms, both rules", "Gorda plate, M 6.8 of 10 March 2014: mainshock with aftershocks, both rules; 251 of 303 nearby events in its cluster", f"small mantle swarms at Blanco (Kuna et al. 2019): 58 listed, 22 of them in our recording gaps. Of the other 36, rule 1 finds 2 and rule 2 none. {N}"]),
    "order of the segments: the same in 48 of 48 combinations of catalog, magnitude, rule and label version",
    ("Done on an earlier version only", ["completeness raised by 0.3, other values of the exponent and threshold, and 100 catalogs with shifted positions", "they used one threshold for all segments; they were not run again with the final rules"]),
    "no significance test is made: the rules were set after seeing first results"]),

("S10", "Matching events between catalogs", [
    "candidate pairs: close in time and in distance",
    "weight of a pair: exp(-Δt<sup>2</sup>/2τ<sup>2</sup>) exp(-d<sup>2</sup>/2σ<sup>2</sup>), with τ and σ equal to the windows",
    "the set of one-to-one pairs with the largest total weight is kept",
    "windows of 10 s and 50 km; distance between epicentres when positions or depths are compared",
    ("Table 1", ["area: where both catalogs have events; months: when both run", "an event placed more than 50 km or 10 s off in either catalog counts as missed"])]),

("S11", "Positions of the plate boundaries", [
    ("Earthquake line", ["5 km bins along the boundary, at least 10 events", "position: densest point across the boundary, 1.5 km smoothing", "300 resamples of whole days; a bin is kept when at least half of them give a position", "offset from PB2002 (Bird 2003): median of at least 5 bins"]),
    ("Checks", ["same steps on other catalogs: Figure S3 for Mendocino, Table S2 for the north", "Blanco: same offset within 0.2 km in the comparison catalog"]),
    ("Northern sections", ["Juan de Fuca Ridge south of Axial, and from Axial to 47.5° N", "Endeavour and West Valley, 47.5 to 48.45° N", "Sovanco; Explorer Ridge, 49.1 to 50.3° N; Nootka fault zone", "north of 50.3° N there are 18 events: not tried"]),
    ("What the lines are", ["straight lines fitted to the earthquake line, one for each ridge segment or transform strand", "corners between the Gorda Ridge and the two transforms are drawn, not measured", "no line for Endeavour, Axial, western Sovanco, Nootka, Explorer Ridge and the subduction zone"])]),

("S12", "Offshore seismicity traces against mapped faults", [
    ("Finding traces", ["dense groups of epicentres: 10 events within 2 km", "a trace has at least 30 events, is at least 10 km long, at most 6 km wide, and three times longer than wide", "neighbouring pieces with the same strike are joined"]),
    ("Stability", ["20 runs on 80 % of the events and 20 runs with positions shifted at random by 2 km", "stable: found again in at least 80 % of both"]),
    "match with a mapped fault or plate boundary: within 6 km and 20° of strike",
    ("Result", ["41 traces, 46,858 events; 16 are stable", "24 follow something published, 4 do not, 13 are read as artefacts", f"none of the 4 is shown to be a new fault {N}"]),
    ("Do the stations draw the forearc traces?", ["January 2010: 1,125 offshore events, located with 137 land stations and no seafloor station", "the trace on the aftershock zone of the M 6.5 earthquake does not point at the stations (30 to 59° off): not a product of the network", f"another one, trending east-west, does (3 to 10° off): still open {X}"])]),

("S13", "Swarm share against plate age, sediment, heat flow and roughness", [
    f"not used in the text: 7 to 9 segments are too few, and the quantities change together {N}",
    ("Rank correlation across segments, rule 1", ["plate age -0.24 [-0.92, 0.78]", "sediment thickness -0.38 [-1.00, 0.51]", "seafloor roughness 0.35 [-0.58, 0.94]", "spreading rate -0.21 [-0.97, 0.74]", "heat flow 0.18 [-0.87, 0.88]; no heat-flow value for most events at Axial, Blanco and the Gorda Ridge"]),
    "plate age is negative in all four label sets; its interval includes zero in the main one",
    "computed before the change of segments of 18 December 2026 (Text S5), and not run again",
    "sources: Seton et al. 2020 (age, rate), Straume et al. 2019 (sediment), Global Heat Flow Database, release 2024 (<a href='https://doi.org/10.5880/fidgeo.2024.014'>doi:10.5880/fidgeo.2024.014</a>)"]),

("S14", "Alvin Canyon cluster: first motions, S/P ratios and waveforms", [
    (f"First motions, 12 earthquakes (Figure S18) {S}", ["155 first motions at 37 stations, read twice by eye without knowing the station or the event", "fault-end cluster: down at almost every station to the east, on land, and at most seafloor stations to the west; up mainly to the south-southeast",
        "this means compression close to east-west", "slip on a vertical fault striking 112° misfits 41 % of them; strike-slip would need a strike of 134° [132, 140]", "a thrust misfits 12 %, strike-slip within 20° of the fault 13 %: first motions alone do not separate the two",
        "on the mapped trace, 25 January 2013: up at most land stations; 8 of 10 stations shared with the fault-end cluster have the opposite sign", "a vertical fault near that strike would need left-lateral slip at the fault end and right-lateral slip on the trace; thrusts need only a change of dip, about 45° to 27°",
        "northern cluster, one earthquake: all 16 first motions fit a thrust"]),
    (f"S/P amplitude ratios, same earthquakes (Figure S19) {S}", ["why: a thrust and a strike-slip fault send out different amounts of S and P waves to the same station", "at 12 of 13 shared stations the ratio is larger for the fault-end cluster than for the group on the mapped trace, about twice as large on median",
        "against what each station usually records, the fault end is high, by a factor of 2.0 [1.3, 2.5] at 8 stations; the group on the trace is normal, 0.9 [0.6, 1.3] at only 4 stations", "first motions and ratios together fit two thrusts better than slip on the mapped fault for both groups",
        "that rests on the overall level of the ratios: if the level is left free, the two types are not separated", "for the fault-end cluster alone they are not separated either way", "event size does not explain the level: the ratio hardly changes with magnitude"]),
    (f"Long-period waveforms (Figure S20): {X}", ["test on three earthquakes with published thrusts (July 2004, August 2004, April 2017): thrusts come back within 8 to 24° of the published ones, in one of three crust models", "in the published crust model itself the 2017 earthquake does not come back. By the rule we set beforehand the method is then not accepted, so what follows is exploratory",
        "largest earthquake of the cluster, 20 March 2012, M 3.4 here and 3.7 in ComCat: a thrust fits 0.33 of the signal and fault slip 0.22; the difference [-0.02, 0.15] includes zero", "in the published crust model the two fit that earthquake equally well, 0.19 and 0.20", "four smaller earthquakes are fitted poorly (0.16 to 0.29); two of them lean towards fault slip, one with 7 stations", "a fifth, of January 2013, has only 4 usable stations and is left out"]),
    ("How first motions were read", ["the 12 largest earthquakes with P picks on 25 stations or more; vertical records, causal filters, signal at least 5 times the noise", "each record read twice in random order, with random sign changes: 163 of 164 pairs of readings agree", "station signs checked with three deep, distant earthquakes after removing the instrument response; B024, B031 and MPO are reversed; HBO and RER are left out; M08A and J25A are not checked",
        "takeoff angles from the Oregon margin model (Tréhu et al. 2018) and two variants, source depths of 5 to 20 km", "each hypothesis may turn by up to 20°; intervals from resampled stations"]),
    ("How S/P ratios were measured", ["2-8 Hz, causal filter, three components; P at least 3 times the noise and S at least 2 times the level before it: 147 ratios from 12 earthquakes", "P: largest amplitude up to 2 s after the pick; S: up to 3 s after the pick", "predicted from the same crust models and depths as the first motions, Vp/Vs of 1.75", "near the nodes the predicted amplitude is not allowed below 10 % of the largest",
        "score: share of wrong first motions plus the mean ratio misfit; 95 % intervals from 1,000 resamples of stations", "usual ratio of a station: median over at least 10 other offshore earthquakes 60 to 250 km away", "added after the first score: the overall level left free, other limits near the nodes, one station left out at a time"]),
    ("How waveforms were modelled", ["open broadband land stations within 250 km (12-20 s), or 400 km and 15-40 s for the two 2004 earthquakes", "our own wave solver for a layered crust, checked against the exact solution for a uniform medium", "all double couples on a 5° grid, 11 depths, 3 crust models (Tréhu et al. 2018 and two variants)", "each station may shift by up to 4 s; intervals from 500 resamples of stations", "stations whose amplitude is more than 6 times off are left out; this was added during the test"])]),

("S15", "Airgun shots in the catalog", [
    "72 events of 3 to 6 July 2012: 68 within 20 km of R/V Marcus G. Langseth at their origin time, 4 one minute apart and called probable",
    "the ship fired every 37.5 m, about once a minute",
    "they were found after the first cluster run at Alvin Canyon; labels, relocation and counts were then run again without them",
    "the relocated shots do not give a clear first motion, so they are not used to check station signs",
    "list by day: Table S3; positions: Figure S4; records: Figure S5; test of the velocity models: Figure S12"]),

("S16", "Relocating swarms", [
    ("October 2012 swarm at Blanco (Figure 8)", ["1,612 events; 962 relocated with GrowClust3D (Trugman et al. 2022), 839 in one linked cluster", "distance holding 90 % of the events: 1.2 km in the first hour, 4.4 km after 12 to 24 hours; 1.6 and 4.5 km in the comparison catalog, 1.9 and 4.8 km in this catalog, same 206 events",
        "growth with the square root of time fits D = 24.9 m<sup>2</sup>/s [23.3, 28.3] (5-95 %)", "the first radius is close to the location error, and over 48 hours no growth is preferred", f"the cause is not identified {X}"]),
    ("Waveform times", ["3-15 Hz, correlation of at least 0.7, pairs within 3 km", "at least 5 linking pairs for each merge"]),
    (f"The other 11 swarms {N}", ["7 at Blanco, 2 on the Gorda Ridge, 1 on the Juan de Fuca Ridge and 1 at Axial", "only Axial, April 2015, keeps enough linked events; its growth depends on how clusters are linked", "one front of 94 m per hour (Blanco, October 2013) disappeared once weak links were cut"]),
    (f"Depth {N}", ["no method resolves the depth of a swarm, at Axial or at Blanco", "test with synthetic data: the start depth and the velocity model limit the result, not the timing"])]),

("S17", "Velocity models", [
    ("Inversion", ["tomoDD (Zhang &amp; Thurber 2003): P and S times and double differences, for Vp, Vs and positions", "start: CRESCENT model on land, one-dimensional ocean model offshore", "first one model of the whole margin (6,856 events, misfit 0.36 to 0.29 s), then five tiles that start from it", "Mendocino-Gorda: 12,168 events, 0.32 to 0.24 s; Blanco: 4,374 events, 0.29 to 0.24 s; first set of tiles"]),
    ("Merging", ["a tile is used only where test anomalies are recovered; elsewhere the margin model is kept", "S velocity goes back to the margin model where Vp/Vs falls below 1.6", f"northern ridge tile: 16 % of a test anomaly recovered, left out {N}"]),
    ("Uncertainty", ["100 inversions with resampled data and starting models, on v0.4.2", "the spread was too narrow in a test with known answers: multiplied by 1.50 for Vp and 1.35 for Vs; right for Vp/Vs"]),
    ("Why offshore depths stay too deep", ["the starting model has no ocean mantle and is too fast near the seafloor", "offshore, rays are few and the tiles change it little: on the Gorda plate, 9 to 34 km deep, by 0.000 km/s on median", "the deep shift is there at the first relocation, before any tomography"]),
    ("Ray tracing", ["step of 10 km in the first builds: travel times too long", "with 1 km, the tiles still fail the comparison with published profiles", "it does not explain the deep events"]),
    ("Ocean columns (v0.5)", ["published crust, mantle and sediment velocities put in where the tiles are not resolved", "v0.5.2 agrees with published profiles at 10 of 10 places; events at Nootka are less deep, at Blanco deeper"]),
    "versions, outcomes and code: Table S4; depths by version: Figure S8"]),

("S18", "Station corrections and sediment", [
    ("Corrections", ["P and S corrections of the relocation at 703 stations; S minus P is read at stations with at least 50 P and 50 S picks", "a constant common to all stations cannot be read, so only differences between stations are used"]),
    ("Comparison with the models", ["S minus P time from the station down to 5 km below it, in each model", "one value for each seafloor site, averaged over years", "second test, free of the catalog: S delays measured under seafloor stations (Rychert et al. 2018; Zhu et al. 2020)", "rule set before the scores: a model agrees if the interval of the rank correlation is above zero and the scatter gets smaller"]),
    ("Corrected after the first scores", ["9 Axial sites had been counted as shelf because of their depth; without them the shelf and slope value is 0.57 (32 sites) instead of 0.60"]),
    "results: section 6, Figures S7 and S9; surveys: Table S5"]),

("S19", "b-values", [
    "main value: b-positive, from differences of at least 0.2 between successive magnitudes (van der Elst 2021)",
    "check: maximum likelihood above the magnitude of completeness",
    "both with the catalog magnitude and with our local magnitudes",
    "map: nearest 300 events within 40 km, drawn where the 95 % interval is narrower than 0.5",
    "a difference is called robust when both magnitudes and both estimators give the same order and the main intervals do not overlap",
    "a stretched magnitude scale changes b by itself; this is why both scales are shown"]),

("S20", "Crust or mantle: where it does not work", [
    "label: published depths, with the Moho 6 km below the seafloor",
    f"western strands of Blanco: hardly better than chance, 0.59 [0.51, 0.66], where 0.5 is chance and 1 is perfect {N}",
    f"Gorda plate and Explorer: chance is inside the interval {N}",
    "Mendocino: nearly all events are called mantle in every catalog, so there is nothing to separate",
    "picks alone, S minus P and distance, do less well than picks with our depths",
    "result at Blanco: Figure S13; the two published catalogs: Figure S14"]),

("S21", "Nootka and Explorer", [
    "events of two seafloor arrays: 1,052 of 2010 and 2,866 of 2014 (Hutchinson 2020; Hutchinson et al. 2023)",
    ("Are the other catalogs independent?", ["Littel et al. 2023: no, its picks include the stations of both arrays", "Merrill et al. 2022: no, the arrays are among its stations", "Earthquakes Canada: land stations"]),
    ("The list of Merrill et al. 2022 we could get", ["92,002 events in the CRESCENT viewer; the paper keeps 32,121 of 93,140", "it looks like the list before that selection; to be asked from the authors"]),
    "by magnitude, we hold 83 % of the 2014 array events above M 3.5, 54 % at 3 to 3.5, 22 % at 2.5 to 3, 4 % at 2 to 2.5, and almost none below",
    "studies found: Table S8; comparison: Figure S15"]),

("S22", "Relocating this catalog", [
    ("Test on 2,935 events that also have a published position", ["NonLinLoc, our picks, four velocity models, five regions", "rule set before the scores: worth doing for the whole catalog if it works in at least three of the five regions and is worse in none", "with terms learned from the catalog itself it passes at Axial and Nootka only, and makes Blanco worse in all four models", f"the whole catalog is therefore not relocated {N}"]),
    ("Terms learned from events held at published epicentres", ["closer to the published epicentres in all five regions on other days", "on the other half of each region the gain holds at Axial, Nootka and Mendocino, not at Blanco or off Oregon and Washington", "the terms matter more than the velocity model"]),
    ("Three regions relocated (Figures S16, S17, Tables S9, S10)", ["60,918 events, 60,598 located", "to be used: 26,133 at Axial, 1,437 at Nootka, 6,167 at Mendocino west of 124.6° W", "the other events keep the position of this catalog"]),
    ("Limits", ["positions inherit any shift of the published catalog", "depths are not resolved", "the limit at 124.6° W was chosen after the comparison"])]),
    ]
