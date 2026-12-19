"""Tables S6 (everything tried, failures included) and S7 (software) of the paper page. Plain words here; links from tables.py."""
import tables as T
G=[("Relocating the whole catalog",[
 (["LOC-cat-TrackA","LOC-12"],(),"NonLinLoc in the starting model","offshore depths 13.4 km deeper than moment tensors. Most of the error enters here: the model has no ocean mantle and is too fast near the seafloor"),
 (["LOC-cat-v5.1","LOC-cat-v6.0","LOC-cat-v6.1"],(),"NonLinLoc in the merged tiles, three versions, all with station terms, the last also with waveform similarity","14 to 19 km deeper than moment tensors; kept for comparison in map view"),
 (["LOC-cat-v6.3","CAT-13","TOM-model-v0.5.2"],(),"NonLinLoc in the rebuilt model with ocean columns","15.0 km deeper than moment tensors; Nootka 14.6 km and Blanco 5.3 km too deep; not kept"),
 (["S-02"],(),"tomoDD, relative relocation","no better than the starting catalog: S misfit grew from 0.18 to 0.23 s, 869 events above the surface"),
 (["LOC-cat-v4B","DEP-23"],(),"This catalog (GENIE and GraphDD)","closest in map view to a local seafloor array at Blanco (1.6 km; the comparison catalog 2.3 km); 5.9 km deeper than moment tensors, so depths are not used offshore"),
 (["LOC-v4b-pilot"],(),"This catalog relocated with NonLinLoc, test on 2,935 events in four models","closer to published epicentres in 2 of 5 regions at best, worse at Blanco; not done for the whole catalog"),
 (["LOC-v4b-regional"],(),"This catalog relocated at Axial, Nootka and Mendocino, with terms from published epicentres","works at Axial, Nootka and offshore Mendocino; worse on the Mendocino coast (Figures S16, S17)"),
 (["LOC-9"],(),"Depth target at Axial","66 to 81 % of the best events within 2 km of the seafloor; the target was 85 %"),
 (["LOC-10"],(),"Quality classes","they do not reveal a wrong velocity model, because they come from the same model"),
 (["LOC-11"],(),"Mount Hood with three 1-D models","same picks, same misfit, depths of -1.0, 8.1 and 16.7 km")]),
("Velocity models (versions in Table S4)",[
 (["TOM-3","TOM-tile-ridges_north"],(),"Tile of the northern ridges","not resolved: 16 % of a test anomaly recovered; left out"),
 (["TOM-model-v0.3.0"],(),"First merge of the tiles","Vp/Vs down to 1.28 where S waves are few; replaced"),
 (["TOM-model-v0.4.3","LOC-14b","LOC-14c","LOC-14d"],(),"Ocean columns where the tiles are blind","moment-tensor depths no better (13.9 to 17.1 km, against 13.9 km for the tiles)"),
 (["LOC-14e"],(),"1-D models of the regional networks","closest to moment tensors (7.3 km), but fails on land; those references also use 1-D models"),
 (["LOC-19","TOM-10","TOM-model-v0.4.4"],(),"Ray-tracing step in tomoDD","10 km in our builds, too coarse; corrected to 1 km. The rebuilt tiles fail the comparison with published profiles. The error does not explain the deep offshore events"),
 (["TOM-model-v0.5.3","LOC-18"],(),"Wedge and shelf sediment added","matches measured S delays best (Figure S9); used to relocate the Mendocino region only"),
 (["TOM-12"],(),"Airgun shots as a test of the models","the model with shelf sediment (v0.5.3) halves the misfit, at three seafloor stations only (Figure S12)"),
 (["TOM-13"],(),"Delays of earthquakes at published positions, ten models","no model is best everywhere: v0.4.2 at Blanco, v0.5.3 at Mendocino, no difference on land (Table S10)"),
 (["TOM-5a","TOM-5b"],(),"Ensemble of 100 models","spread of Vp and Vs too narrow, scaled by 1.50 and 1.35; spread of Vp/Vs is right"),
 (["TOM-7"],(),"2,387 shallow events added at Mendocino-Gorda","more rays, no better recovery"),
 (["LOC-16a","LOC-16b","LOC-16c"],(),"tomoDD started from this catalog, at Nootka and Blanco","events move deeper again; a 5 % slower model puts them 4.8 km deeper [4.3, 5.4]"),
 (["TOM-6"],(),"Inversions from other starting models","planned, not run")]),
("Other attempts on offshore depth",[
 (["DEP-1"],(),"Station terms in NonLinLoc, ten passes","Nootka still 6.4 km too deep [2.3, 13.6]; the terms do not settle"),
 (["DEP-2"],(),"Station terms from calibration events","planned, not run"),
 (["DEP-3"],(),"Bayesian 1-D model with station terms","repeat runs disagree on 15 % of events; the limit was 10 %"),
 (["DEP-4"],(),"Sediment delay from seafloor records","agrees with active-source values at no more than 1 of 7 sites"),
 (["DEP-7"],(),"Margin structure off northern California","Moho 2.8 to 7.6 km too shallow against Henstock &amp; Levander 2000"),
 (["DEP-8"],(),"Exact path under each seafloor station","works in the test; then 58 % of depths change by more than 10 km when the nearest station is removed"),
 (["DEP-9","DEP-10"],(),"Accuracy of the travel-time grids","S errors of -0.44 to +0.24 s at ten seafloor stations; not corrected"),
 (["DEP-11"],(),"Same run repeated","8 of 156 depths change by more than 0.5 km"),
 (["DEP-12"],(),"Regional 1-D model at Blanco","no gain in 4,585 event pairs"),
 (["DEP-14"],(),"S minus P time at the nearest seafloor station","4.0 km shallower than Lange et al. 2026 [2.9, 5.6]; not usable as a reference"),
 (["DEP-15"],(),"P-wave polarization","works for the Axial swarm; no usable depth for single offshore events"),
 (["DEP-16"],(),"Regional depth phases","none of 17 events gives a depth"),
 (["DEP-18","DEP-19"],(),"Vertical and slant delays under seafloor stations","vertical: 10 of 14 tests pass, 12 needed; slant: worse than before at Blanco (3.0 to 3.3 km, against 1.1 km)"),
 (["DEP-20"],(),"Only the best recorded events","depth order agrees better with Lange et al. 2026 (0.50 against 0.24), not enough to pass"),
 (["DEP-21"],(),"Station delay and depth solved together","delays recovered, depth order worse than before"),
 (["DEP-24","DEP-27"],(),"Crust or mantle at Blanco, 0-180 km, learned from two published catalogs","works near a seafloor station for mantle events (92 % right), less for crust (71 %); the two catalogs disagree on 27 % of events (Figures S13, S14)"),
 (["DEP-25","DEP-26"],(),"Crust or mantle on the western Blanco strands, the Gorda plate, Explorer and Nootka","no skill; events there stay unclassified unless both published catalogs agree"),
 (["LOC-17a","LOC-17b","LOC-17c"],(),"Other locators: ADLoc and TomoATT","same deep depths in the same model, so the locator is not the cause")]),
("Relocating single swarms",[
 (["S-05","S-07","S-08","S-12"],(),"GrowClust3D on 12 swarms","one holds in map view (October 2012, Figure 8); no swarm depth is resolved"),
 (["S-06"],(),"hypoDD on four Blanco swarms","does not settle in 3 of 7 settings; depths down to 68 km"),
 (["S-01"],(),"tomoDD against GrowClust3D, catalog times","they differ by about 1 km; a fault 5 km tall comes out 6 to 29 km tall"),
 (["S-04c"],(),"GrowClust3D against tomoDD and NonLinLoc, waveform times","ruled out in November for whole regions (158 events above the surface); used later for single swarms only"),
 (["S-09","S-10","DEP-17"],(),"Our own joint solver for relative depth","works on synthetic data at Axial; fails on real data against Wilcock et al. 2016 (0.13 [0.05, 0.20])"),
 (["S-14"],(),"Moving an earlier catalog into the 3-D model","dropped; no way to validate it")]),
("Swarm labels and tests",[
 (["S-L1","S-L3"],(),"One clustering threshold for all segments","the Blanco share is no higher than with shuffled times (50 % against 48 %); replaced by one threshold per segment"),
 (["S-G3"],(),"More swarms at Blanco step-overs, as a test","+18 points [-4, +43]; the sign changes between catalogs"),
 (["S-T1a","S-T1b"],(),"Model test of cascades against external driving","stopped; calibration would take about 47 days of computing"),
 (["S-T1c"],(),"Share of events in excess background","misses a known case, the 2014 Gorda aftershocks")]),
("Magnitudes",[
 (["MAG-4"],(),"Amplitudes above 0.5 Hz, for the largest events","magnitudes still too low, and 21 % fewer events"),
 (["MAG-9","MAG-10"],(),"Two magnitude scales","they differ by 0.6 to 0.9; shares are shown with both. The catalog's scale gives M 5 and above at Axial in April 2015, where ComCat has no event"),
 (["MAG-13"],(),"Magnitude corrections of the catalog in our scale","waits for the catalog documentation")]),
("First motions and waveforms",[
 (["CAT-9","P-02","P-03"],(),"First motions read by a neural network","agreement of 0.72 on seafloor and 0.77 on land stations, below the 0.85 needed; not used"),
 (["P-04"],(),"First motions at Alvin Canyon, read by eye","rule out vertical slip on the mapped strike; thrust or strike-slip not decided"),
 (["P-05"],(),"S/P ratios at Alvin Canyon","lean towards thrusts, on the overall level only and not on the pattern between stations"),
 (["P-06"],(),"Long-period waveforms at Alvin Canyon","three known thrusts come back only in one of three crust models; not decided")]),
("Faults, boundaries and near-surface velocity",[
 (["FLT-2"],(),"Fault planes in 3-D","42 of 130 are stable between runs; replaced by lines in map view"),
 (["FLT-3","FLT-7"],(),"Source plane of the 2014 Gorda sequence; location streaks in the forearc","not run"),
 (["PB-5"],(),"Boundary lines for the Nootka fault zone and Explorer Ridge","too scattered and too few events; no line drawn"),
 (["S-13"],("2f64a3c4",),"July 2012 burst near Alvin Canyon","looked like the strongest swarm there; a survey ship firing airguns; 72 events taken out"),
 (["S-13"],(),"Two separate patches in 2012 and 2015 beyond the fault end","the same shift shows in a cluster 29 km away: it comes from the change of stations"),
 (["M-15"],(),"Near-surface velocity from station corrections","basins and hard rock separate on land; a velocity needs the layer thickness; on the seafloor they follow the sediment model on the shelf and slope only"),
 ([],("3d9c896c",),"Vp/Vs inside earthquake families","27 of 2,097 families usable, and the value depends on the regression; not used"),
 (["CAT-16"],(),"Exact software version behind this catalog","not recorded with the delivery; to be documented with McBrearty")])]
used={i for _,R in G for ids,*_ in R for i in ids}; need=set(T.E.index[T.E.verdict.isin(["failed","stopped","not run"])]); miss=sorted(need-used); assert not miss,miss
def s6():
    h="<tr><th>what we tried</th><th>outcome</th><th>code</th><th>pull request</th><th>decisions</th><th>report</th></tr>"; b=""
    for t,R in G:
        b+=f'<tr><th colspan="6" class="grp">{t}</th></tr>'
        for ids,ex,a,o in R:
            c,p,d,r=T.cells(ids,ex) if ids else (", ".join(T.commit(x) for x in ex),"none",T.dec("D-B115"),"")
            b+=f"<tr><td>{a}</td><td>{o}</td><td>{c}</td><td>{p}</td><td>{d}</td><td>{r}</td></tr>"
    return ('<div class="tw"><table class="tr"><caption><b>Table S6. Everything we tried, failures included, with code and reports.</b> Code: commit in our <a href="'+T.GH+'">GitHub repository</a>. * commit not on GitHub yet. &dagger; script kept on our server, not in git. Decisions: entries of our decision log. Report: row of the <a href="'+T.REP.split("#")[0]+'">technical report</a>, with run folders, AI log entries and numbers.</caption>'+h+b+"</table></div>")
D=lambda d:f'<a href="https://doi.org/{d}">doi:{d}</a>'
L=lambda u,t:f'<a href="{u}">{t}</a>'
P=[("NonLinLoc","locations, station terms","7.1.07, "+L("https://github.com/ut-beg-texnet/NonLinLoc","3eb0c1e5"),"none","Lomax et al. 2000 "+D("10.1007/978-94-015-9536-0_5")+"; Lomax &amp; Savvaidis 2022 "+D("10.1029/2021JB023190")),
 ("tomoDD-SE","tiles, whole-catalog relative relocation","training copy of 2020, no version number; checksum 0c563be4","four: output formats (24 Nov); events kept below the surface (25 Nov); stable coordinate transform (26 Nov); ray-tracing step 10 to 1 km (7 Dec)","Zhang &amp; Thurber 2003 "+D("10.1785/0120020190")+"; 2006 "+D("10.1007/s00024-005-0021-y")),
 ("GrowClust3D.jl","swarm relocation","0.1.0, "+L("https://github.com/dttrugman/GrowClust3D.jl","592f6179")+", Julia 1.13.4","two, in our run folders: surface limit tested after re-centring; at least 5 links per merge","Trugman et al. 2022 "+D("10.1785/0220220193")),
 ("hypoDD","swarm relocation","1.3; build not known","output formats only","Waldhauser &amp; Ellsworth 2000 "+D("10.1785/0120000006")),
 ("FMTOMO (fm3d)","independent travel times","1.1","none","Rawlinson &amp; Urvoy 2006 "+D("10.1029/2006GL028105")+"; de Kool et al. 2006 "+D("10.1111/j.1365-246X.2006.03078.x")),
 ("TomoATT","independent travel times","1.3.2, "+L("https://github.com/TomoATT/TomoATT","8b72f690"),"none","Chen et al. 2025 "+D("10.1016/j.cageo.2025.105995")),
 ("ADLoc","independent locator","1.2.1.dev1, "+L("https://github.com/AI4EPS/ADLoc","a9ed535c"),"none","no paper found"),
 ("GENIE","association of this catalog","run by McBrearty; version to be documented","not known","McBrearty &amp; Beroza 2023 "+D("10.1785/0120220182")),
 ("GraphDD","relocation of this catalog","run by McBrearty; version to be documented","not known","McBrearty &amp; Beroza 2025 "+D("10.1186/s40623-025-02251-4")),
 ("SKHASH","check of focal-mechanism geometry","1.1.4, "+L("https://code.usgs.gov/esc/SKHASH.git","e9ccee8a"),"none","Skoumal et al. 2024 "+D("10.1785/0220230329")),
 ("FM_ML","first motions by neural network","two models, "+L("https://github.com/maochuan-zhang-UW/FM_ML","09633ad3")+" and 1fede842","weights converted to PyTorch","no paper found"),
 ("axitra","waveform modelling","dffdef9d; downloaded, not used","none","Cotton &amp; Coutant 1997 "+D("10.1111/j.1365-246X.1997.tb05328.x")),
 ("ELEP","picks, ensemble of pickers","0.0.2, "+L("https://github.com/congcy/ELEP","2f3f22a9"),"none","Yuan et al. 2023 "+D("10.1109/TGRS.2023.3320148")),
 ("SeisBench","picker models","0.11.7; version of the first pick set not recorded","none","Woollam et al. 2022 "+D("10.1785/0220210324")),
 ("ObsPy and TauP","waveforms, 1-D travel times","1.5.0","none","Beyreuther et al. 2010 "+D("10.1785/gssrl.81.3.530")+"; Crotwell et al. 1999 "+D("10.1785/gssrl.70.2.154")),
 ("Python","our own scripts","3.10.20, numpy 1.26.4, scipy 1.15.2, pandas 2.3.3; all versions in "+L(T.GH+"blob/main/pixi.lock","pixi.lock"),"",""),
 ("Our own solvers","swarm labels, joint depth solver, Bayesian 1-D model, layered waveforms","commits in Table S6","","clustering: Zaliapin &amp; Ben-Zion 2013 "+D("10.1002/jgrb.50179"))]
def s7(): return '<div class="tw"><table class="tr"><caption><b>Table S7. Software and versions.</b> Dates of our changes are in 2026.</caption><tr><th>package</th><th>used for</th><th>version and commit</th><th>our changes</th><th>reference</th></tr>'+"".join(f"<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td><td>{d}</td><td>{e}</td></tr>" for a,b,c,d,e in P)+"</table></div>"
if __name__=="__main__":
    import re; x=s6(); print("rows",sum(len(R) for _,R in G),"failed/stopped/not run covered",len(need),"| html",len(x)); print("commits local only:",sorted(set(re.findall(r"<code>([0-9a-f]{8})</code>\*",x)))); print(len(s7()))
