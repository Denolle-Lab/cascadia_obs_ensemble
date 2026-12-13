# Swarm diffusivity at ridges and oceanic transforms (D-B190)

Written 2026-12-13 06:59 PST. Private (v6.3 is unpublished). Descriptive only: no fit was rerun and nothing was tested
(D-B187).

Files: the table is `results/marine_diffusivity.md` (also `.csv`), the figure is
`figures/marine_diffusivity_ranges.png`, and the code is `code/marine_diffusivity.py`. The r-t figures
(`figures/*_r_t_diffusion.png`) now draw the marine band in place of the Ross et al. (2020) band.

## One number for every paper

Every value is converted to D in m²/s in the convention of our fits, r = sqrt(4πDt). Papers write the front three
ways, and the factors matter. Ross et al. (2020) use r = sqrt(4Dt), so their D is π times ours. Talwani & Acree
(1984) use D = L²/t, which is 4π times ours. Krauss (2024) uses R = sqrt(πDt), 4 times ours.

To go from permeability to diffusivity I used D = k/(μS), with S the storage compressibility. I took
S = 7e-10 Pa⁻¹. Barreyre et al. (2018) use 7.5e-10 for layer 2A, and the Fisher et al. (2008) cross-hole
storativity over 300 m gives 3e-10 to 1e-9. For viscosity I took μ = 1e-3 Pa s for cold to warm basement water and
8e-5 Pa s for hot upflow (Barreyre et al. 2018 use 7.9e-5 at 350 °C). Where a paper gives its own storage and
viscosity, I used those. The thin lines in the figure show S from 1e-10 to 1e-9 Pa⁻¹, a factor of 0.7 to 7 on D.

Dikes and creep fronts move at a speed, not along a sqrt(t) curve. For them the table gives an equivalent
D = L²/(4πt): the D whose diffusion curve ends at the same distance after the same time. It is not a diffusivity,
and a constant-speed front gets a larger equivalent D the longer it runs. I computed it only where the paper gives
both the distance and the duration.

## The ranges

**Ridge axis and hydrothermal systems.** Tidal phase lags at vents give layer 2A permeabilities that convert to
D = 2.5-4.2 m²/s at EPR 9°46'N and 10-14 m²/s at Grotto on the Main Endeavour field (Barreyre et al. 2018). Tidally
triggered earthquakes at EPR 9°50'N give about 3 m²/s (Stroup et al. 2009). Single high-flux vents and Lucky Strike
reach 1,200-17,000 m²/s; layer 2B is 0.1-2.4 m²/s at the EPR and up to 180 m²/s elsewhere. Convection models of
fast ridges need only 0.1-0.9 m²/s (Coumou et al. 2009). The one direct swarm estimate at a ridge axis I found is in
Krauss (2024), for two Endeavour swarms in 2017: 0.63 m²/s in our convention for a swarm that grew 2 km in 100 h,
and 12 m²/s for one that stayed within 600 m in under an hour. The author calls the second value unrealistic.

**Ridge flank and upper crust.** Borehole packer tests mostly give 1e-6 to 0.14 m²/s, and below about 250 m into
basement 1e-5 to 1e-3 m²/s (Fisher 1998). At the kilometre scale, the Juan de Fuca flank packer tests at U1301B and
U1362A, the U1301B to 1027C cross-hole test and 3-D heat-flow models give 0.4-6 m²/s (Becker et al. 2013; Fisher et
al. 2008; Winslow et al. 2016). Regional estimates are larger: 2-D models, tidal loading and the drainage of the
pressure pulse the 1999 Endeavour swarm left in CORKs 25-34 km away give 140-1,400 m²/s (Davis et al. 2000, 2001;
Spinelli & Fisher 2004). The 2001 Middle Valley swarm left a pressure drop 30 km away that converts to 1.4-54 m²/s,
depending on the unknown fluid temperature (Davis et al. 2004, via Becker et al. 2025).

**Transform faults.** None of the transform papers I read gives a permeability or a diffusivity. They give where
fluids go. At Gofar and Shaka, seawater reached rocks at 900 °C or more, down to the brittle-ductile transition at
6-7 km (Gofar) and 22-24 km (Shaka) (Kohli et al. 2021). Gofar and Quebrada have damage zones at least 2 km wide
with 1.5-8 % fluid-filled porosity through the whole crust (Roland et al. 2012). Ambient noise at Blanco suggests
fluids below 15 km (Liu et al. 2025, abstract only). The one transform swarm whose migration its authors call
roughly diffusive, Gofar in December 2008 (20-100 m/h over a week; Liu, McGuire & Behn 2020), has an equivalent D of
1.5-37 m²/s.

**Dike-related migration.** The ridge dikes in Dziak et al. (2007) moved 5-60 km at 0.05-0.55 m/s, giving
equivalent D of 46-1,400 m²/s. For Axial in 2015, Wilcock et al. (2016) time the east-wall seismicity moving 2.5 km
south in about 1.5 h and the north-rift dike at 0.55 m/s for 1.8 h: 92-157 m²/s. The vertical magma ascent at
Axial in 2011 (1.5 km in 2.0-2.6 h; Dziak et al. 2012) gives 19-25 m²/s.

**Aseismic-slip fronts.** Kuna et al. (2019) list a duration and a speed for 26 creep-triggered swarms on the
Blanco Ridge (60-2,100 m/h over 0.1-12.5 h). Their equivalent D runs from 0.5 to 117 m²/s, median 2.6.
Roland & McGuire (2009) give 0.5-1 km/h for Gofar and Galápagos transform swarms but no durations.

**Onshore, for comparison.** Swarms and injections on land give 0.01-5 m²/s in our convention (Shapiro et al. 1997;
Delépine et al. 2004; Chen et al. 2012; Talwani & Acree 1984; Talwani et al. 2007). Ross et al. (2020) quote
0.03 m²/s for Cahuilla, but their own numbers (3,500 m in 120 days with r = sqrt(4Dt)) give 0.30 m²/s. In our
convention that is 0.0095 (quoted value) to 0.094 (their distance and time). The old band on our figures,
0.03-0.05 m²/s, was therefore off by a factor of π as well as being onshore.

## Where our swarms fall

The band now drawn on the r-t figures is 0.43-14 m²/s. It spans the kilometre-scale estimates converted from
permeability (rows marked * in the table).

AX-2015-04, D = 9.8 m²/s (6.1-15), lies inside the band, at the value of Grotto layer 2A (10-14). It is 10-16 times
below the equivalent D of the 2015 dike itself. Its envelope covers 8-24 h after t0, that is from 07:42 UTC, after
the east-wall migration (06:15-07:45) and during the north-rift dike (07:15-09:04). The envelope also moves with
the choice of origin by about as much as it grows.

BL-2012-10, D = 24.9 m²/s (23-28), sits at about twice the upper end of the band. It falls within the wider
ridge-axis and ridge-flank ranges (Wilcock & McNabb 1996 at Endeavour, 11-107; Hutnak et al. 2006, 0.14-143), the
Gofar 2008 front (1.5-37) and the upper end of the Blanco creep fronts. Five of the 26 Kuna swarms
have an equivalent D above 23. On a log-log plot its envelope grows with a slope of about 0.36 from 0.3 to 24 h,
flatter than diffusion (1/2) and far from a constant-speed front (1). It grows early, stays flat from 5 to 19 h, then
jumps at 20.8 h.

GR-2015-07 has no fit (19 events). Read off the figure, its events reach 0.30-0.38 km at 2-6 h, which is
0.3-1.3 m²/s, at the low end of the band. BL-2013-05 does not grow at all (two bins at 0.35 km).

## What this tells us, and what it does not

Against the onshore band, our two values looked 200 to 800 times too fast for fluid pressure (600 to 2,600 times
once the Ross convention is corrected). Against oceanic
crust they do not. The upper few hundred metres of ocean crust, layer 2A and the upper basement, carry
permeabilities that give 0.4-14 m²/s at the kilometre scale and up to 10³ m²/s regionally. So D alone does not rule
out pressure diffusion at either swarm.

D alone does not separate the mechanisms either. A Blanco creep front lasting a few hours gives the same equivalent
D as BL-2012-10, and so does the Axial 2011 magma ascent. The test is the shape of r(t), not the value of D. A
diffusing pressure front gives slope 1/2 on log-log axes, a creep or dike front at constant speed gives slope 1,
and a dike front is also fast (0.05-0.9 m/s). BL-2012-10 fits none of the three cleanly. AX-2015-04 is ten times
slower than the dike it follows and does not trace one sqrt(t) curve.

Depth is what the comparison needs and does not have. The permeable layer is shallow: below about 250 m into
basement, packer values drop to 1e-17 to 1e-16 m², or D = 1e-5 to 1e-3 m²/s. To diffuse at 25 m²/s, BL-2012-10
needs a fault-zone permeability near 2e-11 m² with cold water, or 1e-12 m² with hot water. Those are ridge-flank
upper-basement values, and nothing I read measures them at a transform or at seismogenic depth. The transform
papers give porosity and infiltration depth, not permeability. We also cannot place BL-2012-10 in depth: outside
Axial the relocated depths are not resolved (D-B191). Its start depth, 17.9 km below sea level, is a swarm median
that also carries the v6.3 offshore deep bias. At Axial the depths are resolved; the relocated cluster sits 2-3 km below the
seafloor, below most published Axial locations.

What this does not do: it does not test any mechanism, and it does not refit anything. The permeability
conversions depend on the assumed storage, which shifts D by a factor of 0.7 to 7. Several of the largest
ridge-flank values come only from abstracts or reviews (see below), and Becker et al. (2025) warn that the 1999
CORK estimate may include post-seismic strain.

## Papers I could not read

Abstract only, or values taken from a review:

- Davis et al. 2000, tidal loading, Juan de Fuca flank: https://doi.org/10.1029/2000JB900084
- Davis et al. 2001, pressure response to the 1999 Endeavour swarm: https://doi.org/10.1029/2000JB000040
- Davis et al. 2004, Middle Valley 2001 swarm (value via Becker et al. 2025): https://doi.org/10.1038/nature02755
- Fisher et al. 2008, cross-hole test (value also in the Fisher et al. 2014 review): https://doi.org/10.1029/2007JB005447
- Becker & Fisher 2000, Juan de Fuca flank packer tests: https://doi.org/10.1029/1999JB900250
- Hutnak et al. 2006, outcrop flow models: https://doi.org/10.1029/2006GC001242
- Spinelli & Fisher 2004: https://doi.org/10.1029/2003GC000616
- Becker & Davis 2003 (via Becker et al. 2025): https://doi.org/10.1016/S0012-821X(03)00160-2
- Barreyre & Sohn 2016 (numbers read in Barreyre et al. 2018): https://doi.org/10.1002/2015GL066479
- Crone et al. 2011, EPR 9°50'N: https://doi.org/10.1029/2011GL046820
- Crone & Wilcock 2005 (no numbers in the abstract): https://doi.org/10.1029/2004GC000905
- Hooft et al. 2010, 2005 Endeavour swarm and the 2.5-day vent response (no numbers in the abstract): https://doi.org/10.1029/2010GC003264
- Johnson et al. 2000, vent temperatures rising 4-11 days after the 1999 swarm: https://doi.org/10.1038/35025040
- Roland et al. 2012, Gofar and Quebrada porosity: https://doi.org/10.1029/2012JB009422
- Froment et al. 2014, Gofar damage zone: https://doi.org/10.1002/2014JB011270
- Roland, Behn & Hirth 2010, transform thermal models: https://doi.org/10.1029/2010GC003034
- Liu et al. 2025, Blanco ambient noise: https://doi.org/10.1093/gji/ggae318
- Chen, Shearer & Abercrombie 2012 (diffusion convention not checked): https://doi.org/10.1029/2011JB008973
- Talwani et al. 2007 (convention assumed as in Talwani & Acree 1984): https://doi.org/10.1029/2006JB004665
- Dziak & Fox 1999, Axial 1998: https://doi.org/10.1029/1999GL002332
- Bohnenstiehl et al. 2004, Endeavour 1999: https://doi.org/10.1029/2004GC000735
- Fox et al. 1995, CoAxial 1993: https://doi.org/10.1029/94GL02059

Not read at all (paywalled, blocked or not found):

- Prigent et al. 2020, transform peridotites and fluids: https://doi.org/10.1016/j.epsl.2019.115988
- Danré et al. 2022, aseismic slip in swarms (open access, but the site refused automated access): https://doi.org/10.1029/2022JB025571
- Shapiro et al. 2002, Soultz (Delépine et al. 2004 used instead): https://doi.org/10.1190/1.1451597
- Hainzl 2004: https://doi.org/10.1111/j.1365-246X.2004.02463.x
- Hasenclever et al. 2014: https://doi.org/10.1038/nature13174
- Coumou et al. 2008: https://doi.org/10.1126/science.1159582
- Fontaine & Wilcock 2007: https://doi.org/10.1029/2007GC001601
- Lowell & Germanovich 2004: https://doi.org/10.1029/148GM09
- Wilcock & Fisher 2004: https://doi.org/10.1029/144GM05
- Fox & Dziak 1998, North Gorda 1996 (values read in Dziak et al. 2007): https://doi.org/10.1016/S0967-0645(98)00081-2
- Dziak et al. 2003, vent response to the 2000 Blanco earthquake: https://doi.org/10.1130/0091-7613(2003)031%3C0119:HTCATS%3E2.0.CO;2
- Dziak et al. 2004, Lucky Strike swarm: https://doi.org/10.1029/2004JB003141
- McGuire 2008, Gofar recurrence: https://doi.org/10.1785/0120070154
- Gong & Fan 2022: https://doi.org/10.1029/2022JB024918
- Gong et al. 2023: https://doi.org/10.1029/2023GC011043
- Guo et al. 2018, Gofar: https://doi.org/10.1016/j.epsl.2018.07.037
- Shi et al., Geology: https://doi.org/10.1130/G49562.1
- Tolstoy et al. 2006, EPR 2006 eruption: https://doi.org/10.1126/science.1133950
- Tolstoy et al. 2001, Gakkel: https://doi.org/10.1130/0091-7613(2001)029%3C1139:SCOVAA%3E2.0.CO;2
- Not located: Hicks et al. 2020 (St Paul transform); Wolfson-Schwehr et al.; Liu, McGuire & Behn 2012 (JGR);
  Bohnenstiehl et al. 2002 (Blanco).
