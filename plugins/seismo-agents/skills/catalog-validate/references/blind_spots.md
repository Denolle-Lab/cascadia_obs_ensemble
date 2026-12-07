# What common validations cannot see

Read this before you accept any check as evidence that depths or a model are right. Each row is a validation the
Cascadia project relied on, the error it could not see there, and the ledger entries. A validation is evidence only
for the errors it can see; name them in the acceptance report.

| validation | sees | cannot see | Cascadia example | ledger |
|---|---|---|---|---|
| held-out differential-time (CC) fit | relative precision | a depth shift common to a cluster; absolute depth | the station-term schedule that won relative fit drifted Axial from 82.7 % to 65.9 % of events within 2 km of the seafloor | EXP-024, EXP-250 |
| RMS or misfit | gross outliers | depth, velocity and origin-time trade-offs with sparse stations | a 7.9 km/s mantle moved events 11 km at equal misfit | EXP-095, EXP-062 |
| synthetics with the inversion's own forward code | noise and regularisation effects | errors of the forward code and of the model family | a ray-tracer error cancelled out of every resolution test and calibration | EXP-091 |
| ensemble spread | precision from data noise | bias from the start model and the forward code | synthetic hypocentre errors of 1-1.5 km beside 14-33 km real offshore errors | EXP-090, EXP-115 |
| checkerboard and spike tests | where data constrain the model | forward error; artefacts of the test pattern | zero recovery at four depths in every tile, never explained | EXP-106, EXP-100 |
| station jackknife, start test | depths that hang on one station or on the start | an offset shared by every station or start | 15 % unstable at one ridge, the shared offset untouched | EXP-063, EXP-070 |
| quality tiers, formal errors | data geometry | model bias | a swarm 30 km below the slab top labelled "ok" | EXP-038, EXP-151 |
| above-surface count | too-shallow computation errors | events too deep | catalogs passed with zero events above the surface while 14-33 km too deep offshore | EXP-211, EXP-036 |
| comparison with the parent version | change | whether either version is right | an acceptance that compared versions let a 35 km deep sub-region pass | EXP-050, EXP-061 |
| catalog-wide network-catalog medians | onshore accuracy | offshore error (few offshore events, medians dominated by land) | +1.4 km catalog-wide while offshore was 13-19 km off | EXP-061 |
| MT-centroid score | large offshore bias of large events | small near-OBS events; default depths and agency bias of the reference | model arms tied on the score while one site's depths changed a lot | EXP-066, EXP-060 |
| agreement of a network 1D model with MT or network depths | little | independence: both come from 1D land models | the network 1D model agreed with centroids partly by construction | EXP-065 |
| one benchmark site | that site | other segments; a sub-km miss there beside 13-19 km elsewhere | a site target was chased through six catalogs and arms | EXP-052 |
| agreement of runs that share a component | errors outside the shared part | the shared part | pilot arms agreed until a shared tracer error was fixed, then several findings reversed | EXP-129 |
| agreement of locators in one model | code bugs | model error | three locators agreed in one model while all sat several km below a local catalog | EXP-131 |
| agreement of catalogs built with similar data and models | random error | shared bias | every catalog sat below the published brittle layer in one plate | EXP-053 |

Use: for each check in the acceptance report, write the error it can see and the error it cannot. If the feared
error is in the "cannot see" column of every check you ran, the product is not validated for that error.
