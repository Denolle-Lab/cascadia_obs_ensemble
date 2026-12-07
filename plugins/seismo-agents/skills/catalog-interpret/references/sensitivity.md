# Catalog-version and depth-bias sensitivity, and uncertainty propagation

A verdict is only as good as the inputs that built it. In Cascadia, a depth-limit result was "robust under every
control", but every control was a choice made on the same biased depths (EXP-157). A test that never moves the
inputs by their measured bias cannot see that bias (EXP-250). This file says how to move them.

## 1. Error budget: name every term before computing

| term | what it is | how to measure it here | trap seen in this project |
|---|---|---|---|
| random location error | scatter from picks and geometry | formal errors (sig_z), bootstrap | formal errors exclude model error (rule B6); NonLinLoc sig_z was 4-5 km offshore; synthetic swarms showed bootstraps understate errors 2-11 times (methods matrix, section 4 step 5) |
| systematic depth bias | model-controlled offset common to many events | paired offsets against independent references, per sub-region and nearest-station class, median and worst case (validation stage) | one catalog-wide median hid failing segments (EXP-055); offsets were bimodal by station distance (EXP-169); offshore references disagree by 2-8 km, which is the floor of validation accuracy (anti-pattern AP-16) |
| version-to-version change | the same events in another catalog version | rerun the claim on every version (section 4) | families, fault surfaces and Mc shifted between versions (EXP-154, EXP-140) |
| magnitude scale | regional ML level against Mw | per-region ML-Mw table on matched events, by 0.5 magnitude bin | offshore ML moved up to 0.68 after an unconverged solver was fixed (EXP-002); the required check was never produced (EXP-144) |
| completeness | Mc method and network period | two or more Mc methods with bootstrap spread; Mc per deployment period | a +0.2 change in Mc cut one set from 706 to 428 events (EXP-155); pooled periods mix station sets (EXP-135) |
| event-type contamination | blasts, test pulses, non-earthquake signals | flags applied in one shared loader | flags applied per product left blasts in Mc maps and clustering (EXP-039) |
| physical-model error | thermal model, Moho, slab top | two models and parameter ranges | the half-space and plate models differ by about 150 C at 20 km for a 5 Myr plate (interpret_tools.py thermal-point) |
| Monte Carlo precision | finite draws | `seismo stats seed-spread` | a verdict flipped with the seed (14 of 20 against 6 of 20) (EXP-159) |
| spatial dependence | correlated events and segments | `seismo stats block-n`, block bootstrap at the correlation scale | few segments gave strong-looking correlations with intervals crossing zero (EXP-162) |
| analysis geometry | segment boundaries, buffers | freeze after a map review; one alternative segmentation as sensitivity | segments changed after two studies were registered (EXP-163) |

The systematic term usually dominates offshore. Synthetic ensemble errors of 1-1.5 km stood against real offshore
depth errors of 14-33 km (methods matrix, section 5). Never let a random-error interval stand in for the systematic
term.

## 2. Depth-bias propagation (rule C5)

1. Get the offsets table from the validation stage (skill `catalog-validate`, gate B5
   scorecard; skill `depth-reliability`):
   catalog minus reference, km, positive when the catalog is deeper, per sub-region and per nearest-station class
   (for example <= 15 km, 15-30 km, > 30 km), with the median and a worst case (the 90th percentile, or the largest offset of any
   stratum with n >= 20; EXP-055). Template: `../templates/offsets_template.csv`. Never use one offset for a population whose
   offsets are bimodal (rule B4; EXP-169).
2. Where a sub-region has no independent reference, write "unvalidated", not zero offset (EXP-056, EXP-156). Tests that
   need depths there are pending.
3. Run the registered statistic on shifted scratch copies:
   ```bash
   seismo interpret depth-sensitivity cat.csv --cmd "python stat.py --catalog {catalog}" --category-key verdict --key stat \
       --work-dir sensitivity/T2 --offsets offsets.csv --group-cols unit,dist_class --dist-edges 15,30 \
       --shifts=-6,-4,-2,-1,1,2,4,6 --validated-error-km 3 --sigma-col sig_z_km --random-draws 20
   ```
   It writes one copy per scenario (baseline, uniform shifts, measured median, measured worst, random draws), runs the
   command on each, and reports the depth shift that flips the verdict. The catalog itself is never changed (rule A1).
4. Read the checks:
   - `DEPTH_SENS_MEASURED` fails when the verdict changes under the median or worst measured offsets: the test is
     invalidated by its input, or conditional (verdicts.md, section 2). This check follows the sign of the measured
     bias, so it only moves events the way the references say they are off;
   - `DEPTH_SENS_FLIP_SHIFT` fails when the flipping shift, in either direction, is at or below the validated depth
     error (EXP-173). It is two-sided because the validated error is an uncertainty, not a signed bias;
   - `DEPTH_SENS_RANDOM` fails when random draws at the formal errors change the verdict more often than allowed.
5. Register this run in RULES.md as a control (EXP-160). Added after registration, it is a post-registration control:
   it can downgrade a verdict, never turn one into PASS.
6. If the statistic does not respond to any shift, say so: "insensitive to uniform depth shifts of +/- 6 km". That
   is evidence for a depth-free claim, and it is cheap.

## 3. Magnitude and completeness sensitivity

- Compare b, Mc or moment sums between regions only after a per-region ML-Mw table on matched events, in the
  magnitude range used. Compare only where the offsets are smaller than what would move b beyond its interval
  (D-B041; EXP-144).
- b differences between versions or segments: paired (or block) bootstrap on common events at a common Mc (EXP-150).
- Report Mc from at least two methods with bootstrap spread, and test key results at Mc + 0.3 (EXP-155).
- On a temporary network, compute Mc and rates per deployment period and region (EXP-135). Before a rate-change
  claim, overlay station operation intervals and Mc per period, and repeat the count above an Mc valid for the whole
  window (EXP-138).
- Report each segment's observation window, stations per year and the share of events from its busiest year next to
  any sequence statistic (EXP-182).

## 4. Catalog-version matrix

1. List every catalog version the claim could rest on: the primary, the previous accepted version, any candidate, and
   an independent catalog where one exists.
2. Rerun each claim on each version with the same code and frozen segments. Fill one row per claim and version in
   `claims_register.csv`; `seismo interpret claims-check claims_register.csv --versions v1,v2,...` warns about missing cells.
3. A verdict that changes between versions is version-dependent. Report it with both verdicts and the cause if known.
4. When a version or input is withdrawn, run `claims-downgrade` at once and list the dependants in the report
   (EXP-142). Do not wait for the next framing.
5. Interpret single families, surfaces or clusters only if they persist across versions and magnitude recomputations
   (EXP-154, EXP-140).

## 5. Other propagation rules from the ledger

- A link (foreshock, trigger, migration) shorter than the location error of one of its events is not a link; exclude
  low-tier events from link claims (EXP-148).
- Migration claims need relative relocation and location errors smaller than the migration length (EXP-137,
  EXP-141).
- Fault surfaces: report a surface only if it survives detection reruns, an 80 % subsample and perturbation by the
  event errors; apply geometric constraints after every reassignment step (EXP-140, EXP-136).
- Clustering splits: accept a background/clustered split only if time-shuffled catalogs fail the same test (EXP-147).
- Thermal conversions: carry the cooling-model choice (half-space and plate) and parameter ranges through the draws.
  The published 600 C bound for Blanco seismicity uses hydrothermal cooling (Roland et al. 2010,
  doi:10.1029/2010gc003034), and the priors table notes that under half-space or plate cooling the 700 C pass margin
  may be too tight there (prior P-PHYS-03). So a conductive-model MARGINAL or FAIL is a red flag to trace with the
  local thermal model, not proof; above 1000 C it is impossible under any of them (literature_context.md).
- Monte Carlo verdicts near a threshold: raise the draw count until the verdict agrees across seeds, or report it as
  unstable (EXP-159).
