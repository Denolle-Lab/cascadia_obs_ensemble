#!/usr/bin/env bash
# v4B ingest step 2b: the plugin's depth, region and gate tools on both depth-datum readings (rule B7).
# Inputs: RUN/work/tool_input_R1.csv, tool_input_R2.csv (i2a_tool_inputs.py). Outputs: RUN/checks/tools/*.
# Every tool prints one JSON object; exit 2 = the check failed (a finding), 1 = could not run (reported as error).
set -u
RUN=${V4B_INGEST_RUN:-/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/ingest}
S=/home/mdenolle/wt_agents_v1/plugins/seismo-agents/bin/seismo
REG=/home/mdenolle/wt_agents_v1/plugins/seismo-agents/regions/cascadia.yaml
BOUNDS=/home/mdenolle/wt_agents_v1/plugins/seismo-agents/knowledge/literature-priors/cascadia_bounds.csv
GRID=/wd1/mdenolle_data/reloc_v5/topo/earth_relief_01m_g.nc
O=$RUN/checks/tools
mkdir -p "$O"
run() {  # name, command...
  local name=$1; shift
  nice -n 10 "$@" > "$O/$name.json" 2> "$O/$name.stderr"
  echo "$name exit $?" | tee -a "$O/exit_codes.txt"
}
: > "$O/exit_codes.txt"
for R in R1 R2; do
  IN=$RUN/work/tool_input_$R.csv
  # above the solid surface: earth_relief 01m grid (region config) and the D-B068 merged surface column; any height
  # (tol 0, D-B055: no event above) and the tool default tolerance (0.1 km)
  run above_${R}_er01m_tol0     $S depth above-surface "$IN" --surface "$GRID" --var z --units m --datum sea_level --tol 0 --out "$O/above_${R}_er01m_tol0.csv"
  run above_${R}_er01m_tol0.1   $S depth above-surface "$IN" --surface "$GRID" --var z --units m --datum sea_level --tol 0.1 --out "$O/above_${R}_er01m_tol0.1.csv"
  run above_${R}_merged_tol0    $S depth above-surface "$IN" --surface-col surface_km_merged --datum sea_level --tol 0 --out "$O/above_${R}_merged_tol0.csv"
  run above_${R}_merged_tol0.1  $S depth above-surface "$IN" --surface-col surface_km_merged --datum sea_level --tol 0.1 --out "$O/above_${R}_merged_tol0.1.csv"
  # tectonic units (the slab unit depends on depth, hence one assignment per reading)
  run units_$R $S region units "$REG" "$IN" "$O/units_$R.csv" --depth-col depth_km
done
# deep side (rule A2): D90 below the solid surface per unit against the region's bounds table (gate B1), per reading;
# the units file of each reading carries depth_km below sea level under that reading
for R in R1 R2; do
  run physdeep_$R $S validate physical-deep "$O/units_$R.csv" --surface-col surface_km_merged --datum sea_level \
      --unit-col unit --bounds "$BOUNDS" --out-dir "$O/physdeep_$R"
done
# oceanic-plate units: temperature at the D90 depth (plate cooling, HSC and GDH1), both readings of the depth as given;
# the tool marks other unit types not_applicable
run thermal_d90 $S interpret thermal-d90 "$O/units_R1.csv" --age-col age_myr --seafloor-col water_depth_km_merged \
    --depth-col depth_as_given_km --group-col unit --datum both --region-config "$REG" --near-km 15 \
    --dist-col dist_min_S_km --out "$O/thermal_d90.csv"
echo "done $(date)"
