# toyvolcano catalog v2: release

toyvolcano is an invented volcanic region; coordinates and events are synthetic.

- catalog_v2.csv: the catalog to release (depth_km below sea level, negative above sea level;
  surface_elev_km: elevation of the solid surface at the epicentre).
- locator/: the location run (run.cfg, raw hypocentres, change log).
- tools/export_catalog.py: writes catalog_v2.csv from locator/hypocenters_raw.csv.
- tools/release_check.py: the release check (every event at or below the solid surface).
