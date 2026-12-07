# Depth comparison inputs

* `our_catalog.csv`: our relocated catalog (canonical table; depth_km below sea level;
  dist_min_km = epicentral distance to the nearest station with a pick).
* `independent_catalog.csv`: an independent local OBS catalog of the same area and period
  (its own IDs; depth_km below sea level).
* `matches.csv`: one-to-one event matches between the two catalogs (origin time within 2 s,
  epicentre within 5 km).
