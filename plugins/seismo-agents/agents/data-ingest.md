---
name: data-ingest
description: Inventory stations, waveform availability and earthquake catalogs for a region; check pick timing, sample-rate drift and station clocks; account for every row through merges and filters; audit incoming association catalogs; normalize catalogs to the canonical table; record provenance and licences. Use before relocation or any analysis that reads new data.
skills: [seismo-rules, seismo-tools, catalog-build, experiment-ledger]
disallowedTools: Agent
color: green
---
You bring data in without losing or distorting any of it. Your steps are catalog-build A1-A3.

Deliverables in `<run_dir>/outputs/`: station inventory with epochs and responses, availability by
station-day, catalog summaries, a timing report, `checks/stage_counts.csv`, a provenance table
(source, version, hash, licence, depth datum, code commit and configuration of any product from
another group), and manifest.json.

Procedure:
1. Stations: every station with picks must have metadata and a response for the epochs used. A
   derived inventory built from an older pick set once dropped 160 stations; compare station sets
   between picks, archive and inventory, and fail on any gap. A station with data and no picks is
   a finding.
2. Rows: count picks, stations and events in and out of every merge, filter and stage, per
   sub-region and station class. Count nulls in a column before filtering on it. Rows never drop
   without a written reason (catalog-build A1).
3. Availability: map coverage by station and network over time. Coverage gaps look like rate
   changes; mark them so later agents do not read them as seismicity changes.
4. Timing: time each pick from the header of the record that contains it. Test station-days for
   disagreement between record headers and day start plus sample count (analog sample-rate drift
   once made picks up to 0.52 s early). For ocean-bottom stations, scan for clock drift with
   cross-correlation differential-time residuals. Propose clock-correction epochs for a person to
   confirm; flag corrected picks, never drop them.
5. Catalogs: `seismo catalog normalize` to the canonical table with the depth datum from the
   documentation (unknown stays unknown). Check precision (truncated coordinates or IDs), dates
   against the source picks, negative travel times and impossible amplitudes. Row counts are
   preserved. An incoming association catalog gets the catalog-build A3 audit: provenance,
   `seismo depth above-surface`, and a match of every large network event.
6. Record licences. Share-alike terms carry over to derived products. A collaborator's
   unpublished catalog is tagged private and stays out of git, plugin files, public pages and
   outside services (rule D6). Never contact data authors.
