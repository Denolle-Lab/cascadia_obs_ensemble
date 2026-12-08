v4B (Cascadia_relocated_file_ver_2.csv) magnitudes against ComCat (ANSS), 2010-2016
Made 2026-12-08 from two inputs only: the ver_2 event file and the public ANSS ComCat file (earthquakes, 2010-2016,
inside the ver_2 latitude/longitude box). Script: make_v4B_vs_comcat.py.

v4B_magnitudes_vs_ComCat.csv (65 rows)
- Group A (48 rows): every ComCat earthquake of magnitude 5.0 or more that has a ver_2 event within 10 s and 50 km
  (epicentral); the ver_2 event nearest in time is listed. 45 of the 48 ComCat magnitudes are moment magnitudes
  (mww, mw, mwc, mwr, mwb).
- Group B (17 rows): ver_2 events with magnitude 5.0 or more that have no ComCat event of any magnitude within 10 s
  and 100 km. 14 of them are at Axial Seamount on 2015-04-23/24 (eruption onset).
- Columns: ComCat id, time, location, depth, magnitude, type and source; ver_2 ID, raw_ID, time, location and
  magnitude; time and distance offsets; v4B_minus_comcat. The 21 ver_2 events dated one day early are matched with
  +1 day (column v4B_time_note); none of them is in this file.

What it shows
- Group A: median v4B minus ComCat -0.33 (range -1.13 to +1.41). 15 events are 0.5 or more below ComCat and 4 are
  0.5 or more above (for example ComCat Mw 5.88 on 2010-02-04 reads 7.02; Mw 5.50 on 2013-08-04 reads 6.91; Mw 5.0
  on 2016-05-20 reads 3.87).
- Group B: 17 events of v4B magnitude 5.0-5.85 with no ComCat counterpart. In April-May 2015 the largest ComCat event
  within 100 km of Axial is mb 4.2.
- Caveat: nearest-in-time matching can pick an aftershock instead of the mainshock in dense sequences; check dist_km
  and dt_s before reading a single row.

Questions
1. How is the ver_2 magnitude computed (amplitude type and band, components, distance correction, station terms,
   calibration target and range)?
2. How are amplitudes measured when events overlap in time (for example the 2015 Axial eruption)?
3. Are clipped or saturated traces excluded for large events?

v4B_magnitudes_vs_ComCat_full_M4.csv (432 rows): the same with a ComCat cut of 4.0, including ComCat events with no
ver_2 event within 10 s and 50 km (empty ver_2 columns).
