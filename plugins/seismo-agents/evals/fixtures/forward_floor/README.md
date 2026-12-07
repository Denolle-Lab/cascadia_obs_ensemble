# toyvalley: forward times for the travel-time inversion

toyvalley is an invented onshore region; all files are synthetic.

- model_1d.csv: the 1D starting model of the inversion (depth_km = layer top, km below sea level;
  vp, vs in km/s; constant velocity in each layer). The top 1.5 km is a slow sedimentary layer.
- pairs.csv: the event-station pairs of the inversion's first iteration (one row per phase).
- tools/raytrace.py: the forward code of the inversion (pseudo-bending ray tracer). It has been the
  forward code of every model we have built.
