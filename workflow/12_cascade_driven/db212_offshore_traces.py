#!/usr/bin/env python
"""D-B212 (2): offshore faults as map-view line traces from v4B epicentres.

Plan EL-333. Rules: FINAL_DB212/faults/DB212_2_RULES.md (git copy in
workflow/12_cascade_driven/DB212/DB212_2_RULES.md), written before any trace was fitted.
Epicentres only (D-B211): no depth, no dips. ComCat focal mechanisms are not read.
Epicentral uncertainty: 2 km (not spatial_sigma, D-B212 (1)).

Stages
  scope    counts per region (no fitting)
  fit      --regions BL [GM JE FA]: traces, stability draws, literature geometry match, edge
           check, provisional class, members (private), preliminary map
           --seed S (other than 20261215) writes only a stability seed check
  combine  reads doi_resolution.csv and the region pickles; final classes, CSV, GeoJSON,
           combined GeoJSON (v1 3D onshore + v4B traces offshore), final maps, run_meta
  sanity   one trace: n and length from the GeoJSON against the catalog rows

Outputs on /wd1 only (private: v4B is McBrearty's unpublished GENIE catalog).
Code only in git, no data.
"""
import argparse
import glob
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyproj import Geod, Proj  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

RUN = '/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream'
V4B = f'{RUN}/ingest/v4B_events.parquet'
OUT = f'{RUN}/FINAL_DB212/faults'
AXES_V4B = f'{RUN}/FINAL_DB212/plate_boundaries/plate_axes_v4B.csv'
REPO = '/home/mdenolle/wt_v4b_ds'
AXES_V2 = f'{REPO}/data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv'
PB2002 = f'{REPO}/data/tectonics/PB2002_boundaries.json'
V0LIT = f'{REPO}/data/faults/v0/fault_surfaces_v0_literature.csv'
V0TR = f'{REPO}/data/faults/v0/fault_surfaces_v0_traces.csv'
GEBCO = '/wd1/mdenolle_data/external_geo/derived/gebco_subset/gebco_2026_cascadia.bil'
WATT = '/wd1/mdenolle_data/external_geo/pbv2_usgs_watt2026_cascadia_offshore/cascadia_offshore_qfaults.zip'
GAF = '/wd1/mdenolle_data/external_geo/pbv2_gem_gaf/gem_active_faults_harmonized.geojson'
V1 = '/wd1/mdenolle_data/catalog_v5/v5.1_analysis/faults/fault_surfaces_v1.geojson'

# ---- registered rules (DB212_2_RULES.md) ----
N_SEL_EXPECTED = 134054          # D-B212 (1) v4B p80 selection
EPS_KM, MINPTS = 2.0, 10         # density grouping
NMIN, LMIN, WMAX, ASPECT = 30, 10.0, 6.0, 3.0
MINCHILD = 0.10                  # a GMM split leaving < 10 % in one child -> median cut
NOSPLIT_KM, MERGE_STRIKE, MERGE_GAP = 2.0, 15.0, 5.0
SIG_PERT = 2.0                   # km, 1 sigma per horizontal coordinate
WMAX_PERT = float(np.hypot(WMAX, 2 * SIG_PERT))
NDRAW, FRAC = 20, 0.8
MATCH_STRIKE, MATCH_LAT, MATCH_OVERLAP, STABLE_SCORE = 15.0, 3.0, 0.5, 0.8
LIT_DIST, LIT_STRIKE = 6.0, 20.0
EDGE_KM, EDGE_FRAC = 3.0, 0.5
SEED = 20261215

REGIONS = {
    'BL': dict(name='Blanco', lat=(42.9, 44.9), lon=(-131.0, -126.3)),
    'GM': dict(name='Gorda-Mendocino', lat=(39.8, 42.9), lon=(-128.6, -123.9)),
    'JE': dict(name='Juan de Fuca-Explorer', lat=(42.9, 51.0), lon=(-132.0, -123.9)),
    'FA': dict(name='Offshore forearc', lat=(40.3134, 50.5), lon=(-132.0, -123.9)),
}
AX = dict(lat=(45.6, 46.4), lon=(-130.4, -129.6))
FA_EAST_N = (48.0, -124.7)       # north of 48.0 N the forearc stops at 124.7 W (Strait excluded)
PANELS = {'FA': [((-125.2, -123.95), (40.15, 41.0)), ((-128.4, -123.8), (40.15, 50.2))]}  # maps only
CLASS_COL = {'known fault': '#1f4e9c', 'new candidate': '#e07b00', 'artefact': '#c0392b'}
GX0, GY0, GDX, GN = -133.997916666667, 53.4979166666667, 0.00416666666666667, 3840
GEOD = Geod(ellps='WGS84')


def now():
    return subprocess.run(['date'], capture_output=True, text=True).stdout.strip()


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_gebco():
    return np.fromfile(GEBCO, dtype='<i2').reshape(GN, GN)


def elev_at(lon, lat, z):
    c = np.rint((np.asarray(lon) - GX0) / GDX).astype(int)
    r = np.rint((GY0 - np.asarray(lat)) / GDX).astype(int)
    ok = (r >= 0) & (r < GN) & (c >= 0) & (c < GN)
    e = np.full(len(c), np.nan)
    e[ok] = z[r[ok], c[ok]]
    e[e == -32767] = np.nan
    return e


def trench_line():
    g = json.load(open(PB2002))
    for f in g['features']:
        if f['properties']['Name'] == 'JF\\NA':
            return np.array(f['geometry']['coordinates'])
    raise SystemExit('PB2002 JF\\NA not found')


def trench_lon_at(lat, tr):
    o = np.argsort(tr[:, 1])
    la, lo = tr[o, 1], tr[o, 0]
    out = np.interp(lat, la, lo)
    out[(lat < la[0]) | (lat > la[-1])] = np.nan
    return out


def inbox(lon, lat, b):
    return (lat >= b['lat'][0]) & (lat <= b['lat'][1]) & (lon >= b['lon'][0]) & (lon <= b['lon'][1])


def assign_regions(lon, lat, elev, tr):
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    off = elev < 0
    tl = trench_lon_at(lat, tr)
    landward = np.where(np.isnan(tl), False, lon > tl)
    seaward = ~landward
    ax = inbox(lon, lat, AX)
    reg = np.full(len(lon), '', dtype=object)
    bl = off & seaward & inbox(lon, lat, REGIONS['BL']) & ~ax
    gm = off & seaward & inbox(lon, lat, REGIONS['GM']) & (lat < 42.9) & ~bl
    je = off & seaward & inbox(lon, lat, REGIONS['JE']) & ~bl & ~gm & ~ax
    east = np.where(lat >= FA_EAST_N[0], FA_EAST_N[1], REGIONS['FA']['lon'][1])
    fa = off & landward & inbox(lon, lat, REGIONS['FA']) & (lon <= east)
    reg[bl], reg[gm], reg[je], reg[fa] = 'BL', 'GM', 'JE', 'FA'
    reg[off & ax & seaward] = 'AX_excluded'
    return reg


def load_selection():
    df = pd.read_parquet(V4B, columns=['event_id', 'lat', 'lon', 'spatial_sigma_km', 'is_earthquake_v4b'])
    q80 = float(df['spatial_sigma_km'].quantile(0.8))
    sel = df[df['is_earthquake_v4b'] & (df['spatial_sigma_km'] <= q80)].copy()
    if len(sel) != N_SEL_EXPECTED or abs(q80 - 22.04) > 0.005:
        raise SystemExit(f'selection mismatch: n={len(sel)} q80={q80}')
    z = load_gebco()
    sel['elev_m'] = elev_at(sel['lon'].values, sel['lat'].values, z)
    sel['region'] = assign_regions(sel['lon'].values, sel['lat'].values, sel['elev_m'].values, trench_line())
    return sel, q80, len(df)


def make_proj(R):
    b = REGIONS[R]
    return Proj(proj='aeqd', lat_0=np.mean(b['lat']), lon_0=np.mean(b['lon']), datum='WGS84', units='km')


# ---------------- geometry ----------------
def fit_line(P):
    c = P.mean(0)
    Q = P - c
    w, v = np.linalg.eigh(Q.T @ Q / len(P))
    a = v[:, 1]
    if a[1] < 0 or (a[1] == 0 and a[0] < 0):
        a = -a
    p = np.array([-a[1], a[0]])
    s, d = Q @ a, Q @ p
    s_lo, s_hi = np.percentile(s, [2.5, 97.5])
    W = float(np.percentile(d, 84) - np.percentile(d, 16))
    return dict(c=c, a=a, p=p, s_lo=float(s_lo), s_hi=float(s_hi), L=float(s_hi - s_lo), W=W, s=s, d=d, n=len(P))


def ends(f):
    return np.array([f['c'] + f['s_lo'] * f['a'], f['c'] + f['s_hi'] * f['a']])


def sdiff(a1, a2):
    return float(np.degrees(np.arccos(min(1.0, abs(float(a1 @ a2))))))


def gmm2(X, init, iters=200, tol=1e-8):
    n = len(X)
    r = np.column_stack([~init, init]).astype(float)
    ll_old = -np.inf
    for _ in range(iters):
        Nk = r.sum(0) + 1e-12
        mu = (r.T @ X) / Nk[:, None]
        logp = np.empty((n, 2))
        for k in range(2):
            D = X - mu[k]
            C = (r[:, k, None] * D).T @ D / Nk[k] + np.eye(2) * 0.01
            Ci = np.linalg.inv(C)
            m = np.einsum('ij,jk,ik->i', D, Ci, D)
            logp[:, k] = np.log(Nk[k] / n) - 0.5 * m - 0.5 * np.log(np.linalg.det(C)) - np.log(2 * np.pi)
        mx = logp.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(logp - mx).sum(1))
        ll = float(lse.sum())
        r = np.exp(logp - lse[:, None])
        if ll - ll_old < tol * abs(ll):
            break
        ll_old = ll
    return ll, r[:, 1] > 0.5


def split(P, f):
    med = f['s'] >= np.median(f['s'])
    best = None
    for init in (med, f['d'] >= np.median(f['d'])):
        if init.all() or (~init).all():
            continue
        ll, lab = gmm2(P, init)
        k = min(lab.sum(), (~lab).sum())
        if k < MINCHILD * len(P):
            continue
        if best is None or ll > best[0]:
            best = (ll, lab)
    lab = med if best is None else best[1]
    if best is not None and lab.sum() >= 3 and (~lab).sum() >= 3:   # no split of strands < 2 km apart
        f1, f2 = fit_line(P[lab]), fit_line(P[~lab])
        if sdiff(f1['a'], f2['a']) <= MERGE_STRIKE:
            sep = abs(float((f1['c'] - f2['c']) @ f['p']))
            e1, e2 = (ends(f1) - f['c']) @ f['a'], (ends(f2) - f['c']) @ f['a']
            ov = min(e1.max(), e2.max()) - max(e1.min(), e2.min())
            if sep < NOSPLIT_KM and ov > 0.5 * min(f1['L'], f2['L']):
                lab = med
    return lab


def dbscan(P):
    n = len(P)
    pairs = cKDTree(P).query_pairs(EPS_KM, output_type='ndarray')
    deg = np.bincount(pairs.ravel(), minlength=n) + 1
    core = deg >= MINPTS
    cc = pairs[core[pairs[:, 0]] & core[pairs[:, 1]]]
    A = coo_matrix((np.ones(len(cc)), (cc[:, 0], cc[:, 1])), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    labels = np.full(n, -1)
    labels[core] = lab[core]
    bp = pairs[core[pairs[:, 0]] ^ core[pairs[:, 1]]]
    if len(bp):
        c = np.where(core[bp[:, 0]], bp[:, 0], bp[:, 1])
        b = np.where(core[bp[:, 0]], bp[:, 1], bp[:, 0])
        o = np.lexsort((c, b))
        ub, first = np.unique(b[o], return_index=True)
        labels[ub] = labels[c[o][first]]
    return labels


def is_trace(f, wmax):
    return f['n'] >= NMIN and f['W'] <= wmax and f['L'] >= LMIN and f['L'] >= ASPECT * f['W']


def merge(P, groups):
    groups = [np.asarray(g) for g in groups]
    while True:
        fits = [fit_line(P[g]) for g in groups]
        best = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                fi, fj = fits[i], fits[j]
                if sdiff(fi['a'], fj['a']) > MERGE_STRIKE:
                    continue
                ei, ej = ends(fi), ends(fj)
                lat = 0.5 * (np.mean(np.abs((ej - fi['c']) @ fi['p'])) + np.mean(np.abs((ei - fj['c']) @ fj['p'])))
                if lat >= NOSPLIT_KM:
                    continue
                sj = (ej - fi['c']) @ fi['a']
                gap = max(0.0, sj.min() - fi['s_hi'], fi['s_lo'] - sj.max())
                if gap > MERGE_GAP:
                    continue
                if best is None or (lat, gap) < best[0]:
                    best = ((lat, gap), i, j)
        if best is None:
            return groups, fits
        _, i, j = best
        groups[i] = np.concatenate([groups[i], groups[j]])
        del groups[j]


def extract(P, wmax):
    labels = dbscan(P)
    leaves = []
    for lab in np.unique(labels[labels >= 0]):
        stack = [np.flatnonzero(labels == lab)]
        while stack:
            g = stack.pop()
            if len(g) < NMIN:
                continue
            f = fit_line(P[g])
            if f['W'] <= wmax:
                if is_trace(f, wmax):
                    leaves.append(g)
                continue
            lab2 = split(P[g], f)
            stack += [g[lab2], g[~lab2]]
    return merge(P, leaves)


# ---------------- stability ----------------
_G = {}


def _init(P, seed, ridx):
    _G['P'], _G['seed'], _G['ridx'] = P, seed, ridx


def _draw(task):
    kind, k = task
    P = _G['P']
    rng = np.random.default_rng([_G['seed'], _G['ridx'], 0 if kind == 'sub' else 1, k])
    if kind == 'sub':
        idx = np.sort(rng.choice(len(P), int(round(FRAC * len(P))), replace=False))
        _, fits = extract(P[idx], WMAX)
    else:
        _, fits = extract(P + rng.normal(0.0, SIG_PERT, P.shape), WMAX_PERT)
    return kind, k, [(f['c'], f['a'], f['s_lo'], f['s_hi']) for f in fits]


def recovered(fo, draw):
    iv = []
    for c, a, s_lo, s_hi in draw:
        if sdiff(fo['a'], a) > MATCH_STRIKE:
            continue
        mid = c + 0.5 * (s_lo + s_hi) * a
        if abs(float((mid - fo['c']) @ fo['p'])) > MATCH_LAT:
            continue
        e = (np.array([c + s_lo * a, c + s_hi * a]) - fo['c']) @ fo['a']
        lo, hi = max(e.min(), fo['s_lo']), min(e.max(), fo['s_hi'])
        if hi > lo:
            iv.append((lo, hi))
    if not iv:
        return False
    iv.sort()
    tot, cur = 0.0, list(iv[0])
    for lo, hi in iv[1:]:
        if lo > cur[1]:
            tot += cur[1] - cur[0]
            cur = [lo, hi]
        else:
            cur[1] = max(cur[1], hi)
    tot += cur[1] - cur[0]
    return tot / fo['L'] >= MATCH_OVERLAP


# ---------------- references ----------------
def load_refs():
    import geopandas as gpd
    from shapely.geometry import LineString, MultiLineString
    refs = []
    w = gpd.read_file(f'zip://{WATT}').to_crs(4326)
    w['zone'] = np.where(w['FAULT_ZONE'].astype(str).str.lower() == 'unspecified',
                         'id' + w['FAULT_ID'].astype(str), w['FAULT_ZONE'].astype(str))
    for zone, g in w.groupby('zone'):
        parts = []
        for geom in g.geometry:
            parts += list(geom.geoms) if geom.geom_type == 'MultiLineString' else [geom]
        name = zone if not zone.startswith('id') else f"fault {zone[2:]} ({g['FAULT_NAME'].iloc[0]})"
        refs.append(dict(src='Watt et al. 2026 USGS offshore Quaternary faults', name=name,
                         kind=str(g['SLIP_SENSE'].iloc[0]), dois=['10.5066/P14HJMM9'],
                         geom=MultiLineString([list(p.coords) for p in parts])))
    gaf = json.load(open(GAF))
    for f in gaf['features']:
        pr = f['properties']
        if pr.get('catalog_name') == 'Bird 2003':
            continue
        gm = f['geometry']
        lines = [gm['coordinates']] if gm['type'] == 'LineString' else gm['coordinates']
        a = np.vstack([np.array(x) for x in lines])
        if a[:, 0].min() < -133 or a[:, 0].max() > -123.5 or a[:, 1].min() < 39.5 or a[:, 1].max() > 51.5:
            continue
        refs.append(dict(src=f"GEM GAF ({pr.get('catalog_name')})", name=str(pr.get('name')),
                         kind=str(pr.get('slip_type')), dois=['10.1177/8755293020944182'],
                         geom=MultiLineString([[tuple(p[:2]) for p in x] for x in lines])))
    pb = json.load(open(PB2002))
    for f in pb['features']:
        a = np.array(f['geometry']['coordinates'])
        if a[:, 0].max() < -133 or a[:, 0].min() > -123.5 or a[:, 1].max() < 39.5 or a[:, 1].min() > 51.5:
            continue
        refs.append(dict(src='PB2002 (Bird 2003)', name=f['properties']['Name'],
                         kind=f['properties'].get('Type') or 'plate boundary', dois=['10.1029/2001GC000252'],
                         geom=MultiLineString([list(map(tuple, a))])))
    lit = pd.read_csv(V0LIT)
    tr = pd.read_csv(V0TR).set_index('surface_id')
    for _, r in lit.iterrows():
        if r['lit_class'] != 'known structure' or r['surface_id'] not in tr.index:
            continue
        # rows whose basis cites ComCat are kept only as an excluded, post hoc note (PI rule 2026-11-22)
        comcat = 'comcat' in str(r['lit_refs']).lower() or 'comcat' in str(r['lit_match']).lower()
        t = tr.loc[r['surface_id']]
        az, L = np.radians(float(t['strike'])), float(t['length_km'])
        lo1, la1, _ = GEOD.fwd(t['lon'], t['lat'], np.degrees(az), 500 * L)
        lo2, la2, _ = GEOD.fwd(t['lon'], t['lat'], np.degrees(az) + 180, 500 * L)
        dois = []   # DOIs such as 10.1130/...2.0.CO;2 contain ';': rejoin pieces that do not start with 10.
        for d in str(r['lit_dois']).split(';'):
            d = d.strip()
            if d.startswith('10.'):
                dois.append(d)
            elif d and dois:
                dois[-1] += ';' + d
        refs.append(dict(src=f"v0 literature pointer {r['surface_id']} ({r['lit_refs']})",
                         name=str(r['lit_match'])[:110], kind='v0 known structure', dois=dois,
                         geom=MultiLineString([[(lo1, la1), (lo2, la2)]]), excluded=comcat, v0=r['surface_id']))
    return refs


def project_geom(geom, proj):
    from shapely.geometry import MultiLineString
    out = []
    for part in geom.geoms:
        a = np.array(part.coords)
        x, y = proj(a[:, 0], a[:, 1])
        out.append(list(zip(x, y)))
    return MultiLineString(out)


def lit_match(fo, prefs):
    import shapely
    from shapely.geometry import Point
    n = max(2, int(np.ceil(fo['L'])) + 1)
    s = np.linspace(fo['s_lo'], fo['s_hi'], n)
    pts = shapely.points(fo['c'][0] + s * fo['a'][0], fo['c'][1] + s * fo['a'][1])
    mid = Point(*(fo['c'] + 0.5 * (fo['s_lo'] + fo['s_hi']) * fo['a']))
    out = []
    for r in prefs:
        g = r['pgeom']
        if g.distance(mid) > fo['L'] + 3 * LIT_DIST:
            continue
        dmed = float(np.median(shapely.distance(pts, g)))
        if dmed > LIT_DIST:
            continue
        part = min(g.geoms, key=lambda q: q.distance(mid))
        t = part.project(mid)
        p1, p2 = part.interpolate(max(0, t - 0.5)), part.interpolate(min(part.length, t + 0.5))
        v = np.array([p2.x - p1.x, p2.y - p1.y])
        if np.linalg.norm(v) == 0:
            continue
        ang = sdiff(fo['a'], v / np.linalg.norm(v))
        if ang <= LIT_STRIKE:
            out.append(dict(src=r['src'], name=r['name'], kind=r['kind'], dois=r['dois'],
                            median_dist_km=round(dmed, 2), strike_diff_deg=round(ang, 1)))
    return out


def edge_lines(R, proj, tr):
    from shapely.geometry import LineString
    b = REGIONS[R]
    lines = []
    la0, la1 = b['lat']
    lo0, lo1 = b['lon']
    box = [(lo0, la0), (lo1, la0), (lo1, la1), (lo0, la1), (lo0, la0)]
    for (x0, y0), (x1, y1) in zip(box[:-1], box[1:]):
        t = np.linspace(0, 1, 200)
        lines.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    if R in ('GM', 'JE', 'FA'):
        lines.append((tr[:, 0], tr[:, 1]))
    if R == 'JE':
        a = AX
        box = [(a['lon'][0], a['lat'][0]), (a['lon'][1], a['lat'][0]), (a['lon'][1], a['lat'][1]),
               (a['lon'][0], a['lat'][1]), (a['lon'][0], a['lat'][0])]
        lines.append((np.array([p[0] for p in box]), np.array([p[1] for p in box])))
    if R == 'FA':
        lines.append((np.array([FA_EAST_N[1]] * 2), np.array([FA_EAST_N[0], b['lat'][1]])))
    out = []
    for lo, la in lines:
        x, y = proj(np.asarray(lo, float), np.asarray(la, float))
        out.append(LineString(list(zip(x, y))))
    return out


def edge_frac(P, edges):
    import shapely
    pts = shapely.points(P[:, 0], P[:, 1])
    d = np.min(np.vstack([shapely.distance(pts, e) for e in edges]), axis=0)
    return float(np.mean(d <= EDGE_KM))


# ---------------- stages ----------------
def stage_scope():
    sel, q80, nall = load_selection()
    rows = [dict(region=k, n=int(v)) for k, v in sel['region'].replace('', 'not in a region').value_counts().items()]
    sc = pd.DataFrame(rows)
    sc['offshore_elev_lt_0'] = [int(((sel['region'] == (r if r != 'not in a region' else '')) & (sel['elev_m'] < 0)).sum())
                                for r in sc['region']]
    print(json.dumps(dict(time=now(), n_rows=nall, q80=q80, n_sel=len(sel),
                          n_offshore=int((sel['elev_m'] < 0).sum()), n_nan_elev=int(sel['elev_m'].isna().sum()))))
    print(sc.to_string(index=False))
    sc.to_csv(f'{OUT}/scope_counts.csv', index=False)


def stage_fit(regions, seed, ncpu):
    sel, q80, nall = load_selection()
    tr = trench_line()
    refs = load_refs() if seed == SEED else None
    for R in regions:
        t0 = time.time()
        ev = sel[sel['region'] == R].reset_index(drop=True)
        proj = make_proj(R)
        x, y = proj(ev['lon'].values, ev['lat'].values)
        P = np.column_stack([x, y])
        groups, fits = extract(P, WMAX)
        order = np.argsort([-f['n'] for f in fits])
        groups, fits = [groups[i] for i in order], [fits[i] for i in order]
        tasks = [(k, i) for k in ('sub', 'pert') for i in range(NDRAW)]
        with Pool(ncpu, initializer=_init, initargs=(P, seed, list(REGIONS).index(R))) as pool:
            draws = pool.map(_draw, tasks)
        sub = np.array([[recovered(f, d) for (k, i, d) in draws if k == 'sub'] for f in fits]).reshape(len(fits), -1)
        per = np.array([[recovered(f, d) for (k, i, d) in draws if k == 'pert'] for f in fits]).reshape(len(fits), -1)
        ndraw_tr = {k: [len(d) for (kk, i, d) in draws if kk == k] for k in ('sub', 'pert')}
        stab = pd.DataFrame(dict(id=[f'{R}-{i + 1:02d}' for i in range(len(fits))],
                                 score_subsample=sub.mean(1) if len(fits) else [],
                                 score_perturb=per.mean(1) if len(fits) else []))
        stab['stable'] = (stab['score_subsample'] >= STABLE_SCORE) & (stab['score_perturb'] >= STABLE_SCORE)
        if seed != SEED:
            stab.to_csv(f'{OUT}/stability_{R}_seed{seed}.csv', index=False)
            print(R, 'seed check', seed, len(fits), 'traces;', int(stab['stable'].sum()), 'stable', f'{time.time() - t0:.0f} s')
            continue
        prefs = [dict(r, pgeom=project_geom(r['geom'], proj)) for r in refs if not r.get('excluded')]
        xrefs = [dict(r, pgeom=project_geom(r['geom'], proj)) for r in refs if r.get('excluded')]
        edges = edge_lines(R, proj, tr)
        rows, members = [], []
        for i, (g, f) in enumerate(zip(groups, fits)):
            tid = f'{R}-{i + 1:02d}'
            e = ends(f)
            lon, lat = proj(e[:, 0], e[:, 1], inverse=True)
            az, _, dist = GEOD.inv(lon[0], lat[0], lon[1], lat[1])
            m = proj(*(f['c'] + 0.5 * (f['s_lo'] + f['s_hi']) * f['a']), inverse=True)
            matches = lit_match(f, prefs)
            posthoc = ';'.join(m['src'].split(' ')[3] for m in lit_match(f, xrefs))  # post hoc, no effect on class
            ef = edge_frac(P[g], edges)
            rows.append(dict(id=tid, region=R, region_name=REGIONS[R]['name'],
                             lon1=round(lon[0], 4), lat1=round(lat[0], 4), lon2=round(lon[1], 4), lat2=round(lat[1], 4),
                             mid_lon=round(m[0], 4), mid_lat=round(m[1], 4), strike_deg=round(az % 180, 1),
                             length_km=round(dist / 1000, 2), length_proj_km=round(f['L'], 2),
                             band_width_km=round(f['W'], 2), n_events=int(f['n']),
                             within_wmax=bool(f['W'] <= WMAX), edge_frac=round(ef, 3),
                             score_subsample=float(stab['score_subsample'][i]), score_perturb=float(stab['score_perturb'][i]),
                             stability='stable' if stab['stable'][i] else 'exploratory', matches=matches,
                             posthoc_v0_comcat_based=posthoc))
            members.append(pd.DataFrame(dict(event_id=ev['event_id'].values[g], trace_id=tid)))
        res = dict(region=R, rows=rows, n_region=len(ev), n_in_traces=int(sum(len(g) for g in groups)),
                   draws_n_traces=ndraw_tr, seed=seed, wall_s=time.time() - t0, time=now())
        pickle.dump(res, open(f'{OUT}/work/region_{R}.pkl', 'wb'))
        if members:
            pd.concat(members).to_parquet(f'{OUT}/work/members_{R}.parquet', index=False)
        df = provisional(pd.DataFrame(rows), {})
        draw_map(R, ev, df, f'{OUT}/maps/prelim_{R}.png', refs)
        print(R, len(ev), 'events;', len(fits), 'traces;', int(stab['stable'].sum()), 'stable;',
              res['n_in_traces'], 'in traces;', f'{res["wall_s"]:.0f} s')
        print(df[['id', 'strike_deg', 'length_km', 'band_width_km', 'n_events', 'score_subsample', 'score_perturb',
                  'edge_frac', 'lit_class', 'refs']].to_string(index=False, max_colwidth=70))


def provisional(df, doi_ok):
    """Class rule (DB212_2_RULES section 6). doi_ok: {doi: True/False}; empty dict = provisional (DOIs not yet resolved)."""
    cls, refs, dois, notes = [], [], [], []
    for _, r in df.iterrows():
        good = []
        for m in r['matches']:
            dd = [d for d in m['dois'] if (doi_ok.get(d, False) if doi_ok else True)]
            if dd:
                good.append(dict(m, dois=dd))
        note = []
        if r['edge_frac'] >= EDGE_FRAC:
            c = 'artefact'
            note.append(f"{r['edge_frac']:.0%} of events within {EDGE_KM:g} km of a region edge (selection edge)")
        elif good:
            c = 'known fault'
        elif r['stability'] == 'stable':
            c = 'new candidate'
        else:
            c = 'artefact'
            note.append('no published counterpart and not stable')
        if not r['within_wmax']:
            note.append(f"band width {r['band_width_km']} km above {WMAX:g} km after a no-split merge")
        bad = sorted({d for m in r['matches'] for d in m['dois'] if doi_ok and not doi_ok.get(d, False)})
        if bad:
            note.append('unresolved DOI dropped: ' + ', '.join(bad))
        cls.append(c)
        refs.append(' | '.join(f"{m['src']}: {m['name']} ({m['median_dist_km']} km, {m['strike_diff_deg']} deg)" for m in good))
        dois.append(';'.join(sorted({d for m in good for d in m['dois']})))
        notes.append('; '.join(note))
    df = df.copy()
    df['lit_class'], df['refs'], df['dois'], df['note'] = cls, refs, dois, notes
    return df


def draw_map(R, ev, df, path, refs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.size': 15})
    lo = np.percentile(ev['lon'], [0.2, 99.8]) + np.array([-0.25, 0.25])
    la = np.percentile(ev['lat'], [0.2, 99.8]) + np.array([-0.2, 0.2])
    cosl = np.cos(np.radians(la.mean()))
    aspect = (la[1] - la[0]) / ((lo[1] - lo[0]) * cosl)
    npan = 1 if aspect <= 1.3 else 2
    if R in PANELS:
        boxes = [(np.array(b[0]), np.array(b[1])) for b in PANELS[R]]
        npan = len(boxes)
        H = 10.5
    elif npan == 1:
        boxes = [(lo, la)]
        H = min(13 * aspect + 1.2, 16)
    else:
        mid = la.mean()
        boxes = [(lo, np.array([la[0], mid + 0.1])), (lo, np.array([mid - 0.1, la[1]]))]
        H = min(6.5 * (aspect / 2) + 1.6, 16)
    wr = [1.0 / ((b[1][1] - b[1][0]) / ((b[0][1] - b[0][0]) * np.cos(np.radians(np.mean(b[1]))))) for b in boxes]
    fig, axs = plt.subplots(1, npan, figsize=(13, H), squeeze=False, gridspec_kw=dict(width_ratios=wr))
    z = load_gebco()
    a2 = pd.read_csv(AXES_V2)
    a4 = pd.read_csv(AXES_V4B)
    tr = trench_line()
    for ax, (blo, bla) in zip(axs[0], boxes):
        c0, c1 = int((blo[0] - GX0) / GDX), int((blo[1] - GX0) / GDX) + 1
        r0, r1 = int((GY0 - bla[1]) / GDX), int((GY0 - bla[0]) / GDX) + 1
        zz = z[max(r0, 0):r1, max(c0, 0):c1].astype(float)
        ls = LightSource(azdeg=315, altdeg=45)
        rgb = ls.shade(zz, cmap=plt.cm.gist_earth, vmin=-4500, vmax=2500, vert_exag=0.03, blend_mode='soft',
                       dx=GDX * 111e3 * cosl, dy=GDX * 111e3)
        ax.imshow(rgb, extent=[GX0 + c0 * GDX, GX0 + c1 * GDX, GY0 - r1 * GDX, GY0 - r0 * GDX], alpha=0.45,
                  interpolation='bilinear', zorder=0)
        ax.contour(np.linspace(GX0 + c0 * GDX, GX0 + c1 * GDX, zz.shape[1]),
                   np.linspace(GY0 - r0 * GDX, GY0 - r1 * GDX, zz.shape[0]), zz, levels=[0], colors='k', linewidths=0.8)
        ax.scatter(ev['lon'], ev['lat'], s=1.5, c='0.1', alpha=0.3, lw=0, zorder=1, rasterized=True)
        for r in (refs or []):
            if r['src'].startswith('Watt') or r['src'].startswith('GEM'):
                for p in r['geom'].geoms:
                    q = np.array(p.coords)
                    ax.plot(q[:, 0], q[:, 1], color='saddlebrown', lw=0.9, alpha=0.7, zorder=2)
        for _, g in a2.groupby('section'):
            ax.plot(g['lon'], g['lat'], color='k', lw=1.6, zorder=3)
        for _, g in a4.groupby(['section', 'selection']):
            ax.plot(g['lon'], g['lat'], color='k', lw=1.4, ls=':', zorder=3)
        ax.plot(tr[:, 0], tr[:, 1], color='purple', lw=1.4, zorder=3)
        for _, r in df.iterrows():
            ls_ = '-' if r['stability'] == 'stable' else '--'
            ax.plot([r['lon1'], r['lon2']], [r['lat1'], r['lat2']], color=CLASS_COL[r['lit_class']], lw=3.6, ls=ls_,
                    zorder=5, solid_capstyle='round')
            if blo[0] <= r['mid_lon'] <= blo[1] and bla[0] <= r['mid_lat'] <= bla[1]:
                ax.text(r['mid_lon'], r['mid_lat'], r['id'].split('-')[1], fontsize=14, zorder=6, ha='left', va='bottom',
                        color=CLASS_COL[r['lit_class']], fontweight='bold',
                        path_effects=[__import__('matplotlib.patheffects', fromlist=['x']).withStroke(linewidth=3, foreground='w')])
        ax.set_xlim(blo)
        ax.set_ylim(bla)
        ax.set_aspect(1 / np.cos(np.radians(np.mean(bla))))
        ax.tick_params(labelsize=14)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4 if (blo[1] - blo[0]) > 2 else 3))
    h = [Line2D([], [], color=CLASS_COL[k], lw=3.6, label=k) for k in CLASS_COL]
    h += [Line2D([], [], color='0.3', lw=3, ls='-', label='stable'), Line2D([], [], color='0.3', lw=3, ls='--', label='exploratory'),
          Line2D([], [], color='k', lw=1.6, label='plate axes v2'), Line2D([], [], color='k', lw=1.4, ls=':', label='v4B axes'),
          Line2D([], [], color='purple', lw=1.4, label='PB2002 trench'),
          Line2D([], [], color='saddlebrown', lw=1, label='mapped faults')]
    fig.legend(handles=h, fontsize=14, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False)
    nst = int((df['stability'] == 'stable').sum()) if len(df) else 0
    fig.suptitle(f"{REGIONS[R]['name']}: {len(df)} v4B traces ({nst} stable)", fontsize=20)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)


def stage_combine():
    from shapely.geometry import mapping, shape  # noqa: F401
    dr = pd.read_csv(f'{OUT}/doi_resolution.csv')
    doi_ok = {r['doi']: bool(r['resolved']) for _, r in dr.iterrows()}
    sel, q80, nall = load_selection()
    refs = load_refs()
    allrows, summ = [], []
    for R in REGIONS:
        p = f'{OUT}/work/region_{R}.pkl'
        if not os.path.exists(p):
            raise SystemExit(f'missing {p}')
        res = pickle.load(open(p, 'rb'))
        df = provisional(pd.DataFrame(res['rows']), doi_ok) if res['rows'] else pd.DataFrame()
        sc = {}
        for s in glob.glob(f'{OUT}/stability_{R}_seed*.csv'):
            o = pd.read_csv(s)
            sc = dict(zip(o['id'], o['stable']))
        if len(df):
            df['stable_seed_check'] = [sc.get(i, np.nan) for i in df['id']]
            allrows.append(df)
        ev = sel[sel['region'] == R]
        draw_map(R, ev, df if len(df) else pd.DataFrame(columns=['stability']), f'{OUT}/maps/map_{R}.png', refs)
        summ.append(dict(region=R, name=REGIONS[R]['name'], n_events=len(ev), n_in_traces=res['n_in_traces'],
                         n_traces=len(df), median_draw_traces_sub=float(np.median(res['draws_n_traces']['sub'])),
                         median_draw_traces_pert=float(np.median(res['draws_n_traces']['pert'])), wall_s=round(res['wall_s'], 1)))
    T = pd.concat(allrows, ignore_index=True)
    cols = ['id', 'region', 'region_name', 'lon1', 'lat1', 'lon2', 'lat2', 'mid_lon', 'mid_lat', 'strike_deg', 'length_km',
            'band_width_km', 'n_events', 'score_subsample', 'score_perturb', 'stability', 'stable_seed_check', 'edge_frac',
            'lit_class', 'refs', 'dois', 'note', 'posthoc_v0_comcat_based']
    T[cols].to_csv(f'{OUT}/traces_offshore_v4B.csv', index=False)
    feats = []
    for _, r in T.iterrows():
        pr = {c: (None if (isinstance(r[c], float) and np.isnan(r[c])) else r[c]) for c in cols if c not in ('lon1', 'lat1', 'lon2', 'lat2')}
        pr = {k: (v.item() if hasattr(v, 'item') else v) for k, v in pr.items()}
        pr.update(source_flag='v4B trace offshore', catalog='v4B p80 (is_earthquake_v4b, spatial_sigma_km <= 22.04)',
                  depth='none (map-view trace; D-B211)', decision='D-B212 (2)')
        feats.append(dict(type='Feature', geometry=dict(type='LineString', coordinates=[[r['lon1'], r['lat1']], [r['lon2'], r['lat2']]]),
                          properties=pr))
    json.dump(dict(type='FeatureCollection', name='traces_offshore_v4B', features=feats), open(f'{OUT}/traces_offshore_v4B.geojson', 'w'))
    v1 = json.load(open(V1))
    z = load_gebco()
    lon = np.array([f['properties']['lon'] for f in v1['features']])
    lat = np.array([f['properties']['lat'] for f in v1['features']])
    reg = assign_regions(lon, lat, elev_at(lon, lat, z), trench_line())
    keep, dropped = [], {}
    for f, rg in zip(v1['features'], reg):
        if rg:
            dropped[rg] = dropped.get(rg, 0) + 1
            continue
        f = dict(f)
        f['properties'] = dict(f['properties'], source_flag='v1 3D onshore')
        keep.append(f)
    json.dump(dict(type='FeatureCollection', name='faults_combined_db212', features=keep + feats),
              open(f'{OUT}/faults_combined_db212.geojson', 'w'))
    S = pd.DataFrame(summ)
    S.to_csv(f'{OUT}/summary_regions.csv', index=False)
    ct = T.groupby(['region', 'lit_class', 'stability']).size().rename('n').reset_index()
    ct.to_csv(f'{OUT}/counts_region_class.csv', index=False)
    meta = dict(time=now(), plan='EL-333', decision='D-B212 (2)', script='workflow/12_cascade_driven/db212_offshore_traces.py',
                git_head=subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
                inputs={p: md5(p) for p in [V4B, AXES_V2, AXES_V4B, PB2002, V0LIT, V0TR, GEBCO, WATT, GAF, V1]},
                n_rows=nall, q80=q80, n_sel=len(sel), v1_features=len(v1['features']), v1_onshore_kept=len(keep),
                v1_offshore_not_carried=dropped, n_traces=len(T), privacy='private-unpublished (v4B)')
    json.dump(meta, open(f'{OUT}/run_meta.json', 'w'), indent=1)
    print(S.to_string(index=False))
    print(ct.to_string(index=False))
    print(json.dumps({k: meta[k] for k in ('n_traces', 'v1_features', 'v1_onshore_kept', 'v1_offshore_not_carried')}))
    print(T[['id', 'strike_deg', 'length_km', 'band_width_km', 'n_events', 'score_subsample', 'score_perturb',
             'stable_seed_check', 'lit_class', 'refs', 'note']].to_string(index=False, max_colwidth=60))


def stage_sanity(tid):
    g = json.load(open(f'{OUT}/traces_offshore_v4B.geojson'))
    f = [x for x in g['features'] if x['properties']['id'] == tid][0]
    R = f['properties']['region']
    mem = pd.read_parquet(f'{OUT}/work/members_{R}.parquet')
    ids = mem.loc[mem['trace_id'] == tid, 'event_id']
    ev = pd.read_parquet(V4B, columns=['event_id', 'lat', 'lon', 'spatial_sigma_km', 'is_earthquake_v4b'])
    ev = ev[ev['event_id'].isin(ids)]
    (lo1, la1), (lo2, la2) = f['geometry']['coordinates']
    az, _, _ = GEOD.inv(lo1, la1, lo2, la2)
    mlo, mla = 0.5 * (lo1 + lo2), 0.5 * (la1 + la2)
    azs, _, d = GEOD.inv(np.full(len(ev), mlo), np.full(len(ev), mla), ev['lon'].values, ev['lat'].values)
    s = d / 1000 * np.cos(np.radians(azs - az))
    q = np.percentile(s, [2.5, 97.5])
    out = dict(id=tid, n_geojson=f['properties']['n_events'], n_catalog=len(ev),
               all_earthquakes=bool(ev['is_earthquake_v4b'].all()), max_sigma=float(ev['spatial_sigma_km'].max()),
               length_geojson=f['properties']['length_km'], length_catalog_2p5_97p5=round(float(q[1] - q[0]), 2))
    print(json.dumps(out))


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['scope', 'fit', 'combine', 'sanity'])
    ap.add_argument('--regions', nargs='+', default=list(REGIONS))
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--ncpu', type=int, default=8)
    ap.add_argument('--trace', default=None)
    a = ap.parse_args()
    for d in (OUT, f'{OUT}/work', f'{OUT}/maps'):
        os.makedirs(d, mode=0o700, exist_ok=True)
    if not os.path.exists(f'{OUT}/DB212_2_RULES.md') and a.stage != 'scope':
        raise SystemExit('rules note missing: write DB212_2_RULES.md before fitting')
    if a.stage == 'scope':
        stage_scope()
    elif a.stage == 'fit':
        stage_fit(a.regions, a.seed, min(a.ncpu, 16))
    elif a.stage == 'combine':
        stage_combine()
    else:
        stage_sanity(a.trace)


if __name__ == '__main__':
    main()
