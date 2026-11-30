"""Verification (novelty/reviewer lens), post-hoc: is the negative Delta a geometry signal or the
east-west trend of swarm share along the Blanco? Reads bins_primary.csv only (already-computed M1 per bin).
Statistics: (1) zone-weighted Delta; (2) local contrast of each R run vs eligible N bins within W km of its
edges; (3) Delta of residuals from a label-free running mean of M1 (window W). p from the same 140 circular
shifts / reversals as the primary (validity >= 7 eligible R and >= 20 eligible N). Post-hoc, not binding."""
import sys, json
import numpy as np, pandas as pd
src = sys.argv[1]; out = sys.argv[2]
d = pd.read_csv(src)
lab0 = d['cls'].values.astype(str); M1 = d['M1'].values.astype(float)
el = d['eligible'].values.astype(bool); c = d['centre'].values.astype(float); nb = len(d)

def configs():
    for rev in (False, True):
        base = lab0[::-1] if rev else lab0
        for k in range(nb):
            yield np.roll(base, k)

def runs(lab):
    r = []; i = 0
    while i < nb:
        if lab[i] == 'R':
            j = i
            while j + 1 < nb and lab[j + 1] == 'R': j += 1
            r.append((i, j)); i = j + 1
        else: i += 1
    return r

def delta(lab):
    R = (lab == 'R') & el; N = (lab == 'N') & el
    return M1[R].mean() - M1[N].mean(), R.sum(), N.sum()

def zone_w(lab):
    N = (lab == 'N') & el; zs = []
    for i, j in runs(lab):
        m = el[i:j + 1]
        if m.any(): zs.append(M1[i:j + 1][m].mean())
    return np.mean(zs) - M1[N].mean() if zs else np.nan

def local(lab, W):
    vals = []
    for i, j in runs(lab):
        m = el[i:j + 1]
        if not m.any(): continue
        lo, hi = c[i] - 2.5, c[j] + 2.5
        nn = (lab == 'N') & el & (((c < lo) & (c >= lo - W)) | ((c > hi) & (c <= hi + W)))
        if nn.sum() == 0: continue
        vals.append(M1[i:j + 1][m].mean() - M1[nn].mean())
    return np.mean(vals) if vals else np.nan, vals

def trend(W):
    t = np.full(nb, np.nan)
    for b in range(nb):
        m = el & (np.abs(c - c[b]) <= W / 2)
        t[b] = M1[m].mean()
    return M1 - t

rows = []; obs = {}
stats = {'delta': lambda L: delta(L)[0], 'zone_weighted': zone_w}
for W in (15, 20, 30):
    stats[f'local_W{W}'] = (lambda W: (lambda L: local(L, W)[0]))(W)
for W in (30, 50, 80):
    r = trend(W)
    stats[f'detrend_W{W}'] = (lambda r: (lambda L: r[(L == 'R') & el].mean() - r[(L == 'N') & el].mean()))(r)
for k, L in enumerate(configs()):
    _, nR, nN = delta(L)
    valid = nR >= 7 and nN >= 20
    row = {'config': k, 'valid': valid, 'nR': nR, 'nN': nN}
    for s, f in stats.items(): row[s] = f(L)
    rows.append(row)
t = pd.DataFrame(rows); t.to_csv(out + '/vn_shift_stats.csv', index=False)
v = t[t.valid]
res = {}
for s in stats:
    o = t.loc[0, s]; x = v[s].dropna()
    res[s] = {'obs': round(float(o), 3), 'p_upper': round(float((x >= o).mean()), 3),
              'p_lower': round(float((x <= o).mean()), 3), 'n_valid': int(len(x))}
res['local_W20_per_zone'] = [round(float(x), 2) for x in local(lab0, 20)[1]]
res['local_W30_per_zone'] = [round(float(x), 2) for x in local(lab0, 30)[1]]
# east-west structure: mean M1 of eligible bins by s-range, all labels
for a, b in ((0, 90), (90, 180), (180, 255), (255, 352)):
    m = el & (c >= a) & (c < b)
    res[f'mean_M1_eligible_s{a}-{b}'] = {'mean': round(float(M1[m].mean()), 2), 'bins': int(m.sum()),
                                         'events': int(d.loc[m, 'n'].sum()), 'swarm': int(d.loc[m, 'n_swarm'].sum())}
from scipy.stats import spearmanr
m = el & (lab0 != 'X')
rho, p = spearmanr(c[m], M1[m]); res['spearman_s_vs_M1_eligible_RN'] = {'rho': round(float(rho), 3), 'p_iid': float(p), 'bins': int(m.sum())}
json.dump(res, open(out + '/vn_local_contrast.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
