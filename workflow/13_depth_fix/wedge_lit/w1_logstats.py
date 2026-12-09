"""W1 (PRIVATE run folder). Statistics of downhole sonic logs (Vp) and dipole shear logs (Vs) from the LDEO LogDB
standard (processed ASCII) data of margin drill holes; downloads kept in /wd4/mdenolle_depthfix/W/papers/ldeo_*.
Depth datum: wireline matched depth below seafloor (m WMSF / mbsf). Null -999.25 removed; Vs <= 0 removed.
Output: W/derived/log_stats.csv (one row per hole, log, depth bin) and log_meta.csv."""
import glob, os, re, sys
import numpy as np, pandas as pd
B = "/wd4/mdenolle_depthfix/W/papers"
OUT = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/W/derived"
# hole: (lat, lon, seafloor mbrf, rig floor note) from the LDEO info-std pages (documents zip of each hole)
META = {
 "889A": (48 + 41.958/60, -(126 + 52.098/60), "1322 mbrf (bottom felt)"),
 "889B": (48 + 41.85/60, -(126 + 52.392/60), "1327 mbrf (bottom felt)"),
 "U1325C": (48 + 38.7006/60, -(126 + 59.0069/60), "2205 mbrf (loggers)"),
 "U1326D": (48 + 37.630/60, -(127 + 3.03/60), "1837 mbrf (GR step)"),
 "U1327E": (48 + 41.895/60, -(126 + 51.906/60), "1313.4 mbrf (loggers)"),
 "U1328C": (48 + 40.0567/60, -(126 + 51.0436/60), "1280 mbrf (loggers)"),
 "1244E": (44 + 35.1709/60, -(125 + 7.1719/60), "904.5 mbrf (GR step)"),
 "1245E": (44 + 35.1702/60, -(125 + 8.9605/60), "883.5 mbrf (GR step)"),
 "1247B": (44 + 34.6589/60, -(125 + 9.0766/60), "846 mbrf (bottom felt)"),
 "1250F": (44 + 34.1166/60, -(125 + 9.0025/60), "806.5 mbrf (GR step)"),
 "1251H": (44 + 34.2089/60, -(125 + 4.4514/60), "1219.5 mbrf (GR step)"),
 "891C": (44 + 38.64/60, -(125 + 19.56/60), "2675 mbrf (bottom felt)"),
}
BINS = [(0, 100), (100, 150), (150, 200), (200, 300), (300, 500)]


def read(f):
    L = open(f, errors="replace").read().splitlines()
    i = next(k for k, l in enumerate(L) if l.startswith("DEPTH"))
    cols = L[i].split()
    rows = [l.split() for l in L[i + 2:] if l.strip()]
    df = pd.DataFrame([r[:len(cols)] for r in rows if len(r) >= len(cols)], columns=cols).astype(float)
    return df.replace(-999.25, np.nan)


rec, meta = [], []
for hole, (lat, lon, sf) in META.items():
    files = sorted(glob.glob(f"{B}/ldeo_*{hole}_*/x*/*{hole}_*.dat"))
    for f in files:
        name = os.path.basename(f)
        if not re.search(r"(sdt|dsi)", name) or "misc" in name:
            continue
        if name.endswith("-ls.dat") and os.path.exists(f.replace("-ls.dat", "-ls-proc.dat")):
            continue                     # keep the processed sonic when it exists
        df = read(f)
        z = df.iloc[:, 0]
        for col in df.columns[1:]:
            if col not in ("VP1", "VELP", "VCO", "VS1", "VS2", "VST", "VP"):
                continue
            v = df[col].where(df[col] > 0.05)
            kind = "Vs" if col.startswith("VS") else "Vp"
            ok = v.notna()
            if ok.sum() < 20:
                continue
            meta.append(dict(hole=hole, file=name, col=col, kind=kind, lat=round(lat, 4), lon=round(lon, 4), seafloor=sf,
                             top_mbsf=round(z[ok].min(), 1), bot_mbsf=round(z[ok].max(), 1), n=int(ok.sum())))
            for a, b in BINS + [(0, 1e9)]:
                m = ok & (z >= a) & (z < b)
                if m.sum() < 20:
                    continue
                vv = v[m]
                rec.append(dict(hole=hole, file=name, col=col, kind=kind, zbin=f"{a}-{b if b < 1e8 else 'all'}",
                                z_lo=round(z[m].min(), 1), z_hi=round(z[m].max(), 1), n=int(m.sum()),
                                p10=round(vv.quantile(.1), 3), median=round(vv.median(), 3), p90=round(vv.quantile(.9), 3),
                                harmonic=round(1 / np.mean(1 / vv), 3)))
pd.DataFrame(meta).to_csv(f"{OUT}/log_meta.csv", index=False)
R = pd.DataFrame(rec)
R.to_csv(f"{OUT}/log_stats.csv", index=False)
pd.set_option("display.width", 220)
print(R[R.zbin.str.endswith("all")].to_string(index=False))

# ---- pooled per hole and bin: Vp from sonic (VP1, VCO, VELP; processed files), Vs from dipole VS1 and VS2 (VST, the
# Stoneley-derived value, is excluded: it is not a direct shear measurement and is constant 3.048 in U1325C dsi2)
pool = []
for hole in META:
    files = sorted(glob.glob(f"{B}/ldeo_*{hole}_*/x*/*{hole}_*.dat"))
    zs = {"Vp": [], "Vs": []}
    for f in files:
        name = os.path.basename(f)
        if not re.search(r"(sdt|dsi)", name) or "misc" in name:
            continue
        if name.endswith("-ls.dat") and os.path.exists(f.replace("-ls.dat", "-ls-proc.dat")):
            continue
        if "sdtspl" in name:          # spliced copy of the upper and lower sonic runs: not pooled twice
            continue
        df = read(f)
        z = df.iloc[:, 0]
        for col in df.columns[1:]:
            kind = "Vp" if col in ("VP1", "VCO", "VELP") else ("Vs" if col in ("VS1", "VS2") else None)
            if kind is None:
                continue
            v = df[col].where(df[col] > 0.05)
            ok = v.notna()
            zs[kind].append(pd.DataFrame({"z": z[ok].values, "v": v[ok].values}))
    for kind, L in zs.items():
        if not L:
            continue
        A = pd.concat(L)
        for a, b in BINS + [(0, 1e9)]:
            m = (A.z >= a) & (A.z < b)
            if m.sum() < 20:
                continue
            vv = A.v[m]
            pool.append(dict(hole=hole, kind=kind, zbin=f"{a}-{b if b < 1e8 else 'all'}", z_lo=round(A.z[m].min(), 1),
                             z_hi=round(A.z[m].max(), 1), n=int(m.sum()), p10=round(vv.quantile(.1), 3),
                             median=round(vv.median(), 3), p90=round(vv.quantile(.9), 3),
                             harmonic=round(1 / np.mean(1 / vv), 3), lat=round(META[hole][0], 4), lon=round(META[hole][1], 4),
                             seafloor=META[hole][2]))
P = pd.DataFrame(pool)
P.to_csv(f"{OUT}/log_pooled.csv", index=False)
print(P[P.zbin.str.endswith("all")].to_string(index=False))
# 889B VSP checkshots (one-way transit times, ms, WST stacks): interval velocity by least squares between 126 and 243 mbsf
vsp = glob.glob(f"{B}/ldeo_odp146_889B_*/x_146-889B_vsp_ascii/146-889B_wst-stacks-summary.txt")[0]
rows = [l.split() for l in open(vsp, errors="replace") if re.match(r"^\d+\s+\d", l)]
zz = np.array([float(r[0]) for r in rows]); tt = np.array([float(r[1]) for r in rows]) / 1000
c = np.polyfit(tt, zz, 1)
print(f"889B VSP: {len(zz)} levels {zz.min():.0f}-{zz.max():.0f} mbsf; interval Vp (slope dz/dt) = {c[0]/1000:.3f} km/s")
open(f"{OUT}/vsp_889B.txt", "w").write(f"levels {len(zz)} depth {zz.min():.0f}-{zz.max():.0f} mbsf interval_vp_kms {c[0]/1000:.3f}\n")
