"""B2a: noise realisations 2 and 3 of syn50 (same truth, same geometry, same a-priori errors; new pick noise).

  python tools/b2a_data.py --syn <B1 data dir with dataset.npz and truth.json> --out <dir> --realisations 2,3

Realisation 1 is the B1 data set itself (not rewritten). For realisation r the picks are
  t = (t0 - t_ref)_true + T(true column, true hypocentre) + tau_true + err * N(0, 1)
with N(0, 1) from numpy default_rng(SeedSequence([20261210, r])) in the pick order of the B1 dataset.npz, T from the
numpy forward (the one that made the B1 data), and the per-event reference times of B1, so truth.json (origin-time
offsets included) holds for every realisation. Writes <out>/real<r>/dataset.npz, truth.json (a copy), meta.json.
Private: the geometry derives from the unpublished v6.3 pick set; outputs stay on /wd1 and /wd4.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from bayes1d.forward import first_arrival  # noqa: E402

SEED_ENTROPY = 20261210


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--syn", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--realisations", default="2,3")
    a = ap.parse_args()
    syn = Path(a.syn)
    z = dict(np.load(syn / "dataset.npz", allow_pickle=False))
    t = json.loads((syn / "truth.json").read_text())
    pe, ps, ph = z["pk_ev"], z["pk_sta"], z["pk_ph"]
    ex, ey, ez = (np.array(t[k], float) for k in ("ev_x", "ev_y", "ev_z"))
    tops, vp, vs = (np.array(t[k], float) for k in ("tops", "vp", "vs"))
    D = np.hypot(ex[pe] - z["sta_x"][ps], ey[pe] - z["sta_y"][ps])
    dc = ez[pe] - z["sta_w"][ps]
    T = np.where(ph == 0, first_arrival(tops, vp, D, dc, 0.0), first_arrival(tops, vs, D, dc, 0.0))
    pred = np.array(t["ev_t0_minus_ref"])[pe] + T + np.array(t["tau"])[2 * ps + ph]
    # check: realisation 1 minus the noise-free prediction is the B1 noise, about N(0, err^2)
    r1 = (z["pk_t"] - pred) / z["pk_err"]
    out = Path(a.out)
    rows = []
    for r in (int(x) for x in a.realisations.split(",")):
        rng = np.random.default_rng(np.random.SeedSequence([SEED_ENTROPY, r]))
        nz = rng.standard_normal(pred.size)
        zr = dict(z)
        zr["pk_t"] = pred + nz * z["pk_err"]
        od = out / f"real{r}"
        od.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(od / "dataset.npz", **zr)
        shutil.copyfile(syn / "truth.json", od / "truth.json")
        now = subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip()
        meta = dict(created=now, argv=sys.argv, realisation=r, seed=dict(entropy=SEED_ENTROPY, key=[SEED_ENTROPY, r]),
                    source=dict(dataset=str(syn / "dataset.npz"), dataset_md5=md5(syn / "dataset.npz"),
                                truth=str(syn / "truth.json"), truth_md5=md5(syn / "truth.json")),
                    out_md5=md5(od / "dataset.npz"),
                    noise_check=dict(P_sd_over_err=float(nz[ph == 0].std()), S_sd_over_err=float(nz[ph == 1].std()),
                                     chi2_per_pick=float(np.mean(nz ** 2)), n=int(nz.size)),
                    realisation1_noise_check=dict(P_sd_over_err=float(r1[ph == 0].std()),
                                                  S_sd_over_err=float(r1[ph == 1].std()),
                                                  chi2_per_pick=float(np.mean(r1 ** 2))),
                    private="geometry from the v6.3 pick set (unpublished association): not for git or public pages")
        (od / "meta.json").write_text(json.dumps(meta, indent=1))
        rows.append(meta)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
