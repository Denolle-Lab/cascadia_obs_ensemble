"""Diagnostic 4 (synthetic only): the exact study path (s1_synth.run_rep) after amendment A1."""
import os, sys, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, "/home/mdenolle/wt_cascade/workflow/12_cascade_driven")
from concurrent.futures import ProcessPoolExecutor, as_completed
import s1_synth as SY, s1_etas as E

if __name__ == "__main__":
    E.lib()
    rows = []
    def add(n, **kw):
        base = dict(scen="S0", N=1000, n_br=0.45, f=0.0, h=1.3, variant="base")
        base.update(kw)
        for r in range(n):
            rows.append(dict(base, rep=r))
    add(48, scen="S0", N=1000)
    add(24, scen="S0", N=2000)
    for sc in ("S1", "S2", "S3"):
        add(16, scen=sc, N=1000, f=0.2)
    for k, r in enumerate(rows):
        r["id"] = k
        r["seed"] = 31337000 + 1000 * k + SY.SCEN_ID[r["scen"]]
    outf = open(sys.argv[1], "a")
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for fu in as_completed([ex.submit(SY.run_rep, r) for r in rows]):
            r = fu.result()
            outf.write(json.dumps({a: (b.item() if hasattr(b, "item") else b) for a, b in r.items()}, default=str) + "\n")
            outf.flush()
    print("done")
