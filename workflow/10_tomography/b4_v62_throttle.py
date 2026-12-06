"""Catalog v6.2: keep this stream's processes inside the machine's free cores (brief v62: leave >= 30 of 128 cores free on a
shared machine). Every PERIOD s: others = CPU (in cores) of every process that is not this stream's (args without MINE),
budget = CAP - others, split evenly over the groups of control files; each control file of a group gets
clamp(budget / groups, MIN, MAX). The control files are the ones b4_time_grids.pool_map / b4_v6_reloc.run_pool re-read
(a number per file), so running jobs are never killed: the pools only start fewer new ones.

  setsid nohup python b4_v62_throttle.py --group a1,a2@DONE_A%2.4 --group b1 [--cap 98] [--min 2] [--max 24] > log 2>&1 &
A group's optional weight (after '%', default 1) sets its share of the budget; a group at --max passes the rest on.
A group is managed (and counted in the split) once its start file (after '^') exists and until its done file (after
'@') exists: --group f1,f2^START@DONE. The script exits when every group is done or the file --stop exists.
"""
import argparse
import subprocess
import time
from pathlib import Path

MINE = ("/wd4/mdenolle_v62", "/home/mdenolle/wt_v62", "v6.2_staging")


def others_cores():
    out = subprocess.run(["ps", "-eo", "pid,pcpu,etimes,args", "--no-headers"], capture_output=True, text=True).stdout
    tot = 0.0
    for line in out.splitlines():
        p = line.split(None, 3)
        if len(p) < 4:
            continue
        pid, cpu, et, args = p[0], float(p[1]), int(p[2]), p[3]
        if et < 20 or cpu < 1 or any(m in args for m in MINE):
            continue
        try:                                   # Grid2Time / NLLoc run with relative control files: mine by cwd
            cwd = str(Path(f"/proc/{pid}/cwd").resolve())
        except OSError:
            cwd = ""
        if any(m in cwd for m in MINE):
            continue
        tot += cpu / 100.0
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True)
    ap.add_argument("--cap", type=float, default=98.0)
    ap.add_argument("--min", type=int, default=2)
    ap.add_argument("--max", type=int, default=24)
    ap.add_argument("--period", type=float, default=60.0)
    ap.add_argument("--stop", default="/wd4/mdenolle_v62/STOP_THROTTLE")
    a = ap.parse_args()
    def parse(g):
        g, w = (g.split("%") + ["1"])[:2]               # optional weight: --group files^START@DONE%W
        g, done = (g.split("@") + [None])[:2]
        g, start = (g.split("^") + [None])[:2]
        return [Path(f) for f in g.split(",")], Path(start) if start else None, Path(done) if done else None, float(w)
    groups = [parse(g) for g in a.group]

    def shares(budget, ws):
        """budget split in proportion to the weights, each clamped to [min, max]; what a capped group cannot use
        goes to the others (water filling)."""
        out, free, left = [None] * len(ws), list(range(len(ws))), budget
        while free:
            tot = sum(ws[i] for i in free)
            capped = [i for i in free if left * ws[i] / tot >= a.max]
            if not capped:
                for i in free:
                    out[i] = int(max(a.min, min(a.max, left * ws[i] // tot)))
                break
            for i in capped:
                out[i] = a.max
                left -= a.max
                free.remove(i)
        return out
    last = None
    while not Path(a.stop).exists():
        if all(done is not None and done.exists() for _, _, done, _ in groups):
            break
        live = [(fs, w) for fs, start, done, w in groups
                if (start is None or start.exists()) and (done is None or not done.exists())]
        if not live:
            time.sleep(a.period)
            continue
        oth = others_cores()
        budget = a.cap - oth
        sh = shares(budget, [w for _, w in live])
        for (g, _), each in zip(live, sh):
            for f in g:
                f.parent.mkdir(parents=True, exist_ok=True)
                if not f.exists() or f.read_text().strip() != str(each):
                    f.write_text(f"{each}\n")
        if sh != last:
            print(time.strftime("%F %T"), f"others {oth:.1f} cores, budget {budget:.0f}, {len(live)} groups -> {sh}",
                  flush=True)
            last = sh
        time.sleep(a.period)
    print(time.strftime("%F %T"), "throttle stopped", flush=True)


if __name__ == "__main__":
    main()
