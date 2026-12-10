"""Q9A step 2 stage a (DRAFT/TEST RUN, region config not signed off): run q9a2_station.py jobs with a process cap and a
free-memory floor (RULES_q9a2.md section 4). A job starts only while fewer than --nproc jobs run and MemAvailable is
above the config's floor plus --need GiB. Each job's /usr/bin/time line goes to <scr>/logs.
Usage: python q9a2_launch.py --config CONFIG --nproc N --need GIB --jobs STA:part[:zbot] ...
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q9a2_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--need", type=float, default=6.0)
    ap.add_argument("--jobs", nargs="+", required=True)
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    assert a.nproc <= cfg["max_procs"]
    scr = Path(cfg["scr"])
    here = Path(__file__).resolve().parent
    todo = list(a.jobs)
    running = []
    while todo or running:
        running = [p for p in running if p[0].poll() is None]
        if todo and len(running) < a.nproc and C.mem_avail_gib() > cfg["mem_floor_gib"] + a.need:
            j = todo.pop(0)
            p = j.split(":")
            sta, part = p[0], p[1]
            cmd = [str(scr / "py.sh"), str(here / "q9a2_station.py"), "--config", cfg["_path"], "--sta", sta,
                   "--part", part]
            tag = f"{sta}_{part}"
            if len(p) > 2:
                cmd += ["--zbot", p[2]]
                tag += f"_zbot{p[2]}"
            log = open(scr / "logs" / f"{tag}_PRIVATE.log", "w")
            cmd = ["/usr/bin/time", "-f", "%U %S %e %M", "-o", str(scr / "logs" / f"{tag}.time")] + cmd
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), tag))
            C.log("start", tag, "mem avail", round(C.mem_avail_gib(), 1))
            time.sleep(5)
            continue
        time.sleep(10)
    C.log("all done")


if __name__ == "__main__":
    main()
