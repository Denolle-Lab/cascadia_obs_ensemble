"""Level-parallel driver for one bayes1d tempering ladder: the levels run on separate processes that meet at the
swap step (stage B3, PI decision D-B181).

  from level_parallel import run_level_parallel
  res = run_level_parallel(sm, n_warm, n_burn, n_samp, thin, depth_grid, states0=states0, n_proc=8)

The result is the chain of Sampler.run(n_warm, n_burn, n_samp, thin, depth_grid, states0=states0) bit for bit, when
sm.s.level_rng is True: every level draws from its own random stream and the swaps from theirs (Sampler.run, L1), so
the order in which the levels are swept, or the process that sweeps them, does not change any draw. The sampler is not
changed: the per-level sweep, the swap step and the recording below repeat the body of Sampler.run's loop line for
line, and the driver refuses to run when bayes1d/sampler.py differs from the file it was checked against
(SAMPLER_SHA256). tests/test_parallel.py and tools/identity_b3.py compare the two drivers on every output.

Processes. The parent owns the first block of levels (level 0 included), decides the swaps with the swap stream,
records the beta = 1 samples and the trace, and writes the checkpoints; each child owns one contiguous block. A state
and its cache move between processes only when an accepted swap crosses a block boundary; they travel pickled through
pipes (exact).

Checkpoints. Every ckpt_every sweeps the parent gathers each level's state, cache, adaptation record and random-stream
state, with the swap stream, lineage, counters, trace and samples so far, and writes one pickle (atomic rename). A run
resumed from a checkpoint (resume=<file>), with any number of processes, continues the same chain bit for bit.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import resource
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from bayes1d import sampler as _sampler_mod
from bayes1d.model import profile
from bayes1d.sampler import VEL_MOVES

SAMPLER_SHA256 = "210f6fe8a32c2b4dfe3f91563a669b904109fe012622618c267bc2a022a69e36"   # bayes1d 0.3.0, a121a037


def sampler_sha256():
    return hashlib.sha256(Path(_sampler_mod.__file__).read_bytes()).hexdigest()


def check_sampler(allow_change=False):
    h = sampler_sha256()
    if h != SAMPLER_SHA256 and not allow_change:
        raise RuntimeError(f"bayes1d/sampler.py sha256 {h} differs from the checked file {SAMPLER_SHA256}: the "
                           "level-parallel driver repeats Sampler.run's loop and must be re-checked first")
    return h


def blocks_for(nt, n_proc):
    """Contiguous blocks of levels, sizes differing by at most one (larger blocks first)."""
    n_proc = max(1, min(int(n_proc), nt))
    sizes = [nt // n_proc + (1 if i < nt % n_proc else 0) for i in range(n_proc)]
    out, a = [], 0
    for sz in sizes:
        out.append(list(range(a, a + sz)))
        a += sz
    return out


def blocks_from_sizes(sizes):
    """Contiguous blocks of the given sizes (level 0 in the first)."""
    out, a = [], 0
    for sz in sizes:
        if int(sz) < 1:
            raise ValueError("block sizes must be positive")
        out.append(list(range(a, a + int(sz))))
        a += int(sz)
    return out


def balanced_sizes(weights, n_proc):
    """Sizes of n_proc contiguous blocks that minimise the largest summed weight (per-level cost)."""
    w = np.asarray(weights, float)
    n_proc = max(1, min(int(n_proc), w.size))

    def split(cap):
        sizes, acc, n = [], 0.0, 0
        for x in w:
            if n and acc + x > cap:
                sizes.append(n)
                acc, n = 0.0, 0
            acc += x
            n += 1
        sizes.append(n)
        return sizes

    lo, hi = float(w.max()), float(w.sum())
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if len(split(mid)) <= n_proc:
            hi = mid
        else:
            lo = mid
    sizes = split(hi)
    while len(sizes) < n_proc:                     # split the largest block (fewer blocks than processes)
        i = int(np.argmax(sizes))
        if sizes[i] < 2:
            break
        sizes[i:i + 1] = [sizes[i] - sizes[i] // 2, sizes[i] // 2]
    return sizes


def cpu_self():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


class LevelBlock:
    """The levels of one process: states, caches, adaptation records and random streams."""

    def __init__(self, sm, levels, recs):
        self.sm = sm
        self.levels = list(levels)
        self.states = {j: recs[j]["state"] for j in self.levels}
        self.caches = {j: recs[j]["cache"] for j in self.levels}
        self.levs = {j: recs[j]["lev"] for j in self.levels}
        self.rngs = {}
        for j in self.levels:
            g = np.random.default_rng()
            g.bit_generator.state = recs[j]["rng_state"]
            self.rngs[j] = g
        s = sm.s
        self.probs = np.asarray(s.move_probs, float) / np.sum(s.move_probs)
        self.jprobs = np.asarray(s.joint_probs, float) / np.sum(s.joint_probs)

    def sweep(self, it, stage):
        """One sweep of every level of the block: the body of Sampler.run's level loop."""
        sm, s = self.sm, self.sm.s
        probs, jprobs = self.probs, self.jprobs
        for j in self.levels:
            st, cache, lev = self.states[j], self.caches[j], self.levs[j]
            sm.rng = self.rngs[j]
            if stage != "warm" and not s.fix_column:
                for _ in range(s.n_vel):
                    kind = VEL_MOVES[sm.rng.choice(5, p=probs)]
                    a = sm.column_move(st, cache, kind, lev)
                    lev["acc"][kind][0] += int(a)
                    lev["acc"][kind][1] += 1
                    lev["win"][kind][0] += int(a)
                    lev["win"][kind][1] += 1
                for _ in range(s.n_joint):
                    sm.joint_move(st, cache, VEL_MOVES[sm.rng.choice(5, p=jprobs)], lev)
                if s.n_redraw and 1.0 / lev["beta"] >= s.redraw_t_min * (1 - 1e-12):
                    for _ in range(s.n_redraw):
                        sm.redraw_move(st, cache, lev)
            sm.hypo_move(st, cache, bool(it % 2), lev)
            for q in range(s.n_shift):
                sm.shift_move(st, cache, bool(q % 2), lev)
            sm.gibbs_terms(st, cache, lev)
            sm.gibbs_sigma(st, cache)
            sm.noise_move(st, cache, lev)
            if stage != "samp" and (it + 1) % s.adapt_every == 0:
                sm._adapt(lev)

    def ll_sums(self):
        return {j: self.caches[j]["ll"].sum() for j in self.levels}

    def apply_swaps(self, acc_pairs):
        """Swap the states of accepted pairs inside the block; return the states and caches that leave the block
        (keyed by their current level)."""
        mine = set(self.levels)
        out = {}
        for j in acc_pairs:
            a, b = j in mine, (j + 1) in mine
            if a and b:
                self.states[j], self.states[j + 1] = self.states[j + 1], self.states[j]
                self.caches[j], self.caches[j + 1] = self.caches[j + 1], self.caches[j]
                self.caches[j]["lm"] = self.caches[j + 1]["lm"] = None        # computed at the other temperature
            elif a:
                out[j] = (self.states[j], self.caches[j])
            elif b:
                out[j + 1] = (self.states[j + 1], self.caches[j + 1])
        return out

    def receive(self, incoming):
        """States arriving from a neighbouring block: incoming[level] = (state, cache)."""
        for j, (st, cache) in incoming.items():
            cache["lm"] = None
            self.states[j], self.caches[j] = st, cache

    def export(self):
        return {j: dict(state=self.states[j], cache=self.caches[j], lev=self.levs[j],
                        rng_state=self.rngs[j].bit_generator.state) for j in self.levels}

    def timing(self):
        return dict(forward_s=self.sm.timing["forward_s"], n_forward=self.sm.timing["n_forward"], cpu_s=cpu_self())


def _exchange_plan(acc_pairs, owner):
    """Cross-block moves of one swap step: list of (from_block, from_level, to_block, to_level)."""
    moves = []
    for j in acc_pairs:
        a, b = int(owner[j]), int(owner[j + 1])
        if a != b:
            moves.append((a, j, b, j + 1))
            moves.append((b, j + 1, a, j))
    return moves


def _child_main(conn, other_conns, sm, levels, recs, it0, n_tot, n_warm, n_burn, ckpt_every):
    for c in other_conns:                        # inherited ends of the other children's pipes
        c.close()
    try:
        blk = LevelBlock(sm, levels, recs)
        del recs
        for it in range(it0, n_tot):
            stage = "warm" if it < n_warm else ("burn" if it < n_warm + n_burn else "samp")
            blk.sweep(it, stage)
            conn.send(blk.ll_sums())
            acc_pairs = conn.recv()
            out = blk.apply_swaps(acc_pairs)
            if conn.recv() == "exchange":
                conn.send(out)
                blk.receive(conn.recv())
            if ckpt_every and (it + 1) % ckpt_every == 0 and it + 1 < n_tot:
                conn.send(blk.export())
        conn.send((blk.export(), blk.timing()))
        conn.close()
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        os._exit(3)


def fresh_records(sm, states0, root):
    """Per-level start records exactly as Sampler.run builds them: adaptation record new_level(beta_j), cache from
    the forward of the start state, random stream j of SeedSequence(root).spawn(nt + 1)."""
    s = sm.s
    nt = int(s.n_temps)
    betas = s.t_max ** (-np.arange(nt) / (nt - 1))
    seeds = np.random.SeedSequence(root).spawn(nt + 1)
    recs = {}
    for j in range(nt):
        stj = states0[j]
        T = sm.predict(stj["z"], stj["vp"], stj["r"], stj["hx"], stj["hy"], stj["hz"])
        recs[j] = dict(state=stj, cache=dict(T=T, ll=sm.ev_loglik(T, stj["tau"], stj["lam"])),
                       lev=sm.new_level(betas[j]), rng_state=np.random.default_rng(seeds[j]).bit_generator.state)
    swap_state = np.random.default_rng(seeds[nt]).bit_generator.state
    return recs, swap_state, betas


def run_level_parallel(sm, n_warm, n_burn, n_samp, thin, depth_grid, states0=None, n_proc=1, log=None,
                       log_every=500, ckpt_every=0, ckpt_path=None, resume=None, allow_sampler_change=False,
                       stop_after=None, block_sizes=None):
    """Sampler.run with the levels spread over n_proc processes (see the module text). states0: one start state per
    level (required unless resume). sm.rng must stand where Sampler.run would read it (after the start states were
    drawn). resume: a checkpoint file written by this driver (the sampler sm must be built with the same data, priors
    and settings). stop_after: tests only, stop after this many sweeps of this call and return the checkpoint.
    block_sizes: contiguous block sizes from level 0 (overrides n_proc; balanced_sizes gives them from per-level
    costs)."""
    sha = check_sampler(allow_sampler_change)
    s = sm.s
    nt = int(s.n_temps)
    if nt < 2 or not s.level_rng:
        raise ValueError("the level-parallel driver needs a tempering ladder (n_temps > 1) with level_rng")
    if s.n_joint and not s.collapse_terms:
        raise ValueError("the joint move needs collapse_terms")
    n_tot = n_warm + n_burn + n_samp
    cpu0 = cpu_self()
    fwd0 = (sm.timing["forward_s"], sm.timing["n_forward"])
    if resume is None:
        if states0 is None or len(states0) != nt:
            raise ValueError("states0 needs one state per level")
        root = int(sm.rng.integers(2 ** 63))                                 # as Sampler.run
        recs, swap_state, betas = fresh_records(sm, states0, root)
        it0 = 0
        out = {k: [] for k in ("ll", "k", "lam", "mu", "sig", "tau", "hx", "hy", "hz", "t0", "vp_prof", "vs_prof",
                               "z_nodes", "vp_nodes", "r_nodes")}
        trace = {k: [] for k in ("sweep", "ll", "k", "lamP", "lamS", "ll_levels", "lineage_levels")}
        swaps = np.zeros((nt - 1, 2), int)
        lineage = np.arange(nt)
        last_end = np.zeros(nt, int)
        last_end[lineage[0]] = -1
        last_end[lineage[nt - 1]] = 1
        trips = np.zeros(nt, int)
        timing_prev = dict(forward_s=0.0, n_forward=0, cpu_s=0.0, wall_s=0.0)
        rng_main_state = sm.rng.bit_generator.state
        # Sampler.run counts the forward calls of the start caches (made above in sm) with the sweeps'
        timing_prev["forward_s"] += sm.timing["forward_s"] - fwd0[0]
        timing_prev["n_forward"] += sm.timing["n_forward"] - fwd0[1]
    else:
        ck = pickle.loads(Path(resume).read_bytes())
        if ck["n_tot"] != n_tot or ck["n_warm"] != n_warm or ck["n_burn"] != n_burn or ck["thin"] != thin:
            raise ValueError("resume: sweep plan differs from the checkpoint")
        if ck["settings"] != s.to_dict():
            raise ValueError("resume: settings differ from the checkpoint")
        recs, swap_state, betas = ck["recs"], ck["swap_state"], ck["betas"]
        it0, out, trace, swaps = ck["it"], ck["out"], ck["trace"], ck["swaps"]
        lineage, last_end, trips = ck["lineage"], ck["last_end"], ck["trips"]
        timing_prev, rng_main_state = ck["timing"], ck["rng_main_state"]
        sm.rng.bit_generator.state = rng_main_state                       # where Sampler.run leaves its generator
    sm.timing["forward_s"], sm.timing["n_forward"] = 0.0, 0     # each process counts its own sweeps from here
    rng_main = sm.rng
    swap_rng = np.random.default_rng()
    swap_rng.bit_generator.state = swap_state
    if block_sizes is not None:
        blocks = blocks_from_sizes(block_sizes)
        if sum(len(b) for b in blocks) != nt:
            raise ValueError("block sizes must add up to the number of levels")
    else:
        blocks = blocks_for(nt, n_proc)
    owner = np.empty(nt, int)
    for b, lv in enumerate(blocks):
        owner[lv] = b
    n_end = n_tot if stop_after is None else min(n_tot, it0 + int(stop_after))
    ctx = get_context("fork")
    conns, procs = [None], [None]
    parent_ends = []
    for b in range(1, len(blocks)):
        pa, ch = ctx.Pipe()
        parent_ends.append(pa)
        p = ctx.Process(target=_child_main, args=(ch, list(parent_ends), sm, blocks[b], {j: recs[j] for j in blocks[b]},
                                                    it0, n_end, n_warm, n_burn, ckpt_every), daemon=True)
        p.start()
        ch.close()
        conns.append(pa)
        procs.append(p)
    blk = LevelBlock(sm, blocks[0], {j: recs[j] for j in blocks[0]})
    del recs
    t_start = time.perf_counter()

    def gather():
        recs_all = blk.export()
        for b in range(1, len(blocks)):
            recs_all.update(conns[b].recv())
        return recs_all

    def write_ckpt(it_next, recs_all):
        ck = dict(it=it_next, n_tot=n_tot, n_warm=n_warm, n_burn=n_burn, n_samp=n_samp, thin=thin,
                  settings=s.to_dict(), recs=recs_all, swap_state=swap_rng.bit_generator.state, betas=betas,
                  out=out, trace=trace, swaps=swaps, lineage=lineage, last_end=last_end, trips=trips,
                  timing=dict(timing_prev), rng_main_state=rng_main_state, sampler_sha256=sha,
                  written=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        if ckpt_path is not None:
            tmp = Path(str(ckpt_path) + ".tmp")
            tmp.write_bytes(pickle.dumps(ck, protocol=4))
            os.replace(tmp, ckpt_path)
        return ck

    try:
        for it in range(it0, n_end):
            stage = "warm" if it < n_warm else ("burn" if it < n_warm + n_burn else "samp")
            blk.sweep(it, stage)
            lls = blk.ll_sums()
            for b in range(1, len(blocks)):
                lls.update(conns[b].recv())
            # swap step (Sampler.run): adjacent pairs, even and odd alternately, one uniform per pair
            acc_pairs = []
            for j in range(it % 2, nt - 1, 2):
                lj, lk = lls[j], lls[j + 1]
                swaps[j, 1] += 1
                if np.log(swap_rng.uniform()) < (betas[j] - betas[j + 1]) * (lk - lj):
                    acc_pairs.append(j)
                    lineage[j], lineage[j + 1] = lineage[j + 1], lineage[j]
                    lls[j], lls[j + 1] = lls[j + 1], lls[j]
                    swaps[j, 0] += 1
            for b in range(1, len(blocks)):
                conns[b].send(acc_pairs)
            out0 = blk.apply_swaps(acc_pairs)
            moves = _exchange_plan(acc_pairs, owner)
            involved = {m[0] for m in moves}
            outgoing = {0: out0}
            for b in range(1, len(blocks)):
                if b in involved:
                    conns[b].send("exchange")
                    outgoing[b] = conns[b].recv()
                else:
                    conns[b].send("none")
            incoming = {b: {} for b in involved}
            for fb, fl, tb, tl in moves:
                incoming[tb][tl] = outgoing[fb][fl]
            for b in sorted(involved):
                if b == 0:
                    blk.receive(incoming[0])
                else:
                    conns[b].send(incoming[b])
            if last_end[lineage[0]] == 1:
                trips[lineage[0]] += 1
            last_end[lineage[0]] = -1
            last_end[lineage[nt - 1]] = 1
            # recording from the beta = 1 level (Sampler.run)
            sm.rng = blk.rngs[0]
            st, cache = blk.states[0], blk.caches[0]
            if (it + 1) % 10 == 0:
                trace["sweep"].append(it + 1)
                trace["ll"].append(float(cache["ll"].sum()))
                trace["k"].append(int(st["z"].size))
                trace["lamP"].append(float(st["lam"][0]))
                trace["lamS"].append(float(st["lam"][1]))
                trace["ll_levels"].append([float(lls[j]) for j in range(nt)])
                trace["lineage_levels"].append(lineage.copy())
            if stage == "samp" and (it - n_warm - n_burn + 1) % thin == 0:
                out["ll"].append(float(cache["ll"].sum()))
                out["k"].append(int(st["z"].size))
                out["lam"].append(st["lam"].copy())
                out["mu"].append(st["mu"].copy())
                out["sig"].append(st["sig"].copy())
                out["tau"].append(st["tau"].copy())
                out["hx"].append(st["hx"].copy())
                out["hy"].append(st["hy"].copy())
                out["hz"].append(st["hz"].copy())
                out["t0"].append(sm.draw_origin(st, cache))
                vpp, vsp = profile(st["z"], st["vp"], st["r"], depth_grid)
                out["vp_prof"].append(vpp)
                out["vs_prof"].append(vsp)
                pad = np.full(sm.cp.kmax, np.nan)
                for key, src in (("z_nodes", "z"), ("vp_nodes", "vp"), ("r_nodes", "r")):
                    a = pad.copy()
                    a[: st[src].size] = st[src]
                    out[key].append(a)
            if log is not None and ((it + 1) % log_every == 0 or it == n_tot - 1):
                el = time.perf_counter() - t_start
                acc0 = blk.levs[0]["acc"]
                ar = {m: (acc0[m][0] / acc0[m][1] if acc0[m][1] else np.nan) for m in acc0}
                sw = " swap " + " ".join(f"{a_ / max(b_, 1):.2f}" for a_, b_ in swaps)
                lsv = " ll_levels " + " ".join(f"{lls[j]:.0f}" for j in range(nt))
                log(f"sweep {it + 1}/{n_tot} [{stage}] ll {cache['ll'].sum():.1f} k {st['z'].size} "
                    f"lam {st['lam'][0]:.3f} {st['lam'][1]:.3f} sig {np.round(st['sig'], 3).tolist()} "
                    f"acc " + " ".join(f"{m}:{v:.2f}" for m, v in ar.items()) + sw + lsv + f" | {el:.0f} s"
                    f" | procs {len(blocks)}")
            if ckpt_every and (it + 1) % ckpt_every == 0 and it + 1 < n_end:
                write_ckpt(it + 1, gather())
        # end: final records and timing from every block
        recs_all = blk.export()
        tim = [blk.timing()]
        for b in range(1, len(blocks)):
            r, t = conns[b].recv()
            recs_all.update(r)
            tim.append(t)
        for p in procs[1:]:
            p.join()
    except BaseException:
        for p in procs[1:]:
            if p.is_alive():
                p.terminate()
        raise
    wall = time.perf_counter() - t_start
    tim[0]["cpu_s"] = cpu_self() - cpu0
    timing_now = dict(forward_s=timing_prev["forward_s"] + sum(t["forward_s"] for t in tim),
                      n_forward=timing_prev["n_forward"] + sum(t["n_forward"] for t in tim),
                      cpu_s=timing_prev["cpu_s"] + sum(t["cpu_s"] for t in tim),
                      wall_s=timing_prev["wall_s"] + wall)
    sm.rng = rng_main
    if n_end < n_tot:                            # tests: partial run, return its checkpoint
        timing_prev = timing_now
        return write_ckpt(n_end, recs_all)
    levs = [recs_all[j]["lev"] for j in range(nt)]
    states = [recs_all[j]["state"] for j in range(nt)]
    res = {k: np.asarray(v) for k, v in out.items()}
    res["trace"] = {k: np.asarray(v) for k, v in trace.items()}
    res["acc"] = {m: list(v) for m, v in levs[0]["acc"].items()}
    res["level_acc"] = {m: np.array([lv["acc"][m] for lv in levs]) for m in levs[0]["acc"]}
    res["level_jsteps"] = {m: np.array([lv["jsteps"][m] for lv in levs]) for m in levs[0]["jsteps"]}
    res["level_steps"] = {m: np.array([lv["steps"][m] for lv in levs]) for m in levs[0]["steps"]}
    res["swap"] = {"accepted": swaps[:, 0], "proposed": swaps[:, 1], "betas": betas}
    res["final_steps"] = dict(levs[0]["steps"], step_xy=levs[0]["step_xy"], step_z=levs[0]["step_z"],
                              **{"joint_" + k: v for k, v in levs[0]["jsteps"].items()})
    res["timing"] = dict(forward_s=timing_now["forward_s"], n_forward=timing_now["n_forward"],
                         wall_s=timing_now["wall_s"], sweeps=n_tot, n_temps=nt, cpu_s_all_processes=timing_now["cpu_s"],
                         n_proc=len(blocks), cpu_s_per_block=[t["cpu_s"] for t in tim])
    res["final_state"] = {k: (np.copy(v) if isinstance(v, np.ndarray) else v) for k, v in states[0].items()}
    res["final_states"] = [{k: (np.copy(v) if isinstance(v, np.ndarray) else v) for k, v in stj.items()}
                           for stj in states]
    res["round_trips"] = {"per_lineage": trips.copy(), "total": int(trips.sum()), "final_lineage": lineage.copy()}
    return res
