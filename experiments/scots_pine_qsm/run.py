"""Scots pine branch traits against TreeQSM models of laser-scanned pines.

    python3 run.py baseline   # hero form against all real trees
    python3 run.py fit        # fit the stand habit on the fit split, write results/fit.json
    python3 run.py test       # KS on held-out trees with the fitted habit, write results/test.json

Data directory (see README): $SCOTS_PINE_DATA/loobos/cyl_data_TREE*_noreg.txt and
$SCOTS_PINE_DATA/belgium/qsm/PSYL*.mat.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from grow import Engine  # noqa: E402
from qsm import (MIN_BRANCH_DIAM_M, from_segments, leonardo_exponent, load_belgium,  # noqa: E402
                 load_loobos, tree_traits)

DATA = os.environ.get("SCOTS_PINE_DATA", os.path.join(HERE, "data"))
RESULTS = os.path.join(HERE, "results")

# ---------------------------------------------------------------- pre-registered protocol
SPLIT_SEED = 20261209
HELD_OUT_PER_PLOT = 5  # Belgian plots PSYLA and PSYLB, 15 trees each
N_SYNTH = 60
FIT_SEEDS = range(1, 1 + N_SYNTH)
TEST_SEEDS = range(1001, 1001 + N_SYNTH)
LOOBOS_SEEDS = range(2001, 2001 + N_SYNTH)
PERMUTATIONS = 2000
ALPHA = 0.05
FORK_PARENT_MIN_D = 0.10  # QSM fork radii below this are dominated by radius overestimation

BRANCH_TRAITS = ["rel_diam", "rel_len", "rel_height", "angle_deg"]
TREE_TRAITS = ["slenderness", "n_branches"]
FORK_TRAITS = ["area_ratio"]
ALL_TRAITS = BRANCH_TRAITS + TREE_TRAITS + FORK_TRAITS
# Loobos QSMs clamp branch radius at 2.5 cm, so only radius-free traits are tested there.
LOOBOS_TRAITS = ["rel_len", "rel_height", "angle_deg"]

# Fitted parameters, their start point and bounds.
PARAMS = {
    "limbs": (48, 8, 160),
    "crown_base": (0.45, 0.10, 0.85),
    "limb_reach": (0.12, 0.01, 0.45),
    "reach_taper": (1.0, 0.0, 3.0),
    "reach_spread": (0.6, 0.0, 1.6),
    "limb_pitch_deg": (15.0, -30.0, 60.0),
    "pitch_spread_deg": (18.0, 0.0, 45.0),
    "twig_radius_m": (0.006, 0.002, 0.02),
    "pipe_exponent": (2.0, 1.6, 3.5),
    "buckling_safety": (2.0, 0.6, 5.0),
}


def tree_values(t, trait):
    if trait in BRANCH_TRAITS:
        return getattr(t, trait)
    if trait == "slenderness":
        return np.array([t.height / t.dbh])
    if trait == "n_branches":
        return np.array([float(len(t.rel_diam))])
    if trait == "area_ratio":
        keep = 2.0 * t.fork_parent_r >= FORK_PARENT_MIN_D
        return t.area_ratio[keep]
    raise KeyError(trait)


def ks_stat(a, b):
    if len(a) == 0 or len(b) == 0:
        return 1.0
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, side="right") / len(a)
    fb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))


def tree_permutation_ks(group_a, group_b, trait, rng, perms=PERMUTATIONS):
    """KS statistic on pooled values; p-value from permuting whole trees between the groups.

    Branches of one tree are not independent, so the asymptotic KS p-value on pooled branches
    is far too small. Shuffling tree labels keeps each tree's branches together.
    """
    va = [tree_values(t, trait) for t in group_a]
    vb = [tree_values(t, trait) for t in group_b]
    d_obs = ks_stat(np.concatenate(va), np.concatenate(vb))
    pool = va + vb
    na = len(va)
    hits = 0
    for _ in range(perms):
        idx = rng.permutation(len(pool))
        a = np.concatenate([pool[i] for i in idx[:na]])
        b = np.concatenate([pool[i] for i in idx[na:]])
        hits += ks_stat(a, b) >= d_obs - 1e-12
    return d_obs, (hits + 1) / (perms + 1)


def holm(pvals: dict[str, float], alpha=ALPHA) -> dict[str, bool]:
    order = sorted(pvals, key=pvals.get)
    m = len(order)
    reject, still = {}, True
    for k, name in enumerate(order):
        still = still and pvals[name] <= alpha / (m - k)
        reject[name] = still
    return reject


# ---------------------------------------------------------------- data and split

def load_real():
    lo = [tree_traits(c) for c in load_loobos(os.path.join(DATA, "loobos"))]
    be = [tree_traits(c) for c in load_belgium(os.path.join(DATA, "belgium", "qsm"))]
    if not lo or not be:
        sys.exit(f"no QSM data under {DATA}; see README")
    return lo, be


def split(belgium):
    rng = np.random.default_rng(SPLIT_SEED)
    held = set()
    for plot in ("PSYLA", "PSYLB"):
        names = sorted(t.name for t in belgium if os.path.basename(t.name).startswith(plot)
                       and not os.path.basename(t.name)[len(plot):].isalpha())
        held.update(rng.choice(names, HELD_OUT_PER_PLOT, replace=False).tolist())
    fit = [t for t in belgium if t.name not in held]
    test = [t for t in belgium if t.name in held]
    return fit, test


def synth_heights(real, seeds, salt):
    rng = np.random.default_rng(SPLIT_SEED + salt)
    hs = np.array([t.height for t in real])
    return [float(rng.choice(hs) * rng.uniform(0.95, 1.05)) for _ in seeds]


# ---------------------------------------------------------------- synthetic population

class Pool:
    def __init__(self, workers=int(os.environ.get("WORKERS", "3"))):
        self.engines = [Engine() for _ in range(workers)]
        self.ex = ThreadPoolExecutor(workers)

    def grow(self, seeds, heights, habit):
        seeds = list(seeds)
        chunks = [list(range(i, len(seeds), len(self.engines))) for i in range(len(self.engines))]

        def work(k):
            e = self.engines[k]
            return [(i, e.pine(seeds[i], heights[i], habit)) for i in chunks[k]]

        rows = [r for part in self.ex.map(work, range(len(self.engines))) for r in part]
        rows.sort()
        return [tree_traits(from_segments(f"rootcause/{seeds[i]}", segs)) for i, segs in rows]

    def close(self):
        for e in self.engines:
            e.close()


def habit_from_vector(x):
    h = {}
    for (k, (_, lo, hi)), v in zip(PARAMS.items(), x):
        h[k] = float(np.clip(v, lo, hi))
    h["limbs"] = float(round(h["limbs"]))
    return h


def describe(trees):
    def q(a):
        return [round(float(v), 4) for v in np.percentile(a, [10, 50, 90])] if len(a) else None

    out = {"trees": len(trees)}
    for tr in ALL_TRAITS:
        out[tr] = q(np.concatenate([tree_values(t, tr) for t in trees]))
    big = [t for t in trees]
    keep = []
    for t in big:
        m = 2.0 * t.fork_parent_r >= 0.20
        keep.append(type(t)(t.name, t.source, t.height, t.dbh, t.rel_diam, t.rel_len, t.rel_height,
                            t.angle_deg, t.area_ratio[m], t.fork_parent_r[m],
                            [c for c, k in zip(t.fork_child_r, m) if k]))
    out["leonardo_delta_forks_d_ge_20cm"] = round(leonardo_exponent(keep), 3)
    return out


def compare(real, synth, traits, rng):
    rows = {}
    for tr in traits:
        d, p = tree_permutation_ks(real, synth, tr, rng)
        rows[tr] = {"D": round(d, 4), "p": round(p, 4)}
    rej = holm({k: v["p"] for k, v in rows.items()})
    for k in rows:
        rows[k]["reject"] = rej[k]
    return rows


def objective(real, synth):
    return sum(ks_stat(np.concatenate([tree_values(t, tr) for t in real]),
                       np.concatenate([tree_values(t, tr) for t in synth])) for tr in ALL_TRAITS)


# ---------------------------------------------------------------- commands

def cmd_baseline():
    lo, be = load_real()
    pool = Pool()
    rng = np.random.default_rng(1)
    hero = pool.grow(FIT_SEEDS, synth_heights(be, FIT_SEEDS, 0), None)
    pool.close()
    res = {
        "hero_vs_belgium": compare(be, hero, ALL_TRAITS, rng),
        "site_control_loobos_vs_belgium": compare(lo, be, LOOBOS_TRAITS, rng),
        "describe": {"belgium": describe(be), "loobos": describe(lo), "hero": describe(hero)},
    }
    write("baseline.json", res)


def cmd_fit(maxfev=int(os.environ.get("MAXFEV", "260"))):
    from scipy.optimize import minimize

    lo, be = load_real()
    fit, _ = split(be)
    heights = synth_heights(fit, FIT_SEEDS, 0)
    pool = Pool()
    lo_b = np.array([v[1] for v in PARAMS.values()])
    hi_b = np.array([v[2] for v in PARAMS.values()])
    scale = hi_b - lo_b
    x0 = (np.array([v[0] for v in PARAMS.values()]) - lo_b) / scale
    trace = []
    t0 = time.time()
    # Every evaluation is appended here; Nelder-Mead is deterministic, so a rerun after a crash
    # replays the cached points instantly and continues where it stopped.
    os.makedirs(RESULTS, exist_ok=True)
    cache_path = os.path.join(RESULTS, "fit_cache.jsonl")
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as fh:
            for line in fh:
                r = json.loads(line)
                cache[json.dumps(r["habit"], sort_keys=True)] = r["objective"]

    def f(z):
        h = habit_from_vector(lo_b + np.clip(z, 0, 1) * scale)
        key = json.dumps(h, sort_keys=True)
        if key in cache:
            val = cache[key]
        else:
            val = objective(fit, pool.grow(FIT_SEEDS, heights, h))
            val += 10.0 * float(np.sum(np.clip(-z, 0, None) + np.clip(z - 1, 0, None)))
            val = round(val, 5)
            cache[key] = val
            with open(cache_path, "a") as fh:
                fh.write(json.dumps({"habit": h, "objective": val}) + "\n")
        trace.append({"habit": h, "objective": val})
        if len(trace) % 10 == 0:
            best = min(trace, key=lambda r: r["objective"])
            print(f"[{len(trace)} evals, {time.time() - t0:.0f}s] best {best['objective']:.4f}", flush=True)
        return val

    simplex = [x0] + [np.clip(x0 + 0.2 * np.eye(len(x0))[i] * (1 if x0[i] < 0.6 else -1), 0, 1)
                      for i in range(len(x0))]
    minimize(f, x0, method="Nelder-Mead",
             options={"maxfev": maxfev, "initial_simplex": np.array(simplex), "xatol": 1e-3, "fatol": 1e-4})
    best = min(trace, key=lambda r: r["objective"])
    start = trace[0]
    synth = pool.grow(FIT_SEEDS, heights, best["habit"])
    pool.close()
    write("fit.json", {
        "fit_trees": [t.name for t in fit],
        "start": start,
        "best": best,
        "evaluations": len(trace),
        "describe": {"fit_real": describe(fit), "fit_synth": describe(synth)},
        "trace": trace,
    })


def cmd_test():
    lo, be = load_real()
    fit, test = split(be)
    with open(os.path.join(RESULTS, "fit.json")) as fh:
        habit = json.load(fh)["best"]["habit"]
    pool = Pool()
    rng = np.random.default_rng(2)
    synth_be = pool.grow(TEST_SEEDS, synth_heights(test, TEST_SEEDS, 1), habit)
    synth_lo = pool.grow(LOOBOS_SEEDS, synth_heights(lo, LOOBOS_SEEDS, 2), habit)
    hero_be = pool.grow(TEST_SEEDS, synth_heights(test, TEST_SEEDS, 1), None)
    pool.close()
    res = {
        "habit": habit,
        "held_out_belgium": [t.name for t in test],
        "stand_vs_held_out_belgium": compare(test, synth_be, ALL_TRAITS, rng),
        "stand_vs_loobos": compare(lo, synth_lo, LOOBOS_TRAITS, rng),
        "hero_vs_held_out_belgium": compare(test, hero_be, ALL_TRAITS, rng),
        "site_control_loobos_vs_belgium_fit": compare(lo, fit, LOOBOS_TRAITS, rng),
        "describe": {"held_out_belgium": describe(test), "stand_belgium": describe(synth_be),
                     "loobos": describe(lo), "stand_loobos": describe(synth_lo)},
    }
    fails = [k for k, v in res["stand_vs_held_out_belgium"].items() if v["reject"]]
    fails += [f"loobos:{k}" for k, v in res["stand_vs_loobos"].items() if v["reject"]]
    res["verdict"] = "fail" if fails else "pass"
    res["rejected"] = fails
    write("test.json", res)


def write(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    obj = {"min_branch_diam_m": MIN_BRANCH_DIAM_M, "fork_parent_min_d_m": FORK_PARENT_MIN_D, **obj}
    with open(os.path.join(RESULTS, name), "w") as fh:
        json.dump(obj, fh, indent=1)
    print(json.dumps({k: v for k, v in obj.items() if k != "trace"}, indent=1)[:6000])


if __name__ == "__main__":
    {"baseline": cmd_baseline, "fit": cmd_fit, "test": cmd_test}[sys.argv[1]]()
