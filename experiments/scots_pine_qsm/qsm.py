"""Cylinder tables and branch traits shared by real TreeQSM models and Rootcause skeletons.

Both sources end up in one `Cyl` table (TreeQSM layout: radius, length, start, axis,
parent, extension, branch order) so every trait is measured by the same code.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np

# Branches thinner than this at their base are dropped from both sides. TreeQSM radii
# below ~1 cm are unreliable at 10-15 mm point spacing, and Rootcause's needle twigs
# (r = 0.8-1.2 cm) would otherwise dominate the synthetic sample.
MIN_BRANCH_DIAM_M = 0.02
# Engine segments are resampled to cylinders about this long, similar to TreeQSM output.
CYL_LEN_M = 0.25


@dataclass
class Cyl:
    name: str
    source: str
    radius: np.ndarray  # (n,)
    length: np.ndarray  # (n,)
    start: np.ndarray  # (n, 3)
    axis: np.ndarray  # (n, 3) unit
    parent: np.ndarray  # (n,) 0-based, -1 = none
    extension: np.ndarray  # (n,) 0-based, -1 = none
    order: np.ndarray  # (n,) branch order, 0 = trunk


def _from_qsm_arrays(name, source, rad, ln, sta, axe, par, ext, order):
    par = np.asarray(par, dtype=int) - 1
    ext = np.asarray(ext, dtype=int) - 1
    axe = np.asarray(axe, dtype=float)
    axe = axe / np.maximum(np.linalg.norm(axe, axis=1, keepdims=True), 1e-12)
    return Cyl(name, source, np.asarray(rad, float), np.asarray(ln, float),
               np.asarray(sta, float), axe, par, ext, np.asarray(order, dtype=int))


def load_loobos(directory: str) -> list[Cyl]:
    """TreeQSM 2.x text export: rad len sta(3) axe(3) par ext branch order pib added unmod."""
    out = []
    for path in sorted(glob.glob(os.path.join(directory, "cyl_data_TREE*_noreg.txt"))):
        a = np.loadtxt(path)
        name = os.path.basename(path)[len("cyl_data_"):-len("_noreg.txt")]
        out.append(_from_qsm_arrays(f"loobos/{name}", "loobos", a[:, 0], a[:, 1], a[:, 2:5],
                                    a[:, 5:8], a[:, 8], a[:, 9], a[:, 11]))
    return out


def load_belgium(directory: str) -> list[Cyl]:
    """TreeQSM 2.3 `.mat` (optimal QSM per tree, Demol et al. 2021)."""
    import scipy.io as sio

    out = []
    for path in sorted(glob.glob(os.path.join(directory, "PSYL*.mat"))):
        q = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["qsm"]
        c = q.cylinder
        name = os.path.basename(path)[:-4]
        out.append(_from_qsm_arrays(f"belgium/{name}", "belgium", c.radius, c.length, c.start,
                                    c.axis, c.parent, c.extension, c.BranchOrder))
    return out


def from_segments(name: str, segments: list[dict]) -> Cyl:
    """Turn a Rootcause skeleton (`inspect ... branches`) into a TreeQSM-like cylinder table.

    Root buttresses are removed. A child continues its parent's axis (extension) when it has
    the same engine order and is the straightest such child; every other child starts a new
    branch one order higher, which is how TreeQSM assigns order.
    """
    segs = {s["id"]: s for s in segments}
    kids: dict[int, list[int]] = {i: [] for i in segs}
    for s in segments:
        if s["parent"] is not None and s["parent"] in segs:
            kids[s["parent"]].append(s["id"])

    def vec(s):
        return np.subtract(s["end"], s["start"])

    # Root buttresses: children of the trunk base that point down and stay near the ground.
    drop: set[int] = set()
    for s in segments:
        p = s["parent"]
        if p is not None and segs[p]["order"] == 0 and segs[p]["parent"] is None:
            if s["end"][2] < s["start"][2] - 0.05 and s["start"][2] < 1.0:
                stack = [s["id"]]
                while stack:
                    u = stack.pop()
                    drop.add(u)
                    stack.extend(kids[u])

    roots = [s["id"] for s in segments if s["parent"] is None]
    ext_child: dict[int, int | None] = {}
    for sid in segs:
        if sid in drop:
            continue
        cand = [k for k in kids[sid] if k not in drop and segs[k]["order"] == segs[sid]["order"]]
        if cand:
            v = vec(segs[sid])
            v = v / max(np.linalg.norm(v), 1e-12)
            ext_child[sid] = max(cand, key=lambda k: float(np.dot(v, vec(segs[k]) / max(np.linalg.norm(vec(segs[k])), 1e-12))))
        else:
            ext_child[sid] = None

    rad, ln, sta, axe, par, ext, order = [], [], [], [], [], [], []
    first_cyl: dict[int, int] = {}
    last_cyl: dict[int, int] = {}
    qsm_order: dict[int, int] = {}

    # Depth-first so each parent's cylinders exist before its children.
    stack = [(r, -1, 0, True) for r in roots]
    while stack:
        sid, parent_cyl, o, is_ext = stack.pop()
        s = segs[sid]
        qsm_order[sid] = o
        v = vec(s)
        L = float(np.linalg.norm(v))
        if L < 1e-6:
            continue
        u = v / L
        n = max(1, int(np.ceil(L / CYL_LEN_M)))
        prev = parent_cyl
        for k in range(n):
            t0, t1 = k / n, (k + 1) / n
            tm = 0.5 * (t0 + t1)
            idx = len(rad)
            rad.append(s["r_base"] + (s["r_tip"] - s["r_base"]) * tm)
            ln.append(L / n)
            sta.append(np.asarray(s["start"], float) + v * t0)
            axe.append(u)
            par.append(prev)
            ext.append(-1)
            order.append(o)
            if k == 0:
                first_cyl[sid] = idx
                if prev >= 0 and is_ext:
                    ext[prev] = idx
            else:
                ext[idx - 1] = idx
            prev = idx
        last_cyl[sid] = prev
        for k in kids[sid]:
            if k in drop:
                continue
            e = ext_child.get(sid) == k
            stack.append((k, prev, o if e else o + 1, e))

    return Cyl(name, "rootcause", np.array(rad), np.array(ln), np.array(sta), np.array(axe),
               np.array(par, dtype=int), np.array(ext, dtype=int), np.array(order, dtype=int))


# ---------------------------------------------------------------- traits

@dataclass
class TreeTraits:
    name: str
    source: str
    height: float
    dbh: float
    # one row per first-order branch with base diameter >= MIN_BRANCH_DIAM_M
    rel_diam: np.ndarray  # branch base diameter / DBH
    rel_len: np.ndarray  # branch axis length / tree height
    rel_height: np.ndarray  # insertion height above stem base / tree height
    angle_deg: np.ndarray  # angle between branch base and its parent cylinder
    # one row per fork whose parent cylinder has diameter >= MIN_BRANCH_DIAM_M
    area_ratio: np.ndarray  # sum(r_child^2) / r_parent^2 (Leonardo: 1)
    fork_parent_r: np.ndarray
    fork_child_r: list  # list of arrays, for pooled exponent fits


def tree_traits(c: Cyl) -> TreeTraits:
    n = len(c.radius)
    ends = c.start + c.axis * c.length[:, None]
    z0 = float(c.start[c.order == 0, 2].min()) if np.any(c.order == 0) else float(c.start[:, 2].min())
    height = float(max(ends[:, 2].max(), c.start[:, 2].max()) - z0)

    trunk = np.where(c.order == 0)[0]
    zs, ze = c.start[trunk, 2] - z0, ends[trunk, 2] - z0
    at_bh = trunk[(zs <= 1.3) & (ze >= 1.3)]
    if len(at_bh) == 0:
        at_bh = trunk[np.argsort(np.abs(0.5 * (zs + ze) - 1.3))[:1]]
    dbh = 2.0 * float(c.radius[at_bh].mean())

    children: list[list[int]] = [[] for _ in range(n)]
    for i, p in enumerate(c.parent):
        if 0 <= p < n:
            children[p].append(i)

    # First cylinder of each branch: its parent is not continued by it.
    is_branch_start = np.array([
        c.parent[i] >= 0 and c.extension[c.parent[i]] != i and c.order[i] > c.order[c.parent[i]]
        for i in range(n)
    ])

    def axis_length(i):
        L = 0.0
        while i >= 0:
            L += c.length[i]
            i = c.extension[i]
        return L

    rd, rl, rh, ang = [], [], [], []
    for i in np.where(is_branch_start & (c.order == 1))[0]:
        d = 2.0 * c.radius[i]
        if d < MIN_BRANCH_DIAM_M:
            continue
        p = c.parent[i]
        rd.append(d / dbh)
        rl.append(axis_length(i) / height)
        rh.append((c.start[i, 2] - z0) / height)
        cosv = float(np.clip(np.dot(c.axis[i], c.axis[p]), -1, 1))
        ang.append(np.degrees(np.arccos(cosv)))

    ar, fpr, fcr = [], [], []
    for p in range(n):
        kids = children[p]
        if len(kids) < 2 or c.extension[p] not in kids:
            continue
        if 2.0 * c.radius[p] < MIN_BRANCH_DIAM_M:
            continue
        rk = c.radius[kids]
        ar.append(float(np.sum(rk ** 2) / c.radius[p] ** 2))
        fpr.append(float(c.radius[p]))
        fcr.append(np.asarray(rk, float))

    return TreeTraits(c.name, c.source, height, dbh, np.array(rd), np.array(rl), np.array(rh),
                      np.array(ang), np.array(ar), np.array(fpr), fcr)


def leonardo_exponent(trees: list[TreeTraits]) -> float:
    """Pooled Δ minimising sum over forks of (log r_p - log (sum r_c^Δ)^(1/Δ))^2."""
    from scipy.optimize import minimize_scalar

    pr = np.concatenate([t.fork_parent_r for t in trees]) if trees else np.array([])
    cr = [c for t in trees for c in t.fork_child_r]
    if len(cr) < 5:
        return float("nan")

    def loss(delta):
        pred = np.array([np.sum(c ** delta) ** (1.0 / delta) for c in cr])
        return float(np.mean((np.log(pr) - np.log(pred)) ** 2))

    return float(minimize_scalar(loss, bounds=(0.8, 6.0), method="bounded").x)
