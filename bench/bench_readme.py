#!/usr/bin/env python3
"""Measure the numbers quoted in README.md and write bench/results/readme_bench.json.

Every case is a cold CLI invocation (process start -> asset on disk), repeated
`--runs` times; the JSON keeps the median wall time and the peak RSS reported
by `/usr/bin/time` (macOS `-l`, Linux `-v`). Paths in the JSON are relative to
the repository so results carry no machine-specific locations.

    cargo build --release -p rootcause-cli && ./scripts/build_wasm.sh
    python3 bench/bench_readme.py            # ~2 minutes
    python3 bench/bench_readme.py --population-all   # adds the 126-species x 100-seed run (~45 min)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "target/release/rootcause"
WASM = ROOT / "pkg/rootcause_wasm.wasm"
OUT = ROOT / "out/bench"
RESULTS = ROOT / "bench/results"
BLENDER_CANDIDATES = [
    "/Applications/Blender.app/Contents/MacOS/Blender",
    shutil.which("blender") or "",
]

# (key, label, rootcause-pipe script)
EVAL_CASES = [
    ("hero_pine", "Scots pine hero tree (13.5 m, rig + wind-ready)",
     'pine = tree("scots_pine", height=13.5, age=0.85)'),
    ("catalog_tree", "Catalog tree, mature tulip tree (59K tris)",
     't = tree("tulip_tree", age=1, seed=42)'),
    ("annual_beech", "60-year annual growth simulation (European beech)",
     'b = grow_tree("european_beech", years=60, seed=42)'),
    ("alpine_terrain", "Uplift + stream-power erosion + geomorphometry (80x80)",
     'alpine = uplift_ridge(size=80, cell_m=8.0, peak_m=260.0) | erode_analytical(time_myr=0.9, stages=16) | geomorph()'),
    ("biome_world", "Composed winter conifer biome world (10,000 instances)",
     'w = biome_world(biome="05_temperate_conifer", weather="winter_snow", snow_load=0.78)'),
]


def timed(cmd: list[str], cwd: Path) -> tuple[float, int | None, str]:
    """Run `cmd` under /usr/bin/time; return (wall ms, peak RSS bytes, stdout)."""
    flag = "-l" if sys.platform == "darwin" else "-v"
    t0 = time.perf_counter()
    p = subprocess.run(["/usr/bin/time", flag, *cmd], cwd=cwd, capture_output=True, text=True)
    wall = (time.perf_counter() - t0) * 1000
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({p.returncode}): {p.stderr[-400:]}")
    rss = None
    m = re.search(r"(\d+)\s+maximum resident set size", p.stderr)  # macOS: bytes
    if m:
        rss = int(m.group(1))
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", p.stderr)  # Linux: KiB
    if m:
        rss = int(m.group(1)) * 1024
    return wall, rss, p.stdout


def measure(cmd: list[str], runs: int, cwd: Path = ROOT) -> dict:
    walls, rss = [], []
    for _ in range(runs):
        w, r, _ = timed(cmd, cwd)
        walls.append(w)
        if r:
            rss.append(r)
    return {
        "median_ms": round(statistics.median(walls), 1),
        "min_ms": round(min(walls), 1),
        "peak_rss_mb": round(max(rss) / 2**20, 1) if rss else None,
        "runs": runs,
    }


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def machine() -> dict:
    cpu = sh(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
    os_name = f"macOS {sh(['sw_vers', '-productVersion'])}" if sys.platform == "darwin" else platform.platform()
    return {"cpu": cpu, "os": os_name, "arch": platform.machine(), "rustc": sh(["rustc", "--version"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--population-all", action="store_true")
    ap.add_argument("--force", action="store_true", help="measure even on a busy machine")
    args = ap.parse_args()
    load1 = os.getloadavg()[0]
    if load1 > (os.cpu_count() or 1) and not args.force:
        sys.exit(f"1-min load average {load1:.1f} > {os.cpu_count()} cores: timings would be skewed (use --force)")
    if not CLI.exists():
        sys.exit("build first: cargo build --release -p rootcause-cli")
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    res: dict = {"machine": {**machine(), "load_avg_1m_at_start": round(load1, 2)}, "footprint": {}, "eval": {}, "population": {}, "baseline": {}}
    res["footprint"] = {
        "cli_bytes": CLI.stat().st_size,
        "wasm_bytes": WASM.stat().st_size,
    }

    for key, label, script in EVAL_CASES:
        out_dir = OUT / key
        cmd = [str(CLI.relative_to(ROOT)), "eval", "-e", script, "--out", "glb", "--out-dir", str(out_dir.relative_to(ROOT))]
        r = measure(cmd, args.runs)
        _, _, stdout = timed(cmd, ROOT)
        report = json.loads(stdout[stdout.index("{"):])
        asset = report["changed"][0] if report.get("changed") else {}
        glb = next(out_dir.glob("*.glb"))
        r.update(label=label, script=script, triangles=asset.get("triangles"), glb_bytes=glb.stat().st_size)
        res["eval"][key] = r
        print(f"{key:16} {r['median_ms']:>9.1f} ms  {r['peak_rss_mb']} MB  {r['triangles']} tris", flush=True)

    tiles = OUT / "batch_4x4"
    r = measure([str(CLI.relative_to(ROOT)), "batch", "--tiles", "4x4", "--size", "65", "--cell-m", "5.0",
                 "--out-dir", str(tiles.relative_to(ROOT))], args.runs)
    r["label"] = "Seamless 4x4 world-tile bake with seam audit (all cores)"
    res["eval"]["batch_4x4"] = r
    print(f"{'batch_4x4':16} {r['median_ms']:>9.1f} ms  {r['peak_rss_mb']} MB", flush=True)

    r = measure([str(CLI.relative_to(ROOT)), "population", "tulip_tree", "--seeds", "100"], max(1, args.runs // 2))
    r["label"] = "Population check: 100 tulip-tree seeds at maturity (all cores)"
    res["population"]["tulip_tree_100"] = r
    print(f"{'population':16} {r['median_ms']:>9.1f} ms  {r['peak_rss_mb']} MB", flush=True)

    if args.population_all:
        t0 = time.perf_counter()
        p = subprocess.run([str(CLI), "population", "--all", "--seeds", "100", "--report"],
                           cwd=ROOT, capture_output=True, text=True)
        full = json.loads(p.stdout)
        (RESULTS / "population_all.json").write_text(json.dumps(full, indent=1) + "\n")
        species = full["species"]
        res["population"]["all"] = {
            "species": len(species),
            "consistent": sum(s["pass"] for s in species),
            "individuals": sum(s["individuals"] for s in species),
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        print(f"population --all: {res['population']['all']}", flush=True)

    blender = next((b for b in BLENDER_CANDIDATES if b and Path(b).exists()), None)
    if blender:
        glb = OUT / "blender_empty.glb"
        cmd = [blender, "-b", "--factory-startup", "--python-expr",
               f"import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.export_scene.gltf(filepath={str(glb)!r})"]
        r = measure(cmd, args.runs)
        version = sh([blender, "--version"]).splitlines()[0]
        r["label"] = f"{version}: headless start, empty scene -> .glb (floor for any bpy pipeline)"
        res["baseline"]["blender_empty_glb"] = r
        print(f"{'blender_empty':16} {r['median_ms']:>9.1f} ms  {r['peak_rss_mb']} MB", flush=True)

    path = RESULTS / "readme_bench.json"
    if path.exists() and "all" not in res["population"]:
        old = json.loads(path.read_text())
        if "all" in old.get("population", {}):
            res["population"]["all"] = old["population"]["all"]
    path.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
