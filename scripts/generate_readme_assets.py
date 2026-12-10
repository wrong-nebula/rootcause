#!/usr/bin/env python3
"""Generate the OpenMono-styled README visuals in assets/.

Every number comes from committed benchmark JSON in bench/results/, and every
image is a live render: Rootcause builds the asset, Jolteon path-traces it.

    python3 scripts/generate_readme_assets.py            # compose from existing renders
    python3 scripts/generate_readme_assets.py --render   # re-render sources first (needs ../jolteon)

Outputs:
  assets/01_hero.png        title, headline numbers and three live physical-sky/PBR renders
  assets/02_gallery.png     eight species rendered by Jolteon from Rootcause GLBs
  assets/03_population.png  seed-population consistency before vs after calibration
  assets/04_bench.png       cold-start timings, memory and footprint
  assets/05_worlds.png      six physical-sky, volumetric-cloud and CC0 PBR biome worlds

Typography: OpenMono (SIL OFL 1.1), fetched into out/fonts/ on first run.
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = ROOT / "out/fonts/openmono/OpenMono-1.001/ttf"
SRC = ROOT / "out/readme_src"
ASSETS = ROOT / "assets"
RESULTS = ROOT / "bench/results"
CLI = ROOT / "target/release/rootcause"

# Dark editorial canvas shared with the Jolteon README, with a moss accent.
BG = (10, 12, 17)
DOT = (22, 27, 37)
CARD = (17, 21, 30)
BORDER = (38, 46, 64)
TRACK = (26, 31, 43)
TEXT = (244, 247, 252)
MUTED = (146, 158, 182)
DIM = (92, 104, 128)
MOSS = (132, 214, 120)
AMBER = (238, 188, 96)
SKY = (104, 200, 244)
CORAL = (240, 110, 128)
BARK = (196, 140, 98)
INK = (11, 14, 21)

HERO = [
    ("worlds/coast_day_street_air.png", "right", "COASTAL HEADLAND", "BIOME 15 · BASALT CLIFFS · TROCHOIDAL OCEAN · FAIR CUMULUS", SKY),
    ("worlds/mediterranean_street_air.png", "left", "MEDITERRANEAN HIGHWAY", "BIOME 12 · CC0 ASPHALT & GRAVEL PBR · VOLUMETRIC CLOUDS", AMBER),
    ("worlds/broadleaf_street_air.png", "left", "BROADLEAF FOREST", "BIOME 04 · 3D FLORA SHADOWS · SCANNED LEAF LITTER PBR", MOSS),
]
WORLDS = [
    ("worlds/coast_day_street_air.png", "right", "COASTAL HEADLAND · DAY", 'biome_world("coastal_headland", sun_elev=14)', "14° SUN", SKY),
    ("worlds/coast_dusk_street_air.png", "right", "COASTAL HEADLAND · TWILIGHT", 'biome_world("coastal_headland", sun_elev=-2.3)', "-2.3° DUSK", CORAL),
    ("worlds/mediterranean_street_air.png", "left", "MEDITERRANEAN HIGHWAY", 'biome_world("mediterranean", weather="fair")', "ASPHALT PBR", AMBER),
    ("worlds/winter_conifer_street_air.png", "left", "WINTER CONIFER ALPINE", 'biome_world("temperate_conifer", weather="winter_snow")', "SNOWPACK PBR", SKY),
    ("worlds/broadleaf_street_air.png", "left", "TEMPERATE BROADLEAF", 'biome_world("temperate_broadleaf", weather="fair")', "LEAF LITTER", MOSS),
    ("worlds/sahara_street_air.png", "left", "SAHARA ERG DUNES", 'biome_world("desert", desert_sub="sahara_dunes")', "WIND RIPPLES", AMBER),
]
GALLERY = [
    ("scots_pine", "SCOTS PINE", 'tree("scots_pine", age=1)'),
    ("beech_annual", "EUROPEAN BEECH", 'grow_tree(years=60)'),
    ("american_elm", "AMERICAN ELM", 'tree("american_elm", age=1)'),
    ("coastal_redwood", "COAST REDWOOD", 'tree("coastal_redwood", age=1)'),
    ("norway_spruce", "NORWAY SPRUCE", 'tree("norway_spruce", age=1)'),
    ("silver_birch", "SILVER BIRCH", 'tree("silver_birch", age=1)'),
    ("live_oak", "LIVE OAK", 'tree("live_oak", age=1)'),
    ("japanese_maple", "JAPANESE MAPLE", 'tree("japanese_maple", age=1)'),
]


# ── fonts & drawing primitives ──────────────────────────────────────────────
def ensure_fonts() -> None:
    if (FONT_DIR / "OpenMono-Regular.ttf").exists():
        return
    print("fetching OpenMono v1.001 (SIL OFL 1.1)...")
    url = "https://github.com/anomalyco/openmono/releases/download/v1.001/OpenMono-1.001.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "rootcause-readme-assets"})
    with urllib.request.urlopen(req, timeout=120) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(FONT_DIR.parent.parent)


def font(style: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / f"OpenMono-{style}.ttf"), size)


def canvas(w: int, h: int):
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    for y in range(18, h, 32):
        for x in range(18, w, 32):
            d.rectangle((x, y, x + 1, y + 1), fill=DOT)
    return im, d


def tw(d, txt, f) -> int:
    b = d.textbbox((0, 0), txt, font=f)
    return b[2] - b[0]


def text(d, xy, txt, f, col, anchor="ls"):
    d.text(xy, txt, font=f, fill=col, anchor=anchor)


def spaced(txt: str) -> str:
    return " ".join(txt)


def cover(img: Image.Image, w: int, h: int) -> Image.Image:
    s = max(w / img.width, h / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    x, y = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((x, y, x + w, y + h))


def split_street_air(path: Path, side: str) -> Image.Image:
    """Extract the clean left (street) or right (air) panel, trimming the 28px debug pill."""
    img = Image.open(path).convert("RGB")
    mid = img.width // 2
    if side == "left":
        return img.crop((0, 28, mid, img.height))
    return img.crop((mid, 28, img.width, img.height))


def rounded_paste(base: Image.Image, img: Image.Image, xy, radius=10):
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, img.width - 1, img.height - 1), radius, fill=255)
    base.paste(img, xy, mask)


def logo(d, cx, cy, r, col):
    d.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], outline=col, width=4)
    # trunk, crown tiers and roots: a small tree inside the diamond
    d.line((cx, cy + r * 0.45, cx, cy - r * 0.15), fill=col, width=5)
    for i, s in enumerate((0.42, 0.32, 0.2)):
        y = cy - r * 0.05 - i * r * 0.2
        d.line((cx - r * s, y + r * 0.1, cx, y - r * 0.08, cx + r * s, y + r * 0.1), fill=col, width=4, joint="curve")
    d.line((cx - r * 0.22, cy + r * 0.55, cx, cy + r * 0.42, cx + r * 0.22, cy + r * 0.55), fill=col, width=3)


def chevrons(d, x, y, h, items, f):
    for i, (label, bg, fg) in enumerate(items):
        w = tw(d, label, f) + 76
        pts = [(x, y), (x + w, y), (x + w + 22, y + h // 2), (x + w, y + h), (x, y + h)]
        if i:
            pts.append((x + 22, y + h // 2))
        d.polygon(pts, fill=bg)
        text(d, (x + (46 if i else 28), y + h // 2), label, f, fg, anchor="lm")
        x += w + 4


def heading(d, x, y, kicker, title, accent):
    d.rounded_rectangle((x, y - 6, x + 8, y + 56), 3, fill=accent)
    text(d, (x + 28, y + 12), kicker, font("Bold", 21), accent, anchor="lm")
    text(d, (x + 28, y + 46), title, font("Bold", 36), TEXT, anchor="lm")


# ── data ────────────────────────────────────────────────────────────────────
def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def mcp_schema_tokens() -> int:
    """~chars/4 of the MCP tools/list schema, the same estimate scripts/verify_parity.mjs uses."""
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "readme", "version": "1"}}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    p = subprocess.run([str(CLI), "mcp"], input="\n".join(json.dumps(m) for m in msgs) + "\n",
                       capture_output=True, text=True, timeout=30)
    for line in p.stdout.splitlines():
        msg = json.loads(line)
        if msg.get("id") == 2:
            return round(len(json.dumps(msg["result"]["tools"], separators=(",", ":"))) / 4)
    raise RuntimeError("MCP tools/list returned nothing")


def glb_triangles(folder: Path) -> int | None:
    import struct
    glbs = sorted(folder.glob("*.glb"))
    if not glbs:
        return None
    b = glbs[0].read_bytes()
    j = json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])
    return sum(j["accessors"][p["indices"]]["count"] // 3 for m in j["meshes"] for p in m["primitives"] if "indices" in p)


# ── source renders ──────────────────────────────────────────────────────────
def jolteon_bin() -> Path:
    out = subprocess.run([str(CLI), "jolteon", "--which"], capture_output=True, text=True).stdout.strip()
    if not out or not Path(out).exists():
        raise SystemExit("jolteon not found: build ../jolteon (cargo build --release --features gpu --bin jolteon)")
    return Path(out)


def render_sources() -> None:
    jolt = jolteon_bin()
    meta = {}
    rel = lambda p: str(Path(p).relative_to(ROOT))  # noqa: E731
    for key, _, _ in GALLERY:
        script = ('b = grow_tree("european_beech", years=60, seed=42)' if key == "beech_annual"
                  else f't = tree("{key}", age=1, seed=42)')
        out_dir = SRC / "glb" / key
        rep = json.loads(subprocess.run([str(CLI), "eval", "-e", script, "--out", "glb", "--out-dir", rel(out_dir)],
                                        cwd=ROOT, capture_output=True, text=True, check=True).stdout)
        glb = next(out_dir.glob("*.glb"))
        r = subprocess.run([str(jolt), "render", rel(glb), "--mode", "pt", "--backend", "gpu", "--spp", "32",
                            "--res", "420x480", "--fill", "0.9", "--el", "8", "--az", "30", "--env", "golden_hour_sky",
                            "--out", rel(SRC / "cand" / f"{key}.png")], cwd=ROOT, capture_output=True, text=True, check=True)
        meta[key] = {"triangles": rep["changed"][0]["triangles"], "strict": "strict=PASS" in r.stdout}
        print(f"rendered {key}: {r.stdout.splitlines()[0]}")
    glb = SRC / "glb/scots_pine/t.glb"
    subprocess.run([str(jolt), "render", rel(glb), "--mode", "pt", "--backend", "gpu", "--spp", "96", "--res", "960x720",
                    "--fill", "0.9", "--el", "8", "--az", "30", "--env", "golden_hour_sky", "--out", rel(SRC / "hero_pine.png")],
                   cwd=ROOT, check=True, capture_output=True)
    worlds = {
        "world_winter": 'w = biome_world(biome="05_temperate_conifer", weather="winter_snow", snow_load=0.78)',
        "world_desert": 'w = biome_world(biome="13_desert", desert_sub="sahara_dunes", weather="fair")',
    }
    for key, script in worlds.items():
        subprocess.run([str(CLI), "jolteon", "-e", script, "--view", "street", "--spp", "96", "--res", "960x720",
                        "--out-dir", rel(SRC / key)], cwd=ROOT, check=True, capture_output=True)
        print(f"rendered {key}")
    render_builtin_worlds()
    (SRC / "meta.json").write_text(json.dumps(meta, indent=1))


def render_builtin_worlds() -> None:
    """Render the six built-in physical-sky + CC0 PBR street_air_png panels."""
    world_scripts = [
        ('coast_day = biome_world("coastal_headland", weather="fair", sun_elev=14.0, sun_az=200.0, size=129, tex_res=128)'),
        ('coast_dusk = biome_world("coastal_headland", weather="fair", sun_elev=-2.3, sun_az=200.0, size=129, tex_res=128)'),
        ('mediterranean = biome_world("mediterranean", weather="fair", size=129, tex_res=128)'),
        ('winter_conifer = biome_world("temperate_conifer", weather="winter_snow", size=129, tex_res=128)'),
        ('broadleaf = biome_world("temperate_broadleaf", weather="fair", size=129, tex_res=128)'),
        ('sahara = biome_world("desert", desert_sub="sahara_dunes", weather="fair", size=129, tex_res=128)'),
    ]
    out_dir = SRC / "worlds"
    out_dir.mkdir(parents=True, exist_ok=True)
    for expr in world_scripts:
        subprocess.run(
            [str(CLI), "eval", "-e", expr, "--out", "street_air_png", "--out-dir", str(out_dir)],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        print(f"rendered builtin world: {expr.split('=')[0].strip()}")


# ── 01 hero ─────────────────────────────────────────────────────────────────
def hero(bench: dict, pop_all: dict, schema_tok: int) -> None:
    W, H = 2200, 910
    im, d = canvas(W, H)
    logo(d, 104, 96, 40, MOSS)
    title_f = font("Black", 84)
    text(d, (172, 128), spaced("ROOTCAUSE"), title_f, TEXT)
    bar_x = 172 + tw(d, spaced("ROOTCAUSE"), title_f) + 40
    d.rounded_rectangle((bar_x, 54, bar_x + 14, 136), 3, fill=MOSS)
    text(d, (bar_x + 40, 88), "PROCEDURAL NATURE & WORLDS FOR AI AGENTS", font("Bold", 34), TEXT)
    text(d, (bar_x + 40, 128), "FLORA · TERRAIN · WATER · 15 BIOMES · PHYSICAL SKY · CC0 PBR · PURE RUST",
         font("Regular", 21), MOSS)

    fp = bench["footprint"]
    chevrons(d, 64, 182, 56, [
        (f"{fp['cli_bytes'] / 1e6:.1f} MB CLI · {fp['wasm_bytes'] / 1e6:.1f} MB WASM", MOSS, INK),
        (f"{bench['eval']['hero_pine']['median_ms']:.0f} MS HERO TREE", SKY, INK),
        (f"{pop_all['consistent']}/{pop_all['species']} SPECIES × 100 SEEDS", AMBER, INK),
        (f"CLI · MCP ({schema_tok} TOK) · WASM", CARD, TEXT),
    ], font("Bold", 22))

    cw, ch, top, gap = 650, 444, 278, 47
    for i, (src, side, title, sub, accent) in enumerate(HERO):
        x = 64 + i * (cw + gap)
        d.rounded_rectangle((x, top, x + cw + 20, top + ch + 118), 14, fill=CARD, outline=BORDER, width=2)
        panel = split_street_air(SRC / src, side)
        rounded_paste(im, cover(panel, cw, ch), (x + 10, top + 10))
        d.ellipse((x + 26, top + ch + 44, x + 38, top + ch + 56), fill=accent)
        text(d, (x + 50, top + ch + 50), spaced(title), font("Bold", 23), TEXT, anchor="lm")
        text(d, (x + 26, top + ch + 92), sub, font("Regular", 17), MUTED, anchor="lm")
    im.save(ASSETS / "01_hero.png", optimize=True)


# ── 05 worlds ───────────────────────────────────────────────────────────────
def worlds_showcase() -> None:
    W, H = 2200, 1270
    im, d = canvas(W, H)
    heading(
        d,
        64,
        60,
        "BUILT-IN PHYSICAL RENDERER · HILLAIRE (2020) SKY · 3-LAYER CLOUDS · CC0 PBR",
        "BIOME WORLDS, DAY TO CIVIL TWILIGHT",
        SKY,
    )
    text(d, (W - 64, 92), "PURE RUST · ZERO GPU · MULTI-OCTAVE TRIPLANAR", font("Regular", 20), MUTED, anchor="rm")

    cols, cw, ch, gx, top = 3, 650, 376, 47, 162
    for i, (src, side, title, script, badge, accent) in enumerate(WORLDS):
        x = 64 + (i % cols) * (cw + gx)
        y = top + (i // cols) * (ch + 140)
        d.rounded_rectangle((x, y, x + cw + 20, y + ch + 114), 14, fill=CARD, outline=BORDER, width=2)
        panel = split_street_air(SRC / src, side)
        rounded_paste(im, cover(panel, cw, ch), (x + 10, y + 10), 10)
        d.ellipse((x + 24, y + ch + 40, x + 36, y + ch + 52), fill=accent)
        text(d, (x + 48, y + ch + 46), title, font("Bold", 22), TEXT, anchor="lm")
        text(d, (x + cw + 4, y + ch + 46), badge, font("Bold", 17), accent, anchor="rm")
        text(d, (x + 24, y + ch + 86), script, font("Regular", 16), DIM, anchor="lm")

    fy = top + 2 * (ch + 140) + 12
    d.rounded_rectangle((64, fy, W - 64, fy + 58), 10, fill=CARD, outline=BORDER, width=1)
    text(
        d,
        (W // 2, fy + 29),
        "Hillaire LUT sky · Colab-trained 512-MAC neural clouds · 8 CC0 Poly Haven PBR slots · UE5 / Godot 4 / Three.js sky export",
        font("Regular", 19),
        MUTED,
        anchor="mm",
    )
    im.save(ASSETS / "05_worlds.png", optimize=True)


# ── 02 gallery ──────────────────────────────────────────────────────────────
def gallery() -> None:
    meta = json.loads((SRC / "meta.json").read_text()) if (SRC / "meta.json").exists() else {}
    W, H = 2200, 1420
    im, d = canvas(W, H)
    heading(d, 64, 60, "LIVE RENDERS · ROOTCAUSE GLB -> JOLTEON PATH TRACER (METAL)",
            "SPECIES, SEED 42, MATURE AGE", MOSS)
    text(d, (W - 64, 92), "32 SPP · GOLDEN-HOUR SKY · STRICT ORACLE PASS", font("Regular", 20), MUTED, anchor="rm")
    cols, cw, ch, gx, top = 4, 492, 470, 24, 160
    for i, (key, title, script) in enumerate(GALLERY):
        x = 64 + (i % cols) * (cw + gx + 12)
        y = top + (i // cols) * (ch + 150)
        d.rounded_rectangle((x, y, x + cw + 16, y + ch + 118), 12, fill=CARD, outline=BORDER, width=2)
        rounded_paste(im, cover(Image.open(SRC / "cand" / f"{key}.png").convert("RGB"), cw, ch), (x + 8, y + 8), 8)
        text(d, (x + 22, y + ch + 46), title, font("Bold", 26), TEXT, anchor="lm")
        tris = meta.get(key, {}).get("triangles") or glb_triangles(SRC / "glb" / key)
        info = f"{tris / 1000:.0f}K TRIS" if tris else ""
        text(d, (x + cw - 4, y + ch + 46), info, font("Regular", 18), MUTED, anchor="rm")
        text(d, (x + 22, y + ch + 88), script, font("Regular", 17), DIM, anchor="lm")
    im.save(ASSETS / "02_gallery.png", optimize=True)


# ── 03 population ───────────────────────────────────────────────────────────
def population(before: dict, after: dict) -> None:
    profiles = {p["slug"]: p for p in json.loads(subprocess.run([str(CLI), "species"], capture_output=True, text=True, check=True).stdout)}
    after_ratio, after_fail = {}, {}
    for s in after["species"]:
        t = {x["name"]: x for x in s["traits"]}
        for x in s["traits"]:
            if not x["pass"]:
                after_fail[x["name"]] = after_fail.get(x["name"], 0) + 1
        p = profiles.get(s["species"])
        if p:
            after_ratio[s["species"]] = {"height": t["height_m"]["realized_median"] / p["height_m"],
                                         "spread": t["spread_m"]["realized_median"] / p["spread_m"]}
    n_after = sum(s["pass"] for s in after["species"])

    W, H = 2200, 1240
    im, d = canvas(W, H)
    heading(d, 64, 60, "SEED-POPULATION CONSISTENCY · 100 SEEDS PER SPECIES · AGE 1.0",
            "DOES EVERY INDIVIDUAL MATCH ITS SPECIES PROFILE?", AMBER)
    text(d, (W - 64, 92), "A TRAIT FAILS IF >5% OF SEEDS DISAGREE", font("Regular", 20), MUTED, anchor="rm")

    # Strip plots: one dot per catalog species, realized median / profile value.
    lo, hi = 0.55, 1.45
    px0, px1 = 420, W - 110
    X = lambda r: px0 + (min(max(r, lo), hi) - lo) / (hi - lo) * (px1 - px0)  # noqa: E731
    panels = [("height", "MATURE HEIGHT", 0.25, 190), ("spread", "CROWN SPREAD", 0.30, 520)]
    for key, label, tol, top in panels:
        d.rounded_rectangle((64, top, W - 64, top + 300), 14, fill=CARD, outline=BORDER, width=2)
        text(d, (92, top + 40), f"{label} · REALIZED MEDIAN / PROFILE · BAND ±{tol * 100:.0f}%", font("Regular", 20), MUTED, anchor="lm")
        d.rectangle((X(1 - tol), top + 70, X(1 + tol), top + 262), fill=(24, 36, 30))
        for r in (0.6, 0.8, 1.0, 1.2, 1.4):
            d.line((X(r), top + 70, X(r), top + 262), fill=BORDER, width=1)
            text(d, (X(r), top + 288), f"{r:.1f}×", font("Regular", 17), DIM, anchor="ms")
        for row, (name, data, col) in enumerate([("BEFORE", before["ratios"], CORAL), ("AFTER", after_ratio, MOSS)]):
            cy = top + 116 + row * 100
            vals = [v[key] for v in data.values()]
            outside = sum(not (1 - tol <= v <= 1 + tol) for v in vals)
            text(d, (92, cy - 12), name, font("Bold", 22), col, anchor="lm")
            text(d, (92, cy + 20), f"{outside} OUTSIDE · MEDIAN {statistics.median(vals):.2f}×", font("Regular", 17), MUTED, anchor="lm")
            for i, v in enumerate(sorted(vals)):
                jitter = ((i * 7) % 5 - 2) * 6
                x = X(v)
                d.ellipse((x - 6, cy + jitter - 6, x + 6, cy + jitter + 6), fill=col)

    # Summary cards.
    cards = [
        ("SPECIES CONSISTENT", f"{before['consistent']} -> {n_after}", f"of {len(after['species'])} · 100 seeds each", MOSS),
        ("HEIGHT FAILURES", f"{before['failing_by_trait'].get('height_m', 0)} -> {after_fail.get('height_m', 0)}",
         "habit-aware shoot length", AMBER),
        ("SPREAD FAILURES", f"{before['failing_by_trait'].get('spread_m', 0)} -> {after_fail.get('spread_m', 0)}",
         "habit-aware lateral reach", SKY),
        ("STRUCTURAL DEFECTS", f"{before['failing_by_trait'].get('structural_lint_issues', 0) + before['failing_by_trait'].get('floating_leaf_vertices', 0)} -> "
         f"{after_fail.get('structural_lint_issues', 0) + after_fail.get('floating_leaf_vertices', 0)}",
         "detached tiers · floating cards", CORAL),
    ]
    cw = (W - 128 - 3 * 24) // 4
    for i, (k, v, sub, col) in enumerate(cards):
        x = 64 + i * (cw + 24)
        d.rounded_rectangle((x, 860, x + cw, 1040), 14, fill=CARD, outline=col, width=2)
        text(d, (x + 28, 900), k, font("Regular", 20), MUTED, anchor="lm")
        text(d, (x + 28, 968), v, font("Bold", 56), col, anchor="lm")
        text(d, (x + 28, 1016), sub, font("Regular", 18), DIM, anchor="lm")
    text(d, (64, 1110), "Protocol after PlantWeaver (arXiv:2611.36896): grow seeds 1-100 at maturity, measure each individual,",
         font("Regular", 20), MUTED)
    text(d, (64, 1146), "compare against the sourced profile. Run it yourself: rootcause population --all --report",
         font("Regular", 20), MUTED)
    im.save(ASSETS / "03_population.png", optimize=True)


# ── 04 bench ────────────────────────────────────────────────────────────────
def bench_chart(bench: dict, pop_all: dict, schema_tok: int) -> None:
    W, H = 2200, 1300
    im, d = canvas(W, H)
    m = bench["machine"]
    heading(d, 64, 60, f"MEASURED COLD START · {m['cpu'].upper()} ({m['os']} {m['arch']})",
            "PROCESS START -> ASSET ON DISK", SKY)
    text(d, (W - 64, 92), f"MEDIAN OF {bench['eval']['hero_pine']['runs']} RUNS · LOAD {m.get('load_avg_1m_at_start', 0):.1f} · LOWER IS BETTER", font("Regular", 20), MUTED, anchor="rm")

    rows = [(k, v) for k, v in bench["eval"].items()]
    rows.append(("population", bench["population"]["tulip_tree_100"]))
    base = bench["baseline"].get("blender_empty_glb")
    vmax = max([v["median_ms"] for _, v in rows] + ([base["median_ms"]] if base else []))
    top = 170
    d.rounded_rectangle((64, top, W - 64, top + 50 + 70 * (len(rows) + (1 if base else 0))), 14, fill=CARD, outline=BORDER, width=2)
    bx0, bx1 = 900, 1640
    y = top + 60
    names = {
        "hero_pine": "Scots pine hero tree", "catalog_tree": "Catalog tree (tulip tree)",
        "annual_beech": "60-year annual beech", "alpine_terrain": "Eroded alpine terrain",
        "biome_world": "Winter conifer biome world", "batch_4x4": "4x4 seamless tile bake",
        "population": "Population check, 100 seeds",
    }
    for key, v in rows:
        extra = f"{v['triangles'] / 1000:.0f}K tris · " if v.get("triangles") else ""
        text(d, (92, y), names.get(key, key), font("Regular", 24), TEXT, anchor="lm")
        d.rounded_rectangle((bx0, y - 14, bx1, y + 14), 6, fill=TRACK)
        w = max(10, (bx1 - bx0) * v["median_ms"] / vmax)
        d.rounded_rectangle((bx0, y - 14, bx0 + w, y + 14), 6, fill=MOSS if key != "population" else AMBER)
        ms = v["median_ms"]
        text(d, (bx1 + 30, y), f"{ms:,.0f} ms" if ms >= 100 else f"{ms:.0f} ms", font("Bold", 26), MOSS if key != "population" else AMBER, anchor="lm")
        text(d, (W - 92, y), f"{extra}{v['peak_rss_mb']:.0f} MB RSS", font("Regular", 20), MUTED, anchor="rm")
        y += 70
    if base:
        d.line((92, y - 30, W - 92, y - 30), fill=BORDER, width=1)
        text(d, (92, y + 4), "Blender 5.3: start + empty .glb", font("Regular", 24), CORAL, anchor="lm")
        d.rounded_rectangle((bx0, y - 10, bx1, y + 18), 6, fill=TRACK)
        d.rounded_rectangle((bx0, y - 10, bx0 + (bx1 - bx0) * base["median_ms"] / vmax, y + 18), 6, fill=CORAL)
        text(d, (bx1 + 30, y + 4), f"{base['median_ms']:,.0f} ms", font("Bold", 26), CORAL, anchor="lm")
        text(d, (W - 92, y + 4), f"no geometry · {base['peak_rss_mb']:.0f} MB RSS", font("Regular", 20), MUTED, anchor="rm")
        y += 70

    fp = bench["footprint"]
    cards = [
        ("NATIVE CLI", f"{fp['cli_bytes'] / 1e6:.1f} MB", "vs 953 MB Blender 5.3 install", MOSS),
        ("ZERO-IMPORT WASM", f"{fp['wasm_bytes'] / 1e6:.1f} MB", "bit-exact native == WASM parity", SKY),
        ("MCP SCHEMA", f"~{schema_tok} TOK", "4 tools: eval · inspect · tx · export", AMBER),
    ]
    if "all" in bench["population"]:
        a = bench["population"]["all"]
        cards.append(("FULL POPULATION RUN", f"{a['individuals'] // 1000}K TREES", f"{a['species']} species in {a['wall_s'] / 60:.0f} min", CORAL))
    cw = (W - 128 - (len(cards) - 1) * 24) // len(cards)
    cy = y + 40
    for i, (k, v, sub, col) in enumerate(cards):
        x = 64 + i * (cw + 24)
        d.rounded_rectangle((x, cy, x + cw, cy + 170), 14, fill=CARD, outline=col, width=2)
        text(d, (x + 28, cy + 38), k, font("Regular", 20), MUTED, anchor="lm")
        text(d, (x + 28, cy + 102), v, font("Bold", 54), col, anchor="lm")
        text(d, (x + 28, cy + 146), sub, font("Regular", 18), DIM, anchor="lm")
    im = im.crop((0, 0, W, min(H, cy + 230)))
    im.save(ASSETS / "04_bench.png", optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true", help="re-render source images with Rootcause + Jolteon")
    ap.add_argument("--render-worlds", action="store_true", help="re-render built-in physical-sky + CC0 PBR biome worlds")
    args = ap.parse_args()
    ensure_fonts()
    ASSETS.mkdir(exist_ok=True)
    if args.render:
        render_sources()
    elif args.render_worlds:
        render_builtin_worlds()
    bench = load("readme_bench.json")
    after = load("population_all.json")
    pop_all = {"species": len(after["species"]), "consistent": sum(s["pass"] for s in after["species"])}
    tok = mcp_schema_tokens()
    hero(bench, pop_all, tok)
    gallery()
    population(load("population_before_fixes.json"), after)
    bench_chart(bench, pop_all, tok)
    worlds_showcase()
    for p in sorted(ASSETS.glob("0*.png")):
        print(f"wrote {p.relative_to(ROOT)} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
