#!/usr/bin/env python3
"""
Download CC0 1.0 Public Domain photogrammetry PBR texture sets from Poly Haven
into `assets/pbr/<slot>/` as compact, seamless PNG maps (`albedo.png`, `nor_gl.png`,
`arm.png`, `disp.png`) readable directly by Rootcause's pure-Rust zero-dep PNG decoder.

Usage:
    python3 scripts/fetch_cc0_pbr.py --res 512
    python3 scripts/fetch_cc0_pbr.py --res 1024 --out assets/pbr
"""

import argparse
import io
import json
import os
import urllib.request
from PIL import Image

USER_AGENT = "Rootcause/0.1 (CC0 PBR asset fetcher)"

SLOT_MAP = {
    "coastal_dry_grass": "withered_grass",
    "basalt_cliff": "seaside_rock",
    "meadow_grass": "leafy_grass",
    "forest_floor": "forest_floor",
    "alpine_granite": "cliff_side",
    "desert_sand": "aerial_sand",
    "snow_pack": "snow_02",
    "asphalt_road": "asphalt_04",
}

CHANNEL_CANDIDATES = {
    "albedo": ["Diffuse", "diff", "col"],
    "nor_gl": ["nor_gl", "Normal"],
    "arm": ["arm"],
    "disp": ["Displacement", "disp"],
}


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def pick_url(files_json: dict, channel_keys: list[str], preferred_res: str) -> str | None:
    for ck in channel_keys:
        entry = files_json.get(ck)
        if not isinstance(entry, dict):
            continue
        for res_key in (preferred_res, "1k", "2k"):
            res_entry = entry.get(res_key)
            if not isinstance(res_entry, dict):
                continue
            for fmt in ("png", "jpg"):
                fmt_entry = res_entry.get(fmt)
                if isinstance(fmt_entry, dict) and "url" in fmt_entry:
                    return fmt_entry["url"]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch CC0 Poly Haven photogrammetry PBR maps.")
    parser.add_argument("--res", type=int, default=512, help="Target PNG resolution (default: 512)")
    parser.add_argument("--out", default="assets/pbr", help="Output directory (default: assets/pbr)")
    parser.add_argument("--only-missing", action="store_true", help="Skip already-saved maps > 2 KB")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    fetch_tier = "1k" if args.res <= 1024 else "2k"
    manifest_lines = [
        "Rootcause CC0 Photogrammetry PBR Texture Pack",
        "License: CC0 1.0 Universal (Public Domain) — https://polyhaven.com/license",
        f"Resolution: {args.res}x{args.res} PNG (albedo, nor_gl, arm [R=AO,G=Rough,B=Metal], disp)",
        "",
        "Slots:",
    ]

    total_bytes = 0
    for slot, ph_id in SLOT_MAP.items():
        slot_dir = os.path.join(args.out, slot)
        os.makedirs(slot_dir, exist_ok=True)
        files_json = json.loads(fetch_bytes(f"https://api.polyhaven.com/files/{ph_id}"))
        manifest_lines.append(f"  - {slot:18s} <- https://polyhaven.com/a/{ph_id}")
        print(f"[{slot}] <- polyhaven:{ph_id}", flush=True)

        for out_stem, keys in CHANNEL_CANDIDATES.items():
            out_path = os.path.join(slot_dir, f"{out_stem}.png")
            if args.only_missing and os.path.isfile(out_path) and os.path.getsize(out_path) > 2048:
                sz = os.path.getsize(out_path)
                total_bytes += sz
                print(f"    kept  {out_stem}.png ({sz / 1024:.1f} KB)", flush=True)
                continue
            url = pick_url(files_json, keys, fetch_tier)
            if not url:
                print(f"    ! missing {out_stem}", flush=True)
                continue
            raw = fetch_bytes(url)
            img = Image.open(io.BytesIO(raw))
            if out_stem == "disp":
                if img.mode in ("I;16", "I;16B", "I;16L", "I"):
                    img = img.point(lambda p: p * (1.0 / 256.0)).convert("L")
                else:
                    img = img.convert("L")
            else:
                img = img.convert("RGB")
            if img.size != (args.res, args.res):
                img = img.resize((args.res, args.res), Image.Resampling.LANCZOS)
            img.save(out_path, format="PNG", optimize=True)
            sz = os.path.getsize(out_path)
            total_bytes += sz
            print(f"    saved {out_stem}.png ({sz / 1024:.1f} KB)", flush=True)

    lic_path = os.path.join(args.out, "LICENSE.txt")
    with open(lic_path, "w", encoding="utf-8") as f:
        f.write("\n".join(manifest_lines) + "\n")
    print(f"\nDone: {len(SLOT_MAP)} CC0 photogrammetry PBR sets ({total_bytes / (1024 * 1024):.2f} MB total) in {args.out}")


if __name__ == "__main__":
    main()
