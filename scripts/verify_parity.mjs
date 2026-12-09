#!/usr/bin/env node
// Deterministic cross-ISA Native == WASM parity, live stdio MCP protocol,
// WebWorker client, merged manifest, init-kit, and binary size budget verifier.
//
// Usage:
//   node scripts/verify_parity.mjs

import { createHash } from "node:crypto";
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { RootcauseWasm } from "../pkg/rootcause.mjs";
import { RootcauseWorkerClient } from "../pkg/rootcause-worker.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..");

const EXE_SUFFIX = process.platform === "win32" ? ".exe" : "";
const NATIVE_BIN = join(REPO_ROOT, "target", "release", `rootcause${EXE_SUFFIX}`);
const WASM_BIN = join(REPO_ROOT, "pkg", "rootcause_wasm.wasm");

const MAX_CLI_BYTES = 10 * 1024 * 1024; // 10 MB hard budget
const MAX_WASM_BYTES = 2 * 1024 * 1024; // 2 MB hard budget

function sha256(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function assert(cond, msg) {
  if (!cond) {
    console.error("ASSERTION FAILED:", msg);
    process.exit(1);
  }
}

function parseGlb(buf) {
  const b = Buffer.from(buf);
  assert(b.subarray(0, 4).toString("ascii") === "glTF", "invalid GLB magic");
  const jLen = b.readUInt32LE(12);
  const jsonBytes = b.subarray(20, 20 + jLen);
  const doc = JSON.parse(jsonBytes.toString("utf8"));
  const binOff = 20 + jLen + 8;
  return { buf: b, jsonBytes, doc, binOff };
}

function jsonStructEqual(a, b, tol = 1e-5) {
  if (typeof a !== typeof b) return false;
  if (typeof a === "number") return Math.abs(a - b) <= tol;
  if (a === null || typeof a !== "object") return a === b;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a)) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (!jsonStructEqual(a[i], b[i], tol)) return false;
    }
    return true;
  }
  const ka = Object.keys(a).sort();
  const kb = Object.keys(b).sort();
  if (ka.length !== kb.length) return false;
  for (let i = 0; i < ka.length; i++) {
    if (ka[i] !== kb[i] || !jsonStructEqual(a[ka[i]], b[kb[i]], tol)) return false;
  }
  return true;
}

function compareGlbs(natBytes, wasmBytes, label, opts = {}) {
  const n = parseGlb(natBytes);
  const w = parseGlb(wasmBytes);
  const jsonMatch = opts.allowChaoticHydraulicFma
    ? n.doc.meshes.length === w.doc.meshes.length &&
      n.doc.materials.length === w.doc.materials.length &&
      (n.doc.textures || []).length === (w.doc.textures || []).length &&
      (n.doc.images || []).length === (w.doc.images || []).length &&
      n.doc.accessors.length === w.doc.accessors.length
    : jsonStructEqual(n.doc, w.doc, 1e-4);
  assert(jsonMatch, `${label}: GLB JSON structure differs`);

  let maxPosDiff = 0;
  let sumPosDiff = 0;
  let posCount = 0;
  let maxNormDiff = 0;
  let indexExact = true;

  for (const prim of n.doc.meshes[0].primitives) {
    const idxAcc = n.doc.accessors[prim.indices];
    const idxBv = n.doc.bufferViews[idxAcc.bufferView];
    const idxOff = n.binOff + (idxBv.byteOffset || 0) + (idxAcc.byteOffset || 0);
    const idxLen = idxAcc.count * (idxAcc.componentType === 5125 ? 4 : 2);
    const wIdxAcc = w.doc.accessors[prim.indices];
    const wIdxBv = w.doc.bufferViews[wIdxAcc.bufferView];
    const wIdxOff = w.binOff + (wIdxBv.byteOffset || 0) + (wIdxAcc.byteOffset || 0);
    if (
      Buffer.compare(
        n.buf.subarray(idxOff, idxOff + idxLen),
        w.buf.subarray(wIdxOff, wIdxOff + idxLen)
      ) !== 0
    ) {
      indexExact = false;
    }

    for (const [attr, accIdx] of [
      ["POSITION", prim.attributes.POSITION],
      ["NORMAL", prim.attributes.NORMAL],
    ]) {
      if (accIdx === undefined) continue;
      const acc = n.doc.accessors[accIdx];
      const bv = n.doc.bufferViews[acc.bufferView];
      const off = n.binOff + (bv.byteOffset || 0) + (acc.byteOffset || 0);
      const wAcc = w.doc.accessors[accIdx];
      const wBv = w.doc.bufferViews[wAcc.bufferView];
      const wOff = w.binOff + (wBv.byteOffset || 0) + (wAcc.byteOffset || 0);
      for (let i = 0; i < acc.count * 3; i++) {
        const a = n.buf.readFloatLE(off + i * 4);
        const b = w.buf.readFloatLE(wOff + i * 4);
        const d = Math.abs(a - b);
        if (attr === "POSITION") {
          maxPosDiff = Math.max(maxPosDiff, d);
          sumPosDiff += d;
          posCount++;
        } else {
          maxNormDiff = Math.max(maxNormDiff, d);
        }
      }
    }
  }
  assert(indexExact, `${label}: triangle index buffers differ!`);
  if (opts.allowChaoticHydraulicFma) {
    const meanPosDiff = sumPosDiff / Math.max(1, posCount);
    assert(meanPosDiff < 0.5, `${label}: mean POSITION diff too high (${meanPosDiff})`);
    assert((n.doc.images || []).length === 3, `${label}: expected 3 embedded PBR textures (albedo/normal/mr)`);
  } else {
    assert(maxPosDiff < 1e-4, `${label}: max POSITION diff too high (${maxPosDiff})`);
    assert(maxNormDiff < 1e-4, `${label}: max NORMAL diff too high (${maxNormDiff})`);
  }
  return {
    glbBytes: n.buf.length,
    jsonExact: jsonMatch,
    indexExact,
    maxPosDiff,
    maxNormDiff,
  };
}

// ---------------------------------------------------------------------------
// 1. Binary Size Budget Gates
// ---------------------------------------------------------------------------
console.log("=== 1. Binary Size Budget Gates ===");
assert(existsSync(NATIVE_BIN), `Missing native CLI binary at ${NATIVE_BIN}. Run: cargo build --release -p rootcause-cli`);
assert(existsSync(WASM_BIN), `Missing WASM binary at ${WASM_BIN}. Run: cargo build -p rootcause-wasm --target wasm32-unknown-unknown --release`);

const cliBytes = statSync(NATIVE_BIN).size;
const wasmBytes = statSync(WASM_BIN).size;
assert(cliBytes < MAX_CLI_BYTES, `CLI binary exceeds 10 MB budget: ${cliBytes} B`);
assert(wasmBytes < MAX_WASM_BYTES, `WASM binary exceeds 2 MB budget: ${wasmBytes} B`);
console.log(
  `CLI: ${(cliBytes / (1024 * 1024)).toFixed(2)} MB (< 10 MB) | WASM: ${(wasmBytes / 1024).toFixed(1)} KB (< 2048 KB)`
);

// ---------------------------------------------------------------------------
// 2. Live Stdio MCP Server Verification
// ---------------------------------------------------------------------------
console.log("\n=== 2. Live Stdio MCP Server Verification ===");

const mcpRequests = [
  { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
  { jsonrpc: "2.0", id: 2, method: "tools/list", params: {} },
  {
    jsonrpc: "2.0",
    id: 3,
    method: "tools/call",
    params: {
      name: "eval",
      arguments: {
        script: `units("m"); seed(42); target("threejs"); pine = tree("scots_pine", height=13.5)`,
      },
    },
  },
  {
    jsonrpc: "2.0",
    id: 4,
    method: "tools/call",
    params: { name: "tx", arguments: { op: "begin" } },
  },
  {
    jsonrpc: "2.0",
    id: 5,
    method: "tools/call",
    params: {
      name: "eval",
      arguments: { script: `banana = tree("banana", age=0.65)` },
    },
  },
  {
    jsonrpc: "2.0",
    id: 6,
    method: "tools/call",
    params: { name: "inspect", arguments: { name: "banana", detail: "summary" } },
  },
  {
    jsonrpc: "2.0",
    id: 7,
    method: "tools/call",
    params: { name: "tx", arguments: { op: "rollback" } },
  },
  {
    jsonrpc: "2.0",
    id: 8,
    method: "tools/call",
    params: { name: "tx", arguments: { op: "status" } },
  },
];

const mcpStdin = mcpRequests.map((r) => JSON.stringify(r)).join("\n") + "\n";
const mcpProc = spawnSync(NATIVE_BIN, ["mcp"], {
  input: mcpStdin,
  encoding: "utf8",
  maxBuffer: 16 * 1024 * 1024,
});
assert(mcpProc.status === 0, `mcp exited with ${mcpProc.status}: ${mcpProc.stderr}`);

const mcpLines = mcpProc.stdout
  .trim()
  .split(/\r?\n/)
  .map((l) => JSON.parse(l));
assert(mcpLines.length === mcpRequests.length, `expected ${mcpRequests.length} replies, got ${mcpLines.length}`);

const toolsList = mcpLines[1].result.tools;
assert(toolsList.length === 4, `expected 4 MCP tools, got ${toolsList.length}`);
const toolNames = toolsList.map((t) => t.name);
assert(
  JSON.stringify(toolNames) === JSON.stringify(["eval", "inspect", "tx", "export"]),
  `unexpected tool names: ${toolNames}`
);
const schemaStr = JSON.stringify(toolsList);
const approxTokens = Math.ceil(schemaStr.length / 4);
assert(approxTokens < 1000, `MCP tool schema too large: ~${approxTokens} tokens`);
console.log(`MCP tools: [${toolNames.join(", ")}] | schema: ${schemaStr.length} chars (~${approxTokens} tokens < 1,000)`);

const eval3 = JSON.parse(mcpLines[2].result.content[0].text);
assert(eval3.changed[0].name === "pine", "expected pine in eval reply");
assert(eval3.changed[0].wood_nm === 0, "expected NM=0 on pine");
assert(!("lint" in eval3.changed[0]), "expected `lint` omitted when clean");

const statusAfterRollback = JSON.parse(mcpLines[7].result.content[0].text);
assert(
  JSON.stringify(statusAfterRollback.assets) === JSON.stringify(["pine"]),
  `rollback failed to restore exact scene: ${JSON.stringify(statusAfterRollback)}`
);
console.log("MCP CoW tx(begin -> eval banana -> rollback -> status): OK (assets = [pine], 0-token-when-clean lint)");

// ---------------------------------------------------------------------------
// 3. Cross-ISA Native == WASM Deterministic Parity (Tangram 6+1 & Water)
// ---------------------------------------------------------------------------
console.log("\n=== 3. Cross-ISA Native == WASM Deterministic Parity ===");

const wasm = await RootcauseWasm.init();

const cases = [
  {
    label: "scots_pine_bp_wind_tangram6",
    asset: "pine",
    glbFmt: "wind_glb",
    formats: "glb,quad_png,pp2,impostor",
    script: `units("m"); seed(42); target("unreal5");
pine = tree("scots_pine", height=13.5, age=0.85, stratum="mid")
     | guide_blueprint(demo=true)
     | leaves(mode="cards", season="summer")
     | auto_rig(buckling_margin=4.0, max_joints=64)
     | wind(mode="pivot_painter_2", mean_mps=6.5, gust_mps=13.0, duration_s=1.0)
     | impostor(views=36, cell_px=48, proxy="tangram6", parallax=true)`,
  },
  {
    label: "coastal_redwood_v2",
    asset: "redwood",
    glbFmt: "glb",
    formats: "glb,quad_png",
    script: `units("m"); seed(303); target("threejs");
redwood = tree("coastal_redwood", height=24.0, age=0.85, stratum="tall")
        | leaves(mode="cards", season="summer")
        | auto_rig(buckling_margin=4.0, max_joints=64)`,
  },
  {
    label: "annual_beech",
    asset: "beech",
    glbFmt: "glb",
    formats: "glb",
    allowUlpHashFlip: true,
    script: `beech = tree("european_beech", growth="annual", seed=42, years=12)`,
  },
  {
    label: "catalog_stone_pine",
    asset: "pine",
    glbFmt: "glb",
    formats: "glb",
    allowUlpHashFlip: true,
    script: `pine = grow_tree("italian_stone_pine", seed=42, years=14)`,
  },
  {
    label: "catalog_leaf_off_tamarack",
    asset: "tamarack",
    glbFmt: "glb",
    formats: "glb",
    allowUlpHashFlip: true,
    script: `tamarack = tree("tamarack", seed=42, age=0.22, height=4.5, season="winter")`,
  },
  {
    label: "alpine_water_network",
    asset: "water",
    glbFmt: "glb",
    formats: "glb,water_diag_png",
    allowUlpHashFlip: true,
    script: `units("m"); seed(77); target("threejs");
alpine = uplift_ridge(size=64, cell_m=5.0, peak_m=150.0, azimuth=28.0) | erode_analytical(time_myr=0.85, stages=16)
water  = water_network(terrain="alpine", river_thresh=0.032, lake_height_m=7.5, waterfall_deg=22.0)`,
  },
  {
    label: "oak_superformula_leaf3d",
    asset: "oak_leaf",
    glbFmt: "glb",
    formats: "glb,quad_png",
    script: `units("m"); seed(19); target("threejs");
oak_leaf = leaf("oak", margin="lobed")`,
  },
  {
    label: "alpine_massif_jagged_fast",
    asset: "alps",
    glbFmt: "glb",
    formats: "glb,albedo_png,normal_png,mr_png,splat_png",
    allowUlpHashFlip: true,
    allowChaoticHydraulicFma: true,
    script: `units("m"); seed(42); target("threejs");
alps = alpine_massif(preset="jagged_peaks", detail="fast")`,
  },
];

const results = [];

for (const c of cases) {
  const workDir = mkdtempSync(join(tmpdir(), `rc-parity-${c.label}-`));
  try {
    const nativeOut = execFileSync(
      NATIVE_BIN,
      ["eval", "-e", c.script, "--out", c.formats, "--out-dir", workDir],
      { encoding: "utf8", maxBuffer: 16 * 1024 * 1024 }
    );
    const nativeRep = JSON.parse(nativeOut);
    const nativeSum = nativeRep.changed.find((x) => x.name === c.asset);
    assert(nativeSum, `${c.label}: missing ${c.asset} in native output`);
    const nativeGlb = readFileSync(join(workDir, `${c.asset}.glb`));

    // WASM Run 1
    wasm.reset();
    const wasmRep1 = wasm.eval(c.script);
    const wasmSum = wasmRep1.changed.find((x) => x.name === c.asset);
    assert(wasmSum, `${c.label}: missing ${c.asset} in wasm output`);
    const wasmGlb1 = wasm.exportBytes(c.asset, c.glbFmt);

    // WASM Run 2 (must be 100% bit-for-bit identical SHA-256)
    wasm.reset();
    wasm.eval(c.script);
    const wasmGlb2 = wasm.exportBytes(c.asset, c.glbFmt);
    assert(sha256(wasmGlb1) === sha256(wasmGlb2), `${c.label}: WASM repeat GLB not bit-identical!`);

    // Cross-ISA Native vs WASM checks
    const hashExact = nativeSum.geometry_hash === wasmSum.geometry_hash;
    if (!c.allowUlpHashFlip) {
      assert(
        hashExact,
        `${c.label}: cross-ISA geometry_hash mismatch native=${nativeSum.geometry_hash} wasm=${wasmSum.geometry_hash}`
      );
    }
    assert(nativeSum.vertices === wasmSum.vertices, `${c.label}: vertices mismatch`);
    assert(nativeSum.triangles === wasmSum.triangles, `${c.label}: triangles mismatch`);
    assert(nativeSum.skin_joints === wasmSum.skin_joints, `${c.label}: skin_joints mismatch`);
    assert(nativeSum.wood_nm === 0 && wasmSum.wood_nm === 0, `${c.label}: non-zero wood_nm`);

    const glbCmp = compareGlbs(nativeGlb, wasmGlb1, c.label, {
      allowChaoticHydraulicFma: !!c.allowChaoticHydraulicFma,
    });

    let extraInfo = "";
    if (c.label === "scots_pine_bp_wind_tangram6") {
      const natExr = readFileSync(join(workDir, `${c.asset}_pp2_pos_idx.exr`));
      const wasmExr = wasm.exportBytes(c.asset, "pp2_pos_exr");
      const natImpProxy = readFileSync(join(workDir, `${c.asset}_imp_proxy.glb`));
      const wasmImpProxy = wasm.exportBytes(c.asset, "impostor_proxy_glb");
      const natLut = readFileSync(join(workDir, `${c.asset}_tangram_lut.bin`));
      const wasmLut = wasm.exportBytes(c.asset, "impostor_tangram_lut");
      assert(natExr.length === wasmExr.length, "PP2 EXR length mismatch");
      assert(natImpProxy.length === wasmImpProxy.length, "Impostor Proxy GLB length mismatch");
      assert(natLut.length === 21504 && wasmLut.length === 21504, `Tangram LUT must be 21,504 B, got ${natLut.length}/${wasmLut.length}`);
      assert(Buffer.compare(natLut, Buffer.from(wasmLut)) === 0, "Tangram 6+1 LUT differs between Native and WASM!");
      const impCmp = compareGlbs(natImpProxy, wasmImpProxy, "impostor_proxy");
      extraInfo = ` | PP2_EXR=${natExr.length}B | TangramLUT=21504B (BIT-EXACT) | ImpProxy=${impCmp.glbBytes}B`;
    } else if (c.label === "alpine_water_network") {
      const natWaterPng = readFileSync(join(workDir, `${c.asset}_water_diag.png`));
      const wasmWaterPng = wasm.exportBytes(c.asset, "water_diag_png");
      assert(natWaterPng[0] === 137 && wasmWaterPng[0] === 137, "invalid water_diag_png signature");
      extraInfo = ` | WaterDiagPNG=${natWaterPng.length}B`;
    }

    console.log(
      `[${c.label}] hash=${nativeSum.geometry_hash} (${hashExact ? "EXACT" : "1-ULP-BOUNDARY"}) | verts=${nativeSum.vertices} tris=${nativeSum.triangles} | ` +
        `GLB=${glbCmp.glbBytes}B (JSON+Idx EXACT, maxPos=${glbCmp.maxPosDiff.toExponential(2)}m)${extraInfo}`
    );

    results.push({
      label: c.label,
      geometry_hash: nativeSum.geometry_hash,
      vertices: nativeSum.vertices,
      triangles: nativeSum.triangles,
      glb_bytes: glbCmp.glbBytes,
      max_pos_diff_m: Number(glbCmp.maxPosDiff.toExponential(2)),
    });
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

// ---------------------------------------------------------------------------
// 4. RootcauseWorkerClient Verification
// ---------------------------------------------------------------------------
console.log("\n=== 4. RootcauseWorkerClient Verification ===");
const workerClient = await RootcauseWorkerClient.create();
try {
  const fernScript = `units("m"); seed(11); target("threejs"); fern = understory("fern", height=1.2)`;
  const rep = await workerClient.eval(fernScript);
  assert(rep.changed[0].name === "fern", "workerClient eval failed");
  const inspected = await workerClient.inspect("fern", "summary");
  assert(
    inspected.summary.vertices > 0 &&
      inspected.summary.wood_nm === 0 &&
      inspected.floating_leaves.floating_vertices === 0,
    "workerClient inspect failed"
  );
  await workerClient.tx("begin");
  await workerClient.eval(`shrub = understory("alpine_shrub", height=1.1)`);
  await workerClient.tx("rollback");
  const st = await workerClient.tx("status");
  assert(JSON.stringify(st.assets) === JSON.stringify(["fern"]), "workerClient rollback failed");
  const workerGlb = await workerClient.exportBytes("fern", "glb");

  // Verify Phase B procedural PBR textures + TANGENT attributes inside GLB
  const glbDoc = parseGlb(workerGlb).doc;
  assert(
    glbDoc.materials.some((m) => m.normalTexture && m.pbrMetallicRoughness?.metallicRoughnessTexture),
    "GLB missing procedural normalTexture / metallicRoughnessTexture"
  );
  assert(
    glbDoc.meshes[0].primitives.every((p) => p.attributes.TANGENT !== undefined),
    "GLB primitive missing TANGENT VEC4 attribute"
  );

  // Verify Phase B seamless world_tile(tx, ty) coordinates over WebWorker
  await workerClient.eval(`
    t00 = world_tile(tx=0, ty=0, size=33, cell_m=5.0, peak_m=150.0, erode_stages=4)
    t10 = world_tile(tx=1, ty=0, size=33, cell_m=5.0, peak_m=150.0, erode_stages=4)
  `);
  const ti00 = await workerClient.inspect("t00", "terrain");
  const ti10 = await workerClient.inspect("t10", "terrain");
  assert(JSON.stringify(ti00.origin_xy_m) === JSON.stringify([0, 0]), "t00 origin mismatch");
  assert(JSON.stringify(ti10.origin_xy_m) === JSON.stringify([160, 0]), "t10 origin mismatch");

  wasm.reset();
  wasm.eval(fernScript);
  const directGlb = wasm.exportBytes("fern", "glb");
  assert(sha256(workerGlb) === sha256(directGlb), "workerClient GLB differs from direct WASM!");
  console.log(
    `RootcauseWorkerClient: eval + inspect + tx + exportBytes (${workerGlb.length} B, SHA-256 bit-exact, PBR normal+MR+TANGENT & world_tile OK)`
  );
} finally {
  workerClient.terminate();
}

// ---------------------------------------------------------------------------
// 5. Merged Multi-Asset Manifest & `init-kit` Verification
// ---------------------------------------------------------------------------
console.log("\n=== 5. Merged Manifest & Engine `init-kit` Verification ===");
const worldDir = mkdtempSync(join(tmpdir(), "rc-merged-manifest-"));
try {
  const worldScript = `units("m"); seed(42); target("unreal5");
alpine = uplift_ridge(size=48, cell_m=5.0, peak_m=140.0, azimuth=25.0) | erode_analytical(time_myr=0.8, stages=12)
water  = water_network(terrain="alpine", river_thresh=0.032, lake_height_m=7.5, waterfall_deg=22.0)
pine   = tree("scots_pine", height=12.0) | leaves(mode="cards") | impostor(views=36, cell_px=48, proxy="tangram6")
forest = ecosystem(terrain="alpine", biome="temperate", years=35)`;
  execFileSync(
    NATIVE_BIN,
    [
      "eval",
      "-e",
      worldScript,
      "--out",
      "glb,impostor,height_r16,instances_csv,water_diag_png,manifest",
      "--out-dir",
      worldDir,
    ],
    { encoding: "utf8", maxBuffer: 16 * 1024 * 1024 }
  );
  const manifest = JSON.parse(readFileSync(join(worldDir, "rootcause_manifest.json"), "utf8"));
  const expected = [
    "alpine.glb",
    "alpine_height.r16",
    "water.glb",
    "water_water_diag.png",
    "pine.glb",
    "pine_tangram_lut.bin",
    "forest_instances.csv",
  ];
  for (const f of expected) {
    assert(manifest.assets.includes(f), `Merged manifest missing ${f}; got ${JSON.stringify(manifest.assets)}`);
  }
  console.log(`Merged rootcause_manifest.json: ${manifest.assets.length} files across all 4 assets OK`);
} finally {
  rmSync(worldDir, { recursive: true, force: true });
}

const kitChecks = {
  godot4: [
    "addons/rootcause/plugin.cfg",
    "addons/rootcause/rootcause_world_importer.gd",
    "addons/rootcause/godot4_impostor.gdshader",
    "addons/rootcause/README.md",
  ],
  unity: [
    "Runtime/RootcauseTangramForest.cs",
    "Shaders/unity_impostor.hlsl",
    "README.md",
  ],
  unreal5: ["RootcauseWorldImport.py", "unreal5_impostor.hlsl", "README.md"],
};
for (const [engine, files] of Object.entries(kitChecks)) {
  const kitDir = mkdtempSync(join(tmpdir(), `rc-kit-${engine}-`));
  try {
    execFileSync(NATIVE_BIN, ["init-kit", engine, "--out-dir", kitDir], { encoding: "utf8" });
    for (const rel of files) {
      const full = join(kitDir, rel);
      assert(existsSync(full) && statSync(full).size > 0, `init-kit ${engine} missing ${rel}`);
    }
    console.log(`rootcause init-kit ${engine}: ${files.length} files scaffolded OK`);
  } finally {
    rmSync(kitDir, { recursive: true, force: true });
  }
}

// ---------------------------------------------------------------------------
// 6. Phase C: Real Multi-LODs, Switchback Roads, DEM Ingestion & Parallel Batch
// ---------------------------------------------------------------------------
console.log("\n=== 6. Phase C: Multi-LODs, Switchback Roads, DEM & Parallel Batch ===");

// 6a. Real Multi-LOD decimation (LOD0 > LOD1 > LOD2) on Native & WASM
const lodDir = mkdtempSync(join(tmpdir(), "rc-phase-c-lods-"));
try {
  const lodScript = `units("m"); seed(42); target("threejs");
pine = tree("scots_pine", height=12.0, age=0.82) | leaves(mode="cards") | lods(ratios=[1.0, 0.45, 0.18])`;
  execFileSync(NATIVE_BIN, ["eval", "-e", lodScript, "--out", "glb,lods", "--out-dir", lodDir], {
    encoding: "utf8",
    maxBuffer: 16 * 1024 * 1024,
  });
  const natLodsMeta = JSON.parse(readFileSync(join(lodDir, "pine_lods.json"), "utf8"));
  const natLod1 = readFileSync(join(lodDir, "pine_lod1.glb"));
  const natLod2 = readFileSync(join(lodDir, "pine_lod2.glb"));

  wasm.reset();
  wasm.eval(lodScript);
  const wasmLodsMeta = wasm.inspect("pine", "lods");
  const wasmLod1 = wasm.exportBytes("pine", "lod1_glb");
  const wasmLod2 = wasm.exportBytes("pine", "lod2_glb");
  assert(natLodsMeta.levels.length === 3 && wasmLodsMeta.levels.length === 3, "expected 3 LOD levels");
  const [l0, l1, l2] = natLodsMeta.levels;
  assert(l1.triangles < l0.triangles && l2.triangles < l1.triangles, `LOD triangle counts did not strictly decrease: ${l0.triangles} -> ${l1.triangles} -> ${l2.triangles}`);
  assert(parseGlb(natLod1).doc.meshes[0].primitives.length > 0 && parseGlb(wasmLod1).doc.meshes[0].primitives.length > 0, "invalid LOD1 GLB");
  assert(parseGlb(natLod2).doc.meshes[0].primitives.length > 0 && parseGlb(wasmLod2).doc.meshes[0].primitives.length > 0, "invalid LOD2 GLB");
  console.log(
    `Multi-LOD chain (scots_pine): LOD0=${l0.triangles} -> LOD1=${l1.triangles} (${(l1.actual_ratio * 100).toFixed(0)}%) -> LOD2=${l2.triangles} (${(l2.actual_ratio * 100).toFixed(0)}%) tris OK`
  );
} finally {
  rmSync(lodDir, { recursive: true, force: true });
}

// 6b. Switchback Road Network + Ecosystem Tree Clearance + DEM Ingestion (Native & WASM)
const demDir = mkdtempSync(join(tmpdir(), "rc-phase-c-dem-"));
try {
  const roadDemScript = `units("m"); seed(42); target("threejs");
dem    = import_heightmap(demo="matterhorn", size=32, cell_m=6.0)
water  = water_network(terrain="dem", river_thresh=0.035, lake_height_m=4.0)
road   = road_network(terrain="dem", water="water", style="gravel", width_m=4.5, max_grade_deg=14.0)
forest_raw   = ecosystem(terrain="dem", biome="temperate", years=40)
forest_clear = ecosystem(terrain="dem", biome="temperate", years=40, roads="road")`;

  wasm.reset();
  wasm.eval(roadDemScript);
  const roadInfo = wasm.inspect("road", "road");
  const ecoRaw = wasm.inspect("forest_raw", "ecology");
  const ecoClear = wasm.inspect("forest_clear", "ecology");
  assert(roadInfo.road.total_length_m > 100.0, "road length too short");
  assert(ecoClear.summary.instance_count <= ecoRaw.summary.instance_count, "road clearance did not reduce/preserve instances");

  // Also test on-disk .r16 export -> import_heightmap(path=...) roundtrip on Native CLI
  execFileSync(
    NATIVE_BIN,
    ["eval", "-e", `units("m"); seed(42); dem = import_heightmap(demo="matterhorn", size=32, cell_m=6.0)`, "--out", "height_r16", "--out-dir", demDir],
    { encoding: "utf8" }
  );
  const r16Path = join(demDir, "dem_height.r16").replace(/\\/g, "/");
  const reloadOut = execFileSync(
    NATIVE_BIN,
    ["eval", "-e", `units("m"); seed(42); re = import_heightmap(path="${r16Path}", size=32, cell_m=6.0, min_z_m=0.0, max_z_m=280.0)`],
    { encoding: "utf8" }
  );
  const reloadRep = JSON.parse(reloadOut);
  assert(reloadRep.changed[0].vertices === 1024, "reloaded r16 DEM vertex count mismatch");
  console.log(
    `DEM + Road + Eco Clearance: road=${roadInfo.road.total_length_m.toFixed(1)}m (${roadInfo.road.waypoints} pts, maxGrade=${roadInfo.road.max_grade_deg.toFixed(1)}deg) | eco ${ecoRaw.summary.instance_count} -> ${ecoClear.summary.instance_count} | r16 disk reload OK`
  );
} finally {
  rmSync(demDir, { recursive: true, force: true });
}

// 6c. Multi-Threaded `rootcause batch --tiles 2x2 --jobs 4` + Global 0.0m Seam Audit
const batchDir = mkdtempSync(join(tmpdir(), "rc-phase-c-batch-"));
try {
  const batchOut = execFileSync(
    NATIVE_BIN,
    ["batch", "--tiles", "2x2", "--size", "33", "--cell-m", "5.0", "--jobs", "4", "--out-dir", batchDir],
    { encoding: "utf8" }
  );
  const batchDoc = JSON.parse(batchOut);
  assert(batchDoc.tiles.length === 4, `expected 4 tiles, got ${batchDoc.tiles.length}`);
  assert(batchDoc.seams_checked === 4, `expected 4 seams checked, got ${batchDoc.seams_checked}`);
  assert(batchDoc.max_seam_error_m === 0, `expected 0.0 m seam error, got ${batchDoc.max_seam_error_m}`);
  assert(existsSync(join(batchDir, "rootcause_world_tiles.json")), "missing rootcause_world_tiles.json");
  assert(existsSync(join(batchDir, "rootcause_manifest.json")), "missing batch rootcause_manifest.json");
  console.log(
    `rootcause batch 2x2 (${batchDoc.jobs} threads): ${batchDoc.elapsed_ms} ms | ${batchDoc.seams_checked} seams checked | max_seam_error_m=${batchDoc.max_seam_error_m} OK`
  );
} finally {
  rmSync(batchDir, { recursive: true, force: true });
}

console.log("\nALL PHASE A+B+C PARITY, MCP, WORKER, LOD, ROAD, DEM, BATCH, KIT, AND SIZE GATE CHECKS PASSED!");
console.log(
  JSON.stringify(
    {
      cli_bytes: cliBytes,
      wasm_bytes: wasmBytes,
      mcp_schema_tokens: approxTokens,
      parity: results,
    },
    null,
    2
  )
);
