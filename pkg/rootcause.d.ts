export type TxOp = "begin" | "commit" | "rollback" | "undo" | "redo" | "status" | "reset";

export type EngineTarget = "canonical" | "three_js" | "godot4" | "unity" | "unreal5";

export type InspectDetail =
  | "summary"
  | "biomech"
  | "impostor"
  | "lods"
  | "skeleton"
  | "growth"
  | `growth/${number}`
  | "terrain"
  | "geology"
  | "ecology"
  | "atmosphere"
  | "water"
  | "road"
  | "lookdev"
  | "materials"
  | "jolteon"
  | "list"
  | "spec"
  | "gbnf";

export type ExportFormat =
  | "glb"
  | "wind_glb"
  | "lod1_glb"
  | "lod2_glb"
  | "lod3_glb"
  | "lods_json"
  | "quad_png"
  | "lookdev6_png"
  | "wind_sheet_png"
  | "pp2_pos_exr"
  | "pp2_dir_exr"
  | "impostor_albedo_png"
  | "impostor_normal_png"
  | "impostor_depth_png"
  | "impostor_proxy_glb"
  | "impostor_tangram_lut"
  | "impostor_json"
  | "smart_impostor_albedo_png"
  | "smart_impostor_normal_png"
  | "smart_impostor_depth_png"
  | "smart_impostor_box_glb"
  | "smart_impostor_compare_png"
  | "smart_impostor_json"
  | "smart_impostor_wgsl"
  | "smart_impostor_msl"
  | "smart_impostor_hlsl"
  | "smart_impostor_glsl"
  | "instances_rcsi"
  | "terrain_diag_png"
  | "height_exr"
  | "height_r16"
  | "splat_png"
  | "albedo_png"
  | "normal_png"
  | "mr_png"
  | "rrim_png"
  | "instances_json"
  | "instances_csv"
  | "eco_map_png"
  | "snow_diag_png"
  | "water_diag_png"
  | "clouds_png"
  | "cloud_wgsl"
  | "snow_sss_wgsl"
  | "impostor_relight_wgsl";

export interface LintIssue {
  code: string;
  severity: "warning" | "error";
  asset: string;
  message: string;
}

export interface AssetSummary {
  name: string;
  species: string;
  seed: number;
  geometry_hash: string;
  vertices: number;
  triangles: number;
  skin_joints: number;
  wood_nm: number;
  min_buckling_safety?: number;
  hsu_settled_error_m?: number;
  silhouette_mean_iou?: number;
  wind_max_sway_m?: number;
  impostor_savings_pct?: number;
  terrain_relief_m?: number;
  terrain_mean_svf?: number;
  terrain_max_slope_deg?: number;
  rock_boundary_edges?: number;
  rock_t_terminations?: number;
  moss_coverage_pct?: number;
  eco_instances?: number;
  snow_covered_pct?: number;
  cloud_mlp_macs?: number;
  water_coverage_pct?: number;
  lint?: LintIssue[];
}

export interface EvalReport {
  seed: number;
  target: string;
  changed: AssetSummary[];
  total_assets: number;
  exported_files?: string[];
}

export class RootcauseWasm {
  static init(wasmSource?: Uint8Array | ArrayBuffer | URL | string): Promise<RootcauseWasm>;
  reset(): void;
  eval(script: string): EvalReport;
  inspect(name?: string | null, detail?: InspectDetail): Record<string, unknown>;
  tx(op: TxOp): Record<string, unknown>;
  exportBytes(name: string, format?: ExportFormat, target?: string): Uint8Array;
}

export class RootcauseWorkerClient {
  static create(wasmUrl?: string | URL): Promise<RootcauseWorkerClient>;
  reset(): Promise<void>;
  eval(script: string): Promise<EvalReport>;
  inspect(name?: string | null, detail?: InspectDetail): Promise<Record<string, unknown>>;
  tx(op: TxOp): Promise<Record<string, unknown>>;
  exportBytes(name: string, format?: ExportFormat, target?: string): Promise<Uint8Array>;
  terminate(): void;
}

export default RootcauseWasm;
