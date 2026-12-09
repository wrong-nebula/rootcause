// Rootcause Hemi-Octahedral Depth-Parallax Impostor Material Function — Unreal Engine 5 HLSL
// Contract: rootcause_manifest.json + *.impostor.json (albedo_coverage, normal_spread, depth_skyvis)
// Coordinate convention: UE5 Z-up LH centimeters <-> Rootcause Z-up RH meters (flip Y).
// Recommended Material Settings: Masked, Two-Sided Foliage / Subsurface, WPO Disable Distance = 0 on far impostor LOD.

float2 RC_DirToHemiOct(float3 d) {
    d.z = max(d.z, 0.0);
    d = normalize(d + float3(0.0, 0.0, 1e-5));
    float2 oct = d.xy / (abs(d.x) + abs(d.y) + abs(d.z));
    return saturate(float2(oct.x + oct.y, oct.x - oct.y) * 0.5 + 0.5);
}

float3 RC_HemiOctToDir(float2 uv) {
    float2 p = uv * 2.0 - 1.0;
    float2 o = float2(0.5 * (p.x + p.y), 0.5 * (p.x - p.y));
    return normalize(float3(o, max(0.0, 1.0 - abs(o.x) - abs(o.y))));
}

// GTA6 / Krutenyuk 2026 8-strip union merge across 3 active hemi-octahedral views in Vertex Shader
float2 RC_UnpackStrip8Union(uint2 p0, uint2 p1, uint2 p2, uint band) {
    uint shift = (band & 3u) * 8u;
    uint b0 = (((band < 4u) ? p0.x : p0.y) >> shift) & 0xFFu;
    uint b1 = (((band < 4u) ? p1.x : p1.y) >> shift) & 0xFFu;
    uint b2 = (((band < 4u) ? p2.x : p2.y) >> shift) & 0xFFu;
    uint minL = min(min(b0 & 0x0Fu, b1 & 0x0Fu), b2 & 0x0Fu);
    uint maxR = max(max((b0 >> 4u) & 0x0Fu, (b1 >> 4u) & 0x0Fu), (b2 >> 4u) & 0x0Fu);
    return float2(float(minL), float(maxR)) / 15.0;
}

// Tangram 6+1 (Omid Saadat 2026): 896-row LUT lookup & 2..6-tri trapezoid / 1-tri Far1 WPO decoder
int RC_SelectTangramRow(float3 dZup, float distOverR) {
    if (distOverR < 2.35 || dZup.z < -0.205) return -1;
    bool isNear = distOverR < 6.0;
    float2 uv = RC_DirToHemiOct(dZup);
    if (dZup.z < 0.0) {
        float dB = uv.y, dR = 1.0 - uv.x, dT = 1.0 - uv.y, dL = uv.x;
        int edge = 3; float t = 1.0 - uv.y;
        if (dB <= dR && dB <= dT && dB <= dL) { edge = 0; t = uv.x; }
        else if (dR <= dT && dR <= dL)        { edge = 1; t = uv.y; }
        else if (dT <= dL)                    { edge = 2; t = 1.0 - uv.x; }
        return 784 + (isNear ? 56 : 0) + edge * 14 + min(int(floor(t * 14.0)), 13);
    }
    float2 f = uv * 14.0;
    int2 s = min(int2(floor(f)), int2(13, 13));
    float2 l = saturate(f - float2(s));
    int tri = ((uv.x >= 0.9999 && uv.y >= 0.9999) || (l.x + l.y <= 1.0)) ? 0 : 1;
    return s.y * 28 + s.x * 2 + tri + (isNear ? 392 : 0);
}

float2 RC_DecodeTangram6(Texture2D<uint4> LutTex, int row, int band, int corner, float guard) {
    if (row < 0) return (band > 0) ? float2(0.0, 0.0) : float2((corner == 1 || corner == 2) ? 1.0 : 0.0, (corner >= 2) ? 1.0 : 0.0);
    float4 y = float4(LutTex.Load(int3(0, row, 0))) * (1.0 / 255.0);
    if (y.w <= 0.0) return (band > 0) ? float2(0.0, 0.0) : float2((corner == 1 || corner == 2) ? 1.0 : 0.0, (corner >= 2) ? 1.0 : 0.0);
    y = y * 1.5 - 0.25;
    float4 e = float4(LutTex.Load(int3(band + 1, row, 0))) * (1.5 / 255.0) - 0.25;
    float h = y[band + 1] - y[band];
    if (h <= 0.0 || (e.x == e.y && e.z == e.w)) return float2(0.0, 0.0);
    bool top = corner >= 2;
    float2 edge = top ? e.zw : e.xy;
    float2 opp  = top ? e.xy : e.zw;
    float pad = max(1.0 / 1024.0, guard);
    float2 slope = (edge - opp) / h;
    edge += slope * pad + float2(-1.0, 1.0) * guard * sqrt(1.0 + slope * slope);
    float mid = 0.5 * (edge.x + edge.y);
    float x = (corner == 1 || corner == 2) ? max(edge.y, mid) : min(edge.x, mid);
    return float2(x, y[band + (top ? 1 : 0)] + (top ? pad : -pad));
}

float2 RC_DecodeFar1(Texture2D<uint4> LutTex, int row, int corner) {
    if (row < 0) return float2((corner == 1 || corner == 2) ? 1.0 : 0.0, (corner >= 2) ? 1.0 : 0.0);
    float4 ab = float4(LutTex.Load(int3(4, row, 0))) * (3.5 / 255.0) - 1.25;
    float4 cv = float4(LutTex.Load(int3(5, row, 0))) * (1.0 / 255.0);
    if (cv.z <= 0.0) return float2((corner == 1 || corner == 2) ? 1.0 : 0.0, (corner >= 2) ? 1.0 : 0.0);
    float2 C = cv.xy * 3.5 - 1.25;
    return (corner == 0) ? ab.xy : ((corner == 1) ? ab.zw : C);
}

// UE5 Custom HLSL Node body (Inputs: AlbedoTex, NormalTex, DepthVisTex, LocalUV, CameraDirUEWS, GridSide, ParallaxScale)
struct FRootcauseImpostorResult {
    float3 BaseColor;
    float  OpacityMask;
    float3 WorldNormalUE;
    float  NormalSpread;
    float  SkyVisibility;
};

FRootcauseImpostorResult EvalRootcauseImpostorUE5(
    Texture2D AlbedoTex, SamplerState AlbedoSamp,
    Texture2D NormalTex, SamplerState NormalSamp,
    Texture2D DepthVisTex, SamplerState DepthVisSamp,
    float2 LocalUV, float3 CameraDirUEWS, float GridSide, float ParallaxScale
) {
    // UE5 LH Z-up -> Rootcause RH Z-up
    float3 viewZup = normalize(float3(CameraDirUEWS.x, -CameraDirUEWS.y, CameraDirUEWS.z));
    float2 oct = RC_DirToHemiOct(viewZup) * (GridSide - 1.0);
    float2 c0 = floor(oct);
    float2 f = frac(oct);
    float2 c1 = min(c0 + (f.x > f.y ? float2(1.0, 0.0) : float2(0.0, 1.0)), float2(GridSide - 1.0));
    float2 c2 = min(c0 + float2(1.0, 1.0), float2(GridSide - 1.0));
    float3 w = float3(1.0 - abs(f.x - f.y) - min(f.x, f.y), abs(f.x - f.y), min(f.x, f.y));

    float invG = 1.0 / GridSide;
    float2 ddxUv = ddx(LocalUV) * invG;
    float2 ddyUv = ddy(LocalUV) * invG;

    float2 cells[3] = { c0, c1, c2 };
    float4 albSum = 0.0;
    float4 nrmSum = 0.0;
    float2 dvSum  = 0.0;

    [unroll]
    for (int i = 0; i < 3; ++i) {
        float2 baseUv = (cells[i] + clamp(LocalUV, 0.002, 0.998)) * invG;
        float depth = DepthVisTex.SampleGrad(DepthVisSamp, baseUv, ddxUv, ddyUv).r;
        float3 cellDir = RC_HemiOctToDir(cells[i] / max(GridSide - 1.0, 1.0));
        float2 paraUv = clamp(LocalUV + (viewZup - cellDir).xy * (0.5 - depth) * ParallaxScale, 0.002, 0.998);
        float2 finalUv = (cells[i] + paraUv) * invG;
        albSum += AlbedoTex.SampleGrad(AlbedoSamp, finalUv, ddxUv, ddyUv) * w[i];
        nrmSum += NormalTex.SampleGrad(NormalSamp, finalUv, ddxUv, ddyUv) * w[i];
        dvSum  += DepthVisTex.SampleGrad(DepthVisSamp, finalUv, ddxUv, ddyUv).rg * w[i];
    }

    float3 nZup = normalize(nrmSum.rgb * 2.0 - 1.0);
    FRootcauseImpostorResult r;
    r.BaseColor     = albSum.rgb;
    r.OpacityMask   = albSum.a;
    // Rootcause RH Z-up -> UE5 LH Z-up
    r.WorldNormalUE = normalize(float3(nZup.x, -nZup.y, nZup.z));
    r.NormalSpread  = saturate(nrmSum.a);
    r.SkyVisibility = saturate(dvSum.g);
    return r;
}
