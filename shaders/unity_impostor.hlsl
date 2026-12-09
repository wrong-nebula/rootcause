// Rootcause Hemi-Octahedral Depth-Parallax Impostor Shader — Unity URP / HDRP HLSL
// Contract: rootcause_manifest.json + *.impostor.json (albedo_coverage, normal_spread, depth_skyvis)
// Coordinate convention: Unity Y-up LH meters <-> Rootcause Z-up RH meters.

#ifndef ROOTCAUSE_UNITY_IMPOSTOR_INCLUDED
#define ROOTCAUSE_UNITY_IMPOSTOR_INCLUDED

float2 RootcauseDirToHemiOct(float3 d) {
    d.z = max(d.z, 0.0);
    d = normalize(d + float3(0.0, 0.0, 1e-5));
    float2 oct = d.xy / (abs(d.x) + abs(d.y) + abs(d.z));
    return saturate(float2(oct.x + oct.y, oct.x - oct.y) * 0.5 + 0.5);
}

float3 RootcauseHemiOctToDir(float2 uv) {
    float2 p = uv * 2.0 - 1.0;
    float2 o = float2(0.5 * (p.x + p.y), 0.5 * (p.x - p.y));
    return normalize(float3(o, max(0.0, 1.0 - abs(o.x) - abs(o.y))));
}

// Unpack GTA6 8-strip band [0..7] from uint2 -> (left01, right01)
float2 RootcauseUnpackStrip8(uint2 packed, uint band) {
    uint word = (band < 4u) ? packed.x : packed.y;
    uint b = (word >> ((band & 3u) * 8u)) & 0xFFu;
    return float2(float(b & 0x0Fu), float((b >> 4u) & 0x0Fu)) / 15.0;
}

// Tangram 6+1 (Omid Saadat 2026): 896-row LUT row selector & 2..6-tri trapezoid / 1-tri Far1 vertex decoder
int RootcauseSelectTangramRow(float3 dZup, float distOverR) {
    if (distOverR < 2.35 || dZup.z < -0.205) return -1;
    bool isNear = distOverR < 6.0;
    float2 uv = RootcauseDirToHemiOct(dZup);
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

float2 RootcauseDecodeTangram6(Texture2D<uint4> lutTex, int row, int band, int corner, float guard) {
    if (row < 0) return (band > 0) ? float2(0.0, 0.0) : float2((corner == 1 || corner == 2) ? 1.0 : 0.0, (corner >= 2) ? 1.0 : 0.0);
    float4 y = float4(lutTex.Load(int3(0, row, 0))) * (1.0 / 255.0);
    if (y.w <= 0.0) return (band > 0) ? float2(0.0, 0.0) : float2((corner == 1 || corner == 2) ? 1.0 : 0.0, (corner >= 2) ? 1.0 : 0.0);
    y = y * 1.5 - 0.25;
    float4 e = float4(lutTex.Load(int3(band + 1, row, 0))) * (1.5 / 255.0) - 0.25;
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

float2 RootcauseDecodeFar1(Texture2D<uint4> lutTex, int row, int corner) {
    if (row < 0) return float2((corner == 1 || corner == 2) ? 1.0 : 0.0, (corner >= 2) ? 1.0 : 0.0);
    float4 ab = float4(lutTex.Load(int3(4, row, 0))) * (3.5 / 255.0) - 1.25;
    float4 cv = float4(lutTex.Load(int3(5, row, 0))) * (1.0 / 255.0);
    if (cv.z <= 0.0) return float2((corner == 1 || corner == 2) ? 1.0 : 0.0, (corner >= 2) ? 1.0 : 0.0);
    float2 C = cv.xy * 3.5 - 1.25;
    return (corner == 0) ? ab.xy : ((corner == 1) ? ab.zw : C);
}

void RootcauseSampleView(
    Texture2D albedoTex, Texture2D normalTex, Texture2D depthVisTex, SamplerState samp,
    float gridSide, float parallaxScale, float2 cell, float2 localUv, float2 ddxUv, float2 ddyUv,
    float3 viewZup, out float4 alb, out float4 nrm, out float2 dv
) {
    float invG = 1.0 / gridSide;
    float2 baseUv = (cell + clamp(localUv, 0.002, 0.998)) * invG;
    float depth = depthVisTex.SampleGrad(samp, baseUv, ddxUv, ddyUv).r;
    float3 cellDir = RootcauseHemiOctToDir(cell / max(gridSide - 1.0, 1.0));
    float2 paraUv = clamp(localUv + (viewZup - cellDir).xy * (0.5 - depth) * parallaxScale, 0.002, 0.998);
    float2 finalUv = (cell + paraUv) * invG;
    alb = albedoTex.SampleGrad(samp, finalUv, ddxUv, ddyUv);
    nrm = normalTex.SampleGrad(samp, finalUv, ddxUv, ddyUv);
    dv  = depthVisTex.SampleGrad(samp, finalUv, ddxUv, ddyUv).rg;
}

// Evaluate 3-view blended hemi-octahedral impostor in Unity ShaderGraph Custom Function node.
void RootcauseEvalImpostor_float(
    Texture2D AlbedoAtlas, Texture2D NormalAtlas, Texture2D DepthVisAtlas, SamplerState LinearSamp,
    float GridSide, float AlphaCutoff, float ParallaxScale, float2 LocalUv, float3 ViewDirUnityWS,
    out float3 OutAlbedo, out float OutAlpha, out float3 OutNormalUnityWS, out float OutNormalSpread, out float OutSkyVis
) {
    // Unity Y-up LH -> Rootcause Z-up RH
    float3 viewZup = normalize(float3(ViewDirUnityWS.x, ViewDirUnityWS.z, ViewDirUnityWS.y));
    float2 oct = RootcauseDirToHemiOct(viewZup) * (GridSide - 1.0);
    float2 c0 = floor(oct);
    float2 f = frac(oct);
    float2 c1 = min(c0 + (f.x > f.y ? float2(1.0, 0.0) : float2(0.0, 1.0)), float2(GridSide - 1.0));
    float2 c2 = min(c0 + float2(1.0, 1.0), float2(GridSide - 1.0));
    float w2 = min(f.x, f.y);
    float w1 = abs(f.x - f.y);
    float w0 = 1.0 - w1 - w2;

    float invG = 1.0 / GridSide;
    float2 ddxUv = ddx(LocalUv) * invG;
    float2 ddyUv = ddy(LocalUv) * invG;

    float4 a0, a1, a2, n0, n1, n2;
    float2 d0, d1, d2;
    RootcauseSampleView(AlbedoAtlas, NormalAtlas, DepthVisAtlas, LinearSamp, GridSide, ParallaxScale, c0, LocalUv, ddxUv, ddyUv, viewZup, a0, n0, d0);
    RootcauseSampleView(AlbedoAtlas, NormalAtlas, DepthVisAtlas, LinearSamp, GridSide, ParallaxScale, c1, LocalUv, ddxUv, ddyUv, viewZup, a1, n1, d1);
    RootcauseSampleView(AlbedoAtlas, NormalAtlas, DepthVisAtlas, LinearSamp, GridSide, ParallaxScale, c2, LocalUv, ddxUv, ddyUv, viewZup, a2, n2, d2);

    float4 alb = a0 * w0 + a1 * w1 + a2 * w2;
    float4 nrm = n0 * w0 + n1 * w1 + n2 * w2;
    float2 dv  = d0 * w0 + d1 * w1 + d2 * w2;

    float3 nZup = normalize(nrm.rgb * 2.0 - 1.0);
    OutAlbedo = alb.rgb;
    OutAlpha = alb.a;
    // Rootcause Z-up RH -> Unity Y-up LH
    OutNormalUnityWS = normalize(float3(nZup.x, nZup.z, nZup.y));
    OutNormalSpread = saturate(nrm.a);
    OutSkyVis = saturate(dv.g);
    clip(OutAlpha - AlphaCutoff);
}

#endif
