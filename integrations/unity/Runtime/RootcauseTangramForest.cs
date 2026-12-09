// Rootcause — Unity URP / HDRP GPU-Instanced Tangram 6+1 + Far1 Forest Renderer
// Contract: *.impostor.json + *_tangram_lut.bin (6x896 RGBA8UI, 21,504 B) + *_instances.json (target="unity", Y-up LH)

using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

namespace Rootcause.Unity
{
    [Serializable]
    public class RootcauseEcoInstance
    {
        public uint id;
        public string species;
        public float[] position_m;
        public float yaw_deg;
        public float scale;
    }

    [Serializable]
    public class RootcauseEcoDocument
    {
        public List<RootcauseEcoInstance> instances;
    }

    /// <summary>
    /// Renders Rootcause ecological scatter instances with automatic screen-height
    /// Tangram 6+1 (<=6 tris) / Far1 (1 tri below 18 px) batching using Graphics.DrawMeshInstanced.
    /// </summary>
    public class RootcauseTangramForest : MonoBehaviour
    {
        [Header("Rootcause Export Paths (StreamingAssets or Project-Relative)")]
        [Tooltip("Optional 32-byte/instance .rcsi streaming binary (preferred over JSON for 100k+ biome forests)")]
        public string rcsiBinaryPath = "rootcause_out/world.rcsi";
        public string instancesJsonPath = "rootcause_out/forest_instances.json";
        public string tangramLutBinPath = "rootcause_out/pine_tangram_lut.bin";

        [Header("Impostor & SmartImposter Materials (unity_impostor.hlsl / smart_impostor_rt.hlsl)")]
        public Material tangramMaterial;
        public float boundsRadius = 7.2f;
        public float far1PixelThreshold = 18.0f;
        public float smartImposterHandoffM = 55.0f;
        public float weatherSnowLoad = 0.0f;

        private Mesh _tangram6Mesh;
        private Mesh _far1Mesh;
        private Texture2D _lutTex;
        private Matrix4x4[] _allMatrices = Array.Empty<Matrix4x4>();
        private readonly List<Matrix4x4> _nearBatch = new List<Matrix4x4>(1023);
        private readonly List<Matrix4x4> _farBatch = new List<Matrix4x4>(1023);
        private MaterialPropertyBlock _mpbTangram;
        private MaterialPropertyBlock _mpbFar1;

        private void Start()
        {
            _tangram6Mesh = BuildPatchMesh(bands: 3);
            _far1Mesh = BuildPatchMesh(bands: 1);
            _mpbTangram = new MaterialPropertyBlock();
            _mpbFar1 = new MaterialPropertyBlock();
            _mpbTangram.SetFloat("_UseFar1", 0.0f);
            _mpbFar1.SetFloat("_UseFar1", 1.0f);

            LoadTangramLut();
            LoadInstances();
        }

        private void LoadTangramLut()
        {
            if (!File.Exists(tangramLutBinPath)) return;
            byte[] bytes = File.ReadAllBytes(tangramLutBinPath);
            if (bytes.Length != 6 * 896 * 4)
            {
                Debug.LogError($"RootcauseTangramForest: expected 21,504-byte LUT, got {bytes.Length}");
                return;
            }
            _lutTex = new Texture2D(6, 896, TextureFormat.RGBA32, mipChain: false, linear: true);
            _lutTex.filterMode = FilterMode.Point;
            _lutTex.wrapMode = TextureWrapMode.Clamp;
            _lutTex.LoadRawTextureData(bytes);
            _lutTex.Apply(updateMipmaps: false, makeNoLongerReadable: true);
            if (tangramMaterial != null)
            {
                tangramMaterial.SetTexture("_TangramLut", _lutTex);
                tangramMaterial.SetFloat("_BoundsRadius", boundsRadius);
            }
        }

        private void LoadInstances()
        {
            if (!string.IsNullOrEmpty(rcsiBinaryPath) && File.Exists(rcsiBinaryPath))
            {
                if (LoadRcsiBinary(File.ReadAllBytes(rcsiBinaryPath))) return;
            }
            if (!File.Exists(instancesJsonPath)) return;
            var doc = JsonUtility.FromJson<RootcauseEcoDocument>(File.ReadAllText(instancesJsonPath));
            if (doc?.instances == null) return;

            _allMatrices = new Matrix4x4[doc.instances.Count];
            for (int i = 0; i < doc.instances.Count; i++)
            {
                var inst = doc.instances[i];
                var pos = new Vector3(inst.position_m[0], inst.position_m[1], inst.position_m[2]);
                var rot = Quaternion.Euler(0.0f, inst.yaw_deg, 0.0f);
                var scl = Vector3.one * Mathf.Max(0.1f, inst.scale);
                _allMatrices[i] = Matrix4x4.TRS(pos, rot, scl);
            }
        }

        /// <summary>
        /// Decodes a compact 32-byte/instance Rootcause Streaming Instance (.rcsi) binary file
        /// (Z-up meters -> Unity Y-up LH) and extracts SmartImposter handoff & snow load metadata.
        /// </summary>
        public bool LoadRcsiBinary(byte[] bytes)
        {
            if (bytes == null || bytes.Length < 32) return false;
            if (bytes[0] != (byte)'R' || bytes[1] != (byte)'C' || bytes[2] != (byte)'S' || bytes[3] != (byte)'I')
                return false;
            uint count = BitConverter.ToUInt32(bytes, 8);
            smartImposterHandoffM = BitConverter.ToSingle(bytes, 16);
            weatherSnowLoad = BitConverter.ToSingle(bytes, 20);
            int maxAvail = (bytes.Length - 32) / 32;
            int n = (int)Math.Min(count, (uint)maxAvail);
            _allMatrices = new Matrix4x4[n];
            for (int i = 0; i < n; i++)
            {
                int o = 32 + i * 32;
                float x = BitConverter.ToSingle(bytes, o);
                float y = BitConverter.ToSingle(bytes, o + 4);
                float z = BitConverter.ToSingle(bytes, o + 8);
                uint yawScale = BitConverter.ToUInt32(bytes, o + 12);
                float yawDeg = (yawScale & 0xFFFF) / 65535.0f * 360.0f;
                float sc = Mathf.Max(0.1f, ((yawScale >> 16) & 0xFFFF) / 1024.0f);
                // Canonical Z-up RH -> Unity Y-up LH: (x, z, y)
                _allMatrices[i] = Matrix4x4.TRS(new Vector3(x, z, y), Quaternion.Euler(0.0f, -yawDeg, 0.0f), Vector3.one * sc);
            }
            return n > 0;
        }

        private void Update()
        {
            if (tangramMaterial == null || _allMatrices.Length == 0) return;
            var cam = Camera.main;
            if (cam == null) return;

            float projY = cam.projectionMatrix.m11;
            float vpH = cam.pixelHeight;
            Vector3 camPos = cam.transform.position;

            _nearBatch.Clear();
            _farBatch.Clear();

            for (int i = 0; i < _allMatrices.Length; i++)
            {
                Vector3 pos = _allMatrices[i].GetColumn(3);
                float scale = _allMatrices[i].lossyScale.y;
                float dist = Mathf.Max(0.5f, Vector3.Distance(camPos, pos));
                float pxH = (2.0f * boundsRadius * scale * projY * vpH * 0.5f) / dist;

                if (pxH < far1PixelThreshold)
                {
                    _farBatch.Add(_allMatrices[i]);
                    if (_farBatch.Count == 1023) Flush(_far1Mesh, _farBatch, _mpbFar1);
                }
                else
                {
                    _nearBatch.Add(_allMatrices[i]);
                    if (_nearBatch.Count == 1023) Flush(_tangram6Mesh, _nearBatch, _mpbTangram);
                }
            }
            if (_nearBatch.Count > 0) Flush(_tangram6Mesh, _nearBatch, _mpbTangram);
            if (_farBatch.Count > 0) Flush(_far1Mesh, _farBatch, _mpbFar1);
        }

        private void Flush(Mesh mesh, List<Matrix4x4> batch, MaterialPropertyBlock mpb)
        {
            Graphics.DrawMeshInstanced(mesh, 0, tangramMaterial, batch, mpb);
            batch.Clear();
        }

        private static Mesh BuildPatchMesh(int bands)
        {
            var mesh = new Mesh { name = bands == 1 ? "RootcauseFar1" : "RootcauseTangram6" };
            var verts = new Vector3[bands * 4];
            var uv2 = new Vector2[bands * 4];
            var tris = new int[bands * 6];
            for (int b = 0; b < bands; b++)
            {
                for (int c = 0; c < 4; c++)
                {
                    int vi = b * 4 + c;
                    verts[vi] = new Vector3((c == 1 || c == 2) ? 0.5f : -0.5f, (c >= 2) ? 0.5f : -0.5f, 0.0f);
                    uv2[vi] = new Vector2(b, c);
                }
                int bi = b * 6, bv = b * 4;
                tris[bi] = bv; tris[bi + 1] = bv + 1; tris[bi + 2] = bv + 2;
                tris[bi + 3] = bv; tris[bi + 4] = bv + 2; tris[bi + 5] = bv + 3;
            }
            mesh.vertices = verts;
            mesh.uv2 = uv2;
            mesh.triangles = tris;
            mesh.bounds = new Bounds(Vector3.zero, Vector3.one * 32.0f);
            return mesh;
        }
    }
}
