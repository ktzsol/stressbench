// gpu.mixed pixel shader. Per fragment of the rasterised scene: (a) flat geometric normal facing the viewer, (b) the
// surface colour is a bilinear fetch from the big texel buffer, (c) a chain of `rays` inline ray queries against the
// TLAS (mirror reflection first; every hit loads its triangle, takes its geometric normal and grid uv, fetches its
// texels and folds colour and distance into a running hash), (d) one shadow ray to a fixed light, (e) `shade_iters`
// rounds of a chaotic ALU loop, (f) the output is the hash of all of it. The target is R8G8B8A8_UINT with the XOR logic
// op, so the final image is the XOR accumulation of every fragment of every frame and the host checks it bit for bit.
#include "mixed_common.hlsli"

RaytracingAccelerationStructure scene : register(t4);

struct PSIn
{
    float4 pos : SV_Position;
    float3 wpos : TEXCOORD0;
    float2 uv : TEXCOORD1;
    nointerpolation float3 nrm : TEXCOORD2;
    nointerpolation uint inst : TEXCOORD3;
};

static const float FAULT_EPS = 1.0 / 1048576.0; // 2^-20: test-only fault perturbation (see Push.fault)
static const float TAU = 6.2831853;
static const float3 LIGHT = float3(1.0, 1.5, -0.5);
static const float OFFSET = 1e-3;  // ray origin offset along the normal, per unit of object scale
static const float TMIN = 2e-4;
static const float TMAX = 60.0;

// The texture repeats TILE times around the mesh (whole numbers, so the longitude seam stays continuous): neighbouring
// pixels land many texels apart, on different cache lines, even at the largest texture.
static const float2 TILE = float2(61.0, 29.0);

// Bilinear fetch (4 texels) of the RGBA8 texel buffer at uv in turns (TILE repeats of the whole texture); wraps.
float3 sampleTex(float2 uv)
{
    uint rowlen = 1u << pc.row_log2;
    float2 t = frac(uv * TILE) * float2((float)rowlen, (float)pc.rows) - 0.5;
    float2 fl = floor(t);
    float2 f = t - fl;
    int x0 = (int)fl.x;
    int y0 = (int)fl.y;
    uint xa = (uint)x0 & (rowlen - 1u);
    uint xb = (uint)(x0 + 1) & (rowlen - 1u);
    uint ya = y0 < 0 ? pc.rows - 1u : (uint)y0;
    uint yb = (uint)(y0 + 1) >= pc.rows ? 0u : (uint)(y0 + 1);
    uint t00 = texels[(ya << pc.row_log2) + xa];
    uint t10 = texels[(ya << pc.row_log2) + xb];
    uint t01 = texels[(yb << pc.row_log2) + xa];
    uint t11 = texels[(yb << pc.row_log2) + xb];
    float3 c00 = float3(t00 & 255u, (t00 >> 8) & 255u, (t00 >> 16) & 255u);
    float3 c10 = float3(t10 & 255u, (t10 >> 8) & 255u, (t10 >> 16) & 255u);
    float3 c01 = float3(t01 & 255u, (t01 >> 8) & 255u, (t01 >> 16) & 255u);
    float3 c11 = float3(t11 & 255u, (t11 >> 8) & 255u, (t11 >> 16) & 255u);
    return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y) * (1.0 / 255.0);
}

uint foldColor(uint h, float3 c)
{
    h = lowbias32(h ^ asuint(c.x));
    h = lowbias32(h ^ asuint(c.y));
    return lowbias32(h ^ asuint(c.z));
}

[earlydepthstencil]
uint4 main(PSIn i) : SV_Target0
{
    float3 view = safeNormalize(i.wpos - EYE);
    // (a) flat geometric normal, facing the viewer.
    float3 n = i.nrm;
    n = dot(n, view) > 0.0 ? -n : n;
    // (b) surface colour.
    float3 col = sampleTex(i.uv);
    uint h = foldColor(0x9E3779B9u, col);
    if (pc.fault != 0u)
    {
        h = lowbias32(h + pc.fault);
    }

    // (c) the ray chain, starting with the mirror reflection at the fragment.
    float3 pos = i.wpos;
    float3 dir = view;
    float scale = instances[i.inst].w;
    float3 nrm = n;
    float3 mix = col;
    for (uint r = 0; r < pc.rays; r++)
    {
        dir = safeNormalize(dir - 2.0 * dot(dir, nrm) * nrm);
        RayDesc rd;
        rd.Origin = pos + nrm * (OFFSET * scale);
        rd.TMin = TMIN;
        rd.Direction = dir;
        rd.TMax = TMAX;
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        q.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, rd);
        while (q.Proceed())
        {
        }
        if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        {
            h = lowbias32(h ^ 0xFFFFFFFFu);
            break;
        }
        float t = q.CommittedRayT();
        uint inst = q.CommittedInstanceID();
        uint prim = q.CommittedPrimitiveIndex();
        float2 bary = q.CommittedTriangleBarycentrics();
        uint i0 = indices[3u * prim];
        uint i1 = indices[3u * prim + 1u];
        uint i2 = indices[3u * prim + 2u];
        float4 it = instances[inst];
        float3 p0 = vtx(i0) * it.w + it.xyz;
        float3 p1 = vtx(i1) * it.w + it.xyz;
        float3 p2 = vtx(i2) * it.w + it.xyz;
        float3 hn = safeNormalize(cross(p1 - p0, p2 - p0));
        hn = dot(hn, dir) > 0.0 ? -hn : hn;
        float2 uv0 = gridUv(i0);
        float2 uv1 = unwrapUv(gridUv(i1), uv0);
        float2 uv2 = unwrapUv(gridUv(i2), uv0);
        float2 huv = uv0 * (1.0 - bary.x - bary.y) + uv1 * bary.x + uv2 * bary.y;
        float3 hc = sampleTex(huv);
        h = foldColor(lowbias32(h ^ asuint(t) ^ (inst * 0x9E3779B1u)), hc);
        mix = mix * 0.65 + hc * 0.35;
        pos = rd.Origin + dir * t;
        nrm = hn;
        scale = it.w;
    }

    // (d) one shadow ray from the last point to the light.
    float3 so = pos + nrm * (OFFSET * scale);
    float3 toL = LIGHT - so;
    float dist = sqrt(dot(toL, toL));
    float3 sdir = safeNormalize(toL);
    float lit = 0.25;
    {
        RayDesc sd;
        sd.Origin = so;
        sd.TMin = TMIN;
        sd.Direction = sdir;
        sd.TMax = max(dist - 1e-3, TMIN * 2.0);
        RayQuery<RAY_FLAG_FORCE_OPAQUE> sq;
        sq.TraceRayInline(scene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, sd);
        while (sq.Proceed())
        {
        }
        bool blocked = sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
        h = lowbias32(h ^ (blocked ? 0x5A5A5A5Au : 0xA5A5A5A5u));
        lit += blocked ? 0.0 : 0.75 * saturate(dot(nrm, sdir));
    }

    // (e) shade_iters rounds of a bounded, non-decaying chaotic state (same kind of loop as gpu.raster's pixel shader).
    float3 p = frac(i.wpos * 0.137) * 8.0;
    float m = 0.0;
    for (uint it2 = 0; it2 < pc.shade_iters; it2++)
    {
        float mt = m * TAU;
        float3 q = p + float3(sin(p.y * 1.7 + mt), sin(p.z * 1.3 + mt), sin(p.x * 1.9 + mt));
        float hh = frac(sin(dot(q, float3(12.9898, 78.233, 37.719))) * 43758.5453);
        m = frac(m + 0.5 * hh);
        p = frac(p * 1.07 + q * 0.1) * 8.0;
    }
    h = lowbias32(h ^ asuint(m));

    // (f) the output is the hash of everything above, mixed with the shaded colour.
    float3 hf = float3((float)(h & 255u), (float)((h >> 8) & 255u), (float)((h >> 16) & 255u)) * (1.0 / 255.0);
    float3 c = saturate(mix * lit) * 0.5 + 0.5 * hf;
    return uint4(uint3(round(saturate(c) * 255.0)), 255u);
}
