// Shared by mixed_vs.hlsl and mixed_ps.hlsl (gpu.mixed). One 3D scene that is rasterised and, in the same pixel shader,
// ray traced and shaded from geometry, BVH and texture data in VRAM. Mirrors mixed.rs (push layout, scene, buffers).
//
// D3D12 only. Registers follow the `Bind` convention of backend.rs: bound buffer i -> SRV t<i> (root descriptor), the TLAS
// after the buffers -> t4, push constants -> CBV b0 (root constants).
struct Push
{
    uint frame;       // overwritten per frame by the host (run_gfx)
    uint objects;     // instances drawn (the draw may use fewer: calibration)
    uint detail;      // the mesh is a detail x detail vertex grid
    uint shade_iters; // procedural ALU rounds per fragment
    uint width;
    uint height;
    uint rays;        // ray-chain length per fragment
    uint fault;       // test-only fault hook: 0 = off. Always 0 in production.
    uint row_log2;    // texel row length = 1 << row_log2 texels
    uint rows;        // texel rows
};

ConstantBuffer<Push> pc : register(b0);

StructuredBuffer<uint> indices : register(t0);    // 3 per triangle
StructuredBuffer<float> vertices : register(t1);  // xyz per vertex
StructuredBuffer<float4> instances : register(t2); // xyz = offset, w = uniform scale (same values as in the TLAS)
StructuredBuffer<uint> texels : register(t3);     // RGBA8 words, row-major, power-of-two row length

static const float PI = 3.14159265358979;
// The camera sits inside the room (instance 0, scale 10) and turns with the frame index.
static const float3 EYE = float3(0.0, 0.3, 0.0);

uint lowbias32(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Never returns NaN: a (near) zero vector becomes +Y.
float3 safeNormalize(float3 v)
{
    float l2 = dot(v, v);
    return l2 > 1e-30 ? v * rsqrt(l2) : float3(0.0, 1.0, 0.0);
}

float3 vtx(uint v)
{
    return float3(vertices[3u * v], vertices[3u * v + 1u], vertices[3u * v + 2u]);
}

// Grid position of vertex v as a texture coordinate: column / detail, row / detail.
float2 gridUv(uint v)
{
    uint d = pc.detail;
    uint row = v / d;
    uint col = v - row * d;
    return float2((float)col, (float)row) / (float)d;
}

// uv shifted by a whole turn in u so that it lies within half a turn of ref (a triangle across the longitude seam).
float2 unwrapUv(float2 uv, float2 ref)
{
    float du = uv.x - ref.x;
    uv.x += du > 0.5 ? -1.0 : (du < -0.5 ? 1.0 : 0.0);
    return uv;
}
