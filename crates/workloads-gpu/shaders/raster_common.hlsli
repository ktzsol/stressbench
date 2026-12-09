// Shared by raster_vs.hlsl and raster_ps.hlsl (gpu.raster). Everything is derived from SV_VertexID, SV_InstanceID and
// the push constants, so the scene needs no vertex buffers and no assets. Mirrors raster.rs (push layout, scene).
struct Push
{
    uint frame;       // overwritten per frame by the host (run_gfx)
    uint objects;     // instances on the grid (the draw may use fewer instances: calibration)
    uint detail;      // torus tessellation: detail x detail quads
    uint shade_iters; // procedural ALU rounds per fragment
    uint width;
    uint height;
    uint seed;
    uint fault_round; // test-only fault hook: 0 = off; r >= 1 perturbs shading round r (1-based). Always 0 in production.
};

#ifdef __spirv__
[[vk::push_constant]] Push pc;
#else
ConstantBuffer<Push> pc : register(b0);
#endif

static const float PI = 3.14159265358979;
static const float SPACING = 3.0;

struct VSOut
{
    float4 pos : SV_Position;
    float3 wpos : TEXCOORD0;
    float3 nrm : TEXCOORD1;
    float3 albedo : TEXCOORD2;
};

uint lowbias32(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Side of the cube grid: ceil(cbrt(objects)), computed so that float error cannot make n^3 < objects.
uint gridSide()
{
    uint n = (uint)floor(pow((float)pc.objects, 1.0 / 3.0) + 0.5);
    n = max(n, 1u);
    if (n * n * n < pc.objects)
    {
        n += 1;
    }
    return n;
}

float cameraDistance(uint n)
{
    return 1.6 * (float)n * SPACING + 4.0;
}

float3 cameraEye()
{
    float d = cameraDistance(gridSide());
    float a = (float)pc.frame * 0.01;
    return float3(cos(a) * d, 0.35 * d, sin(a) * d);
}
