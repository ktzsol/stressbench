// gpu.ray ray-query kernel: grid-stride over pixels: thread t processes pixels t*stride + k*threads*stride (stride 1 for
// full frames; calibration samples every `stride`-th pixel). The host passes threads = groups_x*64 (groups are capped by
// the device's per-dimension limit, e.g. 65,535 on D3D12), so each pixel is processed by exactly one thread per dispatch.
// The step uses max(threads, 1) so a zero word can never hang the GPU. An orthographic
// camera looks down -Z over the instanced torus grid (rt.rs builds the TLAS); each pixel issues exactly `rays` inline
// ray queries: the primary ray, then secondary rays that start where the previous one ended (hit point or a far miss
// point) in a direction derived from the running hash. The hash folds every hit (instance, primitive, t), so any wrong
// traversal result changes the pixel word. Each dispatch chains from the previous dispatch's output word, which makes
// the rays of every frame data dependent. Mirrors rt.rs (push layout, scene).
struct Push
{
    uint width;
    uint height;
    uint rays;     // rays per pixel per frame, including the primary
    uint threads;  // threads in the dispatch (groups * 64)
    float ext_x;   // world extent covered by the image horizontally
    float ext_y;
    uint stride;   // pixel stride: thread t starts at pixel t * stride
    uint flags;    // bit0: count primary hits into stats[0]
};

#ifdef __spirv__
[[vk::push_constant]] Push pc;
#else
ConstantBuffer<Push> pc : register(b0);
#endif
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> frame : register(u0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> stats : register(u1);
[[vk::binding(2, 0)]] RaytracingAccelerationStructure scene : register(t2);

static const float TWO_PI = 6.28318530717959;

uint lowbias32(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint total = pc.width * pc.height;
    const uint step = max(pc.threads, 1u) * pc.stride;
    for (uint idx = tid.x * pc.stride; idx < total; idx += step)
    {
        const uint px = idx % pc.width;
        const uint py = idx / pc.width;
        float3 origin = float3(((px + 0.5) / pc.width - 0.5) * pc.ext_x, (0.5 - (py + 0.5) / pc.height) * pc.ext_y, 10.0);
        float3 dir = float3(0.0, 0.0, -1.0);
        uint h = frame[idx];
        for (uint r = 0; r < pc.rays; r++)
        {
            RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
            RayDesc rd;
            rd.Origin = origin;
            rd.TMin = (r == 0) ? 0.0 : 1e-3;
            rd.Direction = dir;
            rd.TMax = 1e4;
            q.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, rd);
            while (q.Proceed())
            {
            }
            float3 p;
            if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
            {
                const float t = q.CommittedRayT();
                const uint inst = q.CommittedInstanceID();
                const uint prim = q.CommittedPrimitiveIndex();
                h = lowbias32(h ^ (inst * 0x9E3779B1u) ^ (prim * 0x85EBCA77u) ^ asuint(t));
                p = origin + t * dir;
                if (r == 0 && (pc.flags & 1u) != 0)
                {
                    uint prev;
                    InterlockedAdd(stats[0], 1, prev);
                }
            }
            else
            {
                h = lowbias32(h ^ 0xFFFFFFFFu);
                p = origin + 12.0 * dir;
            }
            // Next direction: a unit vector from the hash bits (z uniform in [-1, 1], phi in [0, 2 pi)).
            const uint b = lowbias32(h + (r + 1) * 0x9E3779B1u);
            const float z = (b & 0xFFFFu) * (2.0 / 65535.0) - 1.0;
            const float phi = (b >> 16) * (TWO_PI / 65536.0);
            const float s = sqrt(max(0.0, 1.0 - z * z));
            dir = float3(s * cos(phi), s * sin(phi), z);
            origin = p;
        }
        frame[idx] = h;
    }
}
