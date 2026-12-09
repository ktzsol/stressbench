// gpu.ray visible-mode display kernel (never timed, never checked): one orthographic primary ray per pixel through the
// same TLAS and camera as rt_trace.hlsl, shaded for the window: the hit torus is lit by one directional light that
// circles with `frame`, with one shadow ray towards the light (RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH), a per-instance
// albedo and a small specular highlight; a miss is a dark vertical gradient. Writes one RGBA8 word per pixel (R = low
// byte, A = 255) at pixels[py * pitch + px], the row pitch of rt.rs (a multiple of 64 words = 256 bytes) so the frame
// can be copied as a texture. Grid-stride over the pixels like rt_trace.hlsl (host passes threads = groups_x * 64; the
// step uses max(threads, 1) so a zero word can never hang the GPU). Mirrors rt.rs (push layout, scene).
struct Push
{
    uint width;
    uint height;
    uint pitch;    // words per output row
    uint threads;  // threads in the dispatch (groups * 64)
    float ext_x;   // world extent covered by the image horizontally
    float ext_y;
    uint frame;    // animation step: the light angle is frame * 0.05
    uint pad;
};

#ifdef __spirv__
[[vk::push_constant]] Push pc;
#else
ConstantBuffer<Push> pc : register(b0);
#endif
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> pixels : register(u0);
[[vk::binding(1, 0)]] RaytracingAccelerationStructure scene : register(t1);

static const float MAJOR_R = 1.0; // torus major radius, rt.rs MAJOR_R

uint lowbias32(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

uint packRgb(float3 c)
{
    const uint3 b = uint3(round(saturate(c) * 255.0));
    return b.x | (b.y << 8) | (b.z << 16) | 0xFF000000u;
}

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint total = pc.width * pc.height;
    const uint step = max(pc.threads, 1u);
    const float a = (float)pc.frame * 0.05;
    const float3 light = normalize(float3(cos(a), sin(a), 1.2));
    for (uint idx = tid.x; idx < total; idx += step)
    {
        const uint px = idx % pc.width;
        const uint py = idx / pc.width;
        const float3 origin =
            float3(((px + 0.5) / pc.width - 0.5) * pc.ext_x, (0.5 - (py + 0.5) / pc.height) * pc.ext_y, 10.0);
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        RayDesc rd;
        rd.Origin = origin;
        rd.TMin = 0.0;
        rd.Direction = float3(0.0, 0.0, -1.0);
        rd.TMax = 1e4;
        q.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, rd);
        while (q.Proceed())
        {
        }
        float3 colour;
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            const float t = q.CommittedRayT();
            // Object-space hit point and torus normal (axis Z, major radius 1): the surface normal points from the
            // nearest point of the core circle to the hit point.
            const float3 po = q.CommittedObjectRayOrigin() + t * q.CommittedObjectRayDirection();
            const float2 ring = (dot(po.xy, po.xy) > 1e-12) ? normalize(po.xy) : float2(1.0, 0.0);
            const float3 no = normalize(po - float3(ring * MAJOR_R, 0.0));
            // The instance transforms are rotations plus translations, so the 3x3 part maps normals too.
            const float3x3 rot = (float3x3)q.CommittedObjectToWorld3x4();
            float3 n = normalize(mul(rot, no));
            // Two-sided: face the camera (looking down -Z, so the camera direction is +Z).
            n = (n.z < 0.0) ? -n : n;
            const float3 p = origin + t * rd.Direction;

            RayQuery<RAY_FLAG_FORCE_OPAQUE> sq;
            RayDesc sd;
            sd.Origin = p + n * 1e-3;
            sd.TMin = 0.0;
            sd.Direction = light;
            sd.TMax = 1e4;
            sq.TraceRayInline(scene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, sd);
            while (sq.Proceed())
            {
            }
            const bool shadowed = sq.CommittedStatus() != COMMITTED_NOTHING;

            const uint hc = lowbias32(q.CommittedInstanceID() ^ 0x9E3779B9u);
            const float3 albedo = 0.2 + 0.8 * float3(hc & 255u, (hc >> 8) & 255u, (hc >> 16) & 255u) * (1.0 / 255.0);
            float diffuse = max(dot(n, light), 0.0);
            diffuse = shadowed ? diffuse * 0.3 : diffuse;
            const float spec = pow(max(dot(n, normalize(light + float3(0.0, 0.0, 1.0))), 0.0), 32.0);
            colour = albedo * (0.12 + diffuse) + 0.3 * spec;
        }
        else
        {
            colour = float3(0.05, 0.06, 0.09 + 0.06 * (float)py / (float)pc.height);
        }
        pixels[py * pc.pitch + px] = packRgb(colour);
    }
}
