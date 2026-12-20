// gpu.mixed vertex shader: vertex pulling. SV_VertexID -> triangle and corner -> index -> position (t0, t1), instance
// transform (t2) by SV_InstanceID, perspective camera inside the room that turns with the frame index. All three
// vertices of the triangle are read so the flat geometric normal and the unwrapped grid uv come out of the shader.
#include "mixed_common.hlsli"

struct VSOut
{
    float4 pos : SV_Position;
    float3 wpos : TEXCOORD0;
    float2 uv : TEXCOORD1;
    nointerpolation float3 nrm : TEXCOORD2;
    nointerpolation uint inst : TEXCOORD3;
};

VSOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    uint tri = vid / 3u;
    uint corner = vid - tri * 3u;
    uint i0 = indices[3u * tri];
    uint i1 = indices[3u * tri + 1u];
    uint i2 = indices[3u * tri + 2u];
    float4 inst = instances[iid];
    float3 p0 = vtx(i0) * inst.w + inst.xyz;
    float3 p1 = vtx(i1) * inst.w + inst.xyz;
    float3 p2 = vtx(i2) * inst.w + inst.xyz;
    uint ic = corner == 0u ? i0 : (corner == 1u ? i1 : i2);
    float3 world = corner == 0u ? p0 : (corner == 1u ? p1 : p2);
    float2 uv = unwrapUv(gridUv(ic), gridUv(i0));

    // Camera: yaw turns with the frame, a slow pitch nod; looks from EYE.
    float yaw = (float)pc.frame * 0.01;
    float pitch = 0.2 * sin((float)pc.frame * 0.003);
    float3 f = float3(cos(pitch) * sin(yaw), sin(pitch), cos(pitch) * cos(yaw));
    float3 r = safeNormalize(cross(f, float3(0, 1, 0)));
    float3 up = cross(r, f);
    float3 rel = world - EYE;
    float vx = dot(r, rel), vy = dot(up, rel), vz = dot(f, rel);
    float nearZ = 0.05;
    float farZ = 40.0;
    float focal = 1.0 / tan(radians(70.0) * 0.5);
    float aspect = (float)pc.width / (float)pc.height;

    VSOut o;
    o.pos = float4(vx * focal / aspect, -vy * focal, farZ / (farZ - nearZ) * (vz - nearZ), vz);
    o.wpos = world;
    o.uv = uv;
    o.nrm = safeNormalize(cross(p1 - p0, p2 - p0));
    o.inst = iid;
    return o;
}
