// gpu.raster vertex shader: per instance a torus (R = 1, r = 0.35) tessellated detail x detail quads, 6 vertices per quad;
// instances on a cube grid, each spinning around its own hashed axis; the camera orbits the grid centre.
#include "raster_common.hlsli"

static const float2 CORNER[6] = { float2(0, 0), float2(1, 0), float2(0, 1), float2(0, 1), float2(1, 0), float2(1, 1) };

VSOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    uint d = pc.detail;
    uint q = vid / 6u;
    float2 c = CORNER[vid % 6u];
    uint i = q % d;
    uint j = q / d;
    float u = ((float)i + c.x) / (float)d * 2.0 * PI;
    float v = ((float)j + c.y) / (float)d * 2.0 * PI;
    float cu = cos(u), su = sin(u), cv = cos(v), sv = sin(v);
    float3 local = float3((1.0 + 0.35 * cv) * cu, (1.0 + 0.35 * cv) * su, 0.35 * sv);
    float3 nlocal = float3(cv * cu, cv * su, sv);

    // Per-instance spin: axis and phase from the instance hash.
    uint h = lowbias32(pc.seed ^ iid);
    float3 axis = float3((float)(h & 255u) / 127.5 - 1.0, (float)((h >> 8) & 255u) / 127.5 - 1.0,
                         (float)((h >> 16) & 255u) / 127.5 - 1.0) + float3(0.001, 0.002, 0.003);
    axis = normalize(axis);
    float angle = (float)(h >> 24) / 255.0 * 2.0 * PI + (float)pc.frame * 0.03;
    float ca = cos(angle), sa = sin(angle);
    // Rodrigues rotation.
    float3 p = local * ca + cross(axis, local) * sa + axis * dot(axis, local) * (1.0 - ca);
    float3 n = nlocal * ca + cross(axis, nlocal) * sa + axis * dot(axis, nlocal) * (1.0 - ca);

    uint side = gridSide();
    uint gx = iid % side;
    uint gy = (iid / side) % side;
    uint gz = iid / (side * side);
    float3 centre = (float3((float)gx, (float)gy, (float)gz) - 0.5 * (float)(side - 1u)) * SPACING;
    float3 world = p + centre;

    // Camera orbiting the grid centre, looking at the origin.
    float3 eye = cameraEye();
    float3 f = normalize(-eye);
    float3 r = normalize(cross(f, float3(0, 1, 0)));
    float3 up = cross(r, f);
    float3 rel = world - eye;
    float vx = dot(r, rel), vy = dot(up, rel), vz = dot(f, rel);
    float dist = cameraDistance(side);
    float nearZ = 0.1;
    float farZ = 4.0 * dist;
    float focal = 1.0 / tan(radians(60.0) * 0.5);
    float aspect = (float)pc.width / (float)pc.height;

    VSOut o;
    o.pos = float4(vx * focal / aspect, -vy * focal, farZ / (farZ - nearZ) * (vz - nearZ), vz);
    o.wpos = world;
    o.nrm = n;
    uint ha = lowbias32(h ^ 0x9E3779B9u);
    o.albedo = float3((float)(ha & 255u), (float)((ha >> 8) & 255u), (float)((ha >> 16) & 255u)) / 255.0 * 0.8 + 0.2;
    return o;
}
