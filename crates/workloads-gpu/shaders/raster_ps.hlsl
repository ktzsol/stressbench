// gpu.raster pixel shader: Blinn-Phong with 4 fixed point lights plus ambient, then shade_iters rounds of procedural
// ALU work (domain-warped value-noise style) on the world position that modulate the albedo.
#include "raster_common.hlsli"

#ifdef RASTER_UINT_RT
// D3D12: logic ops need an integer render target (R8G8B8A8_UINT); same bytes as the UNORM store would write.
uint4 main(VSOut i) : SV_Target0
#else
float4 main(VSOut i) : SV_Target0
#endif
{
    float3 n = normalize(i.nrm);
    float3 vdir = normalize(cameraEye() - i.wpos);
    // Two-sided shading (no back-face culling).
    n = dot(n, vdir) < 0.0 ? -n : n;
    float side = (float)gridSide() * SPACING;
    float3 lpos[4] = { float3(1, 1, 1) * side, float3(-1, 0.5, 1) * side, float3(0.5, -1, -1) * side, float3(0, 1.5, 0) * side };
    float3 lcol[4] = { float3(1.0, 0.9, 0.8), float3(0.4, 0.5, 1.0), float3(0.8, 0.3, 0.3), float3(0.6, 0.9, 0.6) };

    float3 lit = float3(0.12, 0.12, 0.15);
    float3 spec = float3(0, 0, 0);
    [unroll] for (uint k = 0; k < 4; k++)
    {
        float3 ld = lpos[k] - i.wpos;
        float att = 1.0 / (1.0 + dot(ld, ld) / (side * side));
        ld = normalize(ld);
        float3 hv = normalize(ld + vdir);
        lit += lcol[k] * max(dot(n, ld), 0.0) * att;
        spec += lcol[k] * pow(max(dot(n, hv), 0.0), 48.0) * att;
    }

    float3 p = i.wpos * 0.7;
    float m = 0.0;
    float amp = 0.5;
    for (uint it = 0; it < pc.shade_iters; it++)
    {
        float3 q = p + float3(sin(p.y * 1.7 + m), sin(p.z * 1.3 + m), sin(p.x * 1.9 + m));
        m += amp * frac(sin(dot(q, float3(12.9898, 78.233, 37.719))) * 43758.5453);
        amp *= 0.93;
        p = p * 1.07 + q * 0.1;
    }
    float tex = lerp(0.7, 1.3, frac(m));
    float3 c = i.albedo * lit * tex + spec * 0.4;
#ifdef RASTER_UINT_RT
    return uint4(uint3(round(saturate(c) * 255.0)), 255u);
#else
    return float4(saturate(c), 1.0);
#endif
}
