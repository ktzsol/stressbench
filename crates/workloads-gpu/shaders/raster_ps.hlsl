// gpu.raster pixel shader: Blinn-Phong with 4 fixed point lights plus ambient, then shade_iters rounds of procedural
// ALU work (domain-warped value-noise style) on the world position. The rounds evolve a bounded chaotic state (no
// decay) whose final value sets a quarter of every covered pixel's colour, so a fault in any round changes the
// checked image.
#include "raster_common.hlsli"

static const float FAULT_EPS = 1.0 / 1048576.0; // 2^-20: test-only fault perturbation (see Push.fault_round)
static const float TAU = 6.2831853;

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

    // shade_iters rounds of a bounded, non-decaying chaotic state: m carries a perturbation forward additively (mod 1)
    // and p expands it (x8.56 per round), so nothing decays and a fault in any round changes the final m.
    float3 p = frac(i.wpos * 0.137) * 8.0; // bounded state in [0, 8)
    float m = 0.0;                         // wrapped accumulator in [0, 1)
    for (uint it = 0; it < pc.shade_iters; it++)
    {
        float mt = m * TAU;
        float3 q = p + float3(sin(p.y * 1.7 + mt), sin(p.z * 1.3 + mt), sin(p.x * 1.9 + mt));
        float h = frac(sin(dot(q, float3(12.9898, 78.233, 37.719))) * 43758.5453);
        float f = (it + 1 == pc.fault_round) ? FAULT_EPS : 0.0;
        m = frac(m + 0.5 * h + f);
        p = frac(p * 1.07 + q * 0.1) * 8.0;
    }
    // Integer hash of m's bits: any bit change of m changes hf, so every round reaches the checked colour.
    float hf = (float)(lowbias32(asuint(m)) >> 8) * (1.0 / 16777216.0);
    float3 c = saturate(i.albedo * lit + spec * 0.4) * 0.75 + 0.25 * hf;
#ifdef RASTER_UINT_RT
    return uint4(uint3(round(saturate(c) * 255.0)), 255u);
#else
    return float4(saturate(c), 1.0);
#endif
}
