// Generic GPU-side check: bitwise u32 compare of `got` against `expected` over n words, with an error report.
// report[0] = exact mismatch count (atomic); report[1..4] reserved; report[4 + 3*slot ..] = {index, got, expected} for
// the first max_records mismatches by atomic arrival order (NOT the lowest indices; the host sorts what it gets).
// Bitwise compare, so NaN-safe on float data. Grid-stride loop; the host dispatches exactly once, so every index is
// visited by exactly one thread. Overflow-safe because n <= 2^30 and stride <= 2^31.
struct P
{
    uint n;
    uint max_records;
    uint stride;
    uint _pad;
};

[[vk::binding(0, 0)]] StructuredBuffer<uint> got : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> expected : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> report : register(u2);
#ifdef __spirv__
[[vk::push_constant]] P pc;
#else
ConstantBuffer<P> pc : register(b0);
#endif

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    for (uint i = id.x; i < pc.n; i += pc.stride)
    {
        uint g = got[i];
        uint e = expected[i];
        if (g != e)
        {
            uint slot;
            InterlockedAdd(report[0], 1u, slot);
            if (slot < pc.max_records)
            {
                uint b = 4u + 3u * slot;
                report[b] = i;
                report[b + 1] = g;
                report[b + 2] = e;
            }
        }
    }
}
