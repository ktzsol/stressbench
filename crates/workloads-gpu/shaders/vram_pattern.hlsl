// VRAM pattern test: one fused pass per chunk. Every word is checked against the analytically computed expected value
// of the OLD pattern (flags bit0) and, in the same visit, overwritten with the NEW pattern (flags bit1). The expected
// value is a pure function of (mode, param, global word index), so no golden copy occupies (or hides in) the memory
// under test.
// Report layout is identical to check_eq_u32: report[0] = exact mismatch count (atomic), report[1..4] reserved,
// report[4 + 3*slot ..] = {index, got, expected} for the first max_records mismatches by atomic arrival order. `index`
// is the chunk-local word index i, so check::parse_report applies unchanged.
// Overflow safety: a chunk is at most 1 GiB, so n <= 2^28 words, and the host caps stride at 65535 * 256 < 2^24, hence
// i + stride cannot wrap. gi = pc.base + i wraps on purpose above 2^32 words (16 GiB of tested VRAM); the host mirrors
// that with the same wrapping arithmetic. The host dispatches exactly once per chunk, so every i is visited by exactly
// one thread (each word is read and then written by the same thread, no cross-thread race).
struct P
{
    uint n;
    uint stride;
    uint base;
    uint max_records;
    uint flags;
    uint old_mode;
    uint old_param;
    uint old_xor;
    uint new_mode;
    uint new_param;
    uint new_xor;
    uint _pad;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> data;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> report;
[[vk::push_constant]] P pc;

// lowbias32, the same step as fill_hash / int_hash / power_mix.
uint step(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

uint value(uint mode, uint param, uint x, uint gi)
{
    uint v;
    if (mode == 0u)
    {
        v = param;
    }
    else if (mode == 1u)
    {
        v = ((gi & 1u) != 0u) ? ~param : param;
    }
    else if (mode == 2u)
    {
        v = 1u << ((param + gi) & 31u);
    }
    else if (mode == 3u)
    {
        v = step(gi ^ param);
    }
    else
    {
        v = gi;
    }
    return v ^ x;
}

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    for (uint i = id.x; i < pc.n; i += pc.stride)
    {
        uint gi = pc.base + i;
        if ((pc.flags & 1u) != 0u)
        {
            uint g = data[i];
            uint e = value(pc.old_mode, pc.old_param, pc.old_xor, gi);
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
        if ((pc.flags & 2u) != 0u)
        {
            data[i] = value(pc.new_mode, pc.new_param, pc.new_xor, gi);
        }
    }
}
