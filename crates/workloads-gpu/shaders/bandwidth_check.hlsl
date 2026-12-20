// VRAM bandwidth fill / check kernel. The expected value of word w (w = 4 * i + c for element i, component c) is
// w * 0x9E3779B1 + (seed + offset), wrapping u32, so no golden copy occupies (or hides in) the memory under test.
// flags bit1 (fill): data[i] = expected. flags bit0 (check): every component is compared with the expected value; a
// mismatch is counted exactly and, for the first max_records of them, recorded; an element with any mismatch is then
// rewritten with the expected value (heal), so one bad word is counted once and not on every later pass.
// Report layout is identical to check_eq_u32 / vram_pattern: report[0] = exact mismatch count (atomic), report[1..4]
// reserved, report[4 + 3*slot ..] = {word index, got, expected} for the first max_records mismatches by atomic arrival
// order, so check::parse_report applies unchanged with n = 4 * elements.
// Overflow safety: the working set is at most 2 GiB, so n <= 2^27 elements and the word index w < 2^29, and the host
// caps stride at 65535 * 256 < 2^24, hence i + stride cannot wrap. The host dispatches exactly once, so every element
// is owned by exactly one thread (read, compare, heal all by that thread): no cross-thread race.
struct P
{
    uint n;           // element (uint4) count
    uint stride;      // threads in the grid: groups_x * 256
    uint offset;      // added to the seed: passes done so far * the per-pass step
    uint seed;
    uint max_records;
    uint flags;
    uint _pad0;
    uint _pad1;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<uint4> data;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> report;
[[vk::push_constant]] P pc;

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    for (uint i = id.x; i < pc.n; i += pc.stride)
    {
        uint w0 = 4u * i;
        uint4 e = uint4(w0, w0 + 1u, w0 + 2u, w0 + 3u) * 0x9E3779B1u + (pc.seed + pc.offset);
        if ((pc.flags & 2u) != 0u)
        {
            data[i] = e;
        }
        if ((pc.flags & 1u) != 0u)
        {
            uint4 g = data[i];
            bool bad = false;
            for (uint c = 0u; c < 4u; c++)
            {
                if (g[c] != e[c])
                {
                    bad = true;
                    uint slot;
                    InterlockedAdd(report[0], 1u, slot);
                    if (slot < pc.max_records)
                    {
                        uint b = 4u + 3u * slot;
                        report[b] = w0 + c;
                        report[b + 1] = g[c];
                        report[b + 2] = e[c];
                    }
                }
            }
            if (bad)
            {
                data[i] = e;
            }
        }
    }
}
