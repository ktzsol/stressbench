// Power-virus kernel: per thread, 4 FP32 logistic chains (FMA), 4 INT32 hash chains (lowbias32) and 4 random reads
// from a large buffer of random data per round. Thread t owns state words [8t, 8t+8): 0..4 float chains (bit
// patterns), 4..8 u32 chains.
// Errors cannot be masked: for a fixed v, h -> step(h ^ v) + load is a bijection on h, so a difference in h persists;
// a corrupted x changes v, then h, and its own chaotic chain; a corrupted load changes h. Load addresses mix only x,
// the thread index and the round counter (never h). Each round the v, addresses and loads are computed from x at the
// START of the round and issued before the FMA loop, so the memory latency overlaps the ALU work; the hash update
// after the loop uses the same pre-loop v. The loads stay spread over the whole buffer even after the x chains have
// entered a short cycle.
struct P
{
    uint iters;
    uint alu;
    uint shift;
    float r;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> state;
[[vk::binding(1, 0)]] StructuredBuffer<uint> big;
[[vk::push_constant]] P pc;

uint step(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint base = 8 * id.x;
    float x0 = asfloat(state[base]);
    float x1 = asfloat(state[base + 1]);
    float x2 = asfloat(state[base + 2]);
    float x3 = asfloat(state[base + 3]);
    uint h0 = state[base + 4];
    uint h1 = state[base + 5];
    uint h2 = state[base + 6];
    uint h3 = state[base + 7];
    uint g = id.x * 0x85EBCA6Bu;
    for (uint i = 0; i < pc.iters; i++)
    {
        uint gi = g ^ (i * 0xC2B2AE35u);
        uint v0 = asuint(x0);
        uint v1 = asuint(x1);
        uint v2 = asuint(x2);
        uint v3 = asuint(x3);
        uint a0 = ((v0 ^ gi ^ (0u * 0x27D4EB2Fu)) * 0x9E3779B1u) >> pc.shift;
        uint a1 = ((v1 ^ gi ^ (1u * 0x27D4EB2Fu)) * 0x9E3779B1u) >> pc.shift;
        uint a2 = ((v2 ^ gi ^ (2u * 0x27D4EB2Fu)) * 0x9E3779B1u) >> pc.shift;
        uint a3 = ((v3 ^ gi ^ (3u * 0x27D4EB2Fu)) * 0x9E3779B1u) >> pc.shift;
        uint l0 = big[a0];
        uint l1 = big[a1];
        uint l2 = big[a2];
        uint l3 = big[a3];
        for (uint j = 0; j < pc.alu; j++)
        {
            float t0 = pc.r * x0;
            float t1 = pc.r * x1;
            float t2 = pc.r * x2;
            float t3 = pc.r * x3;
            x0 = mad(-t0, x0, t0);
            x1 = mad(-t1, x1, t1);
            x2 = mad(-t2, x2, t2);
            x3 = mad(-t3, x3, t3);
        }
        h0 = step(h0 ^ v0) + l0;
        h1 = step(h1 ^ v1) + l1;
        h2 = step(h2 ^ v2) + l2;
        h3 = step(h3 ^ v3) + l3;
    }
    state[base] = asuint(x0);
    state[base + 1] = asuint(x1);
    state[base + 2] = asuint(x2);
    state[base + 3] = asuint(x3);
    state[base + 4] = h0;
    state[base + 5] = h1;
    state[base + 6] = h2;
    state[base + 7] = h3;
}
