// Fills a buffer with big[i] = lowbias32(i ^ seed) using a grid-stride loop (same step as int_hash / power_mix).
struct P
{
    uint n;
    uint seed;
    uint stride;
    uint _pad;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> big;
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
    for (uint i = id.x; i < pc.n; i += pc.stride)
    {
        big[i] = step(i ^ pc.seed);
    }
}
