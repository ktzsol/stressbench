// INT32 stress kernel: each thread runs 4 independent chains of the lowbias32 hash step. The step is a bijection
// on u32, so two diverged chains can never re-merge and no error can be masked.
struct P
{
    uint n;
    uint iters;
    uint _a;
    uint _b;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> data;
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
    uint base = 4 * id.x;
    uint x0 = data[base];
    uint x1 = data[base + 1];
    uint x2 = data[base + 2];
    uint x3 = data[base + 3];
    for (uint i = 0; i < pc.iters; i++)
    {
        x0 = step(x0);
        x1 = step(x1);
        x2 = step(x2);
        x3 = step(x3);
    }
    data[base] = x0;
    data[base + 1] = x1;
    data[base + 2] = x2;
    data[base + 3] = x3;
}
