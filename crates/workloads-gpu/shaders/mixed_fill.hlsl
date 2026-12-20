// gpu.mixed texel fill: big[i] = lowbias32(i ^ seed) with a grid-stride loop, so the texel content is the same on every
// run and machine. D3D12 only (root constants at b0, the texel buffer at u0).
struct P
{
    uint n;
    uint seed;
    uint stride;
    uint _pad;
};

ConstantBuffer<P> pc : register(b0);
RWStructuredBuffer<uint> big : register(u0);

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
    for (uint i = id.x; i < pc.n; i += max(pc.stride, 1u))
    {
        big[i] = step(i ^ pc.seed);
    }
}
