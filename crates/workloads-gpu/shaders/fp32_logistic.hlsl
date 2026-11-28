// FP32 stress kernel: each thread iterates the logistic map x <- r*x*(1-x) on 4 independent chains.
// Chaotic and bounded in (0,1), so any bit error in a chain propagates to the final value.
struct P
{
    uint n;
    uint iters;
    float r;
    uint _pad;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<float> data;
[[vk::push_constant]] P pc;

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint base = 4 * id.x;
    float x0 = data[base];
    float x1 = data[base + 1];
    float x2 = data[base + 2];
    float x3 = data[base + 3];
    for (uint i = 0; i < pc.iters; i++)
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
    data[base] = x0;
    data[base + 1] = x1;
    data[base + 2] = x2;
    data[base + 3] = x3;
}
