// FP16 stress kernel: packed-half (half2) logistic map x <- r*x*(1-x), four half2 vectors (8 halves) per thread.
// An uncoupled half chain has only ~15k values in (0,1), so it falls into short cycles and two diverged
// trajectories re-merge, masking errors. Each lane's r is coupled to a neighbour (ring x0.x<-x3.y<-x2.y<-x1.y<-
// x0.y<-x3.x<-x2.x<-x1.x<-x0.x via the .yx swizzle), so the 8 halves form one state and a corrupted value
// is never re-merged in practice.
struct P
{
    uint n;
    uint iters;
    float r;
    float k;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> data;
[[vk::push_constant]] P pc;

half2 unpack(uint w)
{
    return half2((half)f16tof32(w), (half)f16tof32(w >> 16));
}

uint pack(half2 h)
{
    return f32tof16((float)h.x) | (f32tof16((float)h.y) << 16);
}

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint base = 4 * id.x;
    half2 x0 = unpack(data[base]);
    half2 x1 = unpack(data[base + 1]);
    half2 x2 = unpack(data[base + 2]);
    half2 x3 = unpack(data[base + 3]);
    half2 r = (half2)(half)pc.r;
    half2 k = (half2)(half)pc.k;
    for (uint i = 0; i < pc.iters; i++)
    {
        half2 t0 = mad(x3.yx, -k, r) * x0;
        half2 t1 = mad(x0, -k, r) * x1;
        half2 t2 = mad(x1, -k, r) * x2;
        half2 t3 = mad(x2, -k, r) * x3;
        x0 = mad(-t0, x0, t0);
        x1 = mad(-t1, x1, t1);
        x2 = mad(-t2, x2, t2);
        x3 = mad(-t3, x3, t3);
    }
    data[base] = pack(x0);
    data[base + 1] = pack(x1);
    data[base + 2] = pack(x2);
    data[base + 3] = pack(x3);
}
