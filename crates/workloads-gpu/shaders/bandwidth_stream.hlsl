// VRAM bandwidth stream kernel: one pass reads and writes every 16-byte element of the working set once
// (data[i] = data[i] + add, per 32-bit component, wrapping). The kernel does almost no arithmetic, so its rate is set by
// the memory system. The host dispatches it `passes` times back to back; bandwidth_check.hlsl verifies the result.
// Overflow safety: the working set is at most 2 GiB, so n <= 2^27 elements, and the host caps stride at 65535 * 256 <
// 2^24, hence i + stride cannot wrap. Every element is owned by exactly one thread (i = id.x + k * stride), and each
// element is read and then written by that same thread, so there is no cross-thread race inside a dispatch; the
// barrier between dispatches orders the passes.
struct P
{
    uint n;      // element (uint4) count
    uint stride; // threads in the grid: groups_x * 256
    uint add;    // added to every component
    uint _pad;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<uint4> data;
[[vk::push_constant]] P pc;

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    for (uint i = id.x; i < pc.n; i += pc.stride)
    {
        data[i] = data[i] + pc.add;
    }
}
