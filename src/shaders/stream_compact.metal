// ═══ STREAM COMPACTION ════════════════════════════════════════════════════════
// Parallel prefix sum (Blelloch scan) to remove dead entities and pack arrays

kernel void compactPredicate(
    device const uint8_t*   states      [[buffer(4)]],
    device uint32_t*        predicate   [[buffer(14)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    predicate[tid] = (tid < params.entityCount && (states[tid] & STATE_ALIVE)) ? 1u : 0u;
}

kernel void compactUpSweep(
    device uint32_t*        data    [[buffer(14)]],
    constant uint32_t&      stride  [[buffer(15)]],
    uint tid [[thread_position_in_grid]])
{
    // TODO: implement Blelloch up-sweep
}

kernel void compactDownSweep(
    device uint32_t*        data    [[buffer(14)]],
    constant uint32_t&      stride  [[buffer(15)]],
    uint tid [[thread_position_in_grid]])
{
    // TODO: implement Blelloch down-sweep
}

kernel void compactScatter(
    device const uint32_t*  prefixSum   [[buffer(14)]],
    device const uint8_t*   statesIn    [[buffer(4)]],
    device const float2*    posIn       [[buffer(0)]],
    device const float2*    velIn       [[buffer(1)]],
    device const float*     energyIn    [[buffer(2)]],
    device const float*     genomeIn    [[buffer(3)]],
    device const float*     ageIn       [[buffer(5)]],
    device const uint32_t*  rngIn       [[buffer(22)]],
    device uint8_t*         scratch     [[buffer(15)]],
    device atomic_uint&     outCount    [[buffer(16)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    // TODO: implement scatter to packed positions
}

kernel void compactCopyBack(
    device const uint8_t*   scratch     [[buffer(15)]],
    device float2*          posOut      [[buffer(0)]],
    device float2*          velOut      [[buffer(1)]],
    device float*           energyOut   [[buffer(2)]],
    device float*           genomeOut   [[buffer(3)]],
    device uint8_t*         stateOut    [[buffer(4)]],
    device float*           ageOut      [[buffer(5)]],
    device uint32_t*        rngOut      [[buffer(22)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    // TODO: implement copy back from scratch
}
