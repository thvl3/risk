// ═══ STREAM COMPACTION ════════════════════════════════════════════════════════
// Hybrid GPU+CPU approach: GPU predicate, CPU prefix sum, GPU scatter

kernel void compactPredicate(
    device const uint8_t*   states      [[buffer(4)]],
    device uint32_t*        predicate   [[buffer(14)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= MAX_ENTITIES) {
        return;
    }
    predicate[tid] = (tid < params.entityCount && (states[tid] & STATE_ALIVE)) ? 1u : 0u;
}

// Scatter small ECS arrays (pos, vel, energy, age, state, rng) into scratch
// Scratch layout: pos(8B) + vel(8B) + energy(4B) + age(4B) + state_u32(4B) + rng(4B) = 32B per entity
kernel void compactScatterSmall(
    device const uint32_t*  prefixSum   [[buffer(14)]],
    device const uint8_t*   states      [[buffer(4)]],
    device const float2*    posIn       [[buffer(0)]],
    device const float2*    velIn       [[buffer(1)]],
    device const float*     energyIn    [[buffer(2)]],
    device const float*     ageIn       [[buffer(5)]],
    device const uint32_t*  rngIn       [[buffer(22)]],
    device uint8_t*         scratch     [[buffer(15)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    if (!(states[tid] & STATE_ALIVE)) return;

    uint dst = prefixSum[tid];
    uint stride = 32; // bytes per entity in scratch

    // Cast scratch to write typed data
    device uint8_t* base = scratch + dst * stride;
    *((device float2*)(base + 0))  = posIn[tid];
    *((device float2*)(base + 8))  = velIn[tid];
    *((device float*)(base + 16))  = energyIn[tid];
    *((device float*)(base + 20))  = ageIn[tid];
    *((device uint32_t*)(base + 24)) = uint32_t(states[tid]);
    *((device uint32_t*)(base + 28)) = rngIn[tid];
}

kernel void compactCopyBackSmall(
    device const uint8_t*   scratch     [[buffer(15)]],
    device float2*          posOut      [[buffer(0)]],
    device float2*          velOut      [[buffer(1)]],
    device float*           energyOut   [[buffer(2)]],
    device uint8_t*         stateOut    [[buffer(4)]],
    device float*           ageOut      [[buffer(5)]],
    device uint32_t*        rngOut      [[buffer(22)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    uint aliveCount = params.entityCount; // caller updates entityCount before this dispatch
    if (tid >= aliveCount) return;

    uint stride = 32;
    device const uint8_t* base = scratch + tid * stride;
    posOut[tid]   = *((device const float2*)(base + 0));
    velOut[tid]   = *((device const float2*)(base + 8));
    energyOut[tid] = *((device const float*)(base + 16));
    ageOut[tid]   = *((device const float*)(base + 20));
    stateOut[tid] = uint8_t(*((device const uint32_t*)(base + 24)));
    rngOut[tid]   = *((device const uint32_t*)(base + 28));
}

// Scatter genome (128 floats per entity) into scratch
kernel void compactScatterGenome(
    device const uint32_t*  prefixSum   [[buffer(14)]],
    device const uint8_t*   states      [[buffer(4)]],
    device const float*     genomeIn    [[buffer(3)]],
    device float*           scratchF    [[buffer(15)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    if (!(states[tid] & STATE_ALIVE)) return;

    uint dst = prefixSum[tid];
    for (uint i = 0; i < GENOME_FLOATS; i++) {
        scratchF[dst * GENOME_FLOATS + i] = genomeIn[tid * GENOME_FLOATS + i];
    }
}

kernel void compactCopyBackGenome(
    device const float*     scratchF    [[buffer(15)]],
    device float*           genomeOut   [[buffer(3)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    for (uint i = 0; i < GENOME_FLOATS; i++) {
        genomeOut[tid * GENOME_FLOATS + i] = scratchF[tid * GENOME_FLOATS + i];
    }
}
