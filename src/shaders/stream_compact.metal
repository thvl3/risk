// ═══ STREAM COMPACTION ════════════════════════════════════════════════════════
// Fully GPU pipeline: predicate → prefix sum → scatter → copy back

constant uint SCAN_BLOCK_SIZE = 256;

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

// ─── GPU Prefix Sum (3-phase Blelloch scan) ────────────────────────────────
// Phase 1: Per-block exclusive scan + write block totals
// Phase 2: Scan block totals (single threadgroup, max 256 blocks)
// Phase 3: Add block offsets to each element

kernel void prefixSumBlocks(
    device uint32_t*        data        [[buffer(14)]],  // in-place scan
    device uint32_t*        blockTotals [[buffer(20)]],  // one total per block
    constant uint&          count       [[buffer(22)]],
    uint tid   [[thread_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint gid   [[threadgroup_position_in_grid]])
{
    threadgroup uint shared[SCAN_BLOCK_SIZE];

    uint idx = gid * SCAN_BLOCK_SIZE + lid;
    shared[lid] = (idx < count) ? data[idx] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Up-sweep (reduce)
    for (uint stride = 1; stride < SCAN_BLOCK_SIZE; stride <<= 1) {
        uint ai = (lid + 1) * (stride << 1) - 1;
        if (ai < SCAN_BLOCK_SIZE) {
            shared[ai] += shared[ai - stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Save block total and clear last element
    if (lid == SCAN_BLOCK_SIZE - 1) {
        blockTotals[gid] = shared[lid];
        shared[lid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Down-sweep
    for (uint stride = SCAN_BLOCK_SIZE >> 1; stride >= 1; stride >>= 1) {
        uint ai = (lid + 1) * (stride << 1) - 1;
        if (ai < SCAN_BLOCK_SIZE) {
            uint t = shared[ai - stride];
            shared[ai - stride] = shared[ai];
            shared[ai] += t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (idx < count) {
        data[idx] = shared[lid];
    }
}

kernel void prefixSumBlockTotals(
    device uint32_t*        blockTotals [[buffer(20)]],
    device uint32_t*        totalCount  [[buffer(16)]],  // writes final alive count
    constant uint&          numBlocks   [[buffer(22)]],
    uint lid [[thread_position_in_threadgroup]])
{
    // Single threadgroup scans up to 256 block totals
    threadgroup uint shared[256];
    shared[lid] = (lid < numBlocks) ? blockTotals[lid] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Up-sweep
    for (uint stride = 1; stride < 256; stride <<= 1) {
        uint ai = (lid + 1) * (stride << 1) - 1;
        if (ai < 256) {
            shared[ai] += shared[ai - stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Save total alive count
    if (lid == 255) {
        totalCount[0] = shared[255];
        shared[255] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Down-sweep
    for (uint stride = 128; stride >= 1; stride >>= 1) {
        uint ai = (lid + 1) * (stride << 1) - 1;
        if (ai < 256) {
            uint t = shared[ai - stride];
            shared[ai - stride] = shared[ai];
            shared[ai] += t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid < numBlocks) {
        blockTotals[lid] = shared[lid];
    }
}

kernel void prefixSumPropagate(
    device uint32_t*        data        [[buffer(14)]],
    device const uint32_t*  blockTotals [[buffer(20)]],
    constant uint&          count       [[buffer(22)]],
    uint tid [[thread_position_in_grid]],
    uint gid [[threadgroup_position_in_grid]])
{
    if (gid == 0) return;  // first block has no offset
    if (tid >= count) return;
    data[tid] += blockTotals[gid];
}

// ─── Reduction: energy stats + death stats (single pass) ─────────────────
// Output buffer layout (4 floats):
//   [0] alive energy sum
//   [1] alive energy sum-of-squares
//   [2] dead count (as float)
//   [3] dead age sum

kernel void compactReduction(
    device const uint8_t*   states      [[buffer(4)]],
    device const float*     energy      [[buffer(2)]],
    device const float*     ages        [[buffer(5)]],
    device float*           results     [[buffer(21)]],  // BUF_SORT_TEMP_VALS reused
    constant SimParams&     params      [[buffer(19)]],
    uint tid   [[thread_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint gid   [[threadgroup_position_in_grid]])
{
    threadgroup float sEnergySum[SCAN_BLOCK_SIZE];
    threadgroup float sEnergySumSq[SCAN_BLOCK_SIZE];
    threadgroup float sDeadCount[SCAN_BLOCK_SIZE];
    threadgroup float sDeadAgeSum[SCAN_BLOCK_SIZE];

    float eSum = 0, eSumSq = 0, dCount = 0, dAgeSum = 0;
    if (tid < params.entityCount) {
        if (states[tid] & STATE_ALIVE) {
            float e = energy[tid];
            eSum = e;
            eSumSq = e * e;
        } else {
            dCount = 1.0f;
            dAgeSum = ages[tid];
        }
    }

    sEnergySum[lid] = eSum;
    sEnergySumSq[lid] = eSumSq;
    sDeadCount[lid] = dCount;
    sDeadAgeSum[lid] = dAgeSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel reduction within threadgroup
    for (uint s = SCAN_BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (lid < s) {
            sEnergySum[lid] += sEnergySum[lid + s];
            sEnergySumSq[lid] += sEnergySumSq[lid + s];
            sDeadCount[lid] += sDeadCount[lid + s];
            sDeadAgeSum[lid] += sDeadAgeSum[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // First thread in each group writes partial result
    if (lid == 0) {
        uint base = gid * 4;
        results[base + 0] = sEnergySum[0];
        results[base + 1] = sEnergySumSq[0];
        results[base + 2] = sDeadCount[0];
        results[base + 3] = sDeadAgeSum[0];
    }
}

// Final reduction across block partial results (single threadgroup)
kernel void compactReductionFinal(
    device float*           results     [[buffer(21)]],
    constant uint&          numBlocks   [[buffer(22)]],
    uint lid [[thread_position_in_threadgroup]])
{
    threadgroup float sEnergySum[256];
    threadgroup float sEnergySumSq[256];
    threadgroup float sDeadCount[256];
    threadgroup float sDeadAgeSum[256];

    float eSum = 0, eSumSq = 0, dCount = 0, dAgeSum = 0;
    if (lid < numBlocks) {
        uint base = lid * 4;
        eSum = results[base + 0];
        eSumSq = results[base + 1];
        dCount = results[base + 2];
        dAgeSum = results[base + 3];
    }

    sEnergySum[lid] = eSum;
    sEnergySumSq[lid] = eSumSq;
    sDeadCount[lid] = dCount;
    sDeadAgeSum[lid] = dAgeSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128; s > 0; s >>= 1) {
        if (lid < s) {
            sEnergySum[lid] += sEnergySum[lid + s];
            sEnergySumSq[lid] += sEnergySumSq[lid + s];
            sDeadCount[lid] += sDeadCount[lid + s];
            sDeadAgeSum[lid] += sDeadAgeSum[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Thread 0 writes final results to first 4 floats
    if (lid == 0) {
        results[0] = sEnergySum[0];
        results[1] = sEnergySumSq[0];
        results[2] = sDeadCount[0];
        results[3] = sDeadAgeSum[0];
    }
}

// ─── Patch SimParams on GPU (avoids CPU sync) ───────────────────────────
// Single-thread kernel: reads alive count + reduction results, updates SimParams

kernel void patchSimParams(
    device uint32_t*        entityCount [[buffer(16)]],
    device float*           reductionResults [[buffer(21)]],
    device SimParams*       params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;

    uint32_t alive = entityCount[0];
    params->entityCount = alive;

    // Compute mutation sigma from energy variance
    if (alive > 0) {
        float eSum   = reductionResults[0];
        float eSumSq = reductionResults[1];
        float mean = eSum / float(alive);
        float var  = eSumSq / float(alive) - mean * mean;
        if (var < 0.0f) var = 0.0f;
        params->mutationSigma = 0.1f + 0.4f * exp(-var * 2.0f);
    } else {
        params->mutationSigma = 0.3f;
    }
}

// ─── Scatter & Copy-back ─────────────────────────────────────────────────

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

// Scatter genome (512 floats per entity) into scratch
kernel void compactScatterGenome(
    device const uint32_t*  prefixSum   [[buffer(14)]],
    device const float*     genomeIn    [[buffer(3)]],
    device float*           scratchF    [[buffer(15)]],
    device const uint32_t*  entityCount [[buffer(16)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;

    // Derive aliveness from exclusive prefix sum without reading states
    uint myPrefix = prefixSum[tid];
    uint nextPrefix = (tid + 1 < params.entityCount) ? prefixSum[tid + 1] : entityCount[0];
    if (nextPrefix == myPrefix) return; // dead entity — didn't contribute to prefix sum

    for (uint i = 0; i < GENOME_FLOATS; i++) {
        scratchF[myPrefix * GENOME_FLOATS + i] = genomeIn[tid * GENOME_FLOATS + i];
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
