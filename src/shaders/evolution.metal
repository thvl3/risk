// ═══ EVOLUTIONARY OPERATORS ═══════════════════════════════════════════════════
// Crossover: combine parent genomes for offspring
// Mutation: add Gaussian noise to offspring weights

kernel void crossoverAndSpawn(
    device float2*          positions       [[buffer(0)]],
    device float2*          velocities      [[buffer(1)]],
    device float*           energy          [[buffer(2)]],
    device float*           genomes         [[buffer(3)]],
    device uint8_t*         states          [[buffer(4)]],
    device float*           ages            [[buffer(5)]],
    device const uint32_t*  nearMateIdx     [[buffer(24)]],
    device uint32_t*        rngState        [[buffer(22)]],
    device atomic_uint&     birthCount      [[buffer(17)]],
    constant SimParams&     params          [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    if (!(states[tid] & STATE_ALIVE)) return;
    if (!(states[tid] & STATE_WANTS_MATE)) return;
    if (energy[tid] < params.reproThreshold) return;

    uint32_t mateIdx = nearMateIdx[tid];
    if (mateIdx == 0xFFFFFFFF) return;
    if (!(states[mateIdx] & STATE_ALIVE)) return;
    if (!(states[mateIdx] & STATE_WANTS_MATE)) return;
    if (energy[mateIdx] < params.reproThreshold) return;

    // Only lower index spawns (prevent double-spawn)
    if (tid >= mateIdx) return;

    uint32_t spawnIdx = atomic_fetch_add_explicit(&birthCount, 1, memory_order_relaxed);
    uint32_t spawnSlot = params.entityCount + spawnIdx;
    if (spawnSlot >= params.maxEntities) return;

    uint32_t rng = rngState[tid];

    // Crossover genome
    uint32_t baseA = tid * GENOME_FLOATS;
    uint32_t baseB = mateIdx * GENOME_FLOATS;
    uint32_t baseO = spawnSlot * GENOME_FLOATS;
    for (uint32_t i = 0; i < GENOME_FLOATS; i++) {
        uint32_t mask = xorshift32(rng);
        genomes[baseO + i] = (mask & 1) ? genomes[baseA + i] : genomes[baseB + i];
    }

    // Offspring state
    float2 midpoint = (positions[tid] + positions[mateIdx]) * 0.5f;
    float offX = (rand_uniform(rng) - 0.5f) * 4.0f;
    float offY = (rand_uniform(rng) - 0.5f) * 4.0f;
    positions[spawnSlot] = midpoint + float2(offX, offY);
    velocities[spawnSlot] = float2(0.0f, 0.0f);
    energy[spawnSlot] = 0.5f;
    ages[spawnSlot] = 0.0f;
    states[spawnSlot] = STATE_ALIVE;
    rngState[spawnSlot] = xorshift32(rng);
    rngState[tid] = rng;

    // Deduct parent energy
    energy[tid] -= params.reproEnergyCost;
    energy[mateIdx] -= params.reproEnergyCost;
    states[tid] |= STATE_REPRODUCED;
    states[mateIdx] |= STATE_REPRODUCED;
}

kernel void mutateGenome(
    device float*                   genomes     [[buffer(3)]],
    device uint32_t*                rngState    [[buffer(22)]],
    constant SimParams&             params      [[buffer(19)]],
    device const atomic_uint&       birthCount  [[buffer(17)]],
    uint tid [[thread_position_in_grid]])
{
    uint32_t numBirths = atomic_load_explicit(&birthCount, memory_order_relaxed);
    if (tid >= numBirths) return;

    uint32_t offspringIdx = params.entityCount + tid;
    if (offspringIdx >= params.maxEntities) return;

    uint32_t rng = rngState[offspringIdx];
    uint32_t base = offspringIdx * GENOME_FLOATS;

    for (uint32_t i = 0; i < NN_WEIGHTS; i++) {
        if (rand_uniform(rng) < params.mutationRate) {
            genomes[base + i] += rand_gaussian(rng) * params.mutationSigma;
        }
    }
    rngState[offspringIdx] = rng;
}
