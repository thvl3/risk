// ═══ EVOLUTIONARY OPERATORS ═══════════════════════════════════════════════════
// Asexual budding: high-energy entities clone with mutation (no mate needed)
// Crossover: two-parent interpolation blend for sexual reproduction
// Mutation: Gaussian noise on weights + topology gates

kernel void asexualBud(
    device float2*          positions       [[buffer(0)]],
    device float2*          velocities      [[buffer(1)]],
    device float*           energy          [[buffer(2)]],
    device float*           genomes         [[buffer(3)]],
    device uint8_t*         states          [[buffer(4)]],
    device float*           ages            [[buffer(5)]],
    device uint32_t*        rngState        [[buffer(22)]],
    device atomic_uint&     birthCount      [[buffer(17)]],
    constant SimParams&     params          [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    if (!(states[tid] & STATE_ALIVE)) return;
    if (states[tid] & STATE_REPRODUCED) return; // already reproduced this frame

    // Bud at 2x repro threshold — achievable for good foragers without hoarding
    float budThreshold = params.reproThreshold * 2.0f;
    if (energy[tid] < budThreshold) return;

    // Cooldown: minimum age between buds (age increments by dt/120 per frame)
    // Age 0.01 ≈ 1.2 seconds at 120fps — prevents rapid-fire budding
    if (ages[tid] < 0.03f) return;

    uint32_t spawnIdx = atomic_fetch_add_explicit(&birthCount, 1, memory_order_relaxed);
    uint32_t spawnSlot = params.entityCount + spawnIdx;
    if (spawnSlot >= params.maxEntities) return;

    uint32_t rng = rngState[tid];

    // Clone parent genome (mutation applied later by mutateGenome)
    uint32_t baseP = tid * GENOME_FLOATS;
    uint32_t baseO = spawnSlot * GENOME_FLOATS;
    for (uint32_t i = 0; i < GENOME_FLOATS; i++) {
        genomes[baseO + i] = genomes[baseP + i];
    }

    // Spawn away from parent — offspring must find its own food
    float angle = rand_uniform(rng) * 6.2832f;
    float dist = 20.0f + rand_uniform(rng) * 30.0f;  // 20-50 units away
    float2 spawnPos = positions[tid] + float2(cos(angle) * dist, sin(angle) * dist);
    // Clamp to world bounds
    float hw = params.worldSize * 0.5f;
    spawnPos = clamp(spawnPos, float2(-hw), float2(hw));
    positions[spawnSlot] = spawnPos;
    velocities[spawnSlot] = float2(0.0f, 0.0f);
    energy[spawnSlot] = 0.5f;  // low starting energy — must forage immediately
    ages[spawnSlot] = 0.0f;
    states[spawnSlot] = STATE_ALIVE;
    rngState[spawnSlot] = xorshift32(rng);
    rngState[tid] = rng;

    // Parent pays heavy cost — reproduction is a real sacrifice
    energy[tid] = 1.0f;
    ages[tid] = 0.0f; // reset age as bud cooldown
    states[tid] |= STATE_REPRODUCED;
}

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
    if (states[tid] & STATE_REPRODUCED) return; // already reproduced this frame
    if (!(states[tid] & STATE_WANTS_MATE)) return;
    if (energy[tid] < params.reproThreshold) return;
    if (ages[tid] < 0.02f) return; // cooldown — ~2.4s between matings

    uint32_t mateIdx = nearMateIdx[tid];
    if (mateIdx == 0xFFFFFFFF) return;
    if (!(states[mateIdx] & STATE_ALIVE)) return;
    if (states[mateIdx] & STATE_REPRODUCED) return;
    if (!(states[mateIdx] & STATE_WANTS_MATE)) return;
    if (energy[mateIdx] < params.reproThreshold) return;

    // Only lower index spawns (prevent double-spawn)
    if (tid >= mateIdx) return;

    // Genome compatibility check — cosine similarity of weight subset
    {
        uint32_t baseA = tid * GENOME_FLOATS;
        uint32_t baseB = mateIdx * GENOME_FLOATS;
        float dotProd = 0.0f, normA = 0.0f, normB = 0.0f;
        for (uint32_t i = 0; i < COMPAT_CHECK_COUNT; i++) {
            float a = genomes[baseA + i];
            float b = genomes[baseB + i];
            dotProd += a * b;
            normA += a * a;
            normB += b * b;
        }
        float denom = sqrt(normA * normB);
        float similarity = (denom > 1e-6f) ? (dotProd / denom) : 0.0f;
        if (similarity < params.matingThreshold) return;
    }

    uint32_t spawnIdx = atomic_fetch_add_explicit(&birthCount, 1, memory_order_relaxed);
    uint32_t spawnSlot = params.entityCount + spawnIdx;
    if (spawnSlot >= params.maxEntities) return;

    uint32_t rng = rngState[tid];

    // Crossover genome — interpolation blend preserves weight correlations
    uint32_t baseA = tid * GENOME_FLOATS;
    uint32_t baseB = mateIdx * GENOME_FLOATS;
    uint32_t baseO = spawnSlot * GENOME_FLOATS;
    float alpha = 0.3f + rand_uniform(rng) * 0.4f; // [0.3, 0.7]
    float oneMinusAlpha = 1.0f - alpha;
    for (uint32_t i = 0; i < GENOME_FLOATS; i++) {
        genomes[baseO + i] = genomes[baseA + i] * alpha + genomes[baseB + i] * oneMinusAlpha;
    }

    // Offspring spawns away from parents — must find its own food
    float2 midpoint = (positions[tid] + positions[mateIdx]) * 0.5f;
    float angle = rand_uniform(rng) * 6.2832f;
    float dist = 20.0f + rand_uniform(rng) * 30.0f;
    float2 spawnPos = midpoint + float2(cos(angle) * dist, sin(angle) * dist);
    float hw = params.worldSize * 0.5f;
    spawnPos = clamp(spawnPos, float2(-hw), float2(hw));
    positions[spawnSlot] = spawnPos;
    velocities[spawnSlot] = float2(0.0f, 0.0f);
    energy[spawnSlot] = 0.5f;
    ages[spawnSlot] = 0.0f;
    states[spawnSlot] = STATE_ALIVE;
    rngState[spawnSlot] = xorshift32(rng);
    rngState[tid] = rng;

    // Heavy cost — both parents drop to 1.0
    energy[tid] = min(energy[tid], 1.0f);
    energy[mateIdx] = min(energy[mateIdx], 1.0f);
    ages[tid] = 0.0f;
    ages[mateIdx] = 0.0f;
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

    // Mutate NN weights (0-306)
    for (uint32_t i = 0; i < NN_WEIGHTS; i++) {
        if (rand_uniform(rng) < params.mutationRate) {
            genomes[base + i] += rand_gaussian(rng) * params.mutationSigma;
        }
    }

    // Mutate hidden node gates (307-322) — no open-bias, let evolution decide
    for (uint32_t i = GENOME_HIDDEN_GATES; i < GENOME_HIDDEN_GATES + NN_HIDDEN; i++) {
        if (rand_uniform(rng) < params.mutationRate) {
            genomes[base + i] += rand_gaussian(rng) * params.mutationSigma;
        }
    }

    // Mutate input gates (323-337) — no open-bias, let evolution decide
    for (uint32_t i = GENOME_INPUT_GATES; i < GENOME_INPUT_GATES + NN_INPUTS; i++) {
        if (rand_uniform(rng) < params.mutationRate) {
            genomes[base + i] += rand_gaussian(rng) * params.mutationSigma;
        }
    }

    // Mutate recurrent weights (338-353)
    for (uint32_t i = GENOME_RECURRENT; i < GENOME_RECURRENT + NN_HIDDEN; i++) {
        if (rand_uniform(rng) < params.mutationRate) {
            genomes[base + i] += rand_gaussian(rng) * params.mutationSigma;
        }
    }

    // Mutate food scent sensitivity (370) and trail scent sensitivity (371)
    if (rand_uniform(rng) < params.mutationRate) {
        genomes[base + GENOME_FOOD_SCENT] += rand_gaussian(rng) * params.mutationSigma;
    }
    if (rand_uniform(rng) < params.mutationRate) {
        genomes[base + GENOME_TRAIL_SCENT] += rand_gaussian(rng) * params.mutationSigma;
    }

    // Mutate predator phenotype (372) and aggression (373)
    for (uint32_t i = GENOME_IS_PREDATOR; i <= GENOME_AGGRESSION; i++) {
        if (rand_uniform(rng) < params.mutationRate) {
            genomes[base + i] += rand_gaussian(rng) * params.mutationSigma;
        }
    }

    // Mutate terrain affinity (379)
    if (rand_uniform(rng) < params.mutationRate) {
        genomes[base + GENOME_TERRAIN_PREF] += rand_gaussian(rng) * params.mutationSigma;
    }

    // Mutate alarm pheromone genes (381-382)
    if (rand_uniform(rng) < params.mutationRate) {
        genomes[base + GENOME_ALARM_DEPOSIT] += rand_gaussian(rng) * params.mutationSigma;
    }
    if (rand_uniform(rng) < params.mutationRate) {
        genomes[base + GENOME_ALARM_SENS] += rand_gaussian(rng) * params.mutationSigma;
    }

    // Mutate vision angle (386)
    if (rand_uniform(rng) < params.mutationRate) {
        genomes[base + GENOME_VISION_ANGLE] += rand_gaussian(rng) * params.mutationSigma;
    }

    // Mutate cache deposit/retrieve tendency (387-388)
    if (rand_uniform(rng) < params.mutationRate) {
        genomes[base + GENOME_CACHE_DEPOSIT] += rand_gaussian(rng) * params.mutationSigma;
    }
    if (rand_uniform(rng) < params.mutationRate) {
        genomes[base + GENOME_CACHE_RETRIEVE] += rand_gaussian(rng) * params.mutationSigma;
    }

    // Zero runtime state for newborns
    for (uint32_t i = GENOME_HIDDEN_STATE; i < GENOME_HIDDEN_STATE + NN_HIDDEN; i++) {
        genomes[base + i] = 0.0f;
    }
    genomes[base + GENOME_PRED_NX] = 0.0f;
    genomes[base + GENOME_PRED_NY] = 0.0f;
    genomes[base + GENOME_DENSITY] = 0.0f;
    genomes[base + GENOME_FOOD_DIST] = 0.0f;

    rngState[offspringIdx] = rng;
}
