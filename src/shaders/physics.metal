// ═══ PHYSICS & ENVIRONMENT ════════════════════════════════════════════════════
// Euler integration, boundary wrapping, energy depletion, food consumption, death

kernel void integratePhysics(
    device float2*          positions       [[buffer(0)]],
    device const float2*    velocities      [[buffer(1)]],
    device float*           energy          [[buffer(2)]],
    device float*           age             [[buffer(5)]],
    device uint8_t*         states          [[buffer(4)]],
    device const float2*    foodPos         [[buffer(12)]],
    device atomic_uint*     foodActive      [[buffer(13)]],
    device const float2*    nearestFood     [[buffer(10)]],
    device const uint32_t*  nearestFoodIdx  [[buffer(23)]],
    constant SimParams&     params          [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    if (!(states[tid] & STATE_ALIVE)) return;

    // Clear transient bits first
    states[tid] &= ~(STATE_ATE | STATE_REPRODUCED);

    // Euler integration
    float2 pos = positions[tid];
    float2 vel = velocities[tid];
    pos += vel * params.dt;

    // Toroidal wrapping
    float halfWorld = params.worldSize * 0.5f;
    if (pos.x >  halfWorld) pos.x -= params.worldSize;
    if (pos.x < -halfWorld) pos.x += params.worldSize;
    if (pos.y >  halfWorld) pos.y -= params.worldSize;
    if (pos.y < -halfWorld) pos.y += params.worldSize;
    positions[tid] = pos;

    // Energy drain
    float e = energy[tid];
    e -= params.energyDrain * params.dt + length(vel) * params.moveEnergyCost * params.dt;

    // Age increment
    age[tid] += params.dt / 120.0f;

    // Food eating
    uint32_t foodIdx = nearestFoodIdx[tid];
    if (foodIdx != 0xFFFFFFFF) {
        float2 fPos = foodPos[foodIdx];
        float dist = length(pos - fPos);
        if (dist < CELL_SIZE) {
            uint oldVal = atomic_exchange_explicit(&foodActive[foodIdx], 0, memory_order_relaxed);
            if (oldVal != 0) {
                e += params.energyPerFood;
                states[tid] |= STATE_ATE;
            }
        }
    }

    energy[tid] = e;

    // Death check
    if (e <= 0.0f) {
        states[tid] &= ~STATE_ALIVE;
    }
}

kernel void spawnFood(
    device float2*          foodPos     [[buffer(12)]],
    device atomic_uint*     foodActive  [[buffer(13)]],
    device uint32_t*        rngState    [[buffer(22)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.maxFood) return;
    if (atomic_load_explicit(&foodActive[tid], memory_order_relaxed) != 0) return;

    uint32_t rng = rngState[tid];
    float roll = rand_uniform(rng);
    if (roll < params.foodSpawnRate * params.dt) {
        float halfWorld = params.worldSize * 0.5f;
        float x = rand_uniform(rng) * params.worldSize - halfWorld;
        float y = rand_uniform(rng) * params.worldSize - halfWorld;
        foodPos[tid] = float2(x, y);
        atomic_store_explicit(&foodActive[tid], 1, memory_order_relaxed);
    }
    rngState[tid] = rng;
}
