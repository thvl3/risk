// ═══ PHYSICS & ENVIRONMENT ════════════════════════════════════════════════════
// Euler integration, boundary wrapping, energy depletion, food consumption, death

kernel void integratePhysics(
    device float2*          positions       [[buffer(0)]],
    device const float2*    velocities      [[buffer(1)]],
    device float*           energy          [[buffer(2)]],
    device float*           age             [[buffer(5)]],
    device uint8_t*         states          [[buffer(4)]],
    device const float2*    foodPos         [[buffer(12)]],
    device uint8_t*         foodActive      [[buffer(13)]],
    device const float2*    nearestFood     [[buffer(10)]],
    device const uint32_t*  nearestFoodIdx  [[buffer(23)]],
    constant SimParams&     params          [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    if (!(states[tid] & STATE_ALIVE)) return;
    // TODO: implement physics integration
}

kernel void spawnFood(
    device float2*          foodPos     [[buffer(12)]],
    device uint8_t*         foodActive  [[buffer(13)]],
    device uint32_t*        rngState    [[buffer(22)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.maxFood) return;
    // TODO: implement food respawning
}
