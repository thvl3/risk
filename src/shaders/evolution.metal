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
    // TODO: implement crossover
}

kernel void mutateGenome(
    device float*                   genomes     [[buffer(3)]],
    device uint32_t*                rngState    [[buffer(22)]],
    constant SimParams&             params      [[buffer(19)]],
    device const atomic_uint&       birthCount  [[buffer(17)]],
    uint tid [[thread_position_in_grid]])
{
    // TODO: implement mutation on offspring genomes
}
