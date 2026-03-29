// ═══ NEURAL NETWORK ═══════════════════════════════════════════════════════════
// Per-entity forward pass: 7 inputs → 8 hidden (tanh) → 3 outputs
// Outputs: velocity (move_dx, move_dy), mate_signal

kernel void neuralNetForward(
    device const float2*    nearestFood [[buffer(10)]],
    device const float2*    nearestMate [[buffer(11)]],
    device const float*     energy      [[buffer(2)]],
    device const float*     age         [[buffer(5)]],
    device const float*     genomes     [[buffer(3)]],
    device uint8_t*         states      [[buffer(4)]],
    device float2*          velocity    [[buffer(1)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    if (!(states[tid] & STATE_ALIVE)) return;
    // TODO: implement forward pass
}
