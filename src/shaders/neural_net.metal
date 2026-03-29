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

    // Genome layout for this entity
    uint base = tid * GENOME_FLOATS;

    // Build input vector (7 floats)
    float input[7];
    input[0] = nearestFood[tid].x;
    input[1] = nearestFood[tid].y;
    input[2] = nearestMate[tid].x;
    input[3] = nearestMate[tid].y;
    input[4] = energy[tid];
    input[5] = age[tid];
    input[6] = 1.0f; // bias

    // Hidden layer: h[j] = tanh(sum_i(input[i] * W1[i*8+j]) + bias1[j])
    float h[8];
    for (uint j = 0; j < NN_HIDDEN; j++) {
        float sum = 0.0f;
        for (uint i = 0; i < NN_INPUTS; i++) {
            sum += input[i] * genomes[base + i * NN_HIDDEN + j];
        }
        sum += genomes[base + 56 + j]; // hidden bias
        h[j] = tanh(sum);
    }

    // Output layer: o[k] = sum_j(h[j] * W2[j*3+k]) + bias2[k]
    float o[3];
    for (uint k = 0; k < NN_OUTPUTS; k++) {
        float sum = 0.0f;
        for (uint j = 0; j < NN_HIDDEN; j++) {
            sum += h[j] * genomes[base + 64 + j * NN_OUTPUTS + k];
        }
        sum += genomes[base + 88 + k]; // output bias
        o[k] = sum;
    }

    // Set velocity from outputs 0,1
    velocity[tid] = tanh(float2(o[0], o[1])) * params.maxSpeed;

    // Mate signal from output 2 (sigmoid > 0.5)
    float mateSignal = 1.0f / (1.0f + exp(-o[2]));
    uint8_t s = states[tid] & ~STATE_WANTS_MATE;
    if (mateSignal > 0.5f) s |= STATE_WANTS_MATE;
    states[tid] = s;
}
