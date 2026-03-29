// ═══ NEURAL NETWORK ═══════════════════════════════════════════════════════════
// Recurrent neural net: 15 inputs + 16 recurrent → 16 hidden (tanh) → 3 outputs
// Outputs: velocity (move_dx, move_dy), mate_signal
//
// Inputs (15):
//   [0-1]  nearestFood direction (unit vec)
//   [2]    nearestFood distance (0=far, 1=close)
//   [3-4]  nearestMate direction (unit vec)
//   [5]    energy
//   [6]    age
//   [7-8]  own velocity (normalized by maxSpeed)
//   [9-10] wall proximity (-1=at neg wall, +1=at pos wall)
//   [11]   local entity density (0-1)
//   [12-13] nearest predator direction (unit vec)
//   [14]   bias = 1.0
//
// Genome layout: see common.metal

kernel void neuralNetForward(
    device const float2*    nearestFood [[buffer(10)]],
    device const float2*    nearestMate [[buffer(11)]],
    device const float*     energy      [[buffer(2)]],
    device const float*     age         [[buffer(5)]],
    device float*           genomes     [[buffer(3)]],
    device uint8_t*         states      [[buffer(4)]],
    device float2*          velocity    [[buffer(1)]],
    device const float2*    positions   [[buffer(0)]],
    texture2d<uint, access::read> trailGrid     [[texture(1)]],
    texture2d<uint, access::read> foodScentGrid [[texture(3)]],
    texture2d<uint, access::read> alarmGrid     [[texture(5)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    if (!(states[tid] & STATE_ALIVE)) return;

    uint base = tid * GENOME_FLOATS;

    // ─── Build 15-dimensional input vector ──────────────────────────────────

    float2 nf = nearestFood[tid];
    float2 nm = nearestMate[tid];
    float nfLen = length(nf);
    float nmLen = length(nm);
    float2 nfDir = (nfLen > 1e-6f) ? (nf / nfLen) : float2(0.0f);
    float2 nmDir = (nmLen > 1e-6f) ? (nm / nmLen) : float2(0.0f);

    // Predator direction from transient genome slots
    float2 predVec = float2(genomes[base + GENOME_PRED_NX], genomes[base + GENOME_PRED_NY]);
    float predLen = length(predVec);
    float2 predDir = (predLen > 1e-6f) ? (predVec / predLen) : float2(0.0f);

    // Food distance: inverse normalized (1=touching, 0=far/none)
    float rawFoodDist = genomes[base + GENOME_FOOD_DIST];
    float foodProximity = (rawFoodDist < 1e-6f) ? 0.0f : clamp(1.0f - rawFoodDist / 30.0f, 0.0f, 1.0f);

    // Wall repulsion: 0 in center, ramps to ±1 near edges (cubic falloff)
    // Sign points TOWARD the wall, so NN can learn negative weight = move away
    float2 pos = positions[tid];
    float hw = params.worldSize * 0.5f;
    float nx = pos.x / hw;  // [-1, 1]
    float ny = pos.y / hw;
    float wallX = nx * nx * nx;  // cubic: weak in center, strong at edges, preserves sign
    float wallY = ny * ny * ny;

    // Own velocity normalized
    float2 vel = velocity[tid];
    float2 normVel = vel / max(params.maxSpeed, 1e-6f);

    // Local density from transient slot
    float density = genomes[base + GENOME_DENSITY];

    float input[15];
    input[0]  = isnan(nfDir.x)  ? 0.0f : nfDir.x;
    input[1]  = isnan(nfDir.y)  ? 0.0f : nfDir.y;
    input[2]  = foodProximity;
    input[3]  = isnan(nmDir.x)  ? 0.0f : nmDir.x;
    input[4]  = isnan(nmDir.y)  ? 0.0f : nmDir.y;
    input[5]  = energy[tid];
    input[6]  = age[tid];
    input[7]  = normVel.x;
    input[8]  = normVel.y;
    input[9]  = wallX;
    input[10] = wallY;
    input[11] = density;
    input[12] = isnan(predDir.x) ? 0.0f : predDir.x;
    input[13] = isnan(predDir.y) ? 0.0f : predDir.y;
    input[14] = 1.0f;  // bias

    // ─── Input gates ────────────────────────────────────────────────────────

    for (uint i = 0; i < NN_INPUTS; i++) {
        float gate = 1.0f / (1.0f + exp(-genomes[base + GENOME_INPUT_GATES + i]));
        input[i] *= gate;
    }

    // ─── Load previous hidden state ─────────────────────────────────────────

    float prev_h[16];
    for (uint j = 0; j < NN_HIDDEN; j++) {
        prev_h[j] = genomes[base + GENOME_HIDDEN_STATE + j];
    }

    // ─── Hidden layer with gated recurrence ─────────────────────────────────
    // W1 layout: genomes[base + i * NN_HIDDEN + j] for input i → hidden j

    float h[16];
    for (uint j = 0; j < NN_HIDDEN; j++) {
        float sum = 0.0f;
        for (uint i = 0; i < NN_INPUTS; i++) {
            sum += input[i] * genomes[base + i * NN_HIDDEN + j];
        }
        sum += genomes[base + (NN_INPUTS * NN_HIDDEN) + j]; // hidden bias (slot 240+j)

        // Recurrent: sigmoid gate × 0.5 keeps memory contribution bounded
        float recGate = 0.5f / (1.0f + exp(-genomes[base + GENOME_RECURRENT + j]));
        sum += recGate * prev_h[j];
        h[j] = tanh(sum);
    }

    // ─── Hidden node gates ──────────────────────────────────────────────────

    for (uint j = 0; j < NN_HIDDEN; j++) {
        float gate = 1.0f / (1.0f + exp(-genomes[base + GENOME_HIDDEN_GATES + j]));
        h[j] *= gate;
    }

    // ─── Store hidden state for next frame ──────────────────────────────────

    for (uint j = 0; j < NN_HIDDEN; j++) {
        genomes[base + GENOME_HIDDEN_STATE + j] = h[j];
    }

    // ─── Output layer ───────────────────────────────────────────────────────
    // W2 layout: genomes[base + 256 + j * NN_OUTPUTS + k]

    float o[3];
    uint w2Start = NN_INPUTS * NN_HIDDEN + NN_HIDDEN; // 240 + 16 = 256
    uint b2Start = w2Start + NN_HIDDEN * NN_OUTPUTS;  // 256 + 48 = 304
    for (uint k = 0; k < NN_OUTPUTS; k++) {
        float sum = 0.0f;
        for (uint j = 0; j < NN_HIDDEN; j++) {
            sum += h[j] * genomes[base + w2Start + j * NN_OUTPUTS + k];
        }
        sum += genomes[base + b2Start + k];
        o[k] = sum;
    }

    // ─── Velocity from NN output + food scent ───────────────────────────────

    float2 newVel = tanh(float2(o[0], o[1])) * params.maxSpeed;

    // Food scent gradient — subtle nudge toward food
    float foodScentSens = genomes[base + GENOME_FOOD_SCENT];
    float2 foodGrad = samplePheromoneGradient(pos, params.worldSize,
                                               params.cellSize, foodScentGrid);
    newVel += tanh(foodScentSens) * foodGrad * params.maxSpeed * 0.15f;

    // Trail gradient — follow/avoid other entities' trails
    float trailSens = genomes[base + GENOME_TRAIL_SCENT];
    float2 trailGrad = samplePheromoneGradient(pos, params.worldSize,
                                                params.cellSize, trailGrid);
    newVel += tanh(trailSens) * trailGrad * params.maxSpeed * 0.1f;

    // Alarm gradient — flee from (or exploit) alarm pheromone
    float alarmSens = genomes[base + GENOME_ALARM_SENS];
    float2 alarmGrad = samplePheromoneGradient(pos, params.worldSize,
                                                params.cellSize, alarmGrid);
    newVel += tanh(alarmSens) * alarmGrad * params.maxSpeed * 0.2f;

    // Predator speed multiplier
    float predSig = 1.0f / (1.0f + exp(-genomes[base + GENOME_IS_PREDATOR]));
    float speedCap = params.maxSpeed;
    if (predSig > 0.5f) speedCap *= params.predatorSpeedMult;

    // Clamp final velocity
    float velLen = length(newVel);
    if (velLen > speedCap) newVel *= speedCap / velLen;

    velocity[tid] = newVel;

    // Mate signal from output 2 (sigmoid > 0.5)
    float mateSignal = 1.0f / (1.0f + exp(-o[2]));
    uint8_t s = states[tid] & ~STATE_WANTS_MATE;
    if (mateSignal > 0.5f) s |= STATE_WANTS_MATE;
    states[tid] = s;
}
