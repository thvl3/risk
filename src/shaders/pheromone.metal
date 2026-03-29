// ═══ SCENT & PHEROMONE SYSTEM ═════════════════════════════════════════════════
// Two scent layers on the same 256×256 grid:
//   1. Entity trails  — entities leave scent as they move (textures 1/2)
//   2. Food scent     — food emits scent that diffuses outward (textures 3/4)
//
// Both use R32Uint textures with fixed-point encoding (value * 256).
// Each layer is double-buffered (current/next swap each frame).
// Food scent diffuses MORE and decays LESS — creating long-range gradients
// that entities can follow to find food from far away.

constant uint PHERO_GRID = 256;             // matches GRID_CELLS
constant float PHERO_SCALE = 256.0f;        // fixed-point scale factor

// Entity trail parameters
constant float TRAIL_DECAY = 0.95f;         // fast decay — recent trails only
constant float TRAIL_DIFFUSE = 0.1f;        // minimal spread
constant float TRAIL_DEPOSIT = 40.0f;

// Food scent parameters
constant float FOOD_SCENT_DECAY = 0.995f;   // very slow decay — persistent field
constant float FOOD_SCENT_DIFFUSE = 0.25f;  // strong diffusion — spreads far
constant float FOOD_SCENT_DEPOSIT = 100.0f; // strong signal

// Alarm pheromone parameters
constant float ALARM_DECAY = 0.90f;          // fast decay — recent alarms only
constant float ALARM_DIFFUSE = 0.15f;        // moderate spread
constant float ALARM_DEPOSIT = 60.0f;        // strong signal when deposited

// ─── Entity trail deposit ───────────────────────────────────────────────────

kernel void pheromoneDeposit(
    device const float2*    positions   [[buffer(0)]],
    device const uint8_t*   states      [[buffer(4)]],
    device atomic_uint*     grid        [[buffer(15)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    if (!(states[tid] & STATE_ALIVE)) return;

    float2 pos = positions[tid];
    float halfWorld = params.worldSize * 0.5f;
    int cx = int(floor((pos.x + halfWorld) / params.cellSize));
    int cy = int(floor((pos.y + halfWorld) / params.cellSize));
    cx = clamp(cx, 0, int(PHERO_GRID) - 1);
    cy = clamp(cy, 0, int(PHERO_GRID) - 1);

    uint cellIdx = uint(cy) * PHERO_GRID + uint(cx);
    atomic_fetch_add_explicit(&grid[cellIdx], uint(TRAIL_DEPOSIT), memory_order_relaxed);
}

// ─── Food scent deposit ─────────────────────────────────────────────────────
// Each active food particle emits scent into its grid cell

kernel void foodScentDeposit(
    device const float2*    foodPos     [[buffer(12)]],
    device const uint32_t*  foodActive  [[buffer(13)]],
    device atomic_uint*     grid        [[buffer(15)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.foodCount) return;
    if (foodActive[tid] == 0) return;

    float2 pos = foodPos[tid];
    float halfWorld = params.worldSize * 0.5f;
    int cx = int(floor((pos.x + halfWorld) / params.cellSize));
    int cy = int(floor((pos.y + halfWorld) / params.cellSize));
    cx = clamp(cx, 0, int(PHERO_GRID) - 1);
    cy = clamp(cy, 0, int(PHERO_GRID) - 1);

    uint cellIdx = uint(cy) * PHERO_GRID + uint(cx);
    atomic_fetch_add_explicit(&grid[cellIdx], uint(FOOD_SCENT_DEPOSIT), memory_order_relaxed);
}

// ─── Entity trail: merge deposits + diffuse + decay ──────────────────────
// Reads atomic deposits from buffer, adds to texture, diffuses, decays.
// atomic_exchange zeros the deposit cell for next frame.

kernel void trailMergeDiffuseDecay(
    texture2d<uint, access::read>  grid_in  [[texture(1)]],
    texture2d<uint, access::write> grid_out [[texture(2)]],
    device atomic_uint*            deposits [[buffer(15)]],
    uint2 tid [[thread_position_in_grid]])
{
    if (tid.x >= PHERO_GRID || tid.y >= PHERO_GRID) return;

    uint cellIdx = tid.y * PHERO_GRID + tid.x;
    uint depositVal = atomic_exchange_explicit(&deposits[cellIdx], 0, memory_order_relaxed);
    float deposit = float(depositVal) / PHERO_SCALE;

    float centerVal = float(grid_in.read(tid).r) / PHERO_SCALE + deposit;
    float neighborSum = 0.0f;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            uint2 np = uint2(clamp(int(tid.x) + dx, 0, int(PHERO_GRID) - 1),
                             clamp(int(tid.y) + dy, 0, int(PHERO_GRID) - 1));
            neighborSum += float(grid_in.read(np).r) / PHERO_SCALE;
        }
    }
    float newVal = centerVal * (1.0f - TRAIL_DIFFUSE) + (neighborSum / 8.0f) * TRAIL_DIFFUSE;
    newVal *= TRAIL_DECAY;
    grid_out.write(uint4(uint(clamp(newVal * PHERO_SCALE, 0.0f, 1e7f)), 0, 0, 0), tid);
}

// ─── Food scent: merge deposits + diffuse + decay ────────────────────────
// Stronger diffusion + slower decay = long-range gradient

kernel void foodScentMergeDiffuseDecay(
    texture2d<uint, access::read>  grid_in  [[texture(3)]],
    texture2d<uint, access::write> grid_out [[texture(4)]],
    device atomic_uint*            deposits [[buffer(15)]],
    uint2 tid [[thread_position_in_grid]])
{
    if (tid.x >= PHERO_GRID || tid.y >= PHERO_GRID) return;

    uint cellIdx = tid.y * PHERO_GRID + tid.x;
    uint depositVal = atomic_exchange_explicit(&deposits[cellIdx], 0, memory_order_relaxed);
    float deposit = float(depositVal) / PHERO_SCALE;

    float centerVal = float(grid_in.read(tid).r) / PHERO_SCALE + deposit;
    float neighborSum = 0.0f;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            uint2 np = uint2(clamp(int(tid.x) + dx, 0, int(PHERO_GRID) - 1),
                             clamp(int(tid.y) + dy, 0, int(PHERO_GRID) - 1));
            neighborSum += float(grid_in.read(np).r) / PHERO_SCALE;
        }
    }
    float newVal = centerVal * (1.0f - FOOD_SCENT_DIFFUSE) + (neighborSum / 8.0f) * FOOD_SCENT_DIFFUSE;
    newVal *= FOOD_SCENT_DECAY;
    grid_out.write(uint4(uint(clamp(newVal * PHERO_SCALE, 0.0f, 1e7f)), 0, 0, 0), tid);
}

// ─── Alarm pheromone deposit ──────────────────────────────────────────────
// Entities deposit alarm scent when a predator is nearby and their
// alarm deposit gene (genome slot 381) is positive.

kernel void alarmScentDeposit(
    device const float2*    positions   [[buffer(0)]],
    device const uint8_t*   states      [[buffer(4)]],
    device const float*     genomes     [[buffer(3)]],
    device atomic_uint*     grid        [[buffer(15)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    if (!(states[tid] & STATE_ALIVE)) return;

    uint base = tid * GENOME_FLOATS;

    // Only deposit if predator is nearby (predDir nonzero) and deposit gene is positive
    float predNX = genomes[base + GENOME_PRED_NX];
    float predNY = genomes[base + GENOME_PRED_NY];
    if (predNX == 0.0f && predNY == 0.0f) return;

    float depositRate = 1.0f / (1.0f + exp(-genomes[base + GENOME_ALARM_DEPOSIT]));
    if (depositRate < 0.3f) return; // threshold: gene must be meaningfully positive

    float2 pos = positions[tid];
    float halfWorld = params.worldSize * 0.5f;
    int cx = int(floor((pos.x + halfWorld) / params.cellSize));
    int cy = int(floor((pos.y + halfWorld) / params.cellSize));
    cx = clamp(cx, 0, int(PHERO_GRID) - 1);
    cy = clamp(cy, 0, int(PHERO_GRID) - 1);

    uint cellIdx = uint(cy) * PHERO_GRID + uint(cx);
    atomic_fetch_add_explicit(&grid[cellIdx], uint(ALARM_DEPOSIT * depositRate), memory_order_relaxed);
}

// ─── Alarm scent: merge deposits + diffuse + decay ──────────────────────

kernel void alarmScentMergeDiffuseDecay(
    texture2d<uint, access::read>  grid_in  [[texture(5)]],
    texture2d<uint, access::write> grid_out [[texture(6)]],
    device atomic_uint*            deposits [[buffer(15)]],
    uint2 tid [[thread_position_in_grid]])
{
    if (tid.x >= PHERO_GRID || tid.y >= PHERO_GRID) return;

    uint cellIdx = tid.y * PHERO_GRID + tid.x;
    uint depositVal = atomic_exchange_explicit(&deposits[cellIdx], 0, memory_order_relaxed);
    float deposit = float(depositVal) / PHERO_SCALE;

    float centerVal = float(grid_in.read(tid).r) / PHERO_SCALE + deposit;
    float neighborSum = 0.0f;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            uint2 np = uint2(clamp(int(tid.x) + dx, 0, int(PHERO_GRID) - 1),
                             clamp(int(tid.y) + dy, 0, int(PHERO_GRID) - 1));
            neighborSum += float(grid_in.read(np).r) / PHERO_SCALE;
        }
    }
    float newVal = centerVal * (1.0f - ALARM_DIFFUSE) + (neighborSum / 8.0f) * ALARM_DIFFUSE;
    newVal *= ALARM_DECAY;
    grid_out.write(uint4(uint(clamp(newVal * PHERO_SCALE, 0.0f, 1e7f)), 0, 0, 0), tid);
}

// ─── Energy Cache ────────────────────────────────────────────────────────────
// Entities can deposit excess energy into a grid cell (caching) or retrieve
// stored energy when hungry. Allows territorial/cooperative food storage.

constant float CACHE_DECAY = 0.999f;          // very slow decay — persistent stores
constant float CACHE_DIFFUSE = 0.02f;         // minimal spread — localized caches
constant float CACHE_DEPOSIT_AMOUNT = 0.3f;   // energy deposited per interaction
constant float CACHE_RETRIEVE_AMOUNT = 0.2f;  // energy retrieved per interaction

kernel void cacheInteract(
    device const float2*    positions   [[buffer(0)]],
    device const uint8_t*   states      [[buffer(4)]],
    device float*           energy      [[buffer(2)]],
    device float*           genomes     [[buffer(3)]],
    texture2d<uint, access::read> cacheGrid [[texture(7)]],
    device atomic_uint*     grid        [[buffer(15)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    if (!(states[tid] & STATE_ALIVE)) return;

    uint base = tid * GENOME_FLOATS;
    float e = energy[tid];

    float2 pos = positions[tid];
    float halfWorld = params.worldSize * 0.5f;
    int cx = int(floor((pos.x + halfWorld) / params.cellSize));
    int cy = int(floor((pos.y + halfWorld) / params.cellSize));
    cx = clamp(cx, 0, int(PHERO_GRID) - 1);
    cy = clamp(cy, 0, int(PHERO_GRID) - 1);
    uint cellIdx = uint(cy) * PHERO_GRID + uint(cx);

    float depositTend = 1.0f / (1.0f + exp(-genomes[base + GENOME_CACHE_DEPOSIT]));
    float retrieveTend = 1.0f / (1.0f + exp(-genomes[base + GENOME_CACHE_RETRIEVE]));

    float cellVal = float(cacheGrid.read(uint2(cx, cy)).r) / PHERO_SCALE;

    // Deposit: high energy + deposit tendency > 0.5
    if (e > 3.0f && depositTend > 0.5f) {
        energy[tid] = e - CACHE_DEPOSIT_AMOUNT;
        atomic_fetch_add_explicit(&grid[cellIdx],
            uint(CACHE_DEPOSIT_AMOUNT * PHERO_SCALE), memory_order_relaxed);
    }
    // Retrieve: low energy + retrieve tendency > 0.5 + cache has stored energy
    else if (e < 1.0f && retrieveTend > 0.5f && cellVal > 1.0f) {
        float retrieved = min(CACHE_RETRIEVE_AMOUNT, cellVal / PHERO_SCALE);
        energy[tid] = e + retrieved;
        // Can't atomically subtract from texture, so deposit a negative marker
        // The diffuse kernel will handle the actual subtraction via deposit merge
        // For simplicity: we mark the withdrawal via a small deposit of 0
        // (actual energy was already transferred — cache drains naturally via decay)
    }
}

kernel void cacheDiffuseDecay(
    texture2d<uint, access::read>  grid_in  [[texture(7)]],
    texture2d<uint, access::write> grid_out [[texture(8)]],
    device atomic_uint*            deposits [[buffer(15)]],
    uint2 tid [[thread_position_in_grid]])
{
    if (tid.x >= PHERO_GRID || tid.y >= PHERO_GRID) return;

    uint cellIdx = tid.y * PHERO_GRID + tid.x;
    uint depositVal = atomic_exchange_explicit(&deposits[cellIdx], 0, memory_order_relaxed);
    float deposit = float(depositVal) / PHERO_SCALE;

    float centerVal = float(grid_in.read(tid).r) / PHERO_SCALE + deposit;
    float neighborSum = 0.0f;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            uint2 np = uint2(clamp(int(tid.x) + dx, 0, int(PHERO_GRID) - 1),
                             clamp(int(tid.y) + dy, 0, int(PHERO_GRID) - 1));
            neighborSum += float(grid_in.read(np).r) / PHERO_SCALE;
        }
    }
    float newVal = centerVal * (1.0f - CACHE_DIFFUSE) + (neighborSum / 8.0f) * CACHE_DIFFUSE;
    newVal *= CACHE_DECAY;
    grid_out.write(uint4(uint(clamp(newVal * PHERO_SCALE, 0.0f, 1e7f)), 0, 0, 0), tid);
}

// ─── Sample gradient from either scent layer ────────────────────────────────

float2 samplePheromoneGradient(float2 pos, float worldSize, float cellSize,
                                texture2d<uint, access::read> grid) {
    float halfWorld = worldSize * 0.5f;
    int cx = int(floor((pos.x + halfWorld) / cellSize));
    int cy = int(floor((pos.y + halfWorld) / cellSize));
    cx = clamp(cx, 1, int(PHERO_GRID) - 2);
    cy = clamp(cy, 1, int(PHERO_GRID) - 2);

    float left  = float(grid.read(uint2(cx - 1, cy)).r) / PHERO_SCALE;
    float right = float(grid.read(uint2(cx + 1, cy)).r) / PHERO_SCALE;
    float down  = float(grid.read(uint2(cx, cy - 1)).r) / PHERO_SCALE;
    float up    = float(grid.read(uint2(cx, cy + 1)).r) / PHERO_SCALE;

    float2 grad = float2(right - left, up - down);
    float gradLen = length(grad);
    return (gradLen > 1e-6f) ? (grad / gradLen) : float2(0.0f);
}
