#include <metal_stdlib>
// #include <metal_tensor>
// #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
// NOTE: Shader ML (tensor_ops::matmul2d) available but reverted to manual loops
// for debugging. Re-enable once evolution is validated.
using namespace metal;

// ─── Simulation Constants (must match types.h) ───────────────────────────────

constant uint32_t MAX_ENTITIES     = 65536;
constant uint32_t MAX_FOOD         = 16384;
constant uint32_t GENOME_FLOATS    = 512;
constant uint32_t GRID_CELLS       = 256;
constant float    WORLD_SIZE       = 512.0;
constant float    CELL_SIZE        = 2.0; // WORLD_SIZE / GRID_CELLS

constant uint32_t NN_INPUTS  = 15;
constant uint32_t NN_HIDDEN  = 16;
constant uint32_t NN_OUTPUTS = 3;
constant uint32_t NN_WEIGHTS = 307;  // 15*16 + 16 + 16*3 + 3

constant uint8_t STATE_ALIVE      = 0x01;
constant uint8_t STATE_WANTS_MATE = 0x02;
constant uint8_t STATE_ATE        = 0x04;
constant uint8_t STATE_REPRODUCED = 0x08;

// ─── Genome Layout (512 floats) ──────────────────────────────────────────────
// [0-239]    W1: input→hidden weights (15×16)
// [240-255]  B1: hidden biases (16)
// [256-303]  W2: hidden→output weights (16×3)
// [304-306]  B2: output biases (3)
// [307-322]  Hidden node gates (16, sigmoid → multiplies hidden output)
// [323-337]  Input gates (15, sigmoid → multiplies each input)
// [338-353]  Recurrent weights (16, hidden self-feedback)
// [354-369]  Previous hidden activations (runtime state, written each frame)
// [370]      Food scent sensitivity (evolvable)
// [371]      (reserved)
// [372]      Predator phenotype (sigmoid > 0.5 = predator)
// [373]      Predator aggression
// [374-375]  Nearest predator relative XY (transient, written by findNeighbors)
// [376]      Local entity density (transient)
// [377]      Nearest food distance (transient)
// [378-511]  Spare

constant uint32_t GENOME_HIDDEN_GATES  = 307;  // 16 slots
constant uint32_t GENOME_INPUT_GATES   = 323;  // 15 slots
constant uint32_t GENOME_RECURRENT     = 338;  // 16 slots
constant uint32_t GENOME_HIDDEN_STATE  = 354;  // 16 slots (runtime)
constant uint32_t GENOME_FOOD_SCENT    = 370;
constant uint32_t GENOME_TRAIL_SCENT   = 371;
constant uint32_t GENOME_IS_PREDATOR   = 372;
constant uint32_t GENOME_AGGRESSION    = 373;
constant uint32_t GENOME_PRED_NX       = 374;  // transient
constant uint32_t GENOME_PRED_NY       = 375;  // transient
constant uint32_t GENOME_DENSITY       = 376;  // transient
constant uint32_t GENOME_FOOD_DIST     = 377;  // transient
constant uint32_t GENOME_KILLED_BY     = 378;  // transient: killer TID (Phase 1)
constant uint32_t GENOME_TERRAIN_PREF  = 379;  // evolvable: terrain affinity (Phase 2)
constant uint32_t GENOME_ALARM_DEPOSIT = 381;  // evolvable: alarm deposit rate (Phase 3)
constant uint32_t GENOME_ALARM_SENS    = 382;  // evolvable: alarm scent sensitivity (Phase 3)
constant uint32_t GENOME_VISION_ANGLE  = 386;  // evolvable: vision cone half-angle (Phase 4)
constant uint32_t GENOME_CACHE_DEPOSIT = 387;  // evolvable: energy cache deposit tendency (Phase 6)
constant uint32_t GENOME_CACHE_RETRIEVE = 388; // evolvable: energy cache retrieve tendency (Phase 6)

constant float    PREDATOR_EAT_RANGE   = 1.5;
constant float    PREDATOR_ENERGY_GAIN = 0.8;
constant float    PREDATOR_DRAIN_MULT  = 3.0;
constant float    PREDATOR_SPEED_MULT  = 1.0;

// Feature 4: Speciation
constant float    MATING_COMPAT_THRESHOLD = 0.3;
constant uint32_t COMPAT_CHECK_COUNT      = 48;   // first 48 weights (3 inputs × 16 hidden)

// Feature 5: Food vision range (cells searched for food)
constant int      FOOD_VISION_RANGE    = 4;        // ±4 cells = 9×9 = ~16 world units

// ─── SimParams (must match types.h) ──────────────────────────────────────────

struct SimParams {
    float    dt;
    float    worldSize;
    float    cellSize;
    uint32_t entityCount;
    uint32_t foodCount;
    uint32_t maxEntities;
    uint32_t maxFood;
    uint32_t gridCells;
    float    energyPerFood;
    float    energyDrain;
    float    moveEnergyCost;
    float    reproEnergyCost;
    float    reproThreshold;
    float    mutationRate;
    float    maxSpeed;
    float    foodSpawnRate;
    uint32_t frameNumber;
    float    time;
    float    mutationSigma;
    float    matingThreshold;
    float    predatorDrainMult;
    float    predatorSpeedMult;
    float    predatorEatRange;
    float    predatorEnergyGain;
    float    terrainScale;
    float    slopeCostMult;
    float    disasterX;
    float    disasterY;
    float    disasterRadius;
};

// ─── RenderUniforms (must match types.h) ─────────────────────────────────────

struct RenderUniforms {
    float4x4 viewProj;
    float4x4 lightVP;
    float3   cameraPos;
    float    worldSize;
    float3   lightDir;
    float    time;
    float    zoom;
    float    shadowBias;
    float    nearZ;
    float    farZ;
};

struct ShadowUniforms {
    float4x4 lightVP;
    float    worldSize;
    float    _pad[3];
};

struct SSAOParams {
    float4x4 projection;
    float    projScaleX;
    float    projScaleY;
    float    radius;
    float    intensity;
    float    bias;
    float    nearZ;
    float    farZ;
    int      kernelSize;
    float2   texelSize;
    float    _pad[2];
};

struct CompositeParams {
    float bloomStrength;
    float vignetteStrength;
    float chromaticAberration;
    float ssaoEnabled;
};

// ─── GPU-side RNG (xorshift32) ───────────────────────────────────────────────

inline uint32_t xorshift32(thread uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

inline float rand_uniform(thread uint32_t& state) {
    return float(xorshift32(state)) / float(0xFFFFFFFFu);
}

inline float rand_gaussian(thread uint32_t& state) {
    float u1 = max(rand_uniform(state), 1e-7f);
    float u2 = rand_uniform(state);
    return sqrt(-2.0f * log(u1)) * cos(2.0f * M_PI_F * u2);
}

// ─── Spatial hash helper ─────────────────────────────────────────────────────

inline uint32_t hashPosition(float2 pos, float cellSize, uint32_t gridCells) {
    int2 cell = int2(floor((pos + WORLD_SIZE * 0.5f) / cellSize));
    cell = clamp(cell, int2(0), int2(gridCells - 1));
    return uint32_t(cell.y) * gridCells + uint32_t(cell.x);
}

// ─── Procedural Noise ───────────────────────────────────────────────────────

float hash31(float3 p) {
    p = fract(p * float3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
}

float hash21(float2 p) {
    float3 p3 = fract(float3(p.xyx) * float3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float noise3D(float3 p) {
    float3 i = floor(p);
    float3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash31(i + float3(0,0,0)), hash31(i + float3(1,0,0)), f.x),
                   mix(hash31(i + float3(0,1,0)), hash31(i + float3(1,1,0)), f.x), f.y),
               mix(mix(hash31(i + float3(0,0,1)), hash31(i + float3(1,0,1)), f.x),
                   mix(hash31(i + float3(0,1,1)), hash31(i + float3(1,1,1)), f.x), f.y),
               f.z);
}

float noise2D(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + float2(1, 0));
    float c = hash21(i + float2(0, 1));
    float d = hash21(i + float2(1, 1));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm2(float2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 4; i++) {
        v += noise2D(p) * a;
        p *= 2.0;
        a *= 0.5;
    }
    return v;
}

float fbm3(float3 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 3; i++) {
        v += noise3D(p) * a;
        p *= 2.0;
        a *= 0.5;
    }
    return v;
}

// Procedural terrain height at world position [-1, 1]
float terrainHeight(float2 pos, float scale) {
    float2 uv = pos / WORLD_SIZE + 0.5;
    return fbm2(uv * scale) * 2.0 - 1.0;
}

// Terrain gradient via finite differences (for slope cost)
float2 terrainGradient(float2 pos, float scale) {
    float eps = CELL_SIZE;
    float hx0 = terrainHeight(pos - float2(eps, 0), scale);
    float hx1 = terrainHeight(pos + float2(eps, 0), scale);
    float hy0 = terrainHeight(pos - float2(0, eps), scale);
    float hy1 = terrainHeight(pos + float2(0, eps), scale);
    return float2(hx1 - hx0, hy1 - hy0) / (2.0 * eps);
}
