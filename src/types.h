#pragma once
#include <simd/simd.h>
#include <cstdint>

// ─── Simulation Constants ─────────────────────────────────────────────────────

static const uint32_t MAX_ENTITIES     = 65536;
static const uint32_t MAX_FOOD         = 16384;
static const uint32_t GENOME_FLOATS    = 512;
static const uint32_t GRID_CELLS       = 256;
static const float    WORLD_SIZE       = 512.0f;
static const float    CELL_SIZE        = WORLD_SIZE / (float)GRID_CELLS;

// ─── Neural Network Architecture ──────────────────────────────────────────────
// Input:  15 (foodDir.xy, foodDist, mateDir.xy, energy, age, vel.xy,
//             wallProx.xy, density, predDir.xy, bias)
// Hidden: 16 (tanh activation)
// Output: 3  (move_dx, move_dy, mate_signal)

static const uint32_t NN_INPUTS  = 15;
static const uint32_t NN_HIDDEN  = 16;
static const uint32_t NN_OUTPUTS = 3;
static const uint32_t NN_WEIGHTS = (NN_INPUTS * NN_HIDDEN) + NN_HIDDEN +
                                   (NN_HIDDEN * NN_OUTPUTS) + NN_OUTPUTS; // 307

// ─── Entity State Bitmask ─────────────────────────────────────────────────────

static const uint8_t STATE_ALIVE          = 0x01;
static const uint8_t STATE_WANTS_MATE     = 0x02;
static const uint8_t STATE_ATE            = 0x04;
static const uint8_t STATE_REPRODUCED     = 0x08;

// ─── Buffer Indices ───────────────────────────────────────────────────────────

enum BufferIndex : uint32_t {
    // ECS SoA buffers
    BUF_POSITION          = 0,   // float2[MAX_ENTITIES]
    BUF_VELOCITY          = 1,   // float2[MAX_ENTITIES]
    BUF_ENERGY            = 2,   // float[MAX_ENTITIES]
    BUF_GENOME            = 3,   // float[MAX_ENTITIES * GENOME_FLOATS]
    BUF_STATE             = 4,   // uint8_t[MAX_ENTITIES]
    BUF_AGE               = 5,   // float[MAX_ENTITIES]

    // Spatial hash
    BUF_HASH_KEYS         = 6,   // uint32_t[MAX_ENTITIES]
    BUF_HASH_VALUES       = 7,   // uint32_t[MAX_ENTITIES]
    BUF_CELL_START        = 8,   // uint32_t[GRID_CELLS * GRID_CELLS]
    BUF_CELL_END          = 9,   // uint32_t[GRID_CELLS * GRID_CELLS]

    // Sensory output
    BUF_NEAREST_FOOD      = 10,  // float2[MAX_ENTITIES] (relative vector)
    BUF_NEAREST_MATE      = 11,  // float2[MAX_ENTITIES] (relative vector)

    // Food
    BUF_FOOD_POS          = 12,  // float2[MAX_FOOD]
    BUF_FOOD_ACTIVE       = 13,  // uint8_t[MAX_FOOD]

    // Stream compaction
    BUF_ALIVE_PREFIX      = 14,  // uint32_t[MAX_ENTITIES]
    BUF_COMPACT_SCRATCH   = 15,  // large scratch for scatter

    // Counters & indirect args
    BUF_ENTITY_COUNT      = 16,  // atomic_uint
    BUF_BIRTH_COUNT       = 17,  // atomic_uint
    BUF_INDIRECT_ARGS     = 18,  // uint32_t[5]

    // Simulation parameters
    BUF_SIM_PARAMS        = 19,  // SimParams struct

    // Sort scratch
    BUF_SORT_TEMP_KEYS    = 20,  // uint32_t[MAX_ENTITIES]
    BUF_SORT_TEMP_VALS    = 21,  // uint32_t[MAX_ENTITIES]

    // Per-entity RNG
    BUF_RNG_STATE         = 22,  // uint32_t[MAX_ENTITIES]

    // Nearest neighbor indices
    BUF_NEAREST_FOOD_IDX  = 23,  // uint32_t[MAX_ENTITIES]
    BUF_NEAREST_MATE_IDX  = 24,  // uint32_t[MAX_ENTITIES]

    BUF_ICOSPHERE_VB      = 25,  // packed_float3[42] vertex positions
    BUF_ICOSPHERE_IB      = 26,  // uint16_t[240] triangle indices

    // Food spatial hash
    BUF_FOOD_HASH_KEYS    = 27,  // uint32_t[MAX_FOOD]
    BUF_FOOD_HASH_VALUES  = 28,  // uint32_t[MAX_FOOD]
    BUF_FOOD_CELL_START   = 29,  // uint32_t[GRID_CELLS * GRID_CELLS]
    BUF_FOOD_CELL_END     = 30,  // uint32_t[GRID_CELLS * GRID_CELLS]

    BUF_COUNT             = 31
};

// ─── Simulation Parameters (CPU → GPU) ────────────────────────────────────────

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
    float    mutationSigma;   // Dynamic mutation sigma (0.1-0.5)
    float    matingThreshold; // Cosine similarity threshold for speciation (0.1-0.9)
    float    predatorDrainMult;  // Energy drain multiplier for predators (default 3.0)
    float    predatorSpeedMult;  // Speed multiplier for predators (default 1.2)
    float    predatorEatRange;   // Attack range for predation (default 1.5)
    float    predatorEnergyGain; // Energy gained per kill (default 0.8)
    float    terrainScale;       // Noise frequency for terrain (default 8.0)
    float    slopeCostMult;      // Energy cost multiplier for traversing slopes (default 1.0)
    float    disasterX;          // Disaster center X
    float    disasterY;          // Disaster center Y
    float    disasterRadius;     // Disaster radius (0 = no active disaster)
};

// ─── Render Uniforms ──────────────────────────────────────────────────────────

struct RenderUniforms {
    simd_float4x4 viewProj;
    simd_float4x4 lightVP;
    simd_float3   cameraPos;
    float         worldSize;
    simd_float3   lightDir;
    float         time;
    float         zoom;
    float         shadowBias;
    float         nearZ;
    float         farZ;
};

struct ShadowUniforms {
    simd_float4x4 lightVP;
    float         worldSize;
    float         _pad[3];
};

struct SSAOParams {
    simd_float4x4 projection;
    float         projScaleX;
    float         projScaleY;
    float         radius;
    float         intensity;
    float         bias;
    float         nearZ;
    float         farZ;
    int32_t       kernelSize;
    simd_float2   texelSize;
    float         _pad[2];
};

struct CompositeParams {
    float bloomStrength;
    float vignetteStrength;
    float chromaticAberration;
    float ssaoEnabled;
};
