#include <metal_stdlib>
using namespace metal;

// ─── Simulation Constants (must match types.h) ───────────────────────────────

constant uint32_t MAX_ENTITIES     = 65536;
constant uint32_t MAX_FOOD         = 16384;
constant uint32_t GENOME_FLOATS    = 128;
constant uint32_t GRID_CELLS       = 256;
constant float    WORLD_SIZE       = 512.0;
constant float    CELL_SIZE        = 2.0; // WORLD_SIZE / GRID_CELLS

constant uint32_t NN_INPUTS  = 7;
constant uint32_t NN_HIDDEN  = 8;
constant uint32_t NN_OUTPUTS = 3;
constant uint32_t NN_WEIGHTS = 91;

constant uint8_t STATE_ALIVE      = 0x01;
constant uint8_t STATE_WANTS_MATE = 0x02;
constant uint8_t STATE_ATE        = 0x04;
constant uint8_t STATE_REPRODUCED = 0x08;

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
