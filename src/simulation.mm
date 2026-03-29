#include "simulation.h"
#include <cstring>
#include <cstdio>
#include <cmath>
#include <random>
#include <fstream>
#include <sstream>
#include <string>

// ─── Helpers ─────────────────────────────────────────────────────────────────

static std::string readFile(const char* path) {
    std::ifstream f(path);
    if (!f.is_open()) {
        fprintf(stderr, "Failed to open shader: %s\n", path);
        return "";
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static MTL::ComputePipelineState* makeComputePipeline(MTL::Device* dev, MTL::Library* lib, const char* name) {
    NS::String* fnName = NS::String::string(name, NS::UTF8StringEncoding);
    MTL::Function* fn = lib->newFunction(fnName);
    if (!fn) {
        fprintf(stderr, "Warning: compute function '%s' not found\n", name);
        return nullptr;
    }
    NS::Error* err = nullptr;
    MTL::ComputePipelineState* pso = dev->newComputePipelineState(fn, &err);
    fn->release();
    if (!pso) {
        fprintf(stderr, "Failed to create compute pipeline '%s': %s\n",
                name, err->localizedDescription()->utf8String());
    }
    return pso;
}

// ─── Buffer sizes ────────────────────────────────────────────────────────────

static size_t bufferSize(BufferIndex idx) {
    switch (idx) {
        case BUF_POSITION:          return MAX_ENTITIES * sizeof(float) * 2;
        case BUF_VELOCITY:          return MAX_ENTITIES * sizeof(float) * 2;
        case BUF_ENERGY:            return MAX_ENTITIES * sizeof(float);
        case BUF_GENOME:            return MAX_ENTITIES * GENOME_FLOATS * sizeof(float);
        case BUF_STATE:             return MAX_ENTITIES * sizeof(uint32_t); // padded for alignment
        case BUF_AGE:               return MAX_ENTITIES * sizeof(float);
        case BUF_HASH_KEYS:         return MAX_ENTITIES * sizeof(uint32_t);
        case BUF_HASH_VALUES:       return MAX_ENTITIES * sizeof(uint32_t);
        case BUF_CELL_START:        return GRID_CELLS * GRID_CELLS * sizeof(uint32_t);
        case BUF_CELL_END:          return GRID_CELLS * GRID_CELLS * sizeof(uint32_t);
        case BUF_NEAREST_FOOD:      return MAX_ENTITIES * sizeof(float) * 2;
        case BUF_NEAREST_MATE:      return MAX_ENTITIES * sizeof(float) * 2;
        case BUF_FOOD_POS:          return MAX_FOOD * sizeof(float) * 2;
        case BUF_FOOD_ACTIVE:       return MAX_FOOD * sizeof(uint32_t); // padded
        case BUF_ALIVE_PREFIX:      return MAX_ENTITIES * sizeof(uint32_t);
        case BUF_COMPACT_SCRATCH:   return MAX_ENTITIES * GENOME_FLOATS * sizeof(float);
        case BUF_ENTITY_COUNT:      return sizeof(uint32_t);
        case BUF_BIRTH_COUNT:       return sizeof(uint32_t);
        case BUF_INDIRECT_ARGS:     return 5 * sizeof(uint32_t);
        case BUF_SIM_PARAMS:        return sizeof(SimParams);
        case BUF_SORT_TEMP_KEYS:    return MAX_ENTITIES * sizeof(uint32_t);
        case BUF_SORT_TEMP_VALS:    return MAX_ENTITIES * sizeof(uint32_t);
        case BUF_RNG_STATE:         return MAX_ENTITIES * sizeof(uint32_t);
        case BUF_NEAREST_FOOD_IDX:  return MAX_ENTITIES * sizeof(uint32_t);
        case BUF_NEAREST_MATE_IDX:  return MAX_ENTITIES * sizeof(uint32_t);
        case BUF_FOOD_HASH_KEYS:    return MAX_FOOD * sizeof(uint32_t);
        case BUF_FOOD_HASH_VALUES:  return MAX_FOOD * sizeof(uint32_t);
        case BUF_FOOD_CELL_START:   return GRID_CELLS * GRID_CELLS * sizeof(uint32_t);
        case BUF_FOOD_CELL_END:     return GRID_CELLS * GRID_CELLS * sizeof(uint32_t);
        default: return 0;
    }
}

// ─── Constructor ─────────────────────────────────────────────────────────────

Simulation::Simulation(MTL::Device* device) : _device(device) {
    memset(_buffers, 0, sizeof(_buffers));

    // Default simulation parameters
    _params.dt             = 1.0f / 60.0f;
    _params.worldSize      = WORLD_SIZE;
    _params.cellSize       = CELL_SIZE;
    _params.entityCount    = 1000;
    _params.foodCount      = MAX_FOOD;
    _params.maxEntities    = MAX_ENTITIES;
    _params.maxFood        = MAX_FOOD;
    _params.gridCells      = GRID_CELLS;
    _params.energyPerFood  = 0.5f;
    _params.energyDrain    = 0.02f;
    _params.moveEnergyCost = 0.005f;
    _params.reproEnergyCost = 0.6f;
    _params.reproThreshold = 1.5f;
    _params.mutationRate   = 0.1f;
    _params.maxSpeed       = 3.0f;
    _params.foodSpawnRate  = 0.01f;
    _params.frameNumber    = 0;
    _params.time           = 0.0f;
    _params.mutationSigma  = 0.3f;

    allocateBuffers();

    // Compile shaders: read and concatenate all .metal files
    const char* shaderFiles[] = {
        "src/shaders/common.metal",
        "src/shaders/spatial_hash.metal",
        "src/shaders/neural_net.metal",
        "src/shaders/physics.metal",
        "src/shaders/stream_compact.metal",
        "src/shaders/evolution.metal",
        "src/shaders/render.metal",
        nullptr
    };

    std::string shaderSource;
    for (int i = 0; shaderFiles[i]; i++) {
        std::string content = readFile(shaderFiles[i]);
        if (i > 0) {
            // Strip any #include lines from non-common files (they're concatenated)
            // Also strip the "using namespace metal;" and "#include <metal_stdlib>"
            // since common.metal already has them
            std::string filtered;
            std::istringstream stream(content);
            std::string line;
            while (std::getline(stream, line)) {
                if (line.find("#include") != std::string::npos) continue;
                if (line.find("using namespace metal") != std::string::npos) continue;
                filtered += line + "\n";
            }
            shaderSource += filtered;
        } else {
            shaderSource += content;
        }
        shaderSource += "\n";
    }

    NS::Error* err = nullptr;
    NS::String* src = NS::String::string(shaderSource.c_str(), NS::UTF8StringEncoding);
    MTL::CompileOptions* opts = MTL::CompileOptions::alloc()->init();
    MTL::Library* library = _device->newLibrary(src, opts, &err);
    opts->release();

    if (!library) {
        fprintf(stderr, "Shader compilation failed: %s\n",
                err->localizedDescription()->utf8String());
        return;
    }

    createPipelines(library);
    library->release();

    seedInitialState();
}

Simulation::~Simulation() {
    for (int i = 0; i < BUF_COUNT; i++) {
        if (_buffers[i]) _buffers[i]->release();
    }
}

// ─── Buffer Allocation ──────────────────────────────────────────────────────

void Simulation::allocateBuffers() {
    for (int i = 0; i < BUF_COUNT; i++) {
        size_t sz = bufferSize((BufferIndex)i);
        if (sz > 0) {
            _buffers[i] = _device->newBuffer(sz, MTL::ResourceStorageModeShared);
            memset(_buffers[i]->contents(), 0, sz);
        }
    }
}

// ─── Pipeline Creation ──────────────────────────────────────────────────────

void Simulation::createPipelines(MTL::Library* lib) {
    // Compute pipelines
    _buildHashPipeline       = makeComputePipeline(_device, lib, "buildSpatialHash");
    _clearCellsPipeline      = makeComputePipeline(_device, lib, "clearCellRanges");
    _findCellRangesPipeline  = makeComputePipeline(_device, lib, "findCellRanges");
    _findNeighborsPipeline   = makeComputePipeline(_device, lib, "findNearestNeighbors");
    _bitonicSortPipeline     = makeComputePipeline(_device, lib, "bitonicSortStep");
    _buildFoodHashPipeline      = makeComputePipeline(_device, lib, "buildFoodHash");
    _clearFoodCellsPipeline     = makeComputePipeline(_device, lib, "clearFoodCells");
    _findFoodCellRangesPipeline = makeComputePipeline(_device, lib, "findFoodCellRanges");
    _bitonicSortFoodPipeline    = makeComputePipeline(_device, lib, "bitonicSortFoodStep");
    _neuralNetPipeline       = makeComputePipeline(_device, lib, "neuralNetForward");
    _physicsPipeline         = makeComputePipeline(_device, lib, "integratePhysics");
    _spawnFoodPipeline       = makeComputePipeline(_device, lib, "spawnFood");
    _compactPredicatePipeline = makeComputePipeline(_device, lib, "compactPredicate");
    _compactScatterSmallPipeline  = makeComputePipeline(_device, lib, "compactScatterSmall");
    _compactCopyBackSmallPipeline = makeComputePipeline(_device, lib, "compactCopyBackSmall");
    _compactScatterGenomePipeline = makeComputePipeline(_device, lib, "compactScatterGenome");
    _compactCopyBackGenomePipeline = makeComputePipeline(_device, lib, "compactCopyBackGenome");
    _crossoverPipeline       = makeComputePipeline(_device, lib, "crossoverAndSpawn");
    _mutationPipeline        = makeComputePipeline(_device, lib, "mutateGenome");
    _buildArgsPipeline       = makeComputePipeline(_device, lib, "buildDrawArgs");

    // Render pipelines
    auto makeFn = [&](const char* name) -> MTL::Function* {
        NS::String* s = NS::String::string(name, NS::UTF8StringEncoding);
        return lib->newFunction(s);
    };

    // Entity render pipeline
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("entityVertex"));
        desc->setFragmentFunction(makeFn("entityFragment"));
        desc->setRasterSampleCount(1);
        desc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
        desc->colorAttachments()->object(0)->setBlendingEnabled(true);
        desc->colorAttachments()->object(0)->setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
        desc->colorAttachments()->object(0)->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
        desc->colorAttachments()->object(0)->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
        desc->colorAttachments()->object(0)->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
        desc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);

        NS::Error* err = nullptr;
        _entityRenderPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_entityRenderPipeline) {
            fprintf(stderr, "Entity render pipeline failed: %s\n",
                    err->localizedDescription()->utf8String());
        }
        desc->release();
    }

    // Food render pipeline
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("foodVertex"));
        desc->setFragmentFunction(makeFn("foodFragment"));
        desc->setRasterSampleCount(1);
        desc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
        desc->colorAttachments()->object(0)->setBlendingEnabled(true);
        desc->colorAttachments()->object(0)->setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
        desc->colorAttachments()->object(0)->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
        desc->colorAttachments()->object(0)->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
        desc->colorAttachments()->object(0)->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
        desc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);

        NS::Error* err = nullptr;
        _foodRenderPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_foodRenderPipeline) {
            fprintf(stderr, "Food render pipeline failed: %s\n",
                    err->localizedDescription()->utf8String());
        }
        desc->release();
    }

    // Background render pipeline
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("backgroundVertex"));
        desc->setFragmentFunction(makeFn("backgroundFragment"));
        desc->setRasterSampleCount(1);
        desc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
        desc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);

        NS::Error* err = nullptr;
        _backgroundPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_backgroundPipeline) {
            fprintf(stderr, "Background render pipeline failed: %s\n",
                    err->localizedDescription()->utf8String());
        }
        desc->release();
    }
}

// ─── Seed Initial State ─────────────────────────────────────────────────────

void Simulation::seedInitialState() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> posDist(-WORLD_SIZE * 0.4f, WORLD_SIZE * 0.4f);
    std::normal_distribution<float> genomeDist(0.0f, 0.5f);
    std::uniform_int_distribution<uint32_t> seedDist(1, 0xFFFFFFFF);

    auto* positions = (simd_float2*)_buffers[BUF_POSITION]->contents();
    auto* velocities = (simd_float2*)_buffers[BUF_VELOCITY]->contents();
    auto* energy = (float*)_buffers[BUF_ENERGY]->contents();
    auto* genomes = (float*)_buffers[BUF_GENOME]->contents();
    auto* states = (uint8_t*)_buffers[BUF_STATE]->contents();
    auto* ages = (float*)_buffers[BUF_AGE]->contents();
    auto* rngStates = (uint32_t*)_buffers[BUF_RNG_STATE]->contents();

    for (uint32_t i = 0; i < _params.entityCount; i++) {
        positions[i] = simd_make_float2(posDist(rng), posDist(rng));
        velocities[i] = simd_make_float2(0.0f, 0.0f);
        energy[i] = 1.0f;
        states[i] = STATE_ALIVE;
        ages[i] = 0.0f;
        rngStates[i] = seedDist(rng);

        for (uint32_t j = 0; j < GENOME_FLOATS; j++) {
            genomes[i * GENOME_FLOATS + j] = genomeDist(rng);
        }
    }

    // Seed food
    auto* foodPos = (simd_float2*)_buffers[BUF_FOOD_POS]->contents();
    auto* foodActive = (uint8_t*)_buffers[BUF_FOOD_ACTIVE]->contents();

    for (uint32_t i = 0; i < _params.foodCount; i++) {
        foodPos[i] = simd_make_float2(posDist(rng), posDist(rng));
        foodActive[i] = 1;
    }

    // Initialize entity count
    auto* entityCount = (uint32_t*)_buffers[BUF_ENTITY_COUNT]->contents();
    *entityCount = _params.entityCount;
}

// ─── Reset ──────────────────────────────────────────────────────────────────

void Simulation::reset() {
    _params.entityCount = 1000;
    _params.foodCount   = MAX_FOOD;
    _params.frameNumber = 0;
    _params.time        = 0.0f;

    for (int i = 0; i < BUF_COUNT; i++) {
        if (_buffers[i]) {
            memset(_buffers[i]->contents(), 0, _buffers[i]->length());
        }
    }

    seedInitialState();
}

// ─── Dispatch helpers ───────────────────────────────────────────────────────

static MTL::Size threadgroups(uint32_t count, uint32_t threadsPerGroup) {
    uint32_t groups = (count + threadsPerGroup - 1) / threadsPerGroup;
    return MTL::Size(groups, 1, 1);
}

static const uint32_t THREADS_PER_GROUP = 256;

// ═══ FOOD SPATIAL HASH DISPATCH ═════════════════════════════════════════════

void Simulation::dispatchFoodSpatialHash(MTL::ComputeCommandEncoder* enc) {
    if (!_buildFoodHashPipeline) return;

    // 1. Build food hash
    enc->setComputePipelineState(_buildFoodHashPipeline);
    enc->setBuffer(_buffers[BUF_FOOD_POS],         0, 12);
    enc->setBuffer(_buffers[BUF_FOOD_ACTIVE],      0, 13);
    enc->setBuffer(_buffers[BUF_FOOD_HASH_KEYS],   0, 25);
    enc->setBuffer(_buffers[BUF_FOOD_HASH_VALUES], 0, 26);
    enc->setBuffer(_buffers[BUF_SIM_PARAMS],       0, 19);
    enc->dispatchThreadgroups(threadgroups(_params.foodCount, THREADS_PER_GROUP),
                              MTL::Size(THREADS_PER_GROUP, 1, 1));

    // 2. Bitonic sort food hash
    if (_bitonicSortFoodPipeline) {
        uint32_t n = _params.foodCount;
        uint32_t sortN = 1;
        while (sortN < n) sortN <<= 1;

        enc->setComputePipelineState(_bitonicSortFoodPipeline);
        enc->setBuffer(_buffers[BUF_FOOD_HASH_KEYS],   0, 25);
        enc->setBuffer(_buffers[BUF_FOOD_HASH_VALUES], 0, 26);

        for (uint32_t blockSize = 2; blockSize <= sortN; blockSize <<= 1) {
            for (uint32_t subBlockSize = blockSize >> 1; subBlockSize >= 1; subBlockSize >>= 1) {
                enc->setBytes(&blockSize,    sizeof(uint32_t), 20);
                enc->setBytes(&subBlockSize, sizeof(uint32_t), 21);
                enc->setBytes(&n,            sizeof(uint32_t), 22);
                enc->dispatchThreadgroups(threadgroups(sortN, THREADS_PER_GROUP),
                                          MTL::Size(THREADS_PER_GROUP, 1, 1));
            }
        }
    }

    // 3. Clear food cell ranges
    if (_clearFoodCellsPipeline) {
        uint32_t totalCells = GRID_CELLS * GRID_CELLS;
        enc->setComputePipelineState(_clearFoodCellsPipeline);
        enc->setBuffer(_buffers[BUF_FOOD_CELL_START], 0, 27);
        enc->setBuffer(_buffers[BUF_FOOD_CELL_END],   0, 28);
        enc->dispatchThreadgroups(threadgroups(totalCells, THREADS_PER_GROUP),
                                  MTL::Size(THREADS_PER_GROUP, 1, 1));
    }

    // 4. Find food cell ranges
    if (_findFoodCellRangesPipeline) {
        enc->setComputePipelineState(_findFoodCellRangesPipeline);
        enc->setBuffer(_buffers[BUF_FOOD_HASH_KEYS],  0, 25);
        enc->setBuffer(_buffers[BUF_FOOD_CELL_START],  0, 27);
        enc->setBuffer(_buffers[BUF_FOOD_CELL_END],    0, 28);
        enc->setBuffer(_buffers[BUF_SIM_PARAMS],       0, 19);
        enc->dispatchThreadgroups(threadgroups(_params.foodCount, THREADS_PER_GROUP),
                                  MTL::Size(THREADS_PER_GROUP, 1, 1));
    }
}

// ═══ SPATIAL HASH DISPATCH ══════════════════════════════════════════════════

void Simulation::dispatchSpatialHash(MTL::ComputeCommandEncoder* enc) {
    if (!_buildHashPipeline) return;

    // 1. Build hash keys + values
    enc->setComputePipelineState(_buildHashPipeline);
    enc->setBuffer(_buffers[BUF_POSITION],    0, BUF_POSITION);
    enc->setBuffer(_buffers[BUF_HASH_KEYS],   0, BUF_HASH_KEYS);
    enc->setBuffer(_buffers[BUF_HASH_VALUES], 0, BUF_HASH_VALUES);
    enc->setBuffer(_buffers[BUF_SIM_PARAMS],  0, BUF_SIM_PARAMS);
    enc->dispatchThreadgroups(threadgroups(_params.entityCount, THREADS_PER_GROUP),
                              MTL::Size(THREADS_PER_GROUP, 1, 1));

    // 2. Bitonic sort
    if (_bitonicSortPipeline) {
        uint32_t n = _params.entityCount;
        uint32_t sortN = 1;
        while (sortN < n) sortN <<= 1;

        enc->setComputePipelineState(_bitonicSortPipeline);
        enc->setBuffer(_buffers[BUF_HASH_KEYS],   0, BUF_HASH_KEYS);
        enc->setBuffer(_buffers[BUF_HASH_VALUES], 0, BUF_HASH_VALUES);

        for (uint32_t blockSize = 2; blockSize <= sortN; blockSize <<= 1) {
            for (uint32_t subBlockSize = blockSize >> 1; subBlockSize >= 1; subBlockSize >>= 1) {
                enc->setBytes(&blockSize,    sizeof(uint32_t), 20);
                enc->setBytes(&subBlockSize, sizeof(uint32_t), 21);
                enc->setBytes(&n,            sizeof(uint32_t), 22);
                enc->dispatchThreadgroups(threadgroups(sortN, THREADS_PER_GROUP),
                                          MTL::Size(THREADS_PER_GROUP, 1, 1));
            }
        }
    }

    // 3. Clear cell ranges
    if (_clearCellsPipeline) {
        uint32_t totalCells = GRID_CELLS * GRID_CELLS;
        enc->setComputePipelineState(_clearCellsPipeline);
        enc->setBuffer(_buffers[BUF_CELL_START], 0, BUF_CELL_START);
        enc->setBuffer(_buffers[BUF_CELL_END],   0, BUF_CELL_END);
        enc->dispatchThreadgroups(threadgroups(totalCells, THREADS_PER_GROUP),
                                  MTL::Size(THREADS_PER_GROUP, 1, 1));
    }

    // 4. Find cell ranges
    if (_findCellRangesPipeline) {
        enc->setComputePipelineState(_findCellRangesPipeline);
        enc->setBuffer(_buffers[BUF_HASH_KEYS],  0, BUF_HASH_KEYS);
        enc->setBuffer(_buffers[BUF_CELL_START],  0, BUF_CELL_START);
        enc->setBuffer(_buffers[BUF_CELL_END],    0, BUF_CELL_END);
        enc->setBuffer(_buffers[BUF_SIM_PARAMS],  0, BUF_SIM_PARAMS);
        enc->dispatchThreadgroups(threadgroups(_params.entityCount, THREADS_PER_GROUP),
                                  MTL::Size(THREADS_PER_GROUP, 1, 1));
    }

    // 5. Find nearest neighbors
    if (_findNeighborsPipeline) {
        enc->setComputePipelineState(_findNeighborsPipeline);
        enc->setBuffer(_buffers[BUF_POSITION],         0, BUF_POSITION);
        enc->setBuffer(_buffers[BUF_STATE],            0, BUF_STATE);
        enc->setBuffer(_buffers[BUF_ENERGY],           0, BUF_ENERGY);
        enc->setBuffer(_buffers[BUF_FOOD_POS],         0, BUF_FOOD_POS);
        enc->setBuffer(_buffers[BUF_FOOD_ACTIVE],      0, BUF_FOOD_ACTIVE);
        enc->setBuffer(_buffers[BUF_HASH_KEYS],        0, BUF_HASH_KEYS);
        enc->setBuffer(_buffers[BUF_HASH_VALUES],      0, BUF_HASH_VALUES);
        enc->setBuffer(_buffers[BUF_CELL_START],       0, BUF_CELL_START);
        enc->setBuffer(_buffers[BUF_CELL_END],         0, BUF_CELL_END);
        enc->setBuffer(_buffers[BUF_NEAREST_FOOD],     0, BUF_NEAREST_FOOD);
        enc->setBuffer(_buffers[BUF_NEAREST_MATE],     0, BUF_NEAREST_MATE);
        enc->setBuffer(_buffers[BUF_NEAREST_FOOD_IDX], 0, BUF_NEAREST_FOOD_IDX);
        enc->setBuffer(_buffers[BUF_NEAREST_MATE_IDX], 0, BUF_NEAREST_MATE_IDX);
        enc->setBuffer(_buffers[BUF_FOOD_HASH_KEYS],   0, 25);
        enc->setBuffer(_buffers[BUF_FOOD_HASH_VALUES], 0, 26);
        enc->setBuffer(_buffers[BUF_FOOD_CELL_START],  0, 27);
        enc->setBuffer(_buffers[BUF_FOOD_CELL_END],    0, 28);
        enc->setBuffer(_buffers[BUF_SIM_PARAMS],       0, BUF_SIM_PARAMS);
        enc->dispatchThreadgroups(threadgroups(_params.entityCount, THREADS_PER_GROUP),
                                  MTL::Size(THREADS_PER_GROUP, 1, 1));
    }
}

// ═══ NEURAL NET DISPATCH ════════════════════════════════════════════════════

void Simulation::dispatchNeuralNet(MTL::ComputeCommandEncoder* enc) {
    if (!_neuralNetPipeline) return;

    enc->setComputePipelineState(_neuralNetPipeline);
    enc->setBuffer(_buffers[BUF_NEAREST_FOOD], 0, BUF_NEAREST_FOOD);
    enc->setBuffer(_buffers[BUF_NEAREST_MATE], 0, BUF_NEAREST_MATE);
    enc->setBuffer(_buffers[BUF_ENERGY],       0, BUF_ENERGY);
    enc->setBuffer(_buffers[BUF_AGE],          0, BUF_AGE);
    enc->setBuffer(_buffers[BUF_GENOME],       0, BUF_GENOME);
    enc->setBuffer(_buffers[BUF_STATE],        0, BUF_STATE);
    enc->setBuffer(_buffers[BUF_VELOCITY],     0, BUF_VELOCITY);
    enc->setBuffer(_buffers[BUF_SIM_PARAMS],   0, BUF_SIM_PARAMS);
    enc->dispatchThreadgroups(threadgroups(_params.entityCount, THREADS_PER_GROUP),
                              MTL::Size(THREADS_PER_GROUP, 1, 1));
}

// ═══ PHYSICS DISPATCH ═══════════════════════════════════════════════════════

void Simulation::dispatchPhysics(MTL::ComputeCommandEncoder* enc) {
    if (_physicsPipeline) {
        enc->setComputePipelineState(_physicsPipeline);
        enc->setBuffer(_buffers[BUF_POSITION],         0, BUF_POSITION);
        enc->setBuffer(_buffers[BUF_VELOCITY],         0, BUF_VELOCITY);
        enc->setBuffer(_buffers[BUF_ENERGY],           0, BUF_ENERGY);
        enc->setBuffer(_buffers[BUF_AGE],              0, BUF_AGE);
        enc->setBuffer(_buffers[BUF_STATE],            0, BUF_STATE);
        enc->setBuffer(_buffers[BUF_FOOD_POS],         0, BUF_FOOD_POS);
        enc->setBuffer(_buffers[BUF_FOOD_ACTIVE],      0, BUF_FOOD_ACTIVE);
        enc->setBuffer(_buffers[BUF_NEAREST_FOOD],     0, BUF_NEAREST_FOOD);
        enc->setBuffer(_buffers[BUF_NEAREST_FOOD_IDX], 0, BUF_NEAREST_FOOD_IDX);
        enc->setBuffer(_buffers[BUF_SIM_PARAMS],       0, BUF_SIM_PARAMS);
        enc->dispatchThreadgroups(threadgroups(_params.entityCount, THREADS_PER_GROUP),
                                  MTL::Size(THREADS_PER_GROUP, 1, 1));
    }

    if (_spawnFoodPipeline) {
        enc->setComputePipelineState(_spawnFoodPipeline);
        enc->setBuffer(_buffers[BUF_FOOD_POS],    0, BUF_FOOD_POS);
        enc->setBuffer(_buffers[BUF_FOOD_ACTIVE], 0, BUF_FOOD_ACTIVE);
        enc->setBuffer(_buffers[BUF_RNG_STATE],   0, BUF_RNG_STATE);
        enc->setBuffer(_buffers[BUF_SIM_PARAMS],  0, BUF_SIM_PARAMS);
        enc->dispatchThreadgroups(threadgroups(_params.maxFood, THREADS_PER_GROUP),
                                  MTL::Size(THREADS_PER_GROUP, 1, 1));
    }
}

// ═══ COMPACTION DISPATCH ════════════════════════════════════════════════════

void Simulation::dispatchCompaction(MTL::CommandQueue* cmdQueue) {
    if (!_compactPredicatePipeline) return;

    // Step 1: GPU predicate kernel
    {
        MTL::CommandBuffer* cb = cmdQueue->commandBuffer();
        MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
        enc->setComputePipelineState(_compactPredicatePipeline);
        enc->setBuffer(_buffers[BUF_STATE],        0, BUF_STATE);
        enc->setBuffer(_buffers[BUF_ALIVE_PREFIX], 0, BUF_ALIVE_PREFIX);
        enc->setBuffer(_buffers[BUF_SIM_PARAMS],   0, BUF_SIM_PARAMS);
        enc->dispatchThreadgroups(threadgroups(MAX_ENTITIES, THREADS_PER_GROUP),
                                  MTL::Size(THREADS_PER_GROUP, 1, 1));
        enc->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
    }

    // Step 2: CPU prefix sum (unified memory, <1ms for 65K entries)
    auto* pred = (uint32_t*)_buffers[BUF_ALIVE_PREFIX]->contents();
    uint32_t n = _params.entityCount;
    uint32_t aliveCount = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t val = pred[i];
        pred[i] = aliveCount;   // exclusive prefix sum
        aliveCount += val;
    }

    if (aliveCount == 0 || aliveCount == n) {
        _params.entityCount = aliveCount;
        *(uint32_t*)_buffers[BUF_ENTITY_COUNT]->contents() = aliveCount;
        return; // nothing to compact
    }

    // Store old count, update to new count for copy-back kernel
    uint32_t oldCount = n;
    _params.entityCount = aliveCount;
    *(uint32_t*)_buffers[BUF_ENTITY_COUNT]->contents() = aliveCount;
    memcpy(_buffers[BUF_SIM_PARAMS]->contents(), &_params, sizeof(SimParams));

    // Step 3: GPU scatter small arrays → scratch, then copy back
    {
        MTL::CommandBuffer* cb = cmdQueue->commandBuffer();
        MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();

        // Use oldCount for scatter (source data still at old positions)
        SimParams scatterParams = _params;
        scatterParams.entityCount = oldCount;
        enc->setBytes(&scatterParams, sizeof(SimParams), BUF_SIM_PARAMS);

        // Scatter small
        if (_compactScatterSmallPipeline) {
            enc->setComputePipelineState(_compactScatterSmallPipeline);
            enc->setBuffer(_buffers[BUF_ALIVE_PREFIX],  0, BUF_ALIVE_PREFIX);
            enc->setBuffer(_buffers[BUF_STATE],         0, BUF_STATE);
            enc->setBuffer(_buffers[BUF_POSITION],      0, BUF_POSITION);
            enc->setBuffer(_buffers[BUF_VELOCITY],      0, BUF_VELOCITY);
            enc->setBuffer(_buffers[BUF_ENERGY],        0, BUF_ENERGY);
            enc->setBuffer(_buffers[BUF_AGE],           0, BUF_AGE);
            enc->setBuffer(_buffers[BUF_RNG_STATE],     0, BUF_RNG_STATE);
            enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], 0, BUF_COMPACT_SCRATCH);
            enc->dispatchThreadgroups(threadgroups(oldCount, THREADS_PER_GROUP),
                                      MTL::Size(THREADS_PER_GROUP, 1, 1));
        }

        // Copy back small (uses updated entityCount = aliveCount)
        if (_compactCopyBackSmallPipeline) {
            enc->setComputePipelineState(_compactCopyBackSmallPipeline);
            enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], 0, BUF_COMPACT_SCRATCH);
            enc->setBuffer(_buffers[BUF_POSITION],      0, BUF_POSITION);
            enc->setBuffer(_buffers[BUF_VELOCITY],      0, BUF_VELOCITY);
            enc->setBuffer(_buffers[BUF_ENERGY],        0, BUF_ENERGY);
            enc->setBuffer(_buffers[BUF_STATE],         0, BUF_STATE);
            enc->setBuffer(_buffers[BUF_AGE],           0, BUF_AGE);
            enc->setBuffer(_buffers[BUF_RNG_STATE],     0, BUF_RNG_STATE);
            enc->setBuffer(_buffers[BUF_SIM_PARAMS],    0, BUF_SIM_PARAMS);
            enc->dispatchThreadgroups(threadgroups(aliveCount, THREADS_PER_GROUP),
                                      MTL::Size(THREADS_PER_GROUP, 1, 1));
        }

        // Scatter genome
        if (_compactScatterGenomePipeline) {
            enc->setComputePipelineState(_compactScatterGenomePipeline);
            enc->setBuffer(_buffers[BUF_ALIVE_PREFIX],  0, BUF_ALIVE_PREFIX);
            enc->setBuffer(_buffers[BUF_STATE],         0, BUF_STATE);
            enc->setBuffer(_buffers[BUF_GENOME],        0, BUF_GENOME);
            enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], 0, BUF_COMPACT_SCRATCH);
            enc->setBytes(&scatterParams, sizeof(SimParams), BUF_SIM_PARAMS);
            enc->dispatchThreadgroups(threadgroups(oldCount, THREADS_PER_GROUP),
                                      MTL::Size(THREADS_PER_GROUP, 1, 1));
        }

        // Copy back genome
        if (_compactCopyBackGenomePipeline) {
            enc->setComputePipelineState(_compactCopyBackGenomePipeline);
            enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], 0, BUF_COMPACT_SCRATCH);
            enc->setBuffer(_buffers[BUF_GENOME],        0, BUF_GENOME);
            enc->setBuffer(_buffers[BUF_SIM_PARAMS],    0, BUF_SIM_PARAMS);
            enc->dispatchThreadgroups(threadgroups(aliveCount, THREADS_PER_GROUP),
                                      MTL::Size(THREADS_PER_GROUP, 1, 1));
        }

        enc->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
    }
}

// ═══ EVOLUTION DISPATCH ═════════════════════════════════════════════════════

void Simulation::dispatchEvolution(MTL::ComputeCommandEncoder* enc) {
    if (!_crossoverPipeline || !_mutationPipeline) return;

    // Zero birth count
    *(uint32_t*)_buffers[BUF_BIRTH_COUNT]->contents() = 0;

    // Crossover
    enc->setComputePipelineState(_crossoverPipeline);
    enc->setBuffer(_buffers[BUF_POSITION],         0, BUF_POSITION);
    enc->setBuffer(_buffers[BUF_VELOCITY],         0, BUF_VELOCITY);
    enc->setBuffer(_buffers[BUF_ENERGY],           0, BUF_ENERGY);
    enc->setBuffer(_buffers[BUF_GENOME],           0, BUF_GENOME);
    enc->setBuffer(_buffers[BUF_STATE],            0, BUF_STATE);
    enc->setBuffer(_buffers[BUF_AGE],              0, BUF_AGE);
    enc->setBuffer(_buffers[BUF_NEAREST_MATE_IDX], 0, BUF_NEAREST_MATE_IDX);
    enc->setBuffer(_buffers[BUF_RNG_STATE],        0, BUF_RNG_STATE);
    enc->setBuffer(_buffers[BUF_BIRTH_COUNT],      0, BUF_BIRTH_COUNT);
    enc->setBuffer(_buffers[BUF_SIM_PARAMS],       0, BUF_SIM_PARAMS);
    enc->dispatchThreadgroups(threadgroups(_params.entityCount, THREADS_PER_GROUP),
                              MTL::Size(THREADS_PER_GROUP, 1, 1));

    // Mutation
    enc->setComputePipelineState(_mutationPipeline);
    enc->setBuffer(_buffers[BUF_GENOME],      0, BUF_GENOME);
    enc->setBuffer(_buffers[BUF_RNG_STATE],   0, BUF_RNG_STATE);
    enc->setBuffer(_buffers[BUF_SIM_PARAMS],  0, BUF_SIM_PARAMS);
    enc->setBuffer(_buffers[BUF_BIRTH_COUNT], 0, BUF_BIRTH_COUNT);
    enc->dispatchThreadgroups(threadgroups(MAX_ENTITIES, THREADS_PER_GROUP),
                              MTL::Size(THREADS_PER_GROUP, 1, 1));
}

// ─── Main simulation step ───────────────────────────────────────────────────

void Simulation::step(MTL::CommandQueue* cmdQueue, float dt) {
    _params.dt = dt;
    _params.time += dt;
    _params.frameNumber++;

    // Upload SimParams to GPU
    memcpy(_buffers[BUF_SIM_PARAMS]->contents(), &_params, sizeof(SimParams));

    // Stages 1-3: Food Hash, Spatial Hash, Neural Net, Physics (single command buffer)
    {
        MTL::CommandBuffer* cmdBuf = cmdQueue->commandBuffer();

        {
            MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
            dispatchFoodSpatialHash(enc);
            enc->endEncoding();
        }
        {
            MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
            dispatchSpatialHash(enc);
            enc->endEncoding();
        }
        {
            MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
            dispatchNeuralNet(enc);
            enc->endEncoding();
        }
        {
            MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
            dispatchPhysics(enc);
            enc->endEncoding();
        }

        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();
    }

    // Stage 4: Stream Compaction (needs CPU prefix sum between GPU passes)
    dispatchCompaction(cmdQueue);

    // Dynamic mutation rate (after compaction, before evolution)
    {
        auto* energyBuf = (float*)_buffers[BUF_ENERGY]->contents();
        float meanE = 0.0f;
        for (uint32_t i = 0; i < _params.entityCount; i++) {
            meanE += energyBuf[i];
        }
        if (_params.entityCount > 0) {
            meanE /= (float)_params.entityCount;
            float varE = 0.0f;
            for (uint32_t i = 0; i < _params.entityCount; i++) {
                float diff = energyBuf[i] - meanE;
                varE += diff * diff;
            }
            varE /= (float)_params.entityCount;
            _params.mutationSigma = 0.1f + 0.4f * expf(-varE * 2.0f);
        } else {
            _params.mutationSigma = 0.3f;
        }
    }

    // Stage 5: Evolution (new command buffer after compaction)
    {
        memcpy(_buffers[BUF_SIM_PARAMS]->contents(), &_params, sizeof(SimParams));
        MTL::CommandBuffer* cmdBuf = cmdQueue->commandBuffer();
        MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
        dispatchEvolution(enc);
        enc->endEncoding();
        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();
    }

    // Entity count GPU sync — read birth count after evolution
    {
        uint32_t births = *(uint32_t*)_buffers[BUF_BIRTH_COUNT]->contents();
        _params.entityCount = std::min(_params.entityCount + births, (uint32_t)MAX_ENTITIES);
    }

    // Population floor — respawn entities if population drops too low
    if (_params.entityCount < 100) {
        std::mt19937 rng(_params.frameNumber);
        std::uniform_real_distribution<float> posDist(-WORLD_SIZE * 0.4f, WORLD_SIZE * 0.4f);
        std::normal_distribution<float> genomeDist(0.0f, 0.5f);
        std::uniform_int_distribution<uint32_t> seedDist(1, 0xFFFFFFFF);

        auto* positions = (simd_float2*)_buffers[BUF_POSITION]->contents();
        auto* velocities = (simd_float2*)_buffers[BUF_VELOCITY]->contents();
        auto* energyBuf = (float*)_buffers[BUF_ENERGY]->contents();
        auto* genomes = (float*)_buffers[BUF_GENOME]->contents();
        auto* states = (uint8_t*)_buffers[BUF_STATE]->contents();
        auto* ages = (float*)_buffers[BUF_AGE]->contents();
        auto* rngStates = (uint32_t*)_buffers[BUF_RNG_STATE]->contents();

        uint32_t toSpawn = 100 - _params.entityCount;
        for (uint32_t i = 0; i < toSpawn; i++) {
            uint32_t idx = _params.entityCount + i;
            if (idx >= MAX_ENTITIES) break;
            positions[idx] = simd_make_float2(posDist(rng), posDist(rng));
            velocities[idx] = simd_make_float2(0.0f, 0.0f);
            energyBuf[idx] = 1.0f;
            states[idx] = STATE_ALIVE;
            ages[idx] = 0.0f;
            rngStates[idx] = seedDist(rng);
            for (uint32_t j = 0; j < GENOME_FLOATS; j++) {
                genomes[idx * GENOME_FLOATS + j] = genomeDist(rng);
            }
        }
        _params.entityCount = std::min(_params.entityCount + toSpawn, (uint32_t)MAX_ENTITIES);
    }
}

// ─── Render ─────────────────────────────────────────────────────────────────

void Simulation::render(MTL::CommandBuffer* cmdBuf, MTL::Texture* target,
                        MTL::Texture* depthTex, const RenderUniforms& uniforms) {
    // Upload render uniforms to SimParams buffer slot (reuse for render)
    // We use a separate constant buffer approach: pass uniforms inline

    MTL::RenderPassDescriptor* rpd = MTL::RenderPassDescriptor::alloc()->init();
    rpd->colorAttachments()->object(0)->setTexture(target);
    rpd->colorAttachments()->object(0)->setLoadAction(MTL::LoadActionClear);
    rpd->colorAttachments()->object(0)->setClearColor(MTL::ClearColor(0.04, 0.04, 0.06, 1.0));
    rpd->colorAttachments()->object(0)->setStoreAction(MTL::StoreActionStore);
    rpd->depthAttachment()->setTexture(depthTex);
    rpd->depthAttachment()->setLoadAction(MTL::LoadActionClear);
    rpd->depthAttachment()->setClearDepth(1.0);
    rpd->depthAttachment()->setStoreAction(MTL::StoreActionDontCare);

    MTL::RenderCommandEncoder* enc = cmdBuf->renderCommandEncoder(rpd);
    rpd->release();

    // Background
    if (_backgroundPipeline) {
        enc->setRenderPipelineState(_backgroundPipeline);
        enc->setFragmentBytes(&uniforms, sizeof(RenderUniforms), 19);
        enc->drawPrimitives(MTL::PrimitiveTypeTriangle, (NS::UInteger)0, (NS::UInteger)3);
    }

    // Food
    if (_foodRenderPipeline) {
        enc->setRenderPipelineState(_foodRenderPipeline);
        enc->setVertexBuffer(_buffers[BUF_FOOD_POS],    0, 12);
        enc->setVertexBuffer(_buffers[BUF_FOOD_ACTIVE], 0, 13);
        enc->setVertexBytes(&uniforms, sizeof(RenderUniforms), 19);
        enc->drawPrimitives(MTL::PrimitiveTypeTriangle, (NS::UInteger)0, (NS::UInteger)3,
                           (NS::UInteger)_params.foodCount);
    }

    // Entities
    if (_entityRenderPipeline) {
        enc->setRenderPipelineState(_entityRenderPipeline);
        enc->setVertexBuffer(_buffers[BUF_POSITION], 0, 0);
        enc->setVertexBuffer(_buffers[BUF_VELOCITY], 0, 1);
        enc->setVertexBuffer(_buffers[BUF_ENERGY],   0, 2);
        enc->setVertexBuffer(_buffers[BUF_GENOME],   0, 3);
        enc->setVertexBuffer(_buffers[BUF_STATE],    0, 4);
        enc->setVertexBuffer(_buffers[BUF_AGE],      0, 5);
        enc->setVertexBytes(&uniforms, sizeof(RenderUniforms), 19);
        enc->drawPrimitives(MTL::PrimitiveTypeTriangle, (NS::UInteger)0, (NS::UInteger)3,
                           (NS::UInteger)_params.entityCount);
    }

    enc->endEncoding();
}
