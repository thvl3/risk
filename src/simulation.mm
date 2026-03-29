#include "simulation.h"
#include <cstring>
#include <cstdio>
#include <cmath>
#include <random>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <map>
#include <algorithm>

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
        case BUF_ICOSPHERE_VB:      return 42 * sizeof(float) * 3;  // packed_float3
        case BUF_ICOSPHERE_IB:      return 240 * sizeof(uint16_t);
        case BUF_FOOD_HASH_KEYS:    return MAX_FOOD * sizeof(uint32_t);
        case BUF_FOOD_HASH_VALUES:  return MAX_FOOD * sizeof(uint32_t);
        case BUF_FOOD_CELL_START:   return GRID_CELLS * GRID_CELLS * sizeof(uint32_t);
        case BUF_FOOD_CELL_END:     return GRID_CELLS * GRID_CELLS * sizeof(uint32_t);
        default: return 0;
    }
}

// ─── Constructor ─────────────────────────────────────────────────────────────

Simulation::Simulation(MTL::Device* device) : _device(device),
    _entity3DPipeline(nullptr), _entityShadowPipeline(nullptr),
    _food3DPipeline(nullptr), _foodShadowPipeline(nullptr),
    _ground3DPipeline(nullptr), _depthState(nullptr),
    _ssaoPipeline(nullptr), _ssaoBlurPipeline(nullptr),
    _bloomExtractPipeline(nullptr), _bloomBlurPipeline(nullptr),
    _compositePipeline(nullptr),
    _shadowMapTex(nullptr), _hdrTexture(nullptr), _sceneDepthTex(nullptr),
    _ssaoTexture(nullptr), _ssaoBlurTexture(nullptr),
    _bloomTexA(nullptr), _bloomTexB(nullptr),
    _ssaoKernelBuf(nullptr),
    _icosphereVB(nullptr), _icosphereIB(nullptr), _icosphereIndexCount(0),
    _cliffVB(nullptr), _cliffIB(nullptr), _cliffIndexCount(0),
    _cliffPipeline(nullptr), _cliffShadowPipeline(nullptr),
    _treeMeshVB(nullptr), _treeMeshIB(nullptr), _treeIndexCount(0),
    _treePositions(nullptr), _treeVariation(nullptr), _treeCount(0),
    _treePipeline(nullptr), _treeShadowPipeline(nullptr)
{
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
    generateIcosphere();
    generateCliffMesh();
    generateTrees();
    generateSSAOKernel();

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
    if (_icosphereVB) _icosphereVB->release();
    if (_icosphereIB) _icosphereIB->release();
    if (_ssaoKernelBuf) _ssaoKernelBuf->release();
    if (_shadowMapTex) _shadowMapTex->release();
    if (_hdrTexture) _hdrTexture->release();
    if (_sceneDepthTex) _sceneDepthTex->release();
    if (_ssaoTexture) _ssaoTexture->release();
    if (_ssaoBlurTexture) _ssaoBlurTexture->release();
    if (_bloomTexA) _bloomTexA->release();
    if (_bloomTexB) _bloomTexB->release();
    if (_entity3DPipeline) _entity3DPipeline->release();
    if (_entityShadowPipeline) _entityShadowPipeline->release();
    if (_food3DPipeline) _food3DPipeline->release();
    if (_foodShadowPipeline) _foodShadowPipeline->release();
    if (_ground3DPipeline) _ground3DPipeline->release();
    if (_depthState) _depthState->release();
    if (_ssaoPipeline) _ssaoPipeline->release();
    if (_ssaoBlurPipeline) _ssaoBlurPipeline->release();
    if (_bloomExtractPipeline) _bloomExtractPipeline->release();
    if (_bloomBlurPipeline) _bloomBlurPipeline->release();
    if (_compositePipeline) _compositePipeline->release();
    if (_cliffVB) _cliffVB->release();
    if (_cliffIB) _cliffIB->release();
    if (_cliffPipeline) _cliffPipeline->release();
    if (_cliffShadowPipeline) _cliffShadowPipeline->release();
    if (_treeMeshVB) _treeMeshVB->release();
    if (_treeMeshIB) _treeMeshIB->release();
    if (_treePositions) _treePositions->release();
    if (_treeVariation) _treeVariation->release();
    if (_treePipeline) _treePipeline->release();
    if (_treeShadowPipeline) _treeShadowPipeline->release();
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

    // Entity 3D pipeline (HDR + Depth)
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("entityVertex3D"));
        desc->setFragmentFunction(makeFn("entityFragment3D"));
        desc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatRGBA16Float);
        desc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
        NS::Error* err = nullptr;
        _entity3DPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_entity3DPipeline) fprintf(stderr, "entity3D pipeline failed: %s\n", err->localizedDescription()->utf8String());
        desc->release();
    }

    // Entity shadow pipeline (depth only, no color attachment)
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("entityShadowVertex"));
        desc->setFragmentFunction(nullptr);
        desc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
        desc->setRasterizationEnabled(true);
        NS::Error* err = nullptr;
        _entityShadowPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_entityShadowPipeline) fprintf(stderr, "entityShadow pipeline failed: %s\n", err->localizedDescription()->utf8String());
        desc->release();
    }

    // Food 3D pipeline
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("food3DVertex"));
        desc->setFragmentFunction(makeFn("food3DFragment"));
        desc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatRGBA16Float);
        desc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
        NS::Error* err = nullptr;
        _food3DPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_food3DPipeline) fprintf(stderr, "food3D pipeline failed: %s\n", err->localizedDescription()->utf8String());
        desc->release();
    }

    // Food shadow pipeline
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("foodShadowVertex"));
        desc->setFragmentFunction(nullptr);
        desc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
        desc->setRasterizationEnabled(true);
        NS::Error* err = nullptr;
        _foodShadowPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_foodShadowPipeline) fprintf(stderr, "foodShadow pipeline failed: %s\n", err->localizedDescription()->utf8String());
        desc->release();
    }

    // Ground pipeline
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("ground3DVertex"));
        desc->setFragmentFunction(makeFn("ground3DFragment"));
        desc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatRGBA16Float);
        desc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
        NS::Error* err = nullptr;
        _ground3DPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_ground3DPipeline) fprintf(stderr, "ground3D pipeline failed: %s\n", err->localizedDescription()->utf8String());
        desc->release();
    }

    // SSAO pipeline (R8Unorm output)
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("fullscreenVertex"));
        desc->setFragmentFunction(makeFn("ssaoFragment"));
        desc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatR8Unorm);
        NS::Error* err = nullptr;
        _ssaoPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_ssaoPipeline) fprintf(stderr, "SSAO pipeline failed: %s\n", err->localizedDescription()->utf8String());
        desc->release();
    }

    // SSAO blur pipeline (R8Unorm output)
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("fullscreenVertex"));
        desc->setFragmentFunction(makeFn("ssaoBlurFragment"));
        desc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatR8Unorm);
        NS::Error* err = nullptr;
        _ssaoBlurPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_ssaoBlurPipeline) fprintf(stderr, "SSAO blur pipeline failed: %s\n", err->localizedDescription()->utf8String());
        desc->release();
    }

    // Bloom extract pipeline (half-res RGBA16Float)
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("fullscreenVertex"));
        desc->setFragmentFunction(makeFn("bloomExtract"));
        desc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatRGBA16Float);
        NS::Error* err = nullptr;
        _bloomExtractPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_bloomExtractPipeline) fprintf(stderr, "bloom extract pipeline failed: %s\n", err->localizedDescription()->utf8String());
        desc->release();
    }

    // Bloom blur pipeline (half-res RGBA16Float)
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("fullscreenVertex"));
        desc->setFragmentFunction(makeFn("bloomBlur"));
        desc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatRGBA16Float);
        NS::Error* err = nullptr;
        _bloomBlurPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_bloomBlurPipeline) fprintf(stderr, "bloom blur pipeline failed: %s\n", err->localizedDescription()->utf8String());
        desc->release();
    }

    // Composite pipeline (final output to BGRA8Unorm drawable)
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("fullscreenVertex"));
        desc->setFragmentFunction(makeFn("compositeFragment"));
        desc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
        NS::Error* err = nullptr;
        _compositePipeline = _device->newRenderPipelineState(desc, &err);
        if (!_compositePipeline) fprintf(stderr, "composite pipeline failed: %s\n", err->localizedDescription()->utf8String());
        desc->release();
    }

    // Cliff pipeline (HDR + Depth)
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("cliffVertex"));
        desc->setFragmentFunction(makeFn("cliffFragment"));
        desc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatRGBA16Float);
        desc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
        NS::Error* err = nullptr;
        _cliffPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_cliffPipeline) fprintf(stderr, "cliff pipeline failed: %s\n", err->localizedDescription()->utf8String());
        desc->release();
    }
    // Cliff shadow pipeline
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("cliffShadowVertex"));
        desc->setFragmentFunction(nullptr);
        desc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
        desc->setRasterizationEnabled(true);
        NS::Error* err = nullptr;
        _cliffShadowPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_cliffShadowPipeline) fprintf(stderr, "cliff shadow pipeline failed: %s\n", err->localizedDescription()->utf8String());
        desc->release();
    }
    // Tree pipeline
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("treeVertex"));
        desc->setFragmentFunction(makeFn("treeFragment"));
        desc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatRGBA16Float);
        desc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
        NS::Error* err = nullptr;
        _treePipeline = _device->newRenderPipelineState(desc, &err);
        if (!_treePipeline) fprintf(stderr, "tree pipeline failed: %s\n", err->localizedDescription()->utf8String());
        desc->release();
    }
    // Tree shadow pipeline
    {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(makeFn("treeShadowVertex"));
        desc->setFragmentFunction(nullptr);
        desc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
        desc->setRasterizationEnabled(true);
        NS::Error* err = nullptr;
        _treeShadowPipeline = _device->newRenderPipelineState(desc, &err);
        if (!_treeShadowPipeline) fprintf(stderr, "tree shadow pipeline failed: %s\n", err->localizedDescription()->utf8String());
        desc->release();
    }

    // Depth stencil state
    {
        MTL::DepthStencilDescriptor* desc = MTL::DepthStencilDescriptor::alloc()->init();
        desc->setDepthCompareFunction(MTL::CompareFunctionLess);
        desc->setDepthWriteEnabled(true);
        _depthState = _device->newDepthStencilState(desc);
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
    enc->setBuffer(_buffers[BUF_FOOD_HASH_KEYS],   0, BUF_FOOD_HASH_KEYS);
    enc->setBuffer(_buffers[BUF_FOOD_HASH_VALUES], 0, BUF_FOOD_HASH_VALUES);
    enc->setBuffer(_buffers[BUF_SIM_PARAMS],       0, BUF_SIM_PARAMS);
    enc->dispatchThreadgroups(threadgroups(_params.foodCount, THREADS_PER_GROUP),
                              MTL::Size(THREADS_PER_GROUP, 1, 1));

    // 2. Bitonic sort food hash
    if (_bitonicSortFoodPipeline) {
        uint32_t n = _params.foodCount;
        uint32_t sortN = 1;
        while (sortN < n) sortN <<= 1;

        enc->setComputePipelineState(_bitonicSortFoodPipeline);
        enc->setBuffer(_buffers[BUF_FOOD_HASH_KEYS],   0, BUF_FOOD_HASH_KEYS);
        enc->setBuffer(_buffers[BUF_FOOD_HASH_VALUES], 0, BUF_FOOD_HASH_VALUES);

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
        enc->setBuffer(_buffers[BUF_FOOD_CELL_START], 0, BUF_FOOD_CELL_START);
        enc->setBuffer(_buffers[BUF_FOOD_CELL_END],   0, BUF_FOOD_CELL_END);
        enc->dispatchThreadgroups(threadgroups(totalCells, THREADS_PER_GROUP),
                                  MTL::Size(THREADS_PER_GROUP, 1, 1));
    }

    // 4. Find food cell ranges
    if (_findFoodCellRangesPipeline) {
        enc->setComputePipelineState(_findFoodCellRangesPipeline);
        enc->setBuffer(_buffers[BUF_FOOD_HASH_KEYS],  0, BUF_FOOD_HASH_KEYS);
        enc->setBuffer(_buffers[BUF_FOOD_CELL_START],  0, BUF_FOOD_CELL_START);
        enc->setBuffer(_buffers[BUF_FOOD_CELL_END],    0, BUF_FOOD_CELL_END);
        enc->setBuffer(_buffers[BUF_SIM_PARAMS],       0, BUF_SIM_PARAMS);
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
        enc->setBuffer(_buffers[BUF_FOOD_HASH_KEYS],   0, BUF_FOOD_HASH_KEYS);
        enc->setBuffer(_buffers[BUF_FOOD_HASH_VALUES], 0, BUF_FOOD_HASH_VALUES);
        enc->setBuffer(_buffers[BUF_FOOD_CELL_START],  0, BUF_FOOD_CELL_START);
        enc->setBuffer(_buffers[BUF_FOOD_CELL_END],    0, BUF_FOOD_CELL_END);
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

// ─── Icosphere Generation ───────────────────────────────────────────────────

void Simulation::generateIcosphere() {
    float t = (1.0f + sqrtf(5.0f)) / 2.0f;

    std::vector<simd_float3> verts = {
        simd_normalize(simd_make_float3(-1,  t,  0)),
        simd_normalize(simd_make_float3( 1,  t,  0)),
        simd_normalize(simd_make_float3(-1, -t,  0)),
        simd_normalize(simd_make_float3( 1, -t,  0)),
        simd_normalize(simd_make_float3( 0, -1,  t)),
        simd_normalize(simd_make_float3( 0,  1,  t)),
        simd_normalize(simd_make_float3( 0, -1, -t)),
        simd_normalize(simd_make_float3( 0,  1, -t)),
        simd_normalize(simd_make_float3( t,  0, -1)),
        simd_normalize(simd_make_float3( t,  0,  1)),
        simd_normalize(simd_make_float3(-t,  0, -1)),
        simd_normalize(simd_make_float3(-t,  0,  1)),
    };

    std::vector<uint16_t> indices = {
        0,11,5,  0,5,1,  0,1,7,  0,7,10, 0,10,11,
        1,5,9,   5,11,4, 11,10,2, 10,7,6, 7,1,8,
        3,9,4,   3,4,2,  3,2,6,  3,6,8,  3,8,9,
        4,9,5,   2,4,11, 6,2,10, 8,6,7,  9,8,1,
    };

    // Subdivide once with midpoint cache
    std::map<uint32_t, uint16_t> cache;
    auto getMid = [&](uint16_t a, uint16_t b) -> uint16_t {
        uint32_t key = ((uint32_t)std::min(a,b) << 16) | (uint32_t)std::max(a,b);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
        simd_float3 mid = simd_normalize((verts[a] + verts[b]) * 0.5f);
        verts.push_back(mid);
        uint16_t m = (uint16_t)(verts.size() - 1);
        cache[key] = m;
        return m;
    };

    std::vector<uint16_t> newIndices;
    for (size_t i = 0; i < indices.size(); i += 3) {
        uint16_t a = indices[i], b = indices[i+1], c = indices[i+2];
        uint16_t ab = getMid(a, b);
        uint16_t bc = getMid(b, c);
        uint16_t ca = getMid(c, a);
        newIndices.insert(newIndices.end(), {a,ab,ca, b,bc,ab, c,ca,bc, ab,bc,ca});
    }
    indices = newIndices;

    _icosphereIndexCount = (uint32_t)indices.size();

    // Upload to GPU buffers
    struct PackedFloat3 { float x, y, z; };
    _icosphereVB = _device->newBuffer(verts.size() * sizeof(PackedFloat3), MTL::ResourceStorageModeShared);
    auto* vbData = (PackedFloat3*)_icosphereVB->contents();
    for (size_t i = 0; i < verts.size(); i++) {
        vbData[i] = {verts[i].x, verts[i].y, verts[i].z};
    }

    _icosphereIB = _device->newBuffer(indices.size() * sizeof(uint16_t), MTL::ResourceStorageModeShared);
    memcpy(_icosphereIB->contents(), indices.data(), indices.size() * sizeof(uint16_t));

    fprintf(stderr, "Icosphere: %zu vertices, %u indices\n", verts.size(), _icosphereIndexCount);
}

// ─── Cliff Mesh Generation ──────────────────────────────────────────────────

void Simulation::generateCliffMesh() {
    struct CliffVert { float pos[3]; float norm[3]; };
    std::vector<CliffVert> verts;
    std::vector<uint16_t> indices;

    float hw = WORLD_SIZE * 0.5f;
    int segs = 64;

    // Helper to add one wall side
    auto addWall = [&](simd_float3 start, simd_float3 end, simd_float3 outwardNormal) {
        for (int i = 0; i <= segs; i++) {
            float t = (float)i / (float)segs;
            simd_float3 p = start + (end - start) * t;

            // Noise for jagged cliff top
            float topNoise = sinf(t * 15.0f + p.x * 0.1f) * 1.5f + cosf(t * 23.0f + p.z * 0.15f) * 1.0f;
            float topY = 10.0f + topNoise;
            float botY = -8.0f;

            uint16_t base = (uint16_t)verts.size();
            verts.push_back({{p.x, botY, p.z}, {outwardNormal.x, outwardNormal.y, outwardNormal.z}});
            verts.push_back({{p.x, topY, p.z}, {outwardNormal.x, outwardNormal.y, outwardNormal.z}});

            if (i < segs) {
                uint16_t bl = base;
                uint16_t tl = base + 1;
                uint16_t br = base + 2;
                uint16_t tr = base + 3;
                // CCW winding facing inward (camera looks from inside)
                indices.insert(indices.end(), {bl, tl, br, br, tl, tr});
            }
        }
    };

    // Four sides — normals face INWARD (camera looks from inside)
    addWall(simd_make_float3(-hw, 0, -hw), simd_make_float3( hw, 0, -hw), simd_make_float3(0, 0,  1)); // front wall, faces +Z
    addWall(simd_make_float3( hw, 0, -hw), simd_make_float3( hw, 0,  hw), simd_make_float3(-1, 0, 0)); // right wall, faces -X
    addWall(simd_make_float3( hw, 0,  hw), simd_make_float3(-hw, 0,  hw), simd_make_float3(0, 0, -1)); // back wall, faces -Z
    addWall(simd_make_float3(-hw, 0,  hw), simd_make_float3(-hw, 0, -hw), simd_make_float3(1, 0,  0)); // left wall, faces +X

    _cliffIndexCount = (uint32_t)indices.size();
    _cliffVB = _device->newBuffer(verts.data(), verts.size() * sizeof(CliffVert), MTL::ResourceStorageModeShared);
    _cliffIB = _device->newBuffer(indices.data(), indices.size() * sizeof(uint16_t), MTL::ResourceStorageModeShared);

    fprintf(stderr, "Cliff: %zu vertices, %u indices\n", verts.size(), _cliffIndexCount);
}

// ─── Tree Generation ────────────────────────────────────────────────────────

void Simulation::generateTrees() {
    struct TreeVert { float pos[3]; float norm[3]; };
    std::vector<TreeVert> verts;
    std::vector<uint16_t> indices;

    // Trunk: 6-sided prism, height 6, radius 0.4
    int sides = 6;
    float trunkR = 0.4f;
    float trunkH = 6.0f;
    for (int i = 0; i < sides; i++) {
        float a0 = (float)i / sides * 2.0f * M_PI;
        float a1 = (float)(i + 1) / sides * 2.0f * M_PI;
        float nx = (cosf(a0) + cosf(a1)) * 0.5f;
        float nz = (sinf(a0) + sinf(a1)) * 0.5f;
        float nl = sqrtf(nx*nx + nz*nz);
        nx /= nl; nz /= nl;

        uint16_t base = (uint16_t)verts.size();
        verts.push_back({{cosf(a0)*trunkR, 0, sinf(a0)*trunkR}, {nx, 0, nz}});
        verts.push_back({{cosf(a0)*trunkR, trunkH, sinf(a0)*trunkR}, {nx, 0, nz}});
        verts.push_back({{cosf(a1)*trunkR, 0, sinf(a1)*trunkR}, {nx, 0, nz}});
        verts.push_back({{cosf(a1)*trunkR, trunkH, sinf(a1)*trunkR}, {nx, 0, nz}});
        // CCW winding for front face (outward-facing)
        indices.insert(indices.end(), {base, (uint16_t)(base+1), (uint16_t)(base+2),
                                       (uint16_t)(base+2), (uint16_t)(base+1), (uint16_t)(base+3)});
    }

    // Foliage: use icosphere vertices, deformed (flattened, widened, offset up)
    auto* icoVerts = (const float*)_icosphereVB->contents();
    auto* icoIdx = (const uint16_t*)_icosphereIB->contents();
    uint16_t foliageBase = (uint16_t)verts.size();

    int icoVertCount = 42;
    float foliageY = 8.0f;
    float foliageScaleXZ = 3.0f;
    float foliageScaleY = 2.0f;

    for (int i = 0; i < icoVertCount; i++) {
        float x = icoVerts[i*3 + 0];
        float y = icoVerts[i*3 + 1];
        float z = icoVerts[i*3 + 2];
        // Normal is just the sphere normal
        float nx = x, ny = y, nz = z;
        // Deform
        x *= foliageScaleXZ;
        y = y * foliageScaleY + foliageY;
        z *= foliageScaleXZ;
        verts.push_back({{x, y, z}, {nx, ny, nz}});
    }

    for (uint32_t i = 0; i < _icosphereIndexCount; i++) {
        indices.push_back(foliageBase + icoIdx[i]);
    }

    _treeIndexCount = (uint32_t)indices.size();
    _treeMeshVB = _device->newBuffer(verts.data(), verts.size() * sizeof(TreeVert), MTL::ResourceStorageModeShared);
    _treeMeshIB = _device->newBuffer(indices.data(), indices.size() * sizeof(uint16_t), MTL::ResourceStorageModeShared);

    // Place trees
    _treeCount = 200;
    float hw = WORLD_SIZE * 0.5f;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> posDist(-hw * 0.9f, hw * 0.9f);
    std::uniform_real_distribution<float> varDist(0.0f, 1.0f);

    std::vector<simd_float2> positions;
    std::vector<float> variations;

    // River distance function (must match shader)
    auto riverDist = [](float x, float z) -> float {
        float r1x = 60.0f * sinf(z * 0.012f + 1.0f) + 30.0f * sinf(z * 0.025f + 3.0f);
        float d1 = fabsf(x - r1x);
        float r2z = -40.0f * sinf(x * 0.015f + 2.0f) + 50.0f * cosf(x * 0.008f);
        float d2 = fabsf(z - r2z);
        return fminf(d1, d2);
    };

    for (uint32_t i = 0; i < _treeCount; ) {
        float x = posDist(rng);
        float z = posDist(rng);

        // Skip if too close to center (entity spawn area)
        if (fabsf(x) < 40.0f && fabsf(z) < 40.0f) continue;
        // Skip if on river
        if (riverDist(x, z) < 12.0f) continue;
        // Skip if too close to edge
        if (fabsf(x) > hw - 15.0f || fabsf(z) > hw - 15.0f) continue;

        positions.push_back(simd_make_float2(x, z));
        variations.push_back(varDist(rng));
        i++;
    }

    _treePositions = _device->newBuffer(positions.data(), positions.size() * sizeof(simd_float2), MTL::ResourceStorageModeShared);
    _treeVariation = _device->newBuffer(variations.data(), variations.size() * sizeof(float), MTL::ResourceStorageModeShared);

    fprintf(stderr, "Trees: %u placed, mesh %zu verts %u indices\n", _treeCount, verts.size(), _treeIndexCount);
}

// ─── SSAO Kernel Generation ─────────────────────────────────────────────────

void Simulation::generateSSAOKernel() {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist01(0.0f, 1.0f);
    std::uniform_real_distribution<float> distNeg(-1.0f, 1.0f);

    const int kernelSize = 16;
    simd_float3 samples[kernelSize];
    for (int i = 0; i < kernelSize; i++) {
        simd_float3 s = simd_make_float3(distNeg(rng), distNeg(rng), dist01(rng));
        s = simd_normalize(s) * dist01(rng);
        // Accelerating interpolation: more samples closer to origin
        float scale = (float)i / (float)kernelSize;
        scale = 0.1f + scale * scale * 0.9f;
        s *= scale;
        samples[i] = s;
    }

    _ssaoKernelBuf = _device->newBuffer(samples, sizeof(samples), MTL::ResourceStorageModeShared);
}

// ─── Ensure Textures ────────────────────────────────────────────────────────

void Simulation::ensureTextures(int w, int h) {
    // Shadow map (only create once, fixed size)
    if (!_shadowMapTex) {
        MTL::TextureDescriptor* desc = MTL::TextureDescriptor::alloc()->init();
        desc->setPixelFormat(MTL::PixelFormatDepth32Float);
        desc->setWidth(1024);
        desc->setHeight(1024);
        desc->setStorageMode(MTL::StorageModePrivate);
        desc->setUsage(MTL::TextureUsageShaderRead | MTL::TextureUsageRenderTarget);
        _shadowMapTex = _device->newTexture(desc);
        desc->release();
    }

    // Screen-size textures (recreate on resize)
    bool needResize = !_hdrTexture || _hdrTexture->width() != (NS::UInteger)w || _hdrTexture->height() != (NS::UInteger)h;
    if (needResize) {
        if (_hdrTexture) _hdrTexture->release();
        if (_sceneDepthTex) _sceneDepthTex->release();
        if (_ssaoTexture) _ssaoTexture->release();
        if (_ssaoBlurTexture) _ssaoBlurTexture->release();
        if (_bloomTexA) _bloomTexA->release();
        if (_bloomTexB) _bloomTexB->release();

        MTL::TextureDescriptor* desc = MTL::TextureDescriptor::alloc()->init();
        desc->setWidth(w);
        desc->setHeight(h);
        desc->setStorageMode(MTL::StorageModePrivate);
        desc->setUsage(MTL::TextureUsageShaderRead | MTL::TextureUsageRenderTarget);

        desc->setPixelFormat(MTL::PixelFormatRGBA16Float);
        _hdrTexture = _device->newTexture(desc);

        desc->setPixelFormat(MTL::PixelFormatDepth32Float);
        _sceneDepthTex = _device->newTexture(desc);

        desc->setPixelFormat(MTL::PixelFormatR8Unorm);
        _ssaoTexture = _device->newTexture(desc);
        _ssaoBlurTexture = _device->newTexture(desc);

        // Bloom textures at half resolution
        desc->setWidth(w / 2);
        desc->setHeight(h / 2);
        desc->setPixelFormat(MTL::PixelFormatRGBA16Float);
        _bloomTexA = _device->newTexture(desc);
        _bloomTexB = _device->newTexture(desc);

        desc->release();
    }
}

// ─── Render ─────────────────────────────────────────────────────────────────

void Simulation::render(MTL::CommandBuffer* cmdBuf, MTL::Texture* target,
                        const RenderUniforms& uniforms, int drawW, int drawH) {
    ensureTextures(drawW, drawH);

    // ═══ Pass 0: Shadow Map ═══
    {
        MTL::RenderPassDescriptor* shadowRPD = MTL::RenderPassDescriptor::alloc()->init();
        shadowRPD->depthAttachment()->setTexture(_shadowMapTex);
        shadowRPD->depthAttachment()->setLoadAction(MTL::LoadActionClear);
        shadowRPD->depthAttachment()->setClearDepth(1.0);
        shadowRPD->depthAttachment()->setStoreAction(MTL::StoreActionStore);

        MTL::RenderCommandEncoder* shadowEnc = cmdBuf->renderCommandEncoder(shadowRPD);
        shadowRPD->release();
        shadowEnc->setDepthStencilState(_depthState);
        shadowEnc->setCullMode(MTL::CullModeBack);

        ShadowUniforms shadowU = {};
        shadowU.lightVP = uniforms.lightVP;
        shadowU.worldSize = uniforms.worldSize;

        // Cliff + tree shadows (no culling)
        shadowEnc->setCullMode(MTL::CullModeNone);
        if (_cliffShadowPipeline && _cliffVB) {
            shadowEnc->setRenderPipelineState(_cliffShadowPipeline);
            shadowEnc->setVertexBuffer(_cliffVB, 0, 25);
            shadowEnc->setVertexBuffer(_cliffIB, 0, 26);
            shadowEnc->setVertexBytes(&shadowU, sizeof(ShadowUniforms), 19);
            shadowEnc->drawIndexedPrimitives(MTL::PrimitiveTypeTriangle,
                _cliffIndexCount, MTL::IndexTypeUInt16, _cliffIB, 0);
        }

        // Tree shadows
        if (_treeShadowPipeline && _treeMeshVB && _treeCount > 0) {
            shadowEnc->setRenderPipelineState(_treeShadowPipeline);
            shadowEnc->setVertexBuffer(_treeMeshVB, 0, 25);
            shadowEnc->setVertexBuffer(_treeMeshIB, 0, 26);
            shadowEnc->setVertexBuffer(_treePositions, 0, 0);
            shadowEnc->setVertexBuffer(_treeVariation, 0, 1);
            shadowEnc->setVertexBytes(&shadowU, sizeof(ShadowUniforms), 19);
            shadowEnc->drawIndexedPrimitives(MTL::PrimitiveTypeTriangle,
                _treeIndexCount, MTL::IndexTypeUInt16, _treeMeshIB, 0,
                _treeCount);
        }

        // Restore culling for instanced geometry
        shadowEnc->setCullMode(MTL::CullModeBack);

        // Draw entities into shadow map
        if (_entityShadowPipeline) {
            shadowEnc->setRenderPipelineState(_entityShadowPipeline);
            shadowEnc->setVertexBuffer(_icosphereVB, 0, 25);
            shadowEnc->setVertexBuffer(_icosphereIB, 0, 26);
            shadowEnc->setVertexBuffer(_buffers[BUF_POSITION], 0, 0);
            shadowEnc->setVertexBuffer(_buffers[BUF_VELOCITY], 0, 1);
            shadowEnc->setVertexBuffer(_buffers[BUF_ENERGY],   0, 2);
            shadowEnc->setVertexBuffer(_buffers[BUF_STATE],    0, 4);
            shadowEnc->setVertexBytes(&shadowU, sizeof(ShadowUniforms), 19);
            shadowEnc->drawIndexedPrimitives(MTL::PrimitiveTypeTriangle,
                _icosphereIndexCount, MTL::IndexTypeUInt16, _icosphereIB, 0,
                _params.entityCount);
        }

        // Draw food into shadow map
        if (_foodShadowPipeline) {
            shadowEnc->setRenderPipelineState(_foodShadowPipeline);
            shadowEnc->setVertexBuffer(_icosphereVB, 0, 25);
            shadowEnc->setVertexBuffer(_icosphereIB, 0, 26);
            shadowEnc->setVertexBuffer(_buffers[BUF_FOOD_POS],    0, 12);
            shadowEnc->setVertexBuffer(_buffers[BUF_FOOD_ACTIVE], 0, 13);
            shadowEnc->setVertexBytes(&shadowU, sizeof(ShadowUniforms), 19);
            shadowEnc->drawIndexedPrimitives(MTL::PrimitiveTypeTriangle,
                _icosphereIndexCount, MTL::IndexTypeUInt16, _icosphereIB, 0,
                _params.foodCount);
        }

        shadowEnc->endEncoding();
    }

    // ═══ Pass 1: HDR Scene ═══
    {
        MTL::RenderPassDescriptor* sceneRPD = MTL::RenderPassDescriptor::alloc()->init();
        sceneRPD->colorAttachments()->object(0)->setTexture(_hdrTexture);
        sceneRPD->colorAttachments()->object(0)->setLoadAction(MTL::LoadActionClear);
        sceneRPD->colorAttachments()->object(0)->setClearColor(MTL::ClearColor(0.6, 0.75, 0.9, 1.0));
        sceneRPD->colorAttachments()->object(0)->setStoreAction(MTL::StoreActionStore);
        sceneRPD->depthAttachment()->setTexture(_sceneDepthTex);
        sceneRPD->depthAttachment()->setLoadAction(MTL::LoadActionClear);
        sceneRPD->depthAttachment()->setClearDepth(1.0);
        sceneRPD->depthAttachment()->setStoreAction(MTL::StoreActionStore);

        MTL::RenderCommandEncoder* sceneEnc = cmdBuf->renderCommandEncoder(sceneRPD);
        sceneRPD->release();
        sceneEnc->setDepthStencilState(_depthState);
        sceneEnc->setCullMode(MTL::CullModeBack);

        // Ground
        if (_ground3DPipeline) {
            sceneEnc->setRenderPipelineState(_ground3DPipeline);
            sceneEnc->setVertexBytes(&uniforms, sizeof(RenderUniforms), 19);
            sceneEnc->setFragmentBytes(&uniforms, sizeof(RenderUniforms), 19);
            sceneEnc->setFragmentTexture(_shadowMapTex, 0);
            sceneEnc->drawPrimitives(MTL::PrimitiveTypeTriangle, (NS::UInteger)0, (NS::UInteger)6);
        }

        // Cliffs (disable culling — visible from inside)
        sceneEnc->setCullMode(MTL::CullModeNone);
        if (_cliffPipeline && _cliffVB) {
            sceneEnc->setRenderPipelineState(_cliffPipeline);
            sceneEnc->setVertexBuffer(_cliffVB, 0, 25);
            sceneEnc->setVertexBuffer(_cliffIB, 0, 26);
            sceneEnc->setVertexBytes(&uniforms, sizeof(RenderUniforms), 19);
            sceneEnc->setFragmentBytes(&uniforms, sizeof(RenderUniforms), 19);
            sceneEnc->setFragmentTexture(_shadowMapTex, 0);
            sceneEnc->drawIndexedPrimitives(MTL::PrimitiveTypeTriangle,
                _cliffIndexCount, MTL::IndexTypeUInt16, _cliffIB, 0);
        }

        // Trees (no culling — low-poly looks fine without it)
        if (_treePipeline && _treeMeshVB && _treeCount > 0) {
            sceneEnc->setRenderPipelineState(_treePipeline);
            sceneEnc->setVertexBuffer(_treeMeshVB, 0, 25);
            sceneEnc->setVertexBuffer(_treeMeshIB, 0, 26);
            sceneEnc->setVertexBuffer(_treePositions, 0, 0);
            sceneEnc->setVertexBuffer(_treeVariation, 0, 1);
            sceneEnc->setVertexBytes(&uniforms, sizeof(RenderUniforms), 19);
            sceneEnc->setFragmentBytes(&uniforms, sizeof(RenderUniforms), 19);
            sceneEnc->setFragmentTexture(_shadowMapTex, 0);
            sceneEnc->drawIndexedPrimitives(MTL::PrimitiveTypeTriangle,
                _treeIndexCount, MTL::IndexTypeUInt16, _treeMeshIB, 0,
                _treeCount);
        }

        // Restore culling for instanced geometry
        sceneEnc->setCullMode(MTL::CullModeBack);

        // Food
        if (_food3DPipeline) {
            sceneEnc->setRenderPipelineState(_food3DPipeline);
            sceneEnc->setVertexBuffer(_icosphereVB, 0, 25);
            sceneEnc->setVertexBuffer(_icosphereIB, 0, 26);
            sceneEnc->setVertexBuffer(_buffers[BUF_FOOD_POS],    0, 12);
            sceneEnc->setVertexBuffer(_buffers[BUF_FOOD_ACTIVE], 0, 13);
            sceneEnc->setVertexBytes(&uniforms, sizeof(RenderUniforms), 19);
            sceneEnc->setFragmentBytes(&uniforms, sizeof(RenderUniforms), 19);
            sceneEnc->setFragmentTexture(_shadowMapTex, 0);
            sceneEnc->drawIndexedPrimitives(MTL::PrimitiveTypeTriangle,
                _icosphereIndexCount, MTL::IndexTypeUInt16, _icosphereIB, 0,
                _params.foodCount);
        }

        // Entities
        if (_entity3DPipeline) {
            sceneEnc->setRenderPipelineState(_entity3DPipeline);
            sceneEnc->setVertexBuffer(_icosphereVB, 0, 25);
            sceneEnc->setVertexBuffer(_icosphereIB, 0, 26);
            sceneEnc->setVertexBuffer(_buffers[BUF_POSITION], 0, 0);
            sceneEnc->setVertexBuffer(_buffers[BUF_VELOCITY], 0, 1);
            sceneEnc->setVertexBuffer(_buffers[BUF_ENERGY],   0, 2);
            sceneEnc->setVertexBuffer(_buffers[BUF_GENOME],   0, 3);
            sceneEnc->setVertexBuffer(_buffers[BUF_STATE],    0, 4);
            sceneEnc->setVertexBuffer(_buffers[BUF_AGE],      0, 5);
            sceneEnc->setVertexBytes(&uniforms, sizeof(RenderUniforms), 19);
            sceneEnc->setFragmentBytes(&uniforms, sizeof(RenderUniforms), 19);
            sceneEnc->setFragmentTexture(_shadowMapTex, 0);
            sceneEnc->drawIndexedPrimitives(MTL::PrimitiveTypeTriangle,
                _icosphereIndexCount, MTL::IndexTypeUInt16, _icosphereIB, 0,
                _params.entityCount);
        }

        sceneEnc->endEncoding();
    }

    // ═══ Pass 2: SSAO ═══
    if (_ssaoPipeline && ssaoEnabled) {
        MTL::RenderPassDescriptor* rpd = MTL::RenderPassDescriptor::alloc()->init();
        rpd->colorAttachments()->object(0)->setTexture(_ssaoTexture);
        rpd->colorAttachments()->object(0)->setLoadAction(MTL::LoadActionClear);
        rpd->colorAttachments()->object(0)->setClearColor(MTL::ClearColor(1.0, 1.0, 1.0, 1.0));
        rpd->colorAttachments()->object(0)->setStoreAction(MTL::StoreActionStore);

        MTL::RenderCommandEncoder* enc = cmdBuf->renderCommandEncoder(rpd);
        rpd->release();

        enc->setRenderPipelineState(_ssaoPipeline);

        SSAOParams ssaoParams = {};
        ssaoParams.projection = uniforms.viewProj; // View-projection (SSAO works in view space)
        float fovY = 45.0f * M_PI / 180.0f;
        float aspect = (float)drawW / (float)drawH;
        ssaoParams.projScaleX = 1.0f / tanf(fovY * 0.5f) / aspect;
        ssaoParams.projScaleY = 1.0f / tanf(fovY * 0.5f);
        ssaoParams.radius = ssaoRadius;
        ssaoParams.intensity = ssaoIntensity;
        ssaoParams.bias = 0.025f;
        ssaoParams.nearZ = uniforms.nearZ;
        ssaoParams.farZ = uniforms.farZ;
        ssaoParams.kernelSize = 16;
        ssaoParams.texelSize = simd_make_float2(1.0f / drawW, 1.0f / drawH);

        enc->setFragmentBytes(&ssaoParams, sizeof(SSAOParams), 0);
        enc->setFragmentBuffer(_ssaoKernelBuf, 0, 1);
        enc->setFragmentTexture(_sceneDepthTex, 0);
        enc->drawPrimitives(MTL::PrimitiveTypeTriangle, (NS::UInteger)0, (NS::UInteger)3);

        enc->endEncoding();
    }

    // ═══ Pass 3: SSAO Blur ═══
    if (_ssaoBlurPipeline && ssaoEnabled) {
        MTL::RenderPassDescriptor* rpd = MTL::RenderPassDescriptor::alloc()->init();
        rpd->colorAttachments()->object(0)->setTexture(_ssaoBlurTexture);
        rpd->colorAttachments()->object(0)->setLoadAction(MTL::LoadActionDontCare);
        rpd->colorAttachments()->object(0)->setStoreAction(MTL::StoreActionStore);

        MTL::RenderCommandEncoder* enc = cmdBuf->renderCommandEncoder(rpd);
        rpd->release();

        enc->setRenderPipelineState(_ssaoBlurPipeline);

        struct { simd_float2 texelSize; } blurParams;
        blurParams.texelSize = simd_make_float2(1.0f / drawW, 1.0f / drawH);

        enc->setFragmentBytes(&blurParams, sizeof(blurParams), 0);
        enc->setFragmentTexture(_ssaoTexture, 0);
        enc->setFragmentTexture(_sceneDepthTex, 1);
        enc->drawPrimitives(MTL::PrimitiveTypeTriangle, (NS::UInteger)0, (NS::UInteger)3);

        enc->endEncoding();
    }

    // ═══ Pass 4: Bloom Extract ═══
    if (_bloomExtractPipeline) {
        MTL::RenderPassDescriptor* rpd = MTL::RenderPassDescriptor::alloc()->init();
        rpd->colorAttachments()->object(0)->setTexture(_bloomTexA);
        rpd->colorAttachments()->object(0)->setLoadAction(MTL::LoadActionDontCare);
        rpd->colorAttachments()->object(0)->setStoreAction(MTL::StoreActionStore);

        MTL::RenderCommandEncoder* enc = cmdBuf->renderCommandEncoder(rpd);
        rpd->release();

        enc->setRenderPipelineState(_bloomExtractPipeline);
        enc->setFragmentTexture(_hdrTexture, 0);
        enc->drawPrimitives(MTL::PrimitiveTypeTriangle, (NS::UInteger)0, (NS::UInteger)3);

        enc->endEncoding();
    }

    // ═══ Pass 5: Bloom Blur Horizontal ═══
    if (_bloomBlurPipeline) {
        MTL::RenderPassDescriptor* rpd = MTL::RenderPassDescriptor::alloc()->init();
        rpd->colorAttachments()->object(0)->setTexture(_bloomTexB);
        rpd->colorAttachments()->object(0)->setLoadAction(MTL::LoadActionDontCare);
        rpd->colorAttachments()->object(0)->setStoreAction(MTL::StoreActionStore);

        MTL::RenderCommandEncoder* enc = cmdBuf->renderCommandEncoder(rpd);
        rpd->release();

        enc->setRenderPipelineState(_bloomBlurPipeline);

        struct { simd_float2 direction; } blurH;
        blurH.direction = simd_make_float2(2.0f / drawW, 0.0f);

        enc->setFragmentBytes(&blurH, sizeof(blurH), 0);
        enc->setFragmentTexture(_bloomTexA, 0);
        enc->drawPrimitives(MTL::PrimitiveTypeTriangle, (NS::UInteger)0, (NS::UInteger)3);

        enc->endEncoding();
    }

    // ═══ Pass 6: Bloom Blur Vertical ═══
    if (_bloomBlurPipeline) {
        MTL::RenderPassDescriptor* rpd = MTL::RenderPassDescriptor::alloc()->init();
        rpd->colorAttachments()->object(0)->setTexture(_bloomTexA);
        rpd->colorAttachments()->object(0)->setLoadAction(MTL::LoadActionDontCare);
        rpd->colorAttachments()->object(0)->setStoreAction(MTL::StoreActionStore);

        MTL::RenderCommandEncoder* enc = cmdBuf->renderCommandEncoder(rpd);
        rpd->release();

        enc->setRenderPipelineState(_bloomBlurPipeline);

        struct { simd_float2 direction; } blurV;
        blurV.direction = simd_make_float2(0.0f, 2.0f / drawH);

        enc->setFragmentBytes(&blurV, sizeof(blurV), 0);
        enc->setFragmentTexture(_bloomTexB, 0);
        enc->drawPrimitives(MTL::PrimitiveTypeTriangle, (NS::UInteger)0, (NS::UInteger)3);

        enc->endEncoding();
    }

    // ═══ Pass 7: Composite → Drawable ═══
    {
        MTL::RenderPassDescriptor* rpd = MTL::RenderPassDescriptor::alloc()->init();
        rpd->colorAttachments()->object(0)->setTexture(target);
        rpd->colorAttachments()->object(0)->setLoadAction(MTL::LoadActionClear);
        rpd->colorAttachments()->object(0)->setClearColor(MTL::ClearColor(0.0, 0.0, 0.0, 1.0));
        rpd->colorAttachments()->object(0)->setStoreAction(MTL::StoreActionStore);

        MTL::RenderCommandEncoder* enc = cmdBuf->renderCommandEncoder(rpd);
        rpd->release();

        if (_compositePipeline) {
            enc->setRenderPipelineState(_compositePipeline);

            CompositeParams compParams = {};
            compParams.bloomStrength = bloomStrength;
            compParams.vignetteStrength = vignetteStrength;
            compParams.chromaticAberration = chromaticAberration;
            compParams.ssaoEnabled = ssaoEnabled ? 1.0f : 0.0f;

            enc->setFragmentBytes(&compParams, sizeof(CompositeParams), 0);
            enc->setFragmentBytes(&uniforms, sizeof(RenderUniforms), 1);
            enc->setFragmentTexture(_hdrTexture, 0);
            enc->setFragmentTexture(_bloomTexA, 1);
            enc->setFragmentTexture(ssaoEnabled ? _ssaoBlurTexture : _ssaoTexture, 2);
            enc->setFragmentTexture(_sceneDepthTex, 3);
            enc->drawPrimitives(MTL::PrimitiveTypeTriangle, (NS::UInteger)0, (NS::UInteger)3);
        }

        enc->endEncoding();
    }
}
