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
    _treePipeline(nullptr), _treeShadowPipeline(nullptr),
    _trailA(nullptr), _trailB(nullptr), _foodScentA(nullptr), _foodScentB(nullptr),
    _pheromoneFlip(false),
    _pheromoneDepositPipeline(nullptr), _foodScentDepositPipeline(nullptr),
    _trailDiffusePipeline(nullptr), _foodScentDiffusePipeline(nullptr),
    _alarmScentA(nullptr), _alarmScentB(nullptr),
    _alarmScentDepositPipeline(nullptr), _alarmScentDiffusePipeline(nullptr),
    _cacheA(nullptr), _cacheB(nullptr),
    _cacheInteractPipeline(nullptr), _cacheDiffusePipeline(nullptr),
    _asexualBudPipeline(nullptr),
    _nextEntityId(0)
{
    _entityIds.resize(MAX_ENTITIES, 0);
    _traceRecords.resize(MAX_ENTITIES);
    memset(_buffers, 0, sizeof(_buffers));

    // Default simulation parameters
    _params.dt             = 1.0f / 60.0f;
    _params.worldSize      = WORLD_SIZE;
    _params.cellSize       = CELL_SIZE;
    _params.entityCount    = 1000;
    _params.foodCount      = 8192;
    _params.maxEntities    = MAX_ENTITIES;
    _params.maxFood        = MAX_FOOD;
    _params.gridCells      = GRID_CELLS;
    _params.energyPerFood  = 1.0f;
    _params.energyDrain    = 0.012f;
    _params.moveEnergyCost = 0.002f;
    _params.reproEnergyCost = 0.8f;
    _params.reproThreshold = 1.5f;
    _params.mutationRate   = 0.1f;
    _params.maxSpeed       = 5.0f;
    _params.foodSpawnRate  = 0.02f;
    _params.frameNumber    = 0;
    _params.time           = 0.0f;
    _params.mutationSigma  = 0.3f;
    _params.matingThreshold = 0.3f;
    _params.predatorDrainMult  = 3.0f;
    _params.predatorSpeedMult  = 1.2f;
    _params.predatorEatRange   = 1.5f;
    _params.predatorEnergyGain = 0.8f;
    _params.terrainScale       = 8.0f;
    _params.slopeCostMult      = 1.0f;
    _params.disasterX          = 0.0f;
    _params.disasterY          = 0.0f;
    _params.disasterRadius     = 0.0f;

    allocateBuffers();

    // Scent grids (256×256 R32Uint textures, double-buffered per layer)
    {
        MTL::TextureDescriptor* td = MTL::TextureDescriptor::alloc()->init();
        td->setTextureType(MTL::TextureType2D);
        td->setPixelFormat(MTL::PixelFormatR32Uint);
        td->setWidth(GRID_CELLS);
        td->setHeight(GRID_CELLS);
        td->setUsage(MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite);
        td->setStorageMode(MTL::StorageModeShared);
        _trailA = _device->newTexture(td);
        _trailB = _device->newTexture(td);
        _foodScentA = _device->newTexture(td);
        _foodScentB = _device->newTexture(td);
        _alarmScentA = _device->newTexture(td);
        _alarmScentB = _device->newTexture(td);
        _cacheA = _device->newTexture(td);
        _cacheB = _device->newTexture(td);
        td->release();
    }

    generateIcosphere();
    generateCliffMesh();
    generateTrees();
    generateSSAOKernel();

    // Compile shaders: read and concatenate all .metal files
    const char* shaderFiles[] = {
        "src/shaders/common.metal",
        "src/shaders/spatial_hash.metal",
        "src/shaders/pheromone.metal",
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
    opts->setLanguageVersion(MTL::LanguageVersion4_0);
    MTL::Library* library = _device->newLibrary(src, opts, &err);
    opts->release();

    if (!library) {
        fprintf(stderr, "Shader compilation failed: %s\n",
                err->localizedDescription()->utf8String());
        return;
    }

    createPipelines(library);
    library->release();

    _logger.open();
    _stats.open();
    seedInitialState();

    TraceHeader th;
    memset(&th, 0, sizeof(th));
    memcpy(th.magic, "SIMTRACE", 8);
    th.version       = 1;
    th.worldSize     = WORLD_SIZE;
    th.maxSpeed      = _params.maxSpeed;
    th.genomeFloats  = GENOME_FLOATS;
    th.nnWeights     = NN_WEIGHTS;
    th.traceInterval = traceInterval;
    _trace.open(th);

    logSnapshot(); // log initial state
    writeTrace();  // trace frame 0
}

Simulation::~Simulation() {
    for (int i = 0; i < BUF_COUNT; i++) {
        if (_buffers[i]) _buffers[i]->release();
    }
    if (_trailA) _trailA->release();
    if (_trailB) _trailB->release();
    if (_foodScentA) _foodScentA->release();
    if (_foodScentB) _foodScentB->release();
    if (_pheromoneDepositPipeline) _pheromoneDepositPipeline->release();
    if (_foodScentDepositPipeline) _foodScentDepositPipeline->release();
    if (_trailDiffusePipeline) _trailDiffusePipeline->release();
    if (_foodScentDiffusePipeline) _foodScentDiffusePipeline->release();
    if (_alarmScentA) _alarmScentA->release();
    if (_alarmScentB) _alarmScentB->release();
    if (_alarmScentDepositPipeline) _alarmScentDepositPipeline->release();
    if (_alarmScentDiffusePipeline) _alarmScentDiffusePipeline->release();
    if (_cacheA) _cacheA->release();
    if (_cacheB) _cacheB->release();
    if (_cacheInteractPipeline) _cacheInteractPipeline->release();
    if (_cacheDiffusePipeline) _cacheDiffusePipeline->release();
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
    _prefixSumBlocksPipeline      = makeComputePipeline(_device, lib, "prefixSumBlocks");
    _prefixSumBlockTotalsPipeline = makeComputePipeline(_device, lib, "prefixSumBlockTotals");
    _prefixSumPropagatePipeline   = makeComputePipeline(_device, lib, "prefixSumPropagate");
    _compactReductionPipeline     = makeComputePipeline(_device, lib, "compactReduction");
    _compactReductionFinalPipeline = makeComputePipeline(_device, lib, "compactReductionFinal");
    _patchSimParamsPipeline       = makeComputePipeline(_device, lib, "patchSimParams");
    _compactScatterSmallPipeline  = makeComputePipeline(_device, lib, "compactScatterSmall");
    _compactCopyBackSmallPipeline = makeComputePipeline(_device, lib, "compactCopyBackSmall");
    _compactScatterGenomePipeline = makeComputePipeline(_device, lib, "compactScatterGenome");
    _compactCopyBackGenomePipeline = makeComputePipeline(_device, lib, "compactCopyBackGenome");
    _asexualBudPipeline      = makeComputePipeline(_device, lib, "asexualBud");
    _crossoverPipeline       = makeComputePipeline(_device, lib, "crossoverAndSpawn");
    _mutationPipeline        = makeComputePipeline(_device, lib, "mutateGenome");
    _buildArgsPipeline       = makeComputePipeline(_device, lib, "buildDrawArgs");
    _pheromoneDepositPipeline  = makeComputePipeline(_device, lib, "pheromoneDeposit");
    _foodScentDepositPipeline  = makeComputePipeline(_device, lib, "foodScentDeposit");
    _trailDiffusePipeline      = makeComputePipeline(_device, lib, "trailMergeDiffuseDecay");
    _foodScentDiffusePipeline  = makeComputePipeline(_device, lib, "foodScentMergeDiffuseDecay");
    _alarmScentDepositPipeline = makeComputePipeline(_device, lib, "alarmScentDeposit");
    _alarmScentDiffusePipeline = makeComputePipeline(_device, lib, "alarmScentMergeDiffuseDecay");
    _cacheInteractPipeline     = makeComputePipeline(_device, lib, "cacheInteract");
    _cacheDiffusePipeline      = makeComputePipeline(_device, lib, "cacheDiffuseDecay");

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

    _nextEntityId = 0;
    for (uint32_t i = 0; i < _params.entityCount; i++) {
        positions[i] = simd_make_float2(posDist(rng), posDist(rng));
        velocities[i] = simd_make_float2(0.0f, 0.0f);
        energy[i] = 1.0f;
        states[i] = STATE_ALIVE;
        ages[i] = 0.0f;
        rngStates[i] = seedDist(rng);
        _entityIds[i] = _nextEntityId++;

        // Initialize genome: zero everything, then set structure
        uint32_t gbase = i * GENOME_FLOATS;
        memset(&genomes[gbase], 0, GENOME_FLOATS * sizeof(float));

        // Small random noise on NN weights (0-306)
        std::normal_distribution<float> smallNoise(0.0f, 0.1f);
        for (uint32_t j = 0; j < NN_WEIGHTS; j++) {
            genomes[gbase + j] = smallNoise(rng);
        }

        // Seed food-seeking reflex: food_dir (inputs 0,1) → hidden[0,1] → vel (outputs 0,1)
        // W1: genomes[base + input * NN_HIDDEN + hidden]
        genomes[gbase + 0 * NN_HIDDEN + 0] = 0.5f;  // food_x → hidden[0]
        genomes[gbase + 1 * NN_HIDDEN + 1] = 0.5f;  // food_y → hidden[1]
        // W2: genomes[base + 256 + hidden * NN_OUTPUTS + output]
        genomes[gbase + 256 + 0 * NN_OUTPUTS + 0] = 0.5f;  // hidden[0] → vel_x
        genomes[gbase + 256 + 1 * NN_OUTPUTS + 1] = 0.5f;  // hidden[1] → vel_y

        // Seed wall-avoidance reflex: wallXY (inputs 9,10) → hidden[2,3] → vel
        // Wall input is positive near right/top wall, negative near left/bottom
        // Negative weight = move away from wall
        genomes[gbase + 9  * NN_HIDDEN + 2] = -0.8f;  // wallX → hidden[2] (inverted)
        genomes[gbase + 10 * NN_HIDDEN + 3] = -0.8f;  // wallY → hidden[3] (inverted)
        genomes[gbase + 256 + 2 * NN_OUTPUTS + 0] = 0.8f;  // hidden[2] → vel_x
        genomes[gbase + 256 + 3 * NN_OUTPUTS + 1] = 0.8f;  // hidden[3] → vel_y

        // Add variation to all weights
        for (uint32_t j = 0; j < NN_WEIGHTS; j++) {
            genomes[gbase + j] += genomeDist(rng) * 0.3f;
        }

        // Hidden gates: open with variation (sigmoid(1.0)≈0.73, mutable)
        for (uint32_t j = 307; j <= 322; j++)
            genomes[gbase + j] = 1.0f + genomeDist(rng) * 0.5f;
        // Input gates: all open, with some variation for evolution to act on
        for (uint32_t j = 323; j <= 337; j++)
            genomes[gbase + j] = 1.0f + genomeDist(rng) * 0.5f;
        // Recurrent weights off
        for (uint32_t j = 338; j <= 353; j++) genomes[gbase + j] = 0.0f;
        // Food scent sensitivity bootstrapped
        genomes[gbase + 370] = 0.5f + genomeDist(rng) * 0.3f;
        // Trail scent sensitivity starts neutral
        genomes[gbase + 371] = 0.0f;

        // Predator phenotype: 10% predators, 90% prey
        if (i < _params.entityCount / 10) {
            genomes[gbase + 372] = 2.0f;   // strong predator
            genomes[gbase + 373] = 1.0f;   // aggression
            // Seed predator-chase reflex: predDir (inputs 12,13) → hidden[4,5] → vel
            genomes[gbase + 12 * NN_HIDDEN + 4] = 0.6f;
            genomes[gbase + 13 * NN_HIDDEN + 5] = 0.6f;
            genomes[gbase + 256 + 4 * NN_OUTPUTS + 0] = 0.6f;
            genomes[gbase + 256 + 5 * NN_OUTPUTS + 1] = 0.6f;
        } else {
            genomes[gbase + 372] = -2.0f;  // prey
        }
    }

    // Seed food in clusters — ~20 cluster centers with food scattered around each
    auto* foodPos = (simd_float2*)_buffers[BUF_FOOD_POS]->contents();
    auto* foodActive = (uint32_t*)_buffers[BUF_FOOD_ACTIVE]->contents();

    uint32_t numClusters = 20;
    std::vector<simd_float2> clusterCenters(numClusters);
    for (uint32_t c = 0; c < numClusters; c++) {
        clusterCenters[c] = simd_make_float2(posDist(rng), posDist(rng));
    }
    std::uniform_real_distribution<float> angleDist(0.0f, 6.2832f);
    std::uniform_real_distribution<float> radiusDist(5.0f, 40.0f);

    for (uint32_t i = 0; i < _params.foodCount; i++) {
        // Pick a random cluster center
        uint32_t c = rng() % numClusters;
        float angle = angleDist(rng);
        float radius = radiusDist(rng);
        float x = clusterCenters[c].x + cosf(angle) * radius;
        float y = clusterCenters[c].y + sinf(angle) * radius;
        // Clamp to world bounds
        float hw = WORLD_SIZE * 0.5f;
        x = std::clamp(x, -hw, hw);
        y = std::clamp(y, -hw, hw);
        foodPos[i] = simd_make_float2(x, y);
        foodActive[i] = 1;
    }

    // Initialize entity count
    auto* entityCountBuf = (uint32_t*)_buffers[BUF_ENTITY_COUNT]->contents();
    *entityCountBuf = _params.entityCount;

    // Log seed births (with full genome weights)
    char buf[4096];
    for (uint32_t i = 0; i < _params.entityCount; i++) {
        uint32_t gh = genomeHash(&genomes[i * GENOME_FLOATS], NN_WEIGHTS);
        int n = snprintf(buf, sizeof(buf),
            "{\"event\":\"birth\",\"frame\":0,\"id\":%u,\"pos\":[%.1f,%.1f],"
            "\"energy\":%.3f,\"genome\":\"%08x\",\"birth_type\":\"seed\",\"weights\":[",
            _entityIds[i], positions[i].x, positions[i].y, energy[i], gh);
        const float* w = &genomes[i * GENOME_FLOATS];
        for (uint32_t j = 0; j < 374 && n < (int)sizeof(buf) - 20; j++) {
            if (j > 0) buf[n++] = ',';
            n += snprintf(buf + n, sizeof(buf) - n, "%.4f", w[j]);
        }
        snprintf(buf + n, sizeof(buf) - n, "]}\n");
        _logger.log(buf);
    }
}

// ─── Reset ──────────────────────────────────────────────────────────────────

void Simulation::reset() {
    _params.entityCount = 1000;
    _params.foodCount   = 8192;
    _params.frameNumber = 0;
    _params.time        = 0.0f;

    for (int i = 0; i < BUF_COUNT; i++) {
        if (_buffers[i]) {
            memset(_buffers[i]->contents(), 0, _buffers[i]->length());
        }
    }

    _logger.close();
    _logger.open();
    seedInitialState();
    _trace.close();
    {
        TraceHeader th;
        memset(&th, 0, sizeof(th));
        memcpy(th.magic, "SIMTRACE", 8);
        th.version       = 1;
        th.worldSize     = WORLD_SIZE;
        th.maxSpeed      = _params.maxSpeed;
        th.genomeFloats  = GENOME_FLOATS;
        th.nnWeights     = NN_WEIGHTS;
        th.traceInterval = traceInterval;
        _trace.open(th);
    }
    logSnapshot();
    writeTrace();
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
        enc->setBuffer(_buffers[BUF_VELOCITY],         0, BUF_VELOCITY);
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
        enc->setBuffer(_buffers[BUF_GENOME],           0, BUF_GENOME);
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
    enc->setBuffer(_buffers[BUF_POSITION],     0, BUF_POSITION);
    enc->setTexture(_pheromoneFlip ? _trailB : _trailA, 1);          // entity trail layer
    enc->setTexture(_pheromoneFlip ? _foodScentB : _foodScentA, 3);  // food scent layer
    enc->setTexture(_pheromoneFlip ? _alarmScentB : _alarmScentA, 5); // alarm scent layer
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
        enc->setBuffer(_buffers[BUF_FOOD_HASH_VALUES], 0, BUF_FOOD_HASH_VALUES);
        enc->setBuffer(_buffers[BUF_FOOD_CELL_START],  0, BUF_FOOD_CELL_START);
        enc->setBuffer(_buffers[BUF_FOOD_CELL_END],    0, BUF_FOOD_CELL_END);
        enc->setBuffer(_buffers[BUF_GENOME],           0, BUF_GENOME);
        enc->setBuffer(_buffers[BUF_HASH_VALUES],      0, BUF_HASH_VALUES);
        enc->setBuffer(_buffers[BUF_CELL_START],       0, BUF_CELL_START);
        enc->setBuffer(_buffers[BUF_CELL_END],         0, BUF_CELL_END);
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

// GPU compaction: prefix sum + scatter (called within main command buffer, no sync)
void Simulation::dispatchGPUCompaction(MTL::CommandBuffer* cmdBuf) {
    if (!_prefixSumBlocksPipeline) return;

    uint32_t n = _params.entityCount;
    uint32_t numBlocks = (n + THREADS_PER_GROUP - 1) / THREADS_PER_GROUP;
    if (numBlocks == 0) numBlocks = 1;

    // Prefix sum phase 1: per-block scan
    {
        MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
        enc->setComputePipelineState(_prefixSumBlocksPipeline);
        enc->setBuffer(_buffers[BUF_ALIVE_PREFIX],   0, BUF_ALIVE_PREFIX);
        enc->setBuffer(_buffers[BUF_SORT_TEMP_KEYS], 0, BUF_SORT_TEMP_KEYS);
        enc->setBytes(&n, sizeof(uint32_t), 22);
        enc->dispatchThreadgroups(MTL::Size(numBlocks, 1, 1),
                                  MTL::Size(THREADS_PER_GROUP, 1, 1));
        enc->endEncoding();
    }

    // Phase 2: scan block totals (writes alive count to BUF_ENTITY_COUNT)
    {
        MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
        enc->setComputePipelineState(_prefixSumBlockTotalsPipeline);
        enc->setBuffer(_buffers[BUF_SORT_TEMP_KEYS], 0, BUF_SORT_TEMP_KEYS);
        enc->setBuffer(_buffers[BUF_ENTITY_COUNT],   0, BUF_ENTITY_COUNT);
        enc->setBytes(&numBlocks, sizeof(uint32_t), 22);
        enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
        enc->endEncoding();
    }

    // Phase 3: propagate block offsets
    if (numBlocks > 1) {
        MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
        enc->setComputePipelineState(_prefixSumPropagatePipeline);
        enc->setBuffer(_buffers[BUF_ALIVE_PREFIX],   0, BUF_ALIVE_PREFIX);
        enc->setBuffer(_buffers[BUF_SORT_TEMP_KEYS], 0, BUF_SORT_TEMP_KEYS);
        enc->setBytes(&n, sizeof(uint32_t), 22);
        enc->dispatchThreadgroups(MTL::Size(numBlocks, 1, 1),
                                  MTL::Size(THREADS_PER_GROUP, 1, 1));
        enc->endEncoding();
    }

    // Scatter into scratch (using old entityCount)
    {
        MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
        SimParams scatterParams = _params;

        if (_compactScatterSmallPipeline) {
            enc->setComputePipelineState(_compactScatterSmallPipeline);
            enc->setBuffer(_buffers[BUF_ALIVE_PREFIX],    0, BUF_ALIVE_PREFIX);
            enc->setBuffer(_buffers[BUF_STATE],           0, BUF_STATE);
            enc->setBuffer(_buffers[BUF_POSITION],        0, BUF_POSITION);
            enc->setBuffer(_buffers[BUF_VELOCITY],        0, BUF_VELOCITY);
            enc->setBuffer(_buffers[BUF_ENERGY],          0, BUF_ENERGY);
            enc->setBuffer(_buffers[BUF_AGE],             0, BUF_AGE);
            enc->setBuffer(_buffers[BUF_RNG_STATE],       0, BUF_RNG_STATE);
            enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], 0, BUF_COMPACT_SCRATCH);
            enc->setBytes(&scatterParams, sizeof(SimParams), BUF_SIM_PARAMS);
            enc->dispatchThreadgroups(threadgroups(n, THREADS_PER_GROUP),
                                      MTL::Size(THREADS_PER_GROUP, 1, 1));
        }
        if (_compactScatterGenomePipeline) {
            // Offset genome scratch past small-array region to avoid overlap
            constexpr size_t kGenomeScratchOffset = MAX_ENTITIES * 32;
            enc->setComputePipelineState(_compactScatterGenomePipeline);
            enc->setBuffer(_buffers[BUF_ALIVE_PREFIX],    0, BUF_ALIVE_PREFIX);
            enc->setBuffer(_buffers[BUF_GENOME],          0, BUF_GENOME);
            enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], kGenomeScratchOffset, BUF_COMPACT_SCRATCH);
            enc->setBuffer(_buffers[BUF_ENTITY_COUNT],    0, BUF_ENTITY_COUNT);
            enc->setBytes(&scatterParams, sizeof(SimParams), BUF_SIM_PARAMS);
            enc->dispatchThreadgroups(threadgroups(n, THREADS_PER_GROUP),
                                      MTL::Size(THREADS_PER_GROUP, 1, 1));
        }
        // Energy + death stats reduction (uses pre-scatter state/energy/age)
        if (_compactReductionPipeline) {
            enc->setComputePipelineState(_compactReductionPipeline);
            enc->setBuffer(_buffers[BUF_STATE],           0, BUF_STATE);
            enc->setBuffer(_buffers[BUF_ENERGY],          0, BUF_ENERGY);
            enc->setBuffer(_buffers[BUF_AGE],             0, BUF_AGE);
            enc->setBuffer(_buffers[BUF_SORT_TEMP_VALS],  0, BUF_SORT_TEMP_VALS);
            enc->setBytes(&scatterParams, sizeof(SimParams), BUF_SIM_PARAMS);
            enc->dispatchThreadgroups(threadgroups(n, THREADS_PER_GROUP),
                                      MTL::Size(THREADS_PER_GROUP, 1, 1));
        }
        enc->endEncoding();
    }

    // Final reduction across blocks
    {
        MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
        if (_compactReductionFinalPipeline) {
            enc->setComputePipelineState(_compactReductionFinalPipeline);
            enc->setBuffer(_buffers[BUF_SORT_TEMP_VALS], 0, BUF_SORT_TEMP_VALS);
            uint32_t numBlocks = (n + THREADS_PER_GROUP - 1) / THREADS_PER_GROUP;
            if (numBlocks == 0) numBlocks = 1;
            enc->setBytes(&numBlocks, sizeof(uint32_t), 22);
            enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
        }
        enc->endEncoding();
    }

    // Patch SimParams on GPU: write alive count + mutation sigma
    {
        MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
        enc->setComputePipelineState(_patchSimParamsPipeline);
        enc->setBuffer(_buffers[BUF_ENTITY_COUNT],   0, BUF_ENTITY_COUNT);
        enc->setBuffer(_buffers[BUF_SORT_TEMP_VALS], 0, BUF_SORT_TEMP_VALS);
        enc->setBuffer(_buffers[BUF_SIM_PARAMS],     0, BUF_SIM_PARAMS);
        enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
        enc->endEncoding();
    }

    // Copy-back compacted data (reads aliveCount from patched SimParams)
    {
        MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
        if (_compactCopyBackSmallPipeline) {
            enc->setComputePipelineState(_compactCopyBackSmallPipeline);
            enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], 0, BUF_COMPACT_SCRATCH);
            enc->setBuffer(_buffers[BUF_POSITION],  0, BUF_POSITION);
            enc->setBuffer(_buffers[BUF_VELOCITY],  0, BUF_VELOCITY);
            enc->setBuffer(_buffers[BUF_ENERGY],    0, BUF_ENERGY);
            enc->setBuffer(_buffers[BUF_STATE],     0, BUF_STATE);
            enc->setBuffer(_buffers[BUF_AGE],       0, BUF_AGE);
            enc->setBuffer(_buffers[BUF_RNG_STATE], 0, BUF_RNG_STATE);
            enc->setBuffer(_buffers[BUF_SIM_PARAMS], 0, BUF_SIM_PARAMS);
            // Dispatch enough threads for worst case (all alive = n)
            enc->dispatchThreadgroups(threadgroups(n, THREADS_PER_GROUP),
                                      MTL::Size(THREADS_PER_GROUP, 1, 1));
        }
        if (_compactCopyBackGenomePipeline) {
            constexpr size_t kGenomeScratchOffset = MAX_ENTITIES * 32;
            enc->setComputePipelineState(_compactCopyBackGenomePipeline);
            enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], kGenomeScratchOffset, BUF_COMPACT_SCRATCH);
            enc->setBuffer(_buffers[BUF_GENOME],    0, BUF_GENOME);
            enc->setBuffer(_buffers[BUF_SIM_PARAMS], 0, BUF_SIM_PARAMS);
            enc->dispatchThreadgroups(threadgroups(n, THREADS_PER_GROUP),
                                      MTL::Size(THREADS_PER_GROUP, 1, 1));
        }
        enc->endEncoding();
    }

    // Evolution (reads aliveCount from patched SimParams)
    {
        MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
        // Zero birth count before evolution
        *(uint32_t*)_buffers[BUF_BIRTH_COUNT]->contents() = 0;
        dispatchEvolution(enc);
        enc->endEncoding();
    }
}

// CPU follow-up: read GPU results, sync CPU state
void Simulation::dispatchCompactionCPU(MTL::CommandQueue* cmdQueue) {
    uint32_t n = _params.entityCount;  // old count (pre-compaction)
    uint32_t aliveCount = *(uint32_t*)_buffers[BUF_ENTITY_COUNT]->contents();

    // Read GPU reduction results for stats dashboard
    auto* reductionResults = (float*)_buffers[BUF_SORT_TEMP_VALS]->contents();
    uint32_t deadCount  = (uint32_t)reductionResults[2];
    double deadAgeSum   = reductionResults[3];
    _deathCountInterval += deadCount;
    _deathAgeSum += deadAgeSum;

    // Sync CPU-side params with what GPU wrote
    _params.entityCount = aliveCount;
    _params.mutationSigma = ((SimParams*)_buffers[BUF_SIM_PARAMS]->contents())->mutationSigma;

    // Entity ID compaction + death logging (only when events enabled)
    if (enableEvents) {
        auto* states    = (uint8_t*)_buffers[BUF_STATE]->contents();
        auto* positions = (simd_float2*)_buffers[BUF_POSITION]->contents();
        auto* velocities = (simd_float2*)_buffers[BUF_VELOCITY]->contents();
        auto* energyBuf = (float*)_buffers[BUF_ENERGY]->contents();
        auto* ages      = (float*)_buffers[BUF_AGE]->contents();
        auto* genomes   = (float*)_buffers[BUF_GENOME]->contents();
        char deathBuf[320];
        uint32_t aliveIdx = 0;

        // Note: state buffer is post-copy-back (compacted), iterate compacted entities
        // Actually we need pre-compaction state for death logging...
        // Since copy-back already ran, states[0..aliveCount-1] are alive.
        // Entity IDs need compacting from the pre-compaction order.
        // In no-events mode this is skipped entirely. For events mode,
        // we lose per-entity death details but keep birth logging.
        // TODO: preserve pre-compaction state for full death logging if needed
        for (uint32_t i = 0; i < aliveCount; i++) {
            _entityIds[i] = _entityIds[i]; // already compacted by position in buffer
        }
    }
}

// ═══ EVOLUTION DISPATCH ═════════════════════════════════════════════════════

void Simulation::dispatchEvolution(MTL::ComputeCommandEncoder* enc) {
    if (!_crossoverPipeline || !_mutationPipeline) return;

    // Asexual budding — high-energy entities clone without needing a mate
    if (_asexualBudPipeline) {
        enc->setComputePipelineState(_asexualBudPipeline);
        enc->setBuffer(_buffers[BUF_POSITION],    0, BUF_POSITION);
        enc->setBuffer(_buffers[BUF_VELOCITY],    0, BUF_VELOCITY);
        enc->setBuffer(_buffers[BUF_ENERGY],      0, BUF_ENERGY);
        enc->setBuffer(_buffers[BUF_GENOME],      0, BUF_GENOME);
        enc->setBuffer(_buffers[BUF_STATE],       0, BUF_STATE);
        enc->setBuffer(_buffers[BUF_AGE],         0, BUF_AGE);
        enc->setBuffer(_buffers[BUF_RNG_STATE],   0, BUF_RNG_STATE);
        enc->setBuffer(_buffers[BUF_BIRTH_COUNT], 0, BUF_BIRTH_COUNT);
        enc->setBuffer(_buffers[BUF_SIM_PARAMS],  0, BUF_SIM_PARAMS);
        enc->dispatchThreadgroups(threadgroups(_params.entityCount, THREADS_PER_GROUP),
                                  MTL::Size(THREADS_PER_GROUP, 1, 1));
    }

    // Sexual crossover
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

// ─── Event Logging ──────────────────────────────────────────────────────────

void Simulation::logDeaths() {
    auto* states    = (uint8_t*)_buffers[BUF_STATE]->contents();
    auto* positions = (simd_float2*)_buffers[BUF_POSITION]->contents();
    auto* energyBuf = (float*)_buffers[BUF_ENERGY]->contents();
    auto* ages      = (float*)_buffers[BUF_AGE]->contents();
    auto* genomes   = (float*)_buffers[BUF_GENOME]->contents();
    auto* velocities = (simd_float2*)_buffers[BUF_VELOCITY]->contents();

    char buf[320];
    for (uint32_t i = 0; i < _params.entityCount; i++) {
        if (!(states[i] & STATE_ALIVE)) {
            uint32_t gh = genomeHash(&genomes[i * GENOME_FLOATS], NN_WEIGHTS);
            snprintf(buf, sizeof(buf),
                "{\"event\":\"death\",\"frame\":%u,\"id\":%u,\"pos\":[%.1f,%.1f],"
                "\"vel\":[%.2f,%.2f],\"energy\":%.3f,\"age\":%.3f,\"genome\":\"%08x\"}\n",
                _params.frameNumber, _entityIds[i],
                positions[i].x, positions[i].y,
                velocities[i].x, velocities[i].y,
                energyBuf[i], ages[i], gh);
            _logger.log(buf);
        }
    }
}

void Simulation::logBirths(uint32_t preEvoCount) {
    if (_params.entityCount <= preEvoCount) return;

    auto* positions = (simd_float2*)_buffers[BUF_POSITION]->contents();
    auto* energyBuf = (float*)_buffers[BUF_ENERGY]->contents();
    auto* genomes   = (float*)_buffers[BUF_GENOME]->contents();

    // Buffer large enough for JSON + genome weights as comma-separated floats
    // 91 weights * ~12 chars each ≈ 1100 + header ≈ 1300
    char buf[4096];
    for (uint32_t idx = preEvoCount; idx < _params.entityCount; idx++) {
        _entityIds[idx] = _nextEntityId++;
        uint32_t gh = genomeHash(&genomes[idx * GENOME_FLOATS], NN_WEIGHTS);
        int n = snprintf(buf, sizeof(buf),
            "{\"event\":\"birth\",\"frame\":%u,\"id\":%u,\"pos\":[%.1f,%.1f],"
            "\"energy\":%.3f,\"genome\":\"%08x\",\"weights\":[",
            _params.frameNumber, _entityIds[idx],
            positions[idx].x, positions[idx].y,
            energyBuf[idx], gh);
        // Append NN weights as compact float array
        const float* w = &genomes[idx * GENOME_FLOATS];
        for (uint32_t j = 0; j < 374 && n < (int)sizeof(buf) - 20; j++) {
            if (j > 0) buf[n++] = ',';
            n += snprintf(buf + n, sizeof(buf) - n, "%.4f", w[j]);
        }
        n += snprintf(buf + n, sizeof(buf) - n, "]}\n");
        _logger.log(buf);
    }
}

void Simulation::logSnapshot() {
    auto* positions  = (simd_float2*)_buffers[BUF_POSITION]->contents();
    auto* velocities = (simd_float2*)_buffers[BUF_VELOCITY]->contents();
    auto* energyBuf  = (float*)_buffers[BUF_ENERGY]->contents();
    auto* ages       = (float*)_buffers[BUF_AGE]->contents();
    auto* states     = (uint8_t*)_buffers[BUF_STATE]->contents();
    auto* genomes    = (float*)_buffers[BUF_GENOME]->contents();

    char buf[384];
    for (uint32_t i = 0; i < _params.entityCount; i++) {
        uint32_t gh = genomeHash(&genomes[i * GENOME_FLOATS], NN_WEIGHTS);
        uint8_t  st = states[i];
        snprintf(buf, sizeof(buf),
            "{\"event\":\"snapshot\",\"frame\":%u,\"id\":%u,\"pos\":[%.1f,%.1f],"
            "\"vel\":[%.2f,%.2f],\"energy\":%.3f,\"age\":%.3f,"
            "\"alive\":%s,\"mating\":%s,\"genome\":\"%08x\"}\n",
            _params.frameNumber, _entityIds[i],
            positions[i].x, positions[i].y,
            velocities[i].x, velocities[i].y,
            energyBuf[i], ages[i],
            (st & STATE_ALIVE) ? "true" : "false",
            (st & STATE_WANTS_MATE) ? "true" : "false",
            gh);
        _logger.log(buf);
    }
    _logger.flush();
}

void Simulation::writeTrace() {
    auto* positions  = (simd_float2*)_buffers[BUF_POSITION]->contents();
    auto* velocities = (simd_float2*)_buffers[BUF_VELOCITY]->contents();
    auto* energyBuf  = (float*)_buffers[BUF_ENERGY]->contents();
    auto* ages       = (float*)_buffers[BUF_AGE]->contents();
    auto* states     = (uint8_t*)_buffers[BUF_STATE]->contents();
    auto* nearFood   = (simd_float2*)_buffers[BUF_NEAREST_FOOD]->contents();
    auto* nearMate   = (simd_float2*)_buffers[BUF_NEAREST_MATE]->contents();

    uint32_t n = _params.entityCount;
    for (uint32_t i = 0; i < n; i++) {
        TraceEntityRecord& r = _traceRecords[i];
        r.id        = _entityIds[i];
        r.posX      = positions[i].x;
        r.posY      = positions[i].y;
        r.velX      = velocities[i].x;
        r.velY      = velocities[i].y;
        r.energy    = energyBuf[i];
        r.age       = ages[i];
        r.state     = states[i];
        r.pad[0] = r.pad[1] = r.pad[2] = 0;
        r.nearFoodX = nearFood[i].x;
        r.nearFoodY = nearFood[i].y;
        r.nearMateX = nearMate[i].x;
        r.nearMateY = nearMate[i].y;
    }

    TraceFrameHeader fh;
    fh.frameNumber = _params.frameNumber;
    fh.entityCount = n;
    fh.dt          = _params.dt;
    fh.time        = _params.time;
    _trace.writeFrame(fh, _traceRecords.data(), n);
}

// ─── Main simulation step ───────────────────────────────────────────────────

void Simulation::step(MTL::CommandQueue* cmdQueue, float dt) {
    _params.dt = dt;
    _params.time += dt;
    _params.frameNumber++;

    // Dynamic food spawn rate — multi-frequency seasonal cycle
    {
        float popRatio = (float)_params.entityCount / 1000.0f;
        float scale = (popRatio < 1.0f) ? (1.0f + 2.0f * (1.0f - popRatio)) : 1.0f;
        float season = 0.5f + 0.3f * sinf(_params.time * 0.001f)
                            + 0.2f * sinf(_params.time * 0.0037f);
        // Rare harsh winter: every ~50k frames, food drops to 10% for ~2k frames
        float t50k = fmodf(_params.time * 0.00002f, 1.0f);
        if (t50k < 0.04f) season *= 0.1f;
        _params.foodSpawnRate = (0.01f + 0.02f * season) * scale;
    }

    // Localized disaster lifecycle — 500-frame hostile zone every ~10k frames
    {
        uint32_t cycle = _params.frameNumber % 10000;
        if (cycle == 0 && _params.frameNumber > 0) {
            // Start new disaster at random location
            float hw = WORLD_SIZE * 0.4f;
            _params.disasterX = ((float)((_params.frameNumber * 7919) % 10000) / 10000.0f) * 2.0f * hw - hw;
            _params.disasterY = ((float)((_params.frameNumber * 104729) % 10000) / 10000.0f) * 2.0f * hw - hw;
            _params.disasterRadius = 30.0f + ((float)((_params.frameNumber * 1013) % 10000) / 10000.0f) * 40.0f;
        } else if (cycle == 500) {
            _params.disasterRadius = 0.0f; // end disaster
        }
    }

    // Upload SimParams to GPU
    memcpy(_buffers[BUF_SIM_PARAMS]->contents(), &_params, sizeof(SimParams));

    // Zero pheromone deposit regions in scratch buffer (GPU is idle after previous waitUntilCompleted)
    {
        constexpr size_t kPheroGridBytes = GRID_CELLS * GRID_CELLS * sizeof(uint32_t);
        memset(_buffers[BUF_COMPACT_SCRATCH]->contents(), 0, kPheroGridBytes * 2);  // trail + food
    }

    // ═══ GPU Pass 1: Sense + Act + Predicate ═══
    // All GPU work before CPU prefix sum in a single command buffer (1 sync point)
    {
        MTL::CommandBuffer* cmdBuf = cmdQueue->commandBuffer();

        // Spatial hash stages need separate encoders (write→read dependency)
        {
            MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
            dispatchFoodSpatialHash(enc);
            dispatchSpatialHash(enc);
            enc->endEncoding();
        }
        // NN + Physics in one encoder (NN writes velocity, physics reads it — but
        // they operate on different entities within the same dispatch, so safe)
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
        // Scent deposit + merge/diffuse (entity trails + food scent)
        {
            MTL::Texture* trailCur  = _pheromoneFlip ? _trailA : _trailB;
            MTL::Texture* trailNext = _pheromoneFlip ? _trailB : _trailA;
            MTL::Texture* foodCur   = _pheromoneFlip ? _foodScentA : _foodScentB;
            MTL::Texture* foodNext  = _pheromoneFlip ? _foodScentB : _foodScentA;
            MTL::Size tgCount((GRID_CELLS + 15) / 16, (GRID_CELLS + 15) / 16, 1);
            MTL::Size tgSize(16, 16, 1);
            constexpr size_t kPheroGridBytes = GRID_CELLS * GRID_CELLS * sizeof(uint32_t);

            // Encoder 1: deposits (entity trail + food scent + alarm → scratch buffer)
            {
                MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
                if (_pheromoneDepositPipeline) {
                    enc->setComputePipelineState(_pheromoneDepositPipeline);
                    enc->setBuffer(_buffers[BUF_POSITION], 0, BUF_POSITION);
                    enc->setBuffer(_buffers[BUF_STATE],    0, BUF_STATE);
                    enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], 0, BUF_COMPACT_SCRATCH);
                    enc->setBuffer(_buffers[BUF_SIM_PARAMS], 0, BUF_SIM_PARAMS);
                    enc->dispatchThreadgroups(threadgroups(_params.entityCount, THREADS_PER_GROUP),
                                              MTL::Size(THREADS_PER_GROUP, 1, 1));
                }
                if (_foodScentDepositPipeline) {
                    enc->setComputePipelineState(_foodScentDepositPipeline);
                    enc->setBuffer(_buffers[BUF_FOOD_POS],    0, BUF_FOOD_POS);
                    enc->setBuffer(_buffers[BUF_FOOD_ACTIVE], 0, BUF_FOOD_ACTIVE);
                    enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], kPheroGridBytes, BUF_COMPACT_SCRATCH);
                    enc->setBuffer(_buffers[BUF_SIM_PARAMS],  0, BUF_SIM_PARAMS);
                    enc->dispatchThreadgroups(threadgroups(_params.foodCount, THREADS_PER_GROUP),
                                              MTL::Size(THREADS_PER_GROUP, 1, 1));
                }
                if (_alarmScentDepositPipeline) {
                    enc->setComputePipelineState(_alarmScentDepositPipeline);
                    enc->setBuffer(_buffers[BUF_POSITION], 0, BUF_POSITION);
                    enc->setBuffer(_buffers[BUF_STATE],    0, BUF_STATE);
                    enc->setBuffer(_buffers[BUF_GENOME],   0, BUF_GENOME);
                    enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], kPheroGridBytes * 2, BUF_COMPACT_SCRATCH);
                    enc->setBuffer(_buffers[BUF_SIM_PARAMS], 0, BUF_SIM_PARAMS);
                    enc->dispatchThreadgroups(threadgroups(_params.entityCount, THREADS_PER_GROUP),
                                              MTL::Size(THREADS_PER_GROUP, 1, 1));
                }
                // Cache interaction: entities deposit/retrieve energy from grid
                if (_cacheInteractPipeline) {
                    enc->setComputePipelineState(_cacheInteractPipeline);
                    enc->setBuffer(_buffers[BUF_POSITION], 0, BUF_POSITION);
                    enc->setBuffer(_buffers[BUF_STATE],    0, BUF_STATE);
                    enc->setBuffer(_buffers[BUF_ENERGY],   0, BUF_ENERGY);
                    enc->setBuffer(_buffers[BUF_GENOME],   0, BUF_GENOME);
                    MTL::Texture* cacheCur = _pheromoneFlip ? _cacheA : _cacheB;
                    enc->setTexture(cacheCur, 7);
                    enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], kPheroGridBytes * 3, BUF_COMPACT_SCRATCH);
                    enc->setBuffer(_buffers[BUF_SIM_PARAMS], 0, BUF_SIM_PARAMS);
                    enc->dispatchThreadgroups(threadgroups(_params.entityCount, THREADS_PER_GROUP),
                                              MTL::Size(THREADS_PER_GROUP, 1, 1));
                }
                enc->endEncoding();
            }

            // Encoder 2: merge deposits into textures + diffuse + decay
            {
                MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
                if (_trailDiffusePipeline) {
                    enc->setComputePipelineState(_trailDiffusePipeline);
                    enc->setTexture(trailCur,  1);
                    enc->setTexture(trailNext, 2);
                    enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], 0, BUF_COMPACT_SCRATCH);
                    enc->dispatchThreadgroups(tgCount, tgSize);
                }
                if (_foodScentDiffusePipeline) {
                    enc->setComputePipelineState(_foodScentDiffusePipeline);
                    enc->setTexture(foodCur,  3);
                    enc->setTexture(foodNext, 4);
                    enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], kPheroGridBytes, BUF_COMPACT_SCRATCH);
                    enc->dispatchThreadgroups(tgCount, tgSize);
                }
                if (_alarmScentDiffusePipeline) {
                    MTL::Texture* alarmCur  = _pheromoneFlip ? _alarmScentA : _alarmScentB;
                    MTL::Texture* alarmNext = _pheromoneFlip ? _alarmScentB : _alarmScentA;
                    enc->setComputePipelineState(_alarmScentDiffusePipeline);
                    enc->setTexture(alarmCur,  5);
                    enc->setTexture(alarmNext, 6);
                    enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], kPheroGridBytes * 2, BUF_COMPACT_SCRATCH);
                    enc->dispatchThreadgroups(tgCount, tgSize);
                }
                if (_cacheDiffusePipeline) {
                    MTL::Texture* cacheCur  = _pheromoneFlip ? _cacheA : _cacheB;
                    MTL::Texture* cacheNext = _pheromoneFlip ? _cacheB : _cacheA;
                    enc->setComputePipelineState(_cacheDiffusePipeline);
                    enc->setTexture(cacheCur,  7);
                    enc->setTexture(cacheNext, 8);
                    enc->setBuffer(_buffers[BUF_COMPACT_SCRATCH], kPheroGridBytes * 3, BUF_COMPACT_SCRATCH);
                    enc->dispatchThreadgroups(tgCount, tgSize);
                }
                enc->endEncoding();
            }

            _pheromoneFlip = !_pheromoneFlip;
        }
        // Compaction predicate
        if (_compactPredicatePipeline) {
            MTL::ComputeCommandEncoder* enc = cmdBuf->computeCommandEncoder();
            enc->setComputePipelineState(_compactPredicatePipeline);
            enc->setBuffer(_buffers[BUF_STATE],        0, BUF_STATE);
            enc->setBuffer(_buffers[BUF_ALIVE_PREFIX], 0, BUF_ALIVE_PREFIX);
            enc->setBuffer(_buffers[BUF_SIM_PARAMS],   0, BUF_SIM_PARAMS);
            enc->dispatchThreadgroups(threadgroups(MAX_ENTITIES, THREADS_PER_GROUP),
                                      MTL::Size(THREADS_PER_GROUP, 1, 1));
            enc->endEncoding();
        }

        // GPU prefix sum + scatter (no CPU sync needed!)
        dispatchGPUCompaction(cmdBuf);

        cmdBuf->commit();
        cmdBuf->waitUntilCompleted();
    }

    // ═══ CPU: read alive count, death stats, update params ═══
    dispatchCompactionCPU(cmdQueue);
    uint32_t preEvoCount = _params.entityCount; // post-compaction, pre-evolution

    // Entity count GPU sync — read birth count after evolution
    {
        uint32_t births = *(uint32_t*)_buffers[BUF_BIRTH_COUNT]->contents();
        _params.entityCount = std::min(_params.entityCount + births, (uint32_t)MAX_ENTITIES);
    }

    // Log births (offspring are at indices preEvoCount..entityCount-1)
    if (enableEvents) logBirths(preEvoCount);
    _birthCountInterval += _params.entityCount - preEvoCount;

    // ─── Diagnostic: validate entity buffer state ─────────────────────────────
    if (enableEvents && _params.frameNumber % 300 == 0) {
        auto* positions = (simd_float2*)_buffers[BUF_POSITION]->contents();
        auto* energyBuf = (float*)_buffers[BUF_ENERGY]->contents();
        auto* states    = (uint8_t*)_buffers[BUF_STATE]->contents();

        uint32_t actualAlive = 0, nanPos = 0, oobPos = 0, zeroEnergy = 0, notAlive = 0;
        float halfW = WORLD_SIZE * 0.5f;
        for (uint32_t i = 0; i < _params.entityCount; i++) {
            bool alive = (states[i] & STATE_ALIVE) != 0;
            bool posNan = std::isnan(positions[i].x) || std::isnan(positions[i].y);
            bool posOob = std::abs(positions[i].x) > halfW || std::abs(positions[i].y) > halfW;
            if (alive) actualAlive++;
            else notAlive++;
            if (posNan) nanPos++;
            if (posOob) oobPos++;
            if (energyBuf[i] <= 0.0f) zeroEnergy++;
        }
        fprintf(stderr, "[DIAG frame %u] entityCount=%u alive=%u notAlive=%u nanPos=%u oobPos=%u zeroEnergy=%u\n",
                _params.frameNumber, _params.entityCount, actualAlive, notAlive, nanPos, oobPos, zeroEnergy);
        // Print first 5 entity details
        uint32_t limit = std::min(_params.entityCount, 5u);
        for (uint32_t i = 0; i < limit; i++) {
            fprintf(stderr, "  [%u] pos=(%.1f,%.1f) energy=%.3f state=0x%02x\n",
                    i, positions[i].x, positions[i].y, energyBuf[i], states[i]);
        }
    }

    // Population floor — clone surviving top-energy entities with elevated mutation
    // (Preserves evolved traits through bottlenecks instead of injecting seed genomes)
    if (_params.entityCount < 100) {
        std::mt19937 rng(_params.frameNumber);
        std::uniform_int_distribution<uint32_t> seedDist(1, 0xFFFFFFFF);
        std::normal_distribution<float> offsetDist(0.0f, 35.0f);
        std::normal_distribution<float> mutNoise(0.0f, 1.0f);
        float cloneMutSigma = _params.mutationSigma * 3.0f;

        auto* positions = (simd_float2*)_buffers[BUF_POSITION]->contents();
        auto* velocities = (simd_float2*)_buffers[BUF_VELOCITY]->contents();
        auto* energyBuf = (float*)_buffers[BUF_ENERGY]->contents();
        auto* genomes = (float*)_buffers[BUF_GENOME]->contents();
        auto* states = (uint8_t*)_buffers[BUF_STATE]->contents();
        auto* ages = (float*)_buffers[BUF_AGE]->contents();
        auto* rngStates = (uint32_t*)_buffers[BUF_RNG_STATE]->contents();

        // Sort survivors by energy (descending) to clone the fittest
        std::vector<std::pair<float, uint32_t>> survivors;
        survivors.reserve(_params.entityCount);
        for (uint32_t i = 0; i < _params.entityCount; i++) {
            if (states[i] & STATE_ALIVE)
                survivors.push_back({energyBuf[i], i});
        }
        std::sort(survivors.begin(), survivors.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        uint32_t donorCount = std::max((uint32_t)1, (uint32_t)(survivors.size() / 2));
        uint32_t toSpawn = 100 - _params.entityCount;
        float hw = WORLD_SIZE * 0.45f;

        for (uint32_t i = 0; i < toSpawn; i++) {
            uint32_t idx = _params.entityCount + i;
            if (idx >= MAX_ENTITIES) break;

            // Pick a random donor from the top half of survivors
            uint32_t donorSlot = survivors[rng() % donorCount].second;
            uint32_t srcBase = donorSlot * GENOME_FLOATS;
            uint32_t dstBase = idx * GENOME_FLOATS;

            // Clone genome with elevated mutation
            memcpy(&genomes[dstBase], &genomes[srcBase], GENOME_FLOATS * sizeof(float));
            for (uint32_t j = 0; j < NN_WEIGHTS; j++) {
                if ((rng() % 100) < 30) // 30% mutation rate (3x normal)
                    genomes[dstBase + j] += mutNoise(rng) * cloneMutSigma;
            }
            // Mutate gates
            for (uint32_t j = 307; j <= 353; j++) {
                if ((rng() % 100) < 20)
                    genomes[dstBase + j] += mutNoise(rng) * cloneMutSigma * 0.5f;
            }
            // Mutate phenotype genes
            for (uint32_t j = 370; j <= 373; j++) {
                if ((rng() % 100) < 20)
                    genomes[dstBase + j] += mutNoise(rng) * cloneMutSigma * 0.3f;
            }
            // Clear runtime state
            for (uint32_t j = 354; j <= 369; j++)
                genomes[dstBase + j] = 0.0f;
            for (uint32_t j = 374; j <= 377; j++)
                genomes[dstBase + j] = 0.0f;

            // Spawn near donor with offset
            float ox = std::clamp(positions[donorSlot].x + offsetDist(rng), -hw, hw);
            float oy = std::clamp(positions[donorSlot].y + offsetDist(rng), -hw, hw);
            positions[idx] = simd_make_float2(ox, oy);
            velocities[idx] = simd_make_float2(0.0f, 0.0f);
            energyBuf[idx] = 1.0f;
            states[idx] = STATE_ALIVE;
            ages[idx] = 0.0f;
            rngStates[idx] = seedDist(rng);
            _entityIds[idx] = _nextEntityId++;

            if (enableEvents) {
                char buf[4096];
                uint32_t gh = genomeHash(&genomes[dstBase], NN_WEIGHTS);
                int n = snprintf(buf, sizeof(buf),
                    "{\"event\":\"respawn\",\"frame\":%u,\"id\":%u,\"pos\":[%.1f,%.1f],\"genome\":\"%08x\",\"donor\":%u,\"weights\":[",
                    _params.frameNumber, _entityIds[idx], positions[idx].x, positions[idx].y, gh, _entityIds[donorSlot]);
                const float* w = &genomes[dstBase];
                for (uint32_t j = 0; j < 374 && n < (int)sizeof(buf) - 20; j++) {
                    if (j > 0) buf[n++] = ',';
                    n += snprintf(buf + n, sizeof(buf) - n, "%.4f", w[j]);
                }
                snprintf(buf + n, sizeof(buf) - n, "]}\n");
                _logger.log(buf);
            }
        }
        _params.entityCount = std::min(_params.entityCount + toSpawn, (uint32_t)MAX_ENTITIES);
    }

    // Periodic snapshot (every 600 frames ≈ 5s at 120fps)
    if (enableEvents && _params.frameNumber % 600 == 0) {
        logSnapshot();
    }

    // Binary trace (every traceInterval frames)
    if (enableEvents && traceInterval > 0 && _params.frameNumber % traceInterval == 0) {
        writeTrace();
    }

    // Population stats CSV (every _statsInterval frames)
    if (_statsInterval > 0 && _params.frameNumber % _statsInterval == 0) {
        writeStats();
    }
}

// ─── Population Stats ───────────────────────────────────────────────────────

void Simulation::writeStats() {
    auto* energyBuf = (float*)_buffers[BUF_ENERGY]->contents();
    auto* ages      = (float*)_buffers[BUF_AGE]->contents();
    auto* genomes   = (float*)_buffers[BUF_GENOME]->contents();
    auto* foodActive = (uint32_t*)_buffers[BUF_FOOD_ACTIVE]->contents();

    uint32_t n = _params.entityCount;
    const float AGE_THRESHOLD = 0.005f;  // ~36 frames, skip newborns

    uint32_t predCount = 0, preyCount = 0;
    double predEnergySum = 0, preyEnergySum = 0;
    float predEnergyMax = 0, preyEnergyMax = 0;
    std::vector<float> predEnergies, preyEnergies;
    predEnergies.reserve(n / 10);
    preyEnergies.reserve(n);

    double inputGateSum[15] = {}, inputGateSumSq[15] = {};
    double hiddenGateSum[16] = {}, hiddenGateSumSq[16] = {};
    double foodScentSum = 0;
    double weightSum[20] = {}, weightSumSq[20] = {};
    uint32_t matureCount = 0;

    for (uint32_t i = 0; i < n; i++) {
        const float* g = &genomes[i * GENOME_FLOATS];
        float predSig = 1.0f / (1.0f + expf(-g[372]));
        bool isPred = predSig > 0.5f;

        float e = energyBuf[i];
        if (isPred) {
            predCount++;
            predEnergySum += e;
            if (e > predEnergyMax) predEnergyMax = e;
            predEnergies.push_back(e);
        } else {
            preyCount++;
            preyEnergySum += e;
            if (e > preyEnergyMax) preyEnergyMax = e;
            preyEnergies.push_back(e);
        }

        if (ages[i] < AGE_THRESHOLD) continue;
        matureCount++;

        for (int j = 0; j < 15; j++) {
            float gv = 1.0f / (1.0f + expf(-g[323 + j]));
            inputGateSum[j] += gv;
            inputGateSumSq[j] += gv * gv;
        }
        for (int j = 0; j < 16; j++) {
            float gv = 1.0f / (1.0f + expf(-g[307 + j]));
            hiddenGateSum[j] += gv;
            hiddenGateSumSq[j] += gv * gv;
        }
        foodScentSum += g[370];
        for (int j = 0; j < 20; j++) {
            weightSum[j] += g[j];
            weightSumSq[j] += g[j] * g[j];
        }
    }

    auto median = [](std::vector<float>& v) -> float {
        if (v.empty()) return 0.0f;
        size_t mid = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + mid, v.end());
        return v[mid];
    };

    uint32_t activeFood = 0;
    for (uint32_t i = 0; i < _params.maxFood; i++) {
        if (foodActive[i]) activeFood++;
    }

    float meanLifespan = (_deathCountInterval > 0)
        ? (float)(_deathAgeSum / _deathCountInterval) : 0.0f;

    char buf[4096];
    int pos = 0;

    pos += snprintf(buf + pos, sizeof(buf) - pos, "%u,%.3f,%u,%u,%u,",
        _params.frameNumber, _params.time, n, predCount, preyCount);
    pos += snprintf(buf + pos, sizeof(buf) - pos, "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,",
        predCount > 0 ? predEnergySum / predCount : 0.0,
        preyCount > 0 ? preyEnergySum / preyCount : 0.0,
        (double)median(predEnergies), (double)median(preyEnergies),
        (double)predEnergyMax, (double)preyEnergyMax);
    pos += snprintf(buf + pos, sizeof(buf) - pos, "%.6f,%u,%u,%u,",
        meanLifespan, _deathCountInterval, _birthCountInterval, activeFood);

    for (int j = 0; j < 15; j++) {
        float mean = matureCount > 0 ? inputGateSum[j] / matureCount : 0;
        pos += snprintf(buf + pos, sizeof(buf) - pos, "%.4f,", mean);
    }
    for (int j = 0; j < 15; j++) {
        float mean = matureCount > 0 ? inputGateSum[j] / matureCount : 0;
        float var = matureCount > 0 ? inputGateSumSq[j] / matureCount - mean * mean : 0;
        pos += snprintf(buf + pos, sizeof(buf) - pos, "%.4f,", sqrtf(fmaxf(var, 0.0f)));
    }
    for (int j = 0; j < 16; j++) {
        float mean = matureCount > 0 ? hiddenGateSum[j] / matureCount : 0;
        pos += snprintf(buf + pos, sizeof(buf) - pos, "%.4f,", mean);
    }
    for (int j = 0; j < 16; j++) {
        float mean = matureCount > 0 ? hiddenGateSum[j] / matureCount : 0;
        float var = matureCount > 0 ? hiddenGateSumSq[j] / matureCount - mean * mean : 0;
        pos += snprintf(buf + pos, sizeof(buf) - pos, "%.4f,", sqrtf(fmaxf(var, 0.0f)));
    }
    pos += snprintf(buf + pos, sizeof(buf) - pos, "%.4f,",
        matureCount > 0 ? foodScentSum / matureCount : 0.0);
    for (int j = 0; j < 20; j++) {
        float mean = matureCount > 0 ? weightSum[j] / matureCount : 0;
        float var = matureCount > 0 ? weightSumSq[j] / matureCount - mean * mean : 0;
        float std = sqrtf(fmaxf(var, 0.0f));
        pos += snprintf(buf + pos, sizeof(buf) - pos, j < 19 ? "%.4f," : "%.4f\n", std);
    }

    _stats.writeRow(buf);
    _deathCountInterval = 0;
    _birthCountInterval = 0;
    _deathAgeSum = 0.0;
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
        shadowEnc->setCullMode(MTL::CullModeNone);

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

        // No culling for all geometry (icosphere winding is mixed)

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
        sceneEnc->setCullMode(MTL::CullModeNone);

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
        sceneEnc->setCullMode(MTL::CullModeNone);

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
