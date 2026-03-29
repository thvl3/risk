#pragma once
#include <Metal/Metal.hpp>
#include "types.h"

class Simulation {
public:
    Simulation(MTL::Device* device);
    ~Simulation();

    void step(MTL::CommandQueue* cmdQueue, float dt);
    void render(MTL::CommandBuffer* cmdBuf, MTL::Texture* target,
                const RenderUniforms& uniforms, int drawW, int drawH);

    uint32_t entityCount() const { return _params.entityCount; }
    uint32_t foodCount()   const { return _params.foodCount; }
    SimParams& params()           { return _params; }

    // Post-processing parameters (exposed for ImGui)
    bool  ssaoEnabled       = true;
    float ssaoRadius        = 1.5f;
    float ssaoIntensity     = 1.5f;
    float bloomStrength     = 0.3f;
    float vignetteStrength  = 0.8f;
    float chromaticAberration = 0.003f;

    void reset();

private:
    MTL::Device* _device;

    // ECS Buffers
    MTL::Buffer* _buffers[BUF_COUNT];

    // ═══ SPATIAL HASH PIPELINES ═══
    MTL::ComputePipelineState* _buildHashPipeline;
    MTL::ComputePipelineState* _clearCellsPipeline;
    MTL::ComputePipelineState* _findCellRangesPipeline;
    MTL::ComputePipelineState* _findNeighborsPipeline;
    MTL::ComputePipelineState* _bitonicSortPipeline;

    // ═══ FOOD SPATIAL HASH PIPELINES ═══
    MTL::ComputePipelineState* _buildFoodHashPipeline;
    MTL::ComputePipelineState* _clearFoodCellsPipeline;
    MTL::ComputePipelineState* _findFoodCellRangesPipeline;
    MTL::ComputePipelineState* _bitonicSortFoodPipeline;

    // ═══ NEURAL NET PIPELINES ═══
    MTL::ComputePipelineState* _neuralNetPipeline;

    // ═══ PHYSICS PIPELINES ═══
    MTL::ComputePipelineState* _physicsPipeline;
    MTL::ComputePipelineState* _spawnFoodPipeline;

    // ═══ STREAM COMPACTION PIPELINES ═══
    MTL::ComputePipelineState* _compactPredicatePipeline;
    MTL::ComputePipelineState* _compactScatterSmallPipeline;
    MTL::ComputePipelineState* _compactCopyBackSmallPipeline;
    MTL::ComputePipelineState* _compactScatterGenomePipeline;
    MTL::ComputePipelineState* _compactCopyBackGenomePipeline;

    // ═══ EVOLUTION PIPELINES ═══
    MTL::ComputePipelineState* _crossoverPipeline;
    MTL::ComputePipelineState* _mutationPipeline;

    // ═══ RENDERING PIPELINES ═══
    MTL::ComputePipelineState* _buildArgsPipeline;

    // 3D Rendering
    MTL::RenderPipelineState*  _entity3DPipeline;
    MTL::RenderPipelineState*  _entityShadowPipeline;
    MTL::RenderPipelineState*  _food3DPipeline;
    MTL::RenderPipelineState*  _foodShadowPipeline;
    MTL::RenderPipelineState*  _ground3DPipeline;
    MTL::DepthStencilState*    _depthState;

    // Post-processing
    MTL::RenderPipelineState*  _ssaoPipeline;
    MTL::RenderPipelineState*  _ssaoBlurPipeline;
    MTL::RenderPipelineState*  _bloomExtractPipeline;
    MTL::RenderPipelineState*  _bloomBlurPipeline;
    MTL::RenderPipelineState*  _compositePipeline;

    // Textures
    MTL::Texture* _shadowMapTex;
    MTL::Texture* _hdrTexture;
    MTL::Texture* _sceneDepthTex;
    MTL::Texture* _ssaoTexture;
    MTL::Texture* _ssaoBlurTexture;
    MTL::Texture* _bloomTexA;
    MTL::Texture* _bloomTexB;

    // SSAO kernel samples
    MTL::Buffer* _ssaoKernelBuf;

    // Mesh
    MTL::Buffer* _icosphereVB;  // packed_float3[42]
    MTL::Buffer* _icosphereIB;  // uint16_t[240]
    uint32_t     _icosphereIndexCount;

    // Cliff mesh
    MTL::Buffer* _cliffVB;
    MTL::Buffer* _cliffIB;
    uint32_t     _cliffIndexCount;
    MTL::RenderPipelineState* _cliffPipeline;
    MTL::RenderPipelineState* _cliffShadowPipeline;

    // Tree mesh + instances
    MTL::Buffer* _treeMeshVB;
    MTL::Buffer* _treeMeshIB;
    uint32_t     _treeIndexCount;
    MTL::Buffer* _treePositions;
    MTL::Buffer* _treeVariation;
    uint32_t     _treeCount;
    MTL::RenderPipelineState* _treePipeline;
    MTL::RenderPipelineState* _treeShadowPipeline;

    SimParams _params;

    void allocateBuffers();
    void createPipelines(MTL::Library* library);
    void seedInitialState();
    void generateIcosphere();
    void generateSSAOKernel();
    void generateCliffMesh();
    void generateTrees();
    void ensureTextures(int w, int h);

    // Pipeline stage dispatches
    void dispatchFoodSpatialHash(MTL::ComputeCommandEncoder* enc);
    void dispatchSpatialHash(MTL::ComputeCommandEncoder* enc);
    void dispatchNeuralNet(MTL::ComputeCommandEncoder* enc);
    void dispatchPhysics(MTL::ComputeCommandEncoder* enc);
    void dispatchCompaction(MTL::CommandQueue* cmdQueue);
    void dispatchEvolution(MTL::ComputeCommandEncoder* enc);
};
