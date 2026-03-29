#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include <SDL.h>
#include <objc/message.h>

#include <simd/simd.h>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <chrono>

#include "imgui.h"
#include "imgui_impl_sdl2.h"
#include "imgui_impl_metal.h"

#include "types.h"
#include "simulation.h"

// ─── Constants ──────────────────────────────────────────────────────────────

static const int WIN_W = 1280;
static const int WIN_H = 800;

// ─── Matrix helpers ─────────────────────────────────────────────────────────

static simd_float4x4 makePerspective(float fovY, float aspect, float nearZ, float farZ) {
    float ys = 1.0f / tanf(fovY * 0.5f);
    float xs = ys / aspect;
    float zs = farZ / (nearZ - farZ);
    simd_float4x4 m = {};
    m.columns[0] = simd_make_float4(xs, 0, 0, 0);
    m.columns[1] = simd_make_float4(0, ys, 0, 0);
    m.columns[2] = simd_make_float4(0, 0, zs, -1);
    m.columns[3] = simd_make_float4(0, 0, zs * nearZ, 0);
    return m;
}

static simd_float4x4 makeLookAt(simd_float3 eye, simd_float3 target, simd_float3 up) {
    simd_float3 z = simd_normalize(eye - target);
    simd_float3 x = simd_normalize(simd_cross(up, z));
    simd_float3 y = simd_cross(z, x);
    simd_float4x4 m = {};
    m.columns[0] = simd_make_float4(x.x, y.x, z.x, 0);
    m.columns[1] = simd_make_float4(x.y, y.y, z.y, 0);
    m.columns[2] = simd_make_float4(x.z, y.z, z.z, 0);
    m.columns[3] = simd_make_float4(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1);
    return m;
}

static simd_float4x4 makeOrtho(float left, float right, float bottom, float top, float nearZ, float farZ) {
    float rl = right - left;
    float tb = top - bottom;
    float fn = farZ - nearZ;
    simd_float4x4 m = {};
    m.columns[0] = simd_make_float4(2.0f / rl, 0, 0, 0);
    m.columns[1] = simd_make_float4(0, 2.0f / tb, 0, 0);
    m.columns[2] = simd_make_float4(0, 0, -1.0f / fn, 0);
    m.columns[3] = simd_make_float4(-(right + left) / rl, -(top + bottom) / tb, -nearZ / fn, 1);
    return m;
}

static simd_float4x4 matmul(simd_float4x4 a, simd_float4x4 b) {
    return simd_mul(a, b);
}

// ─── Main ───────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    // ─── Headless mode: ./run --headless 1000000 [--no-events] ──────
    uint32_t headlessFrames = 0;
    bool noEvents = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--headless") == 0 && i + 1 < argc) {
            headlessFrames = (uint32_t)atoi(argv[i + 1]);
        }
        if (strcmp(argv[i], "--no-events") == 0) {
            noEvents = true;
        }
    }

    if (headlessFrames > 0) {
        // Minimal Metal setup — no window, no SDL video, no ImGui
        MTL::Device* device = MTL::CreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "No Metal device\n"); return 1; }
        MTL::CommandQueue* cmdQueue = device->newCommandQueue();

        Simulation sim(device);
        if (noEvents) {
            sim.enableEvents = false;
            fprintf(stderr, "Event logging disabled (--no-events)\n");
        }
        float dt = 1.0f / 60.0f;

        fprintf(stderr, "Headless: running %u frames...\n", headlessFrames);
        auto startTime = std::chrono::high_resolution_clock::now();
        uint32_t reportInterval = std::max(1u, headlessFrames / 100);

        for (uint32_t f = 0; f < headlessFrames; f++) {
            sim.step(cmdQueue, dt);
            if ((f + 1) % reportInterval == 0 || f == headlessFrames - 1) {
                auto now = std::chrono::high_resolution_clock::now();
                double elapsed = std::chrono::duration<double>(now - startTime).count();
                double fps = (f + 1) / elapsed;
                fprintf(stderr, "\r  [%u/%u] pop=%u  %.0f frames/sec  %.1fs elapsed",
                        f + 1, headlessFrames, sim.entityCount(), fps, elapsed);
            }
        }

        auto endTime = std::chrono::high_resolution_clock::now();
        double total = std::chrono::duration<double>(endTime - startTime).count();
        fprintf(stderr, "\nDone: %u frames in %.1fs (%.0f fps)\n",
                headlessFrames, total, headlessFrames / total);

        cmdQueue->release();
        device->release();
        return 0;
    }

    SDL_Init(SDL_INIT_VIDEO);

    SDL_Window* window = SDL_CreateWindow(
        "Metal Life Simulator",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        WIN_W, WIN_H,
        SDL_WINDOW_ALLOW_HIGHDPI | SDL_WINDOW_RESIZABLE);

    if (!window) {
        fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
        return 1;
    }

    // Get Metal layer from SDL window
    SDL_MetalView metalView = SDL_Metal_CreateView(window);
    CA::MetalLayer* layer = (CA::MetalLayer*)SDL_Metal_GetLayer(metalView);

    MTL::Device* device = MTL::CreateSystemDefaultDevice();
    if (!device) {
        fprintf(stderr, "No Metal device found\n");
        return 1;
    }

    layer->setDevice(device);
    layer->setPixelFormat(MTL::PixelFormatBGRA8Unorm);

    MTL::CommandQueue* cmdQueue = device->newCommandQueue();

    int drawW, drawH;
    SDL_Metal_GetDrawableSize(window, &drawW, &drawH);

    // ImGui setup
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();

    ImGui_ImplSDL2_InitForMetal(window);
    ImGui_ImplMetal_Init((__bridge id<MTLDevice>)device);

    // Create simulation
    Simulation sim(device);
    sim.ssaoEnabled = false;
    sim.ssaoIntensity = 0.5f;
    sim.bloomStrength = 0.0f;
    sim.vignetteStrength = 0.0f;
    sim.chromaticAberration = 0.0f;

    // 3D Camera state
    float camTargetX = 0.0f, camTargetZ = 0.0f;
    float camDistance = 400.0f;
    float camAzimuth = M_PI / 4.0f;    // 45 degrees for isometric
    float camElevation = M_PI / 6.0f;  // 30 degrees tilt
    bool dragging = false;
    bool rotating = false;
    int lastMouseX = 0, lastMouseY = 0;
    bool paused = false;
    int stepsPerFrame = 1;
    bool running = true;

    Uint64 lastTime = SDL_GetPerformanceCounter();
    Uint64 freq = SDL_GetPerformanceFrequency();

    while (running) {
        // ─── Events ─────────────────────────────────────────────────
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            ImGui_ImplSDL2_ProcessEvent(&event);

            switch (event.type) {
                case SDL_QUIT:
                    running = false;
                    break;

                case SDL_KEYDOWN:
                    if (event.key.keysym.sym == SDLK_ESCAPE) running = false;
                    if (event.key.keysym.sym == SDLK_SPACE)  paused = !paused;
                    if (event.key.keysym.sym == SDLK_r)      sim.reset();
                    break;

                case SDL_MOUSEBUTTONDOWN:
                    if (!io.WantCaptureMouse) {
                        if (event.button.button == SDL_BUTTON_LEFT) {
                            dragging = true;
                            lastMouseX = event.button.x;
                            lastMouseY = event.button.y;
                        }
                        if (event.button.button == SDL_BUTTON_RIGHT) {
                            rotating = true;
                            lastMouseX = event.button.x;
                            lastMouseY = event.button.y;
                        }
                    }
                    break;

                case SDL_MOUSEBUTTONUP:
                    if (event.button.button == SDL_BUTTON_LEFT)
                        dragging = false;
                    if (event.button.button == SDL_BUTTON_RIGHT)
                        rotating = false;
                    break;

                case SDL_MOUSEMOTION:
                    if (!io.WantCaptureMouse) {
                        float dx = (float)(event.motion.x - lastMouseX);
                        float dy = (float)(event.motion.y - lastMouseY);

                        if (dragging) {
                            // Left-click drag: pan camera target
                            float worldPerPixel = camDistance / (float)drawW;
                            camTargetX -= (dx * cosf(camAzimuth) + dy * sinf(camAzimuth) * sinf(camElevation)) * worldPerPixel;
                            camTargetZ += (dx * sinf(camAzimuth) - dy * cosf(camAzimuth) * sinf(camElevation)) * worldPerPixel;
                        }
                        if (rotating) {
                            // Right-click drag: orbit camera
                            camAzimuth -= dx * 0.005f;
                            camElevation += dy * 0.005f;
                            camElevation = fmaxf(0.05f, fminf(camElevation, (float)M_PI * 0.45f));
                        }
                        if (dragging || rotating) {
                            lastMouseX = event.motion.x;
                            lastMouseY = event.motion.y;
                        }
                    }
                    break;

                case SDL_MOUSEWHEEL:
                    if (!io.WantCaptureMouse) {
                        float factor = (event.wheel.y > 0) ? 0.9f : 1.0f / 0.9f;
                        camDistance *= factor;
                        camDistance = fmaxf(10.0f, fminf(camDistance, 2000.0f));
                    }
                    break;

                case SDL_WINDOWEVENT:
                    if (event.window.event == SDL_WINDOWEVENT_SIZE_CHANGED) {
                        SDL_Metal_GetDrawableSize(window, &drawW, &drawH);
                    }
                    break;
            }
        }

        // ─── Timing ─────────────────────────────────────────────────
        Uint64 now = SDL_GetPerformanceCounter();
        float dt = (float)(now - lastTime) / (float)freq;
        lastTime = now;
        dt = fminf(dt, 1.0f / 15.0f);

        // ─── Metal rendering ────────────────────────────────────────
        @autoreleasepool {
            CA::MetalDrawable* drawable = layer->nextDrawable();
            if (!drawable) continue;

            // ImGui new frame
            MTL::RenderPassDescriptor* imguiRPDesc = MTL::RenderPassDescriptor::alloc()->init();
            imguiRPDesc->colorAttachments()->object(0)->setTexture(drawable->texture());
            imguiRPDesc->colorAttachments()->object(0)->setLoadAction(MTL::LoadActionLoad);
            imguiRPDesc->colorAttachments()->object(0)->setStoreAction(MTL::StoreActionStore);
            ImGui_ImplMetal_NewFrame((__bridge MTLRenderPassDescriptor*)imguiRPDesc);
            ImGui_ImplSDL2_NewFrame();
            ImGui::NewFrame();

            // Stats panel
        ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(280, 480), ImGuiCond_FirstUseEver);
        ImGui::Begin("Simulation");

        ImGui::Text("Entities: %u", sim.entityCount());
        ImGui::Text("Food: %u", sim.foodCount());
        ImGui::Text("Frame: %u", sim.params().frameNumber);
        ImGui::Text("FPS: %.1f", 1.0f / dt);
        ImGui::Separator();

        ImGui::Checkbox("Paused", &paused);
        ImGui::SliderInt("Steps/Frame", &stepsPerFrame, 1, 50);
        if (ImGui::Button("Reset")) sim.reset();
        ImGui::Separator();

        ImGui::Text("Parameters");
        ImGui::SliderFloat("Energy/Food", &sim.params().energyPerFood, 0.1f, 2.0f);
        ImGui::SliderFloat("Energy Drain", &sim.params().energyDrain, 0.001f, 0.2f);
        ImGui::SliderFloat("Move Cost", &sim.params().moveEnergyCost, 0.0f, 0.05f);
        ImGui::SliderFloat("Repro Threshold", &sim.params().reproThreshold, 0.5f, 3.0f);
        ImGui::SliderFloat("Mutation Rate", &sim.params().mutationRate, 0.01f, 0.5f);
        ImGui::SliderFloat("Speciation", &sim.params().matingThreshold, 0.1f, 0.9f);
        ImGui::SliderFloat("Max Speed", &sim.params().maxSpeed, 0.5f, 10.0f);
        ImGui::Separator();
        ImGui::Text("Predator-Prey");
        ImGui::SliderFloat("Pred Drain", &sim.params().predatorDrainMult, 1.0f, 10.0f);
        ImGui::SliderFloat("Pred Speed", &sim.params().predatorSpeedMult, 0.5f, 2.0f);
        ImGui::SliderFloat("Pred Range", &sim.params().predatorEatRange, 0.5f, 5.0f);
        ImGui::SliderFloat("Pred Gain", &sim.params().predatorEnergyGain, 0.1f, 3.0f);
        ImGui::Separator();
        ImGui::Text("Terrain");
        ImGui::SliderFloat("Terrain Scale", &sim.params().terrainScale, 1.0f, 20.0f);
        ImGui::SliderFloat("Slope Cost", &sim.params().slopeCostMult, 0.0f, 5.0f);
        ImGui::SliderFloat("Food Spawn", &sim.params().foodSpawnRate, 0.0f, 0.05f);
        { int fc = (int)sim.params().foodCount;
          if (ImGui::SliderInt("Food Count", &fc, 256, 16384))
              sim.params().foodCount = (uint32_t)fc; }
        ImGui::Separator();

        ImGui::Text("Camera: dist=%.0f az=%.1f el=%.1f",
                     camDistance, camAzimuth * 180.0f / M_PI, camElevation * 180.0f / M_PI);
        ImGui::Text("Target: (%.1f, %.1f)", camTargetX, camTargetZ);
        ImGui::Separator();

        ImGui::Text("Post-Processing");
        ImGui::Checkbox("SSAO", &sim.ssaoEnabled);
        ImGui::SliderFloat("SSAO Radius", &sim.ssaoRadius, 0.1f, 5.0f);
        ImGui::SliderFloat("SSAO Intensity", &sim.ssaoIntensity, 0.5f, 3.0f);
        ImGui::SliderFloat("Bloom", &sim.bloomStrength, 0.0f, 1.0f);
        ImGui::SliderFloat("Vignette", &sim.vignetteStrength, 0.0f, 2.0f);
        ImGui::SliderFloat("Chrom. Aberr.", &sim.chromaticAberration, 0.0f, 0.01f);

        ImGui::End();
        ImGui::Render();

            MTL::CommandBuffer* cmdBuf = cmdQueue->commandBuffer();

            // Simulation steps (stepsPerFrame > 1 = fast-forward)
            if (!paused) {
                for (int s = 0; s < stepsPerFrame; s++) {
                    sim.step(cmdQueue, dt);
                }
            }

            // ─── 3D Camera computation ──────────────────────────────
            float cosAz = cosf(camAzimuth), sinAz = sinf(camAzimuth);
            float cosEl = cosf(camElevation), sinEl = sinf(camElevation);
            simd_float3 camTarget = simd_make_float3(camTargetX, 0.0f, camTargetZ);
            simd_float3 camEye = camTarget + simd_make_float3(
                cosEl * sinAz * camDistance,
                sinEl * camDistance,
                cosEl * cosAz * camDistance
            );
            simd_float3 camUp = simd_make_float3(0, 1, 0);

            float aspect = (float)drawW / (float)drawH;
            float nearZ = 1.0f;
            float farZ = 2000.0f;
            simd_float4x4 view = makeLookAt(camEye, camTarget, camUp);
            simd_float4x4 proj = makePerspective(45.0f * M_PI / 180.0f, aspect, nearZ, farZ);
            simd_float4x4 viewProj = matmul(proj, view);

            // Light VP (orthographic, covers world)
            simd_float3 lightDir = simd_normalize(simd_make_float3(0.5f, 1.0f, 0.3f));
            float hw = WORLD_SIZE * 0.6f;
            simd_float3 lightPos = lightDir * hw;
            simd_float4x4 lightView = makeLookAt(lightPos, simd_make_float3(0,0,0), simd_make_float3(0,1,0));
            simd_float4x4 lightProj = makeOrtho(-hw, hw, -hw, hw, 0.1f, hw * 3.0f);
            simd_float4x4 lightVP = matmul(lightProj, lightView);

            RenderUniforms uniforms = {};
            uniforms.viewProj = viewProj;
            uniforms.lightVP = lightVP;
            uniforms.cameraPos = camEye;
            uniforms.worldSize = WORLD_SIZE;
            uniforms.lightDir = lightDir;
            uniforms.time = sim.params().time;
            uniforms.zoom = camDistance;
            uniforms.shadowBias = 0.005f;
            uniforms.nearZ = nearZ;
            uniforms.farZ = farZ;

            // Render simulation
            sim.render(cmdBuf, drawable->texture(), uniforms, drawW, drawH);

            // ImGui render pass
            MTL::RenderCommandEncoder* imguiEnc = cmdBuf->renderCommandEncoder(imguiRPDesc);
            imguiRPDesc->release();

            ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(),
                (__bridge id<MTLCommandBuffer>)cmdBuf,
                (__bridge id<MTLRenderCommandEncoder>)imguiEnc);
            imguiEnc->endEncoding();

            cmdBuf->presentDrawable(drawable);
            cmdBuf->commit();
        }
    }

    // Cleanup
    ImGui_ImplMetal_Shutdown();
    ImGui_ImplSDL2_Shutdown();
    ImGui::DestroyContext();

    cmdQueue->release();
    device->release();

    SDL_Metal_DestroyView(metalView);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}
