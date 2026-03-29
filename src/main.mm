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

#include "imgui.h"
#include "imgui_impl_sdl2.h"
#include "imgui_impl_metal.h"

#include "types.h"
#include "simulation.h"

// ─── Constants ──────────────────────────────────────────────────────────────

static const int WIN_W = 1280;
static const int WIN_H = 800;

// ─── Matrix helpers ─────────────────────────────────────────────────────────

static simd_float4x4 ortho2D(float left, float right, float bottom, float top) {
    float rl = right - left;
    float tb = top - bottom;
    simd_float4x4 m = {};
    m.columns[0] = simd_make_float4(2.0f / rl, 0, 0, 0);
    m.columns[1] = simd_make_float4(0, 2.0f / tb, 0, 0);
    m.columns[2] = simd_make_float4(0, 0, -1, 0);
    m.columns[3] = simd_make_float4(-(right + left) / rl, -(top + bottom) / tb, 0, 1);
    return m;
}

// ─── Main ───────────────────────────────────────────────────────────────────

int main(int, char**) {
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

    // Create depth texture
    int drawW, drawH;
    SDL_Metal_GetDrawableSize(window, &drawW, &drawH);

    auto makeDepthTex = [&](int w, int h) -> MTL::Texture* {
        MTL::TextureDescriptor* desc = MTL::TextureDescriptor::alloc()->init();
        desc->setPixelFormat(MTL::PixelFormatDepth32Float);
        desc->setWidth(w);
        desc->setHeight(h);
        desc->setStorageMode(MTL::StorageModePrivate);
        desc->setUsage(MTL::TextureUsageRenderTarget);
        MTL::Texture* tex = device->newTexture(desc);
        desc->release();
        return tex;
    };

    MTL::Texture* depthTex = makeDepthTex(drawW, drawH);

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

    // Camera state
    float cameraX = 0.0f, cameraY = 0.0f;
    float zoom = 1.0f;
    bool dragging = false;
    int lastMouseX = 0, lastMouseY = 0;
    bool paused = false;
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
                    if (event.button.button == SDL_BUTTON_LEFT && !io.WantCaptureMouse) {
                        dragging = true;
                        lastMouseX = event.button.x;
                        lastMouseY = event.button.y;
                    }
                    break;

                case SDL_MOUSEBUTTONUP:
                    if (event.button.button == SDL_BUTTON_LEFT)
                        dragging = false;
                    break;

                case SDL_MOUSEMOTION:
                    if (dragging && !io.WantCaptureMouse) {
                        float dx = (float)(event.motion.x - lastMouseX);
                        float dy = (float)(event.motion.y - lastMouseY);
                        // Convert screen pixels to world units
                        float worldPerPixel = (WORLD_SIZE / zoom) / (float)drawW;
                        cameraX -= dx * worldPerPixel;
                        cameraY += dy * worldPerPixel; // Y flipped
                        lastMouseX = event.motion.x;
                        lastMouseY = event.motion.y;
                    }
                    break;

                case SDL_MOUSEWHEEL:
                    if (!io.WantCaptureMouse) {
                        float factor = (event.wheel.y > 0) ? 1.1f : 1.0f / 1.1f;
                        zoom *= factor;
                        zoom = fmaxf(0.1f, fminf(zoom, 50.0f));
                    }
                    break;

                case SDL_WINDOWEVENT:
                    if (event.window.event == SDL_WINDOWEVENT_SIZE_CHANGED) {
                        SDL_Metal_GetDrawableSize(window, &drawW, &drawH);
                        if (depthTex) depthTex->release();
                        depthTex = makeDepthTex(drawW, drawH);
                    }
                    break;
            }
        }

        // ─── Timing ─────────────────────────────────────────────────
        Uint64 now = SDL_GetPerformanceCounter();
        float dt = (float)(now - lastTime) / (float)freq;
        lastTime = now;
        dt = fminf(dt, 1.0f / 15.0f); // cap at ~15 FPS minimum

        // ─── Metal rendering ────────────────────────────────────────
        @autoreleasepool {
            CA::MetalDrawable* drawable = layer->nextDrawable();
            if (!drawable) continue;

            // ImGui new frame (needs drawable texture)
            MTL::RenderPassDescriptor* imguiRPDesc = MTL::RenderPassDescriptor::alloc()->init();
            imguiRPDesc->colorAttachments()->object(0)->setTexture(drawable->texture());
            imguiRPDesc->colorAttachments()->object(0)->setLoadAction(MTL::LoadActionLoad);
            imguiRPDesc->colorAttachments()->object(0)->setStoreAction(MTL::StoreActionStore);
            ImGui_ImplMetal_NewFrame((__bridge MTLRenderPassDescriptor*)imguiRPDesc);
            ImGui_ImplSDL2_NewFrame();
            ImGui::NewFrame();

            // Stats panel
        ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(280, 320), ImGuiCond_FirstUseEver);
        ImGui::Begin("Simulation");

        ImGui::Text("Entities: %u", sim.entityCount());
        ImGui::Text("Food: %u", sim.foodCount());
        ImGui::Text("Frame: %u", sim.params().frameNumber);
        ImGui::Text("FPS: %.1f", 1.0f / dt);
        ImGui::Separator();

        ImGui::Checkbox("Paused", &paused);
        if (ImGui::Button("Reset")) sim.reset();
        ImGui::Separator();

        ImGui::Text("Parameters");
        ImGui::SliderFloat("Energy/Food", &sim.params().energyPerFood, 0.1f, 2.0f);
        ImGui::SliderFloat("Energy Drain", &sim.params().energyDrain, 0.001f, 0.1f);
        ImGui::SliderFloat("Move Cost", &sim.params().moveEnergyCost, 0.0f, 0.05f);
        ImGui::SliderFloat("Repro Threshold", &sim.params().reproThreshold, 0.5f, 3.0f);
        ImGui::SliderFloat("Mutation Rate", &sim.params().mutationRate, 0.01f, 0.5f);
        ImGui::SliderFloat("Max Speed", &sim.params().maxSpeed, 0.5f, 10.0f);
        ImGui::Separator();

        ImGui::Text("Camera: (%.1f, %.1f) Zoom: %.2f", cameraX, cameraY, zoom);

        ImGui::End();
        ImGui::Render();

            MTL::CommandBuffer* cmdBuf = cmdQueue->commandBuffer();

            // Simulation step
            if (!paused) {
                sim.step(cmdQueue, dt);
            }

            // Build view-projection matrix (2D orthographic)
            float aspect = (float)drawW / (float)drawH;
            float halfW = (WORLD_SIZE * 0.5f) / zoom;
            float halfH = halfW / aspect;

            RenderUniforms uniforms = {};
            uniforms.viewProj = ortho2D(cameraX - halfW, cameraX + halfW,
                                        cameraY - halfH, cameraY + halfH);
            uniforms.worldSize = WORLD_SIZE;
            uniforms.time = sim.params().time;
            uniforms.zoom = zoom;
            uniforms.cameraPos = simd_make_float2(cameraX, cameraY);

            // Render simulation
            sim.render(cmdBuf, drawable->texture(), depthTex, uniforms);

            // ImGui render pass (reuse the descriptor from NewFrame)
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

    if (depthTex) depthTex->release();
    cmdQueue->release();
    device->release();

    SDL_Metal_DestroyView(metalView);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}
