// ═══ RENDERING ═══════════════════════════════════════════════════════════════
// Instanced rendering for entities and food, background grid

kernel void buildDrawArgs(
    device const uint32_t*  entityCountBuf  [[buffer(16)]],
    device uint32_t*        args            [[buffer(18)]],
    constant SimParams&     params          [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    args[0] = 3;
    args[1] = params.entityCount;
    args[2] = 0;
    args[3] = 0;
}

// ─── Entity vertex/fragment ─────────────────────────────────────────────────

struct EntityVOut {
    float4 position [[position]];
    float3 color;
    float  alpha;
};

float3 genomeToColor(device const float* genome, uint genomeOffset, float e, float a) {
    // Hash 8 genome weights for better species color diversity
    float h = fract(genome[genomeOffset]     * 0.1531 +
                    genome[genomeOffset + 1]  * 0.3099 +
                    genome[genomeOffset + 2]  * 0.7137 +
                    genome[genomeOffset + 3]  * 0.4793 +
                    genome[genomeOffset + 4]  * 0.2171 +
                    genome[genomeOffset + 5]  * 0.6529 +
                    genome[genomeOffset + 6]  * 0.8863 +
                    genome[genomeOffset + 7]  * 0.3417);

    float s = 0.7, v = 0.9;
    float c = v * s;
    float x = c * (1.0 - abs(fmod(h * 6.0, 2.0) - 1.0));
    float m = v - c;
    float3 rgb;
    if      (h < 1.0/6.0) rgb = float3(c, x, 0);
    else if (h < 2.0/6.0) rgb = float3(x, c, 0);
    else if (h < 3.0/6.0) rgb = float3(0, c, x);
    else if (h < 4.0/6.0) rgb = float3(0, x, c);
    else if (h < 5.0/6.0) rgb = float3(x, 0, c);
    else                   rgb = float3(c, 0, x);
    rgb += m;

    // Energy brightness: high energy = brighter
    float brightness = clamp(e * 0.6 + 0.4, 0.3, 1.2);
    rgb *= brightness;

    // Low energy: fade to dark gray
    if (e < 0.3) {
        float fade = e / 0.3;
        rgb = mix(float3(0.2, 0.2, 0.25), rgb, fade);
    }

    // Youth brightness boost
    if (a < 0.05) {
        float youth = 1.0 - a / 0.05;
        rgb = mix(rgb, float3(1.0), youth * 0.3);
    }

    return rgb;
}

vertex EntityVOut entityVertex(
    uint vid                            [[vertex_id]],
    uint iid                            [[instance_id]],
    device const float2* positions      [[buffer(0)]],
    device const float2* velocities     [[buffer(1)]],
    device const float*  energy         [[buffer(2)]],
    device const float*  genomes        [[buffer(3)]],
    device const uint8_t* states        [[buffer(4)]],
    device const float*  age            [[buffer(5)]],
    constant RenderUniforms& u          [[buffer(19)]])
{
    float2 worldPos = positions[iid];
    float e = energy[iid];
    float2 vel = velocities[iid];
    uint8_t st = states[iid];
    float a = age[iid];

    // Size: base + energy scaling
    float size = 1.0 + clamp(e, 0.0, 3.0) * 0.5;

    // Size boost if just ate
    if (st & STATE_ATE) size *= 1.3;

    // Heading from velocity (point in movement direction)
    float heading = 0.0;
    if (length(vel) > 0.01) {
        heading = atan2(vel.y, vel.x);
    }

    // Triangle vertex rotated by heading
    float baseAngle = float(vid) * (2.0 * M_PI_F / 3.0) - M_PI_F / 2.0;
    float angle = baseAngle + heading;
    float2 offset = float2(cos(angle), sin(angle)) * size;
    float2 screenPos = worldPos + offset;

    EntityVOut out;
    out.position = u.viewProj * float4(screenPos, 0.0, 1.0);
    out.color = genomeToColor(genomes, iid * GENOME_FLOATS, e, a);

    // Alpha: energy-based with mate pulsing
    out.alpha = clamp(e * 2.0, 0.1, 1.0);
    if (st & STATE_WANTS_MATE) {
        out.alpha *= (0.8 + 0.2 * sin(u.time * 5.0));
    }

    // Reproduction flash
    if (st & STATE_REPRODUCED) {
        out.color = mix(out.color, float3(1.0, 1.0, 0.5), 0.4);
    }

    return out;
}

fragment float4 entityFragment(EntityVOut in [[stage_in]])
{
    return float4(in.color, in.alpha);
}

// ─── Food vertex/fragment ───────────────────────────────────────────────────

struct FoodVOut {
    float4 position [[position]];
    float  pointSize [[point_size]];
};

vertex FoodVOut foodVertex(
    uint vid                        [[vertex_id]],
    uint iid                        [[instance_id]],
    device const float2* foodPos    [[buffer(12)]],
    device const uint8_t* foodActive [[buffer(13)]],
    constant RenderUniforms& u      [[buffer(19)]])
{
    float2 worldPos = foodPos[iid];
    bool active = foodActive[iid] != 0;

    float size = active ? 0.4 : 0.0;
    float angle = float(vid) * (2.0 * M_PI_F / 3.0) - M_PI_F / 2.0;
    float2 offset = float2(cos(angle), sin(angle)) * size;
    float2 screenPos = worldPos + offset;

    FoodVOut out;
    out.position = u.viewProj * float4(screenPos, 0.0, 1.0);
    out.pointSize = 1.0;
    return out;
}

fragment float4 foodFragment(FoodVOut in [[stage_in]])
{
    return float4(0.3, 1.0, 0.4, 0.95);
}

// ─── Background ─────────────────────────────────────────────────────────────

struct BGVOut {
    float4 position [[position]];
    float2 uv;
};

vertex BGVOut backgroundVertex(uint vid [[vertex_id]])
{
    float2 uv = float2((vid << 1) & 2, vid & 2);
    BGVOut out;
    out.position = float4(uv * 2.0 - 1.0, 0.999, 1.0);
    out.uv = uv;
    return out;
}

fragment float4 backgroundFragment(BGVOut in [[stage_in]],
                                    constant RenderUniforms& u [[buffer(19)]])
{
    float3 bgColor = mix(float3(0.04, 0.04, 0.06), float3(0.06, 0.06, 0.10), in.uv.y);

    // Grid overlay: compute world-space position from UV
    float2 ndc = in.uv * 2.0 - 1.0;
    float halfW = (u.worldSize * 0.5) / u.zoom;
    float aspect = 1.6; // approximate, good enough for grid
    float2 worldPos = u.cameraPos + float2(ndc.x * halfW * aspect, ndc.y * halfW);

    // Grid lines at CELL_SIZE intervals
    float2 gridPos = fmod(abs(worldPos), CELL_SIZE);
    float lineW = 0.06 * (1.0 / u.zoom); // scale line width with zoom
    float gridX = smoothstep(lineW, 0.0, min(gridPos.x, CELL_SIZE - gridPos.x));
    float gridY = smoothstep(lineW, 0.0, min(gridPos.y, CELL_SIZE - gridPos.y));
    float grid = max(gridX, gridY);

    // Fade grid when zoomed out (only visible when zoomed in)
    float gridAlpha = clamp((u.zoom - 0.5) * 0.1, 0.0, 0.04);
    bgColor += grid * gridAlpha;

    return float4(bgColor, 1.0);
}
