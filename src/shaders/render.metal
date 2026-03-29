// ═══ RENDERING ═══════════════════════════════════════════════════════════════
// Instanced rendering for entities and food, background grid

// ─── Build indirect draw arguments ──────────────────────────────────────────

kernel void buildDrawArgs(
    device const uint32_t*  entityCountBuf  [[buffer(16)]],
    device uint32_t*        args            [[buffer(18)]],
    constant SimParams&     params          [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    args[0] = 3;                    // vertices per instance (triangle)
    args[1] = params.entityCount;   // instance count
    args[2] = 0;                    // base vertex
    args[3] = 0;                    // base instance
}

// ─── Entity vertex/fragment ─────────────────────────────────────────────────

struct EntityVOut {
    float4 position [[position]];
    float3 color;
    float  alpha;
};

float3 genomeToColor(device const float* genome, uint genomeOffset) {
    // Hash first few weights into HSV hue for species coloring
    float h = fract(genome[genomeOffset] * 0.1531 +
                    genome[genomeOffset + 1] * 0.3099 +
                    genome[genomeOffset + 2] * 0.7137);
    // HSV to RGB (saturation=0.7, value=0.9)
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
    return rgb + m;
}

vertex EntityVOut entityVertex(
    uint vid                        [[vertex_id]],
    uint iid                        [[instance_id]],
    device const float2* positions  [[buffer(0)]],
    device const float*  energy     [[buffer(2)]],
    device const float*  genomes    [[buffer(3)]],
    device const float*  age        [[buffer(5)]],
    constant RenderUniforms& u      [[buffer(19)]])
{
    float2 worldPos = positions[iid];
    float e = energy[iid];

    // Triangle vertices (equilateral, size proportional to energy)
    float size = 1.0 + clamp(e, 0.0, 3.0) * 0.5;
    float angle = float(vid) * (2.0 * M_PI_F / 3.0) - M_PI_F / 2.0;
    float2 offset = float2(cos(angle), sin(angle)) * size;

    float2 screenPos = worldPos + offset;

    EntityVOut out;
    out.position = u.viewProj * float4(screenPos, 0.0, 1.0);
    out.color = genomeToColor(genomes, iid * GENOME_FLOATS);
    out.alpha = clamp(e * 2.0, 0.1, 1.0);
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

    // Triangle vertices for food (smaller)
    float size = active ? 0.6 : 0.0;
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
    return float4(0.2, 0.85, 0.3, 0.9);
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
    // Dark background with subtle gradient
    float3 color = mix(float3(0.04, 0.04, 0.06), float3(0.06, 0.06, 0.10), in.uv.y);
    return float4(color, 1.0);
}
