// ═══ 3D RENDERING ════════════════════════════════════════════════════════════
// Instanced 3D rendering for entities, food, ground plane with shadow mapping
// NO #include or using namespace metal — provided by common.metal concatenation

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

// ─── Genome to color ────────────────────────────────────────────────────────

float3 genomeToColor(device const float* genome, uint genomeOffset, float e, float a) {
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

    float brightness = clamp(e * 0.6 + 0.4, 0.3, 1.2);
    rgb *= brightness;

    if (e < 0.3) {
        float fade = e / 0.3;
        rgb = mix(float3(0.2, 0.2, 0.25), rgb, fade);
    }

    if (a < 0.05) {
        float youth = 1.0 - a / 0.05;
        rgb = mix(rgb, float3(1.0), youth * 0.3);
    }

    return rgb;
}

// ─── Shared structs and helpers ─────────────────────────────────────────────

struct Entity3DVOut {
    float4 position [[position]];
    float3 worldPos;
    float3 normal;
    float3 color;
    float  energy;
};

struct Food3DVOut {
    float4 position [[position]];
    float3 worldPos;
    float3 normal;
    float3 baseColor;
    float  iidHash;   // per-instance hash for berry color variation
};

struct Ground3DVOut {
    float4 position [[position]];
    float3 worldPos;
    float2 uv;
};

struct CliffVOut {
    float4 position [[position]];
    float3 worldPos;
    float3 normal [[flat]];  // flat shading for low-poly look
};

struct TreeVOut {
    float4 position [[position]];
    float3 worldPos;
    float3 normal [[flat]];
    float  localY;    // to distinguish trunk vs foliage in fragment
};

struct FullscreenVOut {
    float4 position [[position]];
    float2 uv;
};

// Shared shadow sampling helper
float sampleShadow(float3 worldPos, float4x4 lightVP, float shadowBias, depth2d<float> shadowMap) {
    float4 lightClip = lightVP * float4(worldPos, 1.0);
    float3 lightNDC = lightClip.xyz / lightClip.w;
    float2 shadowUV = lightNDC.xy * 0.5 + 0.5;
    shadowUV.y = 1.0 - shadowUV.y;
    float currentDepth = lightNDC.z - shadowBias;

    constexpr sampler shadowSamp(coord::normalized, filter::linear, address::clamp_to_edge, compare_func::less);
    float shadow = 0.0;
    float texelSize = 1.0 / 1024.0;
    for (int sy = -1; sy <= 1; sy++)
        for (int sx = -1; sx <= 1; sx++)
            shadow += shadowMap.sample_compare(shadowSamp, shadowUV + float2(sx, sy) * texelSize, currentDepth);
    return shadow / 9.0;
}

// River distance function (deterministic, shared between ground shader and CPU tree placement)
float riverDistance(float2 pos) {
    // River 1: gentle S-curve flowing along Z
    float river1X = 60.0 * sin(pos.y * 0.012 + 1.0) + 30.0 * sin(pos.y * 0.025 + 3.0);
    float d1 = abs(pos.x - river1X);

    // River 2: flows roughly perpendicular, along X
    float river2Z = -40.0 * sin(pos.x * 0.015 + 2.0) + 50.0 * cos(pos.x * 0.008);
    float d2 = abs(pos.y - river2Z);

    return min(d1, d2);
}

// ─── Entity (Slime) Vertex Shader ───────────────────────────────────────────

vertex Entity3DVOut entityVertex3D(
    uint vid                            [[vertex_id]],
    uint iid                            [[instance_id]],
    device const packed_float3* vertices [[buffer(25)]],
    device const uint16_t* indices      [[buffer(26)]],
    device const float2* positions      [[buffer(0)]],
    device const float2* velocities     [[buffer(1)]],
    device const float*  energy         [[buffer(2)]],
    device const float*  genomes        [[buffer(3)]],
    device const uint8_t* states        [[buffer(4)]],
    device const float*  age            [[buffer(5)]],
    constant RenderUniforms& u          [[buffer(19)]])
{
    uint vertIdx = indices[vid];
    float3 sphereVert = float3(vertices[vertIdx]);
    float3 normal = normalize(sphereVert);

    float e = energy[iid];
    float2 vel = velocities[iid];
    float2 simPos = positions[iid];
    uint8_t st = states[iid];
    float a = age[iid];

    // Size scales with energy
    float baseSize = 1.0 + clamp(e, 0.0, 3.0) * 0.5;
    if (st & STATE_ATE) baseSize *= 1.3;

    // SLIME DEFORMATION: squash Y, widen base
    float3 slimeVert = sphereVert;
    // Squash vertical (dome shape)
    slimeVert.y *= 0.55;
    // Widen base: vertices near bottom pushed outward
    float widening = 1.0 + 0.35 * smoothstep(0.2, -0.5, sphereVert.y);
    slimeVert.x *= widening;
    slimeVert.z *= widening;

    // Subtle bounce animation
    float bounce = sin(u.time * 3.0 + float(iid) * 0.7) * 0.04;
    slimeVert.y *= (1.0 + bounce);
    slimeVert.x *= (1.0 - bounce * 0.3);
    slimeVert.z *= (1.0 - bounce * 0.3);

    // Organic displacement
    float disp = fract(sin(dot(normal, float3(12.9898, 78.233, 45.164))) * 43758.5453) * 0.04;
    float3 deformedVert = slimeVert * (1.0 + disp);

    // Recompute normal from deformed shape
    float3 deformedNormal = normalize(float3(
        normal.x / widening,
        normal.y / 0.55,
        normal.z / widening
    ));

    // Rotate around Y by velocity heading
    float heading = atan2(vel.y, vel.x);
    float cosH = cos(heading);
    float sinH = sin(heading);
    float3 rotatedVert = float3(
        deformedVert.x * cosH + deformedVert.z * sinH,
        deformedVert.y,
        -deformedVert.x * sinH + deformedVert.z * cosH
    );
    float3 rotatedNormal = float3(
        deformedNormal.x * cosH + deformedNormal.z * sinH,
        deformedNormal.y,
        -deformedNormal.x * sinH + deformedNormal.z * cosH
    );

    float3 scaledVert = rotatedVert * baseSize;
    // Slime sits on ground: bottom of dome at Y=0
    float slimeHeight = baseSize * 0.55;
    float3 worldPos = float3(simPos.x, slimeHeight * 0.5, simPos.y) + scaledVert;

    // Color from genome
    float3 color = genomeToColor(genomes, iid * GENOME_FLOATS, e, a);
    if (st & STATE_REPRODUCED) {
        color = mix(color, float3(1.0, 1.0, 0.5), 0.4);
    }
    if (st & STATE_WANTS_MATE) {
        color *= (0.85 + 0.15 * sin(u.time * 5.0));
    }

    Entity3DVOut out;
    out.position = u.viewProj * float4(worldPos, 1.0);
    out.worldPos = worldPos;
    out.normal = normalize(rotatedNormal);
    out.color = color;
    out.energy = e;
    return out;
}

// ─── Entity (Slime) Fragment Shader ─────────────────────────────────────────

fragment float4 entityFragment3D(Entity3DVOut in [[stage_in]],
                                 constant RenderUniforms& u [[buffer(19)]],
                                 depth2d<float> shadowMap [[texture(0)]])
{
    float3 N = normalize(in.normal);
    float3 V = normalize(u.cameraPos - in.worldPos);
    float NdotV = max(dot(N, V), 0.0);

    float shadow = sampleShadow(in.worldPos, u.lightVP, u.shadowBias, shadowMap);

    // Three-point lighting (brighter for diorama)
    float3 keyDir  = normalize(float3(0.5, 1.0, 0.3));
    float3 keyColor = float3(1.0, 0.95, 0.9);
    float3 fillDir = normalize(float3(-0.4, 0.3, -0.5));
    float3 fillColor = float3(0.7, 0.8, 1.0);
    float3 ambient = float3(0.4, 0.38, 0.35);

    float keyDiff = max(dot(N, keyDir), 0.0);
    float fillDiff = max(dot(N, fillDir), 0.0);

    float3 diffuse = in.color * (keyDiff * shadow * keyColor * 0.65 + fillDiff * fillColor * 0.18 + ambient);

    // GGX specular — glossy slime (low roughness)
    float3 H = normalize(V + keyDir);
    float NdotH = max(dot(N, H), 0.0);
    float NdotL = max(dot(N, keyDir), 0.0);
    float roughness = 0.15;
    float a2 = roughness * roughness;
    a2 *= a2;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / (M_PI_F * denom * denom);
    float spec = D * NdotL * shadow;

    // Strong Fresnel for translucent jelly feel
    float fresnel = pow(1.0 - NdotV, 4.0) * 0.5 + 0.05;

    // Environment reflection (sky colors)
    float3 R = reflect(-V, N);
    float3 envColor = mix(float3(0.75, 0.85, 0.95), float3(0.3, 0.5, 0.9), smoothstep(-0.3, 1.0, R.y));

    // Subsurface scattering — slimes glow from within
    float sss = pow(1.0 - NdotV, 2.0) * 0.15;

    float3 color = diffuse
                 + float3(1.0, 0.98, 0.95) * spec * 0.45
                 + envColor * fresnel * 0.3
                 + in.color * sss;

    // Dot eyes: two dark spots on the "front" face
    float3 eyeL = normalize(float3(-0.25, 0.35, 0.85));
    float3 eyeR = normalize(float3( 0.25, 0.35, 0.85));
    float dotL = dot(N, eyeL);
    float dotR = dot(N, eyeR);
    float eyeMask = smoothstep(0.96, 0.98, dotL) + smoothstep(0.96, 0.98, dotR);
    color = mix(color, float3(0.05, 0.05, 0.08), eyeMask * 0.85);

    return float4(color, 1.0);
}

// ─── Entity Shadow Vertex (slime shape) ─────────────────────────────────────

vertex float4 entityShadowVertex(
    uint vid                            [[vertex_id]],
    uint iid                            [[instance_id]],
    device const packed_float3* vertices [[buffer(25)]],
    device const uint16_t* indices      [[buffer(26)]],
    device const float2* positions      [[buffer(0)]],
    device const float2* velocities     [[buffer(1)]],
    device const float*  energy         [[buffer(2)]],
    device const uint8_t* states        [[buffer(4)]],
    constant ShadowUniforms& u          [[buffer(19)]])
{
    uint vertIdx = indices[vid];
    float3 sphereVert = float3(vertices[vertIdx]);

    float e = energy[iid];
    float2 vel = velocities[iid];
    float2 simPos = positions[iid];
    uint8_t st = states[iid];

    float baseSize = 1.0 + clamp(e, 0.0, 3.0) * 0.5;
    if (st & STATE_ATE) baseSize *= 1.3;

    // Slime deformation (same as scene shader, minus bounce)
    float3 slimeVert = sphereVert;
    slimeVert.y *= 0.55;
    float widening = 1.0 + 0.35 * smoothstep(0.2, -0.5, sphereVert.y);
    slimeVert.x *= widening;
    slimeVert.z *= widening;

    float heading = atan2(vel.y, vel.x);
    float cosH = cos(heading);
    float sinH = sin(heading);
    float3 rotatedVert = float3(
        slimeVert.x * cosH + slimeVert.z * sinH,
        slimeVert.y,
        -slimeVert.x * sinH + slimeVert.z * cosH
    );
    float3 scaledVert = rotatedVert * baseSize;

    float slimeHeight = baseSize * 0.55;
    float3 worldPos = float3(simPos.x, slimeHeight * 0.5, simPos.y) + scaledVert;

    return u.lightVP * float4(worldPos, 1.0);
}

// ─── Food (Bush) Vertex Shader ──────────────────────────────────────────────

vertex Food3DVOut food3DVertex(
    uint vid                            [[vertex_id]],
    uint iid                            [[instance_id]],
    device const packed_float3* vertices [[buffer(25)]],
    device const uint16_t* indices      [[buffer(26)]],
    device const float2* foodPos        [[buffer(12)]],
    device const uint8_t* foodActive    [[buffer(13)]],
    constant RenderUniforms& u          [[buffer(19)]])
{
    uint vertIdx = indices[vid];
    float3 sphereVert = float3(vertices[vertIdx]);
    float3 normal = normalize(sphereVert);

    float2 fPos = foodPos[iid];
    bool active = foodActive[iid] != 0;
    float scale = active ? 0.7 : 0.0;

    // Bush deformation: squash Y, expand XZ, lumpy
    float3 bushVert = sphereVert;
    bushVert.y *= 0.55;  // flatten into hemisphere
    bushVert.x *= 1.3;   // wider
    bushVert.z *= 1.3;

    // Lumpy surface noise
    float lump = noise3D(normal * 3.0 + float3(float(iid) * 1.37, 0, 0)) * 0.15;
    bushVert *= (1.0 + lump);

    float3 scaledVert = bushVert * scale;
    float3 worldPos = float3(fPos.x, scale * 0.35, fPos.y) + scaledVert;

    // Recompute normal for bush shape
    float3 bushNormal = normalize(float3(normal.x / 1.3, normal.y / 0.55, normal.z / 1.3));

    Food3DVOut out;
    out.position = u.viewProj * float4(worldPos, 1.0);
    out.worldPos = worldPos;
    out.normal = bushNormal;
    out.baseColor = float3(0.2, 0.5, 0.15);  // dark green foliage
    out.iidHash = fract(float(iid) * 0.6180339887);  // golden ratio hash
    return out;
}

// ─── Food (Bush) Fragment Shader ────────────────────────────────────────────

fragment float4 food3DFragment(Food3DVOut in [[stage_in]],
                               constant RenderUniforms& u [[buffer(19)]],
                               depth2d<float> shadowMap [[texture(0)]])
{
    float3 N = normalize(in.normal);
    float shadow = sampleShadow(in.worldPos, u.lightVP, u.shadowBias, shadowMap);

    // Foliage color with noise variation
    float leafNoise = noise3D(in.worldPos * 2.5);
    float3 baseColor = mix(in.baseColor, float3(0.25, 0.55, 0.1), leafNoise * 0.4);

    // Berry dots: bright colored spots
    float berryNoise = noise3D(in.worldPos * 8.0 + float3(in.iidHash * 100.0, 0, 0));
    if (berryNoise > 0.72) {
        // Different berry colors per bush
        float berryHue = in.iidHash;
        float3 berryColor;
        if (berryHue < 0.33) berryColor = float3(0.9, 0.15, 0.1);      // red berries
        else if (berryHue < 0.66) berryColor = float3(0.95, 0.6, 0.1);  // orange berries
        else berryColor = float3(0.6, 0.1, 0.7);                         // purple berries
        baseColor = berryColor;
    }

    // Lighting
    float3 keyDir  = normalize(float3(0.5, 1.0, 0.3));
    float keyDiff = max(dot(N, keyDir), 0.0);
    float3 fillDir = normalize(float3(-0.4, 0.3, -0.5));
    float fillDiff = max(dot(N, fillDir), 0.0);
    float3 ambient = float3(0.4, 0.38, 0.35);

    float3 color = baseColor * (keyDiff * shadow * 0.65 + fillDiff * 0.18 + ambient);

    return float4(color, 1.0);
}

// ─── Food Shadow Vertex (bush shape) ────────────────────────────────────────

vertex float4 foodShadowVertex(
    uint vid                            [[vertex_id]],
    uint iid                            [[instance_id]],
    device const packed_float3* vertices [[buffer(25)]],
    device const uint16_t* indices      [[buffer(26)]],
    device const float2* foodPos        [[buffer(12)]],
    device const uint8_t* foodActive    [[buffer(13)]],
    constant ShadowUniforms& u          [[buffer(19)]])
{
    uint vertIdx = indices[vid];
    float3 sphereVert = float3(vertices[vertIdx]);

    float2 fPos = foodPos[iid];
    bool active = foodActive[iid] != 0;
    float scale = active ? 0.7 : 0.0;

    float3 bushVert = sphereVert;
    bushVert.y *= 0.55;
    bushVert.x *= 1.3;
    bushVert.z *= 1.3;

    float3 scaledVert = bushVert * scale;
    float3 worldPos = float3(fPos.x, scale * 0.35, fPos.y) + scaledVert;

    return u.lightVP * float4(worldPos, 1.0);
}

// ─── Ground Plane Vertex Shader ─────────────────────────────────────────────

vertex Ground3DVOut ground3DVertex(
    uint vid [[vertex_id]],
    constant RenderUniforms& u [[buffer(19)]])
{
    float hw = u.worldSize * 0.5;

    // Two triangles: 6 vertices for a quad
    float2 corners[6] = {
        float2(-hw, -hw), float2( hw, -hw), float2( hw,  hw),
        float2(-hw, -hw), float2( hw,  hw), float2(-hw,  hw)
    };
    float2 uvs[6] = {
        float2(0, 0), float2(1, 0), float2(1, 1),
        float2(0, 0), float2(1, 1), float2(0, 1)
    };

    float2 corner = corners[vid];
    float3 worldPos = float3(corner.x, 0.0, corner.y);

    Ground3DVOut out;
    out.position = u.viewProj * float4(worldPos, 1.0);
    out.worldPos = worldPos;
    out.uv = uvs[vid];
    return out;
}

// ─── Ground Plane Fragment Shader (grass with rivers) ───────────────────────

fragment float4 ground3DFragment(Ground3DVOut in [[stage_in]],
                                 constant RenderUniforms& u [[buffer(19)]],
                                 depth2d<float> shadowMap [[texture(0)]])
{
    float2 pos = in.worldPos.xz;

    // Base grass color with multi-layer noise
    float largeNoise = fbm2(pos * 0.02);
    float detailNoise = noise2D(pos * 0.5);
    float3 grassLight = float3(0.4, 0.72, 0.22);
    float3 grassDark  = float3(0.25, 0.55, 0.15);
    float3 grassYellow = float3(0.5, 0.65, 0.2);

    float3 baseColor = mix(grassDark, grassLight, largeNoise);
    baseColor = mix(baseColor, grassYellow, detailNoise * 0.15);

    // Grass blade streaks (high frequency directional noise)
    float bladeNoise = noise2D(pos * float2(3.0, 8.0) + largeNoise * 10.0);
    baseColor += (bladeNoise - 0.5) * 0.04;

    // Rivers
    float rDist = riverDistance(pos);
    float riverWidth = 5.0;
    float riverEdge = 7.0;

    if (rDist < riverEdge) {
        // Muddy bank
        float bankFade = smoothstep(riverWidth, riverEdge, rDist);
        float3 bankColor = float3(0.3, 0.4, 0.18);
        baseColor = mix(bankColor, baseColor, bankFade);

        if (rDist < riverWidth) {
            // Water
            float waterFade = smoothstep(0.0, riverWidth, rDist);
            float3 waterDeep = float3(0.15, 0.35, 0.65);
            float3 waterShallow = float3(0.25, 0.5, 0.7);
            float3 waterColor = mix(waterDeep, waterShallow, waterFade);

            // Animated ripples
            float ripple = noise2D(pos * 0.8 + float2(u.time * 0.3, u.time * 0.15));
            waterColor += ripple * 0.06;

            // Specular highlight on water
            float3 waterN = normalize(float3(ripple * 0.1 - 0.05, 1.0, ripple * 0.08 - 0.04));
            float3 keyDir = normalize(float3(0.5, 1.0, 0.3));
            float3 V = normalize(u.cameraPos - in.worldPos);
            float3 H = normalize(V + keyDir);
            float waterSpec = pow(max(dot(waterN, H), 0.0), 40.0) * 0.4;
            waterColor += waterSpec;

            baseColor = mix(waterColor, baseColor, smoothstep(riverWidth - 1.0, riverWidth, rDist));
        }
    }

    // Shadow
    float shadow = sampleShadow(in.worldPos, u.lightVP, u.shadowBias, shadowMap);

    // Ground lighting
    float3 N = float3(0, 1, 0);
    float3 keyDir = normalize(float3(0.5, 1.0, 0.3));
    float keyDiff = max(dot(N, keyDir), 0.0);
    float3 ambient = float3(0.4, 0.38, 0.35);

    float3 color = baseColor * (keyDiff * shadow * 0.6 + ambient);

    return float4(color, 1.0);
}

// ─── Cliff Wall Vertex Shader ───────────────────────────────────────────────

struct CliffVertexData {
    packed_float3 position;
    packed_float3 normal;
};

vertex CliffVOut cliffVertex(
    uint vid [[vertex_id]],
    device const CliffVertexData* verts [[buffer(25)]],
    device const uint16_t* indices [[buffer(26)]],
    constant RenderUniforms& u [[buffer(19)]])
{
    uint idx = indices[vid];
    float3 pos = float3(verts[idx].position);
    float3 normal = float3(verts[idx].normal);

    CliffVOut out;
    out.position = u.viewProj * float4(pos, 1.0);
    out.worldPos = pos;
    out.normal = normal;
    return out;
}

fragment float4 cliffFragment(CliffVOut in [[stage_in]],
                               constant RenderUniforms& u [[buffer(19)]],
                               depth2d<float> shadowMap [[texture(0)]])
{
    float3 N = normalize(in.normal);
    float shadow = sampleShadow(in.worldPos, u.lightVP, u.shadowBias, shadowMap);

    // Rocky brown base with noise
    float3 rockBase = float3(0.5, 0.4, 0.3);
    float rockNoise = noise3D(in.worldPos * 0.3);
    rockBase = mix(rockBase, float3(0.55, 0.45, 0.35), rockNoise);

    // Horizontal sedimentary bands
    float bands = sin(in.worldPos.y * 1.5) * 0.5 + 0.5;
    rockBase *= (0.85 + bands * 0.15);

    // Darker near the bottom
    float depthFade = smoothstep(-5.0, 2.0, in.worldPos.y);
    rockBase *= (0.6 + depthFade * 0.4);

    // Grass on top of cliff (where normal points up and Y is high)
    float grassMask = smoothstep(0.7, 0.9, N.y) * smoothstep(6.0, 10.0, in.worldPos.y);
    float3 grassColor = float3(0.35, 0.6, 0.2);
    rockBase = mix(rockBase, grassColor, grassMask);

    // Lighting
    float3 keyDir = normalize(float3(0.5, 1.0, 0.3));
    float keyDiff = max(dot(N, keyDir), 0.0);
    float3 fillDir = normalize(float3(-0.4, 0.3, -0.5));
    float fillDiff = max(dot(N, fillDir), 0.0);
    float3 ambient = float3(0.4, 0.38, 0.35);

    float3 color = rockBase * (keyDiff * shadow * 0.65 + fillDiff * 0.15 + ambient);

    return float4(color, 1.0);
}

vertex float4 cliffShadowVertex(
    uint vid [[vertex_id]],
    device const CliffVertexData* verts [[buffer(25)]],
    device const uint16_t* indices [[buffer(26)]],
    constant ShadowUniforms& u [[buffer(19)]])
{
    uint idx = indices[vid];
    float3 pos = float3(verts[idx].position);
    return u.lightVP * float4(pos, 1.0);
}

// ─── Tree Vertex Shader ─────────────────────────────────────────────────────

struct TreeVertexData {
    packed_float3 position;
    packed_float3 normal;
};

vertex TreeVOut treeVertex(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    device const TreeVertexData* verts [[buffer(25)]],
    device const uint16_t* indices [[buffer(26)]],
    device const float2* treePositions [[buffer(0)]],
    device const float* treeVariation [[buffer(1)]],
    constant RenderUniforms& u [[buffer(19)]])
{
    uint idx = indices[vid];
    float3 pos = float3(verts[idx].position);
    float3 normal = float3(verts[idx].normal);
    float localY = pos.y;  // before transformation

    // Per-tree variation
    float variation = treeVariation[iid];
    float scale = 0.8 + variation * 0.4;  // 0.8x to 1.2x size
    pos *= scale;

    // Map tree 2D position to world 3D
    float2 tPos = treePositions[iid];
    float3 worldPos = float3(tPos.x, 0.0, tPos.y) + pos;

    TreeVOut out;
    out.position = u.viewProj * float4(worldPos, 1.0);
    out.worldPos = worldPos;
    out.normal = normal;
    out.localY = localY * scale;
    return out;
}

fragment float4 treeFragment(TreeVOut in [[stage_in]],
                              constant RenderUniforms& u [[buffer(19)]],
                              depth2d<float> shadowMap [[texture(0)]])
{
    float3 N = normalize(in.normal);
    float shadow = sampleShadow(in.worldPos, u.lightVP, u.shadowBias, shadowMap);

    // Determine trunk vs foliage by local Y
    float trunkHeight = 5.0;
    bool isTrunk = in.localY < trunkHeight;

    float3 baseColor;
    if (isTrunk) {
        // Brown bark
        baseColor = float3(0.4, 0.28, 0.12);
        float barkNoise = noise3D(in.worldPos * float3(2.0, 5.0, 2.0));
        baseColor += (barkNoise - 0.5) * 0.06;
    } else {
        // Green foliage with variation
        float foliageNoise = noise3D(in.worldPos * 1.5);
        float3 greenDark = float3(0.2, 0.45, 0.12);
        float3 greenLight = float3(0.35, 0.6, 0.18);
        baseColor = mix(greenDark, greenLight, foliageNoise);
    }

    // Lighting
    float3 keyDir = normalize(float3(0.5, 1.0, 0.3));
    float keyDiff = max(dot(N, keyDir), 0.0);
    float3 fillDir = normalize(float3(-0.4, 0.3, -0.5));
    float fillDiff = max(dot(N, fillDir), 0.0);
    float3 ambient = float3(0.4, 0.38, 0.35);

    float3 color = baseColor * (keyDiff * shadow * 0.65 + fillDiff * 0.18 + ambient);

    return float4(color, 1.0);
}

vertex float4 treeShadowVertex(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    device const TreeVertexData* verts [[buffer(25)]],
    device const uint16_t* indices [[buffer(26)]],
    device const float2* treePositions [[buffer(0)]],
    device const float* treeVariation [[buffer(1)]],
    constant ShadowUniforms& u [[buffer(19)]])
{
    uint idx = indices[vid];
    float3 pos = float3(verts[idx].position);
    float variation = treeVariation[iid];
    float scale = 0.8 + variation * 0.4;
    pos *= scale;
    float2 tPos = treePositions[iid];
    float3 worldPos = float3(tPos.x, 0.0, tPos.y) + pos;
    return u.lightVP * float4(worldPos, 1.0);
}

// ─── Fullscreen Copy (HDR -> Drawable with gamma) ───────────────────────────

vertex FullscreenVOut fullscreenVertex(uint vid [[vertex_id]])
{
    float2 uv = float2((vid << 1) & 2, vid & 2);
    FullscreenVOut out;
    out.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    out.uv = float2(uv.x, 1.0 - uv.y);
    return out;
}

// ─── SSAO ──────────────────────────────────────────────────────────────────

float linearizeDepth(float d, float nearZ, float farZ) {
    return nearZ * farZ / (farZ - d * (farZ - nearZ));
}

float3 viewPosFromUV(float2 uv, float rawDepth, float nearZ, float farZ, float projSX, float projSY) {
    float linZ = -linearizeDepth(rawDepth, nearZ, farZ);
    float2 ndc = uv * 2.0 - 1.0;
    ndc.y = -ndc.y;
    return float3(ndc.x / projSX * linZ, ndc.y / projSY * linZ, linZ);
}

fragment float ssaoFragment(FullscreenVOut in [[stage_in]],
                            depth2d<float> depthTex [[texture(0)]],
                            constant SSAOParams& params [[buffer(0)]],
                            constant float3* samples [[buffer(1)]])
{
    constexpr sampler samp(filter::nearest, address::clamp_to_edge);

    float depth = depthTex.sample(samp, in.uv);
    if (depth >= 1.0) return 1.0;

    float3 fragPos = viewPosFromUV(in.uv, depth, params.nearZ, params.farZ, params.projScaleX, params.projScaleY);

    // Reconstruct normal from depth cross-derivatives
    float3 posR = viewPosFromUV(in.uv + float2(params.texelSize.x, 0), depthTex.sample(samp, in.uv + float2(params.texelSize.x, 0)), params.nearZ, params.farZ, params.projScaleX, params.projScaleY);
    float3 posL = viewPosFromUV(in.uv - float2(params.texelSize.x, 0), depthTex.sample(samp, in.uv - float2(params.texelSize.x, 0)), params.nearZ, params.farZ, params.projScaleX, params.projScaleY);
    float3 posT = viewPosFromUV(in.uv + float2(0, params.texelSize.y), depthTex.sample(samp, in.uv + float2(0, params.texelSize.y)), params.nearZ, params.farZ, params.projScaleX, params.projScaleY);
    float3 posB = viewPosFromUV(in.uv - float2(0, params.texelSize.y), depthTex.sample(samp, in.uv - float2(0, params.texelSize.y)), params.nearZ, params.farZ, params.projScaleX, params.projScaleY);

    float3 normal = normalize(cross(posR - posL, posT - posB));

    // Random rotation from screen position
    float2 noiseVec = fract(sin(in.uv.xyxy * float4(1233.7, 2847.3, 937.1, 1531.9)) * float4(43758.5, 24634.6, 31578.2, 52437.8)).xy * 2.0 - 1.0;

    // Build TBN
    float3 tangent = normalize(noiseVec.x * cross(normal, float3(0, 0, 1)) + noiseVec.y * cross(normal, float3(1, 0, 0)));
    float3 bitangent = cross(normal, tangent);
    float3x3 TBN = float3x3(tangent, bitangent, normal);

    float occlusion = 0.0;
    int ks = min(params.kernelSize, 16);
    for (int i = 0; i < ks; i++) {
        float3 samplePos = fragPos + (TBN * samples[i]) * params.radius;

        float2 sampleUV = float2(samplePos.x * params.projScaleX / samplePos.z,
                                  samplePos.y * params.projScaleY / samplePos.z);
        sampleUV = sampleUV * 0.5 + 0.5;
        sampleUV.y = 1.0 - sampleUV.y;

        float sampleDepth = depthTex.sample(samp, sampleUV);
        float sampleLinZ = -linearizeDepth(sampleDepth, params.nearZ, params.farZ);

        float rangeCheck = smoothstep(0.0, 1.0, params.radius / (abs(fragPos.z - sampleLinZ) + 0.001));
        occlusion += (sampleLinZ >= samplePos.z + params.bias ? 1.0 : 0.0) * rangeCheck;
    }

    float ao = 1.0 - (occlusion / float(ks)) * params.intensity;
    return clamp(ao, 0.0, 1.0);
}

// ─── SSAO Blur (bilateral, depth-edge aware) ──────────────────────────────

struct SSAOBlurParams {
    float2 texelSize;
};

fragment float ssaoBlurFragment(FullscreenVOut in [[stage_in]],
                                texture2d<float> ssaoTex [[texture(0)]],
                                depth2d<float> depthTex [[texture(1)]],
                                constant SSAOBlurParams& params [[buffer(0)]])
{
    constexpr sampler samp(filter::nearest, address::clamp_to_edge);

    float centerDepth = depthTex.sample(samp, in.uv);
    float result = 0.0;
    float total = 0.0;

    for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
            float2 offset = float2(x, y) * params.texelSize;
            float d = depthTex.sample(samp, in.uv + offset);
            float ao = ssaoTex.sample(samp, in.uv + offset).r;
            float w = exp(-float(x*x + y*y) / 8.0) * (abs(d - centerDepth) < 0.002 ? 1.0 : 0.1);
            result += ao * w;
            total += w;
        }
    }
    return result / total;
}

// ─── Bloom Extract ─────────────────────────────────────────────────────────

fragment float4 bloomExtract(FullscreenVOut in [[stage_in]],
                             texture2d<float> hdrTex [[texture(0)]])
{
    constexpr sampler samp(filter::linear, address::clamp_to_edge);
    float3 color = hdrTex.sample(samp, in.uv).rgb;
    float brightness = dot(color, float3(0.2126, 0.7152, 0.0722));
    float contribution = smoothstep(0.8, 1.5, brightness);
    return float4(color * contribution, 1.0);
}

// ─── Bloom Blur (separable Gaussian) ───────────────────────────────────────

struct BlurParams {
    float2 direction;
};

fragment float4 bloomBlur(FullscreenVOut in [[stage_in]],
                          texture2d<float> tex [[texture(0)]],
                          constant BlurParams& params [[buffer(0)]])
{
    constexpr sampler samp(filter::linear, address::clamp_to_edge);

    const float weights[5] = { 0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216 };

    float3 result = tex.sample(samp, in.uv).rgb * weights[0];
    for (int i = 1; i < 5; i++) {
        float2 offset = params.direction * float(i);
        result += tex.sample(samp, in.uv + offset).rgb * weights[i];
        result += tex.sample(samp, in.uv - offset).rgb * weights[i];
    }
    return float4(result, 1.0);
}

// ─── Composite (final pass with sky) ──────────────────────────────────────

fragment float4 compositeFragment(FullscreenVOut in [[stage_in]],
                                  texture2d<float> hdrTex   [[texture(0)]],
                                  texture2d<float> bloomTex  [[texture(1)]],
                                  texture2d<float> ssaoTex   [[texture(2)]],
                                  depth2d<float> depthTex    [[texture(3)]],
                                  constant CompositeParams& params [[buffer(0)]],
                                  constant RenderUniforms& sceneU [[buffer(1)]])
{
    constexpr sampler samp(filter::linear, address::clamp_to_edge);
    constexpr sampler depthSamp(filter::nearest, address::clamp_to_edge);
    float2 uv = in.uv;

    float depth = depthTex.sample(depthSamp, uv);

    float3 color;

    if (depth >= 0.9999) {
        // SKY: gradient + procedural clouds
        float skyY = uv.y;  // 0 = bottom, 1 = top
        // Vertical gradient
        float3 horizon = float3(0.75, 0.85, 0.95);
        float3 zenith  = float3(0.3, 0.5, 0.9);
        color = mix(horizon, zenith, pow(skyY, 0.8));

        // Procedural clouds
        float2 cloudUV = (uv - 0.5) * 800.0 + float2(sceneU.time * 2.0, 0.0);
        float cloudNoise = fbm2(cloudUV * 0.003);
        float cloudMask = smoothstep(0.45, 0.55, cloudNoise);
        float3 cloudColor = float3(0.95, 0.95, 0.97);
        color = mix(color, cloudColor, cloudMask * 0.7 * smoothstep(0.3, 0.6, skyY));
    } else {
        // Scene: chromatic aberration
        float2 caDir = (uv - 0.5) * params.chromaticAberration;
        color.r = hdrTex.sample(samp, uv + caDir).r;
        color.g = hdrTex.sample(samp, uv).g;
        color.b = hdrTex.sample(samp, uv - caDir).b;

        // SSAO
        if (params.ssaoEnabled > 0.5) {
            float ao = ssaoTex.sample(samp, uv).r;
            color *= ao;
        }

        // Add bloom
        float3 bloom = bloomTex.sample(samp, uv).rgb;
        color += bloom * params.bloomStrength;
    }

    // Gamma
    color = pow(clamp(color, 0.0, 1.0), float3(1.0 / 2.2));

    // Vignette
    float2 q = uv - 0.5;
    float vignette = 1.0 - dot(q, q) * params.vignetteStrength;
    color *= clamp(vignette, 0.0, 1.0);

    return float4(color, 1.0);
}
