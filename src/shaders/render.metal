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

// ─── 3D Vertex/Fragment Structs ─────────────────────────────────────────────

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
    float3 color;
};

struct Ground3DVOut {
    float4 position [[position]];
    float3 worldPos;
    float2 uv;
};

struct FullscreenVOut {
    float4 position [[position]];
    float2 uv;
};

// ─── Entity 3D Vertex Shader ───────────────────────────────────────────────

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

    // Scale by energy
    float baseSize = 1.0 + clamp(e, 0.0, 3.0) * 0.5;
    if (st & STATE_ATE) baseSize *= 1.3;

    // Subtle organic displacement
    float disp = fract(sin(dot(normal, float3(12.9898, 78.233, 45.164))) * 43758.5453) * 0.05;
    float radius = baseSize * (1.0 + disp);

    // Rotate around Y by velocity heading
    float heading = atan2(vel.y, vel.x);
    float cosH = cos(heading);
    float sinH = sin(heading);
    float3 rotatedVert = float3(
        sphereVert.x * cosH + sphereVert.z * sinH,
        sphereVert.y,
        -sphereVert.x * sinH + sphereVert.z * cosH
    );
    float3 scaledVert = rotatedVert * radius;

    // Map sim (x,y) → world (x, height, y)
    float3 worldPos = float3(simPos.x, baseSize * 0.5, simPos.y) + scaledVert;

    // Rotate normal too
    float3 rotatedNormal = float3(
        normal.x * cosH + normal.z * sinH,
        normal.y,
        -normal.x * sinH + normal.z * cosH
    );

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

// ─── Entity 3D Fragment Shader (PBR) ───────────────────────────────────────

fragment float4 entityFragment3D(Entity3DVOut in [[stage_in]],
                                 constant RenderUniforms& u [[buffer(19)]],
                                 depth2d<float> shadowMap [[texture(0)]])
{
    float3 N = normalize(in.normal);
    float3 V = normalize(u.cameraPos - in.worldPos);
    float NdotV = max(dot(N, V), 0.0);

    // Shadow mapping
    float4 lightClip = u.lightVP * float4(in.worldPos, 1.0);
    float3 lightNDC = lightClip.xyz / lightClip.w;
    float2 shadowUV = lightNDC.xy * 0.5 + 0.5;
    shadowUV.y = 1.0 - shadowUV.y;
    float currentDepth = lightNDC.z - u.shadowBias;

    constexpr sampler shadowSamp(coord::normalized, filter::linear, address::clamp_to_edge, compare_func::less);
    float shadow = 0.0;
    float texelSize = 1.0 / 1024.0;
    for (int sy = -1; sy <= 1; sy++)
        for (int sx = -1; sx <= 1; sx++)
            shadow += shadowMap.sample_compare(shadowSamp, shadowUV + float2(sx, sy) * texelSize, currentDepth);
    shadow /= 9.0;

    // Three-point lighting
    float3 keyDir  = normalize(float3(0.5, 1.0, 0.3));
    float3 keyColor = float3(1.0, 0.95, 0.9);
    float3 fillDir = normalize(float3(-0.4, 0.3, -0.5));
    float3 fillColor = float3(0.7, 0.8, 1.0);
    float3 ambient = float3(0.3, 0.28, 0.25);

    float keyDiff = max(dot(N, keyDir), 0.0);
    float fillDiff = max(dot(N, fillDir), 0.0);

    float3 diffuse = in.color * (keyDiff * shadow * keyColor * 0.65 + fillDiff * fillColor * 0.12 + ambient);

    // GGX specular
    float3 H = normalize(V + keyDir);
    float NdotH = max(dot(N, H), 0.0);
    float NdotL = max(dot(N, keyDir), 0.0);
    float roughness = 0.3;
    float a2 = roughness * roughness;
    a2 *= a2;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / (M_PI_F * denom * denom);
    float spec = D * NdotL * shadow;

    // Fresnel (Schlick)
    float fresnel = pow(1.0 - NdotV, 5.0) * 0.4 + 0.04;

    // Environment reflection
    float3 R = reflect(-V, N);
    float3 envColor = mix(float3(0.85, 0.88, 0.95),
                          float3(0.60, 0.75, 0.98),
                          smoothstep(-0.3, 1.0, R.y));

    // SSS approximation
    float sss = pow(1.0 - NdotV, 3.0) * 0.08;

    float3 color = diffuse
                 + float3(1.0, 0.98, 0.95) * spec * 0.35
                 + envColor * fresnel * 0.25
                 + in.color * sss;

    return float4(color, 1.0);
}

// ─── Entity Shadow Vertex Shader ───────────────────────────────────────────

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

    float heading = atan2(vel.y, vel.x);
    float cosH = cos(heading);
    float sinH = sin(heading);
    float3 rotatedVert = float3(
        sphereVert.x * cosH + sphereVert.z * sinH,
        sphereVert.y,
        -sphereVert.x * sinH + sphereVert.z * cosH
    );
    float3 scaledVert = rotatedVert * baseSize;

    float3 worldPos = float3(simPos.x, baseSize * 0.5, simPos.y) + scaledVert;

    return u.lightVP * float4(worldPos, 1.0);
}

// ─── Food 3D Vertex Shader ─────────────────────────────────────────────────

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
    float scale = active ? 0.4 : 0.0;

    float3 scaledVert = sphereVert * scale;
    float3 worldPos = float3(fPos.x, 0.25, fPos.y) + scaledVert;

    Food3DVOut out;
    out.position = u.viewProj * float4(worldPos, 1.0);
    out.worldPos = worldPos;
    out.normal = normal;
    out.color = float3(0.3, 1.0, 0.4);
    return out;
}

// ─── Food 3D Fragment Shader ───────────────────────────────────────────────

fragment float4 food3DFragment(Food3DVOut in [[stage_in]],
                               constant RenderUniforms& u [[buffer(19)]],
                               depth2d<float> shadowMap [[texture(0)]])
{
    float3 N = normalize(in.normal);
    float3 V = normalize(u.cameraPos - in.worldPos);

    // Shadow
    float4 lightClip = u.lightVP * float4(in.worldPos, 1.0);
    float3 lightNDC = lightClip.xyz / lightClip.w;
    float2 shadowUV = lightNDC.xy * 0.5 + 0.5;
    shadowUV.y = 1.0 - shadowUV.y;
    float currentDepth = lightNDC.z - u.shadowBias;

    constexpr sampler shadowSamp(coord::normalized, filter::linear, address::clamp_to_edge, compare_func::less);
    float shadow = 0.0;
    float texelSize = 1.0 / 1024.0;
    for (int sy = -1; sy <= 1; sy++)
        for (int sx = -1; sx <= 1; sx++)
            shadow += shadowMap.sample_compare(shadowSamp, shadowUV + float2(sx, sy) * texelSize, currentDepth);
    shadow /= 9.0;

    // Lighting
    float3 keyDir  = normalize(float3(0.5, 1.0, 0.3));
    float keyDiff = max(dot(N, keyDir), 0.0);
    float3 fillDir = normalize(float3(-0.4, 0.3, -0.5));
    float fillDiff = max(dot(N, fillDir), 0.0);
    float3 ambient = float3(0.3, 0.28, 0.25);

    float3 diffuse = in.color * (keyDiff * shadow * 0.65 + fillDiff * 0.12 + ambient);

    // Emissive glow for food
    float3 emissive = in.color * 0.15;

    return float4(diffuse + emissive, 1.0);
}

// ─── Food Shadow Vertex Shader ─────────────────────────────────────────────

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
    float scale = active ? 0.4 : 0.0;

    float3 scaledVert = sphereVert * scale;
    float3 worldPos = float3(fPos.x, 0.25, fPos.y) + scaledVert;

    return u.lightVP * float4(worldPos, 1.0);
}

// ─── Ground Plane Vertex Shader ────────────────────────────────────────────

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

// ─── Ground Plane Fragment Shader ──────────────────────────────────────────

fragment float4 ground3DFragment(Ground3DVOut in [[stage_in]],
                                 constant RenderUniforms& u [[buffer(19)]],
                                 depth2d<float> shadowMap [[texture(0)]])
{
    // Base earthy color
    float3 baseColor = float3(0.35, 0.45, 0.3);

    // Noise variation
    float noise = fract(sin(dot(floor(in.worldPos.xz * 0.5), float2(12.9898, 78.233))) * 43758.5453);
    baseColor += (noise - 0.5) * 0.06;

    // Grid lines at CELL_SIZE intervals
    float2 gridPos = fmod(abs(in.worldPos.xz + u.worldSize * 0.5), CELL_SIZE);
    float lineW = 0.04;
    float gridX = smoothstep(lineW, 0.0, min(gridPos.x, CELL_SIZE - gridPos.x));
    float gridY = smoothstep(lineW, 0.0, min(gridPos.y, CELL_SIZE - gridPos.y));
    float grid = max(gridX, gridY);
    baseColor += grid * 0.03;

    // Shadow
    float4 lightClip = u.lightVP * float4(in.worldPos, 1.0);
    float3 lightNDC = lightClip.xyz / lightClip.w;
    float2 shadowUV = lightNDC.xy * 0.5 + 0.5;
    shadowUV.y = 1.0 - shadowUV.y;
    float currentDepth = lightNDC.z - u.shadowBias;

    constexpr sampler shadowSamp(coord::normalized, filter::linear, address::clamp_to_edge, compare_func::less);
    float shadow = 0.0;
    float texelSize = 1.0 / 1024.0;
    for (int sy = -1; sy <= 1; sy++)
        for (int sx = -1; sx <= 1; sx++)
            shadow += shadowMap.sample_compare(shadowSamp, shadowUV + float2(sx, sy) * texelSize, currentDepth);
    shadow /= 9.0;

    // Simple ground lighting
    float3 N = float3(0, 1, 0);
    float3 keyDir = normalize(float3(0.5, 1.0, 0.3));
    float keyDiff = max(dot(N, keyDir), 0.0);
    float3 ambient = float3(0.3, 0.28, 0.25);

    float3 color = baseColor * (keyDiff * shadow * 0.6 + ambient);

    return float4(color, 1.0);
}

// ─── Fullscreen Copy (HDR → Drawable with gamma) ───────────────────────────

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

// ─── Composite (final pass) ────────────────────────────────────────────────

fragment float4 compositeFragment(FullscreenVOut in [[stage_in]],
                                  texture2d<float> hdrTex   [[texture(0)]],
                                  texture2d<float> bloomTex  [[texture(1)]],
                                  texture2d<float> ssaoTex   [[texture(2)]],
                                  constant CompositeParams& params [[buffer(0)]])
{
    constexpr sampler samp(filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;

    // Chromatic aberration
    float2 caDir = (uv - 0.5) * params.chromaticAberration;
    float3 color;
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

    // Gamma
    color = pow(clamp(color, 0.0, 1.0), float3(1.0 / 2.2));

    // Vignette
    float2 q = uv - 0.5;
    float vignette = 1.0 - dot(q, q) * params.vignetteStrength;
    color *= clamp(vignette, 0.0, 1.0);

    return float4(color, 1.0);
}
