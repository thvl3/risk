// ═══ PHYSICS & ENVIRONMENT ════════════════════════════════════════════════════
// Euler integration, boundary wrapping, energy depletion, food consumption, death

kernel void integratePhysics(
    device float2*          positions       [[buffer(0)]],
    device float2*          velocities      [[buffer(1)]],
    device float*           energy          [[buffer(2)]],
    device float*           age             [[buffer(5)]],
    device uint8_t*         states          [[buffer(4)]],
    device const float2*    foodPos         [[buffer(12)]],
    device atomic_uint*     foodActive      [[buffer(13)]],
    device const float2*    nearestFood     [[buffer(10)]],
    device const uint32_t*  nearestFoodIdx  [[buffer(23)]],
    device const uint32_t*  foodSortedVals  [[buffer(28)]],
    device const uint32_t*  foodCellStart   [[buffer(29)]],
    device const uint32_t*  foodCellEnd     [[buffer(30)]],
    device float*           genomes         [[buffer(3)]],
    device const uint32_t*  sortedVals      [[buffer(7)]],
    device const uint32_t*  cellStart       [[buffer(8)]],
    device const uint32_t*  cellEnd         [[buffer(9)]],
    constant SimParams&     params          [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    if (!(states[tid] & STATE_ALIVE)) return;

    // Clear transient bits first
    states[tid] &= ~(STATE_ATE | STATE_REPRODUCED);

    // Euler integration
    float2 pos = positions[tid];
    float2 vel = velocities[tid];

    // Kill NaN-infected entities immediately
    if (isnan(pos.x) || isnan(pos.y) || isnan(vel.x) || isnan(vel.y) || isnan(energy[tid])) {
        states[tid] &= ~STATE_ALIVE;
        energy[tid] = 0.0f;
        return;
    }

    pos += vel * params.dt;

    // Hard wall boundaries — clamp position, kill velocity into wall, penalize
    float halfWorld = params.worldSize * 0.5f;
    bool hitWall = false;
    if (pos.x >  halfWorld) { pos.x =  halfWorld; vel.x = 0.0f; hitWall = true; }
    if (pos.x < -halfWorld) { pos.x = -halfWorld; vel.x = 0.0f; hitWall = true; }
    if (pos.y >  halfWorld) { pos.y =  halfWorld; vel.y = 0.0f; hitWall = true; }
    if (pos.y < -halfWorld) { pos.y = -halfWorld; vel.y = 0.0f; hitWall = true; }
    velocities[tid] = vel;
    positions[tid] = pos;

    // Predator phenotype — smooth interpolation of drain cost
    float predSig = 1.0f / (1.0f + exp(-genomes[tid * GENOME_FLOATS + GENOME_IS_PREDATOR]));
    bool isPredator = (predSig > 0.5f);
    float drainMult = mix(1.0f, params.predatorDrainMult, saturate((predSig - 0.5f) * 2.0f));

    // Terrain slope cost — steeper terrain costs more energy to traverse
    float2 tGrad = terrainGradient(pos, params.terrainScale);
    float slopeLen = length(tGrad);
    // Terrain affinity gene reduces slope cost (positive = highland specialist)
    float terrainPref = genomes[tid * GENOME_FLOATS + GENOME_TERRAIN_PREF];
    float slopeMod = max(0.0f, 1.0f - tanh(terrainPref) * 0.5f); // [0.5, 1.0]
    float slopeCost = slopeLen * params.slopeCostMult * slopeMod * length(vel) * params.dt;

    // Disaster zone extra drain
    float disasterPenalty = 0.0f;
    if (params.disasterRadius > 0.0f) {
        float2 dCenter = float2(params.disasterX, params.disasterY);
        float dDist = length(pos - dCenter);
        if (dDist < params.disasterRadius) {
            disasterPenalty = params.energyDrain * 5.0f; // 5x extra drain in disaster zone
        }
    }

    // Energy drain
    float e = energy[tid];
    float wallPenalty = hitWall ? params.energyDrain * 3.0f : 0.0f;
    e -= params.energyDrain * drainMult * params.dt + length(vel) * params.moveEnergyCost * params.dt
         + wallPenalty * params.dt + slopeCost + disasterPenalty * params.dt;

    // Age increment
    age[tid] += params.dt / 120.0f;

    int2 myCell = int2(floor((pos + halfWorld) / params.cellSize));
    myCell = clamp(myCell, int2(0), int2(int(params.gridCells) - 1));

    // ─── Eat food pellets ────────────────────────────────────────────────
    {
        bool ate = false;
        for (int dy = -1; dy <= 1 && !ate; dy++) {
            for (int dx = -1; dx <= 1 && !ate; dx++) {
                int cx = myCell.x + dx;
                int cy = myCell.y + dy;
                if (cx < 0 || cx >= int(params.gridCells) ||
                    cy < 0 || cy >= int(params.gridCells)) continue;

                uint cellIdx = uint(cy) * params.gridCells + uint(cx);
                uint cStart = foodCellStart[cellIdx];
                if (cStart == 0xFFFFFFFF) continue;
                uint cEnd = foodCellEnd[cellIdx];

                for (uint s = cStart; s < cEnd && !ate; s++) {
                    uint foodIdx = foodSortedVals[s];
                    float2 fPos = foodPos[foodIdx];
                    float dist = length(pos - fPos);
                    if (dist < CELL_SIZE) {
                        uint oldVal = atomic_exchange_explicit(&foodActive[foodIdx], 0, memory_order_relaxed);
                        if (oldVal != 0) {
                            e += params.energyPerFood;
                            states[tid] |= STATE_ATE;
                            ate = true;
                        }
                    }
                }
            }
        }
    }

    // ─── Predation — predators eat nearby prey ───────────────────────────
    if (isPredator) {
        float bestDist2 = params.predatorEatRange * params.predatorEatRange;
        uint32_t victimIdx = 0xFFFFFFFF;
        float myPred = predSig;

        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int cx = myCell.x + dx;
                int cy = myCell.y + dy;
                if (cx < 0 || cx >= int(params.gridCells) ||
                    cy < 0 || cy >= int(params.gridCells)) continue;

                uint cellIdx = uint(cy) * params.gridCells + uint(cx);
                uint cStart = cellStart[cellIdx];
                if (cStart == 0xFFFFFFFF) continue;
                uint cEnd = cellEnd[cellIdx];

                for (uint s = cStart; s < cEnd; s++) {
                    uint other = sortedVals[s];
                    if (other == tid) continue;
                    if (!(states[other] & STATE_ALIVE)) continue;

                    // Only attack entities less predatory than self
                    float otherPred = 1.0f / (1.0f + exp(-genomes[other * GENOME_FLOATS + GENOME_IS_PREDATOR]));
                    if (otherPred >= myPred - 0.2f) continue;

                    float2 diff = positions[other] - pos;
                    float d2 = dot(diff, diff);
                    if (d2 < bestDist2) {
                        bestDist2 = d2;
                        victimIdx = other;
                    }
                }
            }
        }

        // Attempt to kill nearest prey (atomic to prevent double-kill)
        if (victimIdx != 0xFFFFFFFF) {
            uint8_t expected = states[victimIdx];
            if (expected & STATE_ALIVE) {
                // Mark victim dead by zeroing their energy
                float victimE = energy[victimIdx];
                if (victimE > 0.0f) {
                    energy[victimIdx] = 0.0f;
                    states[victimIdx] &= ~STATE_ALIVE;
                    e += params.predatorEnergyGain * min(victimE, 2.0f);
                    states[tid] |= STATE_ATE;
                    // Write killer TID to victim's transient slot for logging
                    genomes[victimIdx * GENOME_FLOATS + GENOME_KILLED_BY] = float(tid);
                }
            }
        }
    }

    // Energy cap
    e = min(e, 5.0f);
    energy[tid] = e;

    // Death check
    if (e <= 0.0f) {
        states[tid] &= ~STATE_ALIVE;
    }
}

kernel void spawnFood(
    device float2*          foodPos     [[buffer(12)]],
    device atomic_uint*     foodActive  [[buffer(13)]],
    device uint32_t*        rngState    [[buffer(22)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.maxFood) return;
    if (atomic_load_explicit(&foodActive[tid], memory_order_relaxed) != 0) return;

    uint32_t rng = rngState[tid];
    float roll = rand_uniform(rng);
    if (roll < params.foodSpawnRate * params.dt) {
        float halfWorld = params.worldSize * 0.5f;

        // 70% chance: spawn near existing food (clustered)
        // 30% chance: spawn at random location (new patch seeding)
        float2 pos;
        if (rand_uniform(rng) < 0.7f) {
            // Pick a random food index to cluster near
            uint neighborIdx = uint(rand_uniform(rng) * float(params.foodCount));
            neighborIdx = min(neighborIdx, params.foodCount - 1);
            if (atomic_load_explicit(&foodActive[neighborIdx], memory_order_relaxed) != 0) {
                // Spawn within 10-30 units of the neighbor food
                float angle = rand_uniform(rng) * 6.2832f;
                float dist = 10.0f + rand_uniform(rng) * 20.0f;
                pos = foodPos[neighborIdx] + float2(cos(angle) * dist, sin(angle) * dist);
            } else {
                // Fallback to random if neighbor is inactive
                pos = float2(rand_uniform(rng) * params.worldSize - halfWorld,
                             rand_uniform(rng) * params.worldSize - halfWorld);
            }
        } else {
            pos = float2(rand_uniform(rng) * params.worldSize - halfWorld,
                         rand_uniform(rng) * params.worldSize - halfWorld);
        }

        // Clamp to world bounds
        pos.x = clamp(pos.x, -halfWorld, halfWorld);
        pos.y = clamp(pos.y, -halfWorld, halfWorld);

        // Bias food spawning to valleys (terrain < 0.3)
        float th = terrainHeight(pos, params.terrainScale);
        if (th > 0.3f) {
            rngState[tid] = rng;
            return; // reject highland spawn
        }

        foodPos[tid] = pos;
        atomic_store_explicit(&foodActive[tid], 1, memory_order_relaxed);
    }
    rngState[tid] = rng;
}
