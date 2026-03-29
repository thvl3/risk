// ═══ SPATIAL HASH ═════════════════════════════════════════════════════════════
// Builds spatial grid for O(1) neighbor lookups.

kernel void buildSpatialHash(
    device const float2*    positions   [[buffer(0)]],
    device uint32_t*        hashKeys    [[buffer(6)]],
    device uint32_t*        hashValues  [[buffer(7)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    float2 p = positions[tid];
    // NaN positions get sentinel hash key (sorted to end, excluded from neighbor lookups)
    if (isnan(p.x) || isnan(p.y)) {
        hashKeys[tid] = 0xFFFFFFFF;
        hashValues[tid] = tid;
        return;
    }
    hashKeys[tid] = hashPosition(p, params.cellSize, params.gridCells);
    hashValues[tid] = tid;
}

kernel void bitonicSortStep(
    device uint32_t*    keys         [[buffer(6)]],
    device uint32_t*    values       [[buffer(7)]],
    constant uint32_t&  blockSize    [[buffer(20)]],
    constant uint32_t&  subBlockSize [[buffer(21)]],
    constant uint32_t&  entityCount  [[buffer(22)]],
    uint tid [[thread_position_in_grid]])
{
    uint i = tid;
    uint j = subBlockSize;
    uint partner = i ^ j;

    if (partner <= i || partner >= entityCount) return;

    uint keyI = keys[i];
    uint keyP = keys[partner];

    bool ascending = ((i & blockSize) == 0);
    bool doSwap = ascending ? (keyI > keyP) : (keyI < keyP);
    if (doSwap) {
        keys[i]      = keyP;
        keys[partner] = keyI;
        uint valI = values[i];
        values[i]       = values[partner];
        values[partner] = valI;
    }
}

kernel void clearCellRanges(
    device uint32_t* cellStart [[buffer(8)]],
    device uint32_t* cellEnd   [[buffer(9)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= GRID_CELLS * GRID_CELLS) return;
    cellStart[tid] = 0xFFFFFFFF;
    cellEnd[tid]   = 0xFFFFFFFF;
}

kernel void findCellRanges(
    device const uint32_t*  sortedKeys  [[buffer(6)]],
    device uint32_t*        cellStart   [[buffer(8)]],
    device uint32_t*        cellEnd     [[buffer(9)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;

    uint key = sortedKeys[tid];

    if (tid == 0 || key != sortedKeys[tid - 1]) {
        cellStart[key] = tid;
    }
    if (tid == params.entityCount - 1 || key != sortedKeys[tid + 1]) {
        cellEnd[key] = tid + 1;
    }
}

// ═══ FOOD SPATIAL HASH ═══════════════════════════════════════════════════════

kernel void buildFoodHash(
    device const float2*    foodPos     [[buffer(12)]],
    device const uint32_t*  foodActive  [[buffer(13)]],
    device uint32_t*        hashKeys    [[buffer(27)]],
    device uint32_t*        hashValues  [[buffer(28)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.foodCount) return;
    // Inactive food: hash to max value (sorted to end)
    if (foodActive[tid] == 0) {
        hashKeys[tid] = 0xFFFFFFFF;
        hashValues[tid] = tid;
        return;
    }
    hashKeys[tid] = hashPosition(foodPos[tid], params.cellSize, params.gridCells);
    hashValues[tid] = tid;
}

kernel void clearFoodCells(
    device uint32_t* cellStart [[buffer(29)]],
    device uint32_t* cellEnd   [[buffer(30)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= GRID_CELLS * GRID_CELLS) return;
    cellStart[tid] = 0xFFFFFFFF;
    cellEnd[tid]   = 0xFFFFFFFF;
}

kernel void findFoodCellRanges(
    device const uint32_t*  sortedKeys  [[buffer(27)]],
    device uint32_t*        cellStart   [[buffer(29)]],
    device uint32_t*        cellEnd     [[buffer(30)]],
    constant SimParams&     params      [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.foodCount) return;

    uint key = sortedKeys[tid];
    if (key == 0xFFFFFFFF) return;  // inactive food

    if (tid == 0 || key != sortedKeys[tid - 1]) {
        cellStart[key] = tid;
    }
    if (tid == params.foodCount - 1 || key != sortedKeys[tid + 1]) {
        cellEnd[key] = tid + 1;
    }
}

kernel void bitonicSortFoodStep(
    device uint32_t*    keys         [[buffer(27)]],
    device uint32_t*    values       [[buffer(28)]],
    constant uint32_t&  blockSize    [[buffer(20)]],
    constant uint32_t&  subBlockSize [[buffer(21)]],
    constant uint32_t&  count        [[buffer(22)]],
    uint tid [[thread_position_in_grid]])
{
    uint i = tid;
    uint j = subBlockSize;
    uint partner = i ^ j;
    if (partner <= i || partner >= count) return;
    uint keyI = keys[i];
    uint keyP = keys[partner];
    bool ascending = ((i & blockSize) == 0);
    bool doSwap = ascending ? (keyI > keyP) : (keyI < keyP);
    if (doSwap) {
        keys[i] = keyP;
        keys[partner] = keyI;
        uint valI = values[i];
        values[i] = values[partner];
        values[partner] = valI;
    }
}

kernel void findNearestNeighbors(
    device const float2*    positions       [[buffer(0)]],
    device const float2*    velocities      [[buffer(1)]],
    device const uint8_t*   states          [[buffer(4)]],
    device const float*     energy          [[buffer(2)]],
    device const float2*    foodPos         [[buffer(12)]],
    device const uint32_t*  foodActive      [[buffer(13)]],
    device const uint32_t*  sortedKeys      [[buffer(6)]],
    device const uint32_t*  sortedVals      [[buffer(7)]],
    device const uint32_t*  cellStart       [[buffer(8)]],
    device const uint32_t*  cellEnd         [[buffer(9)]],
    device float2*          nearestFood     [[buffer(10)]],
    device float2*          nearestMate     [[buffer(11)]],
    device uint32_t*        nearestFoodIdx  [[buffer(23)]],
    device uint32_t*        nearestMateIdx  [[buffer(24)]],
    device const uint32_t*  foodSortedKeys  [[buffer(27)]],
    device const uint32_t*  foodSortedVals  [[buffer(28)]],
    device const uint32_t*  foodCellStart   [[buffer(29)]],
    device const uint32_t*  foodCellEnd     [[buffer(30)]],
    device float*           genomes         [[buffer(3)]],
    constant SimParams&     params          [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;

    float2 myPos = positions[tid];
    uint myBase = tid * GENOME_FLOATS;
    float myPredatorness = 1.0f / (1.0f + exp(-genomes[myBase + GENOME_IS_PREDATOR]));

    // Vision cone: heading from velocity, angle from genome
    float2 myVel = velocities[tid];
    float velMag = length(myVel);
    float2 heading = (velMag > 0.1f) ? (myVel / velMag) : float2(0.0f, 1.0f);
    // Vision angle gene: sigmoid maps to [0.5, 1.0] * pi (90-180 degrees half-angle)
    float visionCos = cos(mix(0.5f, 1.0f, 1.0f / (1.0f + exp(-genomes[myBase + GENOME_VISION_ANGLE]))) * M_PI_F);

    int2 myCell = int2(floor((myPos + WORLD_SIZE * 0.5f) / params.cellSize));
    myCell = clamp(myCell, int2(0), int2(int(params.gridCells) - 1));
    int gc = int(params.gridCells);

    // ─── Find nearest food pellet ────────────────────────────────────────────
    float bestFoodDist2 = 1e30f;
    uint  bestFoodIdx   = 0xFFFFFFFF;
    float2 bestFoodVec  = float2(0.0f);

    {
        for (int dy = -FOOD_VISION_RANGE; dy <= FOOD_VISION_RANGE; dy++) {
            for (int dx = -FOOD_VISION_RANGE; dx <= FOOD_VISION_RANGE; dx++) {
                int cx = myCell.x + dx;
                int cy = myCell.y + dy;
                if (cx < 0 || cx >= gc || cy < 0 || cy >= gc) continue;

                uint cellIdx = uint(cy) * params.gridCells + uint(cx);
                uint cStart = foodCellStart[cellIdx];
                if (cStart == 0xFFFFFFFF) continue;
                uint cEnd = foodCellEnd[cellIdx];

                for (uint s = cStart; s < cEnd; s++) {
                    uint foodIdx = foodSortedVals[s];
                    if (foodActive[foodIdx] == 0) continue;

                    float2 diff = foodPos[foodIdx] - myPos;
                    float d2 = dot(diff, diff);
                    // Vision cone filter — skip food outside forward arc
                    if (d2 > 1.0f) { // only filter at distance (can see food right under)
                        float2 toFood = diff / sqrt(d2);
                        if (dot(heading, toFood) < visionCos) continue;
                    }
                    if (d2 < bestFoodDist2) {
                        bestFoodDist2 = d2;
                        bestFoodIdx   = foodIdx;
                        bestFoodVec   = diff;
                    }
                }
            }
        }
    }

    nearestFood[tid]    = bestFoodVec;
    nearestFoodIdx[tid] = bestFoodIdx;

    // Write food distance to transient slot
    genomes[myBase + GENOME_FOOD_DIST] = (bestFoodDist2 < 1e29f) ? sqrt(bestFoodDist2) : 0.0f;

    // ─── Find nearest mate + nearest predator + density (entity spatial hash) ─
    float bestMateDist2 = 1e30f;
    uint  bestMateIdx   = 0xFFFFFFFF;
    float2 bestMateVec  = float2(0.0f);

    float bestPredDist2 = 1e30f;
    float2 bestPredVec  = float2(0.0f);

    uint neighborCount = 0;

    for (int dy = -3; dy <= 3; dy++) {
        for (int dx = -3; dx <= 3; dx++) {
            int cx = myCell.x + dx;
            int cy = myCell.y + dy;
            if (cx < 0 || cx >= gc || cy < 0 || cy >= gc) continue;

            uint cellIdx = uint(cy) * params.gridCells + uint(cx);
            uint cStart = cellStart[cellIdx];
            if (cStart == 0xFFFFFFFF) continue;
            uint cEnd = cellEnd[cellIdx];

            for (uint s = cStart; s < cEnd; s++) {
                uint otherIdx = sortedVals[s];
                if (otherIdx == tid) continue;

                uint8_t st = states[otherIdx];
                if (!(st & STATE_ALIVE)) continue;

                float otherPred = 1.0f / (1.0f + exp(-genomes[otherIdx * GENOME_FLOATS + GENOME_IS_PREDATOR]));

                float2 diff = positions[otherIdx] - myPos;
                float d2 = dot(diff, diff);

                // Vision cone filter — skip entities outside forward arc
                // (density counts all neighbors regardless of vision)
                bool inCone = true;
                if (d2 > 1.0f) {
                    float2 toOther = diff / sqrt(d2);
                    inCone = (dot(heading, toOther) >= visionCos);
                }

                neighborCount++; // density is omnidirectional

                // Track nearest entity more predatory than self (to flee from)
                // Predator detection is omnidirectional (survival instinct)
                if (otherPred > myPredatorness + 0.2f && d2 < bestPredDist2) {
                    bestPredDist2 = d2;
                    bestPredVec   = diff;
                }

                // Mate search — vision cone applies
                if (inCone && (st & STATE_WANTS_MATE) && energy[otherIdx] >= params.reproThreshold) {
                    if (d2 < bestMateDist2) {
                        bestMateDist2 = d2;
                        bestMateIdx   = otherIdx;
                        bestMateVec   = diff;
                    }
                }
            }
        }
    }

    nearestMate[tid]    = bestMateVec;
    nearestMateIdx[tid] = bestMateIdx;

    // Write transient values for NN
    genomes[myBase + GENOME_PRED_NX] = bestPredVec.x;
    genomes[myBase + GENOME_PRED_NY] = bestPredVec.y;
    genomes[myBase + GENOME_DENSITY] = clamp(float(neighborCount) / 20.0f, 0.0f, 1.0f);
}
