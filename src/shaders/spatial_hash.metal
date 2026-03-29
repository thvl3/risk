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
    hashKeys[tid] = hashPosition(positions[tid], params.cellSize, params.gridCells);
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
    device const uint8_t*   foodActive  [[buffer(13)]],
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
    device const uint8_t*   states          [[buffer(4)]],
    device const float*     energy          [[buffer(2)]],
    device const float2*    foodPos         [[buffer(12)]],
    device const uint8_t*   foodActive      [[buffer(13)]],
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
    constant SimParams&     params          [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;

    float2 myPos = positions[tid];

    // Find nearest food (spatial hash - 5x5 neighborhood)
    float bestFoodDist2 = 1e30f;
    uint  bestFoodIdx   = 0xFFFFFFFF;
    float2 bestFoodVec  = float2(0.0f);

    int2 myCell = int2(floor((myPos + WORLD_SIZE * 0.5f) / params.cellSize));
    myCell = clamp(myCell, int2(0), int2(int(params.gridCells) - 1));

    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            int cx = myCell.x + dx;
            int cy = myCell.y + dy;
            if (cx < 0 || cx >= int(params.gridCells) ||
                cy < 0 || cy >= int(params.gridCells)) continue;

            uint cellIdx = uint(cy) * params.gridCells + uint(cx);
            uint cStart = foodCellStart[cellIdx];
            if (cStart == 0xFFFFFFFF) continue;
            uint cEnd = foodCellEnd[cellIdx];

            for (uint s = cStart; s < cEnd; s++) {
                uint foodIdx = foodSortedVals[s];
                if (foodActive[foodIdx] == 0) continue;

                float2 diff = foodPos[foodIdx] - myPos;
                float d2 = dot(diff, diff);
                if (d2 < bestFoodDist2) {
                    bestFoodDist2 = d2;
                    bestFoodIdx   = foodIdx;
                    bestFoodVec   = diff;
                }
            }
        }
    }

    nearestFood[tid]    = bestFoodVec;
    nearestFoodIdx[tid] = bestFoodIdx;

    // Find nearest mate (spatial hash 3x3 neighborhood)
    float bestMateDist2 = 1e30f;
    uint  bestMateIdx   = 0xFFFFFFFF;
    float2 bestMateVec  = float2(0.0f);

    // myCell already computed above for food search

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
                uint otherIdx = sortedVals[s];
                if (otherIdx == tid) continue;

                uint8_t st = states[otherIdx];
                if (!(st & STATE_ALIVE)) continue;
                if (!(st & STATE_WANTS_MATE)) continue;
                if (energy[otherIdx] < params.reproThreshold) continue;

                float2 diff = positions[otherIdx] - myPos;
                float d2 = dot(diff, diff);
                if (d2 < bestMateDist2) {
                    bestMateDist2 = d2;
                    bestMateIdx   = otherIdx;
                    bestMateVec   = diff;
                }
            }
        }
    }

    nearestMate[tid]    = bestMateVec;
    nearestMateIdx[tid] = bestMateIdx;
}
