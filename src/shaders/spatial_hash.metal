// ═══ SPATIAL HASH ═════════════════════════════════════════════════════════════
// Builds spatial grid for O(1) neighbor lookups.
// Kernels: buildSpatialHash, clearCellRanges, findCellRanges, findNearestNeighbors
// Sort kernels: radixSortCount, radixSortPrefix, radixSortReorder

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
    // TODO: implement after sort is working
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
    constant SimParams&     params          [[buffer(19)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= params.entityCount) return;
    // TODO: implement spatial neighbor search
    nearestFood[tid] = float2(0.0);
    nearestMate[tid] = float2(0.0);
    nearestFoodIdx[tid] = 0xFFFFFFFF;
    nearestMateIdx[tid] = 0xFFFFFFFF;
}
