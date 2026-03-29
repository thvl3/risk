# CLAUDE.md

## Project: Artificial Life Simulator (GPU, Metal)

2D artificial life simulation on Apple Silicon using Metal compute shaders and instanced rendering. Entities have neural networks controlling behavior, must eat food to survive, and reproduce via genetic crossover/mutation. No fitness functions — survival pressure is the selection mechanism.

## Build & Run

```bash
make          # Build → produces ./run executable
./run         # Run the simulation
make clean    # Remove build artifacts
```

Requires: SDL2 (`brew install sdl2`), Apple Silicon Mac with macOS 12+

## Architecture

- Objective-C++ host code with metal-cpp (header-only, symlinked from ../3dsim/metal-cpp)
- All simulation runs on GPU via Metal compute shaders
- ECS Structure-of-Arrays: separate MTLBuffers for Position, Velocity, Energy, Genome, State, Age
- Spatial hashing for O(1) neighbor queries
- Per-entity neural networks (7→8→3 topology) for behavior
- Stream compaction to remove dead entities
- Crossover + mutation for reproduction
- Instanced rendering for visualization

## Simulation Loop (per frame)

1. Spatial Hash (`spatial_hash.metal`) — hash entities, radix sort, build cell ranges, find neighbors
2. Neural Net (`neural_net.metal`) — forward pass per entity, output velocity + mate decision
3. Physics (`physics.metal`) — integrate position, deplete energy, eat food, mark dead
4. Compaction (`stream_compact.metal`) — prefix sum, scatter to remove dead entities
5. Evolution (`evolution.metal`) — crossover, mutation, spawn offspring
6. Render (`render.metal`) — instanced draw of all entities + food

## Key Files

- `src/types.h` — Shared constants, buffer index enum, SimParams struct. **DO NOT MODIFY** — all worktrees depend on this being stable.
- `src/main.mm` — SDL2/Metal/ImGui setup, main loop
- `src/simulation.h/.mm` — Simulation class: buffer alloc, pipeline creation, dispatch
- `src/shaders/common.metal` — MSL constants, RNG, hash functions (concatenated first)
- `src/shaders/*.metal` — One file per pipeline stage

## Constants (types.h)

- MAX_ENTITIES = 65536, MAX_FOOD = 16384
- GENOME_FLOATS = 128 (neural net: 7→8→3 = 91 weights, rest reserved for phenotype)
- WORLD_SIZE = 512.0, GRID_CELLS = 256, CELL_SIZE = 2.0

## Buffer bindings are defined by the BufferIndex enum in types.h. Do not change buffer indices.

## Shader Compilation

Metal shaders are compiled at runtime. Host reads all `.metal` files in order (common first), concatenates, and passes to `device->newLibrary()`. Shader files should NOT use `#include` — concatenation order provides visibility.

## Controls

- **Space**: Pause/resume
- **R**: Reset simulation
- **ESC**: Quit
- **Mouse drag**: Pan camera
- **Scroll wheel**: Zoom
