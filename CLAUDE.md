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
- Spatial hashing (bitonic sort) for O(1) neighbor queries (separate hashes for entities and food)
- Per-entity recurrent gated neural networks (15→16→3 topology) for behavior
- Pheromone system: 2 layers (entity trail + food scent) on 256×256 double-buffered R32Uint textures
- Stream compaction (Blelloch prefix sum) to remove dead entities
- Asexual budding + sexual crossover (cosine similarity speciation gate) + Gaussian mutation
- Instanced 3D rendering with PBR lighting, shadows, post-processing

## Simulation Loop (per frame)

1. Spatial Hash (`spatial_hash.metal`) — hash entities + food, bitonic sort, build cell ranges, find nearest food/mate/predator
2. Neural Net (`neural_net.metal`) — recurrent gated forward pass per entity, pheromone gradient sampling, output velocity + mate decision
3. Physics (`physics.metal`) — integrate position, deplete energy, eat food, mark dead, spawn food
4. Pheromone (`pheromone.metal`) — deposit entity trails + food scent, diffuse, decay
5. Compaction (`stream_compact.metal`) — prefix sum, scatter to remove dead entities, compute population statistics
6. Evolution (`evolution.metal`) — asexual budding, sexual crossover with speciation gate, mutation
7. Render (`render.metal`) — instanced 3D draw of entities + food + environment

## Key Files

- `src/types.h` — Shared constants, buffer index enum, SimParams struct. New SimParams fields may be appended; do not change existing fields, BufferIndex enum, or constants.
- `src/main.mm` — SDL2/Metal/ImGui setup, main loop, headless mode (`./run --headless <frames>`)
- `src/simulation.h/.mm` — Simulation class: buffer alloc, pipeline creation, dispatch, logging
- `src/sim_log.h` — Three logging systems: JSONL events, binary trace, CSV population stats
- `src/shaders/common.metal` — MSL constants, RNG, hash functions, genome layout constants (concatenated first)
- `src/shaders/*.metal` — One file per pipeline stage

## Constants (types.h)

- MAX_ENTITIES = 65536, MAX_FOOD = 16384
- GENOME_FLOATS = 512 (307 NN weights + 31 gates + 16 recurrent + 16 hidden state + phenotype genes + spare)
- NN_INPUTS = 15, NN_HIDDEN = 16, NN_OUTPUTS = 3, NN_WEIGHTS = 307
- WORLD_SIZE = 512.0, GRID_CELLS = 256, CELL_SIZE = 2.0

## Genome Layout (see common.metal for full map)

- [0-306] NN weights & biases (15×16 + 16 + 16×3 + 3)
- [307-322] Hidden gates (16, sigmoid-gated)
- [323-337] Input gates (15, sigmoid-gated)
- [338-353] Recurrent weights (16, self-feedback)
- [354-369] Previous hidden state (runtime, written each frame)
- [370] Food scent sensitivity (evolvable)
- [371] Trail scent sensitivity (evolvable)
- [372] Predator phenotype (sigmoid > 0.5 = predator)
- [373] Predator aggression
- [374-377] Transient sensory data (written by spatial hash)
- [378-511] Spare (134 floats)

## Buffer bindings are defined by the BufferIndex enum in types.h (BUF_COUNT = 31, all slots used). Do not change buffer indices.

## Shader Compilation

Metal shaders are compiled at runtime. Host reads all `.metal` files in order (common first), concatenates, and passes to `device->newLibrary()`. Shader files should NOT use `#include` — concatenation order provides visibility.

## Logging

Three parallel logging systems write to `logs/`:
- **JSONL events** (`sim_log_*.jsonl`) — birth, death, respawn, snapshot events with genome data
- **Binary trace** (`sim_trace_*.bin`) — per-entity per-frame records (48 bytes each), configurable interval
- **CSV stats** (`sim_stats_*.csv`) — population metrics every 50 frames: counts, energy, gate activations, genetic diversity

Disable event/trace logging with `--no-events` flag in headless mode.

## Controls

- **Space**: Pause/resume
- **R**: Reset simulation
- **ESC**: Quit
- **Mouse drag**: Pan camera
- **Scroll wheel**: Zoom
