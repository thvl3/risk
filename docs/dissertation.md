# Emergent Neural Architecture and Chemotactic Behavior in a GPU-Accelerated Artificial Life System

## Abstract

We present results from a 10-million-frame evolutionary simulation of neural-network-driven entities competing for spatially distributed food resources in a 2D environment with seasonal variation. Running on Apple Silicon via Metal compute shaders at 345 fps average throughput, the simulation produced 26.5 complete seasonal cycles over approximately 8 hours of wall-clock time. Without any fitness function or explicit reward signal, natural selection acting through starvation pressure produced three key emergent phenomena: (1) convergence of a chemotactic phenotype gene to the mathematical saturation point of its activation function, (2) autonomous pruning of a 16-neuron hidden layer to an effective 4-neuron architecture, and (3) selective gating of sensory inputs that mirrors biological sensory adaptation. We also document a catastrophic population bottleneck at frame 4.2M that reset evolutionary progress, and the subsequent recovery trajectory that re-converged faster than the original lineage.

---

## 1. Introduction

### 1.1 Motivation

Classical evolutionary computation relies on fitness functions designed by researchers. These functions impose implicit assumptions about what constitutes "good" behavior and constrain the solution space to what the designer anticipated. In contrast, artificial life systems driven purely by survival pressure — where entities must eat to live and reproduce — allow evolution to discover solutions that no designer would have specified.

This work investigates what behavioral and architectural adaptations emerge when a population of neural-network-controlled entities evolves over millions of generations in an environment with two key properties: (1) limited food vision requiring chemotactic navigation, and (2) seasonal variation in food availability creating oscillating selective pressure.

### 1.2 System Architecture

The simulation runs entirely on the GPU using Metal compute shaders on an Apple M5 Pro. The architecture follows an Entity-Component-System (ECS) structure-of-arrays pattern with the following pipeline executed each frame:

1. **Spatial Hashing** — O(1) neighbor queries via bitonic sort and cell-range lookup
2. **Neural Network Forward Pass** — 15 inputs → 16 hidden (tanh, gated) → 3 outputs per entity
3. **Physics Integration** — Euler integration, food consumption, energy depletion, death
4. **Pheromone Deposit + Diffuse** — Entity trail and food scent on 256×256 grids
5. **Stream Compaction** — GPU prefix sum to remove dead entities
6. **Evolution** — Asexual budding and sexual crossover with Gaussian mutation

All 10 million frames were computed in a single command buffer per frame with no CPU-GPU synchronization beyond a single `waitUntilCompleted()` call, achieving an average throughput of 345 frames per second across a mean population of 790 entities.

### 1.3 Experimental Parameters

| Parameter | Value |
|-----------|-------|
| World size | 512 × 512 units |
| Grid cells | 256 × 256 (cell size = 2.0) |
| Max entities | 65,536 |
| Initial population | 1,000 |
| Food count | 8,192 |
| Energy per food | 1.0 |
| Base energy drain | 0.012 per sim-time unit |
| Move energy cost | 0.002 per unit velocity |
| Reproduction threshold | 1.5 energy |
| Reproduction cost | 0.8 energy (parents drop to 1.0) |
| Mutation rate | 0.1 per gene per birth |
| Mutation sigma | Adaptive (0.1–0.5, variance-dependent) |
| Max speed | 5.0 units/frame |
| Food vision range | ±4 cells (9×9 neighborhood) |
| Seasonal period | 2π/0.001 ≈ 377,000 frames |
| Food spawn range | 0.01–0.03 (seasonally modulated) |
| Speciation threshold | 0.3 cosine similarity on first 48 weights |
| Genome size | 512 floats (307 NN weights + topology gates + phenotype) |

---

## 2. Neural Network Architecture

### 2.1 Topology

Each entity carries a recurrent neural network encoded in its genome with the following structure:

$$\text{Input (15)} \xrightarrow{W_1} \text{Hidden (16, tanh)} \xrightarrow{W_2} \text{Output (3)}$$

The 15 inputs encode:

| Index | Input | Description |
|-------|-------|-------------|
| 0–1 | foodDir.x, foodDir.y | Unit vector toward nearest visible food |
| 2 | foodDist | Proximity (1 = touching, 0 = far/none) |
| 3–4 | mateDir.x, mateDir.y | Unit vector toward nearest willing mate |
| 5 | energy | Entity's current energy level |
| 6 | age | Time since last reproduction |
| 7–8 | vel.x, vel.y | Current velocity (normalized by maxSpeed) |
| 9–10 | wallProx.x, wallProx.y | Cubic wall proximity (strong at edges) |
| 11 | density | Local neighbor count (0–1, clamped count/20) |
| 12–13 | predDir.x, predDir.y | Nearest predator direction (unused in this run) |
| 14 | bias | Constant 1.0 |

The 3 outputs are:

| Index | Output | Activation |
|-------|--------|------------|
| 0–1 | velocity.x, velocity.y | tanh × maxSpeed |
| 2 | mate signal | sigmoid > 0.5 |

### 2.2 Gating Mechanism

Two layers of evolvable sigmoid gates modulate information flow:

**Input gates** (15 genes, slots 323–337):
$$\hat{x}_i = x_i \cdot \sigma(g_i^{\text{input}})$$

**Hidden gates** (16 genes, slots 307–322):
$$\hat{h}_j = h_j \cdot \sigma(g_j^{\text{hidden}})$$

where $\sigma(x) = 1/(1+e^{-x})$ is the logistic sigmoid. A gate gene value of 0 produces $\sigma(0) = 0.5$ (50% throughput); evolution can drive it positive (open) or negative (closed).

Gates were initialized at 1.0 ($\sigma(1.0) = 0.731$), providing sufficient throughput for initial survival while remaining in a mutation-responsive region of the sigmoid curve. This contrasts with a prior run initialized at 2.0 ($\sigma(2.0) = 0.881$) where gates showed no evolutionary differentiation over 2M frames due to sigmoid saturation.

### 2.3 Chemotactic Modulation

In addition to the NN velocity output, two pheromone gradient signals modulate movement:

$$\mathbf{v}_{\text{final}} = \mathbf{v}_{\text{NN}} + \tanh(s_{\text{food}}) \cdot \nabla F \cdot v_{\max} \cdot 0.15 + \tanh(s_{\text{trail}}) \cdot \nabla T \cdot v_{\max} \cdot 0.1$$

where $s_{\text{food}}$ and $s_{\text{trail}}$ are evolvable sensitivity genes (genome slots 370–371), and $\nabla F$, $\nabla T$ are normalized gradients sampled from the food scent and entity trail textures respectively.

---

## 3. Environmental Design

### 3.1 Seasonal Food Availability

Food spawn rate oscillates sinusoidally:

$$r_{\text{spawn}}(t) = (0.01 + 0.02 \cdot S(t)) \cdot C(N)$$

where the seasonal factor $S(t) = 0.5 + 0.5 \sin(0.001t)$ oscillates between 0 and 1 with period $T = 2\pi/0.001 \approx 6{,}283$ sim-time units (≈377,000 frames at $\Delta t = 1/60$), and the population-compensating factor $C(N) = 1 + 2(1 - N/1000)$ for $N < 1000$ boosts food spawn when population is low.

This produces a 3.42× variation in carrying capacity between peak and trough seasons:

| Season Phase | Carrying Capacity (90th/10th pct) |
|---|---|
| Peak (summer) | ~1,458 entities |
| Trough (winter) | ~426 entities |
| **Ratio** | **3.42×** |

FFT analysis of the post-5M-frame population signal confirms the dominant oscillation period at ~416,667 frames, within 11% of the expected 377,000-frame seasonal period. The slight frequency mismatch suggests the population response lags the environmental driver by approximately 20,000 frames (~1 generation turnover).

### 3.2 Pheromone System

Two 256×256 scent layers operate on the same spatial grid:

| Layer | Deposit | Decay | Diffusion | Purpose |
|-------|---------|-------|-----------|---------|
| Entity trail | 40 units/frame | 0.95×/frame | 10% to neighbors | Social information |
| Food scent | 100 units/food/frame | 0.995×/frame | 25% to neighbors | Long-range food gradient |

The food scent layer decays ~10× slower than entity trails, creating persistent gradients that extend far beyond the 9×9 cell food vision range. Entities with high food scent sensitivity can detect food clusters at distances of 30–50 world units, compared to the 16-unit direct vision limit.

### 3.3 Speciation Gate

Sexual reproduction requires a cosine similarity check on the first 48 genome weights (corresponding to the first 3 input channels × 16 hidden neurons):

$$\text{similarity} = \frac{\sum_{i=0}^{47} w_i^A w_i^B}{\sqrt{\sum w_i^{A^2}} \cdot \sqrt{\sum w_i^{B^2}}} \geq 0.3$$

At threshold 0.3, this permits mating between entities with broadly similar food-seeking circuitry while blocking reproduction between genetically distant lineages. The low threshold was chosen after observing that higher values (0.5, 0.7) prevented population recovery after bottleneck events.

---

## 4. Results

### 4.1 Population Dynamics

The 10M-frame run divides into five distinct eras:

| Era | Frames | Mean Pop | Std | Min | Max | Mean Energy |
|-----|--------|----------|-----|-----|-----|-------------|
| Initial boom | 0–0.5M | 779 | 435 | 306 | 10,071 | 0.734 |
| Pre-crash equilibrium | 0.5–4.2M | 758 | 269 | 181 | 2,238 | 0.634 |
| Crash & reset | 4.2–4.5M | 593 | 322 | 100 | 1,565 | 0.650 |
| Post-crash recovery | 4.5–7.0M | 735 | 228 | 227 | 1,879 | 0.639 |
| Late-stage | 7.0–10.0M | 874 | 316 | 232 | 2,590 | 0.665 |

The population exhibits a strong seasonal correlation in the late-stage era ($r = 0.718$ between seasonal phase and population). Birth and death rates are tightly balanced at equilibrium (15.49 vs 15.47 per 50-frame interval), with per-entity rates of:

- Birth rate: $3.55 \times 10^{-4}$ per entity per frame
- Death rate: $3.54 \times 10^{-4}$ per entity per frame

Mean entity lifespan stabilized at 35 frames (0.288 age units), equivalent to approximately 0.6 seconds of simulation time.

### 4.2 The Bottleneck Event (Frame 4.2M)

At approximately frame 4.2M, the population crashed to the 100-entity floor. Analysis of the seasonal phase indicates this coincided with a winter trough ($S(t) \approx 0$) when the population was already at a local minimum (~200). The food spawn rate at trough is:

$$r_{\min} = 0.01 \cdot C(200) = 0.01 \cdot (1 + 2 \cdot 0.8) = 0.026$$

This was insufficient to sustain 200 entities, triggering a cascade of starvation deaths that pushed the population below the recovery threshold.

The population floor mechanism injected fresh entities with seed genomes, effectively resetting 4.2M frames of evolutionary progress. This is visible across all metrics:

- **Food scent sensitivity** dropped from 2.2 to 0.5 (seed value)
- **Genetic diversity** spiked to 1.0σ (maximum) as evolved and seed genomes mixed
- **Gate patterns** were completely erased and re-emerged with different structure

**Critically, the post-crash recovery was 5× faster.** Pre-crash food scent sensitivity climbed at 0.053 per million frames; post-crash it climbed at 0.263 per million frames. This acceleration likely reflects the higher initial population maintained by the floor mechanism providing more genetic variation for selection to act on.

### 4.3 Food Scent Sensitivity Convergence

The food scent sensitivity gene ($s_{\text{food}}$, genome slot 370) exhibited the strongest directional selection of any tracked phenotype. Its contribution to velocity is:

$$\Delta \mathbf{v}_{\text{scent}} = \tanh(s_{\text{food}}) \cdot \hat{\nabla}F \cdot v_{\max} \cdot 0.15$$

The gene converged to $s_{\text{food}} \approx 2.2$, where $\tanh(2.2) = 0.976$. At this value, the velocity contribution is:

$$|\Delta \mathbf{v}_{\text{scent}}| = 0.976 \cdot 1.0 \cdot 5.0 \cdot 0.15 = 0.732 \text{ units/frame}$$

This represents 14.6% of the maximum speed — a significant navigational advantage for locating food beyond the 16-unit direct vision radius.

The convergence to $\tanh$ saturation represents a mathematical ceiling. Further increases in $s_{\text{food}}$ yield diminishing returns: $\tanh(3.0) = 0.995$ would increase the scent contribution by only 1.9%. Evolution appears to have discovered this boundary, as the gene stabilized near 2.2 rather than continuing to drift upward.

| Era | Mean $s_{\text{food}}$ | $\tanh(s)$ | Scent velocity (units/frame) |
|-----|----------------------|------------|------------------------------|
| Early (0–1M) | 1.77 | 0.944 | 0.708 |
| Pre-crash (1–4M) | 1.97 | 0.961 | 0.720 |
| Post-crash (4–7M) | 1.53 | 0.910 | 0.683 |
| Late (7–10M) | 2.20 | 0.976 | 0.732 |

### 4.4 Input Gate Differentiation

Evolution produced clear selective patterns in input gate values, sorting the 15 sensory channels into three categories:

**Opened gates** (evolution increased throughput):

| Input | Early σ | Late σ | Δ | Interpretation |
|-------|---------|--------|---|----------------|
| foodDir.x | 0.736 | 0.870 | +0.134 | Primary navigation signal |
| density | 0.655 | 0.776 | +0.121 | Crowd avoidance / competition sensing |
| predDir.y | 0.689 | 0.921 | +0.232 | Repurposed (no predators present) |

**Closed gates** (evolution reduced throughput):

| Input | Early σ | Late σ | Δ | Interpretation |
|-------|---------|--------|---|----------------|
| mateDir.x | 0.722 | 0.325 | -0.397 | Passive mating strategy evolved |
| energy | 0.745 | 0.496 | -0.249 | Fixed behavior independent of energy |
| foodDist | 0.714 | 0.450 | -0.264 | Distance less useful than direction |
| vel.y | 0.681 | 0.449 | -0.231 | Ignoring vertical velocity feedback |

**Stable gates** (no significant change):

| Input | Early σ | Late σ | Δ |
|-------|---------|--------|---|
| foodDir.y | 0.793 | 0.847 | +0.054 |
| mateDir.y | 0.726 | 0.725 | -0.000 |
| wallProx.x | 0.743 | 0.765 | +0.022 |

The asymmetry between mateDir.x (-0.397) and mateDir.y (-0.000) is notable. Evolution closed the horizontal mate-seeking channel while preserving vertical, suggesting the population developed an anisotropic spatial strategy — possibly related to food cluster geometry or wall proximity patterns.

The gating down of the **energy** input ($\sigma = 0.496$, essentially half-throughput) implies the evolution of a fixed behavioral strategy. Rather than dynamically modulating behavior based on energy state (e.g., "forage when hungry, mate when full"), entities converge on a single strategy that statistically maximizes survival regardless of current energy. This is consistent with the short mean lifespan (35 frames): entities that survive long enough to reproduce do so quickly, making energy-conditional behavior unnecessary.

### 4.5 Neural Architecture Pruning

The 16-neuron hidden layer underwent substantial pruning via hidden gate evolution:

| Status | Neurons | Gate Range | Description |
|--------|---------|------------|-------------|
| OPEN (>0.7) | h02, h10, h14, h15 | 0.71–0.92 | Active computational units |
| CLOSED (<0.4) | h11 | 0.34 | Effectively dead neuron |
| Partial (0.4–0.7) | h00–h01, h03–h09, h12–h13 | 0.41–0.68 | Reduced contribution |

The most dramatic changes:

- **h15**: 0.652 → 0.918 (+0.266) — became the dominant hidden neuron
- **h11**: 0.702 → 0.338 (-0.363) — effectively eliminated
- **h08**: 0.746 → 0.406 (-0.340) — nearly eliminated
- **h06**: 0.806 → 0.496 (-0.310) — halved

The population standard deviation of the open gates (h02: 0.019, h15: 0.012) is much lower than the partial gates (~0.040), indicating strong selective agreement on which neurons matter. The low variance in h15 (σ=0.012) means virtually every entity in the population has this neuron wide open — it encodes a universally beneficial computation.

The effective architecture has been pruned from 16 to approximately 4 active hidden neurons, reducing the functional parameter count from 307 weights to roughly $15 \times 4 + 4 + 4 \times 3 + 3 = 79$ weights. This 74% reduction in effective parameters is consistent with findings in neural architecture search (NAS) literature, where overparameterized networks converge to sparse effective architectures under selection pressure.

### 4.6 Predator Gene Drift

Although predation was disabled at the behavioral level (no hunting in physics), the predator phenotype gene (slot 372) continued to mutate. All entities were seeded at -2.0 ($\sigma(-2.0) = 0.119$, firmly prey). Over 10M frames, random genetic drift brought some lineages across the 0.5 classification threshold:

| Era | Frames with pred>0 | Max pred count |
|-----|-------------------|----------------|
| 0–2M | 0 (0.0%) | 0 |
| 2–4.2M | 0 (0.0%) | 0 |
| 4.2–7M | 0 (0.0%) | 0 |
| 7–10M | 10,211 (17.0%) | 212 |

The first predator appearances occurred at ~7M frames, requiring approximately $7 \times 10^6$ frames of accumulated mutation to drift from -2.0 to 0.0 (the sigmoid midpoint). The expected drift rate for a gene with mutation rate 0.1 and sigma 0.3 is:

$$\mathbb{E}[\Delta g] = 0 \text{ (unbiased Gaussian)}$$
$$\text{Var}[\Delta g \text{ per generation}] = 0.1 \times 0.3^2 = 0.009$$
$$\sigma_{\text{per generation}} = 0.095$$

To drift 2.0 units from the seed value requires $n$ generations where $0.095\sqrt{n} \geq 2.0$, giving $n \geq 443$ generations. With a mean lifespan of 35 frames, this corresponds to ~15,500 frames for a single lineage — but the classification requires the *population mean* to drift, which is much slower due to crossover homogenization.

The appearance at 7M frames with up to 212 simultaneous "predators" (at frame 9.9M) suggests the gene is undergoing neutral drift since it has no phenotypic effect. The 3× energy drain penalty associated with predator classification ($\sigma(g) > 0.5$) means these entities die quickly, creating weak purifying selection that should eventually stabilize the gene near (but not at) the threshold.

### 4.7 Genetic Diversity and Speciation

Mean genetic diversity (weight standard deviation across the population) remained remarkably stable at $\sigma \approx 0.175$ throughout the run:

| Era | Mean σ | Std of σ |
|-----|--------|----------|
| Initial boom | 0.244 | 0.030 |
| Pre-crash | 0.165 | 0.026 |
| Crash & reset | 0.180 | 0.047 |
| Post-crash | 0.175 | 0.031 |
| Late-stage | 0.178 | 0.031 |

The speciation threshold of 0.3 cosine similarity on 48 weights was not restrictive enough to produce visible speciation at this diversity level. For two weight vectors with independent Gaussian entries of mean $\mu$ and standard deviation 0.175, the expected cosine similarity is approximately:

$$\mathbb{E}[\cos(\theta)] \approx \frac{\mu^2}{\mu^2 + \sigma^2} \approx \frac{\mu^2}{\mu^2 + 0.031}$$

For the seeded weights where $|\mu| \approx 0.3$–$0.5$, this gives $\cos(\theta) \approx 0.74$–$0.89$, well above the 0.3 threshold. True speciation would require either higher diversity ($\sigma > 0.5$) or a threshold closer to 0.8.

---

## 5. Energy Economics

### 5.1 Equilibrium Analysis

At steady state, the population satisfies the energy balance:

$$\text{Energy in (food consumed)} = \text{Energy out (drain + movement + death)}$$

For a population of $N$ entities:

- **Drain**: $N \times 0.012 \times \Delta t = N \times 0.012 \times 0.0167 = N \times 0.0002$ per frame
- **Movement**: $N \times 0.002 \times \bar{v} \times \Delta t \approx N \times 0.002 \times 3.0 \times 0.0167 = N \times 0.0001$ per frame
- **Total drain**: $\approx N \times 0.0003$ energy per frame

With mean prey energy at equilibrium of 0.665 and a median of 0.413, the energy distribution is right-skewed — a small fraction of entities accumulate large reserves (max 5.0) while most operate near subsistence. This is characteristic of competitive foraging where spatial proximity to food determines energy intake.

The theoretical starvation time from full energy (1.0) is:

$$t_{\text{starve}} = \frac{1.0}{0.012 \times \Delta t + 0.002 \times \bar{v} \times \Delta t} = \frac{1.0}{0.0003} \approx 3{,}333 \text{ frames}$$

The observed mean lifespan of 35 frames is two orders of magnitude shorter, indicating that most deaths occur not from gradual starvation but from failure to find food quickly after birth (offspring spawn 20–50 units from parents with only 0.5 starting energy, giving them $\sim$1,667 frames to find food).

---

## 6. Hypotheses and Future Directions

### 6.1 The Repurposed Predator Input

The predDir.y input gate opened from 0.689 to 0.921 despite no predators being present. We hypothesize that the 16 weights connecting this input to hidden neurons have been co-opted by evolution to serve a different computational role. Since the transient predator direction values (genome slots 374–375) are written as zero when no predator is detected, the predDir.y input is effectively a second bias term — but one that is modulated by the spatial hash neighbor search. When a nearby entity has a predator gene drifted above 0.5, the predator direction becomes nonzero, creating an intermittent input signal that could function as a stochastic exploration driver.

### 6.2 Anisotropic Mate Seeking

The strong asymmetry between mateDir.x (gated to 0.325) and mateDir.y (stable at 0.725) suggests a directional strategy for mate-seeking. One hypothesis: food clusters are elongated along one axis (due to the spawning algorithm using random angles with fixed radius ranges), and entities that move primarily in the food-dense direction encounter mates incidentally. The horizontal mate signal is noise in this context, while the vertical signal correlates with food-dense travel.

### 6.3 Population Floor as Evolutionary Reset

The population floor mechanism (respawning seed genomes when $N < 100$) functions as an extinction safeguard but has the unintended consequence of periodically resetting evolutionary progress. The 5× faster reconvergence post-crash (0.263 vs 0.053 per million frames for food scent sensitivity) suggests that the limiting factor in early evolution is not finding the right phenotype but rather the initial population diversity needed for selection to act efficiently. A potential improvement would be to respawn by cloning surviving entities with elevated mutation rather than injecting seed genomes.

### 6.4 Speciation at Higher Thresholds

The 0.3 cosine similarity threshold produced no detectable speciation. Running the simulation with a threshold of 0.7–0.8 and higher mutation rates could produce reproductively isolated subpopulations that specialize for different spatial niches (e.g., wall-hugging vs. center-foraging strategies). This would require a more robust population that doesn't depend on the floor mechanism for survival.

### 6.5 Effective Network Architecture

The emergence of a ~4-neuron effective hidden layer from a 16-neuron substrate raises the question: would a network initialized with 4 hidden neurons perform equivalently? We hypothesize not — the overparameterization provides evolutionary search with more degrees of freedom to explore, and the pruning itself is an evolved adaptation (the *which* 4 neurons survive matters). This mirrors the lottery ticket hypothesis in deep learning, where sparse subnetworks within overparameterized networks achieve full performance.

---

## 7. Methodology Notes

### 7.1 Compute Infrastructure

- **Hardware**: Apple M5 Pro (Apple Silicon, unified memory)
- **API**: Metal compute shaders, MSL 4.0
- **Pipeline**: Single command buffer per frame, 13 compute encoders
- **Throughput**: 345 fps average (10M frames in 28,977 seconds)
- **Memory**: ~200MB GPU buffers (structure-of-arrays ECS)
- **Pheromone grid**: 256×256 R32Uint textures, double-buffered, two layers

### 7.2 Data Collection

Statistics were recorded every 50 frames (200,000 data points over 10M frames). Each sample includes population counts, energy statistics (mean, median, max), input/hidden gate means and standard deviations, genetic diversity (weight σ across population for 20 weight indices), food scent sensitivity, birth/death counts, and active food count.

### 7.3 Reproducibility

The simulation is deterministic given the same random seed (derived from frame number for respawn events). Shader compilation occurs at runtime from `.metal` source files concatenated in dependency order. All simulation parameters are defined in `SimParams` (uploaded to GPU each frame) and shader constants in `common.metal`.

---

## Appendix A: Genome Layout

```
Slots   0–239   W1: input→hidden weights (15×16 = 240)
Slots 240–255   B1: hidden biases (16)
Slots 256–303   W2: hidden→output weights (16×3 = 48)
Slots 304–306   B2: output biases (3)
Slots 307–322   Hidden node gates (16, sigmoid-gated)
Slots 323–337   Input gates (15, sigmoid-gated)
Slots 338–353   Recurrent weights (16, gated self-feedback)
Slots 354–369   Previous hidden activations (runtime state)
Slot  370       Food scent sensitivity (evolvable)
Slot  371       Trail scent sensitivity (evolvable)
Slot  372       Predator phenotype (sigmoid > 0.5 = predator)
Slot  373       Predator aggression (currently unused)
Slots 374–377   Transient sensory data (written by spatial hash)
Slots 378–511   Reserved (134 floats)
```

## Appendix B: Seasonal Food Spawn Formula

$$r(t, N) = \left(0.01 + 0.02 \cdot \left(\frac{1}{2} + \frac{1}{2}\sin(0.001t)\right)\right) \cdot \begin{cases} 1 + 2\left(1 - \frac{N}{1000}\right) & \text{if } N < 1000 \\ 1 & \text{otherwise} \end{cases}$$

At population $N = 1000$: range $[0.01, 0.03]$ per food slot per frame.
At population $N = 100$: range $[0.028, 0.084]$ per food slot per frame (3× boost).
