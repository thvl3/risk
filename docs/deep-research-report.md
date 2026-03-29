# Expanding a GPU-Accelerated Artificial Life Experiment to Elicit Richer Emergent Behaviors

## Executive summary

The provided paper reports a single long-run evolutionary artificial-life experiment in a 2D continuous world with energy-based survival/reproduction pressure, local sensing plus pheromone-mediated chemotaxis, and an evolvable gated recurrent neural controller. fileciteturn0file0 The experiment is notable because (a) it already shows multi-timescale ecological dynamics (seasonality), (b) it produces internal “representational/architectural” change (input gating differentiation and hidden-unit pruning), and (c) it contains “latent but disabled” pathways to richer emergence (predator phenotype genes exist, but predation is disabled). fileciteturn0file0

When mapped onto the broader emergence literature, the strongest levers for pushing from “single-ecology adaptation” toward “open-ended or phase-shift emergence” are: (1) **interactive autocurricula** (self-play / coevolution / population competition), (2) **environmental diversity and adaptive difficulty** (procedural generation, adversarial environment design), and (3) **population diversity maintenance** (quality-diversity, novelty pressure, population-based training). citeturn11view0turn25search2turn23search1turn23search44turn8view0turn22view1turn27search0

Accordingly, the highest-priority experimental expansions are: enabling **true predator–prey dynamics**, adding **resource/storage and territory economics**, increasing **partial observability** (and hence memory/communication value), introducing **procedural map/topology variation**, and adding **adaptive environment generation** (e.g., PAIRED-style regret-driven environment selection). fileciteturn0file0 citeturn23search1turn23search44

On the learning side, the most leverage comes from: scalable **population methods** (PBT/league training analogs), **centralized training with decentralized execution** (CTDE) for richer multi-agent learning, and **architectures that exploit variable numbers of entities** (attention/GNN-style relational policies), especially once occlusion and communication are introduced. citeturn8view0turn13view0turn26search0turn25search2turn24search0

Finally, to make emergence claims rigorous, the experiment should add **emergence-focused evaluation**: multi-scale diversity metrics, behavior embedding + clustering, information-theoretic and causal-influence measures for interaction/communication, and explicit changepoint detection for phase shifts (analogous to the staged emergence reported in hide-and-seek). citeturn26search0turn33search5turn22view0turn20view0

## Extracted experimental design from the paper

### System type and optimization signal

The system is **evolutionary/natural-selection driven**, not gradient-based RL: agents survive, move, consume food, and reproduce when energy thresholds are met; selection pressure is mediated primarily by starvation/energy economics. fileciteturn0file0  
**Reward function (explicit):** *Unspecified / not used* (no explicit RL reward is defined). fileciteturn0file0  
**Fitness function (explicit):** *Unspecified as a scalar objective*; effective fitness is implicit via survival and reproduction success under energy constraints. fileciteturn0file0

### Core environment and population parameters

Key experimental parameters reported in the paper (units preserved):

| Component | Reported specification |
|---|---|
| World geometry | 512×512 continuous “units”; spatial grid overlay 256×256 (cell size 2.0) fileciteturn0file0 |
| Max entities | 65,536 fileciteturn0file0 |
| Initial population | 1,000 fileciteturn0file0 |
| Food count | 8,192; energy per food = 1.0 fileciteturn0file0 |
| Energy drain & movement cost | Base drain 0.012 per sim-time unit; movement cost 0.002 per unit velocity fileciteturn0file0 |
| Reproduction | threshold 1.5 energy; reproduction cost 0.8 energy; parents drop to 1.0 fileciteturn0file0 |
| Mutation | rate 0.1 per gene per birth; sigma adaptive (0.1–0.5, variance-dependent) fileciteturn0file0 |
| Speed limit | maxSpeed 5.0 units/frame fileciteturn0file0 |
| Direct food sensing | “Food vision range” ±4 cells (9×9 neighborhood) fileciteturn0file0 |
| Seasonality | seasonal period ≈ 377,000 frames; food spawn range 0.01–0.03 (seasonally modulated) fileciteturn0file0 |
| Speciation gate | cosine similarity threshold 0.3 on first 48 NN weights fileciteturn0file0 |
| Genome | 512 floats: 307 NN weights + topology gates + phenotype parameters fileciteturn0file0 |

### Observation and action spaces

**Observation space (15 inputs)** is a continuous vector featuring nearest-food direction/proximity, mate direction, internal state (energy/age/velocity), walls, local density, predator-direction channels (unused in the reported run), plus a bias. fileciteturn0file0  
**Action space (3 outputs)** is continuous 2D velocity plus a mating signal (sigmoid threshold). fileciteturn0file0

A precise input/output listing is provided:

- **Inputs:** foodDir.x/y, foodDist, mateDir.x/y, energy, age, vel.x/y, wallProx.x/y, density, predDir.x/y (not active), bias. fileciteturn0file0  
- **Outputs:** velocity.x/y (tanh scaled by maxSpeed) and mate signal (sigmoid>0.5). fileciteturn0file0

### Neural architecture and genome layout

The controller is described as a recurrent neural network with an input→hidden→output backbone and additional evolvable gates; the genome layout includes distinct segments for feedforward weights, biases, hidden gates, input gates, recurrent weights, and phenotype parameters (e.g., scent sensitivities, predator phenotype). fileciteturn0file0

Key architecture details that are explicitly specified:

- Input layer size 15; hidden layer 16 (tanh); output layer 3. fileciteturn0file0  
- Hidden node gates (16) and input gates (15) are sigmoid-gated. fileciteturn0file0  
- Recurrent weights: 16 “gated self-feedback” entries (suggesting per-hidden-unit recurrence). fileciteturn0file0  
- Genome slots include “previous hidden activations (runtime state)” and phenotype genes: food-scent sensitivity, trail-scent sensitivity, predator phenotype (sigmoid>0.5), predator aggression (unused), and transient sensory data. fileciteturn0file0  

**Unspecified/partially specified:** the exact recurrent update equation (e.g., whether recurrence is strictly diagonal self-feedback vs. richer recurrence), and the exact gate application order (e.g., gate-before-nonlinearity vs gate-after). The genome indicates recurrence exists, but the full math is not fully spelled out in one formal equation. fileciteturn0file0

### Pheromone/chemical fields

Two pheromone layers exist on the 256×256 grid:

- Entity trail: deposit 40 units/frame, decay 0.95×/frame, diffusion 10% to neighbors. fileciteturn0file0  
- Food scent: deposit 100 units/food/frame, decay 0.995×/frame, diffusion 25% to neighbors (long-range gradient). fileciteturn0file0  

The paper emphasizes that food scent provides longer-range guidance than direct vision (direct vision ~16 world units from the ±4-cell neighborhood; scent extends farther). fileciteturn0file0

### Compute, instrumentation, and reproducibility

The experiment runs fully on GPU via Metal compute, using a single command buffer per frame with 13 compute encoders; reported throughput is **345 fps**, completing **10M frames in 28,977 seconds (~8.05 hours wall-clock)** on **entity["company","Apple","consumer electronics company"]** silicon. fileciteturn0file0  
Data collection logs statistics every 50 frames (implying ~200,000 logging steps across 10M frames) and includes population, gate values, scent sensitivities, births/deaths, and food count. fileciteturn0file0  
Determinism is claimed given the same random seed, but the specific seed(s) used and multi-run variance across seeds are **unspecified**. fileciteturn0file0

### Main reported empirical results

The results are summarized as multi-era dynamics with a notable bottleneck:

- Five eras: initial boom, pre-crash equilibrium, crash/reset, post-crash recovery, late-stage. fileciteturn0file0  
- A “bottleneck event” occurs at ~4.2M frames and population drops to a floor (~100 minimum in the crash era table). fileciteturn0file0  
- Food-scent sensitivity trends toward saturation (tanh(s) near 1) and shifts across eras. fileciteturn0file0  
- Input gate differentiation emerges: some inputs become strongly gated-in (e.g., foodDir.x, density, predDir.y repurposed), while others gate out (e.g., mateDir.x, foodDist, energy). fileciteturn0file0  
- Hidden architecture pruning: only ~4 hidden units are strongly “open,” with others partially gated and one effectively closed. fileciteturn0file0  
- Predator phenotype gene drift crosses threshold late (~7M+ frames), even though predation behavior is disabled; “predator” classification emerges via drift + selection effects. fileciteturn0file0  
- Genetic diversity stabilizes around a reported mean weight standard deviation; the speciation threshold choice is argued to be permissive, with a suggestion that higher thresholds would yield more stable reproductive isolation but may risk recovery after bottlenecks. fileciteturn0file0  

## Literature synthesis on emergence levers relevant to this system

The emergence literature most relevant to your current system can be distilled into interacting “pressure generators” rather than any single trick.

### Autocurricula via multi-agent interaction

Multi-agent competition can generate **self-supervised autocurricula** where strategies and counter-strategies create new learning pressures over time, producing staged emergent behaviors (phase shifts). The canonical modern example is hide-and-seek, where tool use, shelter building, and counterplay emerge without direct incentives for tool interaction beyond the game objective. citeturn26search0turn11view0  
More broadly, population-based multi-agent RL has shown that population diversity and competition can scale to complex cooperative behavior, including high-level teamwork, long-horizon planning, and emergent internal representations. citeturn25search2turn25search0

### Open-endedness and co-evolving tasks/environments

Open-ended systems co-evolve **problems and solutions**, making the curriculum itself part of the search. POET formalizes this by co-generating obstacle-course environments and agents, with transfers among environments acting as stepping stones. citeturn6view0  
Similarly, Unsupervised Environment Design and its PAIRED method produce structured curricula by generating environments that maximize *regret* between a protagonist and an antagonist, avoiding both trivial domain randomization and unsolvable worst-case environments. citeturn23search1turn23search44

### Diversity maintenance as an engine for “unexpected stepping stones”

A recurring theme in open-endedness is that objective-only optimization can stagnate; novelty and quality-diversity methods explicitly preserve diverse stepping stones.

- Novelty search argues that “objective gradients” can be deceptive and that rewarding behavioral novelty can outperform objective pursuit in some domains. citeturn27search0  
- MAP-Elites (“illumination”) is a flagship quality-diversity method that seeks high-performing solutions across a feature space, producing diverse elites rather than a single optimum. citeturn22view1

These ideas align tightly with your paper’s observation that architectural pruning and gating differentiation emerge “internally,” suggesting that the system is already exploring a meaningful phenotype space that could be explicitly illuminated/archived. fileciteturn0file0

### Intrinsic motivation and unsupervised skill discovery

Where extrinsic rewards are sparse or absent, intrinsic motivation can drive exploration and skill acquisition:

- Intrinsic Curiosity Module (prediction error in learned feature space) and related curiosity approaches address sparse reward exploration and can generalize across levels. citeturn20view0  
- Random Network Distillation provides an exploration bonus via prediction of a fixed random feature network. citeturn20view1  
- DIAYN reframes “skill discovery” as an information-theoretic objective, learning diverse skills without a task reward; importantly, it provides concrete mutual-information-based metrics. citeturn22view0  

In your current experiment, “intrinsic-like” pressures already exist implicitly (e.g., chemotaxis and energy economics), but these methods become especially potent once the environment is expanded to include multiple latent skills (storage, combat, communication, construction). fileciteturn0file0

### Communication and social influence as emergence targets and measurement tools

Once partial observability and coordination are made central, communication often emerges—especially when architectures and training support it:

- Differentiable communication (DIAL) and related MARL work demonstrates learned protocols under partial observability and limited-bandwidth channels. citeturn32view0  
- Grounded compositional language emergence has been demonstrated in multi-agent embodied environments with discrete symbols and joint objectives. citeturn30view0  
- Influence-based intrinsic social motivation (causal influence / mutual information between agents) can explicitly reward coordination and message utility. citeturn33search5  
- Recent open-access surveys consolidate design patterns and pitfalls for MARL communication. citeturn33search2  

image_group{"layout":"carousel","aspect_ratio":"16:9","query":["OpenAI emergent tool use hide and seek environment diagram","DeepMind Capture the Flag emergent cooperation agents diagram","POET paired open-ended trailblazer algorithm figure","multi-agent emergent communication grounded compositional language illustration"],"num_per_query":1}

## Proposed environment-complexity expansions to elicit richer emergent behaviors

This section proposes **environment modifications** in a prioritized, engineering-friendly way. Each item includes: rationale, likely emergent behaviors, a concrete setup, compute impact, and feasibility risks. The prioritization assumes you want to preserve the spirit of the existing system (GPU-first, many entities, evolutionary pressure) while increasing the “behavioral phase space.” fileciteturn0file0

### Highest-priority environment modifications

#### Enable true predator–prey ecology with asymmetric roles

**Rationale:** The genome already encodes “predator phenotype,” predator-directed inputs, and predator aggression (unused). Activating predation converts the system from “scramble competition” into a coupled arms race, a classic autocurriculum generator. fileciteturn0file0 This mirrors the core lesson from multi-agent autocurricula: co-adaptation creates sequential pressure and phase shifts. citeturn11view0turn26search0  

**Expected emergent behaviors:** evasive fleeing, ambush, herding, decoys, territoriality, mixed strategies, “sensory re-purposing” (already hinted by predDir repurposing), and potential cooperative hunting if predators benefit from coordination. fileciteturn0file0  

**Experimental setup (concrete):**
- Turn on predator aggression gene: predator can “attack” within radius *r* causing energy transfer (prey loses ΔE, predator gains αΔE).  
- Add basic constraints to prevent trivial dominance: predator movement cost multiplier (>1), predator reproduction threshold higher, or impose “metabolic cost of aggression.”  
- Use asymmetric perception: prey sees predators better than predators see prey (or vice versa), forcing strategy diversity.  
- Track predator/prey population cycles and strategy markers (see metrics section).  

**Compute impact:** moderate (≈1.1–1.5×) since it adds collision/interaction checks and extra field updates; still GPU-friendly via spatial hashing. Baseline throughput is known (345 fps). fileciteturn0file0  

**Risks/feasibility:** collapse to trivial outcomes (predators wipe out prey; or predators always die). Mitigation: introduce “refugia” zones, prey reproduction advantages, and dynamic resource constraints so neither strategy trivially dominates. citeturn25search2turn26search0  

#### Add persistent resources, storage, and construction affordances

**Rationale:** Tool-use emergence in hide-and-seek depends on objects that can be moved/locked and on physics affordances. citeturn26search0turn11view0 Your environment already has pheromone fields and spatial structure; adding *persistent manipulable resources* (carry, deposit, build barriers) creates a new axis of “world modification,” which is a strong driver of staged emergence. citeturn26search0  

**Expected emergent behaviors:** caching food, building nests/depots, trail networks, territorial marking, “supply lines,” and more complex mate-seeking or cooperative defense.  

**Experimental setup:**
- Introduce 1–3 object types: **resource tokens** (carryable), **barrier tiles** (placeable), **beacons** (persistent pheromone amplifiers).  
- Limit carrying capacity to force drop-off strategies.  
- Make construction costly but beneficial (e.g., reduces predation risk or improves food capture).  
- Add a simple physics-lite interaction model (grid occupancy + push/pull).  

**Compute impact:** moderate to high (≈1.3–2×) depending on physics fidelity. Keep it GPU-native by using grid occupancy and local interaction kernels. fileciteturn0file0  

**Risks:** agents exploit placement to deadlock the world or create unbreakable traps. This is a *feature* if controllable, but needs safety constraints (max barrier density, decay of structures). citeturn26search0  

#### Increase partial observability and occlusion

**Rationale:** Current sensing includes nearest food direction within a fixed neighborhood and several global-ish proxies (wall proximity, density). fileciteturn0file0 Harder partial observability increases the value of memory, communication, and emergent coordination. In MARL, partial observability is a main reason CTDE and recurrent/communication architectures help. citeturn13view0turn32view0  

**Expected emergent behaviors:** path integration, exploration strategies, rendezvous behaviors, conventions for signaling, and potentially compositional signaling if discrete communication is added. citeturn30view0turn32view0  

**Experimental setup:**
- Replace foodDir/foodDist with raycasts or local “retina” bins (e.g., 16–64 bins of occupancy/food/predator scent).  
- Introduce occluding obstacles (walls block line-of-sight, not just wall proximity).  
- Make pheromone gradients noisy or delayed to require temporal smoothing.  

**Compute impact:** can be kept moderate if perception is implemented via texture lookups / local convolution on GPU (≈1.2–1.8×).  

**Risks:** if observability becomes too hard without increasing agent capacity, evolution collapses to random drifting. Mitigation: curriculum schedule (progressively reduce observability) consistent with curriculum-learning principles. citeturn17view0turn6view0  

#### Procedural maps and morphology of the environment

**Rationale:** Both PAIRED and POET show that varying environments in a structured way generates curricula and transfer. citeturn23search1turn23search44turn6view0 Your paper currently reports one 10M-frame run; procedural variation would test whether emergent mechanisms (chemotaxis, pruning) are robust and whether new strategies appear under different topologies. fileciteturn0file0  

**Expected emergent behaviors:** maze navigation, niche specialization, migration, “ecological speciation” tied to terrain, and generalized policies rather than map-specific hacks. citeturn23search1turn6view0  

**Experimental setup:**
- Generate obstacle fields, rivers, choke points, and safe zones using seeded noise.  
- Hold out a set of maps for evaluation and measure transfer/generalization. citeturn23search1turn23search44  
- Couple map types to seasons (e.g., winter blocks some routes).  

**Compute impact:** low to moderate at runtime; most cost is in map generation (off-line) and in more evaluation.  

**Risks:** if map distribution is too wide too early, selection may favor brittle “average-case” behaviors; mitigate via staged curriculum or regret-based selection. citeturn23search1turn23search44  

### Additional environment modifications (high value, medium priority)

#### Multi-scale time and multi-frequency processes

**Rationale:** Multi-timescale policies and memory were important in high-performance cooperative agents (e.g., Capture the Flag) and can help stabilize long-horizon behaviors. citeturn25search2turn25search0  

**Setup:** introduce fast dynamics (movement/collision) and slow dynamics (metabolic states, construction decay, seasonal shifts), requiring planning across scales.  

#### Stochasticity and non-stationarity beyond seasonality

**Rationale:** You already have seasonality; richer non-stationarity (random shocks, disasters, resource depletion) encourages robustness and “recovery strategies,” similar to the bottleneck event the paper documents. fileciteturn0file0  

**Setup:** occasional droughts, floods, or “disease” that spreads by proximity; track whether populations evolve quarantine-like behaviors.

#### Explicit communication channels

**Rationale:** Communication emerges in MARL when partial observability + coordination requires it, and learned protocols can become structured. citeturn32view0turn30view0turn33search2  

**Setup:** add a discrete symbol emission (e.g., 8–64 symbols) or continuous low-bandwidth channel; penalize bandwidth to avoid trivial always-on signaling. citeturn30view0turn33search5  

### Comparison table of environment modifications

Effort is estimated assuming you maintain a Metal/GPU-first pipeline and ECS-style buffers. Compute multipliers are relative to the reported baseline throughput (345 fps on the cited hardware). fileciteturn0file0

| Modification | Why it drives emergence | Expected emergent behaviors | Implementation effort | Compute multiplier | Likelihood of “interesting emergence” | Key risks |
|---|---|---|---:|---:|---:|---|
| Predator–prey + asymmetric roles | Creates arms race/autocurriculum | evasion, ambush, territoriality, cooperative hunting | M | 1.1–1.5× | **High** | extinction collapse; needs balancing |
| Persistent objects (carry/store/build) | Enables world modification “tool use” | caching, nests, supply lines, defenses | M–H | 1.3–2× | **High** | degenerate traps; physics exploits |
| Partial observability + occlusion | Increases value of memory/communication | mapping, rendezvous, signaling conventions | M | 1.2–1.8× | **High** | too-hard sensing without capacity |
| Procedural maps/topologies | Diversity + generalization pressure | niche specialization, migration, robust navigation | M | 1.0–1.2× | **High** | over-randomization reduces learning |
| Regret-driven env design (PAIRED-like) | Adaptive curriculum generation | escalating complexity, zero-shot robustness | H | 1.5–3× | **High** | instability; needs careful evaluators citeturn23search1turn23search44 |
| Resource depletion + storage economics | Adds long-horizon planning | foraging schedules, hoarding vs risk tradeoffs | M | 1.1–1.4× | Med–High | can homogenize into “boring optimal” |
| Multi-scale time (fast/slow) | Supports temporally extended tactics | patrols, coordinated waves, persistence | M | 1.1–1.6× | Med–High | tuning complexity increases citeturn25search2turn25search0 |
| Communication channel (discrete/cont.) | Enables social coordination emergence | protocols, division of labor | M | 1.1–1.5× | Med–High | “spam” signaling; needs costs citeturn32view0turn30view0turn33search5 |
| Random shocks/disasters | Tests robustness; induces recovery strategies | dispersal, refuge seeking, resilience | L–M | 1.0–1.2× | Medium | may look like noise if too frequent |

## Proposed neural-network and training-complexity increases

Your current system is neuroevolution with gated recurrent structure and phenotype genes. fileciteturn0file0 The proposals below are grouped into: (A) **within-evolution upgrades** (keeping natural-selection training) and (B) **hybridizing toward MARL** (adding gradient-based learning), because they unlock different emergence regimes.

### Architecture upgrades compatible with evolutionary training

#### Scale controller capacity and add explicit modularity

**Why:** Once environment complexity rises (predation, objects, occlusion), the current 16-hidden-unit core may become a tight bottleneck; also the paper already shows pruning to ~4 effective units, suggesting evolution finds sparse effective subcircuits. fileciteturn0file0 Scaling capacity while encouraging modularity can yield richer internal specialization (e.g., separate modules for navigation vs combat).  

**What to try:**
- Hidden sizes: 32, 64, 128 (with gates preserved).  
- Add *multiple hidden layers* (e.g., 2×64) and preserve hidden-unit gating per layer.  
- Introduce an evolvable “module selector” gate that routes inputs to sub-networks (mixture-of-experts style), but keep it simple enough to evolve.

**Expected behaviors:** role emergence (scout/collector/guard), specialization by niche, more robust chemotaxis + obstacle negotiation.  

**Ablations:** fixed-size vs gated vs ungated; single-layer vs multi-layer; recurrence on/off.

#### Add relational inductive bias: attention or lightweight graph message passing

**Why:** Multi-agent and multi-object settings benefit from entity-centric representations with permutation invariance, as used in hide-and-seek (objects embedded then processed with attention over objects). citeturn26search0turn11view0 Even if you stay evolutionary, hard-coding an entity-centric “encoder” can make emergent coordination more likely once the world includes manipulable objects and occlusion.

**What to try:**
- Replace fixed “nearest food / nearest mate” with an entity list (K nearest items) encoded by a shared MLP, pooled with attention (or softmax pooling).  
- Keep the policy head small (so evolution modifies key weights while the encoder provides structure).

**Expected behaviors:** selective attention to threats/resources, improved generalization under procedural maps, emergent object use if objects exist. citeturn26search0turn23search1  

**Ablations:** pooling vs attention; K=4/8/16; with vs without occlusion.

### Training upgrades within evolutionary search

#### Add novelty pressure or MAP-Elites-style archives over behavior descriptors

**Why:** The paper already reports emergent architectural change; QD methods would explicitly *retain* diverse phenotypes rather than letting selection collapse diversity. fileciteturn0file0 MAP-Elites and novelty-search arguments motivate preserving stepping stones, which is closely aligned with open-ended emergence goals. citeturn22view1turn27search0  

**How:**
- Define behavior descriptors: (coverage entropy, prey/predator ratio handled, average trail usage, home-base building intensity, communication entropy, etc.).  
- Run MAP-Elites on “behavior bins,” storing best genomes per bin while still requiring survival/reproduction viability.

**Expected behaviors:** parallel discovery of multiple “ecotypes,” more stable speciation, faster rediscovery after bottlenecks. citeturn22view1turn27search0  

**Ablations:** objective-only vs novelty-only vs QD; descriptor set sensitivity.

#### Raise speciation threshold and test isolation dynamics

**Why:** The paper argues 0.3 cosine similarity on 48 weights is permissive and suggests higher thresholds could create reproductively isolated subpopulations, though may impair recovery after bottlenecks. fileciteturn0file0  

**How:**
- Sweep speciation threshold: 0.3 (baseline), 0.5, 0.7, 0.85.  
- Add fallback mechanisms: if global population < P_min, temporarily relax threshold to allow recovery (explicitly testing the “population floor reset” hypothesis in the paper). fileciteturn0file0  

**Expected behaviors:** stable species clusters, niche specialization on procedural maps, possibly predator/prey subtypes.

### Hybridizing toward multi-agent RL for stronger emergence

This is optional but powerful once environment demands exceed what pure neuroevolution explores efficiently.

#### Centralized training with decentralized execution and MARL algorithms

**Why:** CTDE specifically addresses multi-agent non-stationarity and partial observability; MADDPG is a classic CTDE example, and more modern variants extend it. citeturn13view0  

**Path:**
- Keep your GPU simulation, but add gradient-based policy learning for within-lifetime adaptation (Lamarckian hybrid), while keeping evolutionary reproduction for long-term exploration (Baldwin/Lamarck blend).  
- Alternatively, treat “genome” as initialization and run short RL inner-loop per generation.

**Hyperparameters to try (starting ranges):**
- Discount γ: 0.95–0.995 for long horizon.  
- Entropy bonus (if PPO-style): 0.001–0.02.  
- Replay buffer (if off-policy): 1e6–1e7 transitions; target smoothing τ: 0.005–0.02.  

**Ablations:** CTDE vs independent learners; recurrence vs feedforward; with/without communication channel.

#### Population-based training and league-style populations

**Why:** PBT adapts hyperparameters online and is a proven method for scaling non-stationary training. citeturn8view0 League/population training is strongly associated with robust multi-agent skill development at scale (e.g., Capture the Flag agents trained as populations; AlphaStar’s league framing; OpenAI’s multi-agent emergence lines). citeturn25search2turn24search0turn26search0  

**How:**
- Maintain a population of policies/genomes; periodically replace underperformers with mutated copies of better performers (PBT-like). citeturn8view0  
- Use Elo/TrueSkill evaluation on competitive tasks (predator vs prey objectives, territory control) rather than raw reward. citeturn26search0turn25search2  

**Expected behaviors:** more robust strategy sets, reduced collapse to single meta, more frequent phase changes.

#### Intrinsic rewards for exploration, social influence, and skill discovery

**Why:** Once you add sparse objectives (construction, rare events), intrinsic rewards can prevent stagnation. citeturn20view0turn20view1turn22view0 Influence-based intrinsic motivation is particularly relevant for emergent coordination. citeturn33search5  

**Modules to try:**
- ICM-style curiosity bonus for novel state transitions. citeturn20view0  
- RND-style novelty bonus. citeturn20view1  
- Influence reward: mutual information / counterfactual effect of one agent’s actions on others. citeturn33search5  
- DIAYN-style latent skill conditioning to explicitly learn a repertoire. citeturn22view0  

**Ablations:** intrinsic-only vs mixed; anneal intrinsic weight; disable module to verify emergence dependence.

## Evaluation metrics and emergence analysis methods

To make “emergence” claims reproducible, you want metrics that detect (a) new strategies, (b) diversity and specialization, and (c) interaction structure. The goal is to go beyond “population size went up” or “reward increased,” consistent with the concerns raised in multi-agent emergence evaluation. citeturn26search0

### Behavioral and ecological metrics

- **Population ecology:** predator/prey counts, oscillation amplitude and period, extinction events, recovery time after shocks (analogous to your bottleneck analysis). fileciteturn0file0  
- **Energy economics:** per-capita intake, movement cost distributions, inequality (Gini on energy), fraction of time near starvation. fileciteturn0file0  
- **Spatial organization:** territory entropy, clustering coefficients of agent positions, trail network statistics (graph extracted from pheromone gradients). fileciteturn0file0  

### Diversity and skill metrics

- **Genotypic diversity:** weight variance, cosine similarity distributions, species counts under varying speciation thresholds. fileciteturn0file0  
- **Behavior embedding:** represent each agent (or lineage) by a trajectory feature vector; embed with UMAP/t-SNE; cluster and track cluster birth/death over time.  
- **Quality-diversity maps:** if using MAP-Elites, report coverage (% filled bins) and QD-score across behavior descriptors. citeturn22view1  

### Information-theoretic and causal interaction metrics

These are especially important once you add communication and/or coordination tasks.

- **Mutual information between latent skills and states** (DIAYN-style framing) to quantify disentangled skill repertoires. citeturn22view0  
- **Influence / causal effect metrics**: counterfactual influence of one agent’s actions or messages on other agents’ actions, aligned with social-influence-intrinsic-motivation work. citeturn33search5  
- **Communication efficiency:** message entropy, conditional entropy given context, and “bandwidth used vs performance” curves; align with MARL communication survey taxonomies. citeturn33search2turn32view0  

### Phase-shift detection and emergence “events”

Given the staged-emergence framing used in hide-and-seek (distinct strategy phases), adopt explicit changepoint analysis:

- Run **changepoint detection** on time series like: construction rate, predator kill rate, mean trail usage, message entropy, gate usage patterns. citeturn26search0turn11view0  
- Define “emergence events” as detected changepoints that persist across seeds and correlate with qualitative behavior changes.

### Requested charts and visualizations to include in the expanded paper

To make the expanded experiments publication-grade, include:

- Learning/population curves: population size, births/deaths, predator/prey ratios, territory coverage, and per-capita energy over frames. fileciteturn0file0  
- Gate evolution plots: input gate σ trajectories and hidden gate distributions (the paper already makes gate claims; visualize across seeds). fileciteturn0file0  
- Behavior embeddings: UMAP/t-SNE of lineage behaviors over time (colored by era, species, role).  
- Heatmaps: pheromone fields + agent density snapshots at key phases; map-generalization confusion matrix for held-out procedural maps. citeturn23search1turn23search44  
- Influence graphs: directed causal influence network among agents (edge weights = influence). citeturn33search5  
- QD archive plots (if MAP-Elites): coverage + performance heatmaps. citeturn22view1  

A mermaid-style pipeline diagram is also helpful for clarity:

```mermaid
flowchart TD
  A[Environment variants\n(procgen, predation, objects, occlusion)] --> B[Simulation rollout\nGPU kernels]
  B --> C[Logging + feature extraction\n(50-frame stats + trajectories)]
  C --> D[Selection / Learning\n(neuroevolution, QD, PBT, RL, CTDE)]
  D --> E[Population update\n(reproduction, mutation, speciation)]
  E --> B
  C --> F[Emergence analysis\n(changepoints, embeddings, MI/influence)]
  F --> G[Reports + paper figures]
```

## Experimental roadmap with milestones and resource budgets

Budgets below use the paper’s measured throughput as a baseline: **10M frames / 28,977s ≈ 8.05 GPU-hours** on the reported system. fileciteturn0file0 Actual costs scale with environment complexity and whether you add gradient-based learning; therefore each tier is given as a range.

### Milestones

**Milestone: Baseline replication and instrumentation hardening**
- Run 5–10 independent seeds of the *current* environment for 10M frames each.  
- Confirm bottleneck frequency, gate pruning patterns, and scent convergence across seeds. fileciteturn0file0  
- Deliverables: seed-aggregated plots + variance estimates; deterministic replay checks.

**Milestone: Predator–prey activation**
- Implement predation interactions + balancing constraints. fileciteturn0file0  
- Run parameter sweep: aggression cost, attack radius, energy transfer efficiency.  
- Deliverables: predator/prey cycles, strategy markers, extinction regime map.

**Milestone: Partial observability + occlusion**
- Replace nearest-object direction with ray/bin perception and add obstacles.  
- Deliverables: memory reliance metrics, navigation success, emergence event logs.

**Milestone: Persistent objects and construction**
- Add carry/store/build mechanics; implement anti-degeneracy constraints.  
- Deliverables: tool-use proxies (object movement, structure density), phase shifts.

**Milestone: Procedural maps + generalization**
- Introduce map distribution; hold out test maps; quantify zero-shot robustness. citeturn23search1turn23search44  

**Milestone: Open-ended curriculum generation**
- Add PAIRED-like regret-based environment selection or POET-like parallel environment evolution. citeturn23search1turn23search44turn6view0  
- Deliverables: growing difficulty metrics, diversity, and evidence of sustained novelty.

### Resource budgets

Assume baseline 8.05 GPU-hours per 10M frames; apply multipliers from the environment table. fileciteturn0file0

| Scale tier | Typical run plan | Estimated budget (GPU-hours) | Notes |
|---|---|---:|---|
| Small | 10M frames × 5 seeds × 1–2 variants | ~40–130 | Baseline replication + one key mod (e.g., predation) |
| Medium | 50M frames × 8 seeds × 3 variants | ~1,000–4,000 | Needed to observe rare phase shifts and stabilize ecology |
| Large | 200M frames × 12 seeds × 5+ variants + ablations | ~10,000–40,000 | Where open-ended and curriculum effects become visible |

If you add RL training (CTDE/PPO-style) on top of simulation, budgets can increase substantially because backprop + replay/storage become bottlenecks; population-based RL examples emphasize large-scale training infrastructure. citeturn24search1turn26search0turn25search2 A pragmatic compromise is to keep **simulation GPU-native** and do **learning on separate GPUs** (or in mixed precision), or to adopt end-to-end GPU RL patterns used in robotics simulators. citeturn34search3turn34search9

## Prioritized sources and reusable codebases

### Key high-leverage references to cite prominently

- Multi-agent autocurriculum and staged emergence (hide-and-seek tool use). citeturn11view0turn26search0  
- Population-based multi-agent learning producing cooperative behavior (Capture the Flag agents). citeturn25search2turn25search0  
- Open-ended co-evolution of environments and solutions (POET). citeturn6view0  
- Adaptive environment generation via regret (PAIRED / Unsupervised Environment Design). citeturn23search1turn23search44  
- Population-based training for online hyperparameter schedules (PBT). citeturn8view0  
- CTDE foundations for MARL (MADDPG paper). citeturn13view0  
- Intrinsic motivation and unsupervised skill discovery (ICM, RND, DIAYN). citeturn20view0turn20view1turn22view0  
- Diversity/novelty as stepping-stone engines (MAP-Elites; novelty search arguments). citeturn22view1turn27search0  
- Emergent communication & grounded language (and differentiable communication training). citeturn30view0turn32view0turn33search2  
- Influence/causal metrics for coordination. citeturn33search5  

### Practical codebases and simulators to reuse

- **entity["organization","PettingZoo","multi-agent rl env api"]** provides a standardized multi-agent environment API and reference environments, useful if you want to benchmark your emergent behaviors against established MARL tasks or expose your environment with a standard interface. citeturn34search0turn34search10  
- The **entity["organization","Farama Foundation","open-source rl org"]** ecosystem offers aligned single-agent and multi-agent tooling (Gymnasium + PettingZoo family), relevant if you want reproducible baselines and community adoption. citeturn34search6turn34search7  
- **entity["company","NVIDIA","gpu computing company"]**’s Isaac ecosystem illustrates end-to-end GPU simulation patterns (e.g., Isaac Gym / Isaac Lab) that are conceptually similar to your GPU-first Metal pipeline, and can inform how to structure high-throughput multi-agent physics and learning loops. citeturn34search3turn34search2turn34search9  

If you intend to keep your own Metal-based simulator (which is a core contribution), these external codebases are most useful for: (1) standardizing interfaces (PettingZoo API), (2) borrowing evaluation protocols (population-based scoring, zero-shot tests), and (3) validating scaling claims with known GPU-sim RL practices. citeturn34search0turn25search2turn34search9