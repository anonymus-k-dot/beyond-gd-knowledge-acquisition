# Research Attack Plan v0 — Can we change *how* networks learn?

*Version 0 · 2026-10-14 · Status: **plan only**. Nothing has been implemented, run, or demonstrated.*

> **Update 2026-10-18 (recorded 2026-11-28):** the project owner rejected the lead candidate C1 as "just another optimizer" and re-scoped the project to a new *learning mechanism* judged on data efficiency. Nothing in this plan was run. See `PLAN.md` §4.

**Evidence labels used throughout**

| Label | Meaning |
|---|---|
| **[Verified]** | Checked against a primary source (arXiv abstract / paper text / proceedings page) in this session. |
| **[Self-reported]** | A claim by the proposing authors; I found no independent replication. |
| **[Background]** | Established result I am relying on from prior knowledge; not re-fetched this session. Re-check before citing in a paper. |
| **[Hypothesis]** | My conjecture. Not evidence. |

**Limits of the literature search.** I ran targeted web searches and read abstracts plus some full-text extracts on 2026-10-14. This is *not* a systematic review. Wherever this document says "not found", read it as "not found in this search", never "has never been done".

---

## 0. Summary

1. **The gradient is not the waste.** Reverse-mode differentiation returns all *d* partial derivatives for a small constant multiple of one forward pass, whatever the size of *d* (the "cheap gradient principle") [Background]. Methods that use only function values pay a slowdown that grows with the effective dimension, and there are lower bounds proving this [Background]. Gradient-free and backprop-free methods win on hardware, memory, or parallelism. None has shown a win on learning per FLOP for dense pretraining.
2. **The protocol is the waste.** Today's loop is: one noisy gradient, then one small step. The step size is capped by the *sharpest* directions, while most progress happens along *slow* directions. The measurement is then folded into one or two moving averages and thrown away. Training dynamics are stiff, multiscale, and structured in time, and the protocol ignores all three.
3. **Thesis [Hypothesis].** *The gradient should be treated as a measurement, and the update as an inference about the slow dynamics that actually carry learning.* Numerical analysis has decades of methods for stiff, multiscale systems that do not pay the explicit-step stability tax (projective integration, exponential integrators, multigrid). Deep-learning optimizers have not used them systematically.
4. **The bar is high and claims are inflated.** In the most careful comparisons, gains over a *well-tuned* AdamW at ≥1B parameters are about 1.1–1.3× (Wen et al. 2025; AlgoPerf; GPA) [Verified]. Claims of 1.5–2.5× (e.g. SNOO) come with the proposers' own baselines [Verified/Self-reported].
5. **Recommendation.** Make **C1, identified-dynamics projective integration**, the first bet. It learns a reduced model of the training trajectory online, separates slow drift from fast oscillation, and jumps along the slow modes with an error-controlled horizon.
6. **The first experiment is a measurement, not an optimizer.** It is an offline **predictability-ceiling test** on pretraining trajectories. If even predictors fitted with hindsight cannot beat Nesterov-on-pseudo-gradients (SNOO/GPA) by a clear margin, this whole family is capped and we pivot. Cost: ≤48 GPU-hours on the available RTX 5060 Laptop (8 GB). Cheap kill-tests for C2 and C3 reuse the same checkpoints.

---

## A. State of the field

### A.1 Major paradigms

| Paradigm | Representative methods | Best evidence of practical strength | Most consequential unresolved limitation |
|---|---|---|---|
| Diagonal adaptive first-order | SGD+momentum, Adam/AdamW, Adafactor, Lion, Sophia, Schedule-Free | AdamW is still the default. Schedule-Free AdamW won AlgoPerf's self-tuning track, roughly 8–10% over baseline [Verified] | Step size is capped by the sharpest preconditioned direction. History is compressed into 1–2 EMAs. Lion and Sophia lost their gains against a fully-decayed baseline [Verified, No Train No Gain] |
| Matrix preconditioning | K-FAC, Shampoo, SOAP, Muon, Dion | Distributed Shampoo was ~28% faster than NAdamW across 8 AlgoPerf workloads [Verified]. Muon and SOAP were fastest in Wen et al. 2025 [Verified] | Speedup over well-tuned AdamW **falls from ~1.4× at 0.1B to ~1.1× at 1.2B** [Verified]. Moonlight's ~2× claim for Muon [Background, Self-reported] was not reproduced under that study's tuning |
| Classical second-order | Newton, L-BFGS, Hessian-free, natural gradient | Strong in deterministic, low-noise problems | Minibatch noise corrupts curvature and secant estimates. Costly. Little use in LLM pretraining |
| Learned / discovered optimizers | L2L (2016), VeLO (2022), Celo (2025), Celo2 (2026), Lion (program search) | Celo2 claims to beat tuned AdamW and VeLO after 4.5 GPU-h of meta-training, transferring to a GPT-3-scale task [Self-reported; seen via secondary source] | VeLO took ~4000 TPU-months of meta-training and failed beyond ~600M-parameter tasks [Verified via Celo abstract]. Generalizing to long horizons and large models is still the open problem |
| Trajectory extrapolation / outer loops | Lookahead, RNA (2016/18), Koopman/DMD (2020), WNN (2023), NiNo (2025), SNOO (2025), GPA (2025), Extra-Merge (2026), RLVR weight extrapolation (2026) | SNOO: 1.5–2.5× "compute factor" up to 1e23 FLOPs [Self-reported]. GPA: ~9–10% fewer steps than AdamW at 160M, 1B and 8B, and better than single-worker DiLoCo [Verified]. RLVR fine-tuning trajectories are ~rank-1 and can be extrapolated far beyond the observed window [Verified, abstract] | **Reported gains differ by an order of magnitude depending on the baseline.** All use fixed filters and fixed horizons. **No published measurement of how much predictable structure pretraining trajectories contain** (not found) |
| Zeroth-order / evolutionary | SPSA, ES, MeZO, forward gradients, EGGROLL | MeZO fine-tunes LLMs within inference memory [Background]. EGGROLL runs ES at up to 91% of inference throughput and pretrains integer-only RNN LMs [Verified] | Query complexity grows with effective dimension (lower bounds) [Background]. The wins are on hardware and memory, not on learning per FLOP |
| Local / bio-plausible credit assignment | FA, DFA, target prop, equilibrium prop, predictive coding, Forward-Forward, synthetic gradients, NoProp | Removes backward locking and suits analog or neuromorphic hardware. NoProp is competitive on MNIST and CIFAR [Verified] | Fails to match backprop at scale (Bartunov et al. 2018) [Background]. NoProp has no transformer or LM results [Verified] |
| Communication-efficient | Local SGD, DiLoCo, Streaming DiLoCo, DeMo, PowerSGD | Cross-datacenter training works | Crowded and maturing. Only matters when the interconnect is the binding constraint |
| Reorganizing compute across scale, time, data | Growth (Net2Net, LiGO, stacking, HyperCloning), multi-level V-cycle, MG/OPT, data selection (RHO-LOSS, JEST), μP | Multi-level V-cycle: ~20% savings on BERT/GPT-Base and up to 51.6% on BERT-Large [Verified, Self-reported] | Several such methods lost their gains against fully-decayed baselines [Verified, No Train No Gain] |

### A.2 The bar any claim must clear

- Wen et al. (ICLR 2026) compared 10 optimizers with equal tuning. Most claimed 1.4–2× gains disappear, and matrix-optimizer speedups shrink with scale [Verified].
- SNOO's AdamW baseline used **one LR (3e-4) at every scale and weight decay 0.01**. Its gain is a ratio of fitted power laws. Its iteration gains **did not translate to wall-clock on modded-nanogpt** [Verified, from the paper text]. GPA, a later paper from the same Meta group, reports ~10% over AdamW and says it beats single-worker DiLoCo (≈SNOO) [Verified]. *That is a 10–25× discrepancy in claimed benefit for closely related mechanisms, and it is unresolved.*
- In No Train No Gain, the gains of layer stacking, layer dropping, selective backprop, RHO-LOSS, Lion and Sophia vanished against a baseline with a fully-decayed LR [Verified].

**Protocol consequence.** Every comparison in this project uses per-method and per-scale tuning with equal trial budgets, fully-decayed schedules, and both tokens-to-target and wall-clock-to-target.

### A.3 Foundations audit (Directive 1): necessary, engineering, or convention?

| Assumption | Verdict | Why |
|---|---|---|
| Learning must use local derivatives | **Not necessary, but derivatives are by far the cheapest information available** | Cheap gradient principle: ∇f costs a small constant times f, independent of *d* [Background: Griewank & Walther]. Zeroth-order methods suffer dimension-dependent slowdowns, with matching lower bounds in convex settings [Background: Nesterov & Spokoiny 2017; Duchi et al. 2015]. Dropping gradients is a losing trade on GPUs unless effective dimension is tiny (fine-tuning) or backward is physically unavailable (analog or integer hardware) |
| The update is a function of the current gradient (plus EMAs) | **Convention** | Nothing forces it. Adam, Muon and Shampoo already reshape the gradient. History beyond EMAs is discarded because of memory habits, not mathematics |
| One gradient evaluation → one step | **Convention / engineering** | Outer loops (Lookahead, DiLoCo) already break it |
| Step size ≤ ~2 / (largest preconditioned curvature) | **Necessary for explicit one-step methods; not for multistep, implicit or projective schemes** | Edge-of-stability: sharpness self-stabilizes at ~2/η, including for adaptive methods [Background: Cohen et al. 2021, 2022]. Stiff-ODE integrators circumvent the explicit stability limit [Background: Gear & Kevrekidis 2003]. **This is the opening.** |
| Noise floor | **Necessary, within its regime** | In the noise-dominated regime, iterate-averaged SGD is asymptotically statistically efficient [Background: Polyak & Juditsky 1992]. **No optimizer can deliver large asymptotic gains there.** Big gains can only come from the curvature- or drift-limited part of the error, from the large-batch regime, or from changing how data is used |
| Every token gets a full forward+backward; every parameter is updated every step | **Convention** | Data selection and freezing exploit this. Their gains often vanish under fair baselines (above) |
| The model is trained at full resolution throughout | **Convention** | Growth and multigrid exploit this |

The noise-floor row explains why every good optimizer yields 1.1–1.5× rather than 10×. It also says where to look for something larger: the slow, deterministic, stability-limited part of the dynamics.

### A.4 Bottleneck analysis (Directive 4)

| Bottleneck | Magnitude (dense transformer pretraining) | Caused by the optimizer? | Can a new learning rule help? |
|---|---|---|---|
| Forward+backward FLOPs | ≈ 6N FLOPs per token (2N forward, 4N backward); >95% of compute [Background: Kaplan et al. 2020] | Indirectly: the optimizer sets **tokens-to-target** | **Yes. This is the main lever**, since it multiplies compute, energy, and data |
| Backward pass alone | ≈ 2/3 of FLOPs | No | Low expected value. Replacing backprop caps out at ≤3× per token, and alternatives historically lose much more than that in sample efficiency |
| Optimizer arithmetic | AdamW ≈ 10–15 FLOPs/param/step vs 6·B FLOPs/param/step for forward+backward (B = tokens per step): ~10⁻⁵ at B=10⁶ | — | **Not a bottleneck. It is an *unused budget*.** The optimizer could spend about 100× more per step at under 1% overhead, if it stays memory- and communication-friendly |
| Optimizer-state memory | ≈16 bytes/param total for mixed-precision Adam [Background: ZeRO] | Yes | Matters for small hardware. Largely engineered away (8-bit states, Adafactor, Adam-mini, GaLore) or sharded at scale |
| Communication | Data-parallel all-reduce every step | Partly | Only binding over slow links. DiLoCo family is mature and crowded |
| Sequential steps / critical batch size | Beyond B_crit, more chips barely reduce step count. B_crit grows mainly with data size [Verified: Zhang et al. 2024/25] | Yes. Preconditioning raises B_crit [Verified: Zhang et al. 2019 NQM] | **Yes, for wall-clock at frontier scale** |
| Data | Repeating data up to ~4 epochs ≈ fresh data [Background: Muennighoff et al. 2023], so a single pass does not extract all the information | Partly | Medium-high, but largely a data problem |
| Conditioning and instability | Loss spikes, warmup, edge-of-stability | Yes | Medium |
| Hyperparameter tuning | Large hidden cost; μP transfer helps | Yes | Medium |

**Conclusion.** The largest credible lever for a new learning mechanism is **learning progress per forward-backward pass** (tokens-to-target). The second is **progress per sequential step** in the large-batch regime. Both concern what we do *with* each gradient measurement, not how we compute it.

---

## B. The three highest-value opportunities

**O1. Stiffness: timescale separation in training dynamics.**
Progress happens along slow "river" directions. The step size is capped by fast "valley-wall" directions, where preconditioned sharpness is pinned near 2/η. Explicit one-step optimizers pay this stiffness tax at every step.
- *Evidence the structure exists:* central flows predict the time-averaged trajectory at edge-of-stability [Verified]. The river-valley picture explains WSD schedules [Verified]. Extra-Merge finds that merged late-pretraining checkpoints lie along a ~rank-1 linear path [Verified]. RLVR trajectories are ~rank-1 and extrapolable [Verified]. Lookahead, SNOO and GPA all gain something [Verified].
- *Bottleneck:* tokens-to-target.
- *Why it matters:* it applies to every model, composes with any base optimizer, and costs **zero extra gradient evaluations**.

**O2. Redundancy across model scale.**
Under μP, networks of different widths follow nearly width-independent training dynamics early on [Background: Yang et al. 2022]. In the mean-field view, a narrow network is a coarser particle discretization of the same flow [Background: Mei et al. 2018; Chizat & Bach 2018]. The "coarse" part of learning could therefore be done on cheaper models *repeatedly* (multigrid), not just once at initialization (growth).
- *Bottleneck:* FLOPs per unit of progress.

**O3. Wasted parallelism beyond the critical batch.**
Once B > B_crit, extra parallel gradients only shrink noise that is already small. Those same evaluations could instead *measure geometry*, namely curvature in the sharp subspace that caps the step size.
- *Bottleneck:* sequential steps and wall-clock at frontier scale.

---

## C. Three candidate mechanisms

### C1 — Identified-Dynamics Projective Integration (IDPI) *(working name; the name is not the contribution)*

**Information used.** Snapshots of the recent iterate sequence θ_{t−K..t} produced by any base optimizer (AdamW, Muon), plus held-out loss values. This is the temporal structure of training, and it costs no extra gradients to observe.

**Model of the dynamics [Hypothesis, standard linearization].** Use river coordinates *u* (slow) and valley coordinates *v* (fast). Under a preconditioned base step:

$$v_{t+1} \approx (I - \eta P H_v)\,v_t + \text{noise},\qquad u_{t+1} \approx u_t - \eta P \nabla \ell(u_t) + \text{noise}.$$

- Fast modes have iteration eigenvalues spread over (−1, 1). At edge-of-stability they sit near −1, oscillating across the valley.
- Slow modes have eigenvalues ≈ 1, i.e. drift.
- An explicit method needs ~1/(ηλ_slow) steps for the slow modes because η is set by λ_fast. That is the stiffness tax.

**Algorithm sketch** (applied per parameter block, e.g. per layer matrix):

1. **Base phase.** Run the base optimizer for K steps and keep m+1 snapshots x_0..x_m at spacing s (m ≈ 8–16).
2. **Reduce.** Form differences d_j = x_{j+1} − x_j and the Gram matrix G = DᵀD (m×m). The POD basis is U_r = D W_r Σ_r⁻¹ from G's eigendecomposition. Reduced coordinates z_j = U_rᵀ d_j are computed from G alone.
3. **Identify.** Fit the *difference dynamics* z_{j+1} ≈ Ã z_j by ridge least squares. Modeling differences rather than states keeps drift well-posed: a constant drift appears as eigenvalue 1, with no fixed point required. Eigendecompose Ã = ΨΛΨ⁻¹.
4. **Separate.** Mark a mode slow if |λ−1| ≤ δ. Mark it fast or oscillatory if Re λ < 0, or if |λ| is small.
5. **Project.** Over n = H/s snapshot intervals:
   $$\hat{x}_{m+n} = \bar{x}^{\text{fast}}_m + U_r \Psi_S\,\mathrm{diag}\!\Big(\textstyle\sum_{k=1}^{n}\lambda_i^k\Big)\,(\Psi^{-1} z_{m-1})_S$$
   Here x̄^fast_m replaces the fast-mode component of the current point with its window average, which projects onto the valley floor. The sum advances only the slow modes S. For λ=1 the sum is n (linear drift). For λ=1−ε it saturates (a decelerating river).
6. **Error control**, as in adaptive ODE solvers. Fit on snapshots 0..m−q, predict the held-back q, and measure relative error e_q. Assume growth e(n) ≈ e_q (n/q)^p with p≈2 (curvature of the slow manifold). Pick the largest n with e(n) ≤ tol.
7. **Accept or reject.** Run one forward pass on a held-out batch at x̂, costing ~⅓ of a training step. Accept if the loss is no worse than the valley-floor estimate at x_m; otherwise halve n.
8. **Re-equilibrate.** Keep Adam's v and rescale m. Take r relaxation steps (r ≪ n·s).

**Special cases (why this is a family, not a paradigm):**
- EMA, LAWA and GPA/Schedule-Free are fixed low-pass filters.
- Lookahead is a fixed first-order filter with α ≤ 1.
- SNOO is a fixed second-order filter (Nesterov) on K-step pseudo-gradients.
- Extra-Merge and RLVR extrapolation are rank-1 linear drift with a hand-picked horizon.
- RNA and Anderson extrapolate to a *fixed point* (H = ∞), which assumes a convergent contraction. They break when there is non-convergent drift.

**IDPI's only possible structural advantage** is that it *identifies* the spectral content per block and per phase, and *chooses the horizon* from measured error. **If trajectory dynamics are roughly stationary across training and blocks, a well-tuned fixed filter is near-optimal and IDPI gains nothing.** Exp-0 tests exactly this.

**Cost accounting**

| Item | Cost |
|---|---|
| Extra gradient evaluations | 0 (plus r relaxation steps and ~⅓ step for accept/reject, per cycle) |
| Arithmetic | Incremental Gram update ≈ m·N FLOPs per snapshot; projection ≈ r·N. Negligible against 6N·B |
| Memory | m parameter-sized snapshots. At 1B params, m=16, bf16: 32 GB *total*, fine when sharded across FSDP ranks. A memory-light variant identifies dynamics from a **bank of 3–5 EMAs at different timescales** (O(cN) memory) |
| Distributed | Everything is elementwise or an inner product. Each shard computes a partial G; only m×m scalars are all-reduced |
| Stability risks | Extrapolating into high-curvature regions (handled by accept/reject and fast-mode filtering); noise amplification from small singular values (handled by ridge and rank truncation); stale optimizer moments |

**Upper-bound reasoning [Hypothesis].** On a noiseless stiff quadratic, exact slow-mode identification makes cost ~K + r instead of ~κ steps, which is Krylov-like acceleration. Noise caps the usable horizon: drift-estimate error ~ σ/√(K·B) times the horizon. So **the predicted gain should grow with batch size relative to the gradient-noise scale B_noise.** That is a mechanistic prediction which Exp-0 can check.

**Closest existing methods:** Lookahead; SNOO / single-worker DiLoCo; GPA; Schedule-Free; RNA / online RNA; Koopman/DMD acceleration (Dogra & Redman 2020; Tano et al. 2020); WNN and NiNo; Extra-Merge; RLVR weight extrapolation; projective integration (numerical analysis).

**Key uncertainty.** Do pretraining trajectories contain predictable slow structure **beyond what fixed linear filters already extract**, over horizons long enough (n·s ≫ K + r) to matter?

---

### C2 — Width-Multigrid with Full-Approximation-Scheme corrections (WMG-FAS)

**Information used.** The fine model restricted to a coarse model (neuron clusters), plus the fine gradient restricted to the coarse space. This is structure across model scale.

**Mechanism.**
- **Restriction R.** Cluster the neurons of each MLP hidden layer into groups of r, e.g. by greedy cosine matching of incoming weights. Coarse incoming weights are the group *mean*; coarse outgoing weights are the group *sum*. This preserves the function exactly when group members are identical.
- **Prolongation P.** Copy coarse corrections back to the group members, with outgoing corrections divided by r.
- **Gradient restriction** R_g = Pᵀ, which is adjoint-consistent.
- **FAS / MG-OPT coarse problem** [Background: Brandt 1977; Nash 2000]:
  $$\min_y\; f_c(y) - \langle \tau, y\rangle,\qquad \tau = \nabla f_c(R\theta) - P^{\top}\nabla f(\theta).$$
  At y₀ = Rθ the coarse gradient equals the restricted fine gradient (first-order coherence). Without τ, the coarse model simply optimizes its own objective and drifts away from what the fine model needs.
- **V-cycle:**
  1. ν₁ fine smoothing steps.
  2. Restrict to the coarse model.
  3. m coarse steps.
  4. Prolongate: e = P(y_m − y₀).
  5. Line search: θ ← θ + αe, costing 1–2 forward passes.
  6. ν₂ fine smoothing steps.
  
  Recurse for W-cycles.
- **FLOP ratio.** Coarsening only the MLP hidden width reduces MLP FLOPs by r. Coarsening the residual width d as well gives ~r² on all matmuls but is far more invasive.

**Why it might work [Hypothesis].**
- μP width-consistency.
- Mean-field view: the coherent motion of a neuron cluster is the "smooth error" a coarse grid can fix, and fine smoothing handles variation within clusters.

**Why it might fail [Hypothesis].** After symmetry breaking, neurons within a cluster decorrelate. Coarse corrections then lose value, and WMG-FAS degenerates to *growth*, which is already known. That would match growth methods helping mainly at initialization.

**Costs.** Coarse steps cost ~1/r (hidden-only) to ~1/r² (full width) of a fine step. Restriction and prolongation are O(N). Clustering is occasional. The coarse model and its optimizer state add ~N/r.

**Closest existing methods:** MG/OPT (Nash 2000); stochastic MG/OPT with a *depth* hierarchy for ResNets (Kopaničáková et al. 2021) [Verified]; the multi-level transformer V-cycle (Zou et al., ICLR 2024), which has no FAS correction and is mostly a coarse warm start [Verified]; growth (Net2Net, LiGO, stacking, HyperCloning).

**Key uncertainty.** Does the coarse-correction efficiency ρ(t) stay above 1 after the first ~10% of training?

---

### C3 — Probe-Parallel Sharp-Subspace Deflation (PPSD)

**Information used.** Gradients evaluated at designed nearby points **on the same minibatch** (common random numbers). In one parallel round these measure Hessian-vector products, using parallel capacity that is wasted beyond B_crit.

**Mechanism.**
- Track k directions V ≈ the top eigenvectors of the preconditioned Hessian, with k ≈ 4–32.
- Worker group 0 computes g = ∇f_B(θ). Group i computes g_i = ∇f_B(θ + εv_i) on the **same** batch B.
- Then y_i = (g_i − g)/ε ≈ H v_i. Data noise largely cancels because the batch is shared.
- **Rayleigh–Ritz.** T = sym(VᵀY) is k×k. Eigendecompose it to get (U, Λ), then refresh V ← orth(Y), which is subspace iteration.
- **Deflated update:**
  $$\theta \leftarrow \theta - U(\Lambda+\delta I)^{-1}U^{\top} g \;-\; \eta'\,(I-UU^{\top})\,P g,\qquad \eta' < 2/\lambda_{k+1}\ \text{instead of}\ 2/\lambda_1.$$
- **Potential gain:** about λ₁/λ_{k+1} in effective step size for the bulk directions, but only in the low-noise (large-batch) regime.

**Costs.**
- Splitting P workers into k+1 groups means each group's batch is smaller. Beyond B_crit this costs little progress, *by the definition of B_crit*.
- Memory: k parameter-sized vectors.
- Communication: k extra vector all-reduces.

**Closest existing methods:** Krylov Subspace Descent (Vinyals & Povey 2012) [Verified]; Hessian-free (Martens 2010); randomized subspace Newton (Gower et al. 2019); large-batch K-FAC; SAM (one perturbed gradient); EoS self-stabilization theory (Damian et al. 2023).

**Key uncertainties.**
1. Does the Adam- or Muon-preconditioned Hessian have a large, persistent outlier gap λ₁/λ_{k+1} for small k?
2. **Whack-a-mole risk:** progressive sharpening may simply push λ_{k+1} up to 2/η', making any gain transient.

---

## D. Novelty assessment

### D.1 Research comparison (Directive 5 format)

| Existing method | Central mechanism | Computational advantage | Limitations | Proposed alternative | Precise technical difference | Evidence required |
|---|---|---|---|---|---|---|
| Lookahead (Zhang et al. 2019) | K fast steps, then interpolate slow weights (α ≤ 1) | ~free | Interpolation only; fixed α | C1 | Extrapolates along *identified* slow modes; adaptive horizon | IDPI beats Lookahead with α > 1 under equal tuning |
| SNOO / single-worker DiLoCo (Kallusky et al. 2025) [Verified] | Nesterov momentum on K-step pseudo-gradients | One buffer plus slow weights | Fixed 2nd-order filter. Joint (K, η, μ) tuning is sensitive. Benefit claims conflict with GPA | C1 | Filter coefficients identified per block and per phase; horizon set by error control | S_IDPI ≥ 1.25 × S_SNOO (Exp-0), then the same online |
| GPA (Defazio et al. 2025) [Verified]; Schedule-Free; EMA/LAWA | Smooth averaging of iterates (low-pass filter) | ~free | Denoises; does not extrapolate | C1 | Advances the slow modes forward in time instead of only averaging | Must beat pure averaging under the cooldown-matched metric |
| RNA / online RNA (Scieur et al. 2016/2018) [Verified]; Anderson acceleration | Extrapolate iterates to the fixed point via regularized least squares on differences | Small | Assumes a convergent contraction. Drift (λ≈1) makes limit extrapolation ill-posed. Modest ImageNet gains (−0.8% top-1 error) | C1 | Finite-horizon integration of non-convergent drift, with fast-mode filtering | Show RNA-style limit extrapolation fails where IDPI succeeds |
| Koopman/DMD training (Dogra & Redman 2020; Tano et al. 2020) [Verified] | Identify a linear operator from weight snapshots, then predict ahead | ">10× faster" on small fully-connected nets over short spans [Self-reported] | Small MLPs, short spans, no modern baselines | C1 | Difference dynamics, mode separation, error control, per-block, in-loop with a modern base optimizer | LM pretraining against tuned AdamW, Muon, SNOO, GPA |
| WNN (Jang et al. 2023), NiNo (Knyazev et al. 2025) [Verified] | Meta-learned weight nowcaster (NiNo uses a GNN over the neuron graph) | NiNo: up to ~50% fewer steps [Self-reported] | Needs a meta-training set of checkpoints. Transformer connectivity is hard to model | C1 | No meta-training; online system identification | Compare with released NiNo where architecture-compatible |
| RLVR weight extrapolation (2026), Extra-Merge (2026) [Verified] | Rank-1 linear drift extrapolation, post hoc | Free | RL post-training or late pretraining only; hand-picked horizon | C1 | In-loop, multi-mode, adaptive horizon, across all of training | Exp-0 at all training phases |
| MG/OPT (Nash 2000); sMG/OPT (Kopaničáková et al. 2021) [Verified] | Multilevel optimization with FAS-corrected coarse problems | Coarse steps are cheap | Depth hierarchies on ResNets; not transformers or width | C2 | Width coarsening via neuron clustering, μP-consistent operators, transformer LMs | ρ(t) > 1 after early training |
| Multi-level transformer framework (Zou et al. 2024) [Verified] | Coalesce → train small → de-coalesce + interpolate | ~20% on BERT/GPT-Base [Self-reported] | Essentially one V-cycle at the start; no FAS correction | C2 | Repeated FAS-consistent V-cycles throughout training | Beat growth-only baselines at matched FLOPs |
| Krylov Subspace Descent (Vinyals & Povey 2012) [Verified]; Hessian-free | Sequential HVPs build a subspace; optimize within it | Uses curvature | Sequential HVPs; noise | C3 | Parallel finite-difference probes with common random numbers; deflation aimed at the EoS stability limit | Steps-to-target beyond B_crit at equal FLOPs per step |

### D.2 Classification (Directive 5 categories)

**None of the three candidates is category 1 ("entirely new").** I will not pretend otherwise.

- **C1:** Category **2** (existing idea applied in a genuinely new way) *if* Exp-0 shows identified models clearly beat fixed filters. Otherwise category **3** at best. The **predictability-ceiling measurement** itself was not found in this search (category 5 pending a deeper search), and it would be useful on its own given the 10% vs 150% discrepancy in the literature.
- **C2:** Category **5 → 2**. FAS width-multigrid with repeated V-cycles for transformer LMs was not found. Its ingredients are all known.
- **C3:** Category **3** (incremental relative to subspace second-order methods), plus a category-5 *regime* claim: reallocating parallelism beyond B_crit from variance reduction to measuring geometry.

**Established knowledge:** cheap gradient principle; zeroth-order lower bounds; Polyak–Juditsky; edge-of-stability; critical batch size scaling with data; the benchmark results in A.1/A.2.

**Speculative:** that exploitable stiffness remains after preconditioning; that coarse corrections persist; that the deflation gap exists and persists.

---

## E. Falsifiable hypotheses (for the recommended candidate, C1)

**Definitions.**
- L_cd(θ) is the validation loss after a fixed c-step linear LR cooldown from θ. It is used for *every* point, baseline and predicted alike, so that "denoising" is not mistaken for "progress".
- For a jump made at time t: s* is the number of baseline steps after t needed to reach L_cd of the predicted point (after r relaxation steps).
- Cycle speedup: S = (K + s*) / (K + r + c_eval), where c_eval is the accept/reject cost in step units.

**Hypotheses.**
- **H1 (ceiling).** In decoder-only LM pretraining (≈5M and ≈25M non-embedding parameters; AdamW tuned per scale; WSD schedule), during the stable phase, some predictor that uses only the past K ≤ 500 steps achieves **median S ≥ 1.5**. Hyperparameters are selected on seed 0 and evaluated on seeds 1–2, and the lower 95% bootstrap bound must be ≥ 1.3.
- **H1-novelty.** S_IDPI ≥ 1.25 × max(S_EMA, S_Lookahead(α≤3), S_SNOO, S_rank-1-drift), with every predictor tuned on the same budget.
- **H1-mechanism.** S increases with B/B_noise, tested at 2 batch sizes. If S is flat in B/B_noise, the stiffness explanation is wrong even if gains exist.

**Later (only if H1 passes).**
- **H2.** Online IDPI wrapped around AdamW reaches target validation loss with **≥1.3× fewer tokens and ≥1.2× less wall-clock** than tuned AdamW.
- It also needs **≥1.15× fewer tokens than tuned SNOO and GPA**, at 3 scales (≈20M, 60M, 150M), with the advantage *not shrinking* with scale, and with no loss in downstream or validation quality at matched loss.
- It must compose with Muon, giving gains on top of Muon.

---

## F. The decisive first experiment — Exp-0: "Trajectory Predictability Ceiling"

**Why it is decisive.** Hindsight-tuned predictors give an **upper bound** on what any online version of the same predictor class can achieve. If the upper bound fails, the online optimizer must fail. The experiment also tests the novelty margin over SNOO and GPA directly, before any optimizer engineering.

### F.1 Stages

**0a — Pipeline validation on synthetics (≈2 GPU-h).**
- *Positive control:* a noisy quadratic with a 4-decade spectrum plus a curved high-dimensional river valley. Known stiffness, so predictability must be detected.
- *Negative control:* a pure noise random walk on a flat landscape. Must yield S ≈ 1.
- *Denoise-only control:* a landscape where averaging helps but no drift exists. Extrapolation must not be credited.
- If 0a fails, fix the pipeline before touching neural networks.

**0b — LM pretraining trajectories (main run).**
- *Models:* GPT-2-style decoder (pre-LN, tied embeddings, context 256). Two sizes: ≈5M non-embedding (d=256, L=6) and ≈25M non-embedding (d=512, L=8).
- *Data:* FineWeb-Edu sample, ~0.3–0.6B tokens. **I will ask before downloading** (≈1–3 GB).
- *Tokenizer:* GPT-2 BPE, or an 8k BPE if embeddings dominate the parameter count.
- *Baselines to record:* AdamW with LR × WD tuned at the small scale (3×3 short sweep) and a 3-point LR re-sweep at the larger scale; WSD schedule; 3 seeds per size.
- *Checkpoint capture:* at 12 anchor times spread over the stable phase, keep a ring buffer of m=16 snapshots (spacing s) plus optimizer state, in CPU RAM. L_cd is recorded along the baseline at ~40 points.

### F.2 Predictors compared (all hindsight-tuned on seed 0)

| ID | Predictor | Role |
|---|---|---|
| P0 | No jump | S ≡ 1 reference |
| P1 | EMA / LAWA of the window | Denoise-only control |
| P2 | Lookahead with α ∈ {0.5…3} | Fixed first-order filter |
| P3 | SNOO-style Nesterov on K-step pseudo-gradients (η_out, μ tuned) | Strongest known fixed filter |
| P4 | Rank-1 linear drift with horizon H | RELEX / Extra-Merge-style |
| P5 | **IDPI**: difference-DMD, rank r ∈ {2,4,8,16}, slow/fast separation, error-controlled H | Candidate |
| P5-fit | In-sample DMD fit over [t−K, t+H] | Diagnostic: is the trajectory linear-low-rank on that horizon *at all*? |

### F.3 Metrics

- **Primary:** s*, S (median over anchors, bootstrap CI).
- **Secondary:**
  - raw validation loss at x̂;
  - the relaxation cost r needed to return within ε of the baseline-quality manifold;
  - prediction error split into slow and fast components;
  - eigenvalue spectrum of Ã and the share of energy in slow modes;
  - cosine between predicted drift and realized displacement.
- **Regime diagnostics:** gradient noise scale B_noise over training, and top preconditioned sharpness (to confirm edge-of-stability).
- **Proxy check:** Spearman correlation between L_cd and a cheap EMA-projected loss at 4 anchors. If ≥ 0.9, use the proxy for the bulk of the sweeps.

### F.4 Pre-registered decision rules

| Outcome | Condition | Action |
|---|---|---|
| **PROCEED** | Median S_P5 ≥ 1.5, CI lower bound ≥ 1.3, **and** S_P5 ≥ 1.25 × max(S_P1..P4), on held-out seeds, at both sizes | Build online IDPI (Phase 1) |
| **SIMPLIFY** | max over P1–P5 of S ≥ 1.3, but P5 does not beat fixed filters by 25% | Drop identification. The contribution becomes the ceiling measurement plus the best fixed filter, written up honestly as incremental |
| **KILL C1** | max S over deployable predictors < 1.15 at both sizes with a flat or declining trend; **or** gains vanish under the cooldown-matched metric (i.e. P1 averaging explains them); **or** r > 0.5·s* wherever S > 1.3 | Record the negative result; pivot to whichever of C2 or C3 survived its kill-test |
| **AMBIGUOUS** | S grows from small to larger size but stays below threshold | One ~150M-parameter run on rented compute before deciding. Scale can change conclusions (SNOO claims gains grow with scale) |

**Known approximation.** The offline test assumes base steps after a jump progress like baseline steps. The online test in Phase 1 checks this directly.

### F.5 Kill-tests for C2 and C3, reusing the same checkpoints

- **C2 (≈4 GPU-h).** At 6 checkpoints of the larger model:
  - coarsen the MLP hidden width by r=2 (cosine-matched pairing);
  - compute τ; run m ∈ {10, 50, 200} coarse steps; prolongate; line-search α ∈ {0.25, 0.5, 1, 2};
  - measure ρ = (loss decrease per FLOP of the coarse correction) / (loss decrease per FLOP of fine steps);
  - controls: no τ, and random pairing.
  - **Kill** if ρ < 1 at every checkpoint after 10% of training.
- **C3 (≈3 GPU-h).** At the same checkpoints:
  - run Lanczos (k=32–64, HVPs on a fixed large batch) on P^{1/2}HP^{1/2}, where P is Adam's diagonal;
  - **kill** if λ₁/λ₁₇ < 2 at most checkpoints, since deflating 16 directions would then buy under 2× step size;
  - if the gap exists, run deflated training for 2k steps at η' = η·λ₁/λ_{k+1} and watch whether progressive sharpening closes the gap.

### F.6 Compute budget

- Total ≤ **48 GPU-hours** on the RTX 5060 Laptop (8 GB), hard stop at 72.
- Rough split: baselines and tuning ~16 h; forks and predictor sweeps ~20 h; C2 and C3 kill-tests ~7 h; synthetics ~2 h; slack ~3 h.
- If a laptop GPU throttles, the budget is in GPU-hours, not wall-clock.

---

## G. Ranking and recommendation

Scores are 1–5 and are my judgment [Hypothesis]:

| Criterion | C1 IDPI | C2 WMG-FAS | C3 PPSD |
|---|---|---|---|
| Impact if it works | 4: multiplies tokens-to-target; composes with any optimizer; zero extra gradients | 4: could cut FLOPs per unit of progress by multiples | 3: wall-clock only, and only at frontier scale |
| Technical plausibility | 3: strong hints (SNOO, GPA, Extra-Merge, RLVR, central flows), but careful comparisons show ~10% | 2: the symmetry-breaking argument predicts decay | 2.5: preconditioners may flatten outliers; whack-a-mole risk |
| Novelty | 2.5: crowded family; the gap is identification, adaptivity, and the ceiling | 3 | 2 |
| Feasibility of the first test | 5: offline, on this laptop | 3.5: operators need care | 4 for the spectrum; low for a true large-batch test on this hardware |
| Value if it fails | 4: a ceiling measurement settles a 10×-disputed question | 3 | 3 |

**Recommendation: C1 first, with C2 and C3 kill-tests on the same checkpoints.**

C1 has the highest expected information per GPU-hour. It targets the main lever (tokens-to-target). It is falsifiable offline in days. And its negative outcome is publishable and useful.

**Why not the more radical directions?**
- **Gradient-free:** an information-theoretic disadvantage that grows with effective dimension.
- **Backprop-free / local rules:** at most ~3× per token, and a long record of larger losses in sample efficiency.
- **Learned optimizers:** Celo2 is worth watching, but meta-generalization research needs compute far beyond one laptop and is already pursued by well-resourced teams.

These would be the right choice only if the goal shifted to different hardware (analog, integer, memory-starved), which is a legitimate but different project.

**Subjective priors**, stated so the bets are explicit [Hypothesis]:
- P(Exp-0 → PROCEED) ≈ 20–30%.
- P(C1 eventually ≥1.3× tokens-to-target vs tuned baselines at ~1B) ≈ 10%.
- P(≥3×) ≲ 3%.

These are low on purpose. The plan is built so that most outcomes still produce a real result.

**What would change the recommendation.** If Exp-0 kills C1 and the C2 kill-test shows persistent ρ ≥ 1.5, switch to C2. If both die, go back to opportunity O3 with rented large-batch compute, or reconsider data-use protocols (multi-epoch information extraction).

### G.1 Adversarial review of my own recommendation

- **Strongest argument against C1.** GPA and SNOO already exploit trajectory structure. GPA's ~10% at 8B suggests the exploitable remainder is small. Polyak–Juditsky says the noise-limited part cannot be beaten.
- **Explanation that could make an apparent gain vanish.** Extrapolating by α×K steps along the drift may just be *a larger LR in slow directions*. *Control:* the baseline at higher LR (with matched decay) must fail or do worse, which is what stiffness predicts. If a plain LR increase matches IDPI, the mechanism claim is false.
- **Unfair-baseline traps to avoid:** a fixed LR across scales, WD left at 0.01, schedules that are not fully decayed, and comparing in steps instead of tokens or wall-clock.
- **Cost that could kill it at scale:** snapshot memory. Mitigations are sharding and the EMA-filter-bank variant, and both must be measured, not assumed.
- **Small-scale illusion:** 5–25M-parameter results may not transfer, as Wen et al. show for optimizers. Exp-0 can *kill* cheaply but cannot *confirm* at scale. Confirmation needs Phase 3.

---

## H. Long-term roadmap

| Phase | Content | Gate (pre-registered before running) | Compute |
|---|---|---|---|
| **0** (week 1) | Infrastructure, Exp-0a/0b, C2 and C3 kill-tests | G0 = the F.4 decision rules | ≤48 GPU-h (laptop) |
| **1** (weeks 2–4) | Online IDPI as a `torch.optim`-compatible wrapper around any base optimizer. Unit tests: recovers known eigenvalues on linear GD; projection equals the analytic λ^H; exact on stiff quadratics. Directive-9 ladder: convex → ill-conditioned → non-convex benchmarks, each with predefined success criteria (e.g. gradient-evaluation savings on stiff quadratics within 20% of the spectral-gap prediction) | G1: online version keeps ≥70% of the offline ceiling gain | ~40 GPU-h |
| **2** (weeks 4–8) | Small-scale neural-network benchmarks: GPT at ≈10M, 40M, 120M on FineWeb-Edu, plus a second modality (CIFAR-10 ResNet speedrun-style). Baselines: AdamW, Muon, Schedule-Free AdamW, SNOO, GPA, Lookahead, EMA, each given equal HP-trial budgets. ≥3 seeds with bootstrap CIs. HP-sensitivity sweeps. Ablations: no mode separation, fixed horizon, no relaxation, no accept/reject | G2: ≥1.2× tokens-to-target vs the best tuned baseline at all 3 scales, with a non-decreasing trend; wall-clock gain ≥1.1× | ~150 GPU-h (laptop plus some rented) |
| **3** (months 2–4) | Scale validation on rented 8×H100 (budget on the order of a few thousand USD; to be confirmed with you): 350M–1.3B parameters, Chinchilla and overtrained budgets. modded-nanogpt as a hostile wall-clock benchmark. FSDP implementation. **AlgoPerf submission** as an independent standardized evaluation | G3: advantage persists at 1B within CIs | rented |
| **4** (parallel) | Theory: closed-form S on noisy stiff quadratics as a function of spectrum, noise, K and H; slow-manifold (Fenichel-type) analysis for smooth non-convex problems; error-control guarantees; and a precise statement of the gap wherever a proof is missing | — | — |
| **5** | Release code, configs, raw logs and preregistrations; invite independent replication; write the paper | — | — |

**Publication paths.**
- *Success:* a method paper (G2/G3 passed).
- *Partial:* a ceiling-measurement plus best-fixed-filter paper that resolves the SNOO-vs-GPA discrepancy.
- *Failure:* a negative-result and measurement paper ("pretraining trajectories are/aren't predictable beyond X").

All three are publishable. The negative one is not a consolation prize: it tells the field where *not* to look.

**Repository layout (Directive 9)**

```
docs/          plans, preregistrations, decision log (this file)
src/lalgo/     core algorithm(s) — empty until G0 passes
src/baselines/ tuned baseline wrappers
src/infra/     training loop, logging, snapshot capture
benchmarks/    synthetic objectives, data preparation
configs/       one YAML per experiment
experiments/   runnable scripts (exp0a, exp0b, c2_kill, c3_kill)
results/       append-only raw logs + analysis; failed runs kept
tests/
```

---

## References

**Verified this session**

- Kallusky et al., *SNOO: Step-K Nesterov Outer Optimizer* (2025) — https://arxiv.org/abs/2510.15830
- Defazio et al., *Smoothing DiLoCo with Primal Averaging (GPA)* (2025) — https://arxiv.org/abs/2512.17131
- Wen et al., *Fantastic Pretraining Optimizers and Where to Find Them* (ICLR 2026) — https://arxiv.org/abs/2509.02046
- Kasimbeg et al., *Accelerating Neural Network Training: An Analysis of the AlgoPerf Competition* (ICLR 2025) — https://arxiv.org/abs/2502.15015
- Kaddour et al., *No Train No Gain* (NeurIPS 2023) — https://arxiv.org/abs/2307.06440
- Jang et al., *Learning to Boost Training by Periodic Nowcasting Near Future Weights* (ICML 2023) — https://proceedings.mlr.press/v202/jang23b.html
- Knyazev et al., *Accelerating Training with Neuron Interaction and Nowcasting Networks* (ICLR 2025) — https://arxiv.org/abs/2409.04434
- Cohen et al., *Understanding Optimization in Deep Learning with Central Flows* — https://arxiv.org/abs/2410.24206
- Wen et al., *Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective* (ICLR 2025) — https://arxiv.org/abs/2410.05192
- *Extra-Merge: Tracing the Rank-1 Subspace of Model Merging in LM Pre-Training* (2026) — https://arxiv.org/abs/2605.26484
- *Linear Dynamics in the RLVR Training of LLMs* (2026) — https://arxiv.org/abs/2601.04537; *You Only Need Minimal RLVR Training: Extrapolating LLMs via Rank-1 Trajectories* (NeurIPS 2026) — https://neurips.cc/virtual/2026/poster/154227
- Dogra & Redman, *Optimizing Neural Networks via Koopman Operator Theory* (NeurIPS 2020) — https://proceedings.neurips.cc/paper/2020/hash/169806bb68ccbf5e6f96ddc60c40a044-Abstract.html
- Tano et al., *Accelerating Training in ANNs with Dynamic Mode Decomposition* (2020) — https://arxiv.org/abs/2006.14371
- Scieur et al., *Nonlinear Acceleration of Deep Neural Networks* / *Online RNA* (2018) — https://arxiv.org/abs/1806.00370, https://arxiv.org/abs/1805.09639
- Zou et al., *A Multi-Level Framework for Accelerating Training Transformer Models* (ICLR 2024) — https://arxiv.org/abs/2404.07999
- Kopaničáková et al., *Training of Deep Residual Networks with Stochastic MG/OPT* (2021) — https://arxiv.org/abs/2108.04052
- Vinyals & Povey, *Krylov Subspace Descent for Deep Learning* (2012) — https://arxiv.org/abs/1111.4259
- Gur-Ari et al., *Gradient Descent Happens in a Tiny Subspace* (2018) — https://arxiv.org/abs/1812.04754
- Li et al., *Low Dimensional Trajectory Hypothesis is True* (2021) — https://arxiv.org/abs/2103.11154
- Zhang et al., *Which Algorithmic Choices Matter at Which Batch Sizes? (NQM)* (NeurIPS 2019) — https://arxiv.org/abs/1907.04164
- Zhang et al., *How Does Critical Batch Size Scale in Pre-training?* (2024) — https://arxiv.org/abs/2410.21676
- Moudgil et al., *Celo: Training Versatile Learned Optimizers on a Compute Diet* (TMLR 2025) — https://arxiv.org/abs/2501.12670; *Celo2* (2026) — https://arxiv.org/abs/2602.19142 (claims seen via secondary source)
- Sarkar et al., *Evolution Strategies at the Hyperscale (EGGROLL)* (2025) — https://arxiv.org/abs/2511.16652
- Li, Teh & Pascanu, *NoProp* (2025) — https://arxiv.org/abs/2503.24322
- Khaled et al., *Understanding Outer Optimizers in Local SGD* (NeurIPS 2025) — https://arxiv.org/abs/2509.10439
- *From Inner Randomness to Outer Stability* (NeurIPS 2026) — https://neurips.cc/virtual/2026/161503
- Fahrenkopf, Schneider & Ydstie, *Projective Integration with Adaptive Horizon and Error Control* (AIChE 2013) — https://aiche.org/conferences/aiche-annual-meeting/2013/proceeding/paper/613h-projective-integration-adaptive-horizon-and-error-control-1

**Background (not re-fetched; verify before citing)**

- Griewank & Walther, *Evaluating Derivatives* (2008)
- Nesterov & Spokoiny, *Random Gradient-Free Minimization of Convex Functions* (FoCM 2017)
- Duchi et al., *Optimal Rates for Zero-Order Convex Optimization* (IEEE TIT 2015)
- Polyak & Juditsky, *Acceleration of Stochastic Approximation by Averaging* (1992)
- Cohen et al., *Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability* (ICLR 2021); *Adaptive Gradient Methods at the Edge of Stability* (2022)
- Damian, Nichani & Lee, *Self-Stabilization* (ICLR 2023)
- Gear & Kevrekidis, *Projective Methods for Stiff Differential Equations* (SIAM J. Sci. Comput. 2003)
- Brandt (1977), multigrid / FAS; Nash, *A Multigrid Approach to Discretized Optimization Problems* (2000)
- Kaplan et al. (2020), scaling laws; Rajbhandari et al. (2020), ZeRO; Muennighoff et al. (2023), data-constrained scaling
- McCandlish et al., *An Empirical Model of Large-Batch Training* (2018)
- Yang et al., *Tensor Programs V (μP)* (2022); Mei, Montanari & Nguyen (2018); Chizat & Bach (2018)
- Zhang et al., *Lookahead Optimizer* (2019); Defazio et al., *The Road Less Scheduled* (2024); Liu et al., *Muon is Scalable for LLM Training* (2025)
- Malladi et al., *MeZO* (2023); Bartunov et al., *Assessing the Scalability of Biologically-Motivated Deep Learning Algorithms* (2018)
- Martens, *Hessian-free Optimization* (2010); Gower et al., *RSN: Randomized Subspace Newton* (2019)
