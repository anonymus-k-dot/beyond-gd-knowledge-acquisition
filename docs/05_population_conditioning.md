# Learning by Population Conditioning (LPC)

*Version 0 · 2026-10-19 · written before any code or run for this mechanism.*

*Rule for this document: §1–§4 (mechanism, math, assumptions, pre-registration) were written before the experiment and before any prior-art search for this mechanism. Results go in §5, and the prior-art audit in §6, which is used only to detect duplication.*

## 1. What the earlier failures have in common

| Failure (docs/03, docs/04) | What the update did |
|---|---|
| Poor generalization (WTC, early GD: held-out wordings) | The change did not reach inputs that ask the same thing |
| Leakage (CFU 76%, fast GD 49%: "favorite food?" → "Zoologist") | The change reached inputs it has no evidence about |
| Interference (GD: real-fact retention 0.20–0.78; CFU: lookalike names) | The change reached unrelated inputs |
| Reduced accuracy (CFU ceiling 0.79–0.90) | The change could not express what was required |

All four are properties of one object: the **influence** of a learning event, meaning how much the evidence about one input changes the output on every other input.

- For gradient descent, the influence of evidence at x on output x′ is the tangent kernel ⟨∂f(x′)/∂θ, ∂f(x)/∂θ⟩. It is fixed by the **parameterization**: which coordinates happen to be shared by the two inputs' readouts.
- For a Bayesian learner with a correct prior, the influence of evidence on b′ is the **prior covariance** Cov(b′, b): how much knowing one output tells you about another, across the world the learner lives in.
- These two coincide only by accident. The first three failures are cases where they disagree: covariance zero but kernel non-zero (leakage, interference), or covariance large but kernel near zero (missed generalization).

**Question.** Can a network learn so that the influence of new evidence is the empirical covariance of its world, with no gradient and no loss?

## 2. The mechanism

### 2.1 Where the prior comes from

A trained network already contains a **population of exchangeable components**: parameter blocks that its shared circuits read in the same way. Examples: the embedding rows of entities or words, class vectors, users in a recommender.

For each existing member i of the population we observe two things:
- its parameter $e_i \in \mathbb R^d$;
- the network's own behaviour when it reads that parameter, $b_i \in \mathbb R^m$: here, the output distributions on a fixed set of probe queries about i.

The pairs $\{(e_i, b_i)\}_{i\in P}$ are a sample of the joint distribution of *what a component is* and *what the network does with it*. That joint distribution is the prior.

### 2.2 The learning rule

**Evidence.** Behaviour targets $b^*_O$ on an observed set O of behaviour coordinates for a new member n. Here O is the answers to the taught questions, and $b^*_O$ is set to the population's own behaviour when it holds the taught value: $\beta_{r,v} = \mathbb E_P[\,b_r \mid v_r = v\,]$, concatenated over the taught relations.

**One-shot LPC.** With population moments $\mu_e, \mu_O, \Sigma_{eO}=\mathrm{Cov}(e,b_O), \Sigma_{OO}=\mathrm{Cov}(b_O,b_O)$:
$$e_n = \mu_e + K\,(b^*_O-\mu_O), \qquad K = \Sigma_{eO}\,(\Sigma_{OO}+\lambda I)^{-1}, \quad \lambda=\rho\,\mathrm{tr}(\Sigma_{OO})/m .$$

**Refined LPC (LPC-k).** Gradient-free; forward passes only. For j = 1..k:
$$e \leftarrow e + \alpha\,K\,\big(b^*_O - b_O(e)\big),$$
where $b_O(e)$ is the network's actual behaviour on the taught queries when the member's parameter is e.

**What is not used:** no loss, no gradient or Jacobian of any kind, no change to any shared weight or any other member's parameter, no stored training data beyond the population's moments.

### 2.3 Mathematics

Linearize the network's behaviour around the population mean: $b(e)\approx b(\mu_e)+J(e-\mu_e)$, with blocks $J_O$ (taught behaviours) and $J_U$ (any untaught behaviour: other relations, other wordings).

**Population consistency (assumption A2).** The population itself obeys the same linearization: $\Sigma_{eO}=\Sigma_{ee}J_O^\top$, $\Sigma_{OO}=J_O\Sigma_{ee}J_O^\top$, $\Sigma_{UO}=J_U\Sigma_{ee}J_O^\top$.

**Proposition 1 (Bayes optimality).**
- Assume (e, b) is jointly Gaussian over the population, the new member is exchangeable with it, and the observation is $b^*_O=b_O+\varepsilon$ with $\varepsilon\sim\mathcal N(0,\lambda I)$.
- Then one-shot LPC returns $\mathbb E[e\mid b^*_O]$, the posterior mean (standard Gaussian conditioning).

**Proposition 2 (the influence of the two rules).** Under A2, write $\Delta=b^*_O-b_O(\mu_e)$.
- **LPC:** $\Delta b_U = J_U K\Delta = J_U\Sigma_{ee}J_O^\top(J_O\Sigma_{ee}J_O^\top+\lambda I)^{-1}\Delta=\Sigma_{UO}(\Sigma_{OO}+\lambda I)^{-1}\Delta$.
  **The influence on any untaught behaviour is the population regression coefficient.**
- **Gradient descent on the same parameter, started at $\mu_e$:** the square-loss, linear-regime limit is the minimum-Euclidean-norm displacement $\Delta e=J_O^\top(J_OJ_O^\top)^{-1}\Delta$, so $\Delta b_U=J_UJ_O^\top(J_OJ_O^\top)^{-1}\Delta$.
  **The influence is the Euclidean overlap of the readouts**, unrelated to the population unless $\Sigma_{ee}\propto I$ on the relevant subspace. Adam's diagonal rescaling replaces the identity by another diagonal metric; it is still not $\Sigma_{ee}$.

**Corollary 2a (no hallucination on independent behaviours).**
- If behaviour u is statistically independent of the taught ones in the population ($\Sigma_{uO}=0$), LPC leaves u unchanged to first order.
- This holds at **every** refinement step: every LPC step lies in range($\Sigma_{eO}$), and $J_u\Sigma_{eO}=\Sigma_{uO}=0$.
- Gradient descent changes u by $J_uJ_O^\top(\cdot)^{-1}\Delta$, which is non-zero whenever the readouts overlap in embedding space, e.g. under superposition.

**Corollary 2b (transfer to derived behaviours).**
- If u is a function of a taught attribute in the population (e.g. country = f(city)), LPC moves u by the population regression, which is the Bayes prediction.
- Gradient descent moves u only if the network happens to compute u from the *same embedding directions* it reads the taught attribute from.

**Proposition 3 (refinement converges).**
- The residual evolves as $r_{j+1}\approx(I-\alpha J_OK)\,r_j$.
- Under A2, $J_OK=\Sigma_{OO}(\Sigma_{OO}+\lambda I)^{-1}$, whose eigenvalues $\sigma/(\sigma+\lambda)$ lie in (0, 1). For $0<\alpha<2$ the iteration therefore contracts on the range of $\Sigma_{OO}$.
- Its null space contains only constraint directions (each probability block sums to 1), which neither the target nor the output can move along.

**What makes this a different way of learning, not a different step rule.**
- No objective is decreased.
- The new knowledge is an *inference* from other members of the network's own population; the error appears only in the optional refinement, as a residual to be explained.
- The direction of every change is set by population statistics, never by the network's derivatives.
- The difference is measurable: Proposition 2 predicts *which untaught behaviours move*, and the prediction differs from gradient descent's.

## 3. Assumptions, and how each is challenged

| # | Assumption | Can fail if | Test |
|---|---|---|---|
| A1 | New members are exchangeable with the population | a new member has a value that no existing member has: LPC has no column for it and **cannot learn novel values by construction** | Not tested here (stated limitation) |
| A2 | Population consistency (behaviour ≈ affine in the parameter over the population's spread) | behaviour is a saturated softmax; members sit in separate basins | **K0 premise test** (§4): rebuild known members' parameters from their behaviour alone |
| A3 | Each member has a dedicated parameter | real LLM entities are multi-token names that share pieces | Not tested; the toy uses one token per entity. **The main limit on generality** |
| A4 | The population is large enough to estimate $\Sigma$ | m and d are large relative to N | Population-size ablation N ∈ {300, 1000, 3000} (diagnostic) |
| A5 | First-order analysis predicts behaviour under refinement | nonlinear readout far from $\mu_e$ | Compare one-shot vs k = 3, 10, 30 on untaught behaviours |
| A6 | One-shot LPC in this toy might reduce to embedding arithmetic | if attributes are independent, K's columns are class-mean offsets | Ablation ACM (additive class means): $e=\mu+\sum_{r\in O}(\bar e_{v_r}-\mu)$. If ACM = LPC, the covariance machinery adds nothing *here* |

## 4. Falsifiable experiment (pre-registered)

**World (benchmarks/popworld.py).**
- Entities are single tokens E0…; 3,000 known and 600 new (300 validation, 300 test). New entities' embedding rows are created at the standard initialization and never trained in the base phase.
- Relations:

| Group | Relations (values) | For new entities |
|---|---|---|
| Taught | city (40), job (30), food (20) | taught with templates T1, T2 |
| Derived | country = f(city) (8); language = g(country) (6, two hops); sector = h(job) (6) | never taught |
| Independent | color (12), pet (10), drawn independently of everything | never taught |

- Every relation has 4 question templates with different wording. Known entities are trained on all 8 relations × 4 templates, so the base model learns that the templates are equivalent.
- For new entities, T3 and T4 are held-out wordings.

**Base model.** The repo's 6-layer GPT (d = 256), trained by Adam (no weight decay) to ≈ 100% accuracy on known entities.

**Methods, all given the same evidence** (each new entity's 3 taught relations × 2 templates):

| Method | What changes | Grid |
|---|---|---|
| LPC | new rows only | ρ ∈ {1e-3, 1e-2, 1e-1}, k ∈ {0, 1, 3, 10, 30}, α ∈ {0.5, 1} |
| GD-emb (gradient descent on the *same* parameters) | new rows only | Adam, lr ∈ {1e-3, 3e-3, 1e-2, 3e-2, 1e-1}, init ∈ {standard random, population mean}, epochs ∈ {1, 2, 3, 5, 10, 20, 40} |
| GD-all (standard fine-tuning) | all weights | Adam, lr ∈ {3e-5, 1e-4, 3e-4, 1e-3}, 50% replay of known-entity QA, epochs ∈ {1, 2, 3, 5, 10, 20} |
| ACM (ablation) | new rows only | none |
| References | none | new row at standard init; new row = $\mu_e$ |

**Selection.** For every method, the config that maximizes **validation** held-out-wording accuracy. Test entities are reported.

**Metrics (test new entities):**
- **A_train**: taught relations, taught templates; full-vocabulary argmax.
- **A_held**: taught relations, held-out templates.
- **T_derived**: country, language and sector, all templates.
- **C_indep**: hallucination on color and pet, $(\log K - H(p))/\log K$ for the distribution restricted to that relation's values, averaged. 0 = no claim; 1 = a fully confident claim about something never taught and independent of what was taught. Accuracy on these relations is also reported; anything above chance indicates a bug.
- **R_known**: accuracy on 500 known entities (all relations and templates).
- **Compute** in forward-pass equivalents: input-gradient backward = 1, full backward = 2. LPC is charged its population statistics in full.

**Seeds.** World/model seed 99 is the development seed (debugging only; reported as dev). Seeds **100, 101, 102** are the test seeds and are run only after the code and grids are frozen.

**Gates (per test seed).**

| ID | Criterion |
|---|---|
| **K0 premise** | Rebuild 300 held-out known entities' embeddings by LPC from their full 8-relation behaviour (population = the other known entities); the network's accuracy on them over all relations and templates must be ≥ 0.80. Otherwise A2 fails and LPC is dead in this network. |
| **G1 learning** | LPC: A_train ≥ 0.90 and A_held ≥ 0.85 |
| **G2 transfer** | LPC T_derived ≥ max(GD-emb, GD-all) T_derived + 0.10 |
| **G3 hallucination** | LPC C_indep ≤ 0.5 × min(GD-emb, GD-all) C_indep |
| **G4 wording** | LPC A_held ≥ GD-emb A_held − 0.03 |
| **G5 cost** | LPC total compute ≤ 0.25 × the compute GD-emb needs to reach LPC's A_train (interpolated along its selected-lr curve; pass if it never does) |
| **G6 interference** | LPC leaves R_known bit-identical (sanity check) |

**Decision.**
- **A working mechanism with an advantage over gradient descent on the same parameters:** K0, G1, G4 and (G2 or G3) pass on ≥ 2 of 3 seeds.
- **Learns, no advantage:** G1 passes, but neither G2 nor G3 does.
- **Fails:** K0 or G1 fails on ≥ 2 of 3 seeds.

**Secondary (not gated).**
- GD-emb's T_derived and C_indep at the first checkpoint whose validation A_held ≥ LPC's ("matched accuracy").
- The ACM ablation.
- The population-size ablation on seed 100.

### 4a. Changes after the development run (seed 99), before any test seed

The gates were **not** changed. Two code changes were made:
1. **Bug fix.** GD-all crashed on concatenating two prompt sets padded to different widths. Both are now padded to one width.
2. **Diagnostic added (not a gate).** On dev, every row, including the population mean and a random row, gives confident color/pet answers: C_indep = 0.996 for the mean row and 0.92 for a random row. **The base network cannot express "unknown",** so absolute confidence measures the network, not the learning rule. Corollary 2a's actual claim is about *change*. The added diagnostic is **drift**: the KL divergence and argmax-flip rate of color/pet outputs relative to the population-mean row ("mu") and to the standard-init row ("init").

What dev showed (one seed; not evidence):
- One-shot LPC: 1.000 / 1.000 / 1.000 (A_train / A_held / T_derived) at 18k forward-pass equivalents.
- GD-emb (selected): 0.970 / 0.969 / 0.872 at 288k.
- GD-all (selected): 0.989 / 0.989 / 0.941 at 432k, with R_known 0.989.
- Three issues were already visible on dev:
  - **G2 cannot pass** whenever GD-all's T_derived is ≥ 0.90, since LPC is capped at 1.0. This is a flaw in the gate, recorded here; the gate is kept as written.
  - **G3 fails** for the reason in item 2 above.
  - **ACM = LPC** (assumption A6 holds in this world, so the covariance machinery is not exercised).
- **Corollary 2a looks falsified on dev:** LPC flips 70% of independent answers relative to the mean row.

Frozen code hashes for the test seeds: `results/exp5/frozen_hashes.txt`.

### 4b. Stress test (pre-registered before it was run): breaking A2 and A6

**Why.** The main world is nearly linear (K0 = 1.0 on dev) and its attributes are independent, so LPC reduces to class-mean arithmetic. That world is too kind to the mechanism. The stress world, `benchmarks/popworld_hard.py` with `experiments/exp5b_lpc_stress.py`, makes the following changes:
- **Correlated taught attributes.** Each city has 5 preferred jobs, chosen with p = 0.8. Each country has 5 preferred foods, chosen with p = 0.7. Additive class means then double-count, while LPC's regression should not.
- **A derived relation that is not additive in the taught attributes:** district = (3·city + 5·job) mod 8. No population regression that is linear in the taught behaviours can represent it. LPC can only get it right if the *network* computes district from the codes LPC writes.
- **Superposition pressure:** model width d = 64 instead of 256.
- **Smaller population:** N = 1,000 known entities.
- Everything else as in §4: methods, grids, selection rule.
- Seeds **200 and 201**, run once.

**Predictions:**

| ID | Prediction |
|---|---|
| S1 | K0 drops below 1.0 but stays ≥ 0.60 |
| S2 | Selected LPC has A_train ≥ 0.80 and A_held ≥ 0.75 |
| S3 | ACM's A_train is ≥ 5 points below LPC's (correlated evidence) |
| S4 | GD-emb needs ≥ 4× LPC's compute to reach LPC's A_train |
| S5 | No prediction for district. Reported as "does the network compose what LPC wrote" |

**Kill.** If S2 fails on both seeds, LPC only works in near-linear networks and is not a general learning rule.

## 5. Results status (recorded 2026-11-28)

**No test result exists. No verdict has been reached under the rule in §4.**

- **Dev seed 99:** complete (`results/exp5/seed99.{json,log,stdout}`). Summarized in §4a.
- **Test seed 100** (`results/exp5/seed100.log`): started 2026-10-19 ~23:41. Stopped after base-model epoch 15 (train acc 0.9996), before any learning-rule comparison. Seed 101 never started.
- **Stress seed 200** (`results/exp5b/seed200.log`): started ~23:41. Stopped after base-model epoch 5 (train acc 0.51). Seed 201 never started.
- The reason for stopping was not recorded. Both `chain.out` files are empty.
- **To finish:** check that `experiments/exp5_lpc.py`, `benchmarks/popworld.py` and `experiments/analyze_exp5.py` still match `results/exp5/frozen_hashes.txt`. (They matched when checked on 2026-11-28.) Then run seeds 100, 101 (and 200, 201 for §4b) once, and apply `analyze_exp5.py` / `analyze_exp5b.py`. The dev run already showed that G2 cannot pass (a gate flaw, kept as written) and that G3 fails, so a full pass is no longer possible. What a test run can still decide is S1–S5 and the kill criterion in §4b.
- §6 (prior-art audit) was never written.
