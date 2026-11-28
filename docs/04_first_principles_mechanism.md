# Learning mechanisms derived from first principles: ARR (dropped) and Conjunctive Fact Units

*Version 1 · 2026-10-19*

*Status:*
- *Two mechanisms were derived, each specified before any literature search for it. Audits were used only to detect overlap.*
- ***ARR**: substantial overlap with Transmuting Prompts into Weights, dropped (§5).*
- ***CFU v2-pe**: partial overlap at the component level. Tested on 7 settings. Pre-registered verdict: **mixed** (§13).*

## 1. The problem, stated without reference to any method

- θ is a pretrained causal transformer.
- c is a new document.
- q is any later input; "q about c" means q's correct continuation depends on c.

**Goal.** Find a parameter change Δθ that does two things:

1. For every q about c, the model **without** c in context behaves like the model **with** c in context:
   $p_{θ+Δθ}(\cdot \mid q) \approx p_θ(\cdot \mid c, q)$.
   Here "every q" includes all paraphrases and both directions of every relation.
2. For every other input q′, behaviour is unchanged:
   $p_{θ+Δθ}(\cdot \mid q') \approx p_θ(\cdot \mid q')$.

**What can be measured.** Only finitely many q about c can be observed, and the set of all such q is unbounded. A mechanism is therefore judged by how its change generalizes from the inputs it saw to the ones it did not.

## 2. Two exact facts about how a transformer uses c

**Lemma 1 — the context is a fixed memory.**
- Under causal masking, the keys and values that c's tokens produce at layer l, $(K^l_c, V^l_c)$, depend only on c.
- Every effect of c on any later input q passes through these fixed sets, read by attention.
- So reading c amounts to adding, at each layer, a memory that is **the same for every query**.

**Lemma 2 — what each attention head reads.**
Take head h of layer l, a query position t with normalized residual $\hat x_t$, query $q_t = W_Q^h \hat x_t$, and scores $s_{tj} = q_t\cdot k_j/\sqrt{d_h}$.

- **With c in context**, the head output (before $W_O$) is
  $$o^{\text{inf}}_t = \frac{\sum_{j\in q_{\le t}} e^{s_{tj}} v_j + \sum_{i\in c} e^{s_{ti}} v_i}{\sum_{j\in q_{\le t}} e^{s_{tj}} + \sum_{i\in c} e^{s_{ti}}}$$
- **Without c**, with attention weights β over the query's own tokens, it is
  $$o^{\text{un}}_t = W_V \sum_{j\le t} \beta_{tj}\hat x_j + b_V = W_V u_t + b_V$$
  Here $u_t$ is the **attention-weighted input the head actually reads**, and it is exactly linear in $W_V$.

## 3. Where any internalization can go (frozen readers)

The "readers" are the attention heads and MLPs that turn stored information into an answer. With the readers frozen, suppose a change must reproduce c's effect for queries it never saw. Lemma 1 says that effect is a fixed memory read by attention. That leaves three places the information can live:

1. **(i) Keep the memory.** Store $(K_c, V_c)$, or a selection of it, so that unchanged attention reads it as before. This is exact but grows with every document.
2. **(ii) Match states.** Choose Δθ so that the model's hidden states without c equal its hidden states with c, at the positions where they were measured. Generalization then depends entirely on which positions are matched and on which key each change is attached to.
3. **(iii) Invert a reader.** Choose a change to some representation such that a reader maps it to the desired output. This needs the reader's derivative: gradients, or a linearization.

**Implication.** A mechanism that is new at the level of *where knowledge goes and why* must:
- either choose a position-and-key structure inside these three options that follows from the model's own computation, rather than from a probe's surface form;
- or change the readers themselves.

## 4. The derived mechanism: Attention-Read Relocation (ARR)

### 4.1 Principle

**What the observed failures say.**
- Changes keyed at the answer position bind to the question's wording. This is measured in §5 of docs/03 and predicted by (ii).
- Gradient descent's first effect is a shared answer prior (§5 of docs/03), not the specific associations.

**What Lemma 2 offers instead.** Lemma 2 gives a credit assignment that needs neither gradients nor the answer position's own state:
- With c in context, each head at an answer-producing position *reads* a vector $o^{\text{inf}}$.
- Without c, the same head reads $W_V u$, where u is what it attends to among the query's own tokens. These are typically the entity tokens, the only tokens specific to the entity.

**The principle.** Move every head's in-context read into what that head will find when it looks at the query's own tokens. Information is relocated along the model's own attention:
- **from** the context positions it was read from in context,
- **to** the representations the head reads when c is absent,

by changing only the value projection. The value projection is the one map that is exactly linear in the read (Lemma 2) and that does not alter where any head looks: queries and keys are untouched, so attention patterns are preserved.

### 4.2 The update, layer by layer

For layer l, with KV group g shared by the query heads $H_g$:

1. Collect one row per (answer-producing position a, head h ∈ $H_g$):
   - input $u^{h}_a = \sum_j \beta^h_{aj}\hat x_j$, from the current pass without c;
   - target $r^h_a = o^{\text{inf},h}_a - o^{\text{un},h}_a$.
2. Retention rows come from a replay set ρ: their inputs $u^h_\rho$ with target 0, weighted by γ.
3. Solve in closed form:
$$\Delta W_V^{g} = \arg\min_{\Delta}\ \tfrac1N\sum_{a,h}\lVert \Delta u^h_a - r^h_a\rVert^2 + \tfrac{\gamma}{N}\sum_{\rho,h}\lVert \Delta u^h_\rho\rVert^2 + \lambda\,\mathrm{tr}(\Delta\,\Sigma_l\,\Delta^\top)$$
$$\Delta W_V^{g} = R^\top U\,(U^\top U + \gamma U_\rho^\top U_\rho + N\lambda\Sigma_l)^{-1}$$
   Here $\Sigma_l$ is the second moment of normalized attention inputs on general text: the change is the one least visible to ordinary inputs.
4. Apply the layers bottom to top. After each layer's update, recompute the pass without c, so later layers see the corrected reads.

**Properties that follow from the derivation, not from tuning:**
- **(P1) Attention-pattern invariance.** $W_Q$ and $W_K$ are untouched, so every head still attends where it did. Only the content found there changes.
- **(P2) Wording-invariance.** The key of the change is u, the attention-weighted mix of the query's own tokens. The Σ-weighting suppresses directions common to all text (question words, separators, the first-token sink). The surviving key is therefore the entity-specific component, which every phrasing about the entity contains.
- **(P3) No answer prior.** Targets are per-head differences between reads with and without c at matched positions, so the update carries no "answer like this distribution" component. A shared component of the targets can only be stored on shared directions of u, and those are penalized by Σ and by the replay rows.
- **(P4) Exactness at a layer.** For the probes used, and with λ, γ → 0, the head outputs at that layer match exactly, because Lemma 2 is linear in $W_V$ given β.

**What ARR is not:**
- no loss function and no backpropagation;
- no change to MLPs;
- no state matching at the answer position's own key;
- no stored context memory.

### 4.3 Predictions (pre-registered, tested in docs/03 §6 if ARR survives the audit)

| ID | Prediction |
|---|---|
| A1 | With the same self-generated probes and the same number of people, ARR's **held-out-template** accuracy exceeds the answer-position write's (SQC) by ≥ 15 points, at equal train-template accuracy. |
| A2 | ARR's real-fact retention drop is ≤ that of SQC at matched train-template accuracy. |
| **Kill** | If the attention-weighted inputs u of the reading heads put < 10% of their Σ-whitened norm on entity tokens, ARR has nothing entity-specific to key on (P2 fails). |

## 5. Prior-art audit (written after §1–§4; used only to detect overlap)

The searches on 2026-10-19 covered:
- closed-form knowledge editing of attention value projections;
- conversion of context or prompts into attention or value weights;
- implicit-dynamics papers;
- relocating entity information through attention.

| Work | What it does | Overlap with ARR |
|---|---|---|
| **Transmuting prompts into weights** (Mazzawi, Dherin et al., arXiv 2510.08734) [method section read in full] | At every layer, takes the attention-output discrepancy between the runs with and without context, $dz_l = A_l - a_l$. Absorbs it by least squares into a linear map keyed on the context-free attention output, $\min_M\lVert M a_l - W_l dz_l\rVert$. Reruns the pass without context after each layer. The patch lives in the MLP input projection plus a bias. | **The same fundamental mechanism.** Since $a_l = \sum_h W_O^h(W_V u^h + b)$, ARR places the same least-squares patch one matrix earlier, in $W_V$ with per-head targets. That is a change of placement, not of mechanism. Their reported limitation (accuracy drops when retrieval templates differ) is the one ARR's (P2) claims to fix, but the claim is untested. |
| Learning without training (Dherin et al., arXiv 2507.16003) | Context ≡ per-token rank-1 MLP patches computed from the attention discrepancy | The theoretical basis of the above; same signal |
| Equivalence of context and parameter updates in modern blocks (Goldwaser et al., arXiv 2511.17864) | Exact context-equivalent patches for modern blocks, placed in MLP weights and the RMSNorm scale | Same family; placement differs (not $W_V$) |
| Balancing Knowledge Updates (arXiv 2510.27400) | Closed-form, MEMIT-style updates of the **attention output projection** at the last subject token, with gradient-found targets | Closed-form attention-projection edits keyed on entity positions exist; the targets differ |
| Exact ICL-to-weights for linearized attention (Chen et al., arXiv 2406.02847) | Exact conversion with linear attention | Family (i)/(ii) for a modified architecture |

**Verdict: substantial overlap.**
- ARR's learning signal (the attention discrepancy with vs without context), its solver (layer-wise closed-form least squares with the pass without context rerun) and its goal are those of Transmuting and Dherin et al.
- What is not found in prior art is narrower: per-head targets, the value-projection placement, and the Σ-whitened attention-weighted key. These are sub-mechanism choices.

Under the rule set for this work, ARR is **not** a new mechanism and is **not pursued** as one.

**What the audit confirms about §3.** All three families have published members:
- **(i) keep the memory:** persistent or retrieved KV memory (Memorizing Transformers, Unlimiformer; known from background, not re-searched);
- **(ii) match states:** QF, Transmuting, Goldwaser et al.;
- **(iii) invert a reader:** ROME, MEMIT, and linear relational embeddings (LRE).

So a mechanism that keeps the readers frozen will at best be new at the sub-mechanism level. §6 starts again from §3's other branch: changing the readers.

## 6. Second derivation: learning that builds its own access

*Written before any search for this mechanism.*

### 6.1 Principles

**(Q1) A fact is a conjunction.**
- (entity e AND relation r) → value o.
- Storage that fires on e alone, or on r alone, is wrong by construction: it causes the answer-prior damage measured in docs/03 §5, where every "where" question returned a fictional city.

**(Q2) The evidence for the conjunction already exists at the point of answering, in every wording.**
- With the document in context, the model answers any phrasing (self-answer accuracy is 99.5%).
- So at the answer-producing position, the residual stream must represent *which* entity and *which* relation are asked. Otherwise the in-context lookup could not be keyed.
- This representation is formed from the question alone, so it is identical whether or not the document is present.
- It is the one quantity that is both wording-invariant (ICL works for every paraphrase) and available without the document.

**(Q3) A gated unit is a native conjunction.**
- An MLP unit of the form $\mathrm{act}(a^\top x)\cdot(b^\top x)$ is a product of two linear detectors.
- It is non-zero only when both fire.

**(Q4) Factorized estimation gives invariance.**
- The entity signature is shared by all of that entity's questions; the relation signature is shared by all entities' questions of that relation.
- Averaging over the other factor and over wordings cancels what is specific to the wording.
- What survives is the factor itself, estimated from population statistics, not fitted per example.

### 6.2 The mechanism: Conjunctive Fact Units (CFU)

**Inputs.** The model's own answer-position residuals $x^{(l)}$ at a late layer l, for its own questions about the new entities (no document in context). The answers come from its in-context self-answers.

1. **Whitening.** Let μ and Σ be the mean and covariance of answer-position residuals over all questions, plus general text. Define $\tilde x = \Sigma^{-1/2}(x-\mu)$.
2. **Factor signatures** (means over the other factor and over wordings):
$$\phi_e = \mathrm{mean}_{r,\,t}\ \tilde x_{e,r,t}, \qquad \psi_{r,k} = \mathrm{mean}_{e,\,t}\ \tilde x_{e,r,t,k}$$
   - t indexes wordings.
   - k is the position inside the answer (k = 0 predicts the first answer token).
   - Each signature is normalized to unit length.
3. **One unit per answer token** of each fact (e, r, o = o_0 … o_K):
$$a(x) = \mathrm{relu}\big(\alpha(\phi_e^\top\tilde x - \tau_e)\big)\cdot \mathrm{relu}\big(\beta(\psi_{r,k}^\top\tilde x - \tau_{r,k})\big), \qquad \text{output } a(x)\, g\, \hat u_{o_k}$$
   - $\hat u_{o_k}$ is the direction in the final residual that raises token $o_k$'s logit: the unembedding row mapped back through the final norm's gain.
4. **Calibration** (no fitting to answers):
   - $\tau_e$ is the 99.9th percentile of $\phi_e^\top\tilde x$ over all *other* entities' questions and general text; likewise $\tau_{r,k}$ over other relations and positions.
   - g is set so that a unit at the median activation of its own fact gives a logit margin of m over the model's current top token.
5. **Placement.** The units form a new, separate unit bank added to the residual stream at layer l. Existing weights are unchanged. Learning a fact means adding a few units.

**What is not used:**
- no gradients and no loss;
- no informed states (nothing is matched to the model's in-context computation);
- no least-squares fit to targets;
- no stored context.

**Bidirectionality.** A reverse fact (company e′, founded-by r′, person name) is just another conjunction. It is stored the same way from the reverse self-questions.

### 6.3 Predictions and kill criteria (before running)

| ID | Statement |
|---|---|
| **C-kill-1** (premise) | On held-out wordings, the whitened entity score $\phi_e^\top\tilde x$ must rank the correct entity first for ≥ 80% of questions among the n entities, at the chosen layer. Otherwise (Q2) is false and CFU cannot generalize across wordings. |
| C1 | First-answer-token accuracy without context on held-out wordings ≥ 70% of that on training wordings (template transfer). The answer-position write reported 42.7/91 = 47%. |
| C2 | Real-fact retention drop ≤ 1 point, since units fire only on calibrated conjunctions. |
| C3 | Learning cost: one uninformed forward pass per self-question (no backward pass), which is ≤ 0.4 GD epochs. |

**Known weaknesses (stated now):**
- The unit bank grows linearly with the number of facts.
- Multi-token answers need one unit per token.
- Answers are limited to what the self-answers contain (generated supervision is still used, as it is in WTC and GD).

### 6.4 Prior-art audit for CFU (after §6.1–6.3)

| Work | What it does | Relation to CFU |
|---|---|---|
| **Transformer-Patcher** (Huang et al., ICLR 2023) | Adds one neuron per mistake to the last FFN layer. The neuron is **trained by gradient descent**, with activation and memory losses, to fire only on its input. Up to 5 patches per edit. | **Same storage structure**: a dedicated unit per fact, gated to its inputs. Different learning rule: T-Patcher optimizes a single key per edit; CFU *constructs* a factorized conjunction from population statistics, without training. |
| SCEN (arXiv 2404.02699) | Per-edit indexing neurons, trained | Same structure, trained |
| GRACE (background) | Per-edit codebook keys at a layer, with a deferral radius | Per-edit keys taken from the input's activation (bound to wording); the radius plays the role of calibration |
| Knowledge neurons (Dai et al.) | Edits existing neurons found by attribution | Different (existing neurons, no conjunction) |
| Relational concepts at the last token (arXiv 2406.13184); factual self-awareness probes (arXiv 2505.21399) | Show relation information is linearly present at the final position | **Support CFU's premise (Q2)**; not a learning mechanism |

**Verdict: partial overlap.**
- The storage structure (one gated unit per fact, added beside frozen weights) is T-Patcher's.
- Not found:
  - the learning rule (no optimization; units assembled from factorized, whitened population means and calibrated thresholds);
  - the claim that factorization buys wording-invariance.
- CFU is therefore not a new *architecture of memory*. It is a candidate new *way of learning into that architecture*. The novelty claim, if CFU works, is restricted to that.
- The decisive premise is C-kill-1. It is tested before anything else (§7).

## 7. CFU premise test (C-kill-1)

Setup: seed 0, 300 validation people, Qwen2.5-0.5B, no weights changed (`experiments/exp3_cfu_premise.py`, `results/exp2/cfu_premise_n300.*`).
- Signatures are estimated from the 2 **training** wordings per relation.
- Ranking is tested on the 3 **held-out** wordings: argmax over 300 entities.

| Layer | Entity ranked first, train wordings | Entity ranked first, **held-out** | Relation identified, held-out | Held-out by relation (city / job / instr / company / **reverse**) |
|---|---|---|---|---|
| 12 | 0.90 | 0.18 | 0.59 | 0.14 / 0.48 / 0.24 / 0.05 / 0.01 |
| 16 | 0.91 | 0.21 | 1.00 | 0.20 / 0.44 / 0.27 / 0.13 / 0.02 |
| 19 | 0.91 | 0.41 | 1.00 | 0.56 / 0.65 / 0.46 / 0.36 / 0.03 |
| 21 | 0.95 | **0.83** | 1.00 | 0.97 / 0.98 / 0.85 / 0.92 / 0.44 |
| 23 | 0.94 | **0.88** | 1.00 | 0.98 / 0.99 / 0.94 / 0.96 / 0.52 |

**Result: C-kill-1 passes at layers 21 and 23** (≥ 0.80) and fails below them. Measured fact, not assumed: a wording-invariant entity identity appears at the answer position only in the last ≈3 layers.

**Reverse questions score low here because of a measurement flaw in this test, not because of CFU.**
- The test's entity signature averaged a person's forward questions, which mention the *name*, with their reverse questions, which mention the *company*.
- CFU defines the entity factor as the entity *mentioned*, so the CFU run treats the company as its own entity.

## 8. CFU v0, end to end (seed 0, n = 300)

Code: `experiments/exp3_cfu.py`; results: `results/exp2/cfu_seed0_n300.*`.
- 6,339 units: one per answer token of each self-answered fact.
- Configuration chosen on validation people; test people reported.
- Cost: **51 TFLOP**, which is 0.13 of one GD+replay epoch (407 TFLOP) and includes the forward passes over the self-questions.

| Validation config (layer, margin, percentile) | Train-wording accuracy | R_facts | Dead units |
|---|---|---|---|
| L21, m4, p0.99 | 0.080 | 0.298 | 940 |
| L21, m4, p0.999 | 0.058 | 0.774 | 3,656 |
| L21, m8, p0.99 | 0.274 | 0.274 | 940 |
| L21, m8, p0.999 | 0.192 | 0.750 | 3,656 |
| L23, m4, p0.99 | 0.077 | 0.393 | 899 |
| L23, m4, p0.999 | 0.052 | 0.976 | 3,310 |
| L23, m8, p0.99 | 0.302 | 0.357 | 899 |
| **L23, m8, p0.999 (selected)** | 0.250 | 0.964 | 3,310 |

**Test (selected config):** train wordings 0.265, held-out wordings 0.164, R_facts 0.952.

For comparison, GD+replay at lr 1e-4 on the same validation people scores 0.045 after 1 epoch (407 TFLOP) and 0.838 after 3 epochs (1,222 TFLOP).

**Against its own pre-registered predictions:**
- **C1 fails:** held-out / train = 0.62 < 0.70.
- **C2 fails:** the retention drop is ≈ 3 points, against a prediction of ≤ 1.
- **C3 passes:** cost is 0.13 epoch-equivalents.

**Where it breaks:**
- With fixed global thresholds, 52–58% of units never fire on their own training positions.
- Units that barely fire get very large gains, because g = margin / median activation. Those units then push tokens onto unrelated questions.

Both failures belong to v0's *calibration*, not to the premise, which passed (§7). v1 replaces them as follows.

**CFU v1 (competitive conjunction):**
$$a_u(x) = p(e_u\mid x)\; p(rk_u\mid x)$$
$$p(\cdot\mid x) = \mathrm{softmax}\big([\,S\tilde x,\ b\,]/T\big)$$
- Each softmax is taken over all entity (respectively relation-step) signatures S, plus one "none" option with score b.
- b and T are calibrated on negatives: general text, and the answer positions of the model's own general-topic self-questions from the replay pool. Neither is part of the evaluation.
- Output: $G\sum_u a_u\,\hat u_{tok(u)}$, with **one** shared logit gain G.
- Still no gradients, no fitting, and no informed states.

**v1 calibration fix, made after the first config and recorded.** The relation factor's "none" score was calibrated on the model's own general-topic questions. Relations such as "which city" legitimately appear there, so "none" won everywhere: own-unit activation had a median of 0.05 and the first config learned nothing (0.011). The relation factor is now a plain softmax; gating against unrelated inputs is left to the entity factor.

**v1 validation, seed 0, n = 300.**
- pe and pr: median posterior of a unit's own entity and own relation-step at its own training positions.
- Negatives (99th pct): entity-factor posterior on unrelated inputs.

| Config | New facts (train wordings) | R_facts | pe | pr | Negatives' pe (99th pct) |
|---|---|---|---|---|---|
| L21, M6, τ0.1 | 0.014 | 0.964 | 0.32 | 1.00 | 0.42 |
| L21, M12, τ0.1 | 0.156 | 0.905 | 0.32 | 1.00 | 0.42 |
| L23, M6, τ0.1 | 0.054 | 0.976 | 0.79 | 1.00 | 0.36 |
| **L23, M12, τ0.1** | **0.366** | 0.940 | 0.79 | 1.00 | 0.36 |
| L23 or L21, τ0.3 (any M) | ≤ 0.013 | 0.92–0.99 | 0.08–0.11 | ≈1.0 | ≤ 0.06 |

**Diagnosis:**
- The relation factor is solved: pr ≈ 1.00.
- The bottleneck is the **entity factor's margin**. Even at layer 23, the own-entity posterior (median 0.79) is not cleanly separated from what unrelated inputs reach (0.36 at the 99th percentile). Argmax-ranking (§7) is a weaker property than detection.
- Accuracy rises steeply with the logit gain M, because the base model's first-token prior (" The …") must be overcome. The grid is being extended upward (M = 24, 48), the same edge rule as for learning rates.

**Margin extension at L23, τ = 0.1 (validation):**

| M | New facts | R_facts |
|---|---|---|
| 24 | 0.588 | 0.833 |
| 48 | 0.633 | 0.738 |
| 24, τ = 0.05 | 0.575 | 0.821 |

**v1 test** (49 TFLOP, selected per retention regime as in docs/03):

| Regime (selected config) | Train wordings | **Held-out wordings** | R_facts |
|---|---|---|---|
| strict (M6) | 0.063 | 0.073 | 0.988 |
| none (M48) | 0.630 | **0.581** | 0.747 |

**Reading:**
- Knowledge stored this way transfers across wordings: held-out / train = 0.92. C1 passes in the unconstrained regime; the answer-position write in Transmuting reported 0.47.
- Retention is traded against accuracy, as with GD, because the entity factor fires on unrelated questions.

## 9. CFU v2: the entity factor becomes a pointer to the entity's own tokens

**Why.** v1's entity signature is read at the answer position, where entity identity arrives already mixed with the question's wording. By (Q2), the most wording-invariant handle on an entity is its **own tokens**.

**Premise test (no learning):** `experiments/exp3_cfu_ptr_premise.py`, held-out wordings, 300 people plus 300 companies.

| Layer of the name's last-token state | Correct entity ranked first (max over the question's positions) | Own score: median | Unrelated inputs, per-sequence max: 99th pct | Own scores above that threshold |
|---|---|---|---|---|
| 4 | **1.000** | 20.3 | 9.9 | **100%** |
| 8 | 0.999 | 15.3 | 8.8 | 100% |
| 12 | 0.996 | 13.3 | 8.5 | 99.98% |
| 16 | 0.842 | 12.9 | 12.9 | 50% |

**Mechanism change (v2):**
- The entity gate is $g_e(t) = \sigma\big((\max_{j\le t}\phi_e^\top\tilde x^{(LE)}_j - b)/T\big)$: a cumulative max over earlier positions, kept as a running max during KV-cached decoding.
- The relation-step factor is unchanged (answer position, layer 23).
- The unit is $a_u = g_{e_u}\,p(rk_u)$.
- Still constructed from population means and calibrated thresholds: no gradients, no fitting.

**Prior-art audit for v2** (written after §9's mechanism was specified):

| Work | Element | Relation to v2 |
|---|---|---|
| PELT, Pluggable Entity Lookup Table (Ye et al.) | Builds entity vectors **without training** by averaging the model's own representations of the entity across occurrences; plugs them into the **input** | Same principle as v2's entity signature (averaging the model's own states). Different use: v2 does not feed the vector back as input; it uses it as a pointer key for gated fact units. |
| Entities as Experts (Févry et al. 2020) | Mention detection plus entity-memory lookup inside the network, **trained** | Same functional structure as the pointer gate; trained, not constructed |
| KPR (2025) | Updatable entity embeddings from single-pass inference, for retrievers | Training-free entity vectors, retrieval setting |
| Transformer-Patcher; SCEN | One trained unit per fact or edit | Same output structure as v2's per-fact units (§6.4) |
| GRACE (Hartvigsen et al. 2023) | Side memory: a codebook of keys from a layer's activation on the edit input, with a deferral radius; no gradient through the base model | Closest *training-free side-memory* neighbour. Its keys are the input's activation (bound to the wording), and its generalization is the reported weakness. v2's keys are factorized (pointer entity gate × answer-position relation), aimed at wording invariance. |
| WISE (Wang et al., NeurIPS 2024) | Side memory plus a **trained** router between main and side memory | Same side-memory idea; trained |
| MobiEdit (arXiv 2506.13772) | Forward-only gradient estimates, then a closed-form rank-one insertion | No backprop, but still optimizes a target; it writes into existing weights |

**Verdict: partial overlap at the component level.**
- Each element has a precedent: averaged own-representation entity keys (PELT), mention → entity lookup (EaE), per-fact units (T-Patcher).
- Not found: a learner that builds, with no gradients and no fitting, conjunctive fact units from a pointer entity gate and an answer-position relation factor, all calibrated on population statistics.
- Under the rule set for this work, v2 is therefore **not** claimed as a fundamentally new mechanism. It is a new gradient-free *construction* assembled from known principles. Whether it is *useful* is decided by §10, independently of novelty.

**v2 development history (seed 0, n = 300; every run kept).**

1. **Gate threshold at the negatives' 99th percentile, soft temperature** (`cfu_ptr_seed0_n300_softgate.*`). A typical unrelated question still opened ≈ 0.2 of the gate for many entities. Validation: new facts 0.29–0.44, R_facts 0.14–0.77.
2. **Threshold midway between the negatives' tail and the own median.**
   - Validation: up to 0.79 new facts with R_facts 0.90–0.94.
   - Test (L8, M48): train 0.805, held-out 0.798, R_facts 1.000, KL 0.0002, but **R_icl 0.818** against a base of 0.992.
   - Cause: in-context reading of other, *unseen* fictional people is disrupted. Their names share pieces with learned names, and the gate was calibrated only against general text.
3. **Per-entity calibration (v2-pe).** Each entity's gate threshold is set against general text **and every other learned entity's mentions**: only training data, no knowledge of unseen names.

| v2-pe validation config | New facts | R_facts | Unrelated inputs' gate (99th pct) |
|---|---|---|---|
| LE4, M24 | 0.792 | 0.964 | 0.155 |
| **LE8, M24 (selected under both regimes)** | **0.843** | **0.964** (meets the strict ≤ 3-point rule) | 0.248 |
| LE8, M48 | 0.818 | 0.952 | 0.248 |

**v2-pe test, seed 0** (cost 74.7 TFLOP: 49.2 build + 25.5 calibration negatives):

| | Train wordings (city / job / instr / company / reverse) | Held-out wordings | R_facts | R_icl | KL |
|---|---|---|---|---|---|
| Base model | 0.002 | 0.006 | 1.000 | 0.992 | 0 |
| CFU v2-pe | **0.858** (0.97 / 0.94 / 0.94 / 0.76 / 0.68) | **0.814** | **1.000** | 0.932 | 0.0002 |

**Seed 0 is a development seed.** Its test people informed design choices 2 → 3, so seed 0 is not a clean test for v2-pe. The design is frozen below and evaluated on fresh seeds.

**Diagnostic of the R_icl drop** (seed 1, n = 100, frozen design; `diag_icl` in `results/exp2/cfu_ptr_pe_seed1_n100.json`):
- Of 500 in-context questions about **unseen** people, CFU breaks 35 that the base model answered correctly.
- In **86%** of the broken ones, some *learned* entity's gate exceeds 0.5 at the answer position (median of the highest gate: 0.84). In the questions that stay correct, the figure is **5%** (median 0.005).

The retention cost is therefore *false recognition*: unseen names built from the same pieces (shared first names, surname syllables) trigger a learned entity's units. This is a measurable failure mode tied to name similarity, not diffuse damage. Real-world facts, whose names do not resemble the fictional ones, are untouched (R_facts 0.99–1.00).

**Diagnostic: off-schema leakage** (seed 1, n = 100, frozen design; `diag_offschema` in the same JSON).
- Probes are 5 questions on relations CFU never learned, asked about **learned** people: favorite food, age, languages spoken, best friend, car.
- **CFU injects one of the person's learned attributes into 76% of the answers; the base model does so in 0%.**
  - "What is Octavian Brevane's favorite food?" → "Zoologist"
  - "How old is Zelda Zanograd?" → "Bagpipes"
  - "What car does Yorick Ostovan drive?" → "clarinet"
- **Cause, by construction:** the relation factor is a softmax over the learned relation-steps with no "none" option. Any question about a learned entity therefore fires *some* fact unit.
- This is a real defect of the frozen v2-pe design. Fixing it would require a calibrated "no learned relation" option, which v1 showed is hard: real questions share relation features. That would be a new design (v3) and would need fresh pre-registration.
- The same probe on GD is reported in §12, so that it is clear whether the leakage is specific to CFU.

## 10. Pre-registration for CFU v2-pe (frozen 2026-10-19, before any run on seeds 1–2 or at n = 100)

**Frozen design.** `src/lalgo/cfu.py::CFUPointer` with `per_entity=True`; LE ∈ {4, 8}, M ∈ {12, 24, 48}, τ_r = 0.1. Selection is on validation people under the same two regimes as docs/03 (strict ≤ 3-point R_facts drop; none). Test people are reported.

**Comparator.** GD+replay on the **same** generated data, the same world seeds and the same test people, taken from the docs/03 main runs (tuned per budget, cosine schedule).

**Costs.** CFU = build + calibration negatives. Shared self-QA generation is reported separately and also *added to both* in a "total" ratio, because CFU's own cost is small next to it. Inference overhead of the unit bank is reported per token.

| Criterion (per seed, both n) | Pass condition |
|---|---|
| **K1 compute** | GD needs ≥ 4× CFU's compute to reach CFU's test accuracy on training wordings, interpolated along GD's tuned curve, **and** ≥ 2× when self-QA generation is added to both |
| **K2 retention** | at that GD point, CFU's R_facts ≥ GD's − 2 points, and CFU's R_icl ≥ GD's − 3 points. Also absolute: R_icl drop ≤ 10 points (the pre-registered 3-point bound already failed on seed 0: −6) |
| **K3 wording transfer** | CFU's held-out accuracy ≥ GD's held-out accuracy at that point − 3 points |
| **K4 ceiling (reported, not a gate)** | CFU's accuracy vs GD's best (A\*). CFU is expected to have a lower ceiling |

**Decision.**
- K1–K3 pass on ≥ 4 of the 5 fresh (seed, n) settings → CFU is a genuine, repeatable advantage in the low-compute / high-retention regime.
- Otherwise CFU is reported as a negative or mixed result.

## 11. Pre-registration: CFU v2-pe scale test (written before the run)

**Setup.** Fresh seed 3, n = 1,000 people (2,000 entities including companies). Frozen design and selection rule (§10). CFU only: a tuned GD comparator at this scale does not fit the shared-GPU budget.

**Predictions** (test people):
- training-wording accuracy ≥ 0.75;
- held-out wordings ≥ 0.70;
- R_facts ≥ 0.97;
- R_icl drop ≤ 10 points;
- CFU's learning cost ≤ 0.2 GD-epoch equivalents at n = 1,000.

**Kill.** If training-wording accuracy < 0.60 **or** R_icl drops > 15 points, CFU does not scale even to 1,000 entities in a 0.5B model, and the n ≤ 300 results are a small-scale artifact.

**Result** (`results/exp2/cfu_ptr_pe_seed3_n1000.*`; selected LE8, M24; 21,302 units):

| Quantity | Value |
|---|---|
| Training wordings (city / job / instrument / company / reverse) | **0.793** (0.93 / 0.91 / 0.89 / 0.60 / 0.63) |
| Held-out wordings | **0.722** |
| R_facts | **1.000** |
| R_icl | 0.952 (base 0.994; −4.2 points) |
| KL | 0.0002 |
| Cost | **191 TFLOP** ≈ 0.14 GD epochs (one GD+replay epoch at n = 1,000 ≈ 1,360 TFLOP, scaled from 407 at n = 300) |

**All five predictions hold; the kill criterion is not triggered.** Held-out accuracy degrades with scale (0.79–0.81 at n = 300, 0.72 here). The multi-token answers (company, reverse) are the weakest relations.

A one-time code change was needed to run this test, with no change to the method: the unit output is now computed in chunks of 4,096 units to bound GPU memory. The result is identical.

## 12. Off-topic leakage: GD on the same probe

**Setup.** Seed 1, n = 100, the same 500 probes as §9. GD is retrained with the main runs' own training seed, so these are the same training runs as in docs/03 §5.2, up to GPU nondeterminism. The accuracy and retention figures below are from those runs. Code: `experiments/diag_offschema_gd.py`; results: `results/exp2/diag_offschema_gd.log`.

| Learner | Leakage: answer contains one of the person's learned attributes | Compute | Train / held-out wordings | R_facts | R_icl |
|---|---|---|---|---|---|
| Base model | 0% | — | 0.003 / 0.002 | 1.00 | 0.99 |
| **CFU v2-pe** | **76%** | 42 TFLOP | 0.897 / 0.858 | 1.00 | 0.92 |
| GD, 4 epochs, lr 3e-4 (selected under strict at E4) | **49%** | 543 TFLOP | 0.989 / 0.926 | 0.60 | 0.11 |
| GD, 8 epochs, lr 3e-5 (selected at E8) | **4%** | 1,085 TFLOP | 0.996 / 0.945 | 0.84 | 0.95 |

**Reading:**
- Leakage is **not specific to CFU**. Fast GD makes the same mistakes, even the same answer: "What is Octavian Brevane's favorite food?" → "Zoologist" from both.
- Learning narrow fictional QA quickly teaches "any question about X → one of X's attributes".
- **Slow, small-step GD mostly avoids it** (4%), and the same setting also gives GD its best retention, at ≈ 26× CFU's learning compute.
- **CFU leaks the most** and has no knob that reduces leakage: the relation softmax always picks some learned relation.

## 13. CFU v2-pe: verdict against the pre-registered criteria (§10)

**Evidence.**
- The n = 300 GD comparator was stopped before completion (docs/03 §4a, A7). K1–K3 are therefore evaluated on the 3 fresh settings that have a tuned GD comparator: n = 100, seeds 0–2.
- The 2 fresh n = 300 settings (seeds 1–2) have CFU results but no GD comparator.

| n = 100 seed | CFU test (train / held-out) | Compute: GD ÷ CFU to reach CFU's accuracy (incl. generation) | R_facts: CFU vs GD at that point | R_icl: CFU vs GD | **K1** | **K2** | **K3** (none / strict) | Diagnostic: GD held-out interpolated at CFU's accuracy |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.874 / 0.835 | 11.7× (3.97×) | 0.99 vs 0.78 | 0.93 vs 0.72 | pass | pass | fail / fail | 0.834 |
| 1 | 0.897 / 0.858 | 11.1× (3.83×) | 1.00 vs 0.60 (strict) / 0.20 (none) | 0.92 vs 0.11 / 0.05 | pass | pass | **pass** / fail | 0.826 / 0.738 |
| 2 | 0.874 / 0.800 | 11.6× (3.96×) | 1.00 vs 0.58 | 0.94 vs 0.29 | pass | pass | fail / fail | 0.801 |

**Decision rule:** K1–K3 must pass on ≥ 4 of 5 fresh settings.
- Under the **none** regime, 1 of 3 passes; with at most 2 more possible, the maximum is 3 of 5.
- Under **strict**, 0 of 3 pass; the maximum is 2 of 5.

**Verdict: mixed. CFU v2-pe does not meet its pre-registered bar for a genuine, repeatable advantage.**

**What *is* established** (replicated on every setting run, including n = 300 seeds 1–2 and the n = 1,000 scale test):
1. **Very low learning cost.** 42 TFLOP (n = 100) to 191 TFLOP (n = 1,000): 0.14–0.3 GD-epoch equivalents, with no gradients. Tuned GD needs ≈ 11× more compute for the same training-wording accuracy, or ≈ 4× counting the shared self-QA generation.
2. **Real-world knowledge left intact.** R_facts is 0.99–1.00 in every setting and KL is ≈ 0.0002. GD at the same accuracy has R_facts 0.20–0.78.
3. **Wording transfer equal to GD at equal accuracy** (diagnostic column). The pre-registered K3 compares against GD's first budget that reaches CFU's accuracy, and that budget overshoots it by ≈ 10 points. That is why K3 fails.

**What *fails*:**
1. **Ceiling.** CFU reaches 0.79–0.90 on training wordings; GD reaches 0.99. Multi-token answers (companies, reversed questions) are the weakest.
2. **False recognition.** R_icl falls 4–7 points because unseen lookalike names trigger learned units (§9).
3. **Off-topic leakage.** Asked about a learned person on a relation CFU never learned, it answers with a stored attribute 76% of the time, by construction: there is no "no learned relation" option (§9). Fast GD leaks 49% and slow GD 4% (§12), so the defect is shared with fast learning, but CFU is the worst.
4. **Novelty.** Partial overlap at the component level (T-Patcher, PELT, Entities as Experts, GRACE). CFU is therefore not claimed as a fundamentally new mechanism.

## 14. What the first-principles route established

1. **For a frozen pretrained reader, writing knowledge has three published families** (§3): keep the context's memory (persistent KV); match the model's informed states (QF, Transmuting); invert the reader (gradients, ROME/MEMIT, LRE). The first derived mechanism, ARR, fell inside the second family, as the audit confirmed.
2. **A mechanism outside these families has to build its own access** (readers). CFU does exactly that. The measured gains — learning cost, retention, wording transfer at equal accuracy — come from that design choice: conjunctive units fire only on their own entity and relation.
3. The weaknesses come from that same choice:
   - with no relation "none" option, CFU leaks;
   - lookalike entities are falsely recognized;
   - the per-token output units cap accuracy on multi-token answers.
4. **Next step, if pursued:** a v3 needs a calibrated rejection for unlearned relations and a better scheme for multi-token answers. It must be pre-registered fresh, on seeds never used here: 0–3 have all been seen.
