# Consolidated Reading — a gradient-free learning rule keyed on what the model understood

*Version 0 · 2026-10-19 · Status: mechanism defined and implemented; experiment in progress (§5). Prior-art search done **before** presenting (§4).*

Code: [src/lalgo/consolidation.py](../src/lalgo/consolidation.py) · experiment: [experiments/exp1_bioworld.py](../experiments/exp1_bioworld.py) · world: [benchmarks/bioworld.py](../benchmarks/bioworld.py) · tests: [tests/test_consolidation.py](../tests/test_consolidation.py)

## 1. The diagnosis: gradient descent writes knowledge onto the wrong tokens

When a model trains on "A leads project B", gradient descent's only learning signal is the error in predicting each next token. The fact "A → B" is therefore stored by changing how the *preceding* tokens (A, "leads", "project") push toward B. Nothing ever trains B's own representation to point back at A, because B is the *predicted* token, not the cause of a prediction.

That single asymmetry explains three well-documented failures:
- **The reversal curse.** A model trained on "A is B" cannot answer "who is B?" [Berglund et al. 2023].
- **Template-bound knowledge.** Facts become extractable only with heavily augmented, repeated phrasings [Allen-Zhu & Li 2024].
- **Exposure hunger.** Each fact needs roughly 1000 exposures to be stored at full capacity [Allen-Zhu & Li 2025].

Reading the same sentence **in context** has none of these problems. The model's representation of every entity in the sentence, B included, absorbs what the sentence says about it, and in-context answers handle reversals [Lampinen et al. 2025].

## 2. The rule

**Consolidated Reading (CR):** after reading a text once, write into the weights **what the model understood about each entity**, keyed on **that entity's own context-free representation**.

For each entity e mentioned in text c (here, person names and project codes):

1. **Informed state:** the residual stream at e's last token in `<bos> c e`. It records what the model knows about e *after reading c*.
2. **Uninformed state:** the residual stream at e's last token in `<bos> e`. It records what the weights alone know about e.
3. **Write:** across a band of layers S, from bottom to top, the smallest covariance-weighted change to the MLP output weights that closes the gap, keyed on e's context-free MLP activation k. The uninformed pass is recomputed after each layer.

$$\Delta W_\ell = R_\ell\,(K^\top C_\ell^{-1} K + \lambda I)^{-1} K^\top C_\ell^{-1}, \qquad R_\ell = \frac{\text{remaining gap}}{\text{layers left}}$$

All entities in a batch are solved jointly. C_ℓ is the second moment of keys on general data, so the write is the change that **disturbs the layer's behaviour on general inputs the least** while fitting the targets. Optionally, C_ℓ absorbs written keys so that later writes avoid earlier ones.

**What is absent:**
- no loss function;
- no backpropagation;
- no learning rate (only λ, which sets how strongly old behaviour is protected);
- no question templates, answers, or relation labels;
- one exposure per text.

**What changes compared with gradient descent:**

| | Gradient descent | Consolidated Reading |
|---|---|---|
| Learning signal | Next-token error, propagated backward | Difference between the model's informed and uninformed representation of each entity, measured forward |
| Where a fact is stored | On the tokens that *predict* it (A) | On **every entity the text is about** (A *and* B) |
| Exposures | Many | One |
| Direction | Forward only (the reversal curse) | Symmetric by construction *if* the informed states carry the information (the hypothesis tested in §5) |

## 3. Predictions (pre-registered before running §5)

- **P1 (one-shot):** after one exposure and zero gradient steps, no-context accuracy on new people is far above chance and above gradient-descent fine-tuning at 1 exposure.
- **P2 (reversal):** accuracy on "who leads project P S?" is clearly above gradient-descent fine-tuning at *any* tested exposure count, since GD should show the reversal curse.
- **P3 (beats answer-position consolidation):** CR beats the QF/Transmuting-style baseline on reversals. That baseline is given forward questions with answers as probes; CR is given no questions at all.
- **P4 (no collateral damage):** known-people accuracy and in-context accuracy drop by ≤ 5 points.
- **Kill:** if the activation-patching upper bound (the in-context entity state transplanted directly into the question) does not beat the no-learning baseline, then entity states do not carry the knowledge in a usable form and the mechanism fails at its premise.

## 4. Prior-art search (done before presenting)

Searches on 2026-10-19 covered:
- gradient-free consolidation of context into weights;
- entity-keyed / contextualized-entity consolidation;
- activation-patching transfer of in-context entity states;
- bidirectional editing and the reversal curse;
- consolidation during pretraining;
- hybrid gradient-descent plus closed-form associative writes.

| Closest work | What it does | Difference |
|---|---|---|
| QF (Qi, arXiv 2507.04300, Jul 2025) [read in full] | Instruction-plus-query pass vs query-only pass at **query/answer positions**, one layer, min-Frobenius closed-form write; one-fact demonstration | Targets at answer positions of a given question; needs the question and its answer; no covariance weighting; no reversal test |
| Transmuting prompts into weights (arXiv 2510.08734, Oct 2025) [read via summary] | Same idea scaled up: ridge least squares, layer by layer, **all query/answer positions** | Template-bound: 91% → 42.7% on unseen templates; no reversal, interference or GD comparison |
| ROME / MEMIT [background] | Closed-form covariance-weighted writes keyed on the subject's last token | **Targets found by gradient descent** for a given (subject, relation, object) prompt |
| FAAST (arXiv 2605.04651, 2026) [abstract] | Closed-form fast weights from labelled examples at test time | Supervised labels; not context-derived entity states |
| SCoL (arXiv 2605.07076, 2026) [read via summary] | Consolidates contexts by **gradient descent** on LoRA adapters, with meta-RL choosing layers | Gradient-based; no reversal evaluation |
| BIRD (arXiv 2310.10322) [abstract] | Bidirectional knowledge-editing objectives | Gradient-based targets for given triples |
| Dherin et al. 2025; arXiv 2511.17864 [abstract] | Theory: context ≡ implicit rank-1 MLP patches per token | Per-token equivalence, not a learning rule |

**Not found:** gradient-free consolidation whose probes are **bare entity mentions** (no questions, no answers, no relations), keyed on the **entity's own representation**, applied to **every entity in a text**, and tested against gradient descent on one-shot acquisition and the reversal curse.

**Classification:** an existing family (gradient-free context-to-weight consolidation, 2025) applied in a new way, with a new mechanistic claim: storing knowledge at every entity's representation instead of at the predicting tokens.
- **Novel:** where the credit goes, and the probe-free, template-free formulation.
- **Not novel:** the closed-form, covariance-weighted write (MEMIT) and the informed-versus-uninformed principle (QF, Transmuting).
- "Not found" ≠ "does not exist".

## 5. Experiment 1 — synthetic biography world (seed 0; seed-1 replication in §5.6)

**Setup.**
- **Base model:** a 6-layer, d = 256 transformer trained from scratch by gradient descent (20k steps) on 2000 "known" people. 1600 have biographies plus questions answered from memory; 400 have biographies only. Training also includes in-context episodes.
- **New people:** 1000 people never seen in training, split into 500 validation and 500 test. Each must be learned from **one** biography exposure and is then questioned **without context**.
- **Selection:** every method's hyperparameters are chosen on validation people under a rule that disqualifies a configuration if known-people or in-context accuracy drops by more than 5 points. Results are reported on test people.

Raw logs and JSON: `results/exp1/`.

### 5.1 The base model reproduces the reversal curse

Biography-only people (about 400 exposures each) are answered **100% forward and 0% in reverse**. Known people trained with reverse questions reach 100%.

### 5.2 Consolidated Reading (entity-keyed) fails at its premise — kill criterion met

- **Patching upper bound:** transplanting the in-context entity state into the context-free question gives 0–3%, the same as no learning.
- **Linear probe:** in-context *name* states do not contain the person's attributes (chance level). In-context *code* states do contain the person's name (~50–60% vs ~1%).
- **Donor patching:** moving a known person's entity state transfers 0–2% of their facts, while moving the answer-position state transfers 100% (city). **In this model, even knowledge learned by gradient descent does not live at the entity token**: both the memory and the in-context pathway compute answers at the answer position.
- **Writes:** with neutral probes, writes destroyed known knowledge at every λ. The cause was measured: the informed-minus-uninformed gap at the entity has about the same norm as the state itself (31–56 vs 33–60). It mostly encodes "there is some context", not knowledge.

**Verdict:** CR as specified fails in this toy. It remains untested in pretrained LLMs, where facts *are* known to be stored at the subject's last token (the basis of ROME and MEMIT). This toy is therefore not a faithful proxy for CR's premise.

### 5.3 What works: answer-position states, asked for by the model itself

Teacher-forced transplant of the in-context state at the **answer-producing positions** gives 100% on every question type, including reverse, from layer 2 on. The contrastive variant (subtracting a control biography) gives 64–99%. Contrastive targets did not help the actual writes.

### 5.4 Self-Questioned Consolidation (SQC)

**Procedure:**
1. The model asks itself every question form it knows about the new text, forward and reverse.
2. It answers in context; its own answers are used, never labels.
3. The answer-position states are written in closed form into MLP output weights.

There are no gradients. Test results, accuracy without context:

| New people learned at once | SQC (1 exposure, 0 gradient steps): city / job / proj / **rev** | known-people (mean) | GD on biographies, 10 exposures: city / job / proj / **rev** |
|---|---|---|---|
| 10 | 0.90 / 1.00 / 1.00 / **1.00** | 1.00 | 0.40 / 0.10 / 0.00 / **0.00** |
| 50 | 0.44 / 0.96 / 0.88 / **1.00** | 0.99 | 0.18 / 0.24 / 0.10 / **0.00** |
| 100 | 0.47 / 0.85 / 0.68 / **0.98** | 0.95 | — |
| 250 | 0.23 / 0.39 / 0.08 / **0.17** | 0.99 | 0.20 / 0.18 / 0.12 / **0.00** |
| 500 | 0.09 / 0.11 / 0.01 / **0.06** | 0.96 | 0.30 / 0.27 / 0.12 / **0.00** |

Ablation: with forward probes only, reverse accuracy is 0.00.

### 5.5 The decisive control: gradient descent on the *same* self-generated data

Gradient descent is given exactly SQC's data (one biography plus the model's own question–answer pairs), with LR tuned per setting. Mean of the four question types:

| People | SQC, 1 write | GD, 1 epoch | GD, 3 epochs | GD, 10 epochs |
|---|---|---|---|---|
| 10 | **0.98** | 0.10 | 0.35 | 0.60 |
| 50 | **0.82** | 0.03 | 0.18 | 0.81 |
| 100 | 0.75 | 0.04 | 0.18 | **0.90** |
| 250 | 0.21 | 0.04 | 0.22 | **0.98** |
| 500 | 0.07 | 0.03 | 0.26 | **0.98** |

**Conclusions (adversarial reading):**
1. **The reversal curse is broken by the self-questioning *data*, not by the learning rule.** Gradient descent on the same data learns reverses perfectly in 10 epochs. This is consistent with Lampinen et al. 2025.
2. **The closed-form write is better only in a narrow regime:** one-shot learning of small batches (≲100 people here), where gradient descent needs about 10 epochs to match. Beyond that, closed-form write capacity (fixed keys, d_ff = 1024) collapses and gradient descent wins decisively. This mirrors the known capacity limits of closed-form editors such as MEMIT.
3. **Novelty of SQC:** a combination of QF/Transmuting-style answer-position writes with self-generated bidirectional questions (prompt-distillation / SEAL / Lampinen-style). Category 3, incremental. No search found it published, but it is not a new kind of learning.

### 5.5b Capacity check: spreading writes over more layers

Validation people, mean accuracy over the four question types (`results/exp1/capacity_layers_seed0.json`):

| People | Layers written | λ | new | rev | known-people |
|---|---|---|---|---|---|
| 250 | 2–4 | 1e4 | 0.22 | 0.19 | 0.99 |
| 250 | 1–5 | 1e4 | **0.41** | 0.38 | 0.99 |
| 250 | 1–5 | 3e3 | 0.67 | 0.98 | 0.83 |
| 500 | 1–5 | 1e4 | 0.18 | 0.16 | 0.89 |

Capacity grows with the number of written dimensions, consistent with a fixed-key capacity limit (rank ≤ d_ff per layer). That limit is far looser in large models: for example, 24 layers × 4864 ≈ 1.2e5 key dimensions in a 0.5B-parameter LLM vs 6 × 1024 here.

**Hypothesis, not shown:** SQC's one-shot regime widens with model size. Even at 250 people, same-data gradient descent with 10 epochs (0.98) beats the best safe SQC (0.41).

### 5.6 Replication

Seed 1 uses a new base model, new people, and new tuning (`results/exp1/*seed1*`). Its base model also shows the reversal curse: biography-only people are answered 100% forward and 0% reverse. Mean test accuracy over the four question types:

| People | SQC, 1 write | GD on biographies, 10 exp. (rev) | GD same data, 1 ep | 3 ep | 10 ep |
|---|---|---|---|---|---|
| 10 | **0.95** (rev 1.00) | 0.05 (0.00) | 0.15 | 0.45 | 0.78 |
| 50 | 0.85 (rev 1.00) | 0.06 (0.00) | 0.07 | 0.24 | **0.99** |
| 100 | 0.74 (rev 0.97) | 0.06 (0.00) | 0.06 | 0.30 | **0.98** |

The pattern replicates:
- In the **one-shot regime**, SQC beats gradient descent on the same data by a wide margin (0.74–0.95 vs 0.06–0.15 after one epoch).
- Gradient descent catches up at about 10 epochs and overtakes SQC from 50 people up.
- Gradient descent on biographies alone never learns reverse facts.

## 5.7 Failed: retro-associative plasticity (a Hebbian term added to gradient descent)

**Idea:** gradient descent stores only "context → next token". Add a Hebbian outer product to each MLP's output-weight update so that units active at position t also emit the MLP input from position t−1, i.e. "token → the context that predicted it". There is no reversed data and no new loss ([src/lalgo/retro.py](../src/lalgo/retro.py)). I found no prior reversal-curse fix of this kind; published fixes change the data, the objective, the model class, or the regularization.

**Result:** trained from scratch, seed 0, 20k steps. Biography-only reverse accuracy stays **0.000** at α = 0.3 and **0.0025** at α = 1.0, against 0.0 for the baseline. The term also slows forward learning, and at α = 1.0 it damages in-context reading (city and job collapse).

**Interpretation:** consistent with "The Illusion of Latent Generalization" (arXiv 2604.04943). Reverse answers require training signal in which the source entity is a *prediction target*; echoing representations backward does not create an output pathway.

## 5.8 Write-then-Consolidate (WTC): the result that survives a fair comparison

**Procedure:**
1. **Fast, gradient-free:** one Self-Questioned Consolidation write (closed form, layers 1–5).
2. **Slow:** gradient descent on the *same* self-generated data (with the same 50% replay as the baseline) for 1 or 3 epochs.

Configurations and LR are selected on validation people; test people are reported. Code: [experiments/exp1h_write_then_consolidate.py](../experiments/exp1h_write_then_consolidate.py), compute accounting: [experiments/exp1i_compute_matched.py](../experiments/exp1i_compute_matched.py).

**Compute.** Tokens are counted by instrumenting every forward pass (forward = 1 unit, forward + backward = 3). One gradient-descent epoch with replay costs 160,908 / 401,502 / 802,620 units for 100 / 250 / 500 people. One write costs 65,300 / 163,250 / 326,500 units, **0.41 epoch-equivalents** in all three cases. Generating the self-questions costs 0.11 epoch-equivalents, shared by both methods.

**Test accuracy** (mean of city / job / project / reverse, no context):

| Seed | People | WTC: write + 3 epochs (≈3.4 epoch-eq.) | GD alone: 3 ep | 5 ep | 10 ep | Known-people after WTC (min over 4 types) |
|---|---|---|---|---|---|---|
| 0 | 100 | **1.00** | 0.18 | 0.48 | 0.90 | 0.885 |
| 0 | 250 | **0.995** | 0.22 | 0.57 | 0.98 | 0.95 |
| 0 | 500 | **0.96** | 0.26 | 0.69 | 0.98 | 0.885 |
| 1 | 100 | **0.99** | 0.30 | — | 0.98 | 0.96 |
| 1 | 250 | **0.98** | 0.27 | — | 0.98 | 0.92 |
| 1 | 500 | 0.93 | 0.34 | — | **0.99** | **0.37** (known reverse facts damaged) |

**What this establishes in this setting:**
- WTC reaches the accuracy of 10 tuned gradient-descent epochs on identical data with ≈3.4 epoch-equivalents of compute: **≈2.9× less compute**. That holds at 100–250 people on both seeds, and at 500 people on seed 0.
- At equal or greater compute, gradient descent alone is far behind: 5 epochs gives 0.48–0.69.
- A single write plus 1 epoch (≈1.4 epoch-eq.) already gives 0.96 (seed 0) / 0.86 (seed 1) at 100 people.

**Caveats:**
1. At 500 people on seed 1, WTC damaged known reverse facts (0.37), and validation-based selection did not catch it. Retention at scale is not solved.
2. It is a tiny model (6 layers, d = 256), a synthetic world, and one question template per relation, so generalization across paraphrases is untested.
3. Both methods rely on the self-generated questions; the reversal fix comes from that data, not from WTC.
4. It is a composition of existing parts (QF / Transmuting-style closed-form writes, self-generated questions, gradient-descent fine-tuning).

**Prior-art search (2026-10-19):**
- Found: edit-then-fine-tune *retention* studies (edits are fragile under later fine-tuning, arXiv 2507.14198); gradient-based sleep/consolidation (arXiv 2606.03979); routing plus SFT memory (arXiv 2608.22215); SCoL (meta-RL plus LoRA).
- Not found: a gradient-free closed-form write of the model's own self-questioned answer states, used to **accelerate** gradient-descent knowledge acquisition at matched compute.

**Mechanism (hypothesis):** the write places the model where the answers are already mostly correct. Gradient descent then spends its steps redistributing the stored associations into its own distributed storage, instead of discovering them from small steps.

## 6. Status of the goal "invent something that does not exist and changes gradient descent"

| Candidate | Exists? | Changes the learning rule? | Works here? |
|---|---|---|---|
| Consolidated Reading (entity-keyed, probe-free, gradient-free) | **Not found** in literature | Yes: forward-only targets, closed-form writes, no loss or backprop | **No** (premise false in this toy); untested in pretrained LLMs |
| Contrastive consolidation targets | Not found | A target-construction change | Did not help writes |
| Self-Questioned Consolidation | Its parts exist; the combination was not found | Yes (gradient-free) | **Yes, but only one-shot at small scale.** Same-data gradient descent wins at scale |
| Retro-associative plasticity (Hebbian term inside gradient descent) | Not found | Yes | **No** (reverse stays 0%) |
| **Write-then-Consolidate** (gradient-free fast write + short gradient-descent consolidation) | Combination not found (§5.8) | Yes: learning = closed-form write of self-understood knowledge, then gradient descent | **Toy only.** In the toy it matched 10-epoch gradient descent at ≈2.9× less compute. **On Qwen2.5-0.5B it fails the pre-registered gates** (docs/03 §5): the speed-up is wording-bound memorization (held-out wordings 0.30–0.36) that destroys existing knowledge (R_facts 0.06–0.13). **Stopped.** |

**Next decisive test**, which needs your approval for downloads: run CR and SQC on a real pretrained LLM (e.g. Qwen2.5-0.5B, ~1 GB, plus the `transformers` library). Real LLMs store facts at entity tokens, so CR's premise can actually be tested there.
