# Inference Consolidation — learning by understanding, not by error

*Version 0.1 · 2026-10-19 · Status: **untested; core mechanism NOT novel**. A deeper search on 2026-10-19 found that the core (with-context vs without-context states as targets, written by closed-form ridge least squares layer by layer, no backprop) was already published as "Transmuting prompts into weights" (arXiv 2510.08734, Oct 2025). See §6. What remains here are incremental changes plus open questions about that existing method.*

Labels: **[Verified]** primary source checked this session · **[Background]** prior knowledge, not re-fetched · **[Hypothesis]** my conjecture.

---

## 1. The problem with how gradient descent learns new information

Gradient descent learns from **error**. It compares a prediction with the target at the output, differentiates that mismatch backward through every layer, and nudges every weight a small step. For acquiring new information this is strikingly inefficient:

- **Exposures.** Storing a fact at a language model's full capacity (2 bits per parameter) takes about **1000 exposures**; at 100 exposures, capacity halves [Verified: Allen-Zhu & Li, Physics of LMs 3.3].
- **Generalization.** A model fine-tuned on "A is B" cannot answer "B is A" (the reversal curse). Yet the **same model with the same text in its context** answers reversals near ceiling [Verified: Lampinen et al. 2025].
- **Interference.** Each step changes all weights a little, overwriting what is already stored (forgetting) [Background].

The second point is the key observation. **A trained network's forward pass is already a far better learner than gradient descent on that same network.** Read once, in context, a document is understood immediately and flexibly. Trained into the weights by gradient descent, it is learned slowly and brittlely.

## 2. The idea

> **Let the forward pass do the learning, and make the weights record what it inferred.**

The model reads new text c in context and becomes *informed*. Its internal states on any query q shift from h(q | ∅) to h(q | c). That shift is the model's own computation of what knowing c means, **at every layer at once**.

Inference Consolidation then solves, in closed form, for the smallest weight change that makes the *uninformed* model reproduce the *informed* states without c in context.

| | Gradient descent | Inference Consolidation |
|---|---|---|
| Learning signal | Output error, differentiated backward | **Informed − uninformed internal states**, measured forward |
| Credit assignment | Chain rule (backprop) | **The network's own inference** supplies a target for every layer |
| How weights change | Many small steps along −η∇L | **One exact solve**: the minimum-interference change that fits the targets |
| Loss function / learning rate | Required | **None**. One regularizer λ sets how strongly existing knowledge is protected |
| Exposures per document | Typically 10s–1000s | **One** |
| Gets better as the model gets smarter? | The rule itself is fixed | **Yes [Hypothesis]**: better in-context learning gives better targets |

**Why this solves the problem that sank target propagation.** Target propagation and BESTI-style methods fail because layer targets come from learned inverses or random feedback. Those targets are usually *not jointly achievable* by any network. Here, the targets for all layers are taken from **one actual forward run of the same network**, so they are consistent across layers by construction. The only open question is whether a *small weight change* can reproduce them without the context.

## 3. The algorithm

**Given:** a pretrained transformer with weights θ, new text c, and the precomputed covariance C_ℓ = E[k kᵀ] of MLP hidden activations ("keys") k at layer ℓ, estimated on general text.

1. **Probe.** Choose N probe inputs q_1…q_N about c. Sources, which are an ablation axis:
   - (a) sentences that mention c's entities;
   - (b) questions the model itself generates from c while reading it in context;
   - (c) generic continuation prompts.
   
   Evaluation templates are never used as probes.
2. **Informed pass** (forward only). Run [c ; q_i] and record the residual-stream states at q's token positions after every block: h_{ℓ+1}(q_i | c).
3. **Consolidate layer by layer** (forward only). Do this for the layers in a chosen set S, from bottom to top; j is the index of ℓ within S, starting at 0.
   - Run q_i alone through the *current, partly updated* weights. Record the MLP keys K_ℓ = [k_ℓ(q_i | ∅)] and the residual gap G_ℓ = [h_{ℓ+1}(q_i | c) − h_{ℓ+1}(q_i | ∅)].
   - Share the remaining gap across the layers still to be updated (as MEMIT does): R_ℓ = G_ℓ / (|S| − j).
   - **Closed-form minimum-interference write** to the MLP output matrix:
     $$\Delta W_{\ell} \;=\; \arg\min_{\Delta}\; \|\Delta K_\ell - R_\ell\|_F^2 + \lambda\,\mathrm{tr}(\Delta C_\ell \Delta^\top) \;=\; R_\ell\,(K_\ell^\top C_\ell^{-1} K_\ell + \lambda I_N)^{-1} K_\ell^\top C_\ell^{-1}$$
   - **Protect what was just learned:** C_ℓ ← C_ℓ + α K_ℓ K_ℓᵀ. Later consolidations then steer away from directions earlier ones used. This is the recursive-least-squares memory property.
4. *(Optional)* Repeat step 3 once or twice. This is a fixed-point refinement; it still uses no gradients.

**No `loss.backward()`, no optimizer, no learning rate.** The whole procedure can run under `torch.no_grad()`.

**What the regularizer guarantees** (elementary, exact). Over general text, the expected squared change in this layer's output is E‖Δk‖² = tr(Δ C Δᵀ). So the write is the change that **fits the new information while disturbing the layer's behavior on the general distribution as little as possible**, under the key-covariance model. Gradient descent offers no such guarantee per update.

**Connection to theory** [Verified, abstract-level]. Dherin et al. (2025) show that a context's effect on one query through one attention+MLP block equals a rank-1 update of the MLP weights. For a single query that equivalence is mathematically trivial. **The substance of this proposal is the multi-query case:** whether one low-norm ΔW reproduces the context's effect across many queries, so that it generalizes. Inference Consolidation is the least-squares aggregation of the model's *implicit* in-context weight updates, made permanent.

## 4. Cost accounting

| Item | Cost |
|---|---|
| Informed and uninformed passes | ~2 forward passes over N probes per document. **No backward passes** |
| Solve per layer | N×N inverse (N ≈ 10–100) plus products with C_ℓ⁻¹; negligible |
| One-time setup | C_ℓ from about 10⁷ tokens of general text, forward only (as MEMIT does) |
| Memory | C_ℓ⁻¹ of size d_ff × d_ff per edited layer (about 80 MB at d_ff = 4864, fp32) |
| Compared with gradient descent | Fine-tuning on c for E epochs costs about 3F per token per epoch, plus optimizer state |

## 5. Honest limits

1. **Not a from-scratch pretraining algorithm.** It needs a model that already learns in context, so gradient descent still builds the learner. It replaces gradient descent where gradient descent is worst: **acquiring new knowledge, continual learning, and adaptation after pretraining.** Longer term [Hypothesis]: once in-context learning emerges *during* pretraining, an increasing share of learning could be handed to consolidation.
2. **It inherits in-context errors.** If the model misreads c in context, consolidation stores the misreading. There is no external error signal.
3. **Accumulation.** Repeated closed-form edits are known to degrade models after thousands of edits (lifelong editing collapse) [Background]. The covariance update in step 3 is meant to counter this, but that is a hypothesis.
4. **Only MLP weights are written.** Knowledge that requires changed attention routing may not consolidate.
5. **Probe coverage.** Generalization beyond the probes is the central uncertainty, not a given.

## 6. Novelty status

**Correction (2026-10-19): the core mechanism already exists.**

| Work | What it does | Difference from this document |
|---|---|---|
| **"Transmuting prompts into weights" (arXiv 2510.08734, Oct 2025)** [Verified, full-text summary] | Aggregates Dherin-style per-token patches into one token-independent "thought patch". Targets come from a **with-context pass**, approximated by a **without-context pass**. Uses **closed-form ridge least squares, layer by layer, applied sequentially**. No backprop. Tested on arithmetic, detoxification, translation, country↔capital, and synthetic key-value injection | **Same core.** It mostly uses no regularization (ρ = 0) and names regularization as future work. It does not test sequential/continual injection, side effects on unrelated behavior, reversal, multi-hop, or gradient-descent baselines. **Reported weakness:** key-value injection falls from 91% on the probe templates to **42.7% on different templates** at k = 32; country→capital is 47.6% vs 79.0% in context |
| "Equivalence of Context and Parameter Updates in Modern Transformer Blocks" (arXiv 2511.17864; ICML 2026 per secondary listing) [Verified, abstract] | Exact rank-1 MLP patches (plus an RMSNorm-scale patch) for Gemma-style blocks; constructive extension to L-layer models with an algorithm | Theory and algorithm for exact per-context equivalence |
| "Prompt Compression via Activation Aggregation" (2026); "PatchKV" (2026) [Verified, titles/snippets only] | Related context-to-weight and activation-aggregation methods | Not read in detail |

**Revised assessment.** Inference Consolidation's core is category 3: an existing method. What this document adds is incremental:
1. Covariance-weighted minimum-interference writes (MEMIT's known regularizer).
2. Continual covariance accumulation to protect earlier writes (a known RLS/OWM-style idea).
3. Probe design aimed at generalization.
4. An evaluation the original paper lacks: held-out templates, reversal, multi-hop, interference, and a gradient-descent context-distillation baseline using the same probes.

**The open problem worth attacking** is the existing method's generalization gap (91% → 42.7% on unseen templates): can knowledge consolidated without gradients ever generalize the way in-context learning does?

Other prior work found earlier:

| Work | What it does | Difference |
|---|---|---|
| Dherin et al. 2025, *Learning without training* [Verified] | Proves context ≡ an implicit rank-1 MLP update per query | Theory and analysis. Does not use multi-query aggregation as a learning rule |
| Chen et al., ICML 2024, *Exact conversion of ICL to weights* [Verified] | Folds ICL demonstrations into bias terms; exact for linearized attention, approximate on GPT-2 | Bias-only, per-context conversion; no state targets per layer and no minimum-interference write |
| MEMIT / ROME [Background; Verified via 2026 citations] | Closed-form covariance-weighted least-squares writes of facts | **Targets come from gradient descent** on a value vector, for (subject, relation, object) triples. This proposal takes targets from in-context states for any text, with no gradients |
| Context distillation / prompt baking [Background] | Trains the model without c to match the model with c | Learns by **gradient descent** on output KL |
| Lampinen et al. 2025 [Verified] | Augments fine-tuning data with in-context inferences | Still gradient descent on text |
| IKE / DR-IKE [Verified] | Edit knowledge through prompts only | Weights never change |
| Infinite-parameter LLMs (2026) [Verified, abstract] | Learned generator maps live data to weights | Requires training a generator |
| *Through the Looking Glass* (2026) [Verified, abstract] | Installs associations into spare units with key/value read from weights | Not driven by in-context states |

**Original assessment (2026-10-18, superseded):** "not found in these searches; novelty unconfirmed." The deeper search on 2026-10-19 found 2510.08734 (above). This is recorded deliberately as an example of why "not found" ≠ "does not exist".

## 7. Falsifiable hypothesis

On fictional-fact documents a small pretrained model has never seen, **one** Inference Consolidation pass per document:

- **H1 (transfer):** reaches no-context QA accuracy on *held-out* question templates of ≥ 70% of in-context accuracy.
- **H2 (learning rule matters):** matches gradient-descent context distillation that uses the *same probes and targets*, at ≤ 1/5 of its compute.
- **H3 (inherits ICL generalization):** with *forward-direction probes only*, reversal-question accuracy is clearly above gradient-descent fine-tuning on the same documents, which shows the reversal curse.
- **H4 (interference):** after 1000 consolidated documents, general-text perplexity rises < 2%, and accuracy on the earliest documents drops < 10 points.

## 8. Decisive first experiment (pre-registration draft)

- **Model:** Qwen2.5-0.5B (main) and 1.5B (replication). Both fit on the RTX 5060 for forward passes. **Download needs your approval** (~1–3 GB).
- **Data:** generated locally. 1000 fictional people × 5 attributes, one short biography each, with linked pairs (spouse, employer) for two-hop questions. General text for C_ℓ and perplexity: WikiText-103 (download needs your approval).
- **Conditions:**
  1. In-context (upper bound).
  2. Gradient-descent fine-tuning on the biographies, at 1/3/10/30 epochs with LR tuned (full fine-tune for 0.5B, LoRA for 1.5B).
  3. Fine-tuning plus Lampinen-style in-context-inference augmentation.
  4. **Gradient-descent context distillation with identical probes:** the head-to-head that isolates the learning rule.
  5. MEMIT on extracted triples.
  6. **Inference Consolidation.**
- **Ablations:**
  - layer set S (single middle layer, middle third, all layers);
  - C-weighted versus plain ridge (C = I), which tests the interference claim;
  - with versus without the continual covariance update;
  - probe source (a/b/c);
  - one pass versus refinement.
- **Metrics:**
  - no-context accuracy on held-out templates, reversals and two-hop questions;
  - accuracy on early documents after later ones are consolidated;
  - general perplexity;
  - FLOPs and wall-clock;
  - all with 3 seeds (data generation and probe sampling).
- **Kill criteria:**
  - < 30% of in-context accuracy on held-out templates;
  - success only on templates used as probes;
  - no compute advantage over gradient-descent context distillation at matched accuracy;
  - > 10% perplexity increase or > 20-point forgetting after 1000 documents.
- **Budget:** < 10 GPU-hours on the laptop.

**Outcome map:**
- *Pass:* a gradient-free learning rule with one-shot acquisition.
- *H1 passes but H3 fails:* a fast, safer alternative to fine-tuning; still useful, and not a new kind of generalization.
- *H1 fails:* in-context states cannot be compressed into low-norm weight changes, which is a measurement worth publishing about where in-context knowledge lives.

## References

- Allen-Zhu & Li, *Physics of Language Models 3.3: Knowledge Capacity Scaling Laws* (ICLR 2025) — https://arxiv.org/abs/2404.05405
- Lampinen et al., *On the generalization of language models from in-context learning and finetuning* (2025) — https://arxiv.org/abs/2505.00661
- Dherin et al., *Learning without training: The implicit dynamics of in-context learning* (2025) — https://arxiv.org/abs/2507.16003
- Chen et al., *Exact Conversion of In-Context Learning to Model Weights in Linearized-Attention Transformers* (ICML 2024) — https://proceedings.mlr.press/v235/chen24r.html
- Berglund et al., *The Reversal Curse* (2023) — https://arxiv.org/abs/2309.12288
- Zheng et al., *Can We Edit Factual Knowledge by In-Context Learning?* (EMNLP 2023) — https://aclanthology.org/2023.emnlp-main.296
- *Through the Looking Glass: Directly Reading and Writing Transformers* (2026) — https://arxiv.org/abs/2609.10210
- *Infinite-Parameter LLMs: Generating and Adapting Weights from Live Data* (2026) — https://arxiv.org/html/2609.18842
- [Background] Meng et al., ROME (2022) and MEMIT (2023); Snell et al., *Learning by Distilling Context* (2022); Gupta et al. on lifelong editing collapse (2024).
