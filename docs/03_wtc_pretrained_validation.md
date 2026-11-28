# Write-then-Consolidate on a pretrained LLM: compute-matched validation

*Version 1 · 2026-10-19 · Status: **complete — WTC failed its pre-registered gates and is stopped** (§5.4). The gates in §3 were written before any pretrained-model WTC result; the amendments in §4a were made before the results they could affect.*

## 1. Question

Does Write-then-Consolidate (WTC) give a genuine, repeatable advantage over gradient descent (GD) on a pretrained model, when both methods receive exactly the same generated data and every FLOP is counted?

If yes, is the advantage more than (a) the generated supervision both methods share, or (b) a better starting point for GD?

WTC (from docs/02 §5.8):
1. **Write (gradient-free).** One closed-form, covariance-weighted least-squares write into MLP `down_proj` weights over a band of layers. It moves the no-context residual states at answer-producing positions toward the in-context ("informed") states. The questions and answers are the model's own (Self-Questioned Consolidation, SQC).
2. **Consolidate.** k epochs of GD on the same self-generated data.

## 2. Setup (fixed before results)

**Model.** Qwen2.5-0.5B base: 24 layers, d = 896, d_ff = 4864.
- MLP weights are kept in fp32 so that small updates are not lost to rounding; everything else is bf16.
- All forward passes run under bf16 autocast.

**World.** Fictional people, each with five facts: birth city, job, instrument, a uniquely named company they founded, and the reverse relation (company → founder).
- Each person gets one biography of 4 sentences in random order: the single exposure.
- Names and company names are invented, so the base model cannot know them. Base no-context accuracy is reported as the floor.

**Templates.**
- 2 *training* question templates per relation. These are the only ones used to generate data for either method.
- 3 *held-out* templates per relation, used for evaluation only: never written, never trained on, never used for selection.

**Generated supervision (identical for both methods).** For every person and training template, the model answers the question with the biography in context (greedy decoding, its own answer, never the label). The data is:
- the biography (language-model loss on all tokens);
- the (question, self-answer) pairs (loss on answer tokens).

GD-alone and WTC's consolidation phase train on this exact list. WTC's write uses the same pairs and the same biography.

**People.** Validation people (hyperparameter selection) and test people (reported) are disjoint. Both sets are the same size *n* ∈ {300, 1000}. There are 3 seeds; each seed redraws the world's people, biography order and data order.

**Metrics** (test people; all accuracy is greedy-match of the gold answer, **without context**):
- **A_train:** mean accuracy over the 5 relations on the training templates.
- **A_heldout:** the same on the held-out templates.
- **R_facts:** accuracy on real-world facts the base model answers correctly (≈100% before learning; test half of the set).
- **R_kl:** mean per-token NLL increase on 200 × 128-token samples drawn from the base model. Its expectation equals the per-token KL(base ‖ edited).
- **R_icl:** in-context accuracy on biographies of *other* fictional people (checks that reading ability is intact).

**Compute.** Analytic FLOPs for every pass that is actually run. Wall-clock is secondary and noisy, because the GPU is shared with another job.
- **Forward:** 2·P FLOPs per token for each matrix that is touched, plus attention.
- **LM head:** counted only where logits are computed.
- **GD backward:** activation gradients from the loss down to the lowest trainable layer, plus weight gradients for trainable matrices only.
- **Write:** one informed pass, one truncated uninformed pass per written layer, K^T K / K^T R accumulation and the d_ff×d_ff solve.
- **WTC covariance:** the general-text key covariance C is reported **inside** WTC's cost (primary) and also amortized (secondary).
- **Self-QA generation:** shared by both methods, reported separately.

**Tuning budget, symmetric.** Selection is on validation people. The selection score is mean A_train on training templates, subject to a retention filter: validation R_facts may drop at most 3 points.
- **GD:** at each epoch budget e ∈ {1, 2, 3, 5, 8, 12}, cosine schedule to the budget, LR ∈ {1e-5, 3e-5, 1e-4, 3e-4}. The trainable set (all `down_proj`, or all MLP weights of a middle band) is chosen once in a pilot.
- **WTC:** write band ∈ 3 options × λ ∈ 3 values, then consolidation at e ∈ {0, 1, 2, 3} with the same LR grid and schedule as GD.

## 3. Pre-registered gates

Let A\* be the best test A_train GD reaches at any budget ≤ 12 epochs, and C_GD(x) the compute GD needs to reach accuracy x (interpolated along its tuned budget curve).

| Gate | Pass condition | Must hold |
|---|---|---|
| **G1 compute advantage** | WTC reaches 0.9·A\* with ≤ 0.5 × C_GD(0.9·A\*), covariance cost included | every seed, both n |
| **G2 retention** | at that point, R_facts drop ≤ 3 points from base and ≤ 2 points worse than GD at its matching point; R_icl drop ≤ 3 points; R_kl ≤ 1.5× GD's | every seed, both n |
| **G3 unseen templates** | WTC's A_heldout at that point ≥ GD's A_heldout at its matching point − 3 points | every seed, both n |
| **G4 beyond initialization** (classification) | WTC's best A_train or A_heldout (≤ 4 epoch-equivalents) exceeds GD's best at any budget ≤ 12 epochs by ≥ 5 points | ≥ 2 of 3 seeds at both n |

**G4 diagnostics (reported, not gates):**
- **Write alone:** test accuracy after the write with 0 epochs.
- **Shuffled-target write + GD:** the write's targets are permuted across positions. This checks whether the write helps through its *content* or merely through a perturbation.
- **Supervision share:** GD on the biography alone vs GD on biography + self-QA, both at their best budget.

**Decision rule:**
- **G1, G2 or G3 fail** → WTC shows no genuine advantage. Stop WTC.
- **G1–G3 pass, G4 fails** → WTC is a *closed-form warm start for gradient descent*. It is a compute shortcut whose gains come from initialization plus shared generated supervision. Document it as such and **stop treating it as a new learning algorithm**.
- **All pass** → WTC continues as a candidate mechanism.

**Falsifiers stated in advance:**
- If GD tuned per budget reaches 0.9·A\* within 2× of WTC's compute, the docs/02 claim of a ≈2.9× saving does not transfer to pretrained models.
- If held-out-template accuracy of written knowledge collapses (as in Transmuting Prompts into Weights, 91% → 42.7%), WTC's write stores template-bound associations.

## 4. Known threats

- **Under-tuned GD.** The LR grid spans 1.5 orders of magnitude, with a schedule matched to each budget. The batch size is fixed at 16 sequences; a sensitivity check is run at 8 / 32 if results are close to a gate.
- **Selection leakage.** Held-out templates and test people are never used for any choice.
- **Self-answers that are wrong.** In-context accuracy of the self-answers is reported; both methods learn the same errors.
- **bf16 noise in the write targets.** The residual states are bf16. If the write fails, an fp32 rerun of one configuration checks whether precision is the cause.

## 4a. Amendments (from pilots on seed-0 *validation* people, made before any main-run or test result)

Pilot logs: `results/exp2/pilot*_n300*.{log,json}`.

**A1 — Retention protection for both methods.**
- **Problem.** Without protection, both methods destroyed real-fact retention:
  - GD: R_facts fell from 0.99 to 0.27–0.64 after a single epoch at LR 3e-6–3e-5;
  - the write: 0.07–0.55.
- **Mechanism, read off the outputs.** Both methods learn the fictional world's *answer prior*:
  - after the write, "capital of France?" gives "Budapest", Germany gives "Dublin";
  - after GD, France gives "Vienna".
- **Remedy.** Both methods get the same replay pool:
  - 2,000 questions the base model posed itself (1,000 long-form, 1,000 factoid), with its own greedy answers;
  - questions mentioning any retention-fact entity are removed;
  - plus 1,000 base-model text samples.
- **How each method uses it.**
  - GD: every step runs one pass on 16 new items and one on 16 replay items. Replay items are capped at 48 tokens and length-bucketed. The loss is ½ new + ½ replay, with one optimizer step.
  - Write: the first 4 answer positions of each replay question are held at their original states, with weight γ. This is the closed-form counterpart of replay.
- **Replay works.** In the first GD+replay pilot (mixed batches, lr 3e-5), R_facts was 0.88 after 1 epoch and 0.905 after 2. Without replay it was 0.27–0.64.
- **Why the implementation changed.** In that pilot, mixed batches padded every new item to the length of the long replay items. That made an epoch 6× costlier (777 TFLOP vs 123 without replay), so it was replaced by the separate passes described above. This is a pure efficiency change, and both methods use the same GD code.

**A2 — Write band.**
- Bands that stop below the top layer do not work. Layers 4–15 gave ≈1% new-fact accuracy even on training wordings at λ = 1e-3.
- Reason: in context, the answer is copied by attention in layers above 15, and matching the layer-15 state does not recreate those reads.
- Bands now end at layer 23.

**A3 — Write capacity, recorded as a finding, not a change.** Write-only, band 4–23, λ = 0.01:

| People | Replay | Result |
|---|---|---|
| 20 | none | 0.97 |
| 100 | none | 0.81 |
| 300 | γ ∈ {1, 10, 100} | 0.01–0.03 |

- At 300 people the write's answer positions (≈10.5k) exceed one layer's key dimension (d_ff = 4,864).
- Retention ranges from 0.39 to 0.95 depending on γ.

**A4 — Write cost, also recorded.**
- One write at n = 300 with replay costs ≈397 TFLOP.
- That is ≈3.2 GD epochs without replay, or ≈1.6 GD epochs with replay. The toy's write cost 0.41 epoch-equivalents.

**A5 — Scales.**
- n ∈ {100, 300}, replacing {300, 1000}.
- With replay, a GD epoch at n = 1000 takes ≈4–5 min on the shared GPU. The tuning grid at that scale does not fit the budget.
- 100 and 300 bracket the measured write capacity (A3).

**A6 — Grids.**
- LR grid: set from the GD+replay pilot (below).
- GD budgets: {1, 2, 3, 5, 8} epochs. If validation accuracy is still rising by > 2 points from 5 to 8 epochs, a 12-epoch budget is added for that setting, so that A\* is not underestimated (underestimating it would favour WTC in G1).
- WTC: write configurations {band 4–23 or 12–23} × λ ∈ {0.01, 0.1} × γ ∈ {0, 10}, then 0–3 epochs.

**A7 — Retention regimes and the reduced n = 300 phase** (made during the main runs, after the n = 100 results for seeds 0–1):

1. **Two selection regimes.**
   - Pilots showed that no GD configuration that learns anything meets the 3-point R_facts rule.
   - The pre-registered rule is kept as the **strict** regime: when nothing qualifies, its fallback is "most accurate".
   - It is reported next to a **none** regime (most accurate, with retention reported).
   - Both use the same validation runs.
2. **LR search toward smaller steps.** When no learning rate qualifies under strict, the edge extension now searches downward instead of following accuracy upward.
3. **Reduced n = 300 phase.** After seeds 0–1 at n = 100, WTC had already failed G2 and G3 in both settings. The pre-registered pass condition requires every seed and both n, so no n = 300 outcome can change the decision.
   - n = 300 therefore runs WTC on **seed 0 only**, to document the over-capacity regime.
   - Seeds 1–2 at n = 300 run **GD only**: their curves are the comparator for CFU (docs/04 §10).
   - The n = 300 learning-rate grid is {1e-5, 3e-5, 1e-4, 3e-4}, the range that won at n = 100, with one edge extension.
4. **The n = 300 phase was stopped before completion** (user decision, 2026-10-19). By then neither verdict could change:
   - WTC had failed at n = 100.
   - CFU's best possible count had become 3 of 5 settings (docs/04 §13).
   - The partial seed-0 n = 300 validation runs (16 GD runs, no test) are kept in `results/exp2/main_seed0_n300.json` but are **not** used in any result.

## 5. Results

Raw files: `results/exp2/main_seed{0,1,2}_n100.{json,log}`. Gates: `experiments/analyze_exp2.py` → `results/exp2/gates_summary.json`.

### 5.1 Floors (test people, n = 100)

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Base model, no context: train / held-out wordings | 0.001 / 0.006 | 0.003 / 0.002 | 0.000 / 0.004 |
| R_facts / R_icl | 1.000 / 0.998 | 1.000 / 0.992 | 1.000 / 0.990 |
| Self-answer accuracy, in context (the generated supervision) | 0.989 | 0.996 | 0.998 |
| Self-QA generation cost (shared by all methods) | 109 TFLOP | 108 TFLOP | 108 TFLOP |
| WTC's general-text covariance (charged to WTC) | 65 TFLOP | 65 TFLOP | 65 TFLOP |

### 5.2 Test curves (n = 100, **none** regime)

The strict regime selects the same configurations except at E1, where it picks a tiny learning rate that learns nothing.

Notation:
- Cost in TFLOP. WTC's cost includes the covariance.
- Each cell is train / held-out wordings · R_facts · R_icl.
- WTC's selected write is the same in every seed and both regimes: band 4–23, λ = 0.01, **γ = 0** (no replay rows). The replay-protected writes (γ = 10) learned less and did not meet the retention rule either.

| Seed | Method | ~130 TF | ~270 TF | ~400 TF | ~540 TF | ~1090 TF |
|---|---|---|---|---|---|---|
| 0 | GD | 0.11/0.10 · 0.13 · 0.12 | 0.52/0.38 · 0.22 · 0.09 | — | 0.97/0.96 · 0.78 · 0.72 | 0.99/0.98 · 0.70 · 0.69 |
| 0 | WTC | **0.81/0.30** · 0.11 · 0.41 (write only) | 0.96/0.55 · 0.13 · 0.46 | 0.98/0.92 · 0.27 · 0.84 | 0.98/0.97 · 0.33 · 0.30 | — |
| 1 | GD | 0.08/0.08 · 0.17 · 0.09 | 0.67/0.58 · 0.10 · 0.08 | — | 0.99/0.80 · 0.21 · 0.05 | 1.00/0.95 · 0.84 · 0.95 |
| 1 | WTC | **0.79/0.35** · 0.08 · 0.34 | 0.96/0.54 · 0.08 · 0.37 | 0.98/0.81 · 0.18 · 0.54 | 0.99/0.95 · 0.30 · 0.76 | — |
| 2 | GD | 0.10/0.07 · 0.10 · 0.19 | 0.49/0.42 · 0.60 · 0.36 | — | 0.98/0.91 · 0.58 · 0.29 | 1.00/0.95 · 0.76 · 0.93 |
| 2 | WTC | **0.79/0.36** · 0.06 · 0.48 | 0.91/0.57 · 0.06 · 0.52 | 0.96/0.84 · 0.13 · 0.69 | 0.99/0.97 · 0.31 · 0.49 | — |

GD's retention is non-monotonic in the budget because the tuned learning rate differs per budget. Its best retention at full accuracy comes from a small learning rate (3e-5) run for 8 epochs.

### 5.3 Gates (n = 100; identical under both regimes)

| Gate | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| **G1 compute**: WTC compute / GD compute to reach 0.9·A\* | **pass** (0.40) | **pass** (0.46) | **pass** (0.49) |
| **G2 retention** at that point: R_facts, WTC vs GD | **fail** (0.13 vs 0.78) | **fail** (0.08 vs 0.60) | **fail** (0.06 vs 0.58) |
| **G3 held-out wordings** at that point: WTC vs GD | **fail** (0.55 vs 0.96) | **fail** (0.54 vs 0.93) | **fail** (0.57 vs 0.91) |
| **G4 beyond initialization**: best WTC − best GD, train / held-out | **fail** (−0.005 / −0.015) | **fail** (−0.003 / +0.006) | **fail** (−0.008 / +0.015) |

**G4 diagnostics (test):**

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Write only: train / held-out wordings | 0.81 / 0.30 | 0.79 / 0.35 | 0.79 / 0.36 |
| Shuffled-target write + 1 epoch (vs real write + 1 epoch) | 0.009 (vs 0.96) | 0.010 (vs 0.96) | 0.025 (vs 0.91) |
| GD on biographies only, best budget: train / held-out | 0.058 / 0.047 | 0.035 / 0.033 | 0.031 / 0.034 |

### 5.4 Verdict on WTC (pre-registered decision rule, §3)

**G2 and G3 fail on every seed. WTC shows no genuine advantage, and it is stopped.**

The G1 "speed-up" is real but hollow:
- One write reaches 0.79–0.81 on the **training** wordings for ≈ 126 TFLOP (≈ 1 GD epoch), but only 0.30–0.36 on **held-out** wordings. It is wording-bound memorization at answer positions, the failure Transmuting Prompts into Weights reported (91% → 42.7%).
- It also destroys existing knowledge: R_facts falls to 0.06–0.11, against 1.00 for the base model.
- GD consolidation brings held-out accuracy up only as it does on its own (≈ 400–540 TFLOP), and never repairs retention: R_facts ≤ 0.33 through 3 epochs.

What the diagnostics attribute the gains to:
1. **Generated supervision accounts for essentially all learning, for both methods.** GD on the biographies alone stays at 3–6%; with the self-QA it reaches 99%. This reproduces docs/02's toy finding on a pretrained model.
2. **The write contributes a starting point whose content matters** (shuffled targets ruin the model) **but which is template-bound and destructive.** It moves training-wording accuracy early; it does not move the ceiling (G4) and it costs generalization and retention.

WTC is therefore documented as *a closed-form, wording-bound warm start whose net effect on a pretrained model is negative once retention and unseen wordings are counted*. **It is not a new learning algorithm and is not pursued further.**

**What did not transfer from docs/02:**
- **The cost.** The toy's write cost 0.41 epoch-equivalents. Here a write costs ≈ 1 GD epoch at n = 100 (plus a 65 TFLOP covariance), and ≈ 1–3 at n = 300 with replay rows.
- **Retention.** The toy's damage was confined to the largest setting. Here it is catastrophic at every scale.

## 6. Summary

| Question asked by the goal | Answer from this experiment |
|---|---|
| Does WTC give a genuine, repeatable advantage over tuned GD on the same generated data? | **No.** It is faster to 90% of GD's best accuracy (G1: 0.40–0.49× compute), but only on the training wordings, and it destroys real-fact retention (G2) and held-out wording accuracy (G3) on every seed. |
| Do its gains come from generated supervision or better initialization? | **Both.** GD on biographies alone learns 3–6%; with the generated self-QA it reaches ≈ 99%. The write adds a wording-bound starting point (write alone: 0.79–0.81 train vs 0.30–0.36 held-out) whose content matters (shuffled-target control: 0.01–0.03) but which does not raise the ceiling (G4). |
| Is WTC a fundamentally new learning algorithm? | **No.** It is a closed-form warm start (a QF/Transmuting-style write) plus SEAL-style self-generated data plus GD. **Stopped.** |
| What else was learned? | Fine-tuning a pretrained model on new facts induces hallucination about real facts, even with 50% self-replay: "Who founded Alibaba?" becomes a fictional name. This retention cost appears with the learning itself at every learning rate tried, not only at large step sizes. |
