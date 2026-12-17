# PLAN.md — master plan, decision log and current status

**Read this first when taking over.** `README.md` explains the folder layout and how to run things. This file explains *why* each step was taken, what was decided, what state each line of work is in, and what is still open.

**Rule from 2026-11-28 on:** every new plan, pivot or user decision is added here (newest at the bottom of §4) *before* work starts. The detailed design and results still go in a numbered doc under `docs/` (or `new allgooooo/docs/`). This file links to them.

---

## 1. Goal and constraints

**Goal.** Find a fundamentally new way for neural networks to *learn* — a replacement for, or real alternative to, gradient descent — not a new optimizer step rule. Judge it on learning per example (data efficiency) and total cost at bounded compute, against tuned baselines.

**Standing constraints from the project owner** (apply to all future work):
1. **No optimizers.** A new step rule (Adam variants, trajectory extrapolation, preconditioners) is out of scope. The owner rejected plan v0's lead candidate on 2026-10-18 for exactly this reason.
2. **Scientific-adversary stance.** No hype. Every claim needs:
   - pre-registered gates, written before the run they judge;
   - tuned baselines with equal tuning budgets;
   - full cost accounting (including data generation and forward passes);
   - a prior-art search done **before** an idea is presented as new. Lesson from docs/01: "not found" is not "does not exist".
3. **Stop settled runs.** Once a run can no longer change a pre-registered verdict, stop it and record why.
4. **Fresh seeds.** A seed used for development or for a previous test is never reused as a test seed.

**Hardware.** One NVIDIA RTX 5060 Laptop GPU (8 GB), Windows 11, Python 3.11, PyTorch 2.14 (CUDA 13.0), transformers 5.20, scikit-learn 1.8. Every design must fit this GPU; scaling up needs rented compute and the owner's approval. The GPU was at times shared with another job of the owner's, so scripts cap memory with `GPU_FRAC`.

---

## 2. Status at a glance (as of 2026-12-17)

| # | Line of work | Doc | Status | Verdict |
|---|---|---|---|---|
| 0 | Plan v0: Identified-Dynamics Projective Integration (C1), WMG-FAS (C2), PPSD (C3) | `docs/00` | Never run | **Rejected by owner** (2026-10-18): C1 is "just another optimizer" |
| 1 | Inference Consolidation | `docs/01` | Never run | **Not novel**: core already published as "Transmuting prompts into weights" (arXiv 2510.08734) |
| 2 | Consolidated Reading → SQC → retro-plasticity → Write-then-Consolidate (toy 6-layer GPT) | `docs/02` | Done | CR premise failed. SQC matched by GD on the same data. Retro-plasticity failed. WTC looked ~2.9× cheaper in the toy model |
| 3 | WTC on Qwen2.5-0.5B, compute-matched | `docs/03` | Done (n=300 phase stopped once settled) | **Failed** its pre-registered gates; stopped |
| 4 | ARR, then Conjunctive Fact Units (CFU v0, v1, v2-pe) | `docs/04` | Done | ARR dropped (overlaps Transmuting). CFU v2-pe **mixed**: ~11× cheaper than GD, keeps real facts, but ceiling 0.79–0.90, 76% off-topic leakage, fails K3 |
| 5a | Trajectory Stitching (gradient-free MLP training by peer trajectories) | `docs/06` | Code only, dev probe; **no results saved** | None |
| 5b | Learning by Population Conditioning (LPC) | `docs/05`, [stress results](docs/07_lpc_stress.md) | Dev 99 and stress 200/201 complete. Main 100 interrupted, 101–102 unrun. | Both stress seeds pass S1–S3. Taught accuracy 100%, district on unseen pairs 7–14%. No main verdict. |
| 6 | Echo-discounted learning (EDL / LOOP-α), separate repo | `new allgooooo/` | Done; generality phase halted | **Positive in one regime**: 1.5× (30% data), 3–4× (20%), ≥6× (15%) faster grokking than tuned SGD+label smoothing, fresh seeds. No gain on clean MNIST, harmful with label noise, diverges with Adam, untested on transformers |
| 7 | Rule learning and transfer | [Exp-6/6b](docs/08_rule_discovery.md) | Complete | Exp-6 missed the transfer gate. Transitive links passed on new worlds with 94.79% cyclic and 93.65% XOR transfer at 128 pairs. Strong dependence on the supplied representation and sample count. |

Nothing is currently running.

---

## 3. Where the details live

| Question | File |
|---|---|
| Folder layout, setup, how to rerun each experiment | `README.md` |
| Prior art map for the whole field, bar any claim must clear | `docs/00` §A, `new allgooooo/docs/00` |
| Every result of lines 0–5 | `docs/00`–`docs/06` (each doc has a status line at the top) |
| EDL: the method, pre-registration, results, failures | `new allgooooo/README.md`, `new allgooooo/docs/00–03` |
| EDL: full narrative, what was never tested, why it stopped | `new allgooooo/blog/echo-discounted-learning.md` |
| EDL: every claim traced to a result file | `new allgooooo/blog/evidence-checklist.md` |
| Raw numbers | `results/` (lines 2–5), `new allgooooo/results/` (line 6) |

---

## 4. Decision log (chronological)

| Date | Decision / event | Why | Record |
|---|---|---|---|
| 2026-10-14 | Plan v0 written. Lead candidate C1 (trajectory extrapolation), with kill test Exp-0 | Training-cost reduction by a new training paradigm | `docs/00` |
| 2026-10-18 | **Owner rejected C1** as "just another optimizer". Re-scoped to a new *learning mechanism*, judged on data efficiency | Constraint 1 | this file |
| 2026-10-18 | Proposed Inference Consolidation | Gradient-free write of informed-vs-uninformed states | `docs/01` |
| 2026-10-18 | Owner brought two external plans for critique (AGSO/CPTI-SC/PAST in a `learn.md` on the Desktop; BESTI/BBTL/OS-ABC pasted in chat). Judged on evidence: BESTI ≈ target-prop + DFA + RLS; BBTL ≈ NoProp-FM; OS-ABC ≈ Taylor et al. 2016 ADMM | Owner's request | this file (`learn.md` is no longer on the Desktop) |
| 2026-10-19 | Deep search found Inference Consolidation's core in arXiv 2510.08734. Doc corrected, idea dropped | Novelty | `docs/01` §6 |
| 2026-10-19 | Consolidated Reading → SQC → retro-plasticity → WTC on toy GPT | Each step followed the previous failure | `docs/02` |
| 2026-10-19 | WTC moved to Qwen2.5-0.5B with gates pre-registered. n=300 phase stopped by owner once neither verdict could change | Constraints 2, 3 | `docs/03` §4a, §5.4 |
| 2026-10-19 | First-principles derivation: ARR (dropped, overlap) → CFU. CFU v2-pe pre-registered and replicated on seeds 1–3 → **mixed** | — | `docs/04` §10–§14 |
| 2026-10-19 ~23:27 | Trajectory Stitching coded and probed on sklearn digits (dev only). Its write-up was planned as `docs/05` but that file was then used for LPC; no results file was saved | — | `docs/06` (reconstructed 2026-11-28 from code) |
| 2026-10-19 ~23:40 | LPC: dev seed 99 run; gates kept; stress test 5b pre-registered. Test runs (seeds 100, 200) started, then halted during base training. The reason was not recorded | — | `docs/05` §4a–§4b, §5 |
| 2026-10-22 | New line in a separate repo: leave-one-out-point learning (LOOP) → echo-discounted learning (EDL). AdamW version diverged; SGD version pre-registered (Amendment A added SGD+label-smoothing baseline) and confirmed on seeds 1–4 | — | `new allgooooo/docs/01–03` |
| 2026-10-22 | EDL generality phase (MNIST, untied MLP, transformer) halted by the owner. Reason not recorded. Repo pushed to GitHub (`anonymus-k-dot/echo-discounted-learning`) | — | `new allgooooo/blog/...` "Why the work stopped" |
| 2026-11-28 | Outer folder put under git and pushed to `anonymus-k-dot/beyond-gd-knowledge-acquisition` | Handover | `README.md`, §6 |
| 2026-11-28 | Handover audit: added `README.md`, this `PLAN.md`, `docs/06`, status notes on `docs/00` and `docs/05` | Owner asked that everything needed for handover be in files | this file |
| 2026-12-17 | Owner requested step 1. Resume Exp-5b only, fix stress scoring and compare to retrieval, statistics and label-only ridge. Use 200/201, preserve the archived runner and earlier logs. | Test whether LPC transfers to new combinations with limited evidence | [Protocol and results](docs/07_lpc_stress.md) |
| 2026-12-17 | After seed 200 finished, add an explanatory check of known-label probabilities before running controls. | Quantify how much information separates model behavior vectors from labels. No change to gates or selection. | [Exp-5b](docs/07_lpc_stress.md) |
| 2026-12-17 | Completed both stress worlds. Use label ridge as the simpler comparison in future work. | Refined ridge matched selected LPC on taught and derived accuracy without 6,000 known-entity probes per world. Neither showed convincing district transfer to unseen pairs. | [Evidence](docs/07_lpc_stress.md#what-the-controls-reveal) |
| 2026-12-17 | Owner requested step 2. Separate direct rule learning from the entity write. Fit on observed triples, hold out entire pairs and transfer the fitted readout to new input categories. | Test whether a forward-only learner can reuse a hidden relation. | [Exp-6](docs/08_rule_discovery.md) |
| 2026-12-17 | Exp-6 matched both same-feature controls on source pairs and missed the cyclic transfer threshold. Test transitive closure as an additional Step 2 hypothesis on new worlds 621–625. | Can the system fill missing associations by learning which changes have the same effect? | [Exp-6b](docs/08_rule_discovery.md#exp-6b-protocol) |
| 2026-12-17 | Exp-6b passed the separate transfer comparison on 5/5 cyclic and 4/5 XOR worlds. | Transitive links filled novel combinations with context. Transfer dropped to 34–36% at 64 training pairs. The supplied structural assumption limits the conclusion. | [Results](docs/08_rule_discovery.md#exp-6b-results) |

---

## 5. Open items and candidate next steps

None of these is approved. Each needs the owner's go-ahead and a fresh pre-registration.

1. **LPC (docs/05 and 07).** Stress seeds 200/201 are used. The main study remains separate. Its development outcome cannot decide its three test seeds. For any follow-up, isolate the ability to use a new combination from the ability to write an entity. Compare with label ridge and a reader with access to the true inputs.
2. **CFU v3 (docs/04 §14).** Needs a calibrated "no learned relation" option (to fix the 76% leakage) and multi-token answers. Seeds 0–3 are used up.
3. **EDL (new allgooooo).** Open questions, all listed in the blog's final sections:
   - Does it help any transformer? Plain SGD could not train the LayerNorm-free one, and EDL needs an optimizer that is linear in the gradient; a frozen-preconditioner optimizer is the proposed route.
   - Tasks beyond modular arithmetic.
   - An adaptive α that tracks λ_min.
   - Two runs were interrupted and left no results: the exact untied-MLP run at α = 0.25 and the d = 64 transformer baselines.
4. **Trajectory Stitching (docs/06).** Has never produced a recorded result. Rerunning the dev probe is cheap (sklearn digits, minutes). Run a prior-art search first: target propagation and nearest-neighbour target methods are likely close.

---

## 6. Known housekeeping issues

- Since 2026-11-28 the outer folder is the git repo `anonymus-k-dot/beyond-gd-knowledge-acquisition`. `new allgooooo/` is git-ignored here because it is its own repo. `.gitattributes` sets `* -text` so files are stored byte-for-byte; this keeps `results/exp5/frozen_hashes.txt` valid, because those hashes were computed on CRLF files.
- One crash log (`results/exp2/cfu_ptr_pe_seed3_n1000.err`) had the local Windows user path redacted to `C:\Users\<user>` before publishing.
- `src/lalgo/cfu.py` contains a non-UTF-8 byte (`0xA7`, a `§` saved in a legacy codepage). Python still imports it on this machine. Editors and other platforms may complain.
- Large checkpoints (`*.pt`, e.g. `results/exp5/base_seed99.pt`, 27 MB) are kept beside the results. They can be regenerated.
- The folder name `new allgooooo` is a placeholder. Renaming it would break no code, but would break the paths in this file and in `README.md`.
