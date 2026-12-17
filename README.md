# learning algo — research on new learning mechanisms (not optimizers)

This research project asks whether a network can learn by a mechanism other than gradient descent, and do it more cheaply per example. It contains two code bases:

| Folder | What | Git |
|---|---|---|
| `.` (this folder) | Lines 0–5: knowledge-acquisition mechanisms (consolidation, WTC, CFU, LPC, Trajectory Stitching). Toy transformer and Qwen2.5-0.5B. | not a git repo |
| `new allgooooo/` | Line 6: echo-discounted learning (EDL), grokking on modular arithmetic. Self-contained, with its own README, docs, results and license. | git; remote `anonymus-k-dot/echo-discounted-learning` |

`new allgooooo/` is not part of this repository. To get the full project, clone it into place:

```powershell
git clone https://github.com/anonymus-k-dot/echo-discounted-learning.git "new allgooooo"
```

Model checkpoints (`*.pt`) are not committed. The scripts regenerate them.

**Start with [`PLAN.md`](PLAN.md):** the goal, the owner's standing constraints, a status table for every line of work, the decision log and the open items.

## Layout (this folder)

```
docs/          numbered design + results docs; each opens with a status line
  00_research_attack_plan.md       plan v0 (rejected; never run)
  01_inference_consolidation.md    idea; not novel (arXiv 2510.08734)
  02_consolidated_reading.md       Exp-1 on toy GPT: CR, SQC, retro-plasticity, WTC
  03_wtc_pretrained_validation.md  Exp-2: WTC vs GD on Qwen2.5-0.5B (failed gates)
  04_first_principles_mechanism.md Exp-3: ARR (dropped), CFU v0/v1/v2-pe (mixed)
  05_population_conditioning.md    Exp-5/5b: LPC original protocol and dev results
  06_trajectory_stitching.md       Exp-4: Trajectory Stitching (code only, no results)
  07_lpc_stress.md                Exp-5b: stress protocol, controls and evidence
  08_rule_discovery.md            Exp-6/6b: hidden relations and transfer
src/infra/model.py      small decoder-only transformer with RoPE and access to internals (toy GPT)
src/lalgo/              the mechanisms
  consolidation.py      Consolidated Reading closed-form write             (docs/02)
  retro.py              retro-associative plasticity term                   (docs/02 §5.7)
  llm.py                Qwen2.5-0.5B toolkit: loading, writes, GD, eval     (docs/03, 04)
  cfu.py                Conjunctive Fact Units incl. CFUPointer (v2-pe)     (docs/04)
  stitch.py             Trajectory Stitching                                (docs/06)
  rectangles.py         learn associations from three observed corners     (docs/08)
  substitutions.py      link substitutions across examples                 (docs/08)
benchmarks/             synthetic worlds
  bioworld.py           synthetic biographies for the toy GPT               (docs/02)
  fictionworld.py       fictional people for Qwen                           (docs/03, 04)
  popworld.py           single-token entities, taught/derived/indep. rels   (docs/05 §4)
  popworld_hard.py      stress version: correlated, non-additive, d=64      (docs/05 §4b)
  ruleworld.py          paired tables with scrambled category names        (docs/08)
experiments/            one script per experiment (table below)
results/exp1 exp2 exp5 exp5b exp6 exp6b   archived grids, predictions and logs
tests/test_consolidation.py    closed-form write reproduces informed states as lam -> 0
```

## Setup

- Windows 11, one CUDA GPU (developed on an 8 GB RTX 5060 Laptop GPU).
- Python 3.11, PyTorch 2.14 (cu130), transformers 5.20, scikit-learn 1.8 (only for `exp4`). Exp-6/6b runs on CPU and uses NumPy, PyTorch, SciPy and threadpoolctl.

```powershell
pip install torch transformers scikit-learn numpy scipy threadpoolctl
```

- **Qwen2.5-0.5B** (`Qwen/Qwen2.5-0.5B`, ~1 GB) is downloaded from Hugging Face by `src/lalgo/llm.py` on first use. It goes into the normal HF cache.
- Scripts assume they are run from `experiments/`. They add `src/` and the repo root to `sys.path` themselves.
- Environment variables used by the Qwen scripts:
  - `GPU_FRAC`: caps GPU memory, for when the GPU is shared.
  - `LRS`: GD learning-rate grid.
  - `MAX_EXT`: number of extensions of the training budget.
  - `SKIP_WTC=1`: run GD only.
  - `SMOKE=1`: tiny run.
  - `CFU_LAYERS`, `CFU_PER_ENTITY=1`, `DIAG_ICL=1`, `DIAG_OFFSCHEMA=1`: CFU options and diagnostics.
  The `run_*.sh` files are the exact chains used for the recorded runs. Run them with Git Bash.

## Experiment index

Positional arguments: `SEED` and `N`, where N is the number of new people (or a comma list for `exp1f`).

| Script | Args | Doc | Writes |
|---|---|---|---|
| `exp1_bioworld.py` | `--stage --seed …` | 02 §5.1–5.2 | `results/exp1/base_*`, `methods_*` |
| `exp1b_where_knowledge_lives.py` | SEED | 02 §5.2 | `where_*` |
| `exp1c_format_translation.py` | SEED [N] | 02 §5.3 | `translate_{context}_*` |
| `exp1d_contrastive_targets.py` | SEED | 02 §5.3 | `contrastive_*` |
| `exp1e_self_questioning.py` | SEED | 02 §5.4 | `sqc_*` |
| `exp1f_scaling.py` | SEED [N,N,…] | 02 §5.4 | `scaling_*` |
| `exp1g_same_data_gd.py` | SEED [N] | 02 §5.5 | `same_data_gd_*` |
| `exp1h_write_then_consolidate.py` | SEED [N] | 02 §5.8 | `write_then_consolidate_*` |
| `exp1i_compute_matched.py` | SEED [N] | 02 §5.8 | `compute_matched_*` |
| `summarize_exp1.py` | — | 02 | prints table |
| `exp2_pilot.py`, `exp2_pilot3.py` | SEED N | 03 §4a | `results/exp2/pilot*` |
| `exp2_main.py` (+ `exp2_common.py`) | SEED N | 03 §5 | `results/exp2/main_seed*_n*.json` |
| `analyze_exp2.py` | — | 03 §5.3 | `gates_summary.json` |
| `exp3_cfu_premise.py` | [N] | 04 §7 | `cfu_premise_*` |
| `exp3_cfu.py` | SEED N | 04 §8 (v0) | `cfu_seed*` |
| `exp3_cfu_soft.py` | SEED N | 04 §8 (v1) | `cfu_soft_*` |
| `exp3_cfu_ptr_premise.py` | [N] | 04 §9 | `cfu_ptr_premise_*` |
| `exp3_cfu_ptr.py` | SEED N | 04 §9–§11 (v2, v2-pe with `CFU_PER_ENTITY=1`) | `cfu_ptr*` |
| `diag_offschema_gd.py` | SEED N | 04 §12 | `diag_offschema_gd.*` |
| `analyze_cfu.py` | — | 04 §10–§13 | `cfu_criteria_summary.json` |
| `exp4_stitch_dev.py` | `--seed --rounds` | 06 | stdout only (nothing was saved) |
| `exp5_lpc.py` | `--seed` | 05 §4 | `results/exp5/seed*.{json,log}` |
| `run_exp5b.py` (uses `exp5b_lpc_stress.py`) | `--seed` | 05 §4b, 07 | `results/exp5b/step1/seed*.{json,log}` |
| `exp5b_controls.py` | `--seed` | 07 | `results/exp5b/step1/controls*.json` |
| `analyze_exp5.py`, `analyze_exp5b.py` | — | 05, 07 | main and stress tables respectively |
| `exp6_rules.py`, `analyze_exp6.py` | `--seed` for training | 08 | `results/exp6/seed*.json` and decision report |
| `exp6b_transfer.py` | read by default, `--run` to generate | 08 | `results/exp6b/transfer.json` |
| `run_main_chain*.sh`, `run_cfu_chain.sh`, `run_after_chain2.sh` | — | 03, 04 | the recorded chains |

## Conventions

- [Step 2](docs/08_rule_discovery.md) used development seed 610, evaluation seeds 611–615 and follow-up seeds 621–625. Read the saved evidence with `python experiments/analyze_exp6.py` and `python experiments/exp6b_transfer.py`.

- Use fresh test seeds. Exp-2/3 used seeds 0–3. LPC uses 99 for development, 100–102 for the main study, and 200–201 for the [stress study](docs/07_lpc_stress.md). Run `python experiments/analyze_exp5b.py` from the root to inspect the archived stress results without a GPU. Treat 200–201 as used for future studies.
- Pre-registrations live inside the docs. Amendments are dated and placed before the results they could affect. Results are appended; nothing above them is edited.
- Exp-2 uses analytic FLOPs including generation of self-QA data (docs/03 §2). LPC uses prompt forward equivalents (docs/05 §4 and docs/07). Wall-clock is secondary because the GPU was shared.
