# LPC stress test on correlated attributes

## Protocol recorded 2026-12-17 before restarting

Run only [Exp-5b](05_population_conditioning.md#4b-stress-test-pre-registered-before-it-was-run-breaking-a2-and-a6) on the existing RTX 5060 Laptop GPU. Seed 200 previously stopped during base epoch 5 with no checkpoint or comparison. Rebuild it from scratch, then run untouched seed 201. These are the originally designated worlds. Seed 200 is a restart. Do not use any other test seeds or change the grids. Preserve the earlier files by using `results/exp5b/step1/`. The original three main experiment hashes match. Stress files were outside that manifest. Use the unchanged training code, model and world from commit `34651bb` with extra evaluation metrics only.

### Primary evaluation

Follow docs/05 §4b. Each world has 1,000 known entities, 300 new validation and 300 new test entities. The 64-wide GPT is trained on known entities by Adam. New entities get city, job and food in two wordings each. LPC receives structured labels and estimates a new embedding using known rows and their output probabilities. Select by validation accuracy on two other wordings, rounded to six decimals, then lower cost, then first in grid order, as in the main analyzer. Use test metrics only after selection.

* S1 requires 0.60 ≤ known-row reconstruction accuracy < 1.
* S2 requires at least 80% on taught wordings and 75% on held-out wordings. Two S2 failures trigger the original stop rule. Both worlds are needed to report S1–S5. A pass alone establishes no general advantage.
* S3 requires LPC to beat additive class means by ≥5 percentage points on taught wordings.
* S4 requires at least four times the LPC cost for embedding GD to reach LPC's taught accuracy. Interpolate on the validation-selected initialization and learning-rate curve in epoch order, starting at its initialization. If unreached, show the tested budget and mark the ratio unmeasured. Report separately whether the tested range covers 4×. Use prompt forward equivalents as in §4. Exclude common base training, evaluation and tuning from this comparison. This is a proxy, not total FLOPs or elapsed time.
* S5 reports district accuracy separately with no threshold. Report test entities whose city–job pair occurs in the known population separately from unseen pairs. Do not pool the two groups when interpreting transfer. All four district phrasings share a label per person.

### Additional diagnostics, outside the original decision

1. For all neural methods report district by pair familiarity. Compare one-shot LPC against ridge from one-hot taught labels to embeddings, with the identical centered covariance solve, regularization grid and validation rule. Include a second ridge variant with the same refinement grid as LPC, using label targets and measured output residuals. Report the probes needed for refinement separately. Compare both with additive class means and both gradient baselines. These structured methods have access to known-entity labels.
2. As structured controls, retrieve the nearest known row by number of matching taught attributes (first tie wins). Also report a frequency table using city for country/language, job for sector, and city–job for district. Back off to city, then the global mode, with the lowest value breaking ties. These controls know relation IDs. They predict derived labels directly and have no neural wording score. No control is given the district formula.
3. Repeat the one-shot LPC and label ridge comparison with only city and job, scoring those two taught attributes and all derived ones. Use the same validation rule restricted to observed relations. Evaluate additional baselines from the saved base checkpoint, with no second training run. Report both seeds including negative outcomes. If ridge matches LPC, there is no evidence here that population behavior probes are necessary. Do not claim rule discovery from recall on repeated attribute pairs.

### Execution note

The first restart of seed 200 saved the trained base, then stopped in the archived validation logger before GD. It tried to round the added dictionary of group metrics. Restricted this diagnostic to the test split and resumed from that exact base. The log preserves the repeated LPC validation lines. No selection or training parameters changed, and no completed result was overwritten.

### Exploratory addition after seeing seed 200

Before running the controls, add one explanatory probe. Both the nearly perfect known-entity fit and easy reconstruction on seed 200 suggest that the population probability vectors may already resemble one-hot labels. Report the mean probability of the correct value in each taught relation on the 1,000 known rows and the relative Frobenius distance between the one-shot LPC and label-ridge writes, divided by the distance of ridge writes from the mean embedding. Use the first grid value ρ = 0.001 for both and no held-out labels. These diagnostics have no role in selection or verdicts.

## Verification and reproduction

From the repository root, inspect the saved results and verify all grids, pair counts and controls on CPU.

```powershell
python experiments/analyze_exp5b.py
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
python -m pytest -q tests
```

The runner refuses to overwrite a completed run. To reproduce these worlds on CUDA, use a new directory separate from the archive. Reproducing these worlds provides no new independent validation.

```powershell
$env:EXP5B_OUT = Join-Path $env:TEMP "lpc-reproduction"
foreach ($seed in 200, 201) {
    python experiments/run_exp5b.py --seed $seed
    if ($LASTEXITCODE -ne 0) { break }
    python experiments/exp5b_controls.py --seed $seed
    if ($LASTEXITCODE -ne 0) { break }
}
python experiments/analyze_exp5b.py
Remove-Item Env:EXP5B_OUT
```

The primary runner adds group counts to the archived evaluation and caps CUDA allocation at 75%. The control script reads its local `base_seed*.pt` checkpoint. Git excludes these regenerable checkpoints. The raw grids, controls and training logs are in [results/exp5b/step1](../results/exp5b/step1/).

## Compute accounting

Each update sees the same 600 new entities. An epoch covers 3,600 prompts (three attributes, two wordings). GD on embeddings costs 7,200 forward equivalents per epoch. GD on all weights uses equal replay and costs 21,600. LPC uses 6,000 population probes plus 3,600 per refinement. Ridge from one-hot indicators has no population probes and uses the same 3,600 per refinement. A zero in the analyzer means no model passes for the write. Matrix operations, including the ridge solve, still take work.

The following ledger counts model passes for the entire study per world. It uses the original backward multipliers and counts shared prefixes of each refinement or epoch grid once. Evaluation includes validation and test. Model selection uses only validation. Both GD methods train on the taught attributes of all new entities, as the archived protocol specifies. The number of settings differs between methods, so this is a comparison under the original grids.

| Work per seed | Training or probes | Evaluation |
|---|---:|---:|
| Base, 40 epochs and eight checks | 4,320,000 | 288,000 |
| Base retention, reconstruction, two reference distributions and three reference models | 18,000 | 136,800 |
| LPC, six refinement paths and 30 checkpoints, including final known-row check | 654,000 | 666,000 |
| Embedding GD, ten paths and 70 checkpoints | 2,880,000 | 1,512,000 |
| Full GD, four paths and 24 checkpoints including retention | 1,728,000 | 950,400 |
| Label ridge, six paths, 30 validation checkpoints and two selections | 648,000 | 345,600 |
| Two reduced-evidence controls and explanatory probe | 10,000 | 86,400 |

Total 14,243,200 forward equivalents per completed world. The interrupted logging attempt adds another 1,474,800 to seed 200 for repeated measurements and LPC. Earlier work from October is excluded. Synthetic labels and tables need no model generation. These counts ignore sequence lengths, data preparation, matrix solves and CPU lookup. They cannot establish wall-clock speed or an end-to-end FLOP advantage.

## Results on the original predictions

| Prediction | Seed 200 | Seed 201 | Reading |
|---|---:|---:|---|
| S1 reconstruction | 99.73% | 99.44% | Both pass. Even at width 64, reconstruction from all nine attributes is easy. |
| S2 taught / held-out wording | 100% / 100% | 100% / 100% | Both pass. The stop rule did not trigger. |
| S3 margin above additive means on taught wording | +16.11 points | +14.67 points | Both pass. |
| S4 GD cost to match | Unreached | Unreached | Both curves extend past 4× LPC cost. No measured ratio. |
| S5 district overall | 32.50% | 38.25% | Descriptive only. |
| S5 known city–job pairs | 373/956 (39.02%) | 434/1,024 (42.38%) | Familiar pairs account for most successes. |
| S5 unseen city–job pairs | 17/244 (6.97%) | 25/176 (14.20%) | No convincing generalization to new pairs. |

LPC selected (ρ, α, k) = (0.001, 0.5, 1) and (0.1, 0.5, 3). Its selected update used 9,600 and 16,800 prompt forward equivalents. Embedding GD selected mean initialization with learning rates 0.003 and 0.001 at 40 epochs. It reached 97.56% and 99.94% taught accuracy at 288,000 equivalents. Full GD selected 0.001 and 20 epochs in both worlds. At 432,000 equivalents it retained 98.36% and 98.26% of known answers. LPC only changes new rows. The runner checked known rows and 100% known accuracy at the last grid point.

The district split contains only 61 and 44 people with unseen pairs. Four wordings per person repeat the same target. Uniform guessing among eight district values averages 12.5%. With two worlds and correlated observations, these results support no significance claim. The base model receives categorical tokens and never sees the arithmetic definition. Failure here could reflect the prior representation, the write, or both.

LPC's overall derived accuracy of 83.13% and 84.38% hides the split. It got all country and language questions right, and 100% and 99.25% of sector questions. On independent color and pet attributes it averaged 9.63% and 9.21% accuracy, close to the 9.17% uniform reference. Predictions changed on 82.25% and 83.33% of these questions relative to the mean row. The model has no abstention option.

## What the controls reveal

Each cell gives seed 200 then seed 201, in percent. Derived accuracy averages country, language, sector and district. Structured controls answer label queries directly, so no wording metric applies.

| Method | Held-out wording | Derived | District overall | District on unseen pairs |
|---|---:|---:|---:|---:|
| LPC, selected | 100 / 100 | 83.13 / 84.38 | 32.50 / 38.25 | 6.97 / 14.20 |
| Label ridge, selected with refinement | 100 / 100 | 83.13 / 84.38 | 32.50 / 38.25 | 6.97 / 14.20 |
| LPC, one shot | 99.94 / 99.28 | 83.17 / 84.21 | 32.67 / 37.67 | 6.97 / 13.64 |
| Label ridge, one shot | 99.94 / 99.28 | 83.13 / 84.21 | 32.50 / 37.67 | 6.97 / 13.64 |
| Additive class means | 83.78 / 84.83 | 79.40 / 78.44 | 29.67 / 36.33 | 5.33 / 11.93 |
| Embedding GD | 97.50 / 99.83 | 69.60 / 72.48 | 17.25 / 22.58 | 9.84 / 15.34 |
| Full GD with replay | 99.67 / 99.44 | 75.17 / 72.60 | 17.92 / 18.00 | 9.43 / 17.05 |
| Nearest known entity | — | 76.58 / 80.75 | 62.33 / 64.00 | 11.48 / 9.09 |
| Frequency table | — | 95.00 / 96.50 | 80.00 / 86.00 | 1.64 / 4.55 |

**The behavior probes added no measurable accuracy in the selected comparison.** Ridge using one-hot labels selected the same settings as LPC, matched the reported accuracies and used 3,600 and 10,800 prompt forward equivalents for refinement. It saved all 6,000 known-population probes in each world. With only city and job provided, both one-shot methods again matched at 100% and 99.17% on held-out wording and 7.38% and 15.34% on unseen district pairs.

**Why the methods agree here.** The exploratory probe found mean correct-value probabilities above 99.996% in every taught relation on both known populations, after restricting the distribution to the relation's values. The relative distances between the centered one-shot writes at ρ = 0.001 were 7.04 × 10⁻⁷ and 1.10 × 10⁻⁵. When probabilities are exactly one-hot and classes are represented, the two procedures use the same design matrix and targets. The CPU test checks that limiting case. This explanation applies to these well-fitted populations. It leaves open what happens with genuinely ambiguous behavior.

**Decision.** Keep label ridge as the simpler baseline for acquiring entity embeddings. The useful finding is efficient fact acquisition on a pretrained model with informative labels. The experiment does not demonstrate learning a new shared rule. A frequency table wins the aggregate district comparison because most pairs repeat. Even the best neural score on unseen pairs is only 17.05%.

**Recommended follow-up.** In a fresh world, hold out entire city–job pairs during base training. First test a reader supplied directly with the true city and job. If it cannot predict district on unseen pairs, the representation write alone cannot diagnose why. Compare the reader with its performance using newly written entities only after measuring that ceiling. Keep the same information available to each method and set thresholds in advance. No follow-up worlds were run.
