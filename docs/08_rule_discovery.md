# Exp-6 · Can examples teach a reusable relation?

## Protocol fixed before running on 2026-12-17

Exp-5b confounded two questions. Could a reader predict district from the correct city and job? Could a new entity supply those inputs? Start with the first question. Check the second with a separate representation experiment. This is a new controlled benchmark, so its scores are not a repeat of Exp-5b.

### Data and splits

Use the CPU. Development seed 610 only. Fresh test worlds 611–615. Each has 16 cities, 16 jobs, 16 districts, one row per pair. Independently permute city, job and output codes. Two hidden families use cyclic addition and bitwise exclusive-or respectively on the latent indices. Each world has a fresh random mapping. A third family draws independent uniform outputs for each cell. No arithmetic, latent codes, family identifier or true test output is given to the learner. These are categorical tables. The two structured families share an algebraic property, so success does not imply general rule induction.

Use 128 observed pairs, 32 validation pairs, 96 test pairs. Also test 64 observations with the same validation and test pairs, leaving 64 unused. Require coverage of all rows and columns at 64 using rejection sampling on indices only. Determine every split independently of the labels. Use validation only to select hyperparameters. Never refit with validation labels. Select the first maximum. Score every test pair including unsupported predictions. No prompt paraphrases or repeated entities inflate counts.

### Mechanism

For a query (city i, job j), choose another city h and job k. If the three districts at (i,k), (h,k), (h,j) are observed, activate the feature indexed by their ordered triple. Count over all h ≠ i, k ≠ j. The query itself never participates in its own features, even on training rows. A complete observed rectangle supplies an association between a triple and the fourth district. Accumulate these associations by outer products. At prediction sum the learned votes across available triples. Break ties by smallest label and report the fraction of queries with any learned vote. The learner is supplied the idea of comparing four corners. It must infer which outputs go together. It has no formula for the fourth value.

Related work includes [semigroup table completion](https://arxiv.org/abs/2103.07388) and [analogical inference](https://sum2019.hds.utc.fr/wp-content/uploads/2019/12/sum_GT_ML_KR-18.pdf). Outer-product association is a simple statistical readout. No novelty claim.

### Comparisons and controls

* Compare with row/column frequencies, excluding already seen values as a separate structural baseline, direct one-hot ridge and a two-layer MLP trained by Adam. On the same rectangle features compare ridge and Adam-trained linear classification. This separates the chosen representation from the update rule. Use three variants per tuned method. For association divide each triple's counts by its total raised to 0, 0.5 or 1. Ridge penalties 0.001, 0.1, 10. Adam rates 0.003, 0.01, 0.03 with 200 full-batch steps per trial and a fixed initialization per method. Use 64 hidden ReLU units for the MLP. Record training, validation and test scores for selected models.
* Freeze all rectangle readouts. Supply an independently sampled second table with new city and job identities, independently permuted inputs and the same district encoding and operation. Expose only 64 context pairs. Predict the other 192. Never fit on this table. For a negative control permute the association readout's output columns after fitting. The random family has independent labels on both tables.
* At 128 pairs, after measuring direct accuracy, learn an entity encoder for the source world using only the city and job labels. Jointly train a 64-dimensional embedding per observed pair and a two-head linear decoder by Adam for 200 full-batch steps at 0.03. Write new rows by centered ridge from one-hot city and job as in Step 1, using the same trace-scaled regularization grid (0.001, 0.01, 0.1) selected on exact validation input recovery. Decode before applying the frozen association rule. Report exact input recovery, end-to-end accuracy and losses on previously correct answers. This is a controlled test of the label-ridge interface. The decoder pretraining uses gradients. No claim of end-to-end gradient-free training.
* Record CPU elapsed times for data generation, feature construction, each fit and validation pass, evaluation and the entity path. Include model sizes, support counts and derived feature counts. Shared dense feature construction and inference count toward the cost. Times depend on the machine. No speed claim.

### Decisions

For each structured family at 128 observations, require ≥90% association accuracy on source test pairs and ≥80% on the transfer table with ≥50 percentage points above the permuted control, jointly in at least four of five worlds. Require pooled random-family association accuracy ≤12% on each of source and transfer. For the entity path require ≥95% exact input recovery and at most five points of accuracy loss from direct input in at least four worlds per structured family. Report these decisions independently. Low-data scores are diagnostic. Only consider an update advantage if association also beats the better same-feature control by ≥5 points in at least four worlds per structured family. Stop once decisions are fixed, including the pooled negative controls. Never count correlated pairs as independent seeds.

## Exp-6 results

Five fresh seeds 611–615. Each structured column averages five worlds with 96 source test pairs and 192 transfer queries per world. Seed 610 is excluded.

| Measurement | Cyclic | XOR | Random |
|---|---:|---:|---:|
| Association, source at 128 | 100% | 100% | 6.25% |
| Source via newly written entities | 100% | 100% | 6.25% |
| Source at 64 | 18.13% | 21.04% | 6.67% |
| Frozen transfer from 128 to 64 context pairs | 82.19% | 84.38% | 5.63% |
| Transfer with permuted readout | 3.44% | 3.33% | 6.46% |
| Transfer with any learned vote | 80.83% | 83.65% | 72.40% |
| Direct input MLP, source at 128 | 0% | 0.42% | 5.63% |
| Exclusion heuristic, source at 128 | 24.58% | 22.50% | 6.67% |
| Same features, ridge / Adam on source at 128 | 100% / 100% | 100% / 100% | 8.13% / 7.29% |
| Same features, ridge / Adam on transfer | 81.77% / 82.19% | 83.02% / 84.38% | 5.73% / 6.15% |

* **Rule criterion missed.** Cyclic passed in 3/5 worlds and XOR in 4/5. Cyclic seeds 611 and 612 reached 76.56% and 79.69% transfer. XOR seed 614 reached 79.17%. Both random checks passed. An all-zero score defaults to district zero, explaining some correct guesses beyond vote coverage.
* **Input recovery passed.** Exact recovery was 100% in every world. No correct answer was lost. The entity reader used Adam on city and job only. It is a smaller, separately trained interface than the Exp-5b GPT.
* **Update advantage failed.** Neither family had a single qualifying seed. The raw MLP fit all training examples. Its chosen 200-step budget and raw features produced essentially no transfer to unseen source pairs. Each observed label in a row or column is necessarily wrong for another cell there in these structured tables. The same-feature controls isolate the benefit of the supplied representation.
* The learner stores a distribution over fourth values for up to 4,096 triples. Its learned table averaged about 2,247 active triples at 128 observations, falling to 185–193 at 64. A known triple determines its fourth value in the two structured families. This makes it important to test queries where the learner cannot copy any previously observed completion.

## Exp-6b protocol

Written after Exp-6 and before using seeds 621–625. This follow-up keeps the original verdict and tests one narrower hypothesis. Use exactly the same generators, splits and budgets with independent seeds. No tuning. For each complete training rectangle with feature (a,b,c) and output d, link the substitutions b→a and c→d. Separately link b→c and a→d. Learn connected components of these substitutions on each axis. Allow a new completion if either axis connects its two substitutions through observed edges. Use only vertices participating in edges. This assumes substitutability is transitive. The assumption is supplied and can fail outside this setting.

Compare a binary indicator of each observed triple and answer against the expanded binary matrix. Freeze them and score all 192 queries on the second table with 64 examples of context. Count coverage and score the subset with zero original votes. Also score cells with at least one rectangle but zero original votes. Record context-free failures separately. Score source queries, the 64-example budget and random labels as diagnostics. No novel symbols in the output vocabulary, no training on the second table, no new entity decoder. This isolates the rule module.

For each structured family require ≥90% transfer, ≥5 points gain over direct binary association and ≥50% correct on queries with no original vote, jointly in at least 4/5 worlds at 128 training pairs. An empty no-vote subset cannot pass. Require pooled random transfer ≤12%. Publish counts even if the criterion fails. The pooled negative control needs all five seeds. This comparison tests the extra structural assumption only and cannot establish an advantage over gradient training.

## Exp-6b results

**The comparison passed in 5/5 cyclic worlds and 4/5 XOR worlds.** The following averages compare the two methods on the same new worlds. Each family contributes 960 transfer queries, 192 in each of five worlds. As before, 64 examples of the target table supply context. Its labels never update the learned associations.

| Training pairs | Target family | Direct binary associations | With transitive links | Gain in points |
|---:|---|---:|---:|---:|
| 128 | Cyclic | 85.83% | 94.79% | +8.96 |
| 128 | XOR | 82.40% | 93.65% | +11.25 |
| 128 | Independent random | 6.04% | 6.46% | +0.42 |
| 64 | Cyclic | 21.88% | 35.94% | +14.06 |
| 64 | XOR | 20.42% | 33.65% | +13.23 |
| 64 | Independent random | 5.83% | 5.94% | +0.11 |

Both methods got 100% of the structured source test pairs at 128. The failed transfer case was XOR seed 621, which went from 75.52% to 88.54%. Random transfer stayed near the 6.25% uniform reference. A random control checks for leaked answers but cannot establish performance on a different structured family.

### Which missing answers were recovered?

| At 128 source pairs | Cyclic | XOR |
|---|---:|---:|
| Correct among all queries with no original vote | 95/145 | 125/186 |
| Correct among those with at least one usable three-corner pattern | 88/88 | 121/121 |
| Correct by default among those lacking any pattern | 7/57 | 4/65 |

Every structured transfer query that had a three-corner pattern received a correct vote after expansion. The 122 questions without a pattern still defaulted to class zero. Eleven guesses happened to be right. This leaves 111 errors out of 1,920. Treat these as repeated queries within ten structured worlds.

### Interpretation

Suppose one observed comparison links the change A→B to C→D. A different comparison links C→D to E→F. The graph can now associate A→B with E→F without having seen that exact comparison. Reversing this argument, a new observation of A→B and starting point E supplies a vote for F. No arithmetic operator or numerical category order appears in the learner.

The experimenter chose the rectangle representation and imposed transitivity. The data determined which changes belonged together. These particular operations support that assumption by construction. For cyclic addition, a move between two rows always shifts the result by the same amount before output relabeling. XOR has the corresponding fixed bitwise change. An arbitrary new operation may violate the assumption. The method also shares the district vocabulary across tables and relies on context. It has not discovered arbitrary functions, learned its own representation from raw data or shown a general advantage over backpropagation.

The simple graph has a specific failure mode on random labels. For XOR at 128, it grows from 2,209 observed associations to about 4,067 links. For random outputs, it connects about 63,434 of 65,536 possible associations, making the predictions largely uninformative. A useful next test would inject a controlled number of wrong examples and measure when false links merge distinct effects. A second test should use structure that violates the supplied assumption. Neither test was run here.

## Cost and reproduction

Both experiments ran single-threaded numerical kernels on CPU. Exp-6 records seconds for every world, fit, validation, evaluation and entity path in [the raw files](../results/exp6). The 15 scored worlds took 26.02 seconds inside the experiment calls, excluding interpreter startup and serialization. Development took a further 5.70 seconds. At 128 examples the mean per-world generation time was 0.021 seconds, with about 2.39 ms for source contexts and 1.24 ms for shared target and raw features. Mean fit plus validation over three settings took 1.73 ms for association, 9.20 ms for context ridge and 410.81 ms for context Adam. Mean association test and transfer times were 0.56 and 1.55 ms. The entity path averaged 67.31 ms. The order was fixed and the first Adam call includes library startup. These timings are descriptive.

The [Exp-6b archive](../results/exp6b/transfer.json) covers both budgets in 0.215 seconds across 15 worlds, with mean expansion time of 1.57 ms at 128. These tiny tables fit in memory. Each dense feature tensor occupies 4 MiB and each 65,536-weight float32 readout occupies 256 KiB. Storage for this readout grows with the fourth power of the number of district categories. Enumerating possible rectangles can also be costly. This is a research probe.

Inspect the existing evidence from the repository root. The tests check split masks, self-label exclusion, selection, predictions and graph behavior. Reruns with the same seeds only reproduce the existing evidence.

```powershell
python experiments/analyze_exp6.py
python experiments/exp6b_transfer.py
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
python -m pytest -q tests
```

To reproduce in a separate directory with NumPy, PyTorch, SciPy and threadpoolctl installed, use the following commands. The scripts refuse to overwrite existing evidence.

```powershell
$dest = Join-Path $env:TEMP ("rules-" + [guid]::NewGuid())
foreach ($seed in 611..615) {
    python experiments/exp6_rules.py --seed $seed --out $dest
    if ($LASTEXITCODE -ne 0) { break }
}
python experiments/analyze_exp6.py --out $dest
python experiments/exp6b_transfer.py --run --out $dest
```
