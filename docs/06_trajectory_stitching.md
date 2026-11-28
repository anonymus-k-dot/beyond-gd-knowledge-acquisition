# Trajectory Stitching — learning by destination instead of by derivative

*Version 0 · reconstructed 2026-11-28 from the code · Status: **coded and probed on development data only (2026-10-19, ~23:27); no result was saved and no verdict exists.***

**Provenance.** On 2026-10-19 the mechanism was implemented in `src/lalgo/stitch.py` and probed with `experiments/exp4_stitch_dev.py`. Both files refer to "docs/05". That slot was then used for LPC (`docs/05_population_conditioning.md`), and no write-up of Stitching was kept. Everything below comes from the code. Nothing here comes from a recorded result. No prior-art search was done.

## 1. Mechanism

A plain ReLU MLP trained with no loss, no gradient, no backward pass and no learning rate. One learning round on the full training set:

1. Forward the training set and record every layer's pre-activation u_l(x).
2. Split the examples into successes S (classified correctly) and failures F (the rest).
3. For each failure x of class y, and each layer l:
   - find its **peer** p_l(x), the nearest success of class y at layer l;
   - compute the **stitch distance** d_l(x) = ‖u_l(x) − u_l(p)‖ / σ_l, where σ_l is the RMS spread of the successes at that layer.
4. Stitch x at its layer of closest approach, l\*(x) = argmin_l d_l(x).
5. Re-solve the layers bottom-up. Layer l gets the smallest ridge-regularized change that sends every failure stitched at l to its peer's pre-activation, while leaving all other examples where they are:

   ΔW_l = argmin  Σ_{x stitched at l} γ‖ΔW h(x) − (u_l(p) − u_l(x))‖² + Σ_{others} ‖ΔW h(x)‖² + λN‖ΔW‖²

   This has a closed form: ΔWᵀ = (HᵀH + (γ−1)H_FᵀH_F + λN·I)⁻¹ γH_FᵀR.

   **Intent.** If the solve were exact, x would follow its peer's forward trajectory from layer l on, and so inherit the peer's correct output.

Option: `solve_readout` re-fits the output layer by ridge regression after each round. In that mode only the hidden layers are stitched. `choose=<int>` stitches every failure at one fixed layer, as an ablation.

## 2. Development probe (`exp4_stitch_dev.py`)

- **Data:** sklearn `load_digits` (8×8). 1,100 train / 300 validation, standardized. Split seed from `--seed` (default 100).
- **Network:** 64-256-256-10.
- **Stitching grid:** γ ∈ {1, 10, 100} × λ ∈ {1e-4, 1e-2}, with ridge readout, 30 rounds.
- **Baselines:**
  - backprop with Adam, lr ∈ {1e-3, 3e-3}, 30 epochs, batch 64;
  - fixed random features + ridge readout, λ ∈ {1e-4, 1e-3, 1e-2}. This is the "no feature learning" floor that Stitching must beat.
- **Output:** stdout only. The run's output was not kept.

## 3. What is open

- **Rerun the probe.** Takes minutes on the GPU: `python experiments/exp4_stitch_dev.py --seed 100`. Then record whether Stitching beats the random-features + ridge floor at all.
- **Prior-art search before any claim.** Likely overlaps:
  - target propagation / difference target propagation, which also set layer-wise targets;
  - layer-wise closed-form training (e.g. ADMM-style, Taylor et al. 2016);
  - nearest-neighbour or prototype-based target assignment.
- **Pre-registration on a fresh seed** is needed before any test.
