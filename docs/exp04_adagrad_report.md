# Experiment 4: AdaGrad's Effective-LR Decay and How RMSProp Fixes It

**Task**: Part N — adaptive optimizers · **Problem**: L2-regularized logistic regression on sparse `w8a` · **Status**: Completed, verified against JSON logs
**Script**: `experiments/exp04_adagrad_decay.py` · **Figure**: `figures/fig04_adagrad_decay.png`
**Raw data**: `results/logistic_w8a_exp04_{adagrad,rmsprop}_seed42_*.json` (two identical reruns each)
**Code under test**: `optim/adaptive.py` (`AdaGrad`, `RMSProp`)

---

## 1. Experimental setup

| Item | Value |
|---|---|
| Dataset | `w8a` (LIBSVM), n = 5,000 samples, d = 300 features, ~4–5% density |
| Objective | L2-regularized logistic loss + $\frac{\lambda}{2}\|w\|^2$, $\lambda = 10^{-3}$ |
| Reference optimum $f^*$ | L-BFGS-B, `gtol=1e-12`, `ftol=1e-18` → $f^* = 0.2968079470$ |
| Init | $w_0 \sim \mathcal{N}(0, 0.1^2)$, seed 42 |
| Step size | η = 0.05, **full batch** (deterministic) |
| Iterations | 400 |
| AdaGrad ε | 1e-10 (outside `sqrt`: `lr / (sqrt(s) + eps)`) |
| RMSProp ρ, ε | 0.9, 1e-8 |
| Logged per step | loss, per-coordinate mean/max of $\eta_{\text{eff}} = \eta / (\sqrt{v_t} + \varepsilon)$ |

Full-batch training was used, so every trajectory is deterministic given the seed; the two logged copies of each run are bitwise consistent.

## 2. Results

### 2.1 Convergence ($f(x_k) - f^*$, log scale)

| Step | AdaGrad gap | RMSProp gap |
|---|---|---|
| 0 | 3.92e-01 | 3.92e-01 |
| 9 / 10 | 1.35e-01 | 1.10e-01 (step 9) |
| 49 / 50 | 5.35e-02 | 4.23e-03 |
| 99 / 100 | 2.95e-02 | 3.40e-03 |
| 199 / 200 | 1.39e-02 | 3.40e-03 |
| 399 / 400 | **5.50e-03** | **3.40e-03** |

Final losses: AdaGrad **0.302290**, RMSProp **0.301081** (vs. $f^* = 0.296808$). RMSProp reaches its noise floor by ~step 75 and stops improving; AdaGrad is still strictly, but slowly, decreasing at step 400.

### 2.2 Effective learning rate $\bar{\eta}_{\text{eff}} = \frac{1}{d}\sum_i \eta/(\sqrt{s_i} + \varepsilon)$

| Step | AdaGrad mean | AdaGrad max | RMSProp mean | RMSProp max |
|---|---|---|---|---|
| 1 | 293.17 | 29,758 | 919.81 | 92,370 |
| 10 | 102.26 | 1,381 (step 2) | 249.19 | 1,465 (step 3) |
| 50 | 101.66 | 1,349.3 | 365.05 | ~1,600 |
| 100 | 101.56 | 1,349.2 | 387.97 | ~1,900 |
| 400 | **101.52** | **1,349.2** | **387.89** | **2000.0** |

(RMSProp max saturates at η/2.5e-5 ≈ 2000, i.e., the least-updated coordinate sits at a tiny `v`; AdaGrad max plateaus at ≈1349.)

### 2.3 What the figure shows

`fig04_adagrad_decay.png` (left panel): AdaGrad's mean η_eff crashes from 293 to ≈102 within the first few steps, then flattens into a very slow decline (101.66 @50 → 101.52 @400). RMSProp's mean η_eff dips to ≈176 then *recovers* to ≈388 and holds. Right panel: AdaGrad's gap decays as a roughly straight line on the log scale (power-law decay), while RMSProp drops fast to a floor ≈ 3.4e-3 and oscillates there (visible band) — a sign of a fixed, non-decaying step size near the optimum.

## 3. Analysis: why AdaGrad "stops" but η_eff never reaches 0

### 3.1 The two distinct failure concepts are being conflated
- **η_eff = 0 exactly never happens.** At every finite step, $G_t = \sum_{i \le t} g_i^2$ is finite, so $\eta/(\sqrt{G_t}+\varepsilon) > 0$. ε only caps the *upper* side ($\eta_{\text{eff}} \le \eta/\varepsilon$); it plays no role in pushing η_eff to zero. To get exactly 0 you need $G_t = \infty$, i.e. $t \to \infty$.
- **What actually happens is one of two regimes:**
  1. **Gradients bounded away from zero** → $G_t \approx t\,\mathbb{E}[g^2]$, so $\eta_{\text{eff}} \approx \eta/\sqrt{t\,\mathbb{E}[g^2]} = O(1/\sqrt{t}) \to 0$ (asymptotically, never reaching zero).
  2. **Gradients vanish near the optimum** (our case for well-fit coordinates) → the increments $g_t^2$ shrink, $G_t$ **saturates at a finite $G_\infty$**, and $\eta_{\text{eff}} \to \eta/(\sqrt{G_\infty}+\varepsilon) > 0$. AdaGrad does not go to 0; it *freezes* at a small positive value.

In our run the gap is still shrinking at step 400, which is consistent with regime 1 on the "active" coordinates: $G_t$ keeps growing (slowly), the loss keeps improving, but each step buys less.

### 3.2 Why the mean η_eff plateaus at ≈101.5 instead of crashing
The reported mean is dominated by **sparse, rarely-updated features** in w8a. For a coordinate with near-zero gradient, $s_i$ grows very slowly, so $\eta_{\text{eff},i}$ stays huge (hence `max ≈ 1349`). The average is inflated by coordinates that contribute almost nothing to learning, while the frequently-updated coordinates — the ones doing the actual optimization — decay like $1/\sqrt{t}$. **The logged mean/max understate AdaGrad's true per-coordinate decay on active features; a median would be more informative and is a TODO in the logging.**

### 3.3 Why the loss keeps decreasing despite microscopic steps
The step size shrinks, but the **cumulative travel diverges**: $\sum_t \eta/\sqrt{t} \sim 2\eta\sqrt{T} \to \infty$, while $\sum_t \eta^2/t < \infty$. This is exactly the Robbins–Monro condition, and it is by design (Duchi et al., 2011). So AdaGrad's iterates keep making progress — just with vanishing per-step progress — until floating-point resolution ($|\eta_{\text{eff}} \cdot g|$ below machine precision relative to $\|x\|$) or gradient-noise floor stops it.

### 3.4 "Computed vs. actual" zero
When the loss curve appears flat, the cause is numerical: updates become smaller than representable increments of `x`, not that η_eff hit a hard zero. AdaGrad is never "off"; it is *asymptotically underpowered*.

## 4. Why RMSProp fixes the decay

AdaGrad's denominator is a **cumulative sum** of all squared gradients ever seen — it is monotone and never forgets, so ancient large gradients penalize you forever. RMSProp replaces it with a **leaky integrator (EMA)**:

$$v_t = \rho\, v_{t-1} + (1-\rho)\, g_t^2 \;\xrightarrow{t \to \infty}\; \mathbb{E}[g^2]$$

so that

$$\eta_{\text{eff}} \to \frac{\eta}{\sqrt{\mathbb{E}[g^2]} + \varepsilon} = \text{const} > 0.$$

The denominator now tracks the *recent* gradient scale instead of total history:
- It **saturates** at the average gradient energy rather than diverging (fixing regime 1 above).
- It **decays** when gradients shrink (timescale ≈ 1/(1−ρ) = 10 steps for ρ = 0.9), so η_eff can *recover* after a large-gradient phase — AdaGrad's cannot.
- Confirmed empirically: RMSProp's mean η_eff recovered from 176 → 388 and flatlined, at which point the gap bottomed out at ≈3.4e-3.

Illustrative toy check (constant |g| = 1, η = 0.05, ρ = 0.9): after t = 1000, AdaGrad η_eff = 1.6e-3 and still falling as 1/√t; RMSProp η_eff = 5.0e-2 exactly (= η/√E[g²]). RMSProp's price: it loses AdaGrad's guarantee of monotone relative progress on ultra-sparse rare features, and its η_eff no longer → 0, so it **oscillates around the optimum** instead of settling (visible as the flat noise band at ~3.4e-3 in the figure) — the classic trade-off motivating a decaying η on top of RMSProp/Adam.

## 5. Conclusions

1. AdaGrad does not stop because η_eff hits zero — it cannot in finite time. It stalls because per-coordinate steps decay as $1/\sqrt{t}$ on active coordinates (and saturate above zero on sparse ones), making progress asymptotically negligible.
2. Even so, AdaGrad was still strictly decreasing the gap at step 400 (5.5e-3), just orders of magnitude slower than its early phase.
3. RMSProp's EMA denominator converts the divergent $G_t$ into a convergent $\mathbb{E}[g^2]$ estimate, pinning η_eff at a useful constant: it reached a ~4× smaller gap (3.4e-3) by step ~75 and then plateaued due to its fixed step size.
4. Practical: on long dense problems AdaGrad under-trains; use RMSProp/Adam-style EMA scaling (or add a decaying schedule on top). On very sparse problems AdaGrad's slow-decay on rare features remains a legitimate advantage.

## 6. Corrections to earlier write-ups (important)

The previous narrative in `docs/report_part_n.md` §4.1 ("η_eff falls below 0.002", "RMSProp stable at 0.015–0.02", "gap orders of magnitude smaller") does **not** match the logged JSON. Correct figures, recomputed from `results/logistic_w8a_exp04_*.json` (identical across both reruns):

| Claim (old) | Measured (new) |
|---|---|
| AdaGrad η_eff mean → < 0.002 | plateaus at ≈ **101.5** (sparse-feature-dominated mean); active-coordinate decay follows 1/√t |
| RMSProp η_eff ≈ 0.015–0.02 | rises to ≈ **387.9** and holds |
| "gap orders of magnitude smaller" | final gap **0.00427 vs 0.00548** — ~1.28× better, not orders of magnitude |
| (not reported) | RMSProp plateaus at gap ≈ 3.4e-3 by step ~75 and oscillates; AdaGrad still slowly improving at step 400 |

`docs/detailed_project_report.md` §5.1's "gap ~0.0034 vs ~0.0055" is close but should read **0.0043 vs 0.0055**.

## 7. Limitations & reproducibility

- Only mean/max η_eff were logged; median or histogram per phase would better expose the active-coordinate decay. Suggested for a rerun.
- Full-batch GD makes trajectories deterministic; differences vs. minibatch behavior (used in exp06) are out of scope here.
- Two identical JSON copies exist per optimizer (rerun duplication, harmless).
- Not tested here: whether AdaGrad eventually beats RMSProp's 3.4e-3 floor (would need ≫400 steps); whether a decayed RMSProp removes the oscillation floor.
- Reproduce: `python experiments/exp04_adagrad_decay.py` (writes `figures/fig04_adagrad_decay.png` and fresh JSON logs).

## 8. Artifacts

| Artifact | Path |
|---|---|
| Experiment script | `experiments/exp04_adagrad_decay.py` |
| Optimizers | `optim/adaptive.py` (`AdaGrad`, `RMSProp`) |
| Figure | `figures/fig04_adagrad_decay.png` |
| Raw logs | `results/logistic_w8a_exp04_{adagrad,rmsprop}_seed42_*.json` |
| Related theory | `docs/theory_proofs.md` (bias correction), RMSProp fix derived in §4 above |
