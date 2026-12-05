# Replication Progress Tracker (MNIST)

Goal: reproduce the **trends** (not the exact values) of the paper's MNIST results, Figs. 4, 5, 7 and 9. Figs. 6 and 8 are CIFAR-10. They get re-checked once the MNIST trends hold.

Every iteration is one git commit. Its outputs are in `results/iterations/<iter>/`:

| File | Contents |
|---|---|
| `figures/fig4_delay_pdf.png` | Paper Fig. 4: delay density |
| `figures/fig5_mnist_round.png` | Paper Fig. 5: accuracy and training loss vs. rounds |
| `figures/fig7_mnist_time.png` | Paper Fig. 7: accuracy vs. simulated time |
| `figures/fig9_mnist_lambda.png` | Paper Fig. 9: λ sweep |
| `figures/diag_staleness.png` | Our diagnostic (not in the paper): model age and weight share per round |
| `metrics.json`, `trends.md` | All numbers, and PASS/FAIL per trend |
| `seed<S>/*.json`, `logs/` | Raw histories, each with its full config |

**Baseline reuse.** FedAvg and FedCS are deterministic, and the ESAFL-only settings (λ, σ, `AGE_CAP`, the regulariser) never reach them. `replicate.py` therefore fingerprints each baseline run, using its relevant config values plus the source of the code it executes. If an earlier iteration has the same fingerprint, the result is copied instead of re-run. Verified: the FedAvg and FedCS logs of iterations 02 and 03 were digit-identical. Baselines are only re-run when a shared setting or shared code changes (delays, data, model, training).

To reproduce an iteration: `git checkout <commit>`, then `python replicate.py run --iter <name> $(cat results/iterations/<name>/overrides.txt | sed 's/^/--set /')`

---

## Rules for this loop

These were set before any iteration was judged.

1. **Changes must be justified by the paper.** Each change fixes a place where the code deviates from the paper's text, equations, figures or stated assumptions, or it resolves a documented ambiguity in a defensible way. A change that only helps ESAFL isn't allowed.
2. **Fairness.** A change to the shared system model (delays, mobility, data) applies to all three methods.
3. **Revert rule.** If an iteration scores worse than the best so far, revert its change and try something else. Reverted attempts stay in this log.
4. **New behaviour goes behind a config flag** in `config.env` (default = old behaviour). Once an iteration is accepted, its flags become the defaults.
5. **One seed (42) while iterating. The final claims use 3 seeds** (42, 43, 44).
6. **Stopping rule.** If the paper-justified options run out before the trends appear, we stop and report which trends do not replicate, and why.

## Trend definitions (fixed)

"ESAFL" means λ = 1.35, the paper's recommended value. "Final accuracy" is the mean test accuracy of the last 5 evaluations, taken every 10 rounds over 2000 rounds.

| Trend | Paper claim (Sec. VI-B) | Pass criterion |
|---|---|---|
| T1 | Fig. 5: "ESAFL achieves training performance comparable to that of FedAvg" | ESAFL final acc ≥ FedAvg − 1 point |
| T2 | Fig. 5: "FedCS exhibits the poorest performance"; ESAFL +3.54% over FedCS | ESAFL > FedCS, and FedCS < FedAvg |
| T3 | Fig. 7: "ESAFL reaches convergence within 10,000 s while FedAvg's model remains undertrained" | At ESAFL's final time, ESAFL acc > FedAvg acc, **and** ESAFL reaches 90% sooner |
| T4 | Fig. 9: λ = 1.35 "significantly outperforms" λ = 1; λ = 0.75 "performed worse than λ = 1.35" | acc(1.35) > acc(1.0) and acc(1.35) > acc(0.75) |
| T5 | Fig. 4: delay density, peak ≈ 2 s, range ≈ 0–10 s | Peak in 1–3 s and 95th percentile ≤ 10 s |

---

## Summary

| Iter | Change (cumulative) | T1 | T2 | T3 | T4 | T5 | Score | Decision |
|---|---|---|---|---|---|---|---|---|
| 00 | Original settings (literal Eq. 9, with upload loss) | ❌ | ❌ | ✅ | ❌ | ❌ | 1/5 | baseline |
| 01 | Drop the extra d^−α term in Eq. 9 | ❌ | ❌ | ✅ | ❌ | ✅ | 2/5 | superseded by 02 |
| 02 | Delays calibrated to Fig. 4, no upload loss | ❌ | ❌ | ✅ | ❌ | ✅ | 2/5 | **kept** (best Fig. 4 match) |
| 03 | + bounded AoI weight (Assumption 8), `AGE_CAP=4` | | | | | | | running |

---

## Iteration 00: original settings

**Settings:** `config.env` as first written. Eq. (9) is read literally, so path loss is applied twice. An upload is lost if the CV leaves the area while uploading.

**Results:** 1/5. Full table in `results/iterations/00_original/trends.md`.

| | FedAvg | FedCS | ESAFL λ=0.75 | ESAFL λ=1.0 | ESAFL λ=1.35 |
|---|---|---|---|---|---|
| Final test acc. | **0.970** | 0.964 | 0.964 | 0.962 | 0.925 |

**Where it fell short:**
- **T5:** delays reach about 100 s (95th percentile 47 s), against about 10 s in the paper.
- **T1, T2, T4:** ESAFL at λ = 1.35 is the worst run. A 300-round instrumented run showed why. In 9% of rounds, a single model 13–68 rounds old held more than 50% of the aggregation weight (1.35⁶⁸ ≈ 7×10⁸). That effectively resets the global model to an ancient one. The old models come from far, slow CVs whose uploads kept getting lost at the area edge while they held an old base model.

## Iteration 01: no extra path-loss term

**Change:** `USE_EXTRA_PATHLOSS=false`. Eq. (9) uses only the 3GPP channel gain from Table I. Including both counts path loss twice (`IMPLEMENTATION_PLAN.md` §3.3).

**Results:** 2/5. T5 now passes. The λ = 1.35 penalty shrank from 3.9 to 0.8 points, but λ = 1.35 is still the worst.

**Where it fell short:**
- **Delays are now too short:** 95th percentile 4.4 s. Upload time is about 1 ms, so the delay is pure computation, and σ falls to about 1 s.
- **FedCS isn't penalised.** With τ = 4 s, it includes 42 of 50 CVs, so it behaves almost like FedAvg.

## Iteration 02: delays calibrated to Fig. 4, no upload loss ← kept

**Changes:**
- `CPU_CYCLES_CALIBRATION=2e-4` (was 1e-4). Delays now peak at about 2–3 s with a maximum of about 10.6 s, matching Fig. 4.
- `MOBILITY_UPLOAD_LOSS=false`. The paper never models a lost upload; it handles mobility through re-layering.

A side effect matches the paper's argument. Delays are now mostly computation, which is fixed per CV, so FedCS keeps excluding the same slow CVs (35 of 50 upload).

**Results:** 2/5.

| | FedAvg | FedCS | ESAFL λ=0.75 | ESAFL λ=1.0 | ESAFL λ=1.35 |
|---|---|---|---|---|---|
| Final test acc. | **0.971** | 0.965 | 0.961 | 0.961 | 0.949 |

**Where it fell short:**
- **λ = 1.35 is still the worst** (T4). ESAFL trails FedCS by 1.6% (T2).
- **ESAFL at λ = 1.0 also trails FedCS**, with no age weighting at all. So the stale *bases* (models trained from an old global model) hurt as well, not only the λ weighting.
- **Kept anyway.** It is the only setting whose delays match Fig. 4, so it is the base for the next iterations.

## Iteration 03: bounded AoI weight (Sec. V, Assumption 8)

**Paper justification:**
- The convergence analysis assumes bounded staleness, "s_k(t) ≥ t − τ_max" (Assumption 6).
- It also assumes a bounded AoI weight, "0 < W_min ≤ W(a_k(t)) ≤ W_max" (Assumption 8).
- Our implementation guaranteed neither. Ages reached 68, so weights were effectively unbounded.

**Change:** new flag `AGE_CAP`, with W(a) = λ^min(a, AGE_CAP). The paper gives no value. We use 4, because Fig. 3 shows four layers and a layer-4 CV uploads every 4 rounds, so its regular age is 4. This bounds W_max at 1.35⁴ ≈ 3.3. Only the *weight* is capped; the true age is still logged.

**Settings:** iteration 02 + `AGE_CAP=4`.

**Results:** *(running)*
