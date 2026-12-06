# Replication Progress Tracker (MNIST)

> **Status (6 Dec 2026, 06:10): paused, no runs active.** Final result: **iteration 05 settings on 3 seeds, 4/5 trends** (see "Final" at the bottom).
>
> | Trend | Status (3-seed mean) |
> |---|---|
> | T1: ESAFL ≈ FedAvg per round | ✅ marginal: −0.89 pt (limit −1 pt) |
> | T2: FedCS worst; ESAFL +2.3% vs. paper's +3.54% | ✅ on every seed |
> | T3: ESAFL fastest over time | ✅ |
> | T5: delays as in Fig. 4 | ✅ |
> | T4: λ = 1.35 best | ❌ λ = 1.35 lowest on every seed (spread ≤ 0.1 pt) |
>
> Iteration 06 (4 layers, as in Fig. 3) also reaches 4/5 on one seed: T1 is clearer (−0.6 pt) but T2 is narrow (+0.5%).
>
> **Main findings:**
> 1. ESAFL's per-round gap to FedAvg comes from aggregating fewer models per round: 25 models give −0.9 pt, 35 give −0.6 pt.
> 2. T2 depends on the FedCS deadline τ, which the paper never gives. τ ≤ 2 s → FedCS worst. τ ≥ 3 s → FedCS ties or beats ESAFL.
> 3. λ has no effect once age weights are bounded, because a CV's latency is unrelated to its data under the paper's partition.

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
| 03 | + bounded AoI weight (Assumption 8), `AGE_CAP=4` | ❌ | ❌ | ✅ | ❌ | ✅ | 2/5 | **kept** (λ=1.35 +1.1 pt; T1 missed by 0.07 pt) |
| 04 | + global model broadcast to all CVs (Algorithm 1), `BROADCAST_TO_ALL=true` | ❌ | ❌ | ✅ | ❌ | ✅ | 2/5 | neutral, **not adopted** (no measurable effect) |
| 05 | iteration 03 + FedCS τ = ESAFL's mean round time (1.86 s) | ❌ | ✅ | ✅ | ❌ | ✅ | **3/5** | **kept** (best so far) |
| 06 | iteration 03 + `N_EXPECTED=35` (4 layers, as in Fig. 3) + FedCS τ = ESAFL's mean round time (2.90 s) | ✅ | ✅ | ✅ | ❌ | ✅ | **4/5** | 1 seed only; T2 margin small (+0.5 pt). Alternative to 05 |
| **F** | **iteration 05 settings, 3 seeds (42, 43, 44)** | ✅ | ✅ | ✅ | ❌ | ✅ | **4/5** | **final result** (T1 on the 3-seed mean; seed 42 alone misses it by 0.07 pt) |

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

**Settings:** iteration 02 + `AGE_CAP=4`. FedAvg, FedCS and ESAFL λ=1.0 were reused from iteration 02, because the cap cannot change them (with λ=1, 1^a = 1).

**Results:** 2/5, but a clear improvement. Details in `results/iterations/03_age_cap/`.

| | FedAvg | FedCS | ESAFL λ=0.75 | ESAFL λ=1.0 | ESAFL λ=1.35 |
|---|---|---|---|---|---|
| Final test acc. | **0.971** | 0.965 | 0.961 | 0.961 | 0.960 (was 0.949) |

- **The weight collapse is gone.** No round gave any single model more than 50% of the weight (iteration 00: 9% of rounds).
- **λ = 1.35 gained 1.1 points** and now ties the other λ values (all within 0.001).
- **T1 missed by 0.07 points.** ESAFL 0.9602 vs. the threshold 0.9609.

**Where it fell short:**
- **ESAFL plateaus at about 0.961 for every λ**, below FedCS (0.965) and FedAvg (0.971). Since λ no longer matters, the gap comes from what ESAFL aggregates, not how it weights it.
- **Models are still trained from old global models.** Some are up to 20 rounds old, although the largest layer index is about 6. Two reasons:
  - A CV that finishes before its scheduled round sits idle on its finished model and keeps waiting.
  - Only uploaders receive the new global model (our §IV-C reading), so a waiting CV can't refresh its base.

**Decision:** kept. It is strictly better than 02 and fixes a violation of the paper's own assumptions.

## Iteration 04: global model broadcast to every CV (Algorithm 1)

**Paper justification.** The paper contradicts itself here (now listed among the inconsistencies):
- **§IV-C:** the RSU "broadcasts the aggregated model ... to the CVs that uploaded models". Iterations 00–03 followed this.
- **Algorithm 1, lines 5–7:** inside the loop over rounds, "for CV k ∈ K in parallel do: Receive the broadcast global model ω^t". That means every CV, every round.
- **§IV-D:** "During each global iteration t, once the CVs receive the global model w^t, they train and update their respective local models". Eq. (18) uses the current w^t, and Eq. (21) aggregates w_k^t, a model from the *current* round.

Algorithm 1, §IV-D and both equations agree with each other, so they outweigh the single sentence in §IV-C.

**Change:** new flag `BROADCAST_TO_ALL`, implemented in `run_esafl_alg1` in `esafl/algorithms.py`.
- A CV scheduled in round t (Eq. 15) starts training t_k seconds before the deadline, "just in time".
- It starts from the newest global model broadcast by then. So its base is at most about j rounds old (j = its layer), and it never waits idle on a stale model.
- The AoI age is unchanged: Eqs. (19)–(20) define s_k by the last round the CV uploaded.
- A new diagnostic, `base_lag_max`, logs how old the base models are.

**Settings:** iteration 03 + `BROADCAST_TO_ALL=true`. Only the three ESAFL runs execute; the baselines are reused automatically.

**Results:** 2/5, no measurable change from iteration 03.

| | ESAFL λ=0.75 | ESAFL λ=1.0 | ESAFL λ=1.35 |
|---|---|---|---|
| Iteration 03 | 0.9611 | 0.9609 | 0.9602 |
| Iteration 04 | 0.9602 | 0.9605 | 0.9604 |

- **Fresher bases, same accuracy.** Model ages dropped (max 20 → 12 rounds), but accuracy moved by at most 0.001, well within seed noise (see D3).
- **Stale starting models are not what limits ESAFL** at these settings.

**Decision:** neutral, so not adopted. Iteration 03 stays the base, because it is the simpler default code path and iteration 05 reuses its ESAFL runs. `BROADCAST_TO_ALL` stays in the code with the paper contradiction documented (`IMPLEMENTATION_PLAN.md` §3.8), so a reviewer can choose either reading.

**Partial check (round ~1500):** iteration 04 tracks iteration 03 within 0.1 points (λ=0.75: 0.9551 vs 0.9563; λ=1.35: 0.9555 vs 0.9554). Training from fresher global models makes almost no difference, so stale bases are not what holds ESAFL back.

---

## Diagnostics (not iterations: nothing here is adopted into the defaults)

Iterations 02–04 all plateau around 0.961. These runs measure what drives the remaining gap. All use iteration 03's settings.

| ID | Question | Runs | Folder |
|---|---|---|---|
| D1 | Does the MCP regulariser (Eqs. 17–18, used only by ESAFL) cost accuracy? | ESAFL ×3 λ with `XI=0` | `results/iterations/D1_xi0/` |
| D2 | How sensitive is T2 (FedCS worst) to the FedCS deadline τ, which the paper never gives? | FedCS with τ = 2, 3 s (τ = 4 s exists) | `results/iterations/D2_fedcs_tau/` |
| D3 | Which differences are real and which are seed noise? | All 5 runs on seeds 43 and 44 (+42 from iteration 03) | `results/iterations/D3_seeds/` |

Running runs are checked every 3 minutes with `python replicate.py status --ref 03_age_cap`. It flags a crash, a NaN loss, a stalled log, or accuracy more than 2 points below the reference iteration at the same round.

### Diagnostic findings so far (partial)

- **D1 (ξ = 0): concluded, stopped early at round ~340 to free CPU.** At every evaluation up to round ~340 (34 checkpoints), accuracy matched the regularised run within 0.001 for every λ, with no drift. At our settings the MCP term is negligible: ξ·∇r ≤ 0.01 × 0.01 = 10⁻⁴ per weight. The paper gives no μ/γ, so we can't say whether its regulariser was stronger. Either way, it doesn't explain ESAFL's gap.
- **Why T2 fails at τ = 4 s.** Averaged over 400 s of mobility, the classes covered by FedCS's selected CVs compare with the full data as follows:

  | FedCS τ | CVs selected per round | CVs never selected | Rarest class share (full data 7.3%) | TV distance to full label distribution |
  |---|---|---|---|---|
  | 2 s | 10 | 40 | **1.4%** | 0.165 |
  | 3 s | 25 | 25 | 6.5% | 0.047 |
  | 4 s (our default so far) | 35 | 15 | 6.6% | 0.057 |

  At τ = 4 s, FedCS's selection is almost unbiased. The mechanism the paper blames for FedCS's poor result ("a global model trained predominantly on data from these CVs") only appears at short deadlines.
- **D2 (partial):** at round 500, FedCS with τ = 2 s reaches 0.928, against 0.946 at τ = 4 s. ESAFL (λ = 1.35) is at 0.930, so the T2 ordering flips at short deadlines.
- **D2 (partial, round 900):** FedCS with τ = 2 s tracks ESAFL λ = 1.35 within 0.001 until round ~400. It then **plateaus near 0.93**, while ESAFL keeps improving:

  | Round | 100 | 300 | 500 | 700 | 900 |
  |---|---|---|---|---|---|
  | ESAFL λ=1.35 | 0.903 | 0.920 | 0.930 | 0.935 | 0.942 |
  | FedCS τ=2 s | 0.903 | 0.920 | 0.928 | 0.930 | 0.932 |
  | Gap (points) | 0.0 | 0.0 | +0.2 | +0.6 | **+1.0** |

  This is the paper's mechanism (§VI-B-1): FedCS trains on a class-biased subset and stalls, while ESAFL keeps every CV in the training.
- **D3, FedCS at τ = 4 s, stopped early (6 Dec, 00:05)** to cut machine load (load average ~54, thermal concerns). It isn't part of the final configuration, which uses τ = 1.86 s. Last values: seed 43 0.971 at round 1640, seed 44 0.968 at round 1600. As with seed 42 (0.965), FedCS at τ = 4 s is at or above ESAFL on every seed, so the τ = 4 s T2 failure is not seed noise.
- **D2 final: T2 sensitivity to the unspecified FedCS deadline τ** (seed 42, 2000 rounds). ESAFL λ = 1.35 = 0.960 (N_exp = 25) for comparison:

  | FedCS τ | Uploads/round | Final acc. | vs. ESAFL λ=1.35 | T2 (FedCS worst) |
  |---|---|---|---|---|
  | 1.86 s (= ESAFL round time, iter. 05) | 9 | 0.933 | −2.7 pt | ✅ |
  | 2 s | 10 | 0.935 | −2.5 pt | ✅ |
  | 3 s | 25 | 0.960 | 0.0 pt | ❌ (tie) |
  | 4 s (iters. 00–04) | 35 | 0.965 | +0.5 pt | ❌ |

  **Conclusion:** T2 holds only when FedCS's deadline is short enough that it selects ≲ 10 of 50 CVs. Above that, FedCS's subset covers the label distribution (see the coverage table) and FedCS matches or beats ESAFL. The paper never gives τ, so its T2 result can't be checked against a stated setting.

## Iteration 05: FedCS deadline matched to ESAFL's round time

**Paper justification:**
- The paper never gives τ ("a predefined deadline τ", §VI-A-3).
- Our τ = 4 s was an [ASSUMPTION], set equal to σ_init.
- Figs. 5 and 9 compare methods **per round**. That comparison is only fair if both methods get the same time per round.
- ESAFL's adaptive deadline averages **1.86 s per round**, the same for every λ, since σ depends only on participation.

**Rule, fixed before seeing the result:** FedCS τ = ESAFL's mean round time = 1.86 s. D2's τ = 2, 3, 4 s runs are reported next to it as a sensitivity check, so a reader can see how much T2 depends on τ.

**Change:** `FEDCS_DEADLINE=1.86`. Only FedCS re-runs. ESAFL never reads τ, so iteration 03's ESAFL results are copied, and FedAvg is reused automatically.

**Results: 3/5. T2 now passes.**

| | FedAvg | FedCS (τ = 1.86 s) | ESAFL λ=0.75 | ESAFL λ=1.0 | ESAFL λ=1.35 |
|---|---|---|---|---|---|
| Final test acc. | 0.971 | **0.933** | 0.961 | 0.961 | 0.960 |
| Uploads per round | 50 | 9 | ~25 (true mean, see below) | | |

- **ESAFL beats FedCS by +2.9%** (paper: +3.54%), and FedCS is the worst method, as in the paper.
- **Same mechanism as the paper.** FedCS keeps pace until round ~400, then plateaus at ~0.93 on its class-biased subset of about 9 CVs (§VI-B-1). D2's τ = 2 s run behaves the same way and ends at 0.935.

**Where it fell short:**
- **T1:** ESAFL is still 1.1 points below FedAvg per round. That is expected when ESAFL aggregates about 25 models per round and FedAvg aggregates 50.
- **T4:** λ makes no difference (all within 0.001).

**Decision:** kept. It is the best so far, and the τ rule was fixed before the result.


---

## Reporting bug found and fixed: ESAFL "uploads/round"

The metric tables for iterations 00–04 report about 40 uploads per round for ESAFL. **That number is wrong (biased).**
- **Cause:** uploads were only sampled on evaluation rounds, which are multiples of 10. A multiple of 10 is also a multiple of 2, 5 and 10, so layers 1, 2, 5 and 10 all upload on exactly those rounds.
- **True mean:** 24.7 uploads per round, measured by replaying the schedule (`replay_schedule.py`, below). That is exactly `N_EXPECTED=25`, so the deadline controller (Eq. 12) works as designed.
- **Not affected:** FedAvg and FedCS. They have no periodic schedule, so their samples are unbiased.
- **Fix:** ESAFL now logs `n_act` every round, and `replicate.py` uses it. Runs from iteration 05 on report correct numbers. Older tables are left as generated but should be read with this note.

**Consequence for T1.** Per round, ESAFL aggregates about **25 models**, against FedAvg's 50 (and 35 for FedCS at τ = 4 s). A per-round comparison (Fig. 5) gives ESAFL half of FedAvg's updates. That alone can explain most of the 1-point gap.

## New tool: `replay_schedule.py`

Which CVs upload in each round depends only on timing, never on the models. `replay_schedule.py` replays ESAFL's schedule without training, in about a minute. It reproduces the training runs exactly (iteration 03: 3,722 s), so schedule effects can be checked before spending hours on training. With iteration 03's settings:

| `N_EXPECTED` | Uploads per round | σ (median) | Layers (max index) | Mean round time |
|---|---|---|---|---|
| 25 (iterations 00–05) | 24.7 | 1.85 s | 6 | 1.86 s |
| 30 | 29.8 | 2.32 s | 5 | 2.33 s |
| **35** | 34.9 | 2.89 s | **4** | 2.90 s |
| 40 | 40.0 | 3.68 s | 3 | 3.68 s |
| 45 | 44.9 | 5.15 s | 3 | 5.15 s |

## Iteration 06: number of layers matched to Fig. 3

**Paper justification:**
- `N_EXPECTED` is unspecified ("a system-defined parameter", §IV-A). Our 25 was an [ASSUMPTION].
- The only quantitative hint is Fig. 3 and §IV-B: "the CV network is clustered into four layers". `N_EXPECTED=35` reproduces four layers, the same way iteration 02 calibrated the delays to Fig. 4.
- Caveat: §IV-B introduces the four layers with "for instance", so this anchor is weaker than Fig. 4's.

**Rules, fixed before the result:**
- `N_EXPECTED=35`.
- FedCS τ follows iteration 05's rule, so τ = ESAFL's new mean round time = **2.90 s**.

**Expected tension, stated in advance:**
- More uploads per round should help T1.
- But a longer ESAFL round means a longer matched FedCS deadline. Per the coverage table above, FedCS at τ ≈ 3 s is almost unbiased, so T2 may fail again.
- If the T1/T2 outcome flips with settings the paper never gives, that dependence is itself the finding.

**Runs:** ESAFL ×3 and FedCS. FedAvg is reused.

**Results (finished 6 Dec, ~05:00): 4/5, seed 42 only.**

| | FedAvg | FedCS (τ = 2.90 s) | ESAFL λ=0.75 | ESAFL λ=1.0 | ESAFL λ=1.35 |
|---|---|---|---|---|---|
| Final test acc. | 0.971 | 0.960 | 0.966 | 0.966 | 0.965 |
| Uploads per round | 50 | 24 | 35 | 35 | 35 |
| Time to 90% (s) | 413 | 145 | 194 | 194 | 194 |

- **T1 passes clearly:** ESAFL is 0.6 points below FedAvg, against 1.1 points in iteration 03. ~35 models per round instead of ~25 closes most of the gap, which confirms finding 1.
- **T2 passes, against the advance prediction, but narrowly:** ESAFL +0.5% over FedCS (paper: +3.54%). FedCS at τ = 2.9 s ends at 0.960, the same as D2's τ = 3 s run. ESAFL improved enough with more uploads to stay ahead.
- **T3 changes character:** FedCS reaches 90% sooner (145 s vs. 194 s), but T3 compares ESAFL only with FedAvg, so it still passes. In the paper, ESAFL is the fastest of all three.
- **T4 still fails:** all λ within 0.001.
- Staleness is lower: max age 6 rounds, against 20 in iteration 03.

**Decision:** recorded as an alternative, not adopted as the final result. It's a single seed, its T2 margin (0.5 pt) is within the seed spread seen in D3 (FedCS varies by 1.1 pt across seeds), and confirming it needs 8 more long runs. Iteration 05's configuration also reaches 4/5 when averaged over 3 seeds (below), with a T2 margin close to the paper's.

**Partial check, 21:42:**
- **Iteration 06** at round ~200: ESAFL is 0.6–0.7 points ahead of iteration 03 at the same round (0.9205 vs. 0.9138 for λ = 1.35). More models per round helps T1.
- **But FedCS at τ = 2.9 s is strong:** 0.937 at round 400. D2 (τ = 3 s) is at 0.957 by round 1330, level with ESAFL. T2 will probably fail in 06, as anticipated.
- **Seeds 43/44:** FedCS (τ = 1.86 s) plateaus at about 0.943 by round ~1400, while ESAFL is at about 0.951 by round ~1000. The T2 pass in iteration 05 holds across seeds. λ = 1.35 is again the lowest λ on both seeds (seed 44: 0.9476 vs. 0.9513 for λ = 0.75 at round ~1000), so T4's failure is not seed noise.

---

## Final: iteration 05 settings on 3 seeds (`results/iterations/F_final_3seeds/`)

Settings: iteration 02 delays (`USE_EXTRA_PATHLOSS=false`, `CPU_CYCLES_CALIBRATION=2e-4`, `MOBILITY_UPLOAD_LOSS=false`) + `AGE_CAP=4` + `FEDCS_DEADLINE=1.86`, `N_EXPECTED=25`. Seed 42 is from iterations 03/05. Seeds 43 and 44 are from D3 (ESAFL, FedAvg) and from the F runs (FedCS). ESAFL and FedAvg don't read τ, so the D3 runs have identical settings.

**4/5 trends replicated (mean of 3 seeds).**

| Final test acc. | Seed 42 | Seed 43 | Seed 44 | **Mean** |
|---|---|---|---|---|
| FedAvg | 0.9709 | 0.9727 | 0.9705 | **0.9714** |
| FedCS (τ = 1.86 s) | 0.9333 | 0.9437 | 0.9441 | **0.9404** |
| ESAFL λ = 0.75 | 0.9611 | 0.9657 | 0.9630 | **0.9633** |
| ESAFL λ = 1.0 | 0.9609 | 0.9657 | 0.9628 | **0.9631** |
| ESAFL λ = 1.35 | 0.9602 | 0.9654 | 0.9620 | **0.9625** |

| Trend | Result | Detail |
|---|---|---|
| T1: ESAFL ≈ FedAvg per round | ✅ (marginal) | −0.89 pt on the mean; per seed −1.07 / −0.73 / −0.85 pt, so seed 42 alone fails |
| T2: FedCS worst, ESAFL > FedCS | ✅ on every seed | ESAFL λ=1.35 **+2.3%** over FedCS on the mean (paper +3.54%); per seed +2.7 / +2.2 / +1.8 pt |
| T3: ESAFL fastest over time | ✅ | At ESAFL's end time (3,449 s): ESAFL 0.962 vs. FedAvg 0.946. Time to 90%: 181 s vs. 395 s |
| T4: λ = 1.35 best | ❌ on every seed | λ = 1.35 is the **lowest** on all three seeds. Spread ≤ 0.1 pt |
| T5: Fig. 4 delays | ✅ | peak 2.9 s, 95th percentile 8.7 s |

Note: `Uploads/round` for ESAFL in `F_final_3seeds/metrics.json` (42) is the biased estimate (see "Reporting bug"). Seed 42's run predates the `n_act` log. The true mean is ~25 (replay).

### What did not replicate, and why

1. **T4 (λ = 1.35 best, Fig. 9): not reproducible.** Under the paper's random, equal-size MNIST partition, a CV's latency (hence its AoI) is unrelated to its data, so re-weighting by age can't systematically help. Once weights are bounded (Assumption 8), λ changes accuracy by < 0.1 pt. The paper's own Fig. 9 plot also contradicts its text on the λ ordering (IMPLEMENTATION_PLAN.md §3).
2. **T1 and T2 hinge on settings the paper never gives.** `N_EXPECTED` (layers) and FedCS's τ:
   - N_exp = 25: T2 strong (+2.3%), T1 marginal (−0.9 pt).
   - N_exp = 35 (Fig. 3's four layers): T1 clear (−0.6 pt), T2 narrow (+0.5%, 1 seed).
   - τ ≥ 3 s at N_exp = 25: FedCS ties or beats ESAFL (D2), so T2 fails.

   No single setting reproduces both T1 and the paper's +3.54% margin.
3. **Magnitudes.** The paper's ESAFL vs. FedCS gain is +3.54%; ours is +2.3% (3 seeds). This is the same direction and order of magnitude.

### Status: paused

All runs have finished, and none are running. Per the user's request (machine heating up), no new runs were started.

Possible next steps, none started:
- Seeds 43/44 for iteration 06 (8 runs, ~6 h on an idle machine) to confirm or reject it as the final configuration.
- Re-check the CIFAR-10 figures (Figs. 6 and 8).
