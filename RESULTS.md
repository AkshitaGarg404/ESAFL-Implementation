# Results

All runs use `config.env` as committed (seed 42) unless stated otherwise. "Final accuracy" is the mean test accuracy over the last 5 evaluations (one every 10 rounds). Raw histories are in `results/*.json`; each file stores the exact config it ran with.

---

## 1. MNIST: main comparison (paper Figs. 5 and 7)

Settings: 2000 rounds, all paper defaults, λ = 1.35 (the paper's recommended value).

| Method | Final test acc. | Rounds to reach 90% | Sim. time to reach 90% | Sim. time for 2000 rounds | Avg. uploads per round |
|---|---|---|---|---|---|
| FedAvg | **0.970** | 50 | 3,747 s | 149,189 s | 32.1 / 50 |
| FedCS | 0.964 | 50 | **200 s** | 8,000 s | 17.2 / 50 |
| ESAFL (λ = 1.35) | 0.925 | 260 | 1,866 s | 14,806 s | 26.5 / 50 |

Paper: ESAFL ≈ FedAvg, and ESAFL beats FedCS by 3.54%. **Ours: ESAFL is 3.97% *below* FedCS with the default λ.**

Figures: `figures/fig5_mnist_round.png`, `figures/fig7_mnist_time.png`

### What matched the paper
- **Time efficiency vs. FedAvg** (the paper's Fig. 7 claim). FedAvg needs about 10× more simulated time per round, because it waits for the slowest CV. ESAFL reaches 90% in half of FedAvg's time.
- **Mobility hurts synchronous FL.** FedAvg loses about 36% of uploads to CVs leaving coverage during its long rounds.
- **The adaptive deadline works.** σ_t settles around 7.5 s, with about 25 uploads per round (= N_EXPECTED).

### What did not match
- ESAFL with λ = 1.35 ends below both baselines, and its curves are noisier.
- FedCS is the strongest per unit of time here. The paper's argument against FedCS is that it ignores slow CVs and generalises poorly. In our MNIST setup the FedCS-selected CVs still cover enough classes, because CVs move and FedCS's selection changes over time.

---

## 2. MNIST: effect of λ (paper Fig. 9)

| λ | Final test acc. | Final val. acc. | Rounds to 90% |
|---|---|---|---|
| 0.75 | **0.964** | **0.958** | 80 |
| 1.00 | 0.962 | 0.957 | 100 |
| 1.35 | 0.925 | 0.916 | 260 |

Figure: `figures/fig9_mnist_lambda.png`

The paper's **text** says λ = 1.35 is best. The paper's **Fig. 9 plot** shows λ = 0.74 best and λ = 1.36 worst. **Our result agrees with the plot, not the text.** By validation accuracy (how §VI-A-4 says λ was tuned), we would pick λ = 0.75.

### Why λ > 1 hurts here (diagnosis)

With the literal Eq. (9) (path loss counted twice, see `IMPLEMENTATION_PLAN.md` §3.3), far-away CVs have upload delays of up to about 75 s, so with σ ≈ 7.5 s CVs spread over **up to 13 layers**:

| Layer | 1 | 2 | 3 | 4 | 5 | 6 | 7+ |
|---|---|---|---|---|---|---|---|
| Share of CVs | 53% | 19% | 10% | 6% | 4% | 4% | 4% |

With λ = 1.35, a layer-13 model gets 1.35¹³ ≈ **50×** the weight of a fresh one. That model is both stale and Non-IID. The paper's Fig. 3 shows only **4 layers** (max weight 1.35⁴ ≈ 3.3), and its Fig. 4 delays stop at about 10 s. Section 3 below tests this hypothesis.

---

## 3. Diagnostic: MNIST without the extra d^−α term (`USE_EXTRA_PATHLOSS=false`)

Same settings as §1–2, except Eq. (9) uses only the 3GPP channel gain (no second d^−α factor). Results: `results/no_extra_pathloss/`, figures: `figures/no_extra_pathloss/`.

| Method | Final test acc. (2000 rounds) | Rounds to 90% | Sim. time to 90% | Sim. time for 2000 rounds | Acc. at equal sim. time (≈1,982 s) | Avg. uploads per round |
|---|---|---|---|---|---|---|
| FedAvg | **0.971** | 40 | 207 s | 10,339 s | 0.942 | 46.0 / 50 |
| FedCS | 0.970 | 40 | 160 s | 8,000 s | 0.948 | 42.0 / 50 |
| ESAFL λ = 0.75 | 0.962 | 60 | **90 s** | 1,982 s | **0.962** | 39.3 / 50 |
| ESAFL λ = 1.00 | 0.961 | 70 | 100 s | 1,982 s | 0.961 | 39.3 / 50 |
| ESAFL λ = 1.35 | 0.954 | 150 | 180 s | 1,982 s | 0.954 | 39.3 / 50 |

λ sweep, by validation accuracy: 0.75 → 0.959, 1.0 → 0.958, 1.35 → 0.948.

### Findings
- **The layering diagnosis is confirmed.** Removing the delay tail shrinks the λ = 1.35 penalty from 3.9 points (§2) to 0.8 points. λ > 1 is still the worst choice, so our ranking still agrees with the paper's Fig. 9 *plot*, not its text.
- **ESAFL wins on time, as the paper claims.** At the same simulated time, ESAFL (any λ) beats both baselines: 0.962 vs. 0.948 for FedCS (+1.5%) and 0.942 for FedAvg. ESAFL also reaches 90% first (λ ≤ 1).
- **Per round, ESAFL is still slightly behind** (−0.9% vs. FedCS at 2000 rounds). Its rounds are ~4× shorter (σ ≈ 1 s vs. τ = 4 s), so 2000 rounds cover far less time.
- **The deadline does not settle at N_EXPECTED here.** σ oscillates around 1.0 s and uploads swing between ~30 and ~47 (mean 39, target 25). Most CVs' delays sit just below 1 s, so a small change in σ moves many CVs in or out at once, and the additive step β = 0.1 is too coarse to hold 25. σ never reached `SIGMA_MIN` (0.5 s).

### Takeaway
With the literal Eq. (9), our delays (tail up to 75 s) do not match the paper's Fig. 4 (up to ~10 s), and λ > 1 is heavily penalised. Without the extra term, the delays are too *short* (σ ≈ 1 s, almost a single layer) and the layering hardly matters. The paper's setting lies between the two. Neither variant reproduces the claim that λ = 1.35 is best.

---

## 4. CIFAR-10 (paper Figs. 6 and 8)

*(Running, 2500 rounds each. Logs: `logs/cifar10_*.log`. Summary appears in `logs/summary_cifar10.txt`.)*

---

## 5. Fig. 4: delay distribution

`figures/fig4_delay_pdf.png`. Our delays peak at about 3 s (paper: about 2 s), with a long tail up to about 75 s (paper: up to about 10 s). The tail comes from the d^−α term in Eq. (9). See section 2.
