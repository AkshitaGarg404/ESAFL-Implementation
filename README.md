# ESAFL: Mobility-Aware Semi-Asynchronous Federated Learning (replication)

A simple PyTorch replication of

> Z. Jin, C. Yang, Y. Ye, L. Zhang, J. Shen, J. Su, **"Mobility-Aware Semi-Asynchronous Federated Learning for Vehicular Networks,"** *IEEE Trans. Vehicular Technology*, vol. 75, no. 2, pp. 2001–2012, Feb. 2026.

The project simulates 50 connected vehicles (CVs) driving past one roadside unit (RSU). It trains a federated model with **ESAFL** (the paper's method) and with the two baselines, **FedAvg** and **FedCS**.

---

## 1. Quick start

```bash
# dependencies: python >= 3.9, torch, torchvision, numpy, scipy, matplotlib, pytest
pip install -r requirements.txt

python -m pytest tests -q                                  # 16 unit tests, one per equation (~2 s)
python run.py --algo esafl --set ROUNDS=50                 # quick smoke run (~20 s)

python experiments.py delays                               # Fig. 4
python experiments.py compare --dataset mnist              # Figs. 5 + 7
python experiments.py compare --dataset cifar10            # Figs. 6 + 8
python experiments.py lambda                               # Fig. 9

bash run_all.sh                                            # everything, in parallel
```

Outputs: `results/*.json` (history + the exact config used), `figures/*.png`, `logs/*.log`.

## 2. The method in one page

Each global round `t` of ESAFL (see `esafl/algorithms.py::run_esafl`):

| Step | What happens | Paper |
|---|---|---|
| 1 | The RSU estimates each CV's delay `t_k = t_comp + t_upload` from its CPU, data size and current position | Eqs. (6)–(11) |
| 2 | CVs are put into layers: layer `j = ceil(t_k / σ_t)` | Eq. (13) |
| 3 | Layer `j` uploads only in rounds where `t % j == 0` (fast CVs every round, slow CVs every j rounds) | Eqs. (14)–(15) |
| 4 | Scheduled CVs train from the (possibly stale) global model they last received, with an MCP regulariser | Eqs. (17)–(18) |
| 5 | The RSU aggregates with weights `λ^{a_k} · \|D_k\|`, where `a_k` is the model's age (AoFP) | Eqs. (19)–(21) |
| 6 | The new global model is sent **only** to this round's uploaders | §IV-C |
| 7 | The deadline adapts: `σ_{t+1} = σ_t + β (N_exp − N_act)/N_exp · σ_t` | Eq. (12) |

The baselines:
- **FedAvg:** every CV trains every round, and the RSU waits for the slowest one.
- **FedCS:** only CVs with `t_k ≤ τ` take part, and each round lasts `τ`.

In all three schemes, an upload is **lost** if the CV drives out of the RSU's area before finishing.

## 3. Code map

```
config.env              <- EVERY number. Tagged [PAPER], [ASSUMPTION] or [PAPER-FIX]
run.py                  one experiment -> results/<dataset>_<algo>.json
experiments.py          paper figures (4, 5-8, 9)
plot.py                 figures from results/*.json + headline numbers
run_all.sh              all experiments in parallel
esafl/
  config.py             env-file loader (+ --set KEY=VALUE overrides)
  data.py               MNIST/CIFAR-10 loading, Non-IID split (2-3 majority classes, 800-1200 samples)
  models.py             2-layer MLP (hidden 100), LeNet-5
  vehicles.py           positions, mobility, delay model: Eqs. (6)-(11)
  client.py             local SGD (Eq. 4) / regularised SGD (Eqs. 17-18), evaluation
  aggregation.py        Eqs. (5), (16), (21)
  algorithms.py         FedAvg, FedCS, ESAFL (Algorithm 1, Eqs. 12-21)
tests/test_equations.py hand-computed checks for each equation
IMPLEMENTATION_PLAN.md  equation -> code mapping, paper inconsistencies, design decisions
CODE_REVIEW_ROADMAP.md  suggested order for reviewing the code
```

## 4. Changing assumptions

Every value the paper does not give is in `config.env` with an `[ASSUMPTION]` tag. You can edit the file, or override a value for one run:

```bash
python run.py --algo esafl --set LAMBDA=0.75 --set N_EXPECTED=15 --tag myexp
python run.py --algo fedcs --config my_other_config.env
```

A mistyped key raises an error, so a typo cannot silently do nothing.

## 5. Where the paper is inconsistent (and what we did)

Details are in `IMPLEMENTATION_PLAN.md` §3. In short:

1. **Table I vs. Fig. 4 (delay scale).** The literal Table I values give local computation of about 13,000 s per round, but Fig. 4 shows 0–10 s. `CPU_CYCLES_CALIBRATION=1e-4` rescales C_k to fix this; set it to `1` for the literal values.
2. **Channel-gain typo.** We use the standard 3GPP `10^(−(128.1+37.6·log10 d_km)/10)`.
3. **Eq. (9) applies path loss twice** (h_k and d^−α). We keep it, as written. It produces a long delay tail (up to about 75 s for far-away CVs), whereas Fig. 4 stops near 10 s. `USE_EXTRA_PATHLOSS=false` drops the d^−α term.
4. **Best λ.** The text says λ = 1.35 is best; the Fig. 9 legend shows 0.74 doing best. The default is the text's 1.35; the sweep runs both sides.
5. **Clustering once vs. per round.** Algorithm 1 clusters once; §IV-A re-clusters every round. The default is per round (`RELAYER_EVERY_ROUND`).

## 6. Results

See `RESULTS.md` (filled in after the full runs finish) and `figures/`.
