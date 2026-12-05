# Implementation Plan: ESAFL Replication

**Paper:** Jin et al., *Mobility-Aware Semi-Asynchronous Federated Learning for Vehicular Networks*, IEEE TVT, vol. 75, no. 2, Feb. 2026.

**Goal:** a simple, readable PyTorch simulation that reproduces the paper's method (ESAFL), its two baselines (FedAvg, FedCS), and its experiments (Figs. 4–9). Every number lives in `config.env`, tagged `[PAPER]` or `[ASSUMPTION]`.

---

## 1. What the paper specifies (and where)

| Piece | Paper source | Code location |
|---|---|---|
| Local loss and global objective | Eqs. (1)–(3) | `esafl/client.py` (cross-entropy), `esafl/simulator.py` (global train loss = Σ ρ_k F_k) |
| Local SGD | Eq. (4) | `client.local_train(..., use_regulariser=False)` |
| FedAvg aggregation | Eq. (5) | `aggregation.fedavg_weights` |
| Computation delay | Eq. (6) | `vehicles.VehicularNetwork.comp_delay` |
| Mobility | Eq. (7) | `vehicles.VehicularNetwork.position` |
| Distance to the RSU antenna | Eq. (8) | `vehicles.VehicularNetwork.distance` |
| Shannon rate | Eq. (9) | `vehicles.VehicularNetwork.rate` |
| Upload delay | Eq. (10) | `vehicles.VehicularNetwork.upload_delay` |
| Total delay t_k | Eq. (11) | `vehicles.VehicularNetwork.total_delay` |
| Dynamic deadline σ_t | Eq. (12) | `algorithms.update_deadline` |
| Layer assignment m_{k,j} | Eq. (13) | `algorithms.assign_layers` |
| Layer schedule n_j = [t % j == 0] | Eq. (14) | `algorithms.layer_is_active` |
| Upload indicator u_k | Eq. (15) | `algorithms.run_esafl` |
| Data-size aggregation | Eq. (16) | `aggregation.fedavg_weights` (λ = 1 case) |
| Regularised local loss (MCP, ref. [29]) | Eqs. (17)–(18) | `client.local_train(..., use_regulariser=True)`, `client.mcp_grad` |
| s_k(t), AoFP a_k(t) | Eqs. (19)–(20) | `algorithms.run_esafl` (`last_sync` array) |
| AoI-weighted aggregation | Eq. (21) | `aggregation.aoi_weights` |
| Algorithm 1 | §IV-D | `algorithms.run_esafl` |
| Baselines FedAvg, FedCS | §VI-A-3 | `algorithms.run_fedavg`, `algorithms.run_fedcs` |
| Table I parameters | §VI, Table I | `config.env` |
| Non-IID split (2–3 majority classes, 800–1200 samples) | §VI-A-1 | `esafl/data.py` |
| MLP (hidden 100) and LeNet-5 | §VI-A-1 | `esafl/models.py` |
| 50 CVs, 500 m × 500 m, RSU at centre | §VI-A-2 | `vehicles.py` + `config.env` |

## 2. Table I, as printed

| Parameter | Value |
|---|---|
| \|D_k\| | 1000 (the text says 800–1200 per CV, average 1000) |
| RSU height H | 10 m |
| CPU cycles per sample C_k | U(1,3) × 10⁹ cycles (printed as "U(1.3)") |
| Bandwidth B | 20 MHz |
| CPU frequency f_k | U(1,5) GHz |
| Max uplink power P_max | 17 dBm |
| Channel gain h_k | 10^−(128.1 + 37.6 log10(d_k))/10 (3GPP; d in km) |
| Path loss exponent α | 2 |
| Noise σ² | −100 dBm |
| θ log2(1/ε) | 1 × log2(1/10⁻⁶) |
| Batch size | 20 |
| Local epochs | 1 |
| Model size U | 10⁵ bits |
| CV speed v | 20 m/s |
| Learning rate η | 0.005 |

The figures add: T = 2000 rounds (MNIST, Fig. 5) and T = 2500 rounds (CIFAR-10, Fig. 6).

## 3. Inconsistencies found in the paper (resolved in config, never silently)

1. **Delay scale.** Plugging Table I into Eq. (6) gives t_comp ≈ 19.93 × 2·10⁹ × 1000 / 3·10⁹ ≈ **13,000 s**, but Fig. 4 shows delays of **0–10 s**. At 20 m/s, every CV would also leave the 500 m area before uploading. We keep Eq. (6) exactly as written and add one knob, `CPU_CYCLES_CALIBRATION` (default 1e-4, so the effective C_k is U(1,3)·10⁵). That puts t_comp at about 0.4–6 s, matching Fig. 4's range. Set it to `1` for the literal Table I.
2. **Channel-gain typo.** Read literally, the printed parentheses make the exponent ≈ −128, which means zero rate. We use the standard 3GPP form 10^(−(128.1 + 37.6 log10 d_km)/10).
3. **Path loss counted twice.** Eq. (9) multiplies h_k (which already contains path loss) by d^−α. We implement Eq. (9) as written, with d in metres (the coordinate system of Eqs. (7)–(8)). The flag `USE_EXTRA_PATHLOSS` can switch the d^−α term off.
4. **λ in Fig. 9 vs. the text.** The text says λ = 1.35 is best. The Fig. 9 legend says 0.74/1.36, and 0.74 performs best. The default is the text's value (1.35). The λ sweep runs {0.75, 1, 1.35}.
5. **Eq. (16)/(21) indices.** They write u_j^t; by context it is u_k^t (Eq. 15).
6. **Algorithm 1 vs. §IV-A.** Algorithm 1 clusters once before training, but §IV-A defines a per-round assignment m^t_{k,j} with a dynamic σ_t. The default re-assigns every round (`RELAYER_EVERY_ROUND=true`).
7. **Round indexing.** Algorithm 1 loops t = 0..T−1, but Eq. (14) (t % j == 0) would make every layer active at t = 0, and Eq. (12) starts at σ_1. We index rounds t = 1..T.
8. **Who receives the global model.** §IV-C says the RSU broadcasts the new model only "to the CVs that uploaded models". Algorithm 1 (lines 5–7: every CV "Receive[s] the broadcast global model ω^t" each round), §IV-D and Eqs. (18)/(21) imply every CV receives it each round. `BROADCAST_TO_ALL` selects between them. Iterations 00–03 used the §IV-C reading; iteration 04 tests the Algorithm 1 reading (see `PROGRESS.md`).

## 4. Design decisions that the paper leaves open (all in `config.env` as `[ASSUMPTION]`)

- σ_init, β, N_exp (Eq. 12); the FedCS deadline τ.
- ξ, and the MCP parameters μ and γ (Eq. 17). Where ∇r is evaluated: the paper writes ∇r(w^t), the global model.
- The majority-class fraction in the Non-IID split; the validation split size.
- Initial positions: "Poisson distribution" with fixed K is equivalent to uniform positions in the square.
- Movement: all CVs move along +x (Eq. 7). A CV that leaves the area re-enters on the other side, so K stays constant. The paper lists dynamic arrivals and departures as future work.
- **Upload failure:** an upload fails if the CV crosses the coverage boundary between starting its local training and finishing its upload (the problem the paper motivates in §I).
- **Round wall-clock duration:** ESAFL uses σ_t (the RSU aggregates "when the deadline is reached"). FedAvg waits for the slowest CV, max_k t_k. FedCS uses the deadline τ.
- Activation functions, input normalisation, seed, evaluation frequency.

## 5. Simulation loop (one round)

```
ESAFL round t (duration sigma_t):
  1. RSU estimates t_k for every CV from its current position  (Eqs. 6-11)
  2. Assign each CV to layer j = ceil(t_k / sigma_t)            (Eq. 13)
  3. Scheduled CVs: u_k = 1 if t % j == 0                       (Eqs. 14-15)
  4. Each scheduled CV trains from the global model it last received,
     w^{s_k(t)}, with the regularised loss                      (Eqs. 17-18)
     Its upload succeeds if it finished in time and did not leave coverage
  5. RSU aggregates the successful uploads with weights
     lambda^{a_k(t)} |D_k|                                      (Eqs. 19-21)
  6. New global model is sent only to the CVs that uploaded; s_k <- t
  7. sigma_{t+1} from N_act (successful uploads this round)     (Eq. 12)
  8. Wall clock += sigma_t; CVs move                            (Eq. 7)
```

FedAvg: all CVs train from the current global model; round time = max t_k. FedCS: only CVs with t_k ≤ τ; round time = τ. Neither baseline uses the regulariser.

## 6. File layout

```
config.env               every parameter ([PAPER] / [ASSUMPTION])
run.py                   one experiment: --algo {esafl,fedavg,fedcs} --dataset {mnist,cifar10}
experiments.py           reproduces Figs. 4-9 (calls run.py logic, then plot.py)
plot.py                  plots from results/*.json
esafl/config.py          env-file loader
esafl/data.py            datasets + Non-IID split
esafl/models.py          MLP, LeNet-5
esafl/vehicles.py        positions, mobility, delay model (Eqs. 6-11)
esafl/client.py          local training (Eqs. 4, 17, 18), evaluation
esafl/aggregation.py     Eqs. 5, 16, 21
esafl/algorithms.py      ESAFL (Alg. 1, Eqs. 12-21), FedAvg, FedCS
tests/test_equations.py  unit tests: each equation checked against hand-computed numbers
```

## 7. Order of work

1. `config.env` + loader
2. Models, data split
3. Delay and mobility model, plus the Fig. 4 delay-PDF check
4. Local training and aggregation
5. FedAvg, FedCS, ESAFL loops
6. Unit tests for every equation
7. Short smoke run of every algorithm, then the full experiments
8. README + code-review roadmap

## 8. Experiments to reproduce

| Fig. | What | Command |
|---|---|---|
| 4 | PDF of CV delays | `python experiments.py delays` |
| 5 / 7 | MNIST: acc and loss vs. rounds and vs. time | `python experiments.py compare --dataset mnist` |
| 6 / 8 | CIFAR-10: acc and loss vs. rounds and vs. time | `python experiments.py compare --dataset cifar10` |
| 9 | λ sweep on MNIST | `python experiments.py lambda` |

Headline numbers to compare against: MNIST, ESAFL ≈ FedAvg and +3.54% over FedCS. CIFAR-10, ESAFL ≈ 0.69, FedAvg ≈ 0.67, FedCS ≈ 0.52 (reported as +33.23% over FedCS).
