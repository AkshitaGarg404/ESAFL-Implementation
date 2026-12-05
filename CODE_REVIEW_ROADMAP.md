# Code Review Roadmap

A suggested order for reviewing this replication. Each stop lists the file, what to read in the paper alongside it, what to check, and a command that exercises it. Total review time is about 2–3 hours.

Keep the paper (PDF) open next to the code. Every function's docstring names the equation it implements.

---

## Stop 0: orientation (10 min)

| Read | Why |
|---|---|
| `README.md` §2 | the whole method in one table |
| `IMPLEMENTATION_PLAN.md` §1 | equation → function map (use it as your checklist) |
| `IMPLEMENTATION_PLAN.md` §3 | the 7 places where the paper contradicts itself, and what we chose |

Run `python -m pytest tests -q` and confirm all 16 tests pass.

---

## Stop 1: `config.env` + `esafl/config.py` (15 min)

**Paper:** Table I (p. 8), §VI-A.

Check:
- [ ] Every `[PAPER]` value matches Table I or the cited section. Watch the units (GHz, MHz, dBm, bits).
- [ ] Every value the paper does **not** give is tagged `[ASSUMPTION]`. Ask yourself whether you agree with each one.
- [ ] `CPU_CYCLES_CALIBRATION` is the single biggest decision (`[PAPER-FIX]`). Read the comment and decide whether you accept it.
- [ ] `config.py`: `--set` with an unknown key must raise an error (`test_config_types_and_override`).

Try: `python run.py --algo esafl --set ROUNDS=5 --set LAMBDA=0.5`

---

## Stop 2: system model, `esafl/vehicles.py` (30 min) ★ most physics

**Paper:** §III-A (scenario), §III-C, Eqs. (6)–(11), Table I.

| Function | Equation | Check |
|---|---|---|
| `__init__` → `self.t_comp` | (6) | θ·log2(1/ε)·C_k·\|D_k\|/f_k |
| `position_x`, `_unwrapped_x` | (7) | x moves at +v; y is constant |
| `distance` | (8) | antenna at (0, 0, H) |
| `channel_gain` | Table I | 3GPP formula, **d in km** |
| `rate` | (9) | B·log2(1 + p·h·d^−α / σ²), **d in m** for d^−α |
| `upload_delay` | (10) | U / R |
| `total_delay` | (11) | rate evaluated at T + t_comp (when the upload starts). This timing is our choice |
| `crossed_boundary` | §I motivation | wrap-around road; an upload in progress is lost when the CV crosses the edge |

Questions to settle:
1. Is wrap-around re-entry acceptable? The paper keeps K = 50 fixed but never says what happens at the edge.
2. Do you want the double path loss of Eq. (9)? `USE_EXTRA_PATHLOSS` controls it. Compare `figures/fig4_delay_pdf.png` with the paper's Fig. 4.

Try: `python experiments.py delays`, then `python experiments.py delays --set USE_EXTRA_PATHLOSS=false`

Tests: `test_eq6_*`, `test_eq7_eq8_*`, `test_eq9_eq10_*`, `test_eq11_*`, `test_wraparound_*`

---

## Stop 3: data and models, `esafl/data.py`, `esafl/models.py` (20 min)

**Paper:** §VI-A-1.

Check:
- [ ] `_partition_non_iid`: 2–3 majority classes, 800–1200 samples, `MAJORITY_FRACTION` (an assumption) from the majority classes.
- [ ] Pool reuse: 50 × ~1000 samples is close to the whole dataset, so some samples repeat across CVs once a class pool runs out. Is that acceptable to you?
- [ ] The validation split (`VAL_SIZE`) is carved out **before** partitioning, so no CV sees it.
- [ ] `MLP`: 784 → 100 → 10 ("two-layer DNN, hidden 100"). `LeNet5`: 2 conv + 3 FC.

Test: `test_non_iid_partition`

---

## Stop 4: local training, `esafl/client.py` (20 min)

**Paper:** Eq. (4), Eqs. (17)–(18), ref. [29] (MCP).

Check:
- [ ] Baselines call `local_train(..., use_regulariser=False)`, which is plain SGD (Eq. 4).
- [ ] ESAFL adds `ξ·∇r(w^t)`. Note that ∇r is taken at the **received global model**, exactly as Eq. (18) writes it. `REG_GRAD_AT=local` is the alternative.
- [ ] `mcp_grad` matches the MCP derivative given in the docstring.
- [ ] The SGD step is manual (`p -= lr * g`), so the regulariser is visible in the code. No optimizer hides it.
- [ ] `evaluate` reports mean cross-entropy and accuracy.

Test: `test_mcp_gradient`

---

## Stop 5: aggregation, `esafl/aggregation.py` (10 min)

**Paper:** Eqs. (5), (16), (21).

Check:
- [ ] `weighted_average` normalises the weights (the denominator of Eqs. 16/21).
- [ ] `aoi_weights` = λ^{a_k}·|D_k|, and λ = 1 gives back FedAvg (`test_lambda_one_equals_fedavg`).
- [ ] The paper writes `u_j^t` in Eqs. (16)/(21); we read it as `u_k^t`.

---

## Stop 6: the algorithms, `esafl/algorithms.py` (45 min) ★ core logic

**Paper:** §IV (all), Algorithm 1, §VI-A-3 (baselines).

Read in this order:

1. **Pure helpers** (top of file):
   - `update_deadline` → Eq. (12)
   - `assign_layers` → Eq. (13)
   - `layer_is_active` → Eqs. (14)–(15)

   Tests: `test_deadline_*`, `test_layer_*`.
2. **`run_fedavg`:** every CV trains from the same global model. Round time = slowest CV. Uploads from CVs that left coverage are dropped.
3. **`run_fedcs`:** selection `t_k ≤ τ`, round time = τ.
4. **`run_esafl`:** trace one round with the per-CV state described in the docstring (`base`, `last_sync`, `train_start`, `need`):
   - [ ] layers are recomputed every round (§IV-A) unless `RELAYER_EVERY_ROUND=false` (Algorithm 1)
   - [ ] a CV uploads iff it is **scheduled** (Eq. 15) **and ready** (its training and upload finished before the deadline without leaving coverage)
   - [ ] age `a_k = t − last_sync[k]` (Eq. 20), with `last_sync` starting at 1 (Eq. 19)
   - [ ] the new global model goes **only** to uploaders (§IV-C, "broadcasts ... to the CVs that uploaded")
   - [ ] CVs that left coverage restart their training at the round end, still holding their old base model
   - [ ] σ is updated **after** the round from `N_act` (Eq. 12)
   - [ ] simulated time advances by σ_t per round

   Our modelling choices here: the "ready" timing, the restart on mobility loss, and training lazily at upload time (it gives the same result, and is cheaper).

Try a tiny run and read the log line by line: `python run.py --algo esafl --set ROUNDS=30 --set EVAL_EVERY=1`. Watch `uploads` and `sigma` settle toward `N_EXPECTED`.

---

## Stop 7: experiments and plots (15 min)

**Paper:** §VI-B, Figs. 4–9.

- `run.py`: one run → `results/<dataset>_<algo>[_tag].json`, which includes the full config.
- `experiments.py`: Fig. 4 (`delays`), Figs. 5–8 (`compare`), Fig. 9 (`lambda`).
- `plot.py`: the "training loss" curve is F(w) from Eq. (2), the global model's loss on all CVs' data. Final accuracy is averaged over the last 5 evaluations. The "+x% over FedCS" figure is a **relative** improvement, which is how the paper's +33.23% on CIFAR-10 works out.

Compare `figures/` with the paper's figures and read `RESULTS.md`.

---

## Things worth questioning (open review items)

1. The delay calibration (Stop 1/2) changes the absolute time axis of Figs. 7/8. Only the **relative** ordering of methods over time is comparable to the paper.
2. N_EXPECTED, β and σ_init drive how many layers form. Try `--set N_EXPECTED=10` or `40`.
3. The FedCS deadline τ sets how biased FedCS is. The paper never gives τ.
4. λ: the text and Fig. 9 disagree. Check our sweep against both.
5. MNIST in the paper reaches 0.8 accuracy only after about 150 rounds. With lr 0.005, ours gets there faster. The paper's slower start might come from details it doesn't report, such as the weight init or the data loader.
