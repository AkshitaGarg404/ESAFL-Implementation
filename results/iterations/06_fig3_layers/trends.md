#### Metrics (06_fig3_layers)

| Run | Final test acc. | Final val. acc. | Final train loss | Rounds to 90% | Time to 90% (s) | Total sim. time (s) | Acc. at ESAFL's end time | Uploads/round |
|---|---|---|---|---|---|---|---|---|
| fedavg | 0.9709 | 0.9684 | 0.0457 | 40 | 413 | 20,675 | 0.9545 | 50 |
| fedcs | 0.9602 | 0.9562 | 0.0912 | 50 | 145 | 5,800 | 0.9603 | 24 |
| esafl_lam0.75 | 0.9660 | 0.9630 | 0.0770 | 60 | 194 | 5,807 | 0.9660 | 35 |
| esafl_lam1.0 | 0.9655 | 0.9631 | 0.0781 | 60 | 194 | 5,807 | 0.9663 | 35 |
| esafl_lam1.35 | 0.9651 | 0.9618 | 0.0816 | 60 | 194 | 5,807 | 0.9656 | 35 |

ESAFL λ=1.35 staleness: max age 6 rounds; one model held >50% of the weight in 0.0% of rounds; final σ = 2.94 s.

Delays (Fig. 4): peak 2.9 s, median 3.0 s, 95th pct 8.7 s, max 10.6 s.

#### Trends

| Trend | Paper claim | Result |
|---|---|---|
| T1 | Fig. 5: ESAFL (lambda=1.35) final accuracy >= FedAvg - 1 point | ✅ PASS |
| T2 | Fig. 5: ESAFL beats FedCS, and FedCS is the worst of the three | ✅ PASS |
| T3 | Fig. 7: at ESAFL's final time, ESAFL accuracy > FedAvg accuracy, and ESAFL reaches 90% sooner | ✅ PASS |
| T4 | Fig. 9: lambda=1.35 beats both lambda=1.0 and lambda=0.75 | ❌ FAIL |
| T5 | Fig. 4: delay PDF peaks at 1-3 s and 95% of delays are <= 10 s | ✅ PASS |

**4/5 trends replicated.**
