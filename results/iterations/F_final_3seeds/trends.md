#### Metrics (F_final_3seeds)

| Run | Final test acc. | Final val. acc. | Final train loss | Rounds to 90% | Time to 90% (s) | Total sim. time (s) | Acc. at ESAFL's end time | Uploads/round |
|---|---|---|---|---|---|---|---|---|
| fedavg | 0.9714 | 0.9679 | 0.0458 | 43 | 395 | 18,489 | 0.9457 | 50 |
| fedcs | 0.9404 | 0.9378 | 0.2202 | 87 | 161 | 3,720 | 0.9401 | 11 |
| esafl_lam0.75 | 0.9633 | 0.9599 | 0.0982 | 80 | 158 | 3,449 | 0.9628 | 42 |
| esafl_lam1.0 | 0.9631 | 0.9595 | 0.1004 | 83 | 163 | 3,449 | 0.9625 | 42 |
| esafl_lam1.35 | 0.9625 | 0.9586 | 0.1057 | 93 | 181 | 3,449 | 0.9621 | 42 |

ESAFL λ=1.35 staleness: max age 20 rounds; one model held >50% of the weight in 0.0% of rounds; final σ = 1.78 s.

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
