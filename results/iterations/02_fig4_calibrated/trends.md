#### Metrics (02_fig4_calibrated)

| Run | Final test acc. | Final val. acc. | Final train loss | Rounds to 90% | Time to 90% (s) | Total sim. time (s) | Acc. at ESAFL's end time | Uploads/round |
|---|---|---|---|---|---|---|---|---|
| fedavg | 0.9709 | 0.9684 | 0.0457 | 40 | 413 | 20,675 | 0.9423 | 50 |
| fedcs | 0.9647 | 0.9626 | 0.0664 | 50 | 200 | 8,000 | 0.9580 | 35 |
| esafl_lam0.75 | 0.9611 | 0.9582 | 0.1003 | 80 | 170 | 3,722 | 0.9612 | 41 |
| esafl_lam1.0 | 0.9609 | 0.9574 | 0.1034 | 80 | 170 | 3,722 | 0.9612 | 41 |
| esafl_lam1.35 | 0.9489 | 0.9458 | 0.1499 | 130 | 262 | 3,722 | 0.9476 | 41 |

Delays (Fig. 4): peak 2.9 s, median 3.0 s, 95th pct 8.7 s, max 10.6 s.

#### Trends

| Trend | Paper claim | Result |
|---|---|---|
| T1 | Fig. 5: ESAFL (lambda=1.35) final accuracy >= FedAvg - 1 point | ❌ FAIL |
| T2 | Fig. 5: ESAFL beats FedCS, and FedCS is the worst of the three | ❌ FAIL |
| T3 | Fig. 7: at ESAFL's final time, ESAFL accuracy > FedAvg accuracy, and ESAFL reaches 90% sooner | ✅ PASS |
| T4 | Fig. 9: lambda=1.35 beats both lambda=1.0 and lambda=0.75 | ❌ FAIL |
| T5 | Fig. 4: delay PDF peaks at 1-3 s and 95% of delays are <= 10 s | ✅ PASS |

**2/5 trends replicated.**
