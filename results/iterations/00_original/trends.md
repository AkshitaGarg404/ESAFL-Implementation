#### Metrics (00_original)

| Run | Final test acc. | Final val. acc. | Final train loss | Rounds to 90% | Time to 90% (s) | Total sim. time (s) | Acc. at ESAFL's end time | Uploads/round |
|---|---|---|---|---|---|---|---|---|
| fedavg | 0.9696 | 0.9669 | 0.0507 | 50 | 3,747 | 149,189 | 0.9276 | 32 |
| fedcs | 0.9636 | 0.9592 | 0.0771 | 50 | 200 | 8,000 | 0.9635 | 17 |
| esafl_lam0.75 | 0.9640 | 0.9580 | 0.0885 | 80 | 516 | 14,806 | 0.9643 | 26 |
| esafl_lam1.0 | 0.9616 | 0.9570 | 0.1010 | 100 | 665 | 14,806 | 0.9616 | 26 |
| esafl_lam1.35 | 0.9253 | 0.9162 | 0.2267 | 260 | 1,866 | 14,806 | 0.9301 | 26 |

Delays (Fig. 4): peak 3.2 s, median 6.9 s, 95th pct 47.3 s, max 101.3 s.

#### Trends

| Trend | Paper claim | Result |
|---|---|---|
| T1 | Fig. 5: ESAFL (lambda=1.35) final accuracy >= FedAvg - 1 point | ❌ FAIL |
| T2 | Fig. 5: ESAFL beats FedCS, and FedCS is the worst of the three | ❌ FAIL |
| T3 | Fig. 7: at ESAFL's final time, ESAFL accuracy > FedAvg accuracy, and ESAFL reaches 90% sooner | ✅ PASS |
| T4 | Fig. 9: lambda=1.35 beats both lambda=1.0 and lambda=0.75 | ❌ FAIL |
| T5 | Fig. 4: delay PDF peaks at 1-3 s and 95% of delays are <= 10 s | ❌ FAIL |

**1/5 trends replicated.**
