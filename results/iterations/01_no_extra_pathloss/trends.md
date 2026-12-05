#### Metrics (01_no_extra_pathloss)

| Run | Final test acc. | Final val. acc. | Final train loss | Rounds to 90% | Time to 90% (s) | Total sim. time (s) | Acc. at ESAFL's end time | Uploads/round |
|---|---|---|---|---|---|---|---|---|
| fedavg | 0.9707 | 0.9669 | 0.0460 | 40 | 207 | 10,339 | 0.9430 | 46 |
| fedcs | 0.9701 | 0.9669 | 0.0511 | 40 | 160 | 8,000 | 0.9485 | 42 |
| esafl_lam0.75 | 0.9615 | 0.9591 | 0.0974 | 60 | 90 | 1,982 | 0.9622 | 39 |
| esafl_lam1.0 | 0.9613 | 0.9582 | 0.1025 | 70 | 100 | 1,982 | 0.9618 | 39 |
| esafl_lam1.35 | 0.9535 | 0.9484 | 0.1356 | 150 | 180 | 1,982 | 0.9544 | 39 |

Delays (Fig. 4): peak 1.4 s, median 1.5 s, 95th pct 4.4 s, max 5.3 s.

#### Trends

| Trend | Paper claim | Result |
|---|---|---|
| T1 | Fig. 5: ESAFL (lambda=1.35) final accuracy >= FedAvg - 1 point | ❌ FAIL |
| T2 | Fig. 5: ESAFL beats FedCS, and FedCS is the worst of the three | ❌ FAIL |
| T3 | Fig. 7: at ESAFL's final time, ESAFL accuracy > FedAvg accuracy, and ESAFL reaches 90% sooner | ✅ PASS |
| T4 | Fig. 9: lambda=1.35 beats both lambda=1.0 and lambda=0.75 | ❌ FAIL |
| T5 | Fig. 4: delay PDF peaks at 1-3 s and 95% of delays are <= 10 s | ✅ PASS |

**2/5 trends replicated.**
