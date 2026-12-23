# Reject cause report

2000 batches, overall reject rate 3.36%.

| Rank | Factor | Verdict | In top 3 | Worst vs best (95% interval) |
|---|---|---|---|---|
| 1 | temperature | Likely cause | 100% | 2.16x (2.05-2.28) |
| 2 | lot | Likely cause | 100% | 1.92x (1.84-2.02) |
| 3 | pressure | Likely cause | 95% | 1.41x (1.32-1.5) |
| 4 | speed | Weak evidence | 5% | 1.24x (1.18-1.3) |
| 5 | operator | Weak evidence | 0% | 1.02x (1.01-1.06) |

![importance](importance.png)
![rates](reject_rates.png)

## How to read this
- Worst vs best is the model's reject-rate ratio between the worst and best setting, holding other factors as recorded. It is always at least 1, even for noise.
- These are associations, not proof.

## Experiment to confirm
1. Run a 2x2x2 trial: temperature (normal/high), lot (suspect/good), pressure (normal/low), with speed held high.
2. Randomise the run order and use the same operator.
3. Repeat each of the 8 combinations at least 3 times (24 batches).
4. A cause is confirmed if rejects rise and fall when you switch it on and off.
