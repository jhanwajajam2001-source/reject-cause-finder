# Reject Cause Finder
Ranks which process settings most likely drive rejects, with uncertainty.

## Run
    pip install -r requirements.txt
    python make_data.py
    python analyze.py data/batches.csv

Outputs are in `reports/` (report.md, ranking.csv, charts).

## Method
Random forest on reject rate (weighted by units); drop-one-factor importance over
20 train/test splits; bootstrap intervals on adjusted effects.

## Planted causes (synthetic data)
Temperature above 208; lot L3; pressure below 46 with speed above 105.
Trap: operator Ravi mostly receives lot L3 but has no effect of his own.

## Limits
Synthetic data only. The experiment plan is written for this dataset. Correlated
factors can share credit. Confirm any finding with a controlled trial.
