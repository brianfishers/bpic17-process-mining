# BPIC 2017 — Applied Process-Mining Mini-Pipeline

Reproducible analysis of the public BPI Challenge 2017 loan-application event log:
lifecycle validation, paired activity-instance durations, customer-wait measures,
and a frozen chronological discovery/holdout split.

## Reproduce

```bash
pip install pandas numpy matplotlib   # Python 3.x
python bpic17_pipeline.py             # ~2 min on CPU
python sensitivity_ranks.py           # ordering-rule robustness check
```

Data source (CC0): https://data.4tu.nl/articles/dataset/BPI_Challenge_2017/12696884

## Files

| File | Content |
|---|---|
| `bpic17_pipeline.py` | single-script generator for all outputs |
| `sensitivity_ranks.py` | re-runs pairing under 3 lifecycle-rank orders to test tie-ordering sensitivity |
| `output/01_audit_log.txt` | validation counts (1,202,267 events / 31,509 applications / 42,995 offers) |
| `output/02_activity_durations.csv` | median/mean active minutes per work item |
| `output/03_offer_wait.csv` | per-offer customer response waits |
| `output/04_split_drift.csv` | loan-goal share drift across the split |
| `output/05_split_frozen.json` | frozen boundary timestamp + split sizes |
| `output/06_durations_chart.png` | median handling-time exhibit |

Notes: summed active time is reported as an upper bound where parallel work items overlap;
boundary-crossing cases are excluded from outcome-linked metrics by preregistered rule.
