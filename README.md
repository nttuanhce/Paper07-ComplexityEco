# Model complexity and the economic value of deep learning price forecasts

Replication code for:

> Nguyen, T. T., & Hoa, C. N. D. *Model complexity and the economic value of deep learning price forecasts: Evidence from commodity procurement and equity trading.* Manuscript submitted to the *Journal of Forecasting*.

## Contents

| File | Purpose |
|---|---|
| `Model_Complexity_Eco01.ipynb` | Deep learning forecasts (1D-CNN, LSTM, hybrid CNN-LSTM) and the random walk for one asset: data download, expanding-window folds, fold-specific grid search, training over three seeds, accuracy metrics, Diebold-Mariano tests with Holm adjustment, computational cost |
| `requirements.txt` | Package versions used for the results in the paper |

## Data

Daily prices from Yahoo Finance through `yfinance` (retrieved on 20-21 October 2026), from the first available session in 2000 to 29 June 2026, adjusted for dividends and stock splits. The raw price files are not redistributed; the notebook downloads them on the first run and saves them in `{ASSET}/1-RawData/`.

| Asset | Ticker | Target |
|---|---|---|
| WTI crude oil futures | CL=F | price difference (negative prices in April 2020) |
| Gold futures | GC=F | log-return |
| Microsoft | MSFT | log-return |
| Nvidia | NVDA | log-return |

## How to run

1. Open `Model_Complexity_Eco01.ipynb` in Google Colab or Jupyter.
2. In Section 1, set `ASSET_NAME` to `CrudeOil`, `Gold`, `Microsoft` or `NVIDIA`, then run all cells.
3. Repeat for the other assets. Batch alternative with papermill (the configuration cell is tagged `parameters`):

```bash
for a in CrudeOil Gold Microsoft NVIDIA; do
  papermill Model_Complexity_Eco01.ipynb runs/run_$a.ipynb -p ASSET_NAME $a
done
```

In Colab, results are written to Google Drive (`BASE_DIR` in Section 1); elsewhere to `./outputs`. Main output per asset: `{ASSET}/W05/{ASSET}_predictions_W05.csv` (columns `Date, Seed, Fold, y_true, Naive, Hybrid, 1D-CNN, LSTM`), which feeds the ARIMA benchmark and the economic evaluation.

## Experimental settings

Window L = 5 days, horizon H = 1 day; five expanding-window folds (`TimeSeriesSplit`), the last 250 days of each training set used for validation and early stopping (patience 15); fold-specific grid search (16 configurations for the 1D-CNN, 8 for the LSTM, 32 for the hybrid model); seeds 42, 43, 44 with deterministic TensorFlow operations.

## Licence and citation

Please cite the paper when using this code.
