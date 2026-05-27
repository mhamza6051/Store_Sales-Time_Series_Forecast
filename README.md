# Store Sales — Time Series Forecasting

Forecasting daily unit sales for **Corporación Favorita**, a large Ecuadorian grocery retailer,
across **54 stores** and **33 product families**. Built for the Kaggle
[Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
competition.

The task is to predict `sales` for every (date, store, family) combination over a 16-day horizon
(2017-08-16 → 2017-08-31). The evaluation metric is **Root Mean Squared Logarithmic Error
(RMSLE)**, so all models are trained in `log1p` space and predictions are exponentiated and
clipped at zero.

## Approach

A single end-to-end notebook builds the full pipeline, with one operation per cell for
readability.

### Feature engineering

A unified train+test frame is built so features are computed once across the complete timeline,
then split back out. Features include:

- **Calendar** — year, month, day, day-of-week, day-of-year, week-of-year, weekend and payday
  flags, and a days-since-earthquake signal (2016-04-16).
- **Promotions** — `onpromotion`, rolling promotion intensity, and days since / until the nearest
  promotion (the promotion schedule is known for the test window).
- **Holidays** — national, regional, and local holiday flags derived from the events table and
  joined by locale (country / state / city).
- **Oil price** — daily WTI price (forward/back-filled) plus lagged values; Ecuador's economy is
  oil-sensitive.
- **Sales history** — per-series lags and rolling means/standard deviations.
- **Per-series statistics** — long-run mean, median, and standard deviation for each
  store × family series.

Categoricals (`family`, `city`, `state`, store `type`, `store_nbr`, `cluster`) use native
categorical handling rather than one-hot encoding.

### Model

The final model combines two complementary components and blends them per forecast day:

| Component | Features | Strength |
|-----------|----------|----------|
| **Global ensemble** | LightGBM + XGBoost on the full history with horizon-safe (shift ≥ 16) lags | Stable across the whole 16-day window |
| **Direct multi-horizon** | A LightGBM + XGBoost pair per forecast day `h`, using the freshest lags available at that horizon | Sharp on the near-term days |

For each forecast day, predictions from both components are blended in log space with a weight
selected on a held-out window. Near-term days lean on the multi-horizon models (which can see
the most recent sales), while later days rely on the global ensemble.

### Validation

A time-based holdout of the **last 16 days of training data** mirrors the competition's forecast
window. All lag and rolling features are shifted to respect the horizon, so no future information
leaks into the features.

## Results

| Model | Local holdout RMSLE |
|-------|--------------------:|
| Global ensemble | 0.3839 |
| Multi-horizon ensemble | 0.4019 |
| **Combined (per-horizon blend)** | **0.3832** |

## Repository structure

```
.
├── store_sales.ipynb     # Full pipeline: EDA → features → models → submission
├── _build_nb.py          # Generator that produces store_sales.ipynb
├── SPEC.md               # Problem statement and design specification
├── submission.csv        # Final predictions (id, sales)
├── data/                 # Competition CSVs (see below)
└── README.md
```

`data/` contains the competition files: `train.csv`, `test.csv`, `stores.csv`,
`transactions.csv`, `oil.csv`, `holidays_events.csv`, and `sample_submission.csv`.

## Requirements

- Python 3.11
- `numpy`, `pandas`
- `lightgbm`, `xgboost`
- `matplotlib`, `seaborn`

```bash
pip install numpy pandas lightgbm xgboost matplotlib seaborn
```
