# ML Gas Prices Planner

Part of **AI-ML-_Projects**: personal projects related to AI using ML techniques.

A Python ML project to forecast France's weekly Eurosuper 95 retail price, including taxes, in EUR/L. Start with price history, then assess whether political news adds predictive value through NLP.

## Status

- Implemented: official data collection, one-year dataset extraction, EDA, 1W forecasts, and expanding-window WFV.
- Models: PERS baseline, Ridge, RF, and GBR.
- Planned: historical news collection, NLP features, price-only vs price-plus-news experiments, DL, and additional products.
- Political news and DL are **not implemented yet**. The project currently uses Python; R analysis is planned.

## Repo layout

```text
ML_gas_prices_planner/
|-- scripts/
|   |-- data_collection.py
|   |-- analyze_prices.py
|   `-- compare_models.py
|-- docs/
|   `-- roadmap.md
|-- data/
|   |-- raw/          # Downloaded EU workbook; Git-ignored
|   `-- processed/    # CSV and provenance metadata; Git-ignored
|-- outputs/          # Charts, metrics and forecasts; Git-ignored
|-- requirements.txt
|-- requirements-dev.txt
|-- .gitattributes
`-- .gitignore
```

## Setup

Use Python 3.11+. From the `AI-ML-_Projects` repo root, enter the project directory first:

```bash
cd ML_gas_prices_planner
```

Run the commands below from this project directory. Create a new venv here; do not copy an existing venv from another location or OS.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/data_collection.py
.\.venv\Scripts\python.exe scripts/analyze_prices.py
.\.venv\Scripts\python.exe scripts/compare_models.py
```

### Linux / WSL / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/data_collection.py
python scripts/analyze_prices.py
python scripts/compare_models.py
```

For notebooks and future statistical experiments, install `requirements-dev.txt` instead. Version ranges are compatibility constraints, not an exact environment lock.

## Data

Source: [European Commission Weekly Oil Bulletin](https://energy.ec.europa.eu/data-and-analysis/weekly-oil-bulletin_en), historical price workbook, worksheet `Prices with taxes`, series `FR_price_with_tax_euro95`.

The collector converts EUR/1,000 L to EUR/L and selects the latest 12 months ending at the newest source observation. The number of rows can vary with coverage and calendar alignment. The CSV schema is:

```text
date,price
```

Metadata records the source, conversion, extraction window and irregular date intervals. No missing prices are imputed. Source data remains subject to its publisher's reuse terms.

With an existing workbook, run collection offline:

```bash
python scripts/data_collection.py --workbook data/raw/oil_bulletin_history.xlsx
```

To extract a longer history:

```bash
python scripts/data_collection.py --years 3
```

This replaces the default processed CSV; rerun analysis after changing the window. Raw data and generated outputs stay local and are recreated by the scripts.

## EDA and ML

FE uses the current price, 1W/2W/4W lags, 1W changes, a trailing 4W mean and volatility. The target is the next observation's price.

WFV starts with 26 labeled training rows and expands by one row per forecast. Each scaler is fitted only on its training window. All models use identical evaluation dates and fixed HPs. Adjust the initial training window with:

```bash
python scripts/compare_models.py --min-train 30
```

Review:

- `outputs/analysis/price_exploration.png`: prices and weekly changes.
- `outputs/analysis/forecast_comparison.png`: Ridge vs PERS.
- `outputs/analysis/next_forecast.json`: latest Ridge point forecast.
- `outputs/model_comparison/comparison.png`: all models and MAE.
- `outputs/model_comparison/metrics.csv`: MAE, RMSE and improvement vs PERS.
- `outputs/model_comparison/predictions.csv`: individual WFV predictions.

## Interpretation and limitations

Lower MAE/RMSE is better. Positive MAE improvement means lower error than PERS. More complex models can perform worse.

One year provides a small sample and cannot establish annual seasonality or robust generalization. These comparisons reuse evaluation dates and are exploratory; model selection needs a separate untouched test period or future observations.

The CSV stores observation dates, not historical publication timestamps. Evaluation assumes the current price is already available; publication delays must be explicitly modeled before claiming a real-time backtest. The forecast has no calibrated PI. Political-news features will require deduplication, verified historical coverage and availability-based alignment to avoid leakage.

## Acronyms

| Acronym | Meaning |
|---|---|
| ML / DL | Machine learning / deep learning |
| EDA / FE | Exploratory data analysis / feature engineering |
| NLP | Natural language processing |
| WFV / 1W | Walk-forward validation / one week |
| PERS | Persistence: next price equals latest price |
| RF / GBR | Random forest / gradient boosting regressor |
| MAE / RMSE | Mean absolute error / root mean squared error |
| HP / PI | Hyperparameter / prediction interval |

## Git workflow

From the repository root (one level above this project directory), review and publish changes:

```bash
git add ML_gas_prices_planner
git status
git commit -m "Update gasoline ML pipeline"
git push
```

This project shares the parent repo's Git history; do not initialize another repo here. Environments, datasets, local metadata and outputs are excluded by `.gitignore`.

See [the roadmap](docs/roadmap.md) for the planned NLP, DL and multi-product extensions.
