# Price Predictor Roadmap

Build a forecasting project that starts with historical gasoline prices, tests whether political news improves predictions, and can later support other products.

## 1. Define the prediction task and collect data

Start with one country or region, one fuel grade, one currency, and one unit. Retail gasoline/petrol is the initial example. If the target is natural gas, choose a specific benchmark and include weather, storage, and pipeline data.

Suggested task:

> Predict the average gasoline price one week and four weeks ahead, using only information available when each forecast is issued.

Main research question:

> Does political news improve forecasts beyond historical prices and energy market data?

Collect these inputs:

| Group | Examples |
|---|---|
| Price history | Gasoline price, price changes, previous observations |
| Market context | Crude oil price, inventories, refinery utilization, relevant exchange rates |
| Political news | Sanctions, supply agreements, conflicts, fuel tax changes, export restrictions |

For a US prototype, use the [EIA Open Data API](https://www.eia.gov/opendata/). For other countries, select a suitable national source. [GDELT](https://www.gdeltproject.org/data.html) provides historical event and knowledge graph datasets; verify coverage and access requirements before choosing a news collection method.

Record both the period an observation describes and when it became available. For news, preserve publication and first-seen timestamps. Retain raw data and source metadata so cleaning decisions are reproducible. Treat missing news coverage separately from an absence of events.

**Deliverable:** a documented prediction target, raw source data, and a clean historical price dataset with consistent units and timestamps.

## 2. Explore prices and establish benchmarks

Inspect missing values, duplicates, unusual observations, trends, seasonality, price changes, volatility, and lag relationships. Plot prices and changes separately. Investigate outliers before removing them.

Implement these benchmarks:

- **Persistence:** the future price equals the latest known price.
- **Seasonal naive:** use the corresponding period from the previous year, with an explicit calendar alignment rule.
- **ARIMA:** a statistical forecasting comparison.

Evaluate forecasts using chronological training and testing windows. Report performance separately for each forecast horizon. Use the same forecast dates across models.

Track MAE in the original price unit, RMSE for sensitivity to large errors, and improvement over persistence. Fit transformations only on training data. Account for publication delays and prevent training labels from overlapping the test period.

Use R to explore statistical forecasting, then reproduce the persistence benchmark in Python to confirm matching dates, targets, and results.

**Deliverable:** an exploratory notebook, price and seasonality charts, baseline forecasts, and a comparison of forecast errors.

## 3. Build the first machine learning predictor

Start with a compact feature set:

| Feature group | Examples |
|---|---|
| Price lags | Previous 1, 2, 4, and 8 weeks |
| Recent changes | Changes over 1 and 4 weeks |
| Rolling statistics | Trailing mean and volatility |
| Calendar | Month or seasonal indicators |
| Market variables | Latest available crude price and inventories |

Compare linear regression or Elastic Net with a gradient boosting model such as XGBoost. Predict future price directly first; predicting price changes can be a separate experiment.

Use walk-forward validation and reserve a final period for evaluation after model selection. [Scikit-learn TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) supports ordered splits; adapt the split boundaries for overlapping multiweek targets and data release delays.

**Deliverable:** a reproducible historical-price model evaluated against the benchmarks.

## 4. Add political news

Begin with interpretable features rather than feeding all articles into a neural network.

- Count relevant stories about sanctions, conflict, supply policy, and fuel taxes.
- Measure each topic's share of energy news.
- Extract relevant countries and organizations.
- Measure changes in news volume.
- Deduplicate syndicated articles.
- Aggregate only articles available before each forecast cutoff.

Generic sentiment is not equivalent to expected price impact. A positive-sounding supply agreement may imply downward price pressure. Start with topics and events; treat sentiment as an additional experiment.

Compare these experiments on identical forecast dates:

| Experiment | Inputs | Purpose |
|---|---|---|
| A | Historical prices | Establish the value of price history |
| B | Prices and market variables | Measure added value from market context |
| C | Prices, market variables, and news | Measure added value from political news |

Prediction improvements do not establish that news events caused price changes.

**Deliverable:** an evidence-based assessment of whether news improves forecasts.

## 5. Experiment with deep learning

Try a small LSTM or GRU before larger architectures. Compare it with the strongest simpler model using the same validation procedure.

A later model can combine a numerical sequence encoder with aggregated pretrained news embeddings, followed by a small forecasting network. Training a language model from scratch is unnecessary.

Watch the sample size: ten years of weekly observations provides only about 520 rows before constructing sequences. Use regularization and early stopping, and accept that simpler models may perform better.

Document pretrained text models and their training cutoffs. A model trained on later information can weaken claims about a strictly historical simulation.

**Deliverable:** a controlled deep learning experiment with a clear comparison against ML and statistical models.

## 6. Package the application and expand to other products

Separate data collection, cleaning, feature creation, training, evaluation, and forecasting. Save model versions and forecast issue dates. Display actual prices, forecasts, errors, and prediction intervals; evaluate interval coverage on held-out data.

Use a shared schema:

```text
prices:
product_id, region, date, available_at, price, currency, unit

news:
article_id, published_at, first_seen_at, source, text, topics

forecasts:
product_id, issued_at, target_date, prediction, lower, upper, model_version
```

Give each product its own source configuration, drivers, and validation. Diesel may reuse much of the gasoline pipeline. Wheat needs crop and weather information; electricity needs demand and generation information.

**Deliverable:** a reusable forecasting application with reproducible data updates and performance monitoring.

## Python and R roles

| Purpose | Python | R |
|---|---|---|
| Data preparation | pandas, requests | dplyr, tidyr |
| Exploration | matplotlib, seaborn | ggplot2 |
| Statistical forecasting | statsmodels | tsibble, fable |
| Machine learning | scikit-learn, XGBoost | tidymodels |
| Deep learning and NLP | PyTorch, Transformers | Optional experimentation |
| Application | Streamlit | Shiny alternative |

Use Python for the main pipeline and application, and R for statistical analysis and benchmark comparisons. Share cleaned datasets through Parquet to avoid maintaining two complete pipelines.

## First practical milestone

Complete one historical price dataset, an exploratory notebook, persistence and statistical benchmarks, and a chart comparing forecasts with actual prices. Add ML after this foundation works, then test the incremental value of news.
