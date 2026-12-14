"""Compare ML models using 1W WFV (walk-forward validation).

Run from the project directory: python scripts/compare_models.py
Reuse data loading and FE (feature engineering) from analyze_prices.py.
Exploratory comparison: these dates were already used to evaluate Ridge.
Publication lags are not modeled.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from analyze_prices import load_prices, make_features, new_model


BASE_DIR = Path(__file__).resolve().parents[1]
LABELS = {
    "persistence": "PERS",
    "ridge": "Ridge",
    "random_forest": "RF",
    "gradient_boosting": "GBR",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=BASE_DIR / "data" / "processed" / "france_gasoline.csv")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "outputs" / "model_comparison")
    parser.add_argument("--min-train", type=int, default=26,
                        help="Initial training rows for WFV (default: 26)")
    args = parser.parse_args()
    if args.min_train < 10:
        parser.error("--min-train must be at least 10")

    prices = load_prices(args.input)["price"]
    features = make_features(prices)
    dataset = features.join(prices.shift(-1).rename("target")).dropna()
    columns = features.columns.tolist()
    if len(dataset) <= args.min_train:
        raise ValueError("Insufficient data for the requested training window.")

    # Fixed HPs (hyperparameters); no tuning on evaluation errors.
    models = {
        "ridge": new_model(),
        "random_forest": RandomForestRegressor(
            n_estimators=100, max_depth=3, min_samples_leaf=4,
            random_state=42, n_jobs=1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=2,
            min_samples_leaf=4, random_state=42,
        ),
    }

    predictions = []
    for i in range(args.min_train, len(dataset)):
        train = dataset.iloc[:i]
        current = dataset.iloc[[i]]
        origin = current.index[0]
        # The latest training target is observed by this forecast origin.
        assert train.index[-1] + pd.Timedelta(days=7) <= origin
        row = {
            "forecast_origin": origin,
            "target_date": origin + pd.Timedelta(days=7),
            "actual": float(current["target"].iloc[0]),
            "persistence": float(current["price_now"].iloc[0]),
            "training_rows": len(train),
        }
        for name, template in models.items():
            model = clone(template)
            model.fit(train[columns], train["target"])
            row[name] = float(model.predict(current[columns])[0])
        predictions.append(row)

    results = pd.DataFrame(predictions)
    names = ["persistence", *models]
    baseline_mae = mean_absolute_error(results["actual"], results["persistence"])
    metrics = []
    for name in names:
        mae = mean_absolute_error(results["actual"], results[name])
        metrics.append({
            "model": name,
            "mae_cents_per_litre": mae * 100,
            "rmse_cents_per_litre": np.sqrt(
                mean_squared_error(results["actual"], results[name])
            ) * 100,
            "mae_improvement_percent": (
                (1 - mae / baseline_mae) * 100 if baseline_mae > 0 else np.nan
            ),
            "forecast_count": len(results),
        })
    metrics = pd.DataFrame(metrics).sort_values("mae_cents_per_litre")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "predictions.csv", index=False,
                   date_format="%Y-%m-%d")
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(11, 9))
    axes[0].plot(results["target_date"], results["actual"], color="black",
                 linewidth=2, label="Actual")
    for name in names:
        axes[0].plot(results["target_date"], results[name], label=LABELS[name], alpha=0.8)
    axes[0].set(title="1W WFV: ML vs PERS",
                xlabel="Target date", ylabel="EUR/L")
    axes[0].legend()
    axes[1].barh(metrics["model"].map(LABELS), metrics["mae_cents_per_litre"], color="teal")
    axes[1].invert_yaxis()
    axes[1].set(title="MAE: lower is better",
                xlabel="Euro cents/L")
    fig.text(0.5, 0.01,
             "1W = one week | WFV = walk-forward validation | PERS = persistence | "
             "RF = random forest | GBR = gradient boosting regressor",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(args.output_dir / "comparison.png", dpi=150)
    plt.close(fig)

    print(f"Data: {len(prices)} weeks | WFV: {len(results)} forecasts | Horizon: 1W")
    print(f"Initial training rows: {args.min_train}; expand by one row/week.")
    print("PERS = persistence | RF = random forest | GBR = gradient boosting regressor")
    print("MAE = mean absolute error | RMSE = root mean squared error")
    display = metrics.rename(columns={
        "mae_cents_per_litre": "MAE_cents/L",
        "rmse_cents_per_litre": "RMSE_cents/L",
        "mae_improvement_percent": "MAE_gain_%",
        "forecast_count": "N",
    }).copy()
    display["model"] = display["model"].map(LABELS)
    print(display.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nPositive MAE gain = better than PERS; negative = worse.")
    print("Exploratory WFV: these dates are no longer an independent final test set.")
    print("One year of data is insufficient to establish robust generalization.")
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
