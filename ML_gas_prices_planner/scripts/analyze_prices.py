"""Explore French gasoline prices and evaluate one-week-ahead forecasts.

Run from the project directory: python scripts/analyze_prices.py
Requires: pandas numpy matplotlib scikit-learn

Forecasts assume the current observation has already been published. The CSV's
dates describe observations; publication delays must be modeled separately
before interpreting this as a real-time simulation.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save charts without requiring a desktop display.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parents[1]


def load_prices(path):
    data = pd.read_csv(path, usecols=["date", "price"], parse_dates=["date"])
    data = data.sort_values("date").set_index("date")
    data["price"] = pd.to_numeric(data["price"], errors="raise")
    if data.empty or data.index.isna().any() or data.index.has_duplicates:
        raise ValueError("The CSV needs valid, unique observation dates.")
    if not np.isfinite(data["price"]).all() or (data["price"] <= 0).any():
        raise ValueError("Prices must be finite and positive.")
    if not data.index.to_series().diff().dropna().eq(pd.Timedelta(days=7)).all():
        raise ValueError("Irregular observation intervals: investigate gaps first.")
    return data


def make_features(prices):
    features = pd.DataFrame(index=prices.index)
    features["price_now"] = prices
    for lag in (1, 2, 4):
        features[f"price_lag_{lag}"] = prices.shift(lag)
    features["change_1_week"] = prices.diff()
    features["mean_4_weeks"] = prices.rolling(4).mean()
    features["volatility_4_weeks"] = prices.diff().rolling(4).std()
    return features


def new_model():
    # Fixed settings for this initial experiment. Scaling is fitted separately
    # within each training window, never on future observations.
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=BASE_DIR / "data" / "processed" / "france_gasoline.csv")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "outputs" / "analysis")
    parser.add_argument("--min-train", type=int, default=26,
                        help="Initial number of labeled training rows (default: 26)")
    args = parser.parse_args()
    if args.min_train < 10:
        parser.error("--min-train must be at least 10")

    data = load_prices(args.input)
    prices = data["price"]
    features = make_features(prices)
    labeled = features.join(prices.shift(-1).rename("target")).dropna()
    if len(labeled) <= args.min_train:
        raise ValueError("Insufficient data after feature creation for this training window.")

    # Expanding-window evaluation. At origin t, only labels observed by t
    # are used to predict t+1. Refit the entire pipeline at each origin.
    forecasts = []
    columns = features.columns.tolist()
    for i in range(args.min_train, len(labeled)):
        train = labeled.iloc[:i]
        current = labeled.iloc[[i]]
        origin = current.index[0]
        assert train.index[-1] + pd.Timedelta(days=7) <= origin
        model = new_model()
        model.fit(train[columns], train["target"])
        forecasts.append({
            "forecast_origin": origin,
            "target_date": origin + pd.Timedelta(days=7),
            "actual": current["target"].iloc[0],
            "persistence": current["price_now"].iloc[0],
            "ridge": model.predict(current[columns])[0],
            "training_rows": len(train),
        })

    results = pd.DataFrame(forecasts)
    metrics = []
    for name in ("persistence", "ridge"):
        metrics.append({
            "model": name,
            "mae_eur_per_litre": mean_absolute_error(results["actual"], results[name]),
            "rmse_eur_per_litre": np.sqrt(
                mean_squared_error(results["actual"], results[name])
            ),
            "test_forecasts": len(results),
        })
    metrics = pd.DataFrame(metrics)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "walk_forward_predictions.csv", index=False,
                   date_format="%Y-%m-%d")
    metrics.to_csv(args.output_dir / "model_metrics.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(prices.index, prices, color="navy")
    axes[0].set(title="France Eurosuper 95, including taxes", ylabel="EUR/litre")
    axes[1].plot(prices.index, prices.diff() * 100, color="teal")
    axes[1].axhline(0, color="gray", linewidth=0.8)
    axes[1].set(ylabel="Weekly change (cents/litre)", xlabel="Observation date")
    fig.tight_layout()
    fig.savefig(args.output_dir / "price_exploration.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    for name in ("actual", "persistence", "ridge"):
        ax.plot(results["target_date"], results[name], label=name)
    ax.set(title="One-week-ahead walk-forward evaluation",
           xlabel="Target observation date", ylabel="EUR/litre")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "forecast_comparison.png", dpi=150)
    plt.close(fig)

    # Refit on all known labels to predict the next observation.
    model = new_model()
    model.fit(labeled[columns], labeled["target"])
    latest = features.iloc[[-1]]
    forecast = {
        "latest_observation_date": prices.index[-1].date().isoformat(),
        "target_date": (prices.index[-1] + pd.Timedelta(days=7)).date().isoformat(),
        "latest_price_eur_per_litre": float(prices.iloc[-1]),
        "ridge_forecast_eur_per_litre": float(model.predict(latest)[0]),
        "note": "Exploratory point estimate; publication delays not modeled; no prediction interval.",
    }
    (args.output_dir / "next_forecast.json").write_text(
        json.dumps(forecast, indent=2), encoding="utf-8"
    )

    print(f"Observations: {len(data)} | {prices.index.min().date()} to {prices.index.max().date()}")
    print(f"Usable labeled rows: {len(labeled)} | Initial training rows: {args.min_train}")
    print(f"Walk-forward forecasts: {len(results)}")
    print("\nErrors (smaller is better):")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    baseline_mae, ridge_mae = metrics["mae_eur_per_litre"]
    if baseline_mae > 0:
        print(f"Ridge MAE improvement over persistence: {100 * (1 - ridge_mae / baseline_mae):.1f}%")
    print(f"\nNext observation forecast ({forecast['target_date']}): "
          f"{forecast['ridge_forecast_eur_per_litre']:.3f} EUR/litre")
    print(f"Outputs: {args.output_dir.resolve()}")
    print("One year is too short to establish annual seasonality or reliable generalization.")


if __name__ == "__main__":
    main()
