from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

EXPERIMENT_NAME = "chicago-taxi-demand"
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "features" / "training_features.parquet"

MODEL_DIR = PROJECT_ROOT / "artifacts"
MODEL_FILE = MODEL_DIR / "taxi_demand_model.joblib"


TARGET = "trip_count"

CATEGORICAL_FEATURES = [
    "pickup_community_area",
]

NUMERIC_FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "day_of_month",
    "is_weekend",
    "lag_1h",
    "lag_24h",
    "lag_168h",
    "rolling_mean_3h",
    "rolling_mean_6h",
    "rolling_mean_24h",
    "rolling_mean_168h",
]


FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

MODEL_PARAMS = {
    "learning_rate": 0.05,
    "max_iter": 300,
    "max_leaf_nodes": 31,
    "random_state": 42,
}


def load_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Training dataset missing: {DATA_FILE}")

    df = pd.read_parquet(DATA_FILE)

    df["hour_timestamp"] = pd.to_datetime(df["hour_timestamp"])

    return df.sort_values(
        [
            "hour_timestamp",
            "pickup_community_area",
        ]
    ).reset_index(drop=True)


def time_split(
    df: pd.DataFrame,
    test_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    timestamps = sorted(df["hour_timestamp"].unique())

    split_index = int(len(timestamps) * (1 - test_fraction))

    cutoff = timestamps[split_index]

    train = df[df["hour_timestamp"] < cutoff].copy()

    test = df[df["hour_timestamp"] >= cutoff].copy()

    return train, test


def build_model() -> Pipeline:
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "area",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES,
            ),
        ]
    )

    regressor = HistGradientBoostingRegressor(**MODEL_PARAMS)
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("remove_constant_features", VarianceThreshold(threshold=0.0)),
            ("model", regressor),
        ]
    )


def evaluate(
    y_true: pd.Series,
    y_pred,
) -> dict[str, float]:
    return {
        "mae": mean_absolute_error(
            y_true,
            y_pred,
        ),
        "rmse": mean_squared_error(
            y_true,
            y_pred,
        )
        ** 0.5,
    }


def main() -> None:
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data()

    train, test = time_split(df)

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    print(f"Training rows: {len(train):,}")
    print(f"Testing rows:  {len(test):,}")

    print(
        "\nTraining period:",
        train["hour_timestamp"].min(),
        "→",
        train["hour_timestamp"].max(),
    )

    print(
        "Testing period:",
        test["hour_timestamp"].min(),
        "→",
        test["hour_timestamp"].max(),
    )

    # Historical baseline
    baseline_test = test.dropna(
        subset=[
            TARGET,
            "lag_24h",
        ]
    ).copy()

    baseline_predictions = baseline_test["lag_24h"]

    baseline_metrics = evaluate(
        baseline_test[TARGET],
        baseline_predictions,
    )

    print("\n24-hour baseline")
    print("=" * 40)
    print(f"MAE:  {baseline_metrics['mae']:.3f}")
    print(f"RMSE: {baseline_metrics['rmse']:.3f}")

    # ML model tracking
    with mlflow.start_run(run_name="hist-gradient-boosting"):
        mlflow.log_params(MODEL_PARAMS)
        mlflow.log_param(
            "training_rows",
            len(train),
        )
        mlflow.log_param(
            "testing_rows",
            len(test),
        )
        mlflow.log_param(
            "feature_count",
            len(FEATURES),
        )
        mlflow.log_param(
            "train_start",
            str(train["hour_timestamp"].min()),
        )
        mlflow.log_param(
            "train_end",
            str(train["hour_timestamp"].max()),
        )
        mlflow.log_param(
            "test_start",
            str(test["hour_timestamp"].min()),
        )
        mlflow.log_param(
            "test_end",
            str(test["hour_timestamp"].max()),
        )

        model = build_model()

        print("\nTraining ML model...")

        model.fit(
            X_train,
            y_train,
        )

        predictions = model.predict(X_test)

        # Taxi demand cannot be negative.
        predictions = predictions.clip(min=0)

        model_metrics = evaluate(
            y_test,
            predictions,
        )

        mlflow.log_metric(
            "baseline_mae",
            baseline_metrics["mae"],
        )
        mlflow.log_metric(
            "baseline_rmse",
            baseline_metrics["rmse"],
        )
        mlflow.log_metric(
            "model_mae",
            model_metrics["mae"],
        )
        mlflow.log_metric(
            "model_rmse",
            model_metrics["rmse"],
        )

        improvement = (
            (baseline_metrics["mae"] - model_metrics["mae"])
            / baseline_metrics["mae"]
            * 100
        )

        mlflow.log_metric(
            "mae_improvement_percent",
            improvement,
        )

        mlflow.set_tag(
            "model_type",
            "HistGradientBoostingRegressor",
        )
        mlflow.set_tag(
            "project",
            "Chicago Taxi Demand Forecasting",
        )

        mlflow.sklearn.log_model(
            sk_model=model,
            name="taxi-demand-model",
        )

        print("\nHistGradientBoosting")
        print("=" * 40)
        print(f"MAE:  {model_metrics['mae']:.3f}")
        print(f"RMSE: {model_metrics['rmse']:.3f}")
        print(f"\nMAE improvement over baseline: {improvement:.2f}%")

        MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        joblib.dump(
            model,
            MODEL_FILE,
        )

        print(f"\nModel saved to: {MODEL_FILE}")


if __name__ == "__main__":
    main()
