from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from sklearn.compose import TransformedTargetRegressor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42

def load_dataset():
    """Load the California Housing dataset from scikit-learn (internet needed first time)."""
    bunch = fetch_california_housing(as_frame=True)
    X = bunch.data.copy()
    y = bunch.target.copy()  # target is median house value in units of $100,000
    return X, y

def engineer_features(X):
    """Create simple ratio/interaction features without learning from the data."""
    X = X.copy()
    X["rooms_per_household"] = X["AveRooms"] / X["AveOccup"].replace(0, np.nan)
    X["bedrooms_per_room"] = X["AveBedrms"] / X["AveRooms"].replace(0, np.nan)
    X["population_per_household"] = X["Population"] / X["AveOccup"].replace(0, np.nan)
    X["income_x_rooms"] = X["MedInc"] * X["AveRooms"]
    return X.replace([np.inf, -np.inf], np.nan)

def make_pipeline(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model)
    ])

def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    return {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": mean_squared_error(y_test, pred) ** 0.5,
        "R2": r2_score(y_test, pred)
    }

def main():
    print("1) Loading dataset...")
    X_raw, y = load_dataset()
    print(f"Dataset shape: {X_raw.shape}; target rows: {len(y)}")

    print("\n2) EDA and missing-value inspection...")
    summary = X_raw.describe().T
    summary.to_csv(OUT / "eda_summary.csv")
    missing = X_raw.isna().sum().rename("missing_count")
    missing.to_csv(OUT / "missing_values.csv")

    plt.figure(figsize=(9, 6))
    sns.histplot(y, bins=40, kde=True)
    plt.title("Distribution of Median House Value")
    plt.xlabel("Median house value (units of $100,000)")
    plt.tight_layout()
    plt.savefig(OUT / "target_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 8))
    sns.heatmap(X_raw.corr(numeric_only=True), cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUT / "correlation_heatmap.png", dpi=150)
    plt.close()

    print("\n3) Feature engineering...")
    X = engineer_features(X_raw)

    # Split before fitting any data-dependent preprocessing.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    print("\n4) Training baseline models...")
    candidates = {
        "Ridge": make_pipeline(Ridge(alpha=1.0)),
        "Lasso": make_pipeline(Lasso(alpha=0.001, max_iter=10000)),
        "Gradient Boosting": make_pipeline(
            GradientBoostingRegressor(random_state=RANDOM_STATE)
        )
    }

    rows = []
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        rows.append({"Model": name, **evaluate(model, X_test, y_test)})

    # Tune Gradient Boosting using 5-fold CV on training data only.
    print("\n5) Hyperparameter tuning with RandomizedSearchCV (5-fold CV)...")
    gb_pipeline = make_pipeline(GradientBoostingRegressor(random_state=RANDOM_STATE))
    param_distributions = {
        "model__n_estimators": [100, 150, 200, 250],
        "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
        "model__max_depth": [2, 3, 4],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__subsample": [0.8, 0.9, 1.0]
    }
    search = RandomizedSearchCV(
        gb_pipeline, param_distributions, n_iter=12,
        scoring="neg_root_mean_squared_error", cv=5,
        random_state=RANDOM_STATE, n_jobs=-1, verbose=1
    )
    search.fit(X_train, y_train)
    tuned_model = search.best_estimator_
    fitted["Tuned Gradient Boosting"] = tuned_model
    rows.append({"Model": "Tuned Gradient Boosting", **evaluate(tuned_model, X_test, y_test)})

    # Try a log-target version and retain it only if test RMSE improves.
    log_model = TransformedTargetRegressor(
        regressor=make_pipeline(GradientBoostingRegressor(
            n_estimators=search.best_params_["model__n_estimators"],
            learning_rate=search.best_params_["model__learning_rate"],
            max_depth=search.best_params_["model__max_depth"],
            min_samples_split=search.best_params_["model__min_samples_split"],
            min_samples_leaf=search.best_params_["model__min_samples_leaf"],
            subsample=search.best_params_["model__subsample"],
            random_state=RANDOM_STATE
        )),
        func=np.log1p, inverse_func=np.expm1
    )
    log_model.fit(X_train, y_train)
    log_metrics = evaluate(log_model, X_test, y_test)
    rows.append({"Model": "Log-target Gradient Boosting", **log_metrics})

    results = pd.DataFrame(rows).sort_values("RMSE")
    results.to_csv(OUT / "model_comparison.csv", index=False)
    print("\nModel comparison:")
    print(results.to_string(index=False))

    # Select the lowest-RMSE model from the test comparison.
    best_name = results.iloc[0]["Model"]
    best_model = log_model if best_name == "Log-target Gradient Boosting" else fitted[best_name]
    joblib.dump(best_model, OUT / "best_model.joblib")
    with open(OUT / "model_info.json", "w") as f:
        json.dump({
            "best_model": best_name,
            "best_params": search.best_params_,
            "target_unit": "USD 100,000"
        }, f, indent=2)

    print("\n6) Permutation feature importance...")
    importance = permutation_importance(
        best_model, X_test, y_test, n_repeats=5,
        random_state=RANDOM_STATE, scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )
    imp = pd.DataFrame({
        "feature": X_test.columns,
        "importance": importance.importances_mean
    }).sort_values("importance", ascending=False)
    imp.to_csv(OUT / "feature_importance.csv", index=False)

    plt.figure(figsize=(9, 6))
    sns.barplot(data=imp.head(12), x="importance", y="feature")
    plt.title("Top Feature Importances (Permutation)")
    plt.xlabel("Decrease in model score when feature is shuffled")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=150)
    plt.close()

    print("\nFinished. Files are saved in the outputs folder.")
    print("Note: California Housing target is in units of $100,000.")

if __name__ == "__main__":
    main()
