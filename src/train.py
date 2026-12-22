"""Train three models, compare them, and save the best one (Random Forest).
"""
import json

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from preprocess import PROJECT_ROOT, load_data, prepare_features, select_features

RANDOM_STATE = 42
THRESHOLD = 0.5  # a score of 0.5 or higher means "recommend"
MODELS_DIR = PROJECT_ROOT / "models"


def evaluate(y_true, predictions):
    """Return the metrics used in the report."""
    actual = y_true >= THRESHOLD
    recommended = predictions >= THRESHOLD
    return {
        "MAE": round(float(mean_absolute_error(y_true, predictions)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, predictions))), 4),
        "R2": round(float(r2_score(y_true, predictions)), 4),
        "Precision": round(float(precision_score(actual, recommended)), 4),
        "Recall": round(float(recall_score(actual, recommended)), 4),
    }


def main():
    x, y = prepare_features(load_data())
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=RANDOM_STATE)
    features = select_features(x_train, y_train)
    x_train, x_test = x_train[features], x_test[features]
    print(f"Training rows: {len(x_train)} | Test rows: {len(x_test)} | Features: {len(features)}")

    linear = make_pipeline(StandardScaler(), LinearRegression()).fit(x_train, y_train)

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    tree_grid = GridSearchCV(
        DecisionTreeRegressor(random_state=RANDOM_STATE),
        param_grid={"max_depth": [None, 4, 6, 8, 10],
                    "min_samples_leaf": [1, 3, 5, 10]},
        cv=cv,
        scoring="neg_root_mean_squared_error",
    ).fit(x_train, y_train)

    grid = GridSearchCV(
        RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
        param_grid={"max_depth": [None, 6, 10],
                    "min_samples_leaf": [1, 3, 5],
                    "max_features": [1.0, "sqrt", 0.5]},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    ).fit(x_train, y_train)

    results = {
        "Linear Regression": evaluate(y_test, linear.predict(x_test)),
        "Decision Tree": evaluate(y_test, tree_grid.best_estimator_.predict(x_test)),
        "Random Forest": evaluate(y_test, grid.best_estimator_.predict(x_test)),
    }
    for name, metrics in results.items():
        print(name, metrics)

    # Save the model together with the settings needed to reproduce it
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(grid.best_estimator_, MODELS_DIR / "random_forest.joblib", compress=3)
    config = {
        "random_state": RANDOM_STATE,
        "test_size": 0.20,
        "threshold": THRESHOLD,
        "best_parameters": grid.best_params_,
        "best_cv_rmse": round(float(-grid.best_score_), 4),
        "decision_tree_best_parameters": tree_grid.best_params_,
        "decision_tree_best_cv_rmse": round(float(-tree_grid.best_score_), 4),
        "selected_features": features,
        "test_results": results,
    }
    (MODELS_DIR / "model_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Saved the model and its settings to:", MODELS_DIR)


if __name__ == "__main__":
    main()
