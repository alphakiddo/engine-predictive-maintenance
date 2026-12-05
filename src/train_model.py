"""Model building with experiment tracking.

Loads the train and test files produced by prepare_data.py, tunes six
tree-based models with cross-validation, logs every run with MLflow,
evaluates on the unseen test set and saves the best model.
"""
import json
import os
import time

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              GradientBoostingClassifier, RandomForestClassifier)
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

DATA_DIR = "prepared_data"
MODEL_DIR = "models"
MODEL_PATH = f"{MODEL_DIR}/best_model.pkl"
METRICS_PATH = f"{MODEL_DIR}/metrics.json"
TARGET = "Engine Condition"
RANDOM_STATE = 42
EXPERIMENT_NAME = "engine-predictive-maintenance"


def load_data():
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")
    print(f"Loaded train {train.shape} and test {test.shape}")
    return (train.drop(columns=TARGET), train[TARGET],
            test.drop(columns=TARGET), test[TARGET])


def get_model_space():
    """Models and the parameter grids that are searched."""
    return {
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {"max_depth": [3, 5, 7, 10, None],
             "min_samples_leaf": [1, 5, 10, 20],
             "criterion": ["gini", "entropy"]},
        ),
        "Bagging": (
            BaggingClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {"n_estimators": [50, 100],
             "max_samples": [0.5, 0.8, 1.0],
             "max_features": [0.5, 0.8, 1.0]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {"n_estimators": [100, 200],
             "max_depth": [8, 12, None],
             "min_samples_leaf": [1, 5, 10],
             "class_weight": [None, "balanced"]},
        ),
        "AdaBoost": (
            AdaBoostClassifier(random_state=RANDOM_STATE),
            {"n_estimators": [50, 100, 200],
             "learning_rate": [0.05, 0.1, 0.5, 1.0]},
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {"n_estimators": [100, 200],
             "learning_rate": [0.05, 0.1],
             "max_depth": [2, 3, 4],
             "subsample": [0.8, 1.0]},
        ),
        "XGBoost": (
            XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1),
            {"n_estimators": [100, 200],
             "learning_rate": [0.05, 0.1],
             "max_depth": [3, 5, 7],
             "subsample": [0.8, 1.0],
             "colsample_bytree": [0.8, 1.0]},
        ),
    }


def tune_and_log(name, estimator, grid, X_train, y_train, X_test, y_test, cv):
    """Tune one model, evaluate it on the test set and log everything to MLflow."""
    start = time.time()
    search = GridSearchCV(estimator, grid, scoring="roc_auc", cv=cv,
                          n_jobs=-1, refit=True)
    search.fit(X_train, y_train)

    best = search.best_estimator_
    pred = best.predict(X_test)
    proba = best.predict_proba(X_test)[:, 1]
    metrics = {
        "test_accuracy": accuracy_score(y_test, pred),
        "test_precision": precision_score(y_test, pred),
        "test_recall": recall_score(y_test, pred),
        "test_f1": f1_score(y_test, pred),
        "test_roc_auc": roc_auc_score(y_test, proba),
    }

    with mlflow.start_run(run_name=name):
        mlflow.log_param("model_name", name)
        mlflow.log_param("tuning_metric", "ROC-AUC")
        mlflow.log_param("cv_folds", cv.get_n_splits())
        mlflow.log_param("combinations_searched", len(search.cv_results_["params"]))
        mlflow.log_params(search.best_params_)
        mlflow.log_dict(grid, "search_grid.json")
        mlflow.log_metric("cv_best_roc_auc", search.best_score_)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(best, name="model",
                                 signature=infer_signature(X_test, pred),
                                 serialization_format="cloudpickle")

    print(f"{name}: CV ROC-AUC {search.best_score_:.2f} | "
          f"test recall {metrics['test_recall']:.2f} | "
          f"test ROC-AUC {metrics['test_roc_auc']:.2f} | "
          f"{time.time() - start:.0f} s | {search.best_params_}")
    return best, search.best_score_, search.best_params_, metrics


def main():
    X_train, y_train, X_test, y_test = load_data()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    results = {}
    for name, (estimator, grid) in get_model_space().items():
        results[name] = tune_and_log(name, estimator, grid, X_train, y_train,
                                     X_test, y_test, cv)

    # Select the best model by cross-validation ROC-AUC (training data only)
    best_name = max(results, key=lambda n: results[n][1])
    best_model, cv_score, best_params, metrics = results[best_name]

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    summary = {
        "best_model": best_name,
        "cv_roc_auc": round(cv_score, 4),
        "best_params": best_params,
        "test_metrics": {k: round(v, 4) for k, v in metrics.items()},
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest model: {best_name} (CV ROC-AUC {cv_score:.2f})")
    print(f"Saved model to {MODEL_PATH} and metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
