import os
import json
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from utils import evaluate_classifier, save_confusion_matrix


def load_titanic_preprocessed(preprocessed_csv_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(preprocessed_csv_path)

    if "Survived" not in df.columns:
        raise ValueError(
            f"Expected target column 'Survived' not found. Columns: {list(df.columns)}"
        )

    X = df.drop(columns=["Survived"])
    y = df["Survived"]

    return X, y


def make_models_and_grids() -> Dict[str, Tuple[Any, Dict[str, Any]]]:
    models: Dict[str, Tuple[Any, Dict[str, Any]]] = {}

    # Logistic Regression (baseline)
    lr = LogisticRegression(max_iter=5000, n_jobs=None)
    lr_grid = {
        "clf__C": [0.1, 1.0, 10.0],
        "clf__penalty": ["l2"],
        "clf__solver": ["lbfgs"],
    }
    models["log_reg"] = (
        Pipeline([("clf", lr)]),
        lr_grid,
    )

    # Decision Tree
    dt = DecisionTreeClassifier(random_state=42)
    dt_grid = {
        "clf__max_depth": [None, 5, 10],
        "clf__min_samples_split": [2, 5, 10],
        "clf__criterion": ["gini", "entropy"],
    }
    models["decision_tree"] = (
        Pipeline([("clf", dt)]),
        dt_grid,
    )

    # Random Forest
    rf = RandomForestClassifier(random_state=42, n_estimators=200)
    rf_grid = {
        "clf__max_depth": [None, 5, 10],
        "clf__min_samples_split": [2, 5, 10],
        "clf__max_features": ["sqrt", "log2", None],
    }
    models["random_forest"] = (
        Pipeline([("clf", rf)]),
        rf_grid,
    )

    # SVM (RBF)
    # Note: on scaled numeric features this is typically strong; preprocessed CSV already has scaling.
    svc = SVC(kernel="rbf", probability=False)
    svc_grid = {
        "clf__C": [0.1, 1, 10],
        "clf__gamma": ["scale", 0.01, 0.1, 1],
        "clf__class_weight": [None, "balanced"],
    }
    models["svm_rbf"] = (
        Pipeline([("clf", svc)]),
        svc_grid,
    )

    return models


def train_and_evaluate():
    # Paths
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    preprocessed_csv_path = os.path.join(
        repo_root, "task_1", "data", "processed", "titanic_preprocessed.csv"
    )

    out_dir = os.path.join(repo_root, "task_2", "output")
    conf_dir = os.path.join(out_dir, "conf_matrices")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(conf_dir, exist_ok=True)

    # Load
    X, y = load_titanic_preprocessed(preprocessed_csv_path)

    # Split once for consistent comparison
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Cross-validation scheme
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models_and_grids = make_models_and_grids()

    results_rows = []
    summary = {
        "best_estimators": {},
        "test_metrics": [],
    }

    for model_name, (pipeline, grid) in models_and_grids.items():
        print(f"\n=== Training model: {model_name} ===")

        # GridSearchCV
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            verbose=0,
        )

        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        print(f"Best params for {model_name}: {search.best_params_}")
        print(f"Best CV f1_macro: {search.best_score_}")

        # Evaluate on held-out test
        eval_result = evaluate_classifier(best_model, X_test, y_test, model_name=model_name)

        class_names = [str(c) for c in sorted(np.unique(y_test))]
        cm_path = os.path.join(conf_dir, f"confusion_{model_name}.png")
        save_confusion_matrix(
            eval_result.confusion,
            class_names=class_names,
            out_path=cm_path,
            title=f"{model_name} - Confusion Matrix",
        )

        row = eval_result.to_row()
        results_rows.append(row)
        summary["test_metrics"].append(row)
        summary["best_estimators"][model_name] = {
            "best_params": search.best_params_,
            "best_cv_f1_macro": float(search.best_score_),
            "test_f1_macro": float(eval_result.f1_macro),
            "test_accuracy": float(eval_result.accuracy),
        }

    results_df = pd.DataFrame(results_rows).sort_values(
        by=["f1_macro", "accuracy"], ascending=False
    )

    results_csv_path = os.path.join(out_dir, "results_summary.csv")
    results_df.to_csv(results_csv_path, index=False)

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved results to: {results_csv_path}")
    print(f"Saved summary to: {summary_path}")


if __name__ == "__main__":
    train_and_evaluate()

