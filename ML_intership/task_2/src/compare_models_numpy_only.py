"""Fallback model comparison that avoids scikit-learn.

Some Windows environments block SciPy/Sklearn native DLLs via Application Control.
This script provides a clean supervised comparison using pure NumPy only.
"""

from __future__ import annotations

import os
import json
from typing import Tuple, Dict, Any, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_titanic_preprocessed(preprocessed_csv_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(preprocessed_csv_path)
    if "Survived" not in df.columns:
        raise ValueError("Expected 'Survived' column in preprocessed dataset")
    X = df.drop(columns=["Survived"])
    y = df["Survived"]
    return X, y


class LogisticRegressionNumPy:
    """Logistic Regression Classifier trained via Gradient Descent with L2 regularization."""
    
    def __init__(self, lr: float = 0.1, steps: int = 2000, l2: float = 1e-3):
        self.lr = lr
        self.steps = steps
        self.l2 = l2
        self.w = None
        self.b = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegressionNumPy:
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0

        for _ in range(self.steps):
            z = X @ self.w + self.b
            # Clip z to prevent float overflow in exp
            z_clipped = np.clip(z, -500.0, 500.0)
            p = 1.0 / (1.0 + np.exp(-z_clipped))
            
            # Gradients
            grad_w = (X.T @ (p - y)) / n + self.l2 * self.w
            grad_b = (p - y).mean()
            
            # Update weights
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
            
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = X @ self.w + self.b
        z_clipped = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        p = self.predict_proba(X)
        return (p >= threshold).astype(int)

    def get_params(self) -> Dict[str, Any]:
        return {"lr": self.lr, "steps": self.steps, "l2": self.l2}


class DecisionNode:
    """A single node in the NumPy Decision Tree."""
    
    def __init__(
        self,
        feature_idx: int | None = None,
        threshold: float | None = None,
        left: DecisionNode | None = None,
        right: DecisionNode | None = None,
        value: int | None = None,
    ):
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self) -> bool:
        return self.value is not None


class DecisionTreeClassifierNumPy:
    """Decision Tree Classifier using Gini impurity for splits."""
    
    def __init__(self, max_depth: int = 5, min_samples_split: int = 2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def _gini(self, y: np.ndarray) -> float:
        n = len(y)
        if n == 0:
            return 0.0
        p_1 = np.sum(y) / n
        p_0 = 1.0 - p_1
        return float(1.0 - (p_0**2 + p_1**2))

    def _best_split(self, X: np.ndarray, y: np.ndarray) -> Tuple[int | None, float | None]:
        n, d = X.shape
        if n < self.min_samples_split:
            return None, None

        parent_gini = self._gini(y)
        best_gini_gain = -1.0
        best_idx = None
        best_thresh = None

        for idx in range(d):
            features = X[:, idx]
            unique_vals = np.unique(features)
            if len(unique_vals) <= 1:
                continue

            sorted_vals = np.sort(unique_vals)
            thresholds = (sorted_vals[:-1] + sorted_vals[1:]) / 2.0

            # For performance, if there are too many thresholds, limit to 20 quantiles
            if len(thresholds) > 20:
                thresholds = np.percentile(features, np.linspace(5, 95, 20))

            for thresh in thresholds:
                left_mask = features <= thresh
                right_mask = ~left_mask

                y_l = y[left_mask]
                y_r = y[right_mask]

                n_l, n_r = len(y_l), len(y_r)
                if n_l == 0 or n_r == 0:
                    continue

                gini_l = self._gini(y_l)
                gini_r = self._gini(y_r)
                child_gini = (n_l / n) * gini_l + (n_r / n) * gini_r

                gini_gain = parent_gini - child_gini
                if gini_gain > best_gini_gain:
                    best_gini_gain = gini_gain
                    best_idx = idx
                    best_thresh = float(thresh)

        if best_gini_gain <= 0.0 or best_idx is None:
            return None, None
        return best_idx, best_thresh

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> DecisionNode:
        n, d = X.shape
        if depth >= self.max_depth or n < self.min_samples_split or len(np.unique(y)) == 1:
            val = int(np.round(np.mean(y))) if len(y) > 0 else 0
            return DecisionNode(value=val)

        idx, thresh = self._best_split(X, y)
        if idx is None:
            val = int(np.round(np.mean(y))) if len(y) > 0 else 0
            return DecisionNode(value=val)

        left_mask = X[:, idx] <= thresh
        right_mask = ~left_mask

        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        return DecisionNode(feature_idx=idx, threshold=thresh, left=left_child, right=right_child)

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifierNumPy:
        self.root = self._build_tree(X, y, 0)
        return self

    def _predict_row(self, node: DecisionNode, x: np.ndarray) -> int:
        if node.is_leaf():
            return node.value  # type: ignore
        if x[node.feature_idx] <= node.threshold:  # type: ignore
            return self._predict_row(node.left, x)  # type: ignore
        else:
            return self._predict_row(node.right, x)  # type: ignore

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = [self._predict_row(self.root, x) for x in X]  # type: ignore
        return np.array(preds)

    def get_params(self) -> Dict[str, Any]:
        return {"max_depth": self.max_depth, "min_samples_split": self.min_samples_split}


class GaussianNBNumPy:
    """Gaussian Naive Bayes Classifier for numerical features."""

    def __init__(self, var_smoothing: float = 1e-9):
        self.var_smoothing = var_smoothing
        self.classes = None
        self.class_prior = {}
        self.means = {}
        self.vars = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> GaussianNBNumPy:
        self.classes = np.unique(y)
        n, d = X.shape
        # Global variance of features used for var_smoothing scaling
        global_var = np.var(X, axis=0)
        max_var = np.max(global_var) if len(global_var) > 0 else 1.0

        for c in self.classes:
            X_c = X[y == c]
            self.class_prior[c] = len(X_c) / n
            self.means[c] = X_c.mean(axis=0)
            self.vars[c] = X_c.var(axis=0) + self.var_smoothing * max_var
        return self

    def _calculate_likelihood(self, X: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
        # Gaussian log PDF
        log_pdf = -0.5 * np.log(2.0 * np.pi * var) - 0.5 * ((X - mean) ** 2 / var)
        return np.sum(log_pdf, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_posteriors = []
        for c in self.classes:  # type: ignore
            log_prior = np.log(self.class_prior[c])
            log_likelihood = self._calculate_likelihood(X, self.means[c], self.vars[c])
            log_posterior = log_prior + log_likelihood
            log_posteriors.append(log_posterior)
        
        log_posteriors = np.array(log_posteriors).T
        max_log = np.max(log_posteriors, axis=1, keepdims=True)
        exp_post = np.exp(log_posteriors - max_log)
        return exp_post / np.sum(exp_post, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes[np.argmax(probs, axis=1)]  # type: ignore

    def get_params(self) -> Dict[str, Any]:
        return {"var_smoothing": self.var_smoothing}


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def f1_macro_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s = []
    for cls in [0, 1]:
        tp = int(((y_pred == cls) & (y_true == cls)).sum())
        fp = int(((y_pred == cls) & (y_true != cls)).sum())
        fn = int(((y_pred != cls) & (y_true == cls)).sum())
        denom = 2 * tp + fp + fn
        f1 = 0.0 if denom == 0 else (2 * tp) / denom
        f1s.append(f1)
    return float(np.mean(f1s))


def confusion_matrix_binary(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def train_test_split_stratified(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))

    train_idx = []
    test_idx = []

    for cls in [0, 1]:
        cls_idx = idx[y.values == cls]
        rng.shuffle(cls_idx)
        n_test = int(round(test_size * len(cls_idx)))
        test_idx.extend(cls_idx[:n_test].tolist())
        train_idx.extend(cls_idx[n_test:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    return X_train, X_test, y_train, y_test


def stratified_kfold_indices(
    y: np.ndarray, n_splits: int = 5, seed: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    cls_indices = [np.where(y == cls)[0] for cls in np.unique(y)]
    for idxs in cls_indices:
        rng.shuffle(idxs)
    
    folds: List[List[int]] = [[] for _ in range(n_splits)]
    for idxs in cls_indices:
        chunks = np.array_split(idxs, n_splits)
        for fold_idx, chunk in enumerate(chunks):
            folds[fold_idx].extend(chunk.tolist())
            
    splits = []
    for test_fold_idx in range(n_splits):
        test_idx = np.array(folds[test_fold_idx])
        train_idx = np.concatenate([np.array(folds[f]) for f in range(n_splits) if f != test_fold_idx])
        splits.append((train_idx, test_idx))
    return splits


def grid_search_cv(
    model_class: Any, param_grid: Dict[str, List[Any]], X: np.ndarray, y: np.ndarray, cv_splits: List[Tuple[np.ndarray, np.ndarray]]
) -> Tuple[Dict[str, Any], float]:
    import itertools
    keys, values = zip(*param_grid.items())
    experiments = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    best_score = -1.0
    best_params = {}
    
    for params in experiments:
        scores = []
        for train_idx, val_idx in cv_splits:
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_va, y_va = X[val_idx], y[val_idx]
            
            model = model_class(**params)
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_va)
            
            score = f1_macro_binary(y_va, y_pred)
            scores.append(score)
            
        mean_score = float(np.mean(scores))
        if mean_score > best_score:
            best_score = mean_score
            best_params = params
            
    return best_params, best_score


def save_confusion_matrix_numpy(
    cm: np.ndarray,
    class_names: List[str],
    out_path: str,
    title: str,
):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    preprocessed_csv_path = os.path.join(
        repo_root, "task_1", "data", "processed", "titanic_preprocessed.csv"
    )

    out_dir = os.path.join(repo_root, "task_2", "output")
    conf_dir = os.path.join(out_dir, "conf_matrices")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(conf_dir, exist_ok=True)

    X_df, y_s = load_titanic_preprocessed(preprocessed_csv_path)

    X_train, X_test, y_train, y_test = train_test_split_stratified(X_df, y_s, test_size=0.2, seed=42)

    X_train_np = X_train.values.astype(float)
    X_test_np = X_test.values.astype(float)
    y_train_np = y_train.values.astype(int)
    y_test_np = y_test.values.astype(int)

    # 5-Fold Stratified CV
    cv_splits = stratified_kfold_indices(y_train_np, n_splits=5, seed=42)

    # Models & Parameter Grids to compare
    models_config = {
        "log_reg": {
            "class": LogisticRegressionNumPy,
            "grid": {
                "lr": [0.05, 0.1, 0.2],
                "steps": [1500, 2500],
                "l2": [1e-4, 1e-3, 1e-2],
            }
        },
        "decision_tree": {
            "class": DecisionTreeClassifierNumPy,
            "grid": {
                "max_depth": [3, 5, 8],
                "min_samples_split": [2, 5, 10],
            }
        },
        "gaussian_nb": {
            "class": GaussianNBNumPy,
            "grid": {
                "var_smoothing": [1e-9, 1e-8, 1e-7],
            }
        }
    }

    results_rows = []
    summary = {
        "best_estimators": {},
        "test_metrics": [],
    }

    for model_name, cfg in models_config.items():
        print(f"\n=== Training NumPy model: {model_name} ===")
        
        # Grid Search with CV
        best_params, best_cv_f1 = grid_search_cv(
            cfg["class"], cfg["grid"], X_train_np, y_train_np, cv_splits
        )
        print(f"Best params for {model_name}: {best_params}")
        print(f"Best CV f1_macro: {best_cv_f1:.4f}")

        # Retrain best estimator on all training data
        best_model = cfg["class"](**best_params)
        best_model.fit(X_train_np, y_train_np)

        # Predict and evaluate on test data
        y_pred = best_model.predict(X_test_np)
        acc = accuracy(y_test_np, y_pred)
        f1m = f1_macro_binary(y_test_np, y_pred)
        cm = confusion_matrix_binary(y_test_np, y_pred)

        print(f"Test Accuracy: {acc:.4f} | Test f1_macro: {f1m:.4f}")

        # Plot confusion matrix
        cm_path = os.path.join(conf_dir, f"confusion_{model_name}.png")
        class_names = ["Not Survived", "Survived"]
        save_confusion_matrix_numpy(
            cm,
            class_names=class_names,
            out_path=cm_path,
            title=f"{model_name} (NumPy) - Confusion Matrix",
        )

        row = {
            "model_name": model_name + "_numpy",
            "accuracy": float(acc),
            "f1_macro": float(f1m),
            "params": str(best_params)
        }
        results_rows.append(row)
        summary["test_metrics"].append(row)
        summary["best_estimators"][model_name] = {
            "best_params": best_params,
            "best_cv_f1_macro": float(best_cv_f1),
            "test_f1_macro": float(f1m),
            "test_accuracy": float(acc),
        }

    # Save summary results
    results_df = pd.DataFrame(results_rows).sort_values(
        by=["f1_macro", "accuracy"], ascending=False
    )
    
    results_csv_path = os.path.join(out_dir, "results_numpy_fallback.csv")
    results_df.to_csv(results_csv_path, index=False)

    results_json_path = os.path.join(out_dir, "results_numpy_fallback.json")
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved CSV results to: {results_csv_path}")
    print(f"Saved JSON summary to: {results_json_path}")


if __name__ == "__main__":
    main()
