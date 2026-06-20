import os
from typing import Tuple, Dict, Any, List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class ElasticNetLogisticRegression:
    """Logistic Regression Classifier with ElasticNet regularization and Momentum optimizer."""
    
    def __init__(
        self,
        lr: float = 0.1,
        steps: int = 2000,
        alpha: float = 1e-3,
        l1_ratio: float = 0.5,
        beta: float = 0.9
    ):
        self.lr = lr
        self.steps = steps
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.beta = beta
        self.w = None
        self.b = 0.0
        self.loss_history = []
        self.weight_norms_history = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'ElasticNetLogisticRegression':
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        
        # Momentum velocity
        v_w = np.zeros(d)
        v_b = 0.0
        
        self.loss_history = []
        self.weight_norms_history = []

        for _ in range(self.steps):
            z = X @ self.w + self.b
            z_clipped = np.clip(z, -500.0, 500.0)
            p = 1.0 / (1.0 + np.exp(-z_clipped))
            
            # Loss tracking
            epsilon = 1e-15
            loss_bce = -np.mean(y * np.log(p + epsilon) + (1 - y) * np.log(1 - p + epsilon))
            l1_penalty = self.alpha * self.l1_ratio * np.sum(np.abs(self.w))
            l2_penalty = 0.5 * self.alpha * (1 - self.l1_ratio) * np.sum(self.w ** 2)
            self.loss_history.append(loss_bce + l1_penalty + l2_penalty)
            self.weight_norms_history.append(np.sum(np.abs(self.w)))
            
            # Data gradients
            grad_w_data = (X.T @ (p - y)) / n
            grad_b_data = (p - y).mean()
            
            # Regularization gradients
            grad_w_l2 = self.alpha * (1.0 - self.l1_ratio) * self.w
            grad_w_l1 = self.alpha * self.l1_ratio * np.sign(self.w)
            grad_w = grad_w_data + grad_w_l2 + grad_w_l1
            grad_b = grad_b_data
            
            # Update with momentum
            v_w = self.beta * v_w + (1.0 - self.beta) * grad_w
            v_b = self.beta * v_b + (1.0 - self.beta) * grad_b
            
            self.w -= self.lr * v_w
            self.b -= self.lr * v_b
            
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = X @ self.w + self.b
        z_clipped = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        p = self.predict_proba(X)
        return (p >= threshold).astype(int)

    def get_params(self) -> Dict[str, Any]:
        return {
            "lr": self.lr,
            "steps": self.steps,
            "alpha": self.alpha,
            "l1_ratio": self.l1_ratio,
            "beta": self.beta
        }


class DecisionNode:
    """A single node in the Decision Tree."""
    
    def __init__(
        self,
        feature_idx: int | None = None,
        threshold: float | None = None,
        left: 'DecisionNode' | None = None,
        right: 'DecisionNode' | None = None,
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
    """Decision Tree Classifier with pre-pruning options and subspace feature selection."""
    
    def __init__(
        self,
        max_depth: int = 5,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: Optional[str] = None,
        random_state: Optional[int] = None
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.root = None
        self._rng = np.random.default_rng(random_state)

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

        # Determine feature subset to evaluate
        if self.max_features == "sqrt":
            num_feats = int(np.sqrt(d))
            feat_indices = self._rng.choice(d, size=num_feats, replace=False)
        elif self.max_features == "log2":
            num_feats = int(np.log2(d)) if d > 1 else 1
            feat_indices = self._rng.choice(d, size=num_feats, replace=False)
        else:
            feat_indices = np.arange(d)

        for idx in feat_indices:
            features = X[:, idx]
            unique_vals = np.unique(features)
            if len(unique_vals) <= 1:
                continue

            sorted_vals = np.sort(unique_vals)
            thresholds = (sorted_vals[:-1] + sorted_vals[1:]) / 2.0

            if len(thresholds) > 20:
                thresholds = np.percentile(features, np.linspace(5, 95, 20))

            for thresh in thresholds:
                left_mask = features <= thresh
                right_mask = ~left_mask

                y_l = y[left_mask]
                y_r = y[right_mask]

                n_l, n_r = len(y_l), len(y_r)
                if n_l < self.min_samples_leaf or n_r < self.min_samples_leaf:
                    continue

                gini_l = self._gini(y_l)
                gini_r = self._gini(y_r)
                child_gini = (n_l / n) * gini_l + (n_r / n) * gini_r

                gini_gain = parent_gini - child_gini
                if gini_gain > best_gini_gain:
                    best_gini_gain = gini_gain
                    best_idx = int(idx)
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

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'DecisionTreeClassifierNumPy':
        self._rng = np.random.default_rng(self.random_state)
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
        return {
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "random_state": self.random_state,
        }


class RandomForestClassifierNumPy:
    """Random Forest Ensemble Classifier using Bagging and Feature Subspace selection."""
    
    def __init__(
        self,
        n_estimators: int = 10,
        max_depth: int = 5,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: Optional[str] = "sqrt",
        random_state: Optional[int] = None
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.trees: List[DecisionTreeClassifierNumPy] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RandomForestClassifierNumPy':
        self.trees = []
        n_samples = X.shape[0]
        rng = np.random.default_rng(self.random_state)
        
        for i in range(self.n_estimators):
            boot_idx = rng.choice(n_samples, size=n_samples, replace=True)
            X_boot = X[boot_idx]
            y_boot = y[boot_idx]
            
            tree_seed = None if self.random_state is None else self.random_state + i + 101
            tree = DecisionTreeClassifierNumPy(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=tree_seed
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)
            
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        preds = []
        for tree in self.trees:
            tree_pred = tree.predict(X)
            preds.append(tree_pred)
        
        preds = np.array(preds)
        prob_1 = preds.mean(axis=0)
        prob_0 = 1.0 - prob_1
        return np.column_stack((prob_0, prob_1))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        prob = self.predict_proba(X)
        return (prob[:, 1] >= threshold).astype(int)

    def get_params(self) -> Dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "random_state": self.random_state,
        }


# Metrics & Split Helpers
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
    model_class: Any,
    param_grid: Dict[str, List[Any]],
    X: np.ndarray,
    y: np.ndarray,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]]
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


# Plotting Functions
def plot_validation_curve(
    depths: List[int],
    train_scores_dt: List[float],
    test_scores_dt: List[float],
    train_scores_rf: List[float],
    test_scores_rf: List[float],
    out_path: str
):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(depths, train_scores_dt, 'o--', label='DT Train F1', color='lightblue')
    ax.plot(depths, test_scores_dt, 'o-', label='DT Val F1', color='blue')
    ax.plot(depths, train_scores_rf, 's--', label='RF Train F1', color='lightgreen')
    ax.plot(depths, test_scores_rf, 's-', label='RF Val F1', color='green')
    
    ax.set_xlabel('Max Depth')
    ax.set_ylabel('Macro F1 Score')
    ax.set_title('Validation Curves: Decision Tree vs Random Forest')
    ax.legend(loc='best')
    ax.grid(True, linestyle=':', alpha=0.6)
    
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_regularization_path(
    alphas: List[float],
    weight_norms_l1: List[float],
    weight_norms_l2: List[float],
    sparsity_l1: List[float],
    sparsity_l2: List[float],
    out_path: str
):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Weight norm plot
    ax1.plot(alphas, weight_norms_l1, 'o-', label='L1 (Lasso)', color='coral')
    ax1.plot(alphas, weight_norms_l2, 's-', label='L2 (Ridge)', color='teal')
    ax1.set_xscale('log')
    ax1.set_xlabel('Regularization Strength (alpha)')
    ax1.set_ylabel('Weight Magnitude Sum (L1 norm)')
    ax1.set_title('Impact of Regularization on Weight Magnitude')
    ax1.legend()
    ax1.grid(True, which="both", linestyle=':', alpha=0.6)
    
    # Sparsity plot (number of weights below 1e-4)
    ax2.plot(alphas, sparsity_l1, 'o-', label='L1 (Lasso)', color='coral')
    ax2.plot(alphas, sparsity_l2, 's-', label='L2 (Ridge)', color='teal')
    ax2.set_xscale('log')
    ax2.set_xlabel('Regularization Strength (alpha)')
    ax2.set_ylabel('Sparsity (Count of Zero Weights)')
    ax2.set_title('Impact of Regularization on Weight Sparsity')
    ax2.legend()
    ax2.grid(True, which="both", linestyle=':', alpha=0.6)
    
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix_numpy(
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
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
