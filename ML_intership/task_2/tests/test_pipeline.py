import os
import pandas as pd
import numpy as np
import pytest

from task_2.src.compare_models_numpy_only import (
    load_titanic_preprocessed,
    LogisticRegressionNumPy,
    DecisionTreeClassifierNumPy,
    GaussianNBNumPy,
    stratified_kfold_indices,
    grid_search_cv,
    accuracy,
    f1_macro_binary,
    confusion_matrix_binary,
)


def test_loader_has_survived():
    # Use real dataset shipped with the repo
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    preprocessed_csv_path = os.path.join(
        repo_root, "task_1", "data", "processed", "titanic_preprocessed.csv"
    )

    X, y = load_titanic_preprocessed(preprocessed_csv_path)

    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert X.shape[0] == y.shape[0]
    assert y.name == "Survived"
    assert set(np.unique(y)).issubset({0, 1})


def test_logistic_regression_numpy():
    # Create linearily separable dataset
    X = np.array([[1.0, 2.0], [1.5, 1.8], [-1.0, -2.0], [-1.2, -1.5]])
    y = np.array([1, 1, 0, 0])
    
    lr = LogisticRegressionNumPy(lr=0.5, steps=100, l2=0.0)
    lr.fit(X, y)
    
    preds = lr.predict(X)
    assert len(preds) == 4
    assert preds.dtype in [np.int64, np.int32]
    # Check that it fits simple separation
    np.testing.assert_array_equal(preds, y)
    
    probs = lr.predict_proba(X)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert lr.get_params() == {"lr": 0.5, "steps": 100, "l2": 0.0}


def test_decision_tree_numpy():
    # Simple dataset split by feature 0 threshold 0.0
    X = np.array([[-1.0, 1.0], [-2.0, 0.5], [1.0, 0.8], [2.0, -1.0]])
    y = np.array([0, 0, 1, 1])
    
    dt = DecisionTreeClassifierNumPy(max_depth=2, min_samples_split=2)
    dt.fit(X, y)
    
    preds = dt.predict(X)
    np.testing.assert_array_equal(preds, y)
    assert dt.get_params() == {"max_depth": 2, "min_samples_split": 2}


def test_gaussian_nb_numpy():
    X = np.array([[-10.0], [-9.0], [10.0], [9.0]])
    y = np.array([0, 0, 1, 1])
    
    nb = GaussianNBNumPy()
    nb.fit(X, y)
    
    preds = nb.predict(X)
    np.testing.assert_array_equal(preds, y)
    
    probs = nb.predict_proba(X)
    assert probs.shape == (4, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert nb.get_params() == {"var_smoothing": 1e-9}


def test_stratified_kfold_indices():
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])  # 50/50 balance
    splits = stratified_kfold_indices(y, n_splits=5, seed=42)
    
    assert len(splits) == 5
    for train_idx, test_idx in splits:
        # 10 samples total, 5 splits -> 2 test samples per fold, 8 train samples
        assert len(test_idx) == 2
        assert len(train_idx) == 8
        # Each fold should contain 1 sample from class 0 and 1 sample from class 1
        assert np.sum(y[test_idx] == 0) == 1
        assert np.sum(y[test_idx] == 1) == 1


def test_grid_search_cv():
    X = np.array([[1.0, 2.0], [1.5, 1.8], [-1.0, -2.0], [-1.2, -1.5]])
    y = np.array([1, 1, 0, 0])
    
    cv_splits = [(np.array([0, 2, 3]), np.array([1])), (np.array([1, 2, 3]), np.array([0]))]
    
    param_grid = {"lr": [0.1, 0.5]}
    best_params, best_score = grid_search_cv(LogisticRegressionNumPy, param_grid, X, y, cv_splits)
    
    assert "lr" in best_params
    assert best_params["lr"] in [0.1, 0.5]
    assert 0.0 <= best_score <= 1.0


def test_metrics_sanity():
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1])
    
    acc = accuracy(y_true, y_pred)
    f1 = f1_macro_binary(y_true, y_pred)
    cm = confusion_matrix_binary(y_true, y_pred)
    
    assert acc == 0.75
    # For class 0: tp=1, fp=0, fn=1 -> f1 = 2/3
    # For class 1: tp=2, fp=1, fn=0 -> f1 = 4/5
    # mean f1 = (2/3 + 4/5)/2 = 11/15 = 0.73333333333
    assert np.allclose(f1, 11/15)
    np.testing.assert_array_equal(cm, np.array([[1, 1], [0, 2]]))
