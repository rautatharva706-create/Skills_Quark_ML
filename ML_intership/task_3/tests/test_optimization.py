import os
import numpy as np
import pandas as pd
import pytest

from task_3.src.utils import (
    ElasticNetLogisticRegression,
    DecisionTreeClassifierNumPy,
    RandomForestClassifierNumPy,
    accuracy,
    f1_macro_binary,
    confusion_matrix_binary,
)


def test_elastic_net_regularization_and_sparsity():
    # Make a simple dataset with 1 useful feature and 4 noisy/zero features
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 5))
    # Target depends only on first feature
    y = (X[:, 0] > 0).astype(int)
    
    # Train L1 regularized model (Lasso-like) with high alpha to enforce sparsity
    lr_l1 = ElasticNetLogisticRegression(lr=0.1, steps=200, alpha=0.5, l1_ratio=1.0)
    lr_l1.fit(X, y)
    
    # Train L2 regularized model (Ridge-like) with high alpha
    lr_l2 = ElasticNetLogisticRegression(lr=0.1, steps=200, alpha=0.5, l1_ratio=0.0)
    lr_l2.fit(X, y)
    
    # Calculate zero weight count (magnitude < 0.05)
    zeros_l1 = np.sum(np.abs(lr_l1.w) < 0.05)
    zeros_l2 = np.sum(np.abs(lr_l2.w) < 0.05)
    
    # L1 should induce higher sparsity (more near-zero weights) than L2
    assert zeros_l1 >= zeros_l2
    assert len(lr_l1.loss_history) == 200
    assert len(lr_l1.weight_norms_history) == 200


def test_decision_tree_min_samples_leaf():
    # Simple threshold dataset of 3 samples
    # Any split on 3 samples results in a division of (1, 2) or (2, 1)
    # Both divisions contain a leaf with only 1 sample.
    X = np.array([[-1.0], [0.0], [1.0]])
    y = np.array([0, 1, 1])
    
    # DT with min_samples_leaf = 1 should split
    dt_split = DecisionTreeClassifierNumPy(max_depth=2, min_samples_split=2, min_samples_leaf=1)
    dt_split.fit(X, y)
    assert dt_split.root.feature_idx is not None  # it split
    
    # DT with min_samples_leaf = 2 should NOT split because one leaf would have only 1 sample
    dt_nosplit = DecisionTreeClassifierNumPy(max_depth=2, min_samples_split=2, min_samples_leaf=2)
    dt_nosplit.fit(X, y)
    assert dt_nosplit.root.feature_idx is None  # it remained a leaf


def test_random_forest_ensemble():
    # Verify that Random Forest trains multiple estimators and predict_proba aggregates votes
    X = np.array([[1.0, 2.0], [1.5, 1.8], [-1.0, -2.0], [-1.2, -1.5]])
    y = np.array([1, 1, 0, 0])
    
    rf = RandomForestClassifierNumPy(n_estimators=5, max_depth=3, random_state=42)
    rf.fit(X, y)
    
    assert len(rf.trees) == 5
    probs = rf.predict_proba(X)
    assert probs.shape == (4, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    
    preds = rf.predict(X)
    assert len(preds) == 4
    assert preds.dtype in [np.int64, np.int32]


def test_metrics_sanity():
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1])
    
    acc = accuracy(y_true, y_pred)
    f1 = f1_macro_binary(y_true, y_pred)
    cm = confusion_matrix_binary(y_true, y_pred)
    
    assert acc == 0.75
    assert np.allclose(f1, 11/15)
    np.testing.assert_array_equal(cm, np.array([[1, 1], [0, 2]]))
