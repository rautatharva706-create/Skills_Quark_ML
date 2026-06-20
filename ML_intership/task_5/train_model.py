"""
Train and serialize the best NumPy Random Forest model for the Titanic dataset.
Saves the trained model parameters to task_5/model/model_params.pkl
"""
import os
import pickle
import sys
import numpy as np
import pandas as pd

# Allow importing from task_3 utils
task3_src = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'task_3', 'src'))
sys.path.insert(0, task3_src)

from utils import (
    RandomForestClassifierNumPy,
    train_test_split_stratified,
    stratified_kfold_indices,
    grid_search_cv,
    accuracy,
    f1_macro_binary,
)


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    csv_path = os.path.join(repo_root, 'task_1', 'data', 'processed', 'titanic_preprocessed.csv')
    model_dir = os.path.join(repo_root, 'task_5', 'model')
    os.makedirs(model_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    X = df.drop(columns=['Survived'])
    y = df['Survived']

    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split_stratified(X, y, test_size=0.2, seed=42)
    X_train_np = X_train.values.astype(float)
    X_test_np  = X_test.values.astype(float)
    y_train_np = y_train.values.astype(int)
    y_test_np  = y_test.values.astype(int)

    cv_splits = stratified_kfold_indices(y_train_np, n_splits=5, seed=42)

    print("Running grid search for best Random Forest hyperparameters...")
    best_params, best_cv_f1 = grid_search_cv(
        RandomForestClassifierNumPy,
        {
            'n_estimators': [20, 40],
            'max_depth': [4, 6, 8],
            'min_samples_leaf': [1, 2],
        },
        X_train_np, y_train_np, cv_splits
    )
    print(f"Best params: {best_params}  |  CV F1: {best_cv_f1:.4f}")

    # Train final model on full training set
    model = RandomForestClassifierNumPy(random_state=42, **best_params)
    model.fit(X_train_np, y_train_np)

    # Evaluate
    y_pred = model.predict(X_test_np)
    acc = accuracy(y_test_np, y_pred)
    f1  = f1_macro_binary(y_test_np, y_pred)
    print(f"Test Accuracy: {acc:.4f}  |  Test F1 Macro: {f1:.4f}")

    # Compute class prior for probability calibration reference
    survival_rate = float(y_train_np.mean())

    payload = {
        'model': model,
        'feature_names': feature_names,
        'best_params': best_params,
        'test_accuracy': acc,
        'test_f1_macro': f1,
        'survival_rate_train': survival_rate,
    }

    model_path = os.path.join(model_dir, 'model_params.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(payload, f)

    print(f"Model saved to: {model_path}")


if __name__ == '__main__':
    main()
