import os
import json
import numpy as np
import pandas as pd

from utils import (
    ElasticNetLogisticRegression,
    DecisionTreeClassifierNumPy,
    RandomForestClassifierNumPy,
    accuracy,
    f1_macro_binary,
    confusion_matrix_binary,
    train_test_split_stratified,
    stratified_kfold_indices,
    grid_search_cv,
    plot_validation_curve,
    plot_regularization_path,
    plot_confusion_matrix_numpy
)


def load_data(csv_path: str):
    df = pd.read_csv(csv_path)
    X = df.drop(columns=["Survived"])
    y = df["Survived"]
    return X, y


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    preprocessed_csv_path = os.path.join(
        repo_root, "task_1", "data", "processed", "titanic_preprocessed.csv"
    )
    
    out_dir = os.path.join(repo_root, "task_3", "output")
    curves_dir = os.path.join(out_dir, "validation_curves")
    conf_dir = os.path.join(out_dir, "conf_matrices")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(curves_dir, exist_ok=True)
    os.makedirs(conf_dir, exist_ok=True)
    
    # Load and Split
    X_df, y_s = load_data(preprocessed_csv_path)
    X_train, X_test, y_train, y_test = train_test_split_stratified(X_df, y_s, test_size=0.2, seed=42)
    
    X_train_np = X_train.values.astype(float)
    X_test_np = X_test.values.astype(float)
    y_train_np = y_train.values.astype(int)
    y_test_np = y_test.values.astype(int)
    
    cv_splits = stratified_kfold_indices(y_train_np, n_splits=5, seed=42)
    
    # =========================================================================
    # EXPERIMENT 1: Validation Curves (Decision Tree vs Random Forest)
    # =========================================================================
    print("=== Running Experiment 1: Validation Curves ===")
    depths = [2, 3, 4, 5, 6, 8, 10, 12, 15]
    train_scores_dt = []
    val_scores_dt = []
    train_scores_rf = []
    val_scores_rf = []
    
    for d in depths:
        dt_train_fold = []
        dt_val_fold = []
        rf_train_fold = []
        rf_val_fold = []
        
        for train_idx, val_idx in cv_splits:
            X_tr, y_tr = X_train_np[train_idx], y_train_np[train_idx]
            X_va, y_va = X_train_np[val_idx], y_train_np[val_idx]
            
            # Decision Tree
            dt = DecisionTreeClassifierNumPy(max_depth=d, random_state=42)
            dt.fit(X_tr, y_tr)
            dt_train_fold.append(f1_macro_binary(y_tr, dt.predict(X_tr)))
            dt_val_fold.append(f1_macro_binary(y_va, dt.predict(X_va)))
            
            # Random Forest
            rf = RandomForestClassifierNumPy(n_estimators=15, max_depth=d, random_state=42)
            rf.fit(X_tr, y_tr)
            rf_train_fold.append(f1_macro_binary(y_tr, rf.predict(X_tr)))
            rf_val_fold.append(f1_macro_binary(y_va, rf.predict(X_va)))
            
        train_scores_dt.append(float(np.mean(dt_train_fold)))
        val_scores_dt.append(float(np.mean(dt_val_fold)))
        train_scores_rf.append(float(np.mean(rf_train_fold)))
        val_scores_rf.append(float(np.mean(rf_val_fold)))
        
        print(f"Max Depth: {d:2d} | DT Val F1: {val_scores_dt[-1]:.4f} | RF Val F1: {val_scores_rf[-1]:.4f}")
        
    val_curve_path = os.path.join(curves_dir, "dt_vs_rf_validation_curve.png")
    plot_validation_curve(
        depths, train_scores_dt, val_scores_dt, train_scores_rf, val_scores_rf, val_curve_path
    )
    print(f"Saved validation curve plot to: {val_curve_path}")

    # =========================================================================
    # EXPERIMENT 2: Regularization Path (ElasticNet Weight Sparsity)
    # =========================================================================
    print("\n=== Running Experiment 2: Regularization Path ===")
    alphas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    
    weight_norms_l1 = []
    weight_norms_l2 = []
    sparsity_l1 = []
    sparsity_l2 = []
    
    # Train directly on X_train_np to see final regularization effects on weights
    for alpha in alphas:
        # L1 (Lasso) Regularization
        lr_l1 = ElasticNetLogisticRegression(lr=0.1, steps=1500, alpha=alpha, l1_ratio=1.0)
        lr_l1.fit(X_train_np, y_train_np)
        w_l1 = lr_l1.w
        weight_norms_l1.append(float(np.sum(np.abs(w_l1))))
        sparsity_l1.append(int(np.sum(np.abs(w_l1) < 1e-4)))
        
        # L2 (Ridge) Regularization
        lr_l2 = ElasticNetLogisticRegression(lr=0.1, steps=1500, alpha=alpha, l1_ratio=0.0)
        lr_l2.fit(X_train_np, y_train_np)
        w_l2 = lr_l2.w
        weight_norms_l2.append(float(np.sum(np.abs(w_l2))))
        sparsity_l2.append(int(np.sum(np.abs(w_l2) < 1e-4)))
        
        print(f"Alpha: {alpha:7.5f} | L1 Norm: {weight_norms_l1[-1]:.4f} (Zeros: {sparsity_l1[-1]}) | L2 Norm: {weight_norms_l2[-1]:.4f} (Zeros: {sparsity_l2[-1]})")
        
    reg_path_path = os.path.join(curves_dir, "logistic_regularization_path.png")
    plot_regularization_path(
        alphas, weight_norms_l1, weight_norms_l2, sparsity_l1, sparsity_l2, reg_path_path
    )
    print(f"Saved regularization path plot to: {reg_path_path}")

    # =========================================================================
    # EXPERIMENT 3: Model Optimization and Final Tuning Comparison
    # =========================================================================
    print("\n=== Running Experiment 3: Hyperparameter Optimization & Evaluation ===")
    
    # Grid Search configs
    configs = {
        "regularized_log_reg": {
            "class": ElasticNetLogisticRegression,
            "grid": {
                "lr": [0.1, 0.2],
                "steps": [2000],
                "alpha": [1e-4, 1e-3, 1e-2],
                "l1_ratio": [0.1, 0.5, 0.9],
            }
        },
        "optimized_random_forest": {
            "class": RandomForestClassifierNumPy,
            "grid": {
                "n_estimators": [15, 30],
                "max_depth": [4, 6, 8],
                "min_samples_leaf": [1, 2, 4],
            }
        }
    }
    
    results_rows = []
    summary = {
        "best_estimators": {},
        "test_metrics": [],
    }
    
    for name, cfg in configs.items():
        print(f"\nTuning {name}...")
        best_params, best_cv_f1 = grid_search_cv(
            cfg["class"], cfg["grid"], X_train_np, y_train_np, cv_splits
        )
        print(f"Best parameters: {best_params}")
        print(f"Best CV F1 Macro: {best_cv_f1:.4f}")
        
        # Train best model
        best_model = cfg["class"](**best_params)
        best_model.fit(X_train_np, y_train_np)
        
        # Evaluate on test set
        y_pred = best_model.predict(X_test_np)
        acc = accuracy(y_test_np, y_pred)
        f1m = f1_macro_binary(y_test_np, y_pred)
        cm = confusion_matrix_binary(y_test_np, y_pred)
        
        print(f"Test Accuracy: {acc:.4f} | Test F1 Macro: {f1m:.4f}")
        
        # Plot confusion matrix
        cm_path = os.path.join(conf_dir, f"confusion_{name}.png")
        plot_confusion_matrix_numpy(
            cm,
            class_names=["Not Survived", "Survived"],
            out_path=cm_path,
            title=f"{name} (NumPy) - Confusion Matrix",
        )
        
        row = {
            "model_name": name,
            "test_accuracy": float(acc),
            "test_f1_macro": float(f1m),
            "params": str(best_params)
        }
        results_rows.append(row)
        summary["test_metrics"].append(row)
        summary["best_estimators"][name] = {
            "best_params": best_params,
            "best_cv_f1_macro": float(best_cv_f1),
            "test_f1_macro": float(f1m),
            "test_accuracy": float(acc),
        }
        
    # Save optimized results
    results_df = pd.DataFrame(results_rows).sort_values(
        by=["test_f1_macro", "test_accuracy"], ascending=False
    )
    
    results_csv_path = os.path.join(out_dir, "optimization_results.csv")
    results_df.to_csv(results_csv_path, index=False)
    
    results_json_path = os.path.join(out_dir, "optimization_results.json")
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        
    print(f"\nSaved CSV results to: {results_csv_path}")
    print(f"Saved JSON summary to: {results_json_path}")


if __name__ == "__main__":
    main()
