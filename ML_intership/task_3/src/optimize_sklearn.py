import os
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt


def load_data(csv_path: str):
    df = pd.read_csv(csv_path)
    X = df.drop(columns=["Survived"])
    y = df["Survived"]
    return X, y


def save_confusion_matrix(cm: np.ndarray, class_names: list, out_path: str, title: str):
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


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    preprocessed_csv_path = os.path.join(
        repo_root, "task_1", "data", "processed", "titanic_preprocessed.csv"
    )

    out_dir = os.path.join(repo_root, "task_3", "output")
    conf_dir = os.path.join(out_dir, "conf_matrices")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(conf_dir, exist_ok=True)

    X_df, y_s = load_data(preprocessed_csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y_s, test_size=0.2, random_state=42, stratify=y_s
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    configs = {
        "regularized_log_reg": {
            "estimator": LogisticRegression(solver="saga", max_iter=5000, penalty="elasticnet", random_state=42),
            "grid": {
                "C": [0.1, 1.0, 10.0],
                "l1_ratio": [0.1, 0.5, 0.9]
            }
        },
        "optimized_random_forest": {
            "estimator": RandomForestClassifier(random_state=42),
            "grid": {
                "n_estimators": [15, 30],
                "max_depth": [4, 6, 8],
                "min_samples_leaf": [1, 2, 4]
            }
        }
    }

    results_rows = []
    summary = {
        "best_estimators": {},
        "test_metrics": []
    }

    for name, cfg in configs.items():
        print(f"\nTuning sklearn {name}...")
        search = GridSearchCV(
            estimator=cfg["estimator"],
            param_grid=cfg["grid"],
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1
        )
        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        y_pred = best_model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")
        cm = confusion_matrix(y_test, y_pred)

        print(f"Best params: {search.best_params_}")
        print(f"Test Accuracy: {acc:.4f} | Test F1 Macro: {f1:.4f}")

        # Save confusion matrix
        cm_path = os.path.join(conf_dir, f"confusion_sklearn_{name}.png")
        save_confusion_matrix(
            cm,
            class_names=["Not Survived", "Survived"],
            out_path=cm_path,
            title=f"{name} (Sklearn) - Confusion Matrix"
        )

        row = {
            "model_name": name + "_sklearn",
            "test_accuracy": float(acc),
            "test_f1_macro": float(f1),
            "params": str(search.best_params_)
        }
        results_rows.append(row)
        summary["test_metrics"].append(row)
        summary["best_estimators"][name] = {
            "best_params": search.best_params_,
            "best_cv_f1_macro": float(search.best_score_),
            "test_f1_macro": float(f1),
            "test_accuracy": float(acc)
        }

    results_df = pd.DataFrame(results_rows).sort_values(
        by=["test_f1_macro", "test_accuracy"], ascending=False
    )
    
    results_csv_path = os.path.join(out_dir, "optimization_results_sklearn.csv")
    results_df.to_csv(results_csv_path, index=False)

    results_json_path = os.path.join(out_dir, "optimization_results_sklearn.json")
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved sklearn CSV results to: {results_csv_path}")


if __name__ == "__main__":
    main()
