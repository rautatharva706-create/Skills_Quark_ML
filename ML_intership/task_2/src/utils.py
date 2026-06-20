import os
from dataclasses import dataclass
from typing import Dict, Any, Optional, List

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
)


@dataclass
class EvalResult:
    model_name: str
    params: Dict[str, Any]
    accuracy: float
    f1_macro: float
    confusion: np.ndarray

    def to_row(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "accuracy": self.accuracy,
            "f1_macro": self.f1_macro,
            "params": str(self.params),
        }


def evaluate_classifier(model, X_test, y_test, model_name: str) -> EvalResult:
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1m = f1_score(y_test, y_pred, average="macro")
    cm = confusion_matrix(y_test, y_pred)

    return EvalResult(
        model_name=model_name,
        params=getattr(model, "get_params", lambda: {})(),
        accuracy=acc,
        f1_macro=f1m,
        confusion=cm,
    )


def save_confusion_matrix(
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

    # annotate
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

