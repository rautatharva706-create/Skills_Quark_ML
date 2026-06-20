# Task 2: Building Supervised Models (Scikit-Learn & NumPy Fallback)

This project trains and compares multiple **supervised learning** algorithms for **Titanic survival classification**. It supports both a standard Scikit-Learn pipeline and a fully self-contained, pure NumPy-based pipeline.

- **Dataset**: `task_1/data/processed/titanic_preprocessed.csv`
- **Target**: `Survived`
- **Scikit-Learn Models**: Logistic Regression, Decision Tree, Random Forest, SVM (RBF)
- **NumPy Fallback Models**: Logistic Regression (GD), Decision Tree (Gini), Gaussian Naive Bayes
- **Validation**: Stratified 5-Fold Cross Validation + Hyperparameter Tuning (Grid Search)
- **Evaluation**: Accuracy, Macro F1, and Confusion Matrix plots

> [!NOTE]
> In environments where Application Control policies block native DLLs (e.g. SciPy/Sklearn `_ufuncs`), the pipeline automatically switches to the pure NumPy fallback. Both pipelines perform full hyperparameter tuning and generate consistent output summaries and charts.

## Project structure

```text
task_2/
├── src/
│   ├── run_compare.py                  # Entry runner (with automatic fallback)
│   ├── train_and_compare.py           # Scikit-learn pipeline
│   ├── compare_models_numpy_only.py    # Pure NumPy models pipeline
│   └── utils.py                       # Evaluation utils for scikit-learn
├── tests/
│   ├── test_imports_no_sklearn.py     # Fallback import tests
│   └── test_pipeline.py               # Unit tests for models and logic
├── output/
│   ├── results_summary.csv            # Scikit-learn outputs (if run)
│   ├── results_numpy_fallback.csv     # NumPy outputs
│   ├── results_numpy_fallback.json     # NumPy details json
│   └── conf_matrices/                 # Confusion matrix plots (.png)
└── README.md
```

## Setup

Ensure your environment is set up and dependencies are installed:
```bash
pip install -r task_1/requirements.txt
pip install pytest matplotlib pandas numpy
```

## Run training & comparison

Execute the entry runner from the workspace root:
```bash
python task_2/src/run_compare.py
```
If the environment blocks Scikit-Learn, it will output:
- `task_2/output/results_numpy_fallback.csv`
- `task_2/output/results_numpy_fallback.json`
- Confusion matrix images under `task_2/output/conf_matrices/` for each NumPy classifier.

If running in an environment that supports Scikit-Learn, it will output:
- `task_2/output/results_summary.csv`
- `task_2/output/summary.json`
- Confusion matrix images under `task_2/output/conf_matrices/` for each Scikit-Learn classifier.

## Run tests

To run the unit tests in this environment (avoiding blocked executables):
```bash
python -m pytest -v task_2/tests
```
