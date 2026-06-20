# Task 3: Model Optimization & Regularization (NumPy Fallback)

This project enhances model performance using **Hyperparameter Tuning** and **Regularization** techniques comparing multiple versions of the models.

- **Dataset**: `task_1/data/processed/titanic_preprocessed.csv`
- **Target**: `Survived`
- **Models**: ElasticNet Logistic Regression (L1/L2), Decision Tree, Random Forest (ensemble)
- **Optimization**: 5-Fold Stratified CV + Grid Search
- **Experiments**: Validation Curves, Regularization Path Analysis

> [!NOTE]
> Scikit-Learn DLLs are blocked by Application Control on this machine. The pipeline automatically falls back to a pure NumPy implementation that performs full hyperparameter tuning and all analysis.

## Project Structure

```text
task_3/
├── src/
│   ├── run_optimization.py      # Entry runner (auto-fallback)
│   ├── optimize_numpy.py        # NumPy pipeline with 3 experiments
│   ├── optimize_sklearn.py      # Scikit-Learn equivalent pipeline
│   └── utils.py                 # Models, metrics, plotting helpers
├── tests/
│   └── test_optimization.py     # Unit tests for all components
├── output/
│   ├── optimization_results.csv
│   ├── optimization_results.json
│   ├── validation_curves/       # DT vs RF curve, Regularization path
│   └── conf_matrices/           # Confusion matrix PNG plots
└── README.md
```

## Run Optimization Pipeline

```bash
python task_3/src/run_optimization.py
```

## Run Tests

```bash
python -m pytest -v task_3/tests
```
