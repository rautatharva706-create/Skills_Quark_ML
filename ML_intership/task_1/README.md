# Task 1: EDA & Preprocessing

This project performs a comprehensive **Exploratory Data Analysis (EDA)** and data preprocessing on the classic **Titanic Dataset** using Pandas and Numpy. The goal is to clean the dataset, handle missing values, and perform feature encoding and scaling to prepare the data for machine learning modeling.

## Project Structure

```text
task_1/
├── data/
│   ├── raw/
│   │   └── titanic.csv                  # Original downloaded Titanic dataset
│   └── processed/
│       └── titanic_preprocessed.csv     # Cleaned, engineered, and encoded dataset
├── notebooks/
│   └── 01_eda_and_preprocessing.ipynb   # Interactive EDA & preprocessing walk-through
├── src/
│   └── data_preprocessing.py            # Modular, reusable preprocessing functions
└── requirements.txt                     # Python packages required for the project
```

## Features Preprocessed
1. **Handling Missing Values**:
   - `Embarked`: Imputed with mode ('S').
   - `Fare`: Imputed with median.
   - `Age`: Imputed based on the median age of the passenger's **Title** (e.g. Master, Mr, Miss, Mrs, etc.) for high accuracy.
2. **Feature Engineering**:
   - `FamilySize`: Created from `SibSp` + `Parch` + 1.
   - `IsAlone`: Binary flag (1 if FamilySize is 1, else 0).
   - `HasCabin`: Binary flag indicating cabin availability (1 if Cabin is present, else 0) to preserve cabin info without high missing rate issues.
3. **Categorical Encoding**:
   - One-hot encoded `Sex`, `Embarked`, and passenger `Title` using `pd.get_dummies`.
4. **Numerical Scaling**:
   - Scaled numerical features `Age`, `Fare`, and `FamilySize` using Z-score standardization.
5. **Dimensionality Reduction**:
   - Dropped low-importance/high-cardinality unique columns (`PassengerId`, `Name`, `Ticket`, `Cabin`).

## Getting Started

### Prerequisites
Make sure Python is installed on your system. We use a virtual environment at the workspace root containing the required libraries.

### Setup and Running the Pipeline
To run the preprocessing script and generate the output dataset, run the following command from the workspace root:

```bash
# Activate your virtual environment and run:
.venv/Scripts/python.exe task_1/src/data_preprocessing.py
```

This will load `task_1/data/raw/titanic.csv` and generate the preprocessed file at `task_1/data/processed/titanic_preprocessed.csv`.

### Running the Notebook
You can open the workspace in **VS Code** and run the interactive Jupyter Notebook at:
`task_1/notebooks/01_eda_and_preprocessing.ipynb`
This notebook contains detailed visualizations showing distribution plots, count plots for survival correlations, and the correlation heatmap of the final preprocessed dataset.
