"""
Modular data preprocessing pipeline for the Titanic dataset.
Provides functions for cleaning, handling missing values, feature engineering, and feature encoding.
Uses only Pandas and Numpy to remain compatible with strict security environments.
"""

import os
import pandas as pd
import numpy as np


def load_data(file_path: str) -> pd.DataFrame:
    """Loads a CSV dataset into a Pandas DataFrame."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    return pd.read_csv(file_path)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handles missing values in the Titanic dataset.
    - Imputes 'Embarked' with the mode.
    - Imputes 'Fare' with the median.
    - Imputes 'Age' based on passenger titles (Median age of respective title).
    """
    df = df.copy()

    # 1. Impute Embarked with the mode
    mode_embarked = df["Embarked"].mode()[0]
    df["Embarked"] = df["Embarked"].fillna(mode_embarked)

    # 2. Impute Fare with the median
    median_fare = df["Fare"].median()
    df["Fare"] = df["Fare"].fillna(median_fare)

    # 3. Feature engineering: Extract Title from Name to help with Age imputation
    # Name format: "Last, Title. First"
    df["Title"] = df["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)

    # Map rare titles to common ones
    title_mapping = {
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
        "Lady": "Rare",
        "Countess": "Rare",
        "Capt": "Rare",
        "Col": "Rare",
        "Don": "Rare",
        "Dr": "Rare",
        "Major": "Rare",
        "Rev": "Rare",
        "Sir": "Rare",
        "Jonkheer": "Rare",
        "Don": "Rare",
    }
    df["Title"] = df["Title"].replace(title_mapping)
    df["Title"] = df["Title"].fillna("Mr")  # Default fallback

    # Impute Age using the median age of the passenger's Title
    title_median_ages = df.groupby("Title")["Age"].median()
    df["Age"] = df.apply(
        lambda row: title_median_ages[row["Title"]] if pd.isnull(row["Age"]) else row["Age"],
        axis=1,
    )

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs feature engineering:
    - Creates 'FamilySize' (SibSp + Parch + 1).
    - Creates 'IsAlone' (1 if FamilySize == 1, else 0).
    - Creates 'HasCabin' (1 if Cabin is not null, else 0).
    """
    df = df.copy()

    # Create FamilySize
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    # Create IsAlone
    df["IsAlone"] = np.where(df["FamilySize"] == 1, 1, 0)

    # Create HasCabin (Cabin has 77% missing values, making binary is better than dropping or imputing text)
    df["HasCabin"] = np.where(df["Cabin"].notna(), 1, 0)

    return df


def encode_and_scale(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encodes categorical features and scales numerical features.
    - One-hot encodes 'Sex', 'Embarked', and 'Title'.
    - Standard scales 'Age', 'Fare', and 'FamilySize' (z-score normalization).
    - Drops unnecessary columns.
    """
    df = df.copy()

    # Drop columns that are no longer needed or too unique
    cols_to_drop = ["PassengerId", "Name", "Ticket", "Cabin"]
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])

    # One-hot encoding for categorical features
    categorical_cols = ["Sex", "Embarked", "Title"]
    # Filter to only existing columns
    categorical_cols = [col for col in categorical_cols if col in df.columns]
    
    # We use pd.get_dummies for clean DataFrame representation
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)

    # Scale numeric columns (standard scaling: (x - mean) / std)
    numeric_cols = ["Age", "Fare", "FamilySize"]
    for col in numeric_cols:
        if col in df.columns:
            mean_val = df[col].mean()
            std_val = df[col].std()
            if std_val > 0:
                df[col] = (df[col] - mean_val) / std_val
            else:
                df[col] = 0.0

    return df


def preprocess_pipeline(input_path: str, output_path: str) -> pd.DataFrame:
    """Runs the complete preprocessing pipeline from raw CSV to cleaned CSV."""
    # 1. Load data
    df = load_data(input_path)
    
    # 2. Handle missing values
    df_clean = handle_missing_values(df)
    
    # 3. Engineer features
    df_engineered = engineer_features(df_clean)
    
    # 4. Encode & scale
    df_preprocessed = encode_and_scale(df_engineered)
    
    # Save the preprocessed data
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_preprocessed.to_csv(output_path, index=False)
    print(f"Preprocessed dataset saved to: {output_path}")
    
    return df_preprocessed


if __name__ == "__main__":
    # Test execution
    raw_path = os.path.join("task_1", "data", "raw", "titanic.csv")
    processed_path = os.path.join("task_1", "data", "processed", "titanic_preprocessed.csv")
    
    if os.path.exists(raw_path):
        preprocess_pipeline(raw_path, processed_path)
    else:
        print(f"Raw data file not found at: {raw_path}")
