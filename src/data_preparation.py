"""
Task 1: Data Preparation & Preprocessing Pipeline
SaiKet Systems Data Science Internship — Customer Churn Analysis and Prediction
Author: Ganesh Kailas Jarhad
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "dataset" / "Telco-Customer-Churn.csv"
CLEANED_DATA_PATH = PROJECT_ROOT / "dataset" / "telco_churn_cleaned.csv"
TRAIN_DATA_PATH = PROJECT_ROOT / "dataset" / "train_data.csv"
TEST_DATA_PATH = PROJECT_ROOT / "dataset" / "test_data.csv"
PIPELINE_PATH = PROJECT_ROOT / "models" / "preprocessing_pipeline.joblib"
QUALITY_REPORT_PATH = PROJECT_ROOT / "reports" / "01_data_quality_summary.md"
METADATA_PATH = PROJECT_ROOT / "models" / "data_metadata.json"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_PASSTHROUGH = ["SeniorCitizen"]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw IBM Telco Customer Churn CSV dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {path}")
    return pd.read_csv(path)


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Clean raw dataset:
    - Strip whitespace from string columns
    - Convert TotalCharges from object to float64
    - Handle blank TotalCharges where tenure == 0
    - Remove exact duplicate rows if any
    - Encode target Churn ('Yes' -> 1, 'No' -> 0)
    Returns cleaned DataFrame and a dictionary of data quality metrics.
    """
    df_clean = df.copy()
    initial_rows, initial_cols = df_clean.shape

    # Strip leading/trailing whitespace in object columns
    obj_cols = df_clean.select_dtypes(include="object").columns
    for col in obj_cols:
        df_clean[col] = df_clean[col].str.strip()

    # Check duplicates
    duplicate_count = int(df_clean.duplicated().sum())
    duplicate_id_count = int(df_clean["customerID"].duplicated().sum())
    if duplicate_count > 0:
        df_clean = df_clean.drop_duplicates().reset_index(drop=True)

    # Convert TotalCharges to numeric; blank strings become NaN
    df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce")
    total_charges_nulls = int(df_clean["TotalCharges"].isna().sum())
    null_tenure_values = df_clean.loc[df_clean["TotalCharges"].isna(), "tenure"].unique().tolist()

    # Domain-consistent imputation: customers with tenure == 0 have 0.0 total charges
    df_clean.loc[df_clean["TotalCharges"].isna() & (df_clean["tenure"] == 0), "TotalCharges"] = 0.0
    if df_clean["TotalCharges"].isna().sum() > 0:
        df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(df_clean["TotalCharges"].median())

    # Encode target variable
    df_clean["ChurnBinary"] = df_clean["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    # Check remaining nulls
    remaining_nulls = int(df_clean.isna().sum().sum())

    stats = {
        "initial_rows": int(initial_rows),
        "initial_cols": int(initial_cols),
        "final_rows": int(df_clean.shape[0]),
        "final_cols": int(df_clean.shape[1]),
        "duplicate_rows": duplicate_count,
        "duplicate_customer_ids": duplicate_id_count,
        "total_charges_blank_count": total_charges_nulls,
        "total_charges_blank_tenures": null_tenure_values,
        "remaining_nulls": remaining_nulls,
        "churn_yes_count": int((df_clean["ChurnBinary"] == 1).sum()),
        "churn_no_count": int((df_clean["ChurnBinary"] == 0).sum()),
        "churn_rate_pct": round(float(df_clean["ChurnBinary"].mean() * 100), 2),
    }
    return df_clean, stats


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric scaling and one-hot encoding."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_PASSTHROUGH),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def run_data_preparation() -> dict:
    """Execute full Task 1 pipeline: load, clean, split, fit preprocessor on train only, and save artifacts."""
    df_raw = load_raw_data()
    df_clean, stats = clean_dataset(df_raw)

    # Save cleaned dataset (with customerID and Churn/ChurnBinary for EDA & Segmentation)
    df_clean.to_csv(CLEANED_DATA_PATH, index=False)

    # Prepare features (exclude customerID, Churn, ChurnBinary) and target
    feature_cols = NUMERIC_FEATURES + BINARY_PASSTHROUGH + CATEGORICAL_FEATURES
    X = df_clean[feature_cols].copy()
    y = df_clean["ChurnBinary"].copy()

    # Stratified 80/20 split BEFORE fitting preprocessor to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    # Extract transformed feature names
    ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = ohe.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    transformed_feature_names = NUMERIC_FEATURES + BINARY_PASSTHROUGH + cat_feature_names

    # Save train and test splits (untransformed + target) for reproducibility
    train_df = X_train.copy()
    train_df["ChurnBinary"] = y_train
    test_df = X_test.copy()
    test_df["ChurnBinary"] = y_test
    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    test_df.to_csv(TEST_DATA_PATH, index=False)

    # Save fitted preprocessor
    joblib.dump(preprocessor, PIPELINE_PATH)

    # Update stats with split info
    stats.update(
        {
            "train_rows": int(X_train.shape[0]),
            "test_rows": int(X_test.shape[0]),
            "train_churn_rate_pct": round(float(y_train.mean() * 100), 2),
            "test_churn_rate_pct": round(float(y_test.mean() * 100), 2),
            "raw_feature_count": len(feature_cols),
            "transformed_feature_count": len(transformed_feature_names),
            "transformed_feature_names": transformed_feature_names,
        }
    )

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    # Write Data Quality Summary Markdown Report
    report_lines = [
        "# Task 1: Data Quality & Preparation Summary",
        "",
        "**Dataset:** IBM Telco Customer Churn (`dataset/Telco-Customer-Churn.csv`)  ",
        f"**Initial Dimensions:** {stats['initial_rows']} rows × {stats['initial_cols']} columns  ",
        f"**Cleaned Dimensions:** {stats['final_rows']} rows × {stats['final_cols']} columns (includes `ChurnBinary` target)  ",
        "",
        "## 1. Data Quality Findings",
        f"- **Exact Duplicate Rows:** {stats['duplicate_rows']}",
        f"- **Duplicate Customer IDs:** {stats['duplicate_customer_ids']}",
        f"- **Invalid / Blank `TotalCharges` Entries:** {stats['total_charges_blank_count']} rows (all had `tenure` in {stats['total_charges_blank_tenures']}).",
        "  - *Resolution:* Converted `TotalCharges` from `object` to `float64` and imputed the 11 zero-tenure rows with `0.0`.",
        f"- **Remaining Missing Values:** {stats['remaining_nulls']}",
        "",
        "## 2. Target Variable Distribution",
        f"- **Retained (`Churn = No`, `0`):** {stats['churn_no_count']} ({100 - stats['churn_rate_pct']:.2f}%)",
        f"- **Churned (`Churn = Yes`, `1`):** {stats['churn_yes_count']} ({stats['churn_rate_pct']:.2f}%)",
        "",
        "## 3. Train-Test Split & Leakage Prevention",
        f"- **Split Strategy:** Stratified 80% Train / 20% Test (`random_state=42`).",
        f"- **Training Set:** {stats['train_rows']} rows (Churn rate: {stats['train_churn_rate_pct']}%)",
        f"- **Testing Set:** {stats['test_rows']} rows (Churn rate: {stats['test_churn_rate_pct']}%)",
        "- **Leakage Prevention:** `StandardScaler` and `OneHotEncoder` inside `ColumnTransformer` were fitted **only on `X_train`** and then applied to `X_test`.",
        f"- **Transformed Feature Count:** {stats['transformed_feature_count']} numerical features (from {stats['raw_feature_count']} raw predictors).",
        "",
        "## 4. Saved Artifacts",
        "- Cleaned dataset: `dataset/telco_churn_cleaned.csv`",
        "- Train/Test splits: `dataset/train_data.csv`, `dataset/test_data.csv`",
        "- Fitted preprocessing pipeline: `models/preprocessing_pipeline.joblib`",
        "- Metadata JSON: `models/data_metadata.json`",
    ]
    QUALITY_REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    print("Task 1 completed successfully.")
    print(f"Train shape (transformed): {X_train_transformed.shape}, Test shape (transformed): {X_test_transformed.shape}")
    return stats


if __name__ == "__main__":
    run_data_preparation()
