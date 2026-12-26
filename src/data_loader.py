from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco_churn.csv"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """
    Load the raw Telco Customer Churn dataset.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("The dataset is empty.")

    return df


def validate_data(df: pd.DataFrame) -> None:
    """
    Validate essential dataset requirements.
    """
    required_columns = {
        "customerID",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if not df["Churn"].isin(["Yes", "No"]).all():
        raise ValueError("Invalid values in target column.")

    if df["customerID"].isna().any():
        raise ValueError("Missing customer IDs detected.")

    if not df["customerID"].is_unique:
        raise ValueError("Duplicate customer IDs detected.")


if __name__ == "__main__":
    data = load_data()
    validate_data(data)

    print("Dataset loaded and validated successfully.")
    print(f"Rows: {data.shape[0]}")
    print(f"Columns: {data.shape[1]}")

    print("\nFirst five rows:")
    print(data.head())

    print("\nTarget distribution:")
    print(data["Churn"].value_counts())