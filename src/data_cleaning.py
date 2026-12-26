import pandas as pd

from src.data_loader import (
    PROJECT_ROOT,
    load_data,
    validate_data,
)


PROCESSED_PATH = (
    PROJECT_ROOT / "data" / "processed" / "telco_cleaned.csv"
)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and validate the customer churn dataset
    without modifying the original data.
    """
    validate_data(df)

    df = df.copy()

    # Convert TotalCharges into a numerical feature
    total_charges = (
        df["TotalCharges"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )

    df["TotalCharges"] = pd.to_numeric(
        total_charges,
        errors="raise",
    )

    # Handle customers with no billing history
    missing_charges = df["TotalCharges"].isna()

    unexpected_missing = (
        missing_charges & df["tenure"].ne(0)
    )

    if unexpected_missing.any():
        raise ValueError(
            "Missing TotalCharges for customers "
            "with non-zero tenure."
        )

    df.loc[missing_charges, "TotalCharges"] = 0.0

    # Encode the binary target variable
    df["Churn"] = (
        df["Churn"]
        .map({"Yes": 1, "No": 0})
        .astype("int8")
    )

    # Validate numerical features
    numerical_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ]

    if df[numerical_columns].lt(0).any().any():
        raise ValueError("Negative numerical values detected.")

    if df.isna().any().any():
        raise ValueError("Missing values remain after cleaning.")

    return df


def save_cleaned_data(df: pd.DataFrame) -> None:
    """
    Save cleaned data to the processed data directory.
    """
    PROCESSED_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(PROCESSED_PATH, index=False)


if __name__ == "__main__":
    raw_data = load_data()
    cleaned_data = clean_data(raw_data)

    save_cleaned_data(cleaned_data)

    print("Data cleaning completed successfully.")

    print(f"\nOriginal shape: {raw_data.shape}")
    print(f"Cleaned shape: {cleaned_data.shape}")

    print(
        f"\nMissing values: "
        f"{cleaned_data.isna().sum().sum()}"
    )

    print("\nTarget distribution:")
    print(cleaned_data["Churn"].value_counts())

    print("\nData types:")
    print(cleaned_data.dtypes)

    print(f"\nSaved to: {PROCESSED_PATH}")