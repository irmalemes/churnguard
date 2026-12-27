import pandas as pd
import pytest

from src.data_cleaning import clean_data
from src.data_split import split_data


def test_clean_data_handles_empty_total_charges():

    raw = pd.DataFrame({
        "customerID": ["C001", "C002"],
        "tenure": [0, 12],
        "MonthlyCharges": [25.0, 50.0],
        "TotalCharges": [" ", "600.0"],
        "Churn": ["No", "Yes"],
    })

    cleaned = clean_data(raw)

    assert len(cleaned) == 2

    assert cleaned.iloc[0]["TotalCharges"] == 0.0

    assert cleaned.iloc[1]["TotalCharges"] == 600.0

    assert cleaned["Churn"].tolist() == [0, 1]

    assert cleaned.isna().sum().sum() == 0

    # The original dataset remains unchanged.
    assert raw.iloc[0]["TotalCharges"] == " "


def test_unexpected_missing_charges_are_rejected():

    raw = pd.DataFrame({
        "customerID": ["C001"],
        "tenure": [12],
        "MonthlyCharges": [50.0],
        "TotalCharges": [" "],
        "Churn": ["Yes"],
    })

    with pytest.raises(ValueError):

        clean_data(raw)


def test_train_test_split_has_no_customer_overlap():

    df = pd.DataFrame({
        "customerID": [
            f"C{i:03d}" for i in range(100)
        ],
        "Churn": [0, 1] * 50,
    })

    train, test = split_data(df)

    assert len(train) == 80
    assert len(test) == 20

    assert set(train["customerID"]).isdisjoint(
        set(test["customerID"])
    )

    assert train["Churn"].mean() == 0.5
    assert test["Churn"].mean() == 0.5