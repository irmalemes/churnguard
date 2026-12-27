from urllib.request import urlretrieve

from src.data_loader import (
    DATA_PATH,
    load_data,
    validate_data,
)


DATA_URL = (
    "https://raw.githubusercontent.com/"
    "IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


def download_dataset():

    if DATA_PATH.exists():

        validate_data(load_data(DATA_PATH))

        print("Dataset already exists and is valid.")

        return

    DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = DATA_PATH.with_suffix(".tmp")

    try:

        urlretrieve(
            DATA_URL,
            temporary_path,
        )

        validate_data(
            load_data(temporary_path)
        )

        temporary_path.replace(DATA_PATH)

        print(f"Dataset downloaded to: {DATA_PATH}")

    finally:

        temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    download_dataset()