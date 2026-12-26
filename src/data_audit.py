from src.data_loader import load_data, validate_data


def audit_data() -> None:
    df = load_data()
    validate_data(df)

    print("=" * 50)
    print("DATA QUALITY REPORT")
    print("=" * 50)

    print("\nDATASET SHAPE:")
    print(df.shape)

    print("\nDATA TYPES:")
    print(df.dtypes)

    print("\nMISSING VALUES:")
    print(df.isna().sum())

    print("\nDUPLICATE ROWS:")
    print(df.duplicated().sum())

    print("\nEMPTY STRING VALUES:")

    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:
        empty_count = df[column].str.strip().eq("").sum()

        if empty_count > 0:
            print(f"{column}: {empty_count}")

    print("\nNUMERICAL SUMMARY:")
    print(df.describe())

    print("\nCATEGORICAL VALUES:")

    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:
        if column not in ["customerID", "TotalCharges"]:
            print(f"\n{column}:")
            print(df[column].value_counts())


if __name__ == "__main__":
    audit_data()