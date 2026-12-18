"""
Clean and standardize raw 2025 Saudi airport operational records.

Removes BOM and whitespace artifacts from column names, normalizes text
fields, parses numeric flight and passenger counts, maps month names to
chronological numbers, and saves the cleaned dataset to disk.
"""

from pathlib import Path
import pandas as pd 

RAW_DATA_PATH = Path("data/raw/cargo2025.csv")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DATA_PATH = PROCESSED_DIR / "airport_operations_clean.csv"


def clean_airport_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw airport records and normalize categorical and numeric columns.

    Args:
        df (pd.DataFrame): Raw airport dataset containing month, airport,
            destination, flight, passenger, and year columns.

    Returns:
        pd.DataFrame: Cleaned dataframe with standardized column names,
            nullable numeric types, and a ``Month_Num`` ordering column.
    """

    cleaned = df.copy()

    # Standardize column names (remove BOM and leading/trailing spaces)
    cleaned.columns = cleaned.columns.str.replace("\ufeff", "", regex=False).str.strip()

    # Clean categorical string columns
    cat_cols = ["Month", "Airport", "Destinations", "DOM/INT", "Arrival/Departure"]
    for col in cat_cols:
        cleaned[col] = cleaned[col].astype(str).str.strip()
        cleaned.loc[cleaned[col].isin(["nan", "NaN", "None", ""]), col] = pd.NA

    # Fill missing Destinations explicitly with 'Unknown' to retain flight/passenger records
    cleaned["Destinations"] = cleaned["Destinations"].fillna("Unknown")

    # Clean and convert Flights and Passengers to numeric
    for num_col in ["Flights", "Passengers"]:
        series = (
            cleaned[num_col]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        series = series.replace({"-": pd.NA, "": pd.NA})
        cleaned[num_col] = pd.to_numeric(series, errors="coerce").astype("Int64")

    # Ensure Year is integer
    cleaned["Year"] = pd.to_numeric(cleaned["Year"], errors="coerce").astype("Int64")

    # Add ordered month number (1..12) for chronological sorting
    month_order = {
        "January": 1,
        "February": 2,
        "March": 3,
        "April": 4,
        "May": 5,
        "June": 6,
        "July": 7,
        "August": 8,
        "September": 9,
        "October": 10,
        "November": 11,
        "December": 12,
    }
    cleaned["Month_Num"] = cleaned["Month"].map(month_order).astype("Int64")

    return cleaned

def main() -> None:
    """
    Load raw CSV data, clean records, save output, and print summary logs.

    Args:
        None.

    Returns:
        None: Writes the cleaned dataset to ``PROCESSED_DATA_PATH``.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(RAW_DATA_PATH, encoding="utf-8-sig")
    df_clean = clean_airport_data(df_raw)

    df_clean.to_csv(PROCESSED_DATA_PATH, index=False)

    print("Saved cleaned dataset to:", PROCESSED_DATA_PATH)
    print("Shape:", df_clean.shape)
    print("\nData types:\n", df_clean.dtypes)
    print("\nMissing values after cleaning:\n", df_clean.isna().sum())
    print("\nSample cleaned rows:\n", df_clean.head(5))

if __name__ == "__main__":
    main()
