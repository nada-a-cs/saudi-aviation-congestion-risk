"""
Build operational and congestion-risk features for 2025 airport records.

Creates binary indicators, airport-month flight totals and shares, a monthly
seasonality index, passenger density per flight (``Pax_Per_Flight``), and the
binary ``High_Congestion_Risk`` target based on the 75th percentile threshold.
"""

from pathlib import Path
import numpy as np
import pandas as pd

INPUT_PATH = Path("data/processed/airport_operations_clean.csv")
OUTPUT_PATH = Path("data/processed/airport_operations_features.csv")

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer traffic, seasonality, and congestion risk features from cleaned data.

    Args:
        df (pd.DataFrame): Cleaned airport dataframe containing flight,
            passenger, and month columns.

    Returns:
        pd.DataFrame: Dataframe sorted chronologically with engineered features
            and the ``High_Congestion_Risk`` target column.
    """
    feat = df.copy()

    # Ensure chronological order
    feat = feat.sort_values(["Month_Num", "Airport", "DOM/INT", "Arrival/Departure"]).reset_index(drop=True)

    # Binary operational flags
    feat["Is_International"] = (feat["DOM/INT"] == "International").astype("Int64")
    feat["Is_Arrival"] = (feat["Arrival/Departure"] == "A").astype("Int64")
    feat["Is_Known_Destination"] = (feat["Destinations"] != "Unknown").astype("Int64")

    # Airport-month volume and relative share
    airport_month_flights = feat.groupby(["Airport", "Month_Num"])["Flights"].transform("sum")
    feat["Airport_Month_Flights"] = airport_month_flights.astype("Int64")
    feat["Airport_Flight_Share"] = np.where(
        feat["Airport_Month_Flights"] > 0,
        feat["Flights"] / feat["Airport_Month_Flights"],
        np.nan,
    )
    
    # Monthly seasonality index across 2025
    monthly_total_flights = feat.groupby("Month_Num")["Flights"].transform("sum")
    avg_monthly_flights = monthly_total_flights.mean()
    feat["Month_Seasonality_Index"] = monthly_total_flights / avg_monthly_flights

    # Passenger density per flight (missing when Passengers is missing)
    feat["Pax_Per_Flight"] = np.where(
        feat["Passengers"].notna() & (feat["Flights"] > 0),
        feat["Passengers"] / feat["Flights"],
        np.nan,
    )
    
    # Target: High_Congestion_Risk (top quartile of Pax_Per_Flight among valid passenger records)
    valid_pax_density = feat["Pax_Per_Flight"].dropna()
    q75_threshold = valid_pax_density.quantile(0.75)

    feat["High_Congestion_Risk"] = np.where(
        feat["Pax_Per_Flight"].notna(),
        (feat["Pax_Per_Flight"] >= q75_threshold).astype(float),
        np.nan,
    )
    feat["High_Congestion_Risk"] = feat["High_Congestion_Risk"].astype("Int64")

    return feat

def main() -> None:
    """
    Load cleaned data, build features, save output, and print target stats.
    
    Args:
            None.
    
        Returns:
            None:
    """
    df = pd.read_csv(INPUT_PATH)
    df_feat = build_features(df)
    df_feat.to_csv(OUTPUT_PATH, index=False)

    valid_target = df_feat["High_Congestion_Risk"].dropna()
    q75_val = df_feat["Pax_Per_Flight"].dropna().quantile(0.75)

    print("Saved feature dataset to:", OUTPUT_PATH)
    print("Shape:", df_feat.shape)
    print(f"Pax_Per_Flight 75th percentile threshold: {q75_val:.2f}")
    print("Target non-null rows:", len(valid_target))
    print("High_Congestion_Risk distribution:\n", valid_target.value_counts())
    print("\nMissing values in key engineered columns:\n", df_feat[["Pax_Per_Flight", "High_Congestion_Risk"]].isna().sum())

if __name__ == "__main__" :
    main()
