"""
Generate exploratory data analysis summaries and plots for 2025 airport data.

Computes numeric summaries, monthly flight and passenger trends, top airports
by flight volume, and operational breakdowns by ``DOM/INT`` and
``Arrival/Departure``, saving charts to the figures directory.
"""

from pathlib import Path
import matplotlib.pyplot as plt 
import pandas as pd

DATA_PATH = Path("data/processed/airport_operations_clean.csv")
FIGURES_DIR = Path("reports/figures")

def main() -> None:
    """
    Run 2025 exploratory analysis, print summary tables, and save figures.
    
    Args:
        None.

    Returns:
        None: Saves trend and top-airport charts under ``FIGURES_DIR``.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    print("Shape:", df.shape)
    print("\nNumeric summary:\n", df[["Flights", "Passengers"]].describe())

    # 1. Monthly trend (1..12)
    monthly = (
        df.groupby(["Month_Num", "Month"], as_index=False)
        .agg(
            total_flights=("Flights", "sum"),
            total_passengers=("Passengers", "sum"),
            missing_passengers_rows=("Passengers", lambda s: s.isna().sum()),
            records=("Flights", "count"),
        )
        .sort_values("Month_Num")
    )
    print("\nMonthly summary:\n", monthly.to_string(index=False))

    # 2. Top 10 airports by total flights
    top_airports = (
        df.groupby("Airport", as_index=False)
        .agg(
            total_flights=("Flights", "sum"),
            total_passengers=("Passengers", "sum"),
            missing_passengers_rows=("Passengers", lambda s: s.isna().sum()),
        )
        .sort_values("total_flights", ascending=False)
    )
    print("\nTop 10 airports by flights:\n", top_airports.head(10).to_string(index=False))

    # 3. Breakdown by DOM/INT and Arrival/Departure
    ops_breakdown = (
        df.groupby(["DOM/INT", "Arrival/Departure"], as_index=False)
        .agg(
            total_flights=("Flights", "sum"),
            total_passengers=("Passengers", "sum"),
            records=("Flights", "count"),
        )
    )
    print("\nDOM/INT & Arrival/Departure breakdown:\n", ops_breakdown.to_string(index=False))

    # Plot 1: Monthly flights & passengers
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(monthly["Month_Num"], monthly["total_flights"], marker="o")
    axes[0].set_title("Total Flights by Month (2025)")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Flights")
    axes[0].set_xticks(range(1, 13))
    axes[0].set_xticklabels(monthly["Month"], rotation=45, ha="right")

    axes[1].plot(monthly["Month_Num"], monthly["total_passengers"], marker="s", color="tab:orange")
    axes[1].set_title("Total Passengers by Month (2025)")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Passengers")
    axes[1].set_xticks(range(1, 13))
    axes[1].set_xticklabels(monthly["Month"], rotation=45, ha="right")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "monthly_trends_2025.png", dpi=150)
    plt.close()

    # Plot 2: Top 10 airports by flights
    top10 = top_airports.head(10).iloc[::-1]
    plt.figure(figsize=(10, 5))
    plt.barh(top10["Airport"], top10["total_flights"])
    plt.title("Top 10 Airports by Total Flights (2025)")
    plt.xlabel("Total Flights")
    plt.ylabel("Airport")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "top10_airports_flights.png", dpi=150)
    plt.close()

    print("\nSaved figures to:", FIGURES_DIR)

if __name__ == "__main__":
    main()
