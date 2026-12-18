"""
Streamlit dashboard and risk simulator for 2025 Saudi airport congestion.

Provides interactive sidebar filters, KPI cards, monthly flight trend and top
airport charts, and a high-congestion risk simulator powered by the saved
classification pipeline.
"""

from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st 

FEATURES_PATH = Path("data/processed/airport_operations_features.csv")
MODEL_PATH = Path("models/best_congestion_model.joblib")

st.set_page_config(
    page_title="Saudi Aviation Operational Load & Congestion Risk",
    layout="wide",
)

@st.cache_data
def load_data() -> pd.DataFrame:
    """
    Load the engineered airport dataset with Streamlit data caching.

    Args:
        None.

    Returns:
        pd.DataFrame: Engineered dataset read from ``FEATURES_PATH``.
    """
    return pd.read_csv(FEATURES_PATH)

@st.cache_resource
def load_model():
    """
    Load the serialized congestion risk model if present on disk.

    Args:
        None.

    Returns:
        object or None: Loaded model pipeline if ``MODEL_PATH`` exists, else
            ``None``.
    """
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None

def main() -> None:
    """
    Render the Streamlit dashboard, filters, charts, and risk simulator.

    Args:
        None.

    Returns:
        None: Renders the Streamlit UI in the active session. 
    """
    with st.container(border=True):
        st.title("Saudi Aviation Operational Load & Congestion Risk (2025)")
        st.caption(
            "Exploratory traffic analysis and proxy high-congestion risk scoring based on 2025 monthly airport records."
        )

    if not FEATURES_PATH.exists():
        st.error(
            "Missing data/processed/airport_operations_features.csv. Run src/build_features.py first."
        )
        return

    df = load_data()
    model = load_model()

    # Sidebar filters
    st.sidebar.header("Filters")
    months = ["All"] + (
        df.sort_values("Month_Num")["Month"].dropna().unique().tolist()
    )
    airports = ["All"] + sorted(df["Airport"].dropna().unique().tolist())
    dom_int_opts = ["All"] + sorted(df["DOM/INT"].dropna().unique().tolist())

    selected_month = st.sidebar.selectbox("Month", months)
    selected_airport = st.sidebar.selectbox("Airport", airports)
    selected_dom_int = st.sidebar.selectbox("DOM/INT", dom_int_opts)

    filtered = df.copy()
    if selected_month != "All":
        filtered = filtered[filtered["Month"] == selected_month]
    if selected_airport != "All":
        filtered = filtered[filtered["Airport"] == selected_airport]
    if selected_dom_int != "All":
        filtered = filtered[filtered["DOM/INT"] == selected_dom_int]

    
    # KPI summary
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Records", f"{len(filtered):,}")
    col2.metric("Total Flights", f"{int(filtered['Flights'].fillna(0).sum()):,}")
    col3.metric("Total Passengers", f"{int(filtered['Passengers'].fillna(0).sum()):,}")
    avg_pax_flight = filtered["Pax_Per_Flight"].mean()
    col4.metric(
        "Avg Pax / Flight",
        f"{avg_pax_flight:.1f}" if pd.notna(avg_pax_flight) else "N/A",
    )

    st.divider()

    # Monthly trend chart
    with st.container(border=True):
        st.subheader("Monthly Flights Trend (2025)")
        monthly_df = (
            filtered.groupby(["Month_Num", "Month"], as_index=False)["Flights"]
            .sum()
            .sort_values("Month_Num")
            .set_index("Month")["Flights"]
        )
        st.line_chart(monthly_df)

    # Top airports chart
    with st.container(border=True):
        st.subheader("Top Airports by Flights")
        top_airports_df = (
            filtered.groupby("Airport", as_index=False)["Flights"]
            .sum()
            .sort_values("Flights", ascending=False)
            .head(10)
            .set_index("Airport")["Flights"]
        )
        st.bar_chart(top_airports_df)

    # Interactive risk simulator
    st.divider()
    with st.container(border=True):
        st.subheader("High-Congestion Risk Simulator")
        st.write(
            "Proxy target definition: high passenger density per flight (>= 75th percentile, 166.37 pax/flight)."
        )

        if model is None:
            st.info(
                "Trained model not found at models/best_congestion_model.joblib. Run src/train_model.py first."
            )
            return

        c1, c2, c3 = st.columns(3)
        sim_month_num = c1.slider("Month_Num", min_value=1, max_value=12, value=12)
        sim_airport = c2.selectbox(
            "Sim Airport", sorted(df["Airport"].dropna().unique().tolist())
        )
        sim_dest = c3.selectbox(
            "Sim Destination", sorted(df["Destinations"].dropna().unique().tolist())
        )

        c4, c5, c6 = st.columns(3)
        sim_dom_int = c4.selectbox("Sim DOM/INT", ["International", "Domestic"])
        sim_arr_dep = c5.selectbox("Sim Arrival/Departure", ["A", "D"])
        sim_flights = c6.number_input("Flights", min_value=1, max_value=5000, value=60)

        # Approximate context features from dataset reference statistics
        airport_month_mask = (df["Airport"] == sim_airport) & (
            df["Month_Num"] == sim_month_num
        )
        base_airport_month_flights = int(df.loc[airport_month_mask, "Flights"].sum())
        sim_airport_month_flights = max(base_airport_month_flights, int(sim_flights))
        sim_airport_flight_share = float(sim_flights) / float(sim_airport_month_flights)

        monthly_totals = df.groupby("Month_Num")["Flights"].sum()
        avg_month_flights = float(monthly_totals.mean()) if len(monthly_totals) > 0 else 1.0
        sim_month_total = float(monthly_totals.get(sim_month_num, avg_month_flights))
        sim_seasonality = sim_month_total / avg_month_flights

        input_row = pd.DataFrame(
            [
                {
                    "Month_Num": sim_month_num,
                    "Flights": sim_flights,
                    "Is_International": 1 if sim_dom_int == "International" else 0,
                    "Is_Arrival": 1 if sim_arr_dep == "A" else 0,
                    "Is_Known_Destination": 1 if sim_dest != "Unknown" else 0,
                    "Airport_Month_Flights": sim_airport_month_flights,
                    "Airport_Flight_Share": sim_airport_flight_share,
                    "Month_Seasonality_Index": sim_seasonality,
                    "Airport": sim_airport,
                    "Destinations": sim_dest,
                    "DOM/INT": sim_dom_int,
                    "Arrival/Departure": sim_arr_dep,
                }
            ]
        )

        if st.button("Predict High-Congestion Risk"):
            prob = float(model.predict_proba(input_row)[0, 1])
            pred = int(prob >= 0.5)
            st.metric("Predicted High-Congestion Probability", f"{prob * 100:.1f}%")
            if pred == 1:
                st.warning(
                    "High Congestion Risk (Class 1): Expected high passenger-to-flight density."
                )
            else:
                st.success(
                    "Normal Load (Class 0): Expected moderate or lower passenger-to-flight density."
                )

if __name__ == "__main__":
    main()
