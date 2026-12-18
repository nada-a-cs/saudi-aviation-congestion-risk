# Saudi Aviation Operational Load & Congestion Risk (2025)

End-to-end data cleaning, exploratory data analysis (EDA), feature engineering, machine learning modeling, and an interactive Streamlit web application analyzing monthly airport operations across Saudi Arabia in 2025.

## Dataset Overview
- **Source & Scope:** 2025 monthly aviation operations records (`21,134` rows, `29` airports, `979,801` total flights, and `140,975,595` recorded passengers across non-missing passenger rows).
- **Data Quality & Cleaning:**
  - Standardized column names and data types (`Int64` for `Flights`, `Passengers`, `Year`, and derived `Month_Num` 1–12).
  - Converted `3,216` missing/`"-"` entries in `Passengers` to `pd.NA` (`Int64`) rather than treating missingness as zero.
  - Filled `425` missing `Destinations` values with `"Unknown"` to retain valid flight and passenger volume records.

## Key Exploratory Findings (EDA)
- **High Concentration:** `JED` (`314,418` flights, `32.09%`) and `RUH` (`296,788` flights, `30.29%`) account for `62.38%` of total flights, while the top 4 airports (`JED`, `RUH`, `DMM`, `MED`) account for `81.35%`.
- **Domestic vs. International:** Domestic operations lead in flight volume (`506,319` flights, `51.68%`), whereas international operations lead in passenger volume (`75,803,675` passengers, `53.77%`).
- **Seasonality:** December recorded the highest monthly flight count (`88,376` flights) and passenger count (`13,052,768` passengers), while February had the fewest flights (`73,971`).

## Feature Engineering & Target Definition
- Engineered operational and contextual features in `src/build_features.py`:
  - `Pax_Per_Flight` (`Passengers / Flights` for non-null passenger rows)
  - `Airport_Month_Flights` and `Airport_Flight_Share`
  - `Month_Seasonality_Index`
  - Binary flags: `Is_International`, `Is_Arrival`, and `Is_Known_Destination`
- **Target (`High_Congestion_Risk`):** Defined on `17,918` non-null passenger records at the 75th percentile of `Pax_Per_Flight` (`166.37` passengers/flight), yielding `4,480` high-risk rows (`1`, top 25%) and `13,438` normal rows (`0`, 75%). To prevent target leakage, `Passengers` and `Pax_Per_Flight` were excluded from the model feature set.

## Modeling & Explainability
- Evaluated models on a stratified 80/20 split (`17,918` target-valid rows):
  - **Logistic Regression (Best by ROC-AUC):** `ROC-AUC = 0.9391`, `F1-Score = 0.7583` (saved locally to `models/best_congestion_model.joblib`)
  - **XGBoost:** `ROC-AUC = 0.9294`, `F1-Score = 0.7199`
- **SHAP Drivers:** `Is_International`, `Flights`, `Airport_Month_Flights`, `Airport_Flight_Share`, and `Month_Num` ranked among the top drivers of high passenger-per-flight density.

## Project Structure
```text
├── app.py                                        # Interactive Streamlit dashboard & risk simulator
├── data/
│   ├── raw/                                      # Raw input CSV (excluded via .gitignore)
│   └── processed/                                # Cleaned & feature-engineered CSV outputs
├── models/
│   └── best_congestion_model.joblib              # Saved best-performing model pipeline
├── reports/
│   └── figures/                                  # Generated EDA visualizations
├── src/
│   ├── clean_data.py                             # Phase 1: Data cleaning & type standardization
│   ├── eda_summary.py                            # Phase 2: Exploratory data analysis & charts
│   ├── build_features.py                         # Phase 3: Feature engineering & target creation
│   └── train_model.py                            # Phase 4: Training, evaluation & SHAP analysis
├── requirements.txt                              # Python dependencies
├── .gitignore                                    # Git 
└── README.md
```

## How to Run Locally

1. **Clone the repository and install dependencies:**
   ```bash
   git clone <your-repository-url>
   cd <your-repository-folder>
   pip install -r requirements.txt
   ```

2. **Place the raw dataset in `data/raw/` (excluded from Git via `.gitignore`):**
   Download the dataset from the Saudi Open Data Portal (`open.data.gov.sa`) and place the CSV file inside `data/raw/`.

3. **Run the data, feature, and model pipeline from the project root:**
   ```bash
   python src/clean_data.py
   python src/build_features.py
   python src/train_model.py
   ```
   These commands generate the processed CSVs under `data/processed/`, plots under `reports/figures/`, and the saved model at `models/best_congestion_model.joblib`.

4. **Launch the interactive Streamlit application:**
   ```bash
   streamlit run app.py
   ```

## Methodology & Limitations
- **Proxy Target:** `High_Congestion_Risk` is defined on the `17,918` records with non-missing passenger counts at or above the 75th percentile of `Pax_Per_Flight` (`166.37` passengers/flight), rather than real-time terminal or runway occupancy.
- **Granularity & Missingness:** Data represents monthly aggregated records across `29` airports in 2025; `3,216` rows with missing `Passengers` remain unlabelled in the target (`pd.NA`), and `425` missing `Destinations` entries are labeled `"Unknown"`.

## Data License & Attribution
- **Dataset Title:** الشحن عام 2025 (2025 Cargo / Aviation Operations Dataset)
- **Publisher:** General Authority of Civil Aviation (GACA) — الهيئة العامة للطيران المدني
- **Portal:** Saudi Open Data Portal (`open.data.gov.sa`) — <https://open.data.gov.sa/ar/datasets/view/4368b1c6-c4bb-4c64-b002-0c7978a16755>
- **Last Updated:** `2026-05-04 10:10:10`
- **License Terms:** Licensed under the **Open Data License**, which permits using, reusing, modifying, transforming, and building upon the dataset, provided proper attribution is given to the original data source as specified in the license terms.
- **Repository Hygiene:** Raw source files (`data/raw/`) are excluded via `.gitignore`; please refer to `open.data.gov.sa` to access the source dataset.

## Privacy & Repository Notes
- Raw source files (`data/raw/`) are excluded via `.gitignore` to protect original files and data privacy.
- The Streamlit application runs locally (`localhost`) by default without accessing external accounts or uploading data automatically.

## Data Audit & Metadata Notes
During the initial data inspection, two discrepancies were identified between the portal's metadata and the actual dataset content:

1. **Spatial Coverage (`Riyadh` vs. Nationwide):** Although the metadata lists *Riyadh* under spatial coverage (likely reflecting the headquarters of the publishing authority), schema and value inspection confirmed that the dataset actually covers **29 airports** across Saudi Arabia.
2. **Dataset Title (`Cargo` vs. `Passenger & Flight Operations`):** While the source title references cargo statistics, the underlying columns (`Flights`, `Passengers`, `DOM/INT`, and `Arrival/Departure`) capture monthly **commercial flight and passenger traffic** rather than cargo tonnage.

All exploratory analyses, engineered features, and congestion risk models in this repository were validated against the ground-truth tabular records (`21,134` records across `29` airports for 2025).