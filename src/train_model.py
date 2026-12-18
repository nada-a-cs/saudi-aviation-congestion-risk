"""
Train and evaluate congestion risk models with SHAP explainability.

Trains a Logistic Regression baseline alongside a tree-based classifier
(XGBoost when available, falling back to Random Forest), saves the highest
ROC-AUC pipeline, and reports top features by mean absolute SHAP value.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

FEATURES_PATH = Path("data/processed/airport_operations_features.csv")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

def main() -> None:
    """
    Prepare leakage-safe features, train models, save best model, and run SHAP.
    
    Args:
            None.
    
        Returns:
            None:
    """
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEATURES_PATH)

    # Keep only rows with a defined target
    df_model = df.dropna(subset=["High_Congestion_Risk"]).copy()
    y = df_model["High_Congestion_Risk"].astype(int)

    # Leakage-safe feature set (excludes Target, Pax_Per_Flight, and Passengers)
    numeric_features = [
        "Month_Num",
        "Flights",
        "Is_International",
        "Is_Arrival",
        "Is_Known_Destination",
        "Airport_Month_Flights",
        "Airport_Flight_Share",
        "Month_Seasonality_Index",
    ]
    categorical_features = [
        "Airport",
        "Destinations",
        "DOM/INT",
        "Arrival/Departure",
    ]

    X = df_model[numeric_features + categorical_features]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    ) 
    
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )
    
    # 1. Baseline model: Logistic Regression
    log_reg_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    log_reg_pipe.fit(X_train, y_train)
    lr_probs = log_reg_pipe.predict_proba(X_test)[:, 1]
    lr_preds = (lr_probs >= 0.5).astype(int)

    print("=== Baseline: Logistic Regression ===")
    print(f"ROC-AUC : {roc_auc_score(y_test, lr_probs):.4f}")
    print(f"F1-Score: {f1_score(y_test, lr_preds):.4f}")

    # 2. Tree model: XGBoost if installed, else Random Forest
    model_name = "RandomForest"
    try:
        from xgboost import XGBClassifier

        tree_clf = XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        model_name = "XGBoost"
    except ImportError:
        tree_clf = RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        )

    tree_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", tree_clf),
        ]
    )
    tree_pipe.fit(X_train, y_train)
    tree_probs = tree_pipe.predict_proba(X_test)[:, 1]
    tree_preds = (tree_probs >= 0.5).astype(int)

    print(f"\n=== Tree Model ({model_name}) ===")
    print(f"ROC-AUC : {roc_auc_score(y_test, tree_probs):.4f}")
    print(f"F1-Score: {f1_score(y_test, tree_preds):.4f}")
    print("\nClassification Report:\n", classification_report(y_test, tree_preds, digits=4))

    # Save best model by ROC-AUC
    best_model = tree_pipe if roc_auc_score(y_test, tree_probs) >= roc_auc_score(y_test, lr_probs) else log_reg_pipe
    best_name = model_name if best_model is tree_pipe else "LogisticRegression"
    joblib.dump(best_model, MODELS_DIR / "best_congestion_model.joblib")
    print(f"\nSaved best model ({best_name}) to: {MODELS_DIR / 'best_congestion_model.joblib'}")

    # Optional SHAP explanation on a sample of X_test
    try:
        import shap

        prep_fitted = tree_pipe.named_steps["prep"]
        clf_fitted = tree_pipe.named_steps["clf"]
        feature_names = prep_fitted.get_feature_names_out()

        sample_X = X_test.sample(n=min(300, len(X_test)), random_state=42)
        sample_X_trans = prep_fitted.transform(sample_X)
        if hasattr(sample_X_trans, "toarray"):
            sample_X_trans = sample_X_trans.toarray()

        explainer = shap.Explainer(clf_fitted, sample_X_trans, feature_names=feature_names)
        shap_values = explainer(sample_X_trans)
        mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
        top_idx = np.argsort(mean_abs_shap)[::-1][:10]

        print("\nTop 10 features by mean |SHAP| value:")
        for idx in top_idx:
            print(f"  {feature_names[idx]}: {mean_abs_shap[idx]:.4f}")
    except Exception as exc:
        print("\nSHAP skipped or unavailable:", exc)

if __name__ == "__main__":
    main()
