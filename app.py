import streamlit as st
import pandas as pd, pickle, numpy as np

st.set_page_config(page_title="CGAP 2015 - Mobile Money", layout="wide")
st.title("CGAP 2015 - Mobile Money & Smallholder Welfare (Prototype)")
st.caption("Academic prototype only. Predictions are ASSOCIATIONAL, NOT causal. PPI_SCORE 0-100, higher = less poor. Do not use to target real households.")

@st.cache_resource
def load_models():
    with open("best_classifier.pkl","rb") as f:
        clf = pickle.load(f)
    try:
        with open("best_regressor.pkl","rb") as f:
            reg = pickle.load(f)
    except FileNotFoundError:
        reg = None
    return clf, reg

clf, reg = load_models()
df = pd.read_csv("analytical_dataset.csv")

st.sidebar.header("Household Profile")
age = st.sidebar.slider("Age", 18, 90, 40)
hh = st.sidebar.slider("Household size", 1, 15, 5)
farm = st.sidebar.slider("Farm size (hectares)", 0.0, 20.0, 2.0)
gender = st.sidebar.selectbox("Gender", ["Female","Male"])
region = st.sidebar.selectbox("Region", sorted(df["region"].dropna().unique().astype(str)))
mm = st.sidebar.selectbox("Mobile money owner?", ["Yes","No"])
educ = st.sidebar.selectbox("Education code (D8)", sorted(df["education"].dropna().unique().tolist()))
urban = st.sidebar.selectbox("Urban / Rural", ["Rural","Urban"])

# Build row from TRAIN medians/modes, then overwrite sliders
# Works for BOTH models because both use the same FEATURES list
row = {}
for c in clf.feature_names_in_:
    if pd.api.types.is_numeric_dtype(df[c]):
        row[c] = float(df[c].median())
    else:
        row[c] = df[c].mode().iloc[0]

row["age"] = age
row["household_size"] = hh
row["farm_size"] = farm
row["farm_per_person"] = farm / max(hh,1)
row["gender_female"] = 1.0 if gender=="Female" else 0.0
row["region"] = region
row["mobile_money_own"] = 1 if mm=="Yes" else 0
row["education"] = educ
row["urban"] = 1.0 if urban=="Urban" else 0.0
if "mm_intensity" in row:
    row["mm_intensity"] = row["mobile_money_own"] + 1
if "income_diversification" in row:
    row["income_diversification"] = float(df["income_diversification"].median())

row_df = pd.DataFrame([row])

# --- PREDICTIONS ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Financial Inclusion")
    try:
        prob = clf.predict_proba(row_df)[0,1]
        st.metric("Predicted P(Financially Included)", f"{prob:.1%}")
        st.info("Change Mobile Money No -> Yes to see how the PREDICTION changes. This is not a causal effect.")
        # Exploratory risk group, same cut points as report
        risk = 1 - prob
        if risk <= 0.33:
            st.success("Exploratory risk group: Low risk of exclusion")
        elif risk <= 0.66:
            st.warning("Exploratory risk group: Medium risk of exclusion")
        else:
            st.error("Exploratory risk group: High risk of exclusion")
    except Exception as e:
        st.error(f"Classifier error: {e}")
        st.write("Expected columns:", list(clf.feature_names_in_))

with col2:
    st.subheader("2. Welfare (PPI Score)")
    if reg is None:
        st.warning("best_regressor.pkl not found. Run the new Regression cell and re-run the Outputs cell first.")
    else:
        try:
            ppi_pred = float(reg.predict(row_df)[0])
            ppi_pred = max(0.0, min(100.0, ppi_pred))
            st.metric("Predicted PPI Score (0-100)", f"{ppi_pred:.1f}")
            st.caption("Higher = less poor. This is a PREDICTION, not income in UGX and not a causal effect.")
            if ppi_pred >= 55:
                st.success("Predicted profile: relatively less poor (high PPI)")
            elif ppi_pred >= 40:
                st.warning("Predicted profile: middle PPI range")
            else:
                st.error("Predicted profile: relatively more poor (low PPI)")
        except Exception as e:
            st.error(f"Regressor error: {e}")
            st.write("Expected columns:", list(getattr(reg, "feature_names_in_", [])))

st.divider()
st.subheader("Descriptive Pattern in Full Data (for context)")
st.write("Mean PPI by Mobile Money Ownership (raw gap, NOT causal):")
st.table(df.groupby("mobile_money_own")["ppi_score"].agg(["count","mean","median"]).round(2))
st.write("Mobile Money Ownership by Region (%):")
st.table((df.groupby("region")["mobile_money_own"].mean()*100).round(1).rename("Mobile Money %"))
st.caption("Source: CGAP Smallholder Household Survey 2015, Uganda. Analytical N = 2,766 households. Project files: https://github.com/ayebareedgar-eagle-eye/CGAP-Smallholder-Household-Survey-UGA-2015")
