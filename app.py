import streamlit as st
import pandas as pd, numpy as np, pickle
import matplotlib.pyplot as plt

st.set_page_config(page_title="CGAP 2015 -FINANCIAL INCLUSION(Mobile Money)", layout="wide")
st.markdown("""

# --- FIX FAINT TEXT 
<style>
    /* Main app background - pure white */
    .stApp {
        background-color: #FFFFFF;
    }

    /* ALL text - make it near-black and bolder */
    .stApp p, .stApp label, .stApp span, .stApp div,
    .stMarkdown, .stText, .stCaption {
        color: #111111 !important;
        font-size: 17px !important;
        line-height: 1.6 !important;
        font-weight: 500 !important;
        opacity: 1 !important;
    }

    /* Headings - pure black */
    .stApp h1, .stApp h2, .stApp h3 {
        color: #000000 !important;
        font-weight: 800 !important;
    }

    /* Input labels - these are the faintest ones */
    label, .stSelectbox label, .stNumberInput label, .stTextInput label {
        color: #000000 !important;
        font-weight: 700 !important;
        font-size: 16px !important;
        opacity: 1 !important;
    }

    /* Input boxes - dark text inside */
    input, select, textarea {
        color: #000000 !important;
        font-weight: 600 !important;
        -webkit-text-fill-color: #000000 !important;
        opacity: 1 !important;
    }

    /* Buttons */
    .stButton > button {
        color: #FFFFFF !important;
        background-color: #000000 !important;
        font-weight: 700 !important;
        font-size: 17px !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("CGAP 2015 - MOBILE MONEY EFFECT ON SMALLHOLDER HOUSEHOLD WELFARE (Dashboard)")
st.caption("Predictions are ASSOCIATIONAL, NOT CAUSAL. PPI_SCORE 0-100, higher = less poor.")

@st.cache_resource
def load_everything():
    df = pd.read_csv("analytical_dataset.csv")
    clf = None
    reg = None
    try:
        with open("best_classifier.pkl", "rb") as f:
            clf = pickle.load(f)
    except Exception:
        clf = None
    try:
        with open("best_regressor.pkl", "rb") as f:
            reg = pickle.load(f)
    except Exception:
        reg = None
    if clf is None or reg is None:
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder
        from sklearn.impute import SimpleImputer
        feats = [c for c in df.columns if c not in ["financial_inclusion", "ppi_score", "HHID", "hhid"]]
        X = df[feats].copy()
        y = df["financial_inclusion"].astype(int)
        cat = [c for c in feats if not pd.api.types.is_numeric_dtype(X[c])]
        num = [c for c in feats if c not in cat]
        pre = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), num),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)
        ])
        if clf is None:
            clf = Pipeline([("pre", pre), ("m", RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1))])
            clf.fit(X, y)
        if reg is None:
            reg = Pipeline([("pre", pre), ("m", RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1))])
            reg.fit(X, df["ppi_score"].fillna(df["ppi_score"].median()))
    return df, clf, reg

df, clf, reg = load_everything()

st.sidebar.header("Household Profile")
age = st.sidebar.slider("Age", 18, 90, 40)
hh = st.sidebar.slider("Household size", 1, 15, 5)
farm = st.sidebar.slider("Farm size (hectares)", 0.0, 25.0, 2.0)
gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
region = st.sidebar.selectbox("Region", sorted([str(x) for x in df["region"].dropna().unique().tolist()]) if "region" in df.columns else ["Central"])
mm = st.sidebar.selectbox("Mobile money owner?", ["Yes", "No"])
educ = st.sidebar.selectbox("Education code (D8)", sorted([int(x) for x in df["education"].dropna().unique().tolist()]) if "education" in df.columns else [0])
urban = st.sidebar.selectbox("Urban / Rural", ["Rural", "Urban"])

def build_row(mm_val):
    feats = list(getattr(clf, "feature_names_in_", df.columns))
    row = {}
    for c in feats:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            row[c] = float(df[c].median())
        elif c in df.columns:
            row[c] = df[c].mode().iloc[0]
        else:
            row[c] = 0.0
    row["age"] = age
    row["household_size"] = hh
    row["farm_size"] = farm
    if "farm_per_person" in row:
        row["farm_per_person"] = farm / max(hh, 1)
    if "gender_female" in row:
        row["gender_female"] = 1.0 if gender == "Female" else 0.0
    if "region" in row:
        row["region"] = region
    if "mobile_money_own" in row:
        row["mobile_money_own"] = 1 if mm_val == "Yes" else 0
    if "education" in row:
        row["education"] = educ
    if "urban" in row:
        row["urban"] = 1.0 if urban == "Urban" else 0.0
    if "mm_intensity" in row:
        row["mm_intensity"] = row.get("mobile_money_own", 0) + 1
    if "income_diversification" in row and "income_diversification" in df.columns:
        row["income_diversification"] = float(df["income_diversification"].median())
    return pd.DataFrame([row])[feats]

row_df = build_row(mm)
prob = float(clf.predict_proba(row_df)[0, 1])
ppi_pred = float(np.clip(reg.predict(row_df)[0], 0, 100)) if reg is not None else np.nan

col1, col2 = st.columns(2)
with col1:
    st.markdown('<div class="result-box">', unsafe_allow_html=True)
    st.subheader("1. Financial Inclusion")
    st.metric("Predicted P(Financially Included)", f"{prob:.1%}")
    risk = 1 - prob
    if risk <= 0.33:
        st.write("Exploratory risk group: Low risk of exclusion")
    elif risk <= 0.66:
        st.write("Exploratory risk group: Medium risk of exclusion")
    else:
        st.write("Exploratory risk group: High risk of exclusion")
    st.markdown('</div>', unsafe_allow_html=True)
with col2:
    st.markdown('<div class="result-box">', unsafe_allow_html=True)
    st.subheader("2. Welfare (PPI Score)")
    st.metric("Predicted PPI Score (0-100)", f"{ppi_pred:.1f}")
    if ppi_pred >= 55:
        st.write("Predicted profile: relatively less poor (high PPI)")
    elif ppi_pred >= 40:
        st.write("Predicted profile: middle PPI range")
    else:
        st.write("Predicted profile: relatively more poor (low PPI)")
    st.markdown('</div>', unsafe_allow_html=True)

st.divider()
st.subheader("Descriptive Pattern in Full Data")
st.write("Mean PPI by Mobile Money Ownership (raw gap, NOT causal):")
t1 = df.groupby("mobile_money_own")["ppi_score"].agg(["count", "mean", "median"]).round(2)
t1.index = ["No mobile money", "Owns mobile money"]
st.dataframe(t1.style.background_gradient(cmap="YlGn", axis=0).format("{:.2f}"), use_container_width=True)

st.write("Mobile Money Ownership by Region (%):")
t2 = (df.groupby("region")["mobile_money_own"].mean() * 100).round(1).rename("Mobile Money %").to_frame().sort_values("Mobile Money %", ascending=False)
st.dataframe(t2.style.background_gradient(cmap="YlGn", axis=0).format("{:.1f}%"), use_container_width=True)

st.subheader("Visualisations")
fig1, ax1 = plt.subplots(figsize=(6, 3.4))
means = df.groupby("mobile_money_own")["ppi_score"].mean()
ax1.bar(["No mobile money", "Owns mobile money"], means.values, color=["#C96F4A", "#1A7A4A"], edgecolor="#0B3D2E")
for i, v in enumerate(means.values):
    ax1.text(i, v + 0.8, f"{v:.1f}", ha="center", fontweight="bold")
ax1.set_title("Figure 1: Mean PPI by Mobile Money Ownership")
ax1.set_ylabel("Mean PPI")
ax1.grid(axis="y", alpha=.3)
fig1.tight_layout()
st.pyplot(fig1)

fig2, ax2 = plt.subplots(figsize=(6, 3.4))
ax2.barh(t2.index, t2["Mobile Money %"], color="#E9B44C", edgecolor="#0B3D2E")
ax2.set_title("Figure 2: Mobile Money Ownership by Region (%)")
ax2.set_xlabel("Mobile money ownership (%)")
ax2.grid(axis="x", alpha=.3)
fig2.tight_layout()
st.pyplot(fig2)

out = row_df.copy()
out["P_Included"] = prob
out["PPI_Predicted"] = ppi_pred
out["Mobile_Money_Selected"] = mm
st.download_button("Download my household prediction (CSV)", out.to_csv(index=False), "my_household_prediction.csv", "text/csv")
st.caption("Source: CGAP Smallholder Household Survey 2015, Uganda. Analytical N = 2,766 households. Project files: https://github.com/ayebareedgar-eagle-eye/CGAP-Smallholder-Household-Survey-UGA-2015")
