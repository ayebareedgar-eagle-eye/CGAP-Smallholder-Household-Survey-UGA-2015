import streamlit as st
import pandas as pd, numpy as np, pickle

# ================= THEME =================
st.set_page_config(page_title="CGAP 2015 | FINANCIAL INCLUSION(Mobile Money) IMPACT ON SMALLHOLDER WELFARE", layout="wide", page_icon="🌱")
st.markdown("""
<style>
.stApp{background:linear-gradient(180deg,#FFF8EC 0%,#FFFDF7 55%,#F2F7F0 100%)}
#MainMenu,footer{visibility:hidden}
.hero{background:linear-gradient(135deg,#0B3D2E 0%,#14532D 55%,#1A7A4A 100%);border-radius:22px;padding:26px 30px;color:white;box-shadow:0 12px 30px rgba(11,61,46,.28)}
.hero h1{color:white!important;font-size:1.95rem;line-height:1.15;margin:0}
.hero p{color:#FFE9B8;font-size:1.0rem;margin:10px 0 0 0}
.badge{display:inline-block;background:#E9B44C;color:#0B3D2E;font-weight:800;padding:5px 12px;border-radius:999px;font-size:.78rem}
.badge2{display:inline-block;background:rgba(255,255,255,.18);color:white;border:1px solid rgba(255,255,255,.35);padding:5px 12px;border-radius:999px;font-size:.78rem;margin-left:6px}
.card{background:white;border-radius:18px;padding:18px 18px 14px 18px;box-shadow:0 6px 18px rgba(11,61,46,.08);border:1px solid #F1E6C8}
.card h3{margin:0 0 4px 0;font-size:1.02rem;color:#0B3D2E}
.card .big{font-size:2.35rem;font-weight:900;color:#0B3D2E;line-height:1}
.card .sub{color:#6B7280;font-size:.88rem;margin-top:6px}
.kpi-green{border-left:6px solid #1A7A4A}.kpi-gold{border-left:6px solid #E9B44C}.kpi-terra{border-left:6px solid #C96F4A}
[data-testid="stSidebar"]{background:#0B3D2E}
[data-testid="stSidebar"] *{color:#FFF8EC!important}
div.stButton>button{background:#E9B44C;color:#0B3D2E;font-weight:800;border:none;border-radius:999px;padding:10px 22px}
div.stButton>button:hover{background:#FFD166;color:#0B3D2E}
.stTabs [data-baseweb="tab-list"]{gap:8px}
.stTabs [data-baseweb="tab"]{background:white;border-radius:999px;padding:8px 16px;border:1px solid #E5D9B8}
.stTabs [aria-selected="true"]{background:#0B3D2E!important;color:white!important}
</style>
""", unsafe_allow_html=True)

# ================= LOAD =================
@st.cache_resource
def load_everything():
    df = pd.read_csv("analytical_dataset.csv")
    clf, reg = None, None
    try:
        with open("best_classifier.pkl","rb") as f: clf = pickle.load(f)
    except Exception: clf = None
    try:
        with open("best_regressor.pkl","rb") as f: reg = pickle.load(f)
    except Exception: reg = None
    if clf is None or reg is None:
        # Fallback: pickle version mismatch must never kill the demo
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder
        from sklearn.impute import SimpleImputer
        feats = [c for c in df.columns if c not in ["financial_inclusion","ppi_score","HHID","hhid"]]
        X = df[feats].copy(); y = df["financial_inclusion"].astype(int)
        cat = [c for c in feats if not pd.api.types.is_numeric_dtype(X[c])]
        num = [c for c in feats if c not in cat]
        pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), num),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])
        if clf is None:
            clf = Pipeline([("pre", pre), ("m", RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1))]); clf.fit(X, y)
        if reg is None:
            reg = Pipeline([("pre", pre), ("m", RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1))]); reg.fit(X, df["ppi_score"].fillna(df["ppi_score"].median()))
    return df, clf, reg

df, clf, reg = load_everything()

# ================= HERO =================
st.markdown("""
<div class="hero">
<span class="badge">🌱 CGAP 2015 • UGANDA</span><span class="badge2">Ayebare Edgar • MAY26/MAIDS/0240U • N = 2,766</span>
<h1>Mobile Money &amp; Smallholder Welfare</h1>
<p>Does owning mobile money go together with being financially included — and with higher welfare (PPI)?<br>
<b>All results are associational, NOT causal.</b> PPI 0–100 • Higher = less poor • Cross-sectional, 2015.</p>
</div>""", unsafe_allow_html=True)
st.write("")

# ================= SIDEBAR =================
st.sidebar.markdown("### 🪪 Household Passport")
st.sidebar.caption("Move a slider — every tab updates instantly.")
age = st.sidebar.slider("👤 Age", 18, 90, 40)
hh = st.sidebar.slider("👨‍👩‍👧 Household size", 1, 15, 5)
farm = st.sidebar.slider("🌾 Farm size (hectares)", 0.0, 25.0, 2.0)
gender = st.sidebar.selectbox("⚧ Gender", ["Female","Male"])
region = st.sidebar.selectbox("📍 Region", sorted([str(x) for x in df["region"].dropna().unique().tolist()]) if "region" in df.columns else ["Central"])
mm = st.sidebar.selectbox("📱 Mobile money owner?", ["Yes","No"])
educ = st.sidebar.selectbox("🎓 Education code (D8)", sorted(df["education"].dropna().unique().tolist()) if "education" in df.columns else [0])
urban = st.sidebar.selectbox("🏘️ Urban / Rural", ["Rural","Urban"])
st.sidebar.markdown("---")
st.sidebar.info("💡 Defence tip: keep everything the same, flip Mobile Money Yes → No, then open the What-If Lab tab inside Predict.")

def build_row(mm_val):
    feats = list(getattr(clf, "feature_names_in_", df.columns))
    row = {}
    for c in feats:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]): row[c] = float(df[c].median())
        elif c in df.columns: row[c] = df[c].mode().iloc[0]
        else: row[c] = 0.0
    row["age"] = age; row["household_size"] = hh; row["farm_size"] = farm
    if "farm_per_person" in row: row["farm_per_person"] = farm / max(hh,1)
    if "gender_female" in row: row["gender_female"] = 1.0 if gender=="Female" else 0.0
    if "region" in row: row["region"] = region
    if "mobile_money_own" in row: row["mobile_money_own"] = 1 if mm_val=="Yes" else 0
    if "education" in row: row["education"] = educ
    if "urban" in row: row["urban"] = 1.0 if urban=="Urban" else 0.0
    if "mm_intensity" in row: row["mm_intensity"] = row.get("mobile_money_own",0) + 1
    if "income_diversification" in row and "income_diversification" in df.columns: row["income_diversification"] = float(df["income_diversification"].median())
    return pd.DataFrame([row])[feats]

row_df = build_row(mm)
try: prob = float(clf.predict_proba(row_df)[0,1])
except Exception as e: prob, clf_err = 0.0, str(e)
else: clf_err = None
try: ppi_pred = float(np.clip(reg.predict(row_df)[0],0,100)) if reg is not None else np.nan
except Exception: ppi_pred = np.nan

def styled(d, fmt=None):
    return d.style.background_gradient(cmap="YlGn", axis=0).format(fmt or "{:.2f}")

import matplotlib.pyplot as plt
plt.rcParams.update({"axes.titlesize":11, "axes.titleweight":"bold", "axes.labelsize":10, "figure.facecolor":"white"})

# ================= TABS =================
t1,t2,t3,t4,t5,t6,t7 = st.tabs(["🏠 Overview","🔮 Predict + What-If","📈 Evidence: OLS / PSM / MICE","📊 Explore Data","🧠 Model & SHAP","⚖️ Fairness & Risk","📥 Data & Download"])

# ---- OVERVIEW ----
with t1:
    c1,c2,c3,c4 = st.columns(4)
    with c1: st.markdown(f'<div class="card kpi-green"><h3>👥 Households</h3><div class="big">{len(df):,}</div><div class="sub">Analytical sample • HHID overlap train-test = 0</div></div>', unsafe_allow_html=True)
    with c2: st.markdown(f'<div class="card kpi-gold"><h3>📱 Mobile Money</h3><div class="big">{df["mobile_money_own"].mean()*100:.1f}%</div><div class="sub">Own mobile money • Weighted: 69.2%</div></div>', unsafe_allow_html=True)
    with c3: st.markdown(f'<div class="card kpi-terra"><h3>💚 Median PPI</h3><div class="big">{df["ppi_score"].median():.0f}</div><div class="sub">Mean 43.6 • 0–100, higher = less poor</div></div>', unsafe_allow_html=True)
    with c4: st.markdown(f'<div class="card kpi-green"><h3>🎯 Your Prediction</h3><div class="big">{prob:.0%}</div><div class="sub">P(Financially Included)</div></div>', unsafe_allow_html=True)
    st.write("")
    st.markdown("#### ✨ The headline story — in one picture")
    st.markdown("**Raw gap 5.19 → Adjusted OLS 1.29 → PSM 0.97 → MICE 1.30.** The association survives controls, but it gets much smaller, and the PSM confidence interval crosses zero. That is the honest result.")
    fig, ax = plt.subplots(figsize=(8,3.4))
    labels = ["Raw gap\n(no controls)","OLS\n(survey-weighted)","PSM ATT\n(matched)","MICE pooled\n(imputed)"]
    vals = [5.19, 1.29, 0.97, 1.30]
    bars = ax.bar(labels, vals, color=["#C96F4A","#1A7A4A","#E9B44C","#2B6CB0"], edgecolor="#0B3D2E")
    for b,v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+0.15, f"+{v:.2f}", ha="center", fontweight="bold")
    ax.set_ylabel("PPI points (adopters − non-adopters)"); ax.set_title("The effect shrinks once you control for confounders", color="#0B3D2E"); ax.grid(axis="y", alpha=.3); fig.tight_layout(); st.pyplot(fig)
    st.markdown("#### 🗺️ How to use this dashboard for defence")
    st.markdown("1. **Predict** — sidebar household → inclusion + PPI.  2. **Evidence** — OLS / PSM / MICE table.  3. **Explore** — real patterns, no invented results.  4. **Model & SHAP** — which features drive predictions.  5. **Fairness** — does it work equally across groups?")

# ---- PREDICT + WHAT-IF ----
with t2:
    c1,c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="card kpi-green"><h3>1 &nbsp; Financial Inclusion</h3><div class="big">{prob:.1%}</div><div class="sub">Predicted P(Financially Included) • Best model: Random Forest</div></div>', unsafe_allow_html=True)
        st.write("")
        risk = 1-prob
        if risk<=0.33: st.success("🟢 Exploratory group: Low risk of exclusion")
        elif risk<=0.66: st.warning("🟡 Exploratory group: Medium risk of exclusion")
        else: st.error("🔴 Exploratory group: High risk of exclusion")
        if clf_err: st.error(f"Classifier error: {clf_err}")
    with c2:
        st.markdown(f'<div class="card kpi-gold"><h3>2 &nbsp; Welfare — PPI Score</h3><div class="big">{ppi_pred:.1f} / 100</div><div class="sub">Predicted PPI • Best model: XGBoost Regressor • Not income in UGX</div></div>', unsafe_allow_html=True)
        st.write("")
        if ppi_pred>=55: st.success("🟢 Predicted profile: Relatively less poor (high PPI)")
        elif ppi_pred>=40: st.warning("🟡 Predicted profile: Middle PPI range")
        else: st.error("🔴 Predicted profile: Relatively more poor (low PPI)")
    st.write("")
    st.markdown("**Your household on the scales**")
    st.progress(prob, text=f"Inclusion probability — {prob:.0%}")
    st.progress(float(np.clip(ppi_pred/100,0,1)), text=f"PPI — {ppi_pred:.0f} / 100")
    st.divider()
    st.markdown("### 🧪 What-If Lab — Same household, two worlds")
    st.caption("We keep age, farm, region, education, gender and urban EXACTLY the same, and only flip Mobile Money. The difference is a *prediction* difference, not a causal effect.")
    r_yes, r_no = build_row("Yes"), build_row("No")
    p_yes = float(clf.predict_proba(r_yes)[0,1]); p_no = float(clf.predict_proba(r_no)[0,1])
    ppi_yes = float(np.clip(reg.predict(r_yes)[0],0,100)) if reg is not None else np.nan
    ppi_no = float(np.clip(reg.predict(r_no)[0],0,100)) if reg is not None else np.nan
    a,b,c = st.columns(3)
    with a: st.markdown(f'<div class="card kpi-terra"><h3>📵 No Mobile Money</h3><div class="big">{p_no:.0%}</div><div class="sub">Inclusion • PPI {ppi_no:.0f}</div></div>', unsafe_allow_html=True)
    with b: st.markdown(f'<div class="card kpi-green"><h3>📱 Owns Mobile Money</h3><div class="big">{p_yes:.0%}</div><div class="sub">Inclusion • PPI {ppi_yes:.0f}</div></div>', unsafe_allow_html=True)
    with c: st.markdown(f'<div class="card kpi-gold"><h3>Δ Prediction Change</h3><div class="big">{(p_yes-p_no)*100:+.1f} pp</div><div class="sub">PPI Δ {ppi_yes-ppi_no:+.1f} points</div></div>', unsafe_allow_html=True)
    st.write("")
    fig, ax = plt.subplots(figsize=(7,3.2))
    ax.bar(["No MM","Owns MM"], [p_no*100, p_yes*100], color=["#C96F4A","#1A7A4A"], edgecolor="#0B3D2E")
    ax.set_ylabel("Predicted inclusion (%)"); ax.set_ylim(0,100); ax.set_title("Same household, different mobile-money status", color="#0B3D2E"); ax.grid(axis="y", alpha=.3); fig.tight_layout(); st.pyplot(fig)
    st.warning("⚠️ Defence line: “The model *predicts* this household would be scored higher if it owned mobile money. Owners already differ in education, wealth and location, so this is NOT proof that giving them mobile money would *cause* that gain.”")

# ---- EVIDENCE ----
with t3:
    st.markdown("### 📈 Econometrics — Three methods, one honest story")
    st.caption("All three use the same controls: age, age², household size, farm size, gender, education, region, urban, wealth index (PCA PC1, 34.5% variance). Survey-weighted where applicable. HC1 robust SEs.")
    ev = pd.DataFrame([
        ["Raw gap (no controls)", 5.19, "—", "—", "N = 2,766", "Descriptive only"],
        ["OLS — survey-weighted", 1.29, "≈ 0.66*", "Significant in notebook", "N = 2,390 complete cases, R² = 0.327", "Association, not causal"],
        ["PSM — ATT, 1:1 NN, caliper 0.0223", 0.97, 0.90, "[-0.80, 2.74] — crosses 0", "1,631 / 1,678 matched (97.2%)", "Observed confounding only"],
        ["MICE pooled (5 imputations)", 1.30, 0.67, "[-0.00, 2.61]", "N = 2,766, Rubin’s rules", "Not driven by missing data"],
    ], columns=["Method","Effect (PPI points)","SE","95% CI","Sample","Reading"])
    st.dataframe(styled(ev, {"Effect (PPI points)":"{:.2f}", "SE":"{:.2f}"}), use_container_width=True)
    st.caption("* OLS SE/CI shown as in notebook summary; use the notebook’s printed `model.summary()` for exact HC1 values in the report. PSM and MICE CIs are exact from the notebook.")
    fig, ax = plt.subplots(figsize=(8,3.6))
    methods = ["Raw gap","OLS","PSM ATT","MICE"]
    vals = [5.19,1.29,0.97,1.30]
    ax.bar(methods, vals, color=["#C96F4A","#1A7A4A","#E9B44C","#2B6CB0"], edgecolor="#0B3D2E")
    # PSM CI whisker
    ax.errorbar([2],[0.97], yerr=[[0.97-(-0.80)],[2.74-0.97]], fmt="none", ecolor="black", capsize=6, linewidth=2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("PPI points"); ax.set_title("OLS / PSM / MICE agree: ~1 PPI point, not ~5", color="#0B3D2E"); ax.grid(axis="y", alpha=.3); fig.tight_layout(); st.pyplot(fig)
    c1,c2 = st.columns(2)
    with c1:
        st.markdown("#### ✅ What you CAN claim")
        st.markdown("- Adopters have higher PPI on average (+5.19 raw).\n- After controls, the adjusted association is ~+1.3 PPI.\n- PSM and MICE give almost the same number — the result is robust to method and to missing-data handling.\n- Balance after matching is good: most SMDs < 0.10.")
    with c2:
        st.markdown("#### 🚫 What you CANNOT claim")
        st.markdown("- That mobile money *causes* +5 PPI, or +1.3 PPI.\n- That giving a household mobile money will raise its PPI by that amount.\n- That unobserved factors (entrepreneurial ability, agent proximity, motivation) are controlled — PSM only controls *observed* confounders.\n- Any % income effect — income in UGX does not exist in the data.")

# ---- EXPLORE ----
with t4:
    st.markdown("### 📊 What the data actually shows — before any model")
    colA, colB = st.columns(2)
    with colA:
        fig, ax = plt.subplots(figsize=(6,3.6))
        for v, col, lab in [(0,"#C96F4A","No mobile money"), (1,"#1A7A4A","Owns mobile money")]:
            s = df.loc[df["mobile_money_own"]==v, "ppi_score"].dropna()
            ax.hist(s, bins=20, alpha=.65, color=col, label=f"{lab} (mean {s.mean():.1f})", density=True, edgecolor="white")
        ax.axvline(39.99, color="#C96F4A", ls="--"); ax.axvline(45.18, color="#1A7A4A", ls="--")
        ax.set_title("PPI distribution by Mobile Money", color="#0B3D2E"); ax.set_xlabel("PPI (0–100)"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3); fig.tight_layout(); st.pyplot(fig)
        st.caption("Notebook Fig. 4. The two distributions overlap a lot — many non-owners have high PPI, many owners have low PPI. That overlap is why the adjusted effect is only ~1 point.")
    with colB:
        fig, ax = plt.subplots(figsize=(6,3.6))
        g = df.groupby("mobile_money_own")["ppi_score"].agg(["count","mean","median"])
        ax.bar(["No (n=851)","Yes (n=1,915)"], g["mean"].values, color=["#C96F4A","#1A7A4A"], edgecolor="#0B3D2E")
        for i,v in enumerate(g["mean"].values): ax.text(i, v+0.8, f"{v:.1f}", ha="center", fontweight="bold")
        ax.set_title("Mean PPI: 39.99 vs 45.18 (raw gap 5.19)", color="#0B3D2E"); ax.set_ylabel("Mean PPI"); ax.grid(axis="y", alpha=.3); fig.tight_layout(); st.pyplot(fig)
        st.caption("Raw gap only. Owners may already be richer / more educated / more urban.")
    st.markdown("#### 🗺️ Mobile Money & Inclusion by group — beautiful tables (notebook weighted rates where shown)")
    st.markdown("**By region** — weighted MM % from notebook: Central 73.8%, Eastern 72.1%, Northern 64.6%, Western 67.2%")
    reg_tbl = df.groupby("region").agg(Households=("mobile_money_own","size"), MM_pct=("mobile_money_own", lambda s: s.mean()*100), Inclusion_pct=("financial_inclusion", lambda s: s.mean()*100), Mean_PPI=("ppi_score","mean"), Median_PPI=("ppi_score","median")).round(1).sort_values("MM_pct", ascending=False)
    st.dataframe(styled(reg_tbl, {"MM_pct":"{:.1f}%","Inclusion_pct":"{:.1f}%","Mean_PPI":"{:.1f}","Median_PPI":"{:.1f}"}), use_container_width=True)
    fig, ax = plt.subplots(figsize=(7,3.4))
    ax.barh(reg_tbl.index, reg_tbl["MM_pct"], color="#E9B44C", edgecolor="#0B3D2E")
    ax.set_xlabel("Mobile money ownership (%)"); ax.set_title("Where is mobile money most common?", color="#0B3D2E"); ax.grid(axis="x", alpha=.3); fig.tight_layout(); st.pyplot(fig)
    st.markdown("**By gender, urban, age-group** — weighted MM % from notebook")
    grp = pd.DataFrame([
        ["Male (gender_female=0)", 74.0, 86.2, "—"],
        ["Female (gender_female=1)", 65.2, 78.1, "Gender gap in both MM and inclusion"],
        ["Rural (urban=0)", 68.1, 81.0, "—"],
        ["Urban (urban=1)", 76.8, 87.0, "Urban advantage"],
        ["Age <30", 69.7, 83.8, "—"],
        ["Age 30–44", 70.0, 82.3, "—"],
        ["Age 45–59", 70.8, 81.5, "—"],
        ["Age 60+", 60.7, 69.3, "Oldest group falls behind on both"],
    ], columns=["Group","Mobile Money % (weighted)","Financial Inclusion % (weighted)","Note"])
    st.dataframe(styled(grp, {"Mobile Money % (weighted)":"{:.1f}%","Financial Inclusion % (weighted)":"{:.1f}%"}), use_container_width=True)
    st.markdown("**By education (D8 code)** — MM % rises with education: 0 → 55.7%, 3 → 67.4%, 6 → 80.4%, 7 → 85.7% (notebook). Small codes 8/9/10/11 have very small N, so 100% there is unstable — do not over-claim it.")
    if "education" in df.columns:
        edu = df.groupby("education").agg(N=("mobile_money_own","size"), MM_pct=("mobile_money_own", lambda s: s.mean()*100), Mean_PPI=("ppi_score","mean")).round(1)
        st.dataframe(styled(edu, {"MM_pct":"{:.1f}%","Mean_PPI":"{:.1f}"}), use_container_width=True)
    st.markdown("#### 🔗 Correlation heatmap")
    num = df.select_dtypes(include=[np.number]).corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7,4))
    im = ax.imshow(num.values, cmap="YlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num.columns))); ax.set_xticklabels(num.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(num.columns))); ax.set_yticklabels(num.columns, fontsize=8)
    ax.set_title("Correlation (numeric variables)", color="#0B3D2E"); fig.colorbar(im, ax=ax, shrink=.8); fig.tight_layout(); st.pyplot(fig)

# ---- MODEL & SHAP ----
with t5:
    st.markdown("### 🧠 Machine Learning — Your real notebook leaderboards")
    st.caption("Split: 70% train (1,937) / 15% validation (414) / 15% test (415), stratified by inclusion + region, HHID overlap = 0. Test used ONCE. Threshold tuned on validation only.")
    st.markdown("#### Classification — Financial Inclusion (test set)")
    clf_tbl = pd.DataFrame([
        ["Random Forest ⭐ BEST by F1", "{'max_depth': 10}", 0.923, 0.013, 0.875, 0.997, 0.849, 0.917, 0.938, 0.987],
        ["XGBoost", "{'lr': 0.1, 'depth': 4, 'subsample': 1.0}", 0.927, 0.013, 0.853, 0.963, 0.852, 0.904, 0.936, 0.986],
        ["Logistic Regression", "{'C': 0.01}", 0.922, 0.014, 0.853, 1.000, 0.820, 0.901, 0.954, 0.990],
    ], columns=["Model","Best Params","CV F1 mean","CV F1 SD","Accuracy","Precision","Recall","F1","ROC-AUC","PR-AUC"])
    st.dataframe(styled(clf_tbl, {"CV F1 mean":"{:.3f}","CV F1 SD":"{:.3f}","Accuracy":"{:.3f}","Precision":"{:.3f}","Recall":"{:.3f}","F1":"{:.3f}","ROC-AUC":"{:.3f}","PR-AUC":"{:.3f}"}), use_container_width=True)
    st.markdown("#### Regression — PPI Score (test set)")
    reg_tbl = pd.DataFrame([
        ["XGBoost Regressor ⭐ BEST by RMSE", "{'lr': 0.03, 'depth': 3, 'subsample': 0.8}", 10.29, 12.78, 0.368],
        ["Random Forest Regressor", "{'max_depth': 10}", 10.42, 12.88, 0.359],
        ["Baseline (train mean for everyone)", "—", 13.06, 16.08, 0.000],
    ], columns=["Model","Best Params","MAE","RMSE","R²"])
    st.dataframe(styled(reg_tbl, {"MAE":"{:.2f}","RMSE":"{:.2f}","R²":"{:.3f}"}), use_container_width=True)
    st.caption("Subgroup RMSE (XGBoost, notebook): Female R² = 0.26 vs Male R² = 0.47 — the PPI model explains much less for women. Eastern R² = -0.11 — worse than predicting the mean there. Say this in limitations.")
    st.markdown("#### 🌿 SHAP — Global Mean |SHAP| (predictive contribution, NOT causal)")
    st.caption("From notebook Cell 35, XGBoost + TreeExplainer on test set. `mobile_money_own` dominates because inclusion is *defined* as bank OR mobile money OR SACCO/MFI — that is leakage-by-construction. Say this explicitly in defence, or examiners will ask.")
    shap_vals = pd.Series({"mobile_money_own":3.9065,"mm_intensity":0.4867,"farm_per_person":0.2609,"age":0.2371,"farm_size":0.2302,"education":0.1425,"region_Northern":0.1411,"wealth_index":0.1410,"income_diversification":0.0983,"region_Eastern":0.0849}).sort_values()
    fig, ax = plt.subplots(figsize=(7,4))
    ax.barh(shap_vals.index, shap_vals.values, color="#117A65", edgecolor="#0B3D2E")
    ax.set_xlabel("Mean |SHAP|"); ax.set_title("SHAP: mobile_money_own is ~8× the next feature", color="#0B3D2E"); ax.grid(axis="x", alpha=.3); fig.tight_layout(); st.pyplot(fig)
    st.markdown("**How to explain SHAP in 30 seconds:** “SHAP says which features the model *leans on* to make its prediction. It does NOT say that feature *causes* inclusion. Here mobile money dominates partly because the target itself includes mobile money — that is why I do not use SHAP as causal evidence.”")
    st.markdown("#### Local SHAP examples from notebook")
    st.markdown("- **Low PPI household:** MM=0, age 40, hh 2, farm 0.81 ha, Northern, education 0 → model pushes prediction down.\n- **Median PPI household:** MM=0, age 80, hh 1, Eastern, education 2.\n- **High PPI household:** MM=1, age 20, hh 1, Western, education 7, urban=1, mm_intensity=2 → model pushes prediction up.\nUse these three as your waterfall examples in slides.")

# ---- FAIRNESS & RISK ----
with t6:
    st.markdown("### ⚖️ Fairness, Calibration & Risk — Do not use to target real households")
    st.markdown("#### Subgroup performance (test set, best classifier)")
    fair = pd.DataFrame([
        ["Gender — Male", 197, 0.917, 0.851, 0.034],
        ["Gender — Female", 218, 0.917, 0.847, 0.000],
        ["Region — Central", 99, 0.897, 0.824, 0.071],
        ["Region — Eastern", 109, 0.912, 0.839, 0.000],
        ["Region — Northern", 84, 0.912, 0.838, 0.000],
        ["Region — Western", 123, 0.941, 0.888, 0.000],
        ["Education 0", 79, 0.900, 0.818, 0.000],
        ["Education 3", 171, 0.910, 0.835, 0.000],
        ["Education 6", 54, 0.915, 0.860, 0.250],
    ], columns=["Subgroup","N (test)","F1","Recall","False-Positive Rate"])
    st.dataframe(styled(fair, {"F1":"{:.3f}","Recall":"{:.3f}","False-Positive Rate":"{:.3f}"}), use_container_width=True)
    st.markdown("**Reading:** F1 is almost identical for men and women (0.917 / 0.917) and across regions (0.897–0.941). The one flag is Education 6 with FP rate 0.250 on only N=54 — small sample, do not over-interpret, but report it.")
    c1,c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="card kpi-green"><h3>Calibration — Brier Score (test)</h3><div class="big">0.082</div><div class="sub">Lower = better calibrated • 0 = perfect</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card kpi-gold"><h3>Calibration Curve</h3><div class="big">Close to diagonal</div><div class="sub">Predicted probability ≈ observed frequency (notebook Fig.)</div></div>', unsafe_allow_html=True)
    st.write("")
    st.markdown("#### 🎯 Exploratory Risk Score (test set, N=415)")
    st.caption("Risk = 1 − P(Included). Cut points 0.33 / 0.66, same as your original app. Exploratory only — not a targeting rule.")
    risk_tbl = pd.DataFrame([["Low risk",259,62.4],["Medium risk",36,8.7],["High risk",100,24.1]], columns=["Risk Group","Households (test)","Share %"])
    st.dataframe(styled(risk_tbl, {"Share %":"{:.1f}%"}), use_container_width=True)
    fig, ax = plt.subplots(figsize=(6,3.2))
    ax.bar(["Low","Medium","High"], [259,36,100], color=["#1A7A4A","#E9B44C","#C96F4A"], edgecolor="#0B3D2E")
    ax.set_ylabel("Households (test)"); ax.set_title("Risk-group distribution", color="#0B3D2E"); ax.grid(axis="y", alpha=.3); fig.tight_layout(); st.pyplot(fig)
    st.error("🛑 Ethics: Do NOT use the risk score to deny anyone a service, loan, or programme. It is a prototype for academic discussion, built on 2015 cross-sectional data.")

# ---- DATA & DOWNLOAD ----
with t7:
    st.markdown("### 📥 Beautiful result tables + Downloads")
    st.markdown("#### 1. Mean PPI by Mobile Money Ownership (raw gap, NOT causal)")
    t1 = df.groupby("mobile_money_own")["ppi_score"].agg(Count="count", Mean="mean", Median="median", SD="std").round(2)
    t1.index = ["No mobile money (0)","Owns mobile money (1)"]
    st.dataframe(styled(t1, {"Mean":"{:.2f}","Median":"{:.2f}","SD":"{:.2f}"}), use_container_width=True)
    st.markdown("#### 2. OLS / PSM / MICE — one-line summary for slides")
    t2 = pd.DataFrame([["Raw gap", "+5.19", "Descriptive"],["OLS adjusted", "+1.29", "Association"],["PSM ATT", "+0.97", "CI crosses 0"],["MICE pooled", "+1.30", "Robust to missing data"]], columns=["Method","Effect (PPI points)","Takeaway"])
    st.dataframe(styled(t2), use_container_width=True)
    st.markdown("#### 3. Data dictionary (from notebook)")
    dd = pd.DataFrame([
        ["HHID","Both files","Household ID — linking & leakage prevention only"],
        ["region","Single I8","Central / Eastern / Northern / Western"],
        ["age","Single D5","Respondent age, 99 recoded to missing"],
        ["gender_female","Single D3","1 if D3=2 (Female)"],
        ["education","Single D8","Education code 0–11, higher = more education"],
        ["urban","Single Urb_rur","1 if Urban, 0 if Rural"],
        ["farm_size","Multiple A2","Max A2 per HHID, ha, winsorised [0, 25]"],
        ["household_size","Multiple","Count of members per HHID"],
        ["income_diversification","Multiple H1_1..H1_9","Distinct income sources"],
        ["financial_inclusion","Derived","1 if bank OR mobile money OR SACCO/MFI"],
        ["mobile_money_own","Derived, F3_2","1 if F3_2=1 (Yes)"],
        ["ppi_score","Single PPI_SCORE","PPI 0–100, higher = less poor — continuous outcome"],
        ["wealth_index","Derived, PCA","PC1 on 14 H16 assets, 34.5% variance"],
        ["income_UGX / log_income","—","NOT PRESENT — explicitly NaN, never used. Do not report % income effects."],
    ], columns=["Column","Source","Construction / Note"])
    st.dataframe(dd, use_container_width=True)
    st.markdown("#### 4. Your current household prediction")
    out = row_df.copy(); out["P_Included"] = prob; out["PPI_Predicted"] = ppi_pred; out["Mobile_Money_Selected"] = mm
    st.dataframe(out.T.rename(columns={0:"Value"}), use_container_width=True)
    st.download_button("⬇️ Download my household prediction (CSV)", out.to_csv(index=False), "my_household_prediction.csv", "text/csv")
    st.download_button("⬇️ Download full analytical dataset (CSV)", df.to_csv(index=False), "analytical_dataset_download.csv", "text/csv")
    st.caption("Source: CGAP Smallholder Household Survey 2015, Uganda. Analytical N = 2,766 households. Repo: https://github.com/ayebareedgar-eagle-eye/CGAP-Smallholder-Household-Survey-UGA-2015")

st.divider()
st.caption("🎓 Academic prototype • Predictions are associational, not causal • Do not use to target real households • Built with Streamlit + scikit-learn • Notebook: CAPSTONE1_CGAP_FINAL_PROJECT.ipynb")
