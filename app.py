from pathlib import Path
import io
import zipfile
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent
THRESHOLD = 0.129352

RAW_FIELDS = [
    "current_assets", "total_assets", "cost_of_goods_sold",
    "total_long_term_debt", "depreciation_and_amortization", "ebit",
    "ebitda", "gross_profit", "inventory", "total_current_liabilities",
    "net_income", "retained_earnings", "total_receivables",
    "total_revenue", "market_value", "total_liabilities",
    "net_sales", "total_operating_expenses"
]
RATIO_FIELDS = [
    "current_ratio", "liabilities_to_assets", "long_term_debt_to_assets",
    "current_liabilities_to_assets", "working_capital_to_assets",
    "net_profit_margin", "gross_profit_margin", "ebitda_margin",
    "return_on_assets", "asset_turnover", "receivables_to_revenue",
    "inventory_to_assets", "retained_earnings_to_assets"
]
PERIODS = [1, 2, 3]

st.set_page_config(
    page_title="SENTINEL | Financial Risk Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------- MASTER VISUAL SYSTEM --------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

:root {
    --bg-void: #060910;
    --bg-panel: #0E1524;
    --bg-surface: #131C2E;
    --border-dim: rgba(255, 255, 255, 0.05);
    --border-bright: rgba(0, 229, 255, 0.25);
    --text-pure: #FFFFFF;
    --text-muted: #94A3B8;
    --accent-cyan: #00E5FF;
    --accent-blue: #2979FF;
    --accent-gold: #FACC15;
    --accent-green: #00E676;
    --accent-red: #FF3D00;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: var(--text-pure);
    background-color: var(--bg-void);
}
.stApp {
    background-color: var(--bg-void);
    background-image: 
        radial-gradient(circle at 10% 0%, rgba(41, 121, 255, 0.06) 0%, transparent 45%),
        radial-gradient(circle at 90% 15%, rgba(0, 229, 255, 0.04) 0%, transparent 45%);
    background-attachment: fixed;
}
.block-container {
    max-width: 100% !important;
    padding: 1rem 1.25rem 1rem !important;
}
h1, h2, h3, h4, h5, h6 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: var(--text-pure) !important;
    letter-spacing: -0.03em;
}
p, span, label, li, div { color: var(--text-muted); }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] span,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p {
    color: var(--text-pure) !important;
    line-height: 1.5;
}
.stCaption, [data-testid="stCaptionContainer"] p {
    color: var(--text-muted) !important;
    font-size: 0.78rem !important;
}
[data-testid="stSidebar"] {
    background-color: #080D16;
    border-right: 1px solid var(--border-dim);
    width: 240px !important;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem !important; }
.brandmark {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 22px;
    font-weight: 800;
    letter-spacing: 2px;
    color: #FFFFFF !important;
    margin-bottom: 0px;
}
.brandmark span { 
    color: var(--accent-cyan) !important; 
    text-shadow: 0 0 15px rgba(0, 229, 255, 0.3);
}
.branddesc {
    font-size: 9px;
    letter-spacing: 2.5px;
    color: var(--text-muted) !important;
    text-transform: uppercase;
    font-weight: 600;
    margin-bottom: 1.2rem;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > label { display: none; }
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 8px 12px;
    border-radius: 6px;
    background: transparent;
    border-left: 2px solid transparent;
    color: var(--text-muted) !important;
    font-weight: 500;
    font-size: 13px;
    transition: all 0.15s ease;
    cursor: pointer;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255, 255, 255, 0.02);
    color: var(--text-pure) !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"] {
    background: linear-gradient(90deg, rgba(0, 229, 255, 0.08) 0%, transparent 100%);
    border-left: 2px solid var(--accent-cyan);
    color: var(--accent-cyan) !important;
    font-weight: 600;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] svg { display: none; }
[data-testid="stMetric"] {
    background: linear-gradient(160deg, var(--bg-panel) 0%, #0A101B 100%);
    border: 1px solid var(--border-dim);
    border-radius: 10px;
    padding: 12px 16px;
    height: 100%;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03);
    transition: border-color 0.2s ease, transform 0.2s ease;
}
[data-testid="stMetric"]:hover {
    border-color: var(--border-bright);
    transform: translateY(-1px);
}
[data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
    font-size: 10px !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-bottom: 4px;
}
[data-testid="stMetricValue"] {
    color: var(--text-pure) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 800 !important;
    font-size: 1.6rem !important;
    letter-spacing: -0.5px;
    line-height: 1.1;
}
[data-testid="stMetricDelta"] {
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    color: var(--accent-cyan) !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--bg-panel);
    border: 1px solid var(--border-dim);
    border-radius: 10px;
    padding: 1rem 1.25rem !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.02);
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(255, 255, 255, 0.08);
}
.hero {
    background: linear-gradient(120deg, rgba(14, 21, 36, 0.95) 0%, rgba(6, 9, 16, 0.98) 100%);
    border: 1px solid var(--border-dim);
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -40%; left: -5%; width: 40%; height: 180%;
    background: radial-gradient(circle, rgba(0, 229, 255, 0.08), transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 22px;
    font-weight: 800;
    color: var(--text-pure) !important;
    margin: 6px 0 6px 0;
    letter-spacing: -0.5px;
    position: relative; z-index: 1;
}
.hero-sub {
    color: var(--text-muted) !important;
    font-size: 12.5px;
    line-height: 1.5;
    max-width: 720px;
    position: relative; z-index: 1;
}
.eyebrow {
    font-family: 'DM Mono', monospace;
    color: var(--accent-cyan) !important;
    font-size: 9px;
    letter-spacing: 2px;
    text-transform: uppercase;
    font-weight: 600;
    position: relative; z-index: 1;
}
[data-testid="stAlert"] {
    border-radius: 8px !important;
    padding: 0.8rem 1rem !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
    background-color: rgba(250, 204, 21, 0.08) !important;
    border: 1px solid rgba(250, 204, 21, 0.25) !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) *,
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) p {
    color: var(--accent-gold) !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
    background-color: rgba(0, 229, 255, 0.08) !important;
    border: 1px solid rgba(0, 229, 255, 0.25) !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) *,
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) p {
    color: var(--accent-cyan) !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
    background-color: rgba(0, 230, 118, 0.08) !important;
    border: 1px solid rgba(0, 230, 118, 0.25) !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) *,
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) p {
    color: var(--accent-green) !important;
}
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 6px;
    background: transparent;
    padding-bottom: 0.75rem;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    background: var(--bg-panel);
    border: 1px solid var(--border-dim);
    border-radius: 6px;
    padding: 6px 14px;
    color: var(--text-muted) !important;
    font-weight: 600;
    font-size: 12px;
}
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {
    background: rgba(0, 229, 255, 0.08);
    border-color: var(--accent-cyan);
    color: var(--accent-cyan) !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { display: none; }
[data-testid="stDataFrame"] {
    border: 1px solid var(--border-dim);
    border-radius: 8px;
    overflow: hidden;
    background-color: var(--bg-panel) !important;
}
[data-testid="stDataFrame"] * {
    color: var(--text-pure) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 12px !important;
}
[data-testid="stDataFrame"] th {
    background-color: rgba(255,255,255,0.02) !important;
    color: var(--text-muted) !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    font-size: 10px !important;
    letter-spacing: 0.5px;
    border-bottom: 1px solid var(--border-dim) !important;
}
[data-testid="stDataFrame"] td {
    border-bottom: 1px solid rgba(255,255,255,0.02) !important;
}
[data-testid="stExpander"] {
    background-color: var(--bg-panel) !important;
    border: 1px solid var(--border-dim) !important;
    border-radius: 8px !important;
}
[data-testid="stExpander"] summary {
    color: var(--text-pure) !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    padding: 0.6rem 1rem !important;
}
[data-testid="stExpander"] * { color: var(--text-pure) !important; }
.stButton > button, .stDownloadButton > button {
    border-radius: 6px;
    font-weight: 600;
    font-size: 12.5px;
    min-height: 36px;
    border: 1px solid var(--border-dim);
    background: rgba(255,255,255,0.02);
    color: var(--text-pure) !important;
    transition: all 0.15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: var(--accent-cyan);
    color: var(--accent-cyan) !important;
    background: rgba(0, 229, 255, 0.03);
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, var(--accent-cyan), var(--accent-blue));
    color: #000000 !important;
    border: none;
    font-weight: 700;
}
.stButton > button[kind="primary"]:hover {
    filter: brightness(1.1);
    color: #000000 !important;
}
div[data-testid="stFileUploader"] {
    background: var(--bg-void);
    border: 1px dashed rgba(255,255,255,0.1);
    border-radius: 8px;
    padding: 0.8rem;
}
div[data-testid="stFileUploader"]:hover {
    border-color: var(--accent-cyan);
}
[data-testid="stWidgetLabel"] label {
    color: var(--text-pure) !important;
    font-weight: 600 !important;
    font-size: 12px !important;
}
[data-baseweb="select"] * {
    color: var(--text-pure) !important;
    background-color: transparent !important;
}
[data-baseweb="menu"] * {
    color: var(--text-pure) !important;
    background-color: var(--bg-panel) !important;
}
[data-testid="stSelectbox"] > div > div {
    background-color: var(--bg-void) !important;
    border: 1px solid var(--border-dim) !important;
    border-radius: 6px !important;
}
[data-testid="stSelectbox"] > div > div:hover {
    border-color: var(--accent-cyan) !important;
}
.status {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    border: 1px solid rgba(0, 230, 118, 0.2);
    background: rgba(0, 230, 118, 0.04);
    color: var(--accent-green) !important;
    padding: 4px 10px;
    border-radius: 16px;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-top: 4px;
}
.dot {
    width: 5px; height: 5px;
    background: var(--accent-green);
    border-radius: 50%;
    box-shadow: 0 0 8px var(--accent-green);
}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stHeader"] {display: none;}
</style>
""", unsafe_allow_html=True)

# -------------------------- PLOTLY STYLING --------------------------
PLOT_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#FFFFFF", size=11),
    margin=dict(l=10, r=10, t=36, b=12),
    xaxis=dict(
        showgrid=True, gridcolor="rgba(255,255,255,0.03)", zeroline=False,
        tickfont=dict(color="#FFFFFF", size=10),
        title_font=dict(color="#FFFFFF", size=11)
    ),
    yaxis=dict(
        showgrid=True, gridcolor="rgba(255,255,255,0.03)", zeroline=False,
        tickfont=dict(color="#FFFFFF", size=10),
        title_font=dict(color="#FFFFFF", size=11)
    ),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#FFFFFF", size=10)),
    hoverlabel=dict(bgcolor="#131C2E", font_size=11, font_family="Inter", font_color="#FFFFFF", bordercolor="#2979FF")
)

def style_chart(fig, height=None):
    fig.update_layout(**PLOT_LAYOUT)
    if height:
        fig.update_layout(height=height)
    fig.for_each_annotation(lambda a: a.update(font=dict(color="#FFFFFF")))
    fig.update_layout(coloraxis_colorbar=dict(
        tickfont=dict(color="#FFFFFF"),
        title=dict(font=dict(color="#FFFFFF"))
    ))
    return fig

# -------------------------- CORE LOGIC --------------------------
def hero(kicker, title, subtitle):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{kicker}</div>'
        f'<div class="hero-title">{title}</div><div class="hero-sub">{subtitle}</div></div>',
        unsafe_allow_html=True
    )

def _locate_model():
    """Return (path, is_zip) for the first model file found, else (None, False)."""
    direct = [
        BASE / "models" / "sentinel_temporal_model.joblib",
        BASE / "models" / "model.joblib",
        BASE / "sentinel_temporal_model.joblib",
        BASE / "model.joblib",
    ]
    for p in direct:
        if p.exists():
            return p, False
    for zp in sorted(BASE.rglob("*.zip")):
        try:
            with zipfile.ZipFile(zp) as z:
                if any(n.endswith(".joblib") for n in z.namelist()):
                    return zp, True
        except Exception:
            continue
    for jp in sorted(BASE.rglob("*.joblib")):
        return jp, False
    return None, False

def load_model():
    path, is_zip = _locate_model()
    if path is None:
        st.error(
            "### Model file not found\n\n"
            "Place `sentinel_temporal_model.joblib` inside a `models/` folder "
            "at the root of your GitHub repository, then reboot the app."
        )
        st.stop()

    try:
        if is_zip:
            with zipfile.ZipFile(path) as z:
                name = next(n for n in z.namelist() if n.endswith(".joblib"))
                with z.open(name) as f:
                    m = joblib.load(io.BytesIO(f.read()))
        else:
            m = joblib.load(path)
        return m, list(m.feature_names_in_)
    except Exception as e:
        try:
            rel = path.relative_to(BASE)
        except ValueError:
            rel = path
        st.error(
            f"### Could not load model\n\n"
            f"**Fidef load_model():
    path, is_zip = _locate_model()
    if path is None:
        st.error(
            "### Model file not found\n\n"
            "Place your model file (`.joblib` or `.zip`) at the root of your "
            "GitHub repository or inside a `models/` folder, then reboot the app."
        )
        st.stop()

    try:
        if is_zip:
            with zipfile.ZipFile(path) as z:
                joblibs = [n for n in z.namelist() if n.endswith(".joblib")]
                if not joblibs:
                    st.error(f"### No `.joblib` file inside `{path.name}`")
                    st.stop()
                with z.open(joblibs[0]) as f:
                    loaded = joblib.load(io.BytesIO(f.read()))
        else:
            loaded = joblib.load(path)

        # Case 1: the file contains a dictionary (your current situation)
        if isinstance(loaded, dict):
            model_keys = ["model", "sk_model", "classifier", "estimator",
                          "clf", "trained_model", "gbm", "lgbm_model"]
            feature_keys = ["feature_names", "features", "columns",
                            "feature_columns", "feature_names_in_",
                            "feature_list", "input_features"]

            model = next((loaded[k] for k in model_keys if k in loaded), None)
            features = next((loaded[k] for k in feature_keys if k in loaded), None)

            if model is None or features is None:
                st.error(
                    "### Model file is a dictionary but keys were not recognized.\n\n"
                    f"**Keys found inside the file:** `{list(loaded.keys())}`\n\n"
                    "**Fix:** open `load_model()` in `app.py` and add the correct "
                    "key name to `model_keys` and `feature_keys` in the lists above."
                )
                st.stop()

            return model, list(features)

        # Case 2: the file is the model itself (works with standard sklearn/xgb)
        if not hasattr(loaded, "feature_names_in_"):
            st.error(
                "### Loaded object is neither a dictionary nor a model with "
                "`feature_names_in_`.\n\n"
                f"**Type loaded:** `{type(loaded).__name__}`\n\n"
                "Make sure you saved the file with `joblib.dump(model, ...)` "
                "or `joblib.dump({'model': model, 'feature_names': [...]}, ...)`."
            )
            st.stop()

        return loaded, list(loaded.feature_names_in_)

    except Exception as e:
        try:
            rel = path.relative_to(BASE)
        except ValueError:
            rel = path
        st.error(
            f"### Could not load model\n\n"
            f"**File:** `{rel}`\n\n"
            f"**Error:** `{type(e).__name__}: {e}`"
        )
        st.stop()

def generate_demo_data():
    cols = ["Company_ID", "Analysis_Year"]
    for period in PERIODS:
        cols.extend([f"{period}_{field}" for field in RAW_FIELDS])
    demo_df = pd.DataFrame(columns=cols)
    demo_df["Company_ID"] = [f"DEMO-{i+1}" for i in range(5)]
    demo_df["Analysis_Year"] = [2024] * 5
    for col in cols[2:]:
        demo_df[col] = np.random.uniform(10000, 5000000, 5)
    demo_df["1_total_assets"] = demo_df["1_total_assets"] * 1.5
    demo_df["2_total_revenue"] = demo_df["2_total_revenue"] * 2.0
    demo_df["3_total_long_term_debt"] = demo_df["3_total_long_term_debt"] * 0.1
    return demo_df

def safe_divide(a, b):
    b = b.replace(0, np.nan)
    return (a / b).replace([np.inf, -np.inf], np.nan)

def build_features(raw):
    df = raw.copy()
    for period in PERIODS:
        p = f"{period}_"
        missing = [p + f for f in RAW_FIELDS if p + f not in df.columns]
        if missing:
            raise ValueError(f"Missing required financial input columns ({len(missing)}).")
        for field in RAW_FIELDS:
            df[p + field] = pd.to_numeric(df[p + field], errors="coerce")
        c = lambda name: df[p + name]
        ratios = {
            "current_ratio": safe_divide(c("current_assets"), c("total_current_liabilities")),
            "liabilities_to_assets": safe_divide(c("total_liabilities"), c("total_assets")),
            "long_term_debt_to_assets": safe_divide(c("total_long_term_debt"), c("total_assets")),
            "current_liabilities_to_assets": safe_divide(c("total_current_liabilities"), c("total_assets")),
            "working_capital_to_assets": safe_divide(c("current_assets")-c("total_current_liabilities"), c("total_assets")),
            "net_profit_margin": safe_divide(c("net_income"), c("total_revenue")),
            "gross_profit_margin": safe_divide(c("gross_profit"), c("total_revenue")),
            "ebitda_margin": safe_divide(c("ebitda"), c("total_revenue")),
            "return_on_assets": safe_divide(c("net_income"), c("total_assets")),
            "asset_turnover": safe_divide(c("total_revenue"), c("total_assets")),
            "receivables_to_revenue": safe_divide(c("total_receivables"), c("total_revenue")),
            "inventory_to_assets": safe_divide(c("inventory"), c("total_assets")),
            "retained_earnings_to_assets": safe_divide(c("retained_earnings"), c("total_assets")),
        }
        for name, values in ratios.items():
            df[p + name] = values
    return df

def prepare_input(upload, features):
    df = upload.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = build_features(df)
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Model input is missing {len(missing)} features: {', '.join(missing[:8])}")
    X = df[features].apply(pd.to_numeric, errors="coerce")
    return df, X

def risk_band(p):
    if p >= .50: return "Critical"
    if p >= THRESHOLD: return "Elevated"
    return "Lower"

def read_shap():
    candidates = [
        BASE / "reports" / "shap" / "shap_global_feature_importance.csv",
        BASE / "reports" / "shap_global_feature_importance.csv",
        BASE / "shap_global_feature_importance.csv",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        found = sorted(BASE.rglob("shap*.csv"))
        path = found[0] if found else None
    if path is None:
        return None
    try:
        d = pd.read_csv(path)
        if d.empty: return None
        fc = next((c for c in d.columns if c.lower() in {"feature","features","feature_name"}), d.columns[0])
        vc = next((c for c in d.columns if any(k in c.lower() for k in ["mean_abs","importance","shap_value"])), d.columns[1] if len(d.columns) > 1 else None)
        if vc is None: return None
        d = d[[fc, vc]].copy()
        d.columns = ["Feature", "Importance"]
        d["Importance"] = pd.to_numeric(d["Importance"], errors="coerce")
        return d.dropna().sort_values("Importance", ascending=False)
    except Exception:
        return None

def score_companies(model, features, raw):
    prepared, X = prepare_input(raw, features)
    probs = model.predict_proba(X)[:, 1]
    out = prepared.copy()
    out["Bankruptcy_Probability"] = probs
    out["Risk_Band"] = [risk_band(float(p)) for p in probs]
    return out

def show_results_overview(results):
    if results is None or results.empty:
        st.info("Upload a company CSV in the workspace below to populate live portfolio analytics.")
        return
    counts = results["Risk_Band"].value_counts()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Companies Scanned", f"{len(results):,}")
    k2.metric("Critical Risk", f"{counts.get('Critical', 0):,}")
    k3.metric("Elevated Risk", f"{counts.get('Elevated', 0):,}")
    k4.metric("Lower Risk", f"{counts.get('Lower', 0):,}")
    st.markdown("<div style='margin-bottom: 0.8rem;'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.6, 1])
    with left:
        with st.container(border=True):
            st.markdown("#### Portfolio Risk Distribution")
            fig = px.histogram(results, x="Bankruptcy_Probability", nbins=28, color_discrete_sequence=["#00E5FF"])
            fig.add_vline(x=THRESHOLD, line_dash="dash", line_color="#FACC15", annotation_text="Threshold", annotation_font_color="#FFFFFF")
            fig.update_layout(xaxis_title="Predicted Probability", yaxis_title="Companies")
            style_chart(fig, height=240)
            st.plotly_chart(fig, use_container_width=True)
    with right:
        with st.container(border=True):
            st.markdown("#### Risk Composition")
            bd = results["Risk_Band"].value_counts().rename_axis("Risk band").reset_index(name="Companies")
            fig = px.pie(bd, names="Risk band", values="Companies", hole=.7, color="Risk band", color_discrete_map={"Critical": "#FF3D00", "Elevated": "#FACC15", "Lower": "#00E676"})
            style_chart(fig, height=240)
            fig.update_traces(textfont=dict(color="#FFFFFF", size=11), insidetextfont=dict(color="#FFFFFF"))
            st.plotly_chart(fig, use_container_width=True)
    with st.container(border=True):
        st.markdown("#### Highest-Risk Companies")
        cols = [c for c in ["Company_ID", "Analysis_Year", "Bankruptcy_Probability", "Risk_Band"] if c in results.columns]
        st.dataframe(results[cols].sort_values("Bankruptcy_Probability", ascending=False).head(10), use_container_width=True, hide_index=True)
        st.download_button("Export Scored Portfolio", results.to_csv(index=False).encode(), "sentinel_scored_portfolio.csv", "text/csv")

# -------------------------- LOAD MODEL --------------------------
model, FEATURES = load_model()
shap_data = read_shap()

# -------------------------- SIDEBAR --------------------------
with st.sidebar:
    st.markdown('<div class="brandmark">◈ SENTI<span>NEL</span></div><div class="branddesc">Financial Risk Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<span class="status"><span class="dot"></span> SYSTEM ONLINE</span>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    page = st.radio("Navigation", ["◈  Command Center", "⌕  Company Deep Dive", "✧  AI & Model", "▤  Methodology"], label_visibility="collapsed")
    st.divider()
    st.markdown('<div style="font-size: 9px; text-transform: uppercase; letter-spacing: 1.5px; color: #94A3B8 !important; font-weight: 700;">Operating Threshold</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-family: DM Mono; color: #00E5FF !important; font-size: 22px; font-weight: 600;">{THRESHOLD:.2%}</div>', unsafe_allow_html=True)
    st.caption("Research prototype · Not a credit rating")

results = st.session_state.get("sentinel_results")

# -------------------------- COMMAND CENTER --------------------------
if page == "◈  Command Center":
    hero("SENTINEL / PORTFOLIO INTELLIGENCE", "Financial Risk Command Center.", "One workspace for portfolio exposure, company risk signals and model intelligence. Upload a financial dataset to activate live portfolio monitoring.")

    if results is None:
        with st.container(border=True):
            st.markdown("### 📥 Download Demo Data to Test Sentinel")
            st.markdown(
                """
                <div style="background: rgba(0, 229, 255, 0.06); border: 1px solid rgba(0, 229, 255, 0.25); border-radius: 8px; padding: 0.9rem 1.1rem; margin-bottom: 0.8rem;">
                    <span style="color: #00E5FF; font-weight: 700; font-size: 0.9rem;">⚠️ IMPORTANT: This demo data was NEVER seen by the model during training.</span><br>
                    <span style="color: #FFFFFF; font-size: 0.85rem;">The Sentinel model was trained on historical financial statements from 2001–2014. The demo file below contains <b>synthetic companies</b> generated specifically for this test. They were not used in model development, validation, or threshold tuning. You can download it and upload it to see genuine out-of-sample predictions.</span>
                </div>
                """, unsafe_allow_html=True
            )
            demo_df = generate_demo_data()
            st.download_button(
                label="📥 Download Demo CSV (Unseen by Model)",
                data=demo_df.to_csv(index=False).encode(),
                file_name="sentinel_demo_data.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
                help="This data is synthetic and was not part of the model's training set."
            )
            st.caption("The demo file follows the exact 54-column schema required by the model. Upload it below to generate live predictions.")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test ROC-AUC", "0.9021", "Discrimination")
        k2.metric("Test PR-AUC", "0.3301", "Imbalanced test set")
        k3.metric("Recall", "86.11%", "62 of 72 failures flagged")
        k4.metric("Balanced Accuracy", "82.63%", "Test set")

        st.markdown("<div style='margin-bottom: 0.8rem;'></div>", unsafe_allow_html=True)

        left, right = st.columns([1.6, 1])
        with left:
            with st.container(border=True):
                st.markdown("#### Model Evaluation Profile")
                metric_df = pd.DataFrame({"Metric": ["ROC-AUC", "PR-AUC", "Recall", "Precision", "Balanced Accuracy"], "Score": [.90205, .33008, .86111, .09779, .82629]})
                fig = px.bar(metric_df, x="Score", y="Metric", orientation="h", text=metric_df["Score"].map(lambda x: f"{x:.1%}"), color="Score", color_continuous_scale=["#2979FF", "#00E5FF"])
                style_chart(fig, height=240)
                fig.update_layout(showlegend=False, coloraxis_showscale=False)
                fig.update_xaxes(range=[0, 1], tickformat=".0%", title="Score")
                fig.update_yaxes(title="")
                fig.update_traces(textfont=dict(color="#FFFFFF", size=11), marker=dict(cornerradius=3))
                st.plotly_chart(fig, use_container_width=True)
        with right:
            with st.container(border=True):
                st.markdown("#### Test-Set Classification")
                cm = np.array([[2171, 572], [10, 62]])
                fig = px.imshow(cm, text_auto=True, aspect="auto", x=["Pred Alive", "Pred Bankrupt"], y=["Act Alive", "Act Bankrupt"], color_continuous_scale=[[0, "#0E1524"], [.5, "#2979FF"], [1, "#00E5FF"]])
                style_chart(fig, height=240)
                fig.update_xaxes(title="")
                fig.update_yaxes(title="")
                fig.update_traces(textfont=dict(color="#FFFFFF", size=14))
                st.plotly_chart(fig, use_container_width=True)

        with st.container(border=True):
            st.markdown("### Upload Your Company Data")
            uploaded = st.file_uploader("Drop your financial CSV here", type=["csv"], key="command_upload")
            if uploaded is not None:
                try:
                    incoming = pd.read_csv(uploaded)
                    st.caption(f"Loaded {len(incoming):,} rows and {len(incoming.columns):,} columns.")
                    if st.button("Analyse Portfolio", type="primary", use_container_width=True):
                        with st.spinner("Engineering financial ratios and scoring companies..."):
                            st.session_state["sentinel_results"] = score_companies(model, FEATURES, incoming)
                        st.rerun()
                except Exception as exc:
                    st.error(f"Could not process the uploaded CSV: {exc}")
    else:
        st.success(f"Live portfolio loaded · {len(results):,} company records scored.")
        show_results_overview(results)
        with st.container(border=True):
            st.markdown("#### Manage Portfolio")
            col1, col2 = st.columns(2)
            with col1:
                uploaded = st.file_uploader("Replace current portfolio CSV", type=["csv"], key="replace_upload")
                if uploaded is not None and st.button("Score Replacement File", type="primary", use_container_width=True):
                    try:
                        st.session_state["sentinel_results"] = score_companies(model, FEATURES, pd.read_csv(uploaded))
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not process file: {exc}")
            with col2:
                st.markdown("<div style='margin-top: 22px;'></div>", unsafe_allow_html=True)
                if st.button("Clear Current Portfolio", use_container_width=True):
                    st.session_state.pop("sentinel_results", None)
                    st.rerun()

# -------------------------- COMPANY DEEP DIVE --------------------------
elif page == "⌕  Company Deep Dive":
    hero("COMPANY INTELLIGENCE", "Look beneath the headline risk score.", "Explore an individual company's estimated bankruptcy risk, compare the score with Sentinel's operating threshold and inspect the underlying financial inputs.")
    if results is None or results.empty:
        st.info("Start by uploading and scoring a portfolio in the Command Center.")
    else:
        ids = results["Company_ID"].astype(str) if "Company_ID" in results.columns else results.index.astype(str)
        selected = st.selectbox("Select Company Record", ids.tolist())
        idx = ids[ids == selected].index[0]
        row = results.loc[idx]
        prob = float(row["Bankruptcy_Probability"])
        band = row["Risk_Band"]
        a, b, c = st.columns([1.2, 1, 1])
        a.metric("Estimated Bankruptcy Probability", f"{prob:.2%}")
        b.metric("Risk Classification", band)
        c.metric("Operating Threshold", f"{THRESHOLD:.2%}")
        st.markdown("<div style='margin-bottom: 0.8rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=prob*100, number={"suffix": "%", "font": {"color": "#FFFFFF", "size": 44, "family": "Plus Jakarta Sans"}},
                title={"text": "Estimated Probability", "font": {"color": "#94A3B8", "size": 13}},
                gauge={"axis": {"range": [0, 100], "tickcolor": "#FFFFFF", "tickfont": {"color": "#FFFFFF"}}, "bar": {"color": "#00E5FF"}, "bgcolor": "rgba(0,0,0,0)", "bordercolor": "rgba(255,255,255,0.08)",
                       "steps": [{"range": [0, THRESHOLD*100], "color": "rgba(0, 230, 118, 0.12)"}, {"range": [THRESHOLD*100, 50], "color": "rgba(250, 204, 21, 0.12)"}, {"range": [50, 100], "color": "rgba(255, 61, 0, 0.12)"}],
                       "threshold": {"line": {"color": "#FACC15", "width": 3}, "thickness": .7, "value": THRESHOLD*100}}
            ))
            style_chart(gauge, height=260)
            st.plotly_chart(gauge, use_container_width=True)
        with st.container(border=True):
            st.markdown("#### Financial Statement Profile")
            period_tabs = st.tabs(["Period 1", "Period 2", "Period 3"])
            for period, tab in zip(PERIODS, period_tabs):
                with tab:
                    cols = [f"{period}_{f}" for f in RAW_FIELDS if f"{period}_{f}" in row.index]
                    values = pd.DataFrame({"Financial Variable": [c.replace(f"{period}_", "").replace("_", " ").title() for c in cols], "Value": [row[c] for c in cols]})
                    st.dataframe(values, use_container_width=True, hide_index=True)
        with st.container(border=True):
            st.markdown("#### Model Feature Values")
            feature_values = pd.DataFrame({"Feature": FEATURES, "Value": [row.get(f, np.nan) for f in FEATURES]})
            st.dataframe(feature_values, use_container_width=True, hide_index=True)

# -------------------------- AI & MODEL --------------------------
elif page == "✧  AI & Model":
    hero("MODEL INTELLIGENCE", "Performance, explainability and model behaviour.", "A consolidated view of predictive performance, classification trade-offs and the financial variables that most influence Sentinel's model.")
    tab1, tab2, tab3 = st.tabs(["Performance Overview", "SHAP Explainability", "Decision Logic"])
    with tab1:
        vals = [("PR-AUC", "0.3301"), ("ROC-AUC", "0.9021"), ("Recall", "86.11%"), ("Precision", "9.78%"), ("F1 Score", "0.1756"), ("F2 Score", "0.3362"), ("Accuracy", "79.33%"), ("Balanced Accuracy", "82.63%")]
        cols = st.columns(4)
        for i, (label, value) in enumerate(vals):
            cols[i % 4].metric(label, value)
        st.markdown("<div style='margin-bottom: 0.8rem;'></div>", unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                st.markdown("#### Confusion Matrix")
                cm = np.array([[2171, 572], [10, 62]])
                fig = px.imshow(cm, text_auto=True, aspect="auto", x=["Predicted Alive", "Predicted Bankrupt"], y=["Actual Alive", "Actual Bankrupt"], color_continuous_scale=[[0, "#0E1524"], [.5, "#2979FF"], [1, "#00E5FF"]])
                style_chart(fig, height=250)
                fig.update_traces(textfont=dict(color="#FFFFFF", size=14))
                st.plotly_chart(fig, use_container_width=True)
        with right:
            with st.container(border=True):
                st.markdown("#### Precision vs Recall")
                pr = pd.DataFrame({"Metric": ["Precision", "Recall"], "Value": [.09779, .86111]})
                fig = px.bar(pr, x="Metric", y="Value", text=pr["Value"].map(lambda x: f"{x:.1%}"), color="Metric", color_discrete_map={"Precision": "#2979FF", "Recall": "#00E676"})
                style_chart(fig, height=250)
                fig.update_layout(showlegend=False)
                fig.update_yaxes(range=[0, 1], tickformat=".0%", title="")
                fig.update_xaxes(title="")
                fig.update_traces(textfont=dict(color="#FFFFFF", size=13), marker=dict(cornerradius=3))
                st.plotly_chart(fig, use_container_width=True)
        st.warning("The test set has 2.56% bankruptcy prevalence (72 of 2,815 records), much lower than training and validation prevalence. This contributes to low precision despite high recall. The test set was not used for threshold tuning.")
    with tab2:
        if shap_data is None:
            st.warning("SHAP importance report not found. Please ensure `shap_global_feature_importance.csv` is uploaded to `reports/shap/` in your repository.")
        else:
            left, right = st.columns([1.6, 1])
            with left:
                with st.container(border=True):
                    st.markdown("#### Global Feature Influence")
                    top = shap_data.head(15).sort_values("Importance", ascending=True)
                    fig = px.bar(top, x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale=["#2979FF", "#00E5FF"])
                    style_chart(fig, height=320)
                    fig.update_layout(coloraxis_showscale=False, xaxis=dict(title=dict(text="Mean |SHAP value|", font=dict(color="#FFFFFF", size=12)), tickfont=dict(color="#FFFFFF")), yaxis=dict(title="", tickfont=dict(color="#FFFFFF")))
                    fig.update_traces(marker=dict(cornerradius=3))
                    st.plotly_chart(fig, use_container_width=True)
            with right:
                with st.container(border=True):
                    st.markdown("#### Leading Signals")
                    st.dataframe(shap_data.head(8), use_container_width=True, hide_index=True)
            st.caption("Global SHAP importance describes average contribution magnitude. It does not establish causation or explain the direction of influence for an individual company.")
    with tab3:
        a, b, c = st.columns(3)
        a.metric("Lower Risk", f"< {THRESHOLD:.2%}")
        b.metric("Elevated Risk", f"{THRESHOLD:.2%} – 49.99%")
        c.metric("Critical Risk", "≥ 50.00%")
        st.markdown("<div style='margin-bottom: 0.8rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("#### How the Decision is Made")
            st.write("The model estimates a probability for each company. Sentinel applies the operating threshold selected using validation data to group results into risk bands.")
            st.progress(THRESHOLD)
            st.caption(f"Operating threshold: {THRESHOLD:.6f}. The threshold is not a guarantee of failure; it is a classification decision point.")
            st.markdown("#### Model Architecture")
            st.write("Gradient Boosting Classifier · 93 input features · 54 raw financial variables + 39 engineered ratios.")

# -------------------------- METHODOLOGY --------------------------
elif page == "▤  Methodology":
    hero("TRANSPARENCY & GOVERNANCE", "A model you can inspect.", "Review the data inputs, feature construction, temporal evaluation design and intended-use limitations behind Sentinel.")
    a, b, c, d = st.columns(4)
    a.metric("Raw Financial Fields", "54", "18 per period")
    b.metric("Engineered Ratios", "39", "13 per period")
    c.metric("Total Model Inputs", "93", "Final feature set")
    d.metric("Model Family", "Gradient Boosting")
    st.markdown("<div style='margin-bottom: 0.8rem;'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.15, 1])
    with left:
        with st.container(border=True):
            st.markdown("#### Feature Engineering Map")
            ratio_df = pd.DataFrame({"Financial Ratio": RATIO_FIELDS})
            st.dataframe(ratio_df, use_container_width=True, hide_index=True)
    with right:
        with st.container(border=True):
            st.markdown("#### Development & Evaluation Timeline")
            timeline = pd.DataFrame({"Stage": ["Training", "Validation", "Final Test"], "Period": ["2001–2014", "2015", "2016–2018"], "Records": [3142, 233, 2815], "Bankruptcy Prevalence": ["12.83%", "11.59%", "2.56%"]})
            st.dataframe(timeline, use_container_width=True, hide_index=True)
            st.markdown("#### Data Separation")
            st.write("Company overlap between training, validation and test partitions was zero. The final test period was held out from model selection and threshold tuning.")
    with st.container(border=True):
        st.markdown("#### Intended Use and Limitations")
        st.warning("Sentinel is a research prototype for financial-risk analysis. It is not a credit rating, investment recommendation or substitute for professional due diligence. Model predictions depend on input quality and may produce false positives and false negatives.")
        st.caption("Period labels 1, 2 and 3 preserve the source dataset's period ordering.")

st.markdown('<div style="border-top:1px solid rgba(255,255,255,0.04);padding-top:12px;margin-top:24px;color:#94A3B8 !important;font-size:10px;letter-spacing:1px;text-align:center;font-weight:500;">◈ SENTINEL / FINANCIAL RISK INTELLIGENCE / RESEARCH PROTOTYPE</div>', unsafe_allow_html=True)
