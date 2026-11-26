import html
import inspect
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

# =====================================================
# 1. PAGE CONFIG & VERSION-SAFE HELPERS
# =====================================================

st.set_page_config(
    page_title="GameScope BI · Executive Market Intelligence",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _supports_stretch_width() -> bool:
    try:
        parts = [int(p) for p in st.__version__.split(".")[:2]]
        return tuple(parts) >= (1, 50)
    except Exception:
        return False


STRETCH_KW = {"width": "stretch"} if _supports_stretch_width() else {"use_container_width": True}
SUPPORTS_ON_SELECT = "on_select" in inspect.signature(st.plotly_chart).parameters


def render_chart(fig: go.Figure, key: str | None = None, selectable: bool = False):
    kwargs = dict(STRETCH_KW)
    if key is not None:
        kwargs["key"] = key
    if selectable and SUPPORTS_ON_SELECT:
        kwargs["on_select"] = "rerun"
        kwargs["selection_mode"] = "points"
    return st.plotly_chart(fig, **kwargs)


# =====================================================
# 2. EXECUTIVE OBSIDIAN-NAVY & ROYAL PURPLE DESIGN SYSTEM
# =====================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background:
        radial-gradient(900px circle at 92% -5%, rgba(124, 58, 237, 0.16), transparent 55%),
        radial-gradient(700px circle at 8% 12%, rgba(56, 189, 248, 0.08), transparent 50%),
        #060913;
    color: #e2e8f0;
}

[data-testid="stHeader"] {
    background: rgba(6, 9, 19, 0.78);
    backdrop-filter: blur(14px);
    border-bottom: 1px solid rgba(148, 163, 184, 0.10);
}

.block-container {
    padding-top: 1.25rem;
    padding-bottom: 3rem;
    max-width: 1520px;
}

/* SIDEBAR CONTROL RAIL */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #090e1c 0%, #060913 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.12);
}

section[data-testid="stSidebar"] * {
    color: #cbd5e1;
}

.brand-box {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 4px 0 8px 0;
}

.brand-logo {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: linear-gradient(135deg, #6366f1, #9333ea);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.2rem;
    box-shadow: 0 6px 18px rgba(124, 58, 237, 0.35);
}

.brand-name {
    font-size: 1.15rem;
    font-weight: 800;
    color: #f8fafc;
    letter-spacing: -0.02em;
    line-height: 1.1;
}

.brand-tag {
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    color: #818cf8;
    text-transform: uppercase;
    margin-top: 2px;
}

.sidebar-group-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #64748b;
    margin: 10px 0 6px 0;
}

/* EXECUTIVE TOP BAR */
.exec-header {
    background: rgba(12, 18, 34, 0.85);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 16px;
    padding: 18px 24px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
}

.exec-title-row {
    display: flex;
    align-items: center;
    gap: 10px;
}

.live-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #2dd4bf;
    box-shadow: 0 0 10px #2dd4bf;
    display: inline-block;
}

.exec-title {
    margin: 0;
    font-size: 1.5rem;
    font-weight: 800;
    color: #f8fafc;
    letter-spacing: -0.025em;
}

.exec-sub {
    margin: 4px 0 0 0;
    color: #94a3b8;
    font-size: 0.84rem;
}

.exec-meta-group {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}

.meta-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 500;
    padding: 6px 12px;
    border-radius: 9px;
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid rgba(148, 163, 184, 0.18);
    color: #cbd5e1;
}

.meta-chip-accent {
    background: rgba(124, 58, 237, 0.16);
    border-color: rgba(167, 139, 250, 0.4);
    color: #e9d5ff;
}

/* ACTIVE SLICER RIBBON */
.slicer-ribbon {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 16px;
    padding: 0 2px;
}

.slicer-label {
    font-size: 0.74rem;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-right: 4px;
}

.slicer-tag {
    background: rgba(15, 23, 42, 0.8);
    border: 1px solid rgba(99, 102, 241, 0.28);
    color: #c7d2fe;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
}

/* BENTO KPI CARDS */
.bento-kpi {
    position: relative;
    overflow: hidden;
    background: linear-gradient(165deg, #10182e 0%, #0b1120 100%);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 16px;
    padding: 18px 20px 16px 20px;
    min-height: 138px;
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}

.bento-kpi::after {
    content: "";
    position: absolute;
    top: -40px;
    right: -40px;
    width: 110px;
    height: 110px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(139, 92, 246, 0.18), transparent 70%);
    pointer-events: none;
}

.bento-kpi:hover {
    transform: translateY(-3px);
    border-color: rgba(167, 139, 250, 0.5);
    box-shadow: 0 14px 30px rgba(0, 0, 0, 0.35);
}

.bento-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.bento-label {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #94a3b8;
}

.bento-icon {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: rgba(99, 102, 241, 0.14);
    border: 1px solid rgba(129, 140, 248, 0.25);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.95rem;
}

.bento-val {
    font-size: 1.75rem;
    font-weight: 800;
    color: #f8fafc;
    margin-top: 10px;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.bento-val-title {
    font-size: 1.22rem;
    margin-top: 13px;
}

.bento-foot {
    margin-top: 8px;
    font-size: 0.76rem;
    color: #94a3b8;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.bento-foot strong {
    color: #c4b5fd;
    font-weight: 600;
}

.bento-bar-bg {
    margin-top: 10px;
    height: 4px;
    width: 100%;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.12);
    overflow: hidden;
}

.bento-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #6366f1, #a855f7, #38bdf8);
}

/* CLEAN UNDERLINE NAVIGATION TABS */
.stTabs [data-baseweb="tab-list"] {
    gap: 24px;
    background: transparent;
    border-bottom: 1px solid rgba(148, 163, 184, 0.14);
    padding: 0 4px;
    margin-bottom: 18px;
}

.stTabs [data-baseweb="tab"] {
    height: 44px;
    padding: 0 4px;
    background: transparent;
    border-radius: 0;
    font-size: 0.88rem;
    font-weight: 600;
    color: #64748b;
    border-bottom: 2px solid transparent;
    transition: color 0.18s ease;
}

.stTabs [data-baseweb="tab"]:hover {
    color: #cbd5e1;
}

.stTabs [aria-selected="true"] {
    background: transparent !important;
    color: #f8fafc !important;
    border-bottom: 2px solid #a855f7 !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: #a855f7 !important;
}

/* SECTION HEADERS */
.sec-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px;
    margin: 18px 0 10px 0;
}

.sec-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #f1f5f9;
    letter-spacing: -0.01em;
}

.sec-sub {
    font-size: 0.78rem;
    color: #64748b;
}

/* CHART PANELS & TABLES */
div[data-testid="stPlotlyChart"] {
    background: #0c1222;
    border: 1px solid rgba(148, 163, 184, 0.13);
    border-radius: 16px;
    padding: 10px 12px 4px 12px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.24);
    transition: border-color 0.2s ease;
}

div[data-testid="stPlotlyChart"]:hover {
    border-color: rgba(129, 140, 248, 0.42);
}

div[data-testid="stDataFrame"] {
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 14px;
    overflow: hidden;
}

/* BATTLE ARENA CARDS */
.arena-card {
    background: linear-gradient(160deg, #10182e 0%, #0b1120 100%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 16px;
    padding: 18px 20px;
}

.arena-winner {
    border-color: rgba(168, 85, 247, 0.65);
    box-shadow: 0 0 24px rgba(168, 85, 247, 0.15);
}

.vs-split-wrap {
    background: #0c1222;
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
    padding: 12px 16px;
    margin: 12px 0 16px 0;
}

.vs-bar {
    height: 10px;
    border-radius: 999px;
    overflow: hidden;
    display: flex;
    background: #1e293b;
    margin-top: 8px;
}

/* INSIGHT CARDS */
.insight-tile {
    background: linear-gradient(165deg, #0f172b 0%, #0b1020 100%);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 12px;
}

.insight-tag {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    padding: 3px 8px;
    border-radius: 6px;
    background: rgba(124, 58, 237, 0.18);
    color: #c4b5fd;
    margin-bottom: 8px;
}

.insight-tag-cyan {
    background: rgba(56, 189, 248, 0.15);
    color: #7dd3fc;
}

.insight-text {
    font-size: 0.85rem;
    color: #cbd5e1;
    line-height: 1.55;
}

/* INPUTS & BUTTONS */
div[data-testid="stTextInput"] input {
    background: #0c1222 !important;
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
    border-radius: 11px !important;
    color: #f8fafc !important;
}

.stButton button, .stDownloadButton button {
    border-radius: 10px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(15, 23, 42, 0.85);
    color: #e2e8f0;
    font-weight: 600;
    font-size: 0.82rem;
    transition: all 0.18s ease;
}

.stButton button:hover, .stDownloadButton button:hover {
    background: rgba(124, 58, 237, 0.25);
    border-color: #a855f7;
    color: #ffffff;
}

hr {
    border-color: rgba(148, 163, 184, 0.10);
}
</style>
""",
    unsafe_allow_html=True,
)


# =====================================================
# 3. DATA LOADING, CLEANING & DYNAMIC CLUSTERING
# =====================================================

REQUIRED_COLUMNS = [
    "Name",
    "Platform",
    "Genre",
    "Year",
    "NA_Sales",
    "EU_Sales",
    "JP_Sales",
    "Other_Sales",
    "Global_Sales",
]

DEFAULT_LOCAL_FILES = [
    Path("video_game_analysis_cleaned.csv"),
    Path("vgsales.csv"),
]

PALETTE = ["#8b5cf6", "#6366f1", "#38bdf8", "#2dd4bf", "#e879f9", "#f472b6", "#fbbf24"]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lower_lookup = {c.lower(): c for c in df.columns}
    aliases = {
        "Name": ["name", "title", "game"],
        "Platform": ["platform", "console"],
        "Genre": ["genre", "category"],
        "Year": ["year", "year_of_release", "release_year"],
        "NA_Sales": ["na_sales", "north_america_sales"],
        "EU_Sales": ["eu_sales", "europe_sales"],
        "JP_Sales": ["jp_sales", "japan_sales"],
        "Other_Sales": ["other_sales", "rest_of_world_sales"],
        "Global_Sales": ["global_sales", "total_sales"],
    }
    rename_map = {}
    for target, cands in aliases.items():
        if target not in df.columns:
            for cand in cands:
                if cand in lower_lookup:
                    rename_map[lower_lookup[cand]] = target
                    break
    return df.rename(columns=rename_map) if rename_map else df


@st.cache_data(show_spinner=False)
def prepare_dataset(raw_bytes: bytes | None, local_path: str | None) -> tuple[pd.DataFrame, dict]:
    if raw_bytes is not None:
        data = pd.read_csv(BytesIO(raw_bytes))
    elif local_path is not None:
        data = pd.read_csv(local_path)
    else:
        raise FileNotFoundError("No CSV dataset provided.")

    initial_rows = len(data)
    data = _normalize_columns(data)

    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    numeric_cols = ["Year", "NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    for col in ["Name", "Platform", "Genre"]:
        s = data[col].map(lambda v: np.nan if pd.isna(v) else str(v).strip())
        data[col] = s.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NaN": np.nan, "<NA>": np.nan})

    if "Publisher" in data.columns:
        s = data["Publisher"].map(lambda v: "Unknown" if pd.isna(v) else str(v).strip())
        data["Publisher"] = s.replace(
            {"": "Unknown", "nan": "Unknown", "None": "Unknown", "NaN": "Unknown", "<NA>": "Unknown"}
        )

    sales_cols = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]
    data = data.dropna(subset=["Name", "Platform", "Genre"] + sales_cols).copy()
    data = data[(data[sales_cols] >= 0).all(axis=1)].copy()
    data.loc[(data["Year"] < 1970) | (data["Year"] > 2030), "Year"] = np.nan

    if data.empty:
        raise ValueError("No valid records remain after cleaning missing/invalid values.")

    return data, {
        "initial_rows": initial_rows,
        "clean_rows": len(data),
        "dropped_rows": initial_rows - len(data),
        "missing_years": int(data["Year"].isna().sum()),
    }


@st.cache_data(show_spinner=False)
def run_kmeans(df_in: pd.DataFrame, k: int) -> pd.DataFrame:
    out = df_in.copy()
    features = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]
    effective_k = min(k, len(out))
    if effective_k < 2:
        out["Segment"] = "Tier 1 · Single Segment"
        return out

    X_log = np.log1p(out[features])
    X_scaled = StandardScaler().fit_transform(X_log)
    labels = KMeans(n_clusters=effective_k, random_state=42, n_init=10).fit_predict(X_scaled)
    out["_cid"] = labels

    stats = (
        out.groupby("_cid")[["Global_Sales", "NA_Sales", "EU_Sales", "JP_Sales"]]
        .mean()
        .sort_values("Global_Sales", ascending=False)
    )
    tier_names = [
        "Tier 1 · Blockbusters",
        "Tier 2 · Major Hits",
        "Tier 3 · Mainstream",
        "Tier 4 · Mid-Market",
        "Tier 5 · Niche",
        "Tier 6 · Long-Tail",
    ]
    label_map = {}
    for idx, (cid, row) in enumerate(stats.iterrows()):
        name = tier_names[idx] if idx < len(tier_names) else f"Tier {idx + 1}"
        if idx > 0 and row["JP_Sales"] > row["NA_Sales"] and row["JP_Sales"] > row["EU_Sales"]:
            name = f"Tier {idx + 1} · Japan-Led"
        label_map[cid] = name

    out["Segment"] = out["_cid"].map(label_map)
    return out.drop(columns=["_cid"])


def style_figure(fig: go.Figure, height: int = 400, showlegend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0c1222",
        plot_bgcolor="#0c1222",
        height=height,
        showlegend=showlegend,
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#cbd5e1", size=12),
        title_font=dict(size=14, color="#f8fafc"),
        margin=dict(l=18, r=22, t=50, b=22),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8", size=11),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        hoverlabel=dict(
            bgcolor="#111827",
            bordercolor="#8b5cf6",
            font_size=12,
            font_color="#f8fafc",
        ),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.08)", zerolinecolor="rgba(148,163,184,0.12)", tickfont=dict(color="#64748b"))
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.08)", zerolinecolor="rgba(148,163,184,0.12)", tickfont=dict(color="#94a3b8"))
    return fig


def section_head(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="sec-head">
            <span class="sec-title">{html.escape(title)}</span>
            <span class="sec-sub">{html.escape(subtitle)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =====================================================
# 4. SIDEBAR CONTROL RAIL
# =====================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand-box">
            <div class="brand-logo">🎮</div>
            <div>
                <div class="brand-name">GameScope BI</div>
                <div class="brand-tag">Market Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown('<div class="sidebar-group-label">Data Source</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload CSV Dataset",
        type=["csv"],
        label_visibility="collapsed",
        help="Upload a CSV with Name, Platform, Genre, Year, NA_Sales, EU_Sales, JP_Sales, Other_Sales, Global_Sales.",
    )
    local_csv = next((str(p) for p in DEFAULT_LOCAL_FILES if p.exists()), None)

    if uploaded_file is None and local_csv is None:
        df = None
        data_meta = None
        src_name = None
    else:
        try:
            raw_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
            src_name = uploaded_file.name if uploaded_file is not None else local_csv
            df, data_meta = prepare_dataset(raw_bytes, local_csv if raw_bytes is None else None)
        except Exception as exc:
            st.error(f"Dataset error: {exc}")
            st.stop()

if df is None:
    st.markdown(
        """
        <div class="exec-header">
            <div>
                <div class="exec-title-row"><span class="live-dot"></span><h1 class="exec-title">GameScope BI</h1></div>
                <p class="exec-sub">Upload a Video Game Sales CSV in the left sidebar to initialize the workspace.</p>
            </div>
            <div class="meta-chip meta-chip-accent">AWAITING CSV</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

valid_years = df["Year"].dropna()
has_years = not valid_years.empty
min_year = int(valid_years.min()) if has_years else 1980
max_year = int(valid_years.max()) if has_years else 2025

REGION_MAP = {
    "All Regions (Global)": ("Global_Sales", "Global Sales"),
    "North America": ("NA_Sales", "North America Sales"),
    "Europe": ("EU_Sales", "Europe Sales"),
    "Japan": ("JP_Sales", "Japan Sales"),
    "Other Regions": ("Other_Sales", "Other Regions Sales"),
}


def reset_all_filters() -> None:
    st.session_state["f_search"] = ""
    st.session_state["f_region"] = "All Regions (Global)"
    st.session_state["f_genres"] = []
    st.session_state["f_platforms"] = []
    if "f_publishers" in st.session_state:
        st.session_state["f_publishers"] = []
    if has_years and min_year < max_year:
        st.session_state["f_years"] = (min_year, max_year)
    if "f_include_na_year" in st.session_state:
        st.session_state["f_include_na_year"] = True


def set_year_preset(start_y: int, end_y: int) -> None:
    if has_years and min_year < max_year:
        st.session_state["f_years"] = (max(min_year, start_y), min(max_year, end_y))


with st.sidebar:
    st.markdown('<div class="sidebar-group-label">Territory & Era</div>', unsafe_allow_html=True)
    region_choice = st.selectbox("Region Focus", list(REGION_MAP.keys()), key="f_region")

    if has_years:
        if min_year == max_year:
            year_range = (min_year, max_year)
            st.info(f"Release Year: {min_year}")
        else:
            year_range = st.slider(
                "Release Window",
                min_value=min_year,
                max_value=max_year,
                value=(min_year, max_year),
                key="f_years",
            )
            p1, p2, p3 = st.columns(3)
            p1.button("All", on_click=set_year_preset, args=(min_year, max_year), **STRETCH_KW)
            p2.button("10Y", on_click=set_year_preset, args=(max_year - 10, max_year), **STRETCH_KW)
            p3.button("5Y", on_click=set_year_preset, args=(max_year - 5, max_year), **STRETCH_KW)

        include_missing_years = True
        if data_meta["missing_years"] > 0:
            include_missing_years = st.checkbox(
                f"Include unknown years ({data_meta['missing_years']:,})",
                value=True,
                key="f_include_na_year",
            )
    else:
        year_range = None
        include_missing_years = True

    st.markdown('<div class="sidebar-group-label">Catalog Slicers</div>', unsafe_allow_html=True)
    all_genres = sorted(df["Genre"].dropna().map(str).unique().tolist())
    selected_genres = st.multiselect("Genre", all_genres, placeholder="All Genres", key="f_genres")

    all_platforms = sorted(df["Platform"].dropna().map(str).unique().tolist())
    selected_platforms = st.multiselect("Platform", all_platforms, placeholder="All Platforms", key="f_platforms")

    has_publisher = "Publisher" in df.columns
    selected_publishers = []
    if has_publisher:
        all_publishers = sorted(df["Publisher"].dropna().map(str).unique().tolist())
        selected_publishers = st.multiselect("Publisher", all_publishers, placeholder="All Publishers", key="f_publishers")

    st.divider()
    st.button("↺ Reset All Slicers", on_click=reset_all_filters, **STRETCH_KW)
    st.caption(f"Source: `{src_name}` · {data_meta['clean_rows']:,} valid rows")


# =====================================================
# 5. TOP COMMAND HEADER, SEARCH & ACTIVE SLICER RIBBON
# =====================================================

active_col, active_label = REGION_MAP[region_choice]

st.markdown(
    f"""
    <div class="exec-header">
        <div>
            <div class="exec-title-row">
                <span class="live-dot"></span>
                <h1 class="exec-title">Video Game Market Intelligence</h1>
            </div>
            <p class="exec-sub">Interactive executive analytics · Click bars to cross-filter · Explore 3D clusters &amp; head-to-head duels</p>
        </div>
        <div class="exec-meta-group">
            <span class="meta-chip">{len(df):,} TOTAL RELEASES</span>
            <span class="meta-chip meta-chip-accent">METRIC · {html.escape(active_label.upper())}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

s_col, _ = st.columns([1.8, 1])
with s_col:
    search_query = st.text_input(
        "Quick Search",
        placeholder="🔎 Quick title search (e.g., Mario, GTA, Call of Duty, Pokemon)...",
        label_visibility="collapsed",
        key="f_search",
    )

filtered = df.copy()
if search_query.strip():
    filtered = filtered[filtered["Name"].str.contains(search_query.strip(), case=False, na=False)]
if selected_genres:
    filtered = filtered[filtered["Genre"].isin(selected_genres)]
if selected_platforms:
    filtered = filtered[filtered["Platform"].isin(selected_platforms)]
if has_publisher and selected_publishers:
    filtered = filtered[filtered["Publisher"].isin(selected_publishers)]
if has_years and year_range is not None:
    ymask = filtered["Year"].between(year_range[0], year_range[1])
    if include_missing_years:
        ymask = ymask | filtered["Year"].isna()
    filtered = filtered[ymask]

g_tag = ", ".join(selected_genres[:2]) + ("+" if len(selected_genres) > 2 else "") if selected_genres else "All Genres"
p_tag = ", ".join(selected_platforms[:2]) + ("+" if len(selected_platforms) > 2 else "") if selected_platforms else "All Platforms"
y_tag = f"{year_range[0]}–{year_range[1]}" if year_range else "All Years"

st.markdown(
    f"""
    <div class="slicer-ribbon">
        <span class="slicer-label">Active Scope:</span>
        <span class="slicer-tag">📦 {len(filtered):,} rows</span>
        <span class="slicer-tag">🌍 {html.escape(region_choice)}</span>
        <span class="slicer-tag">🎭 {html.escape(g_tag)}</span>
        <span class="slicer-tag">🕹️ {html.escape(p_tag)}</span>
        <span class="slicer-tag">📅 {html.escape(y_tag)}</span>
        {"<span class='slicer-tag'>🔎 " + html.escape(search_query.strip()) + "</span>" if search_query.strip() else ""}
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No games match your current filter combination. Use **Reset All Slicers** in the sidebar.")
    st.stop()


# =====================================================
# 6. BENTO KPI CARDS
# =====================================================

total_unique_games = filtered["Name"].nunique()
total_dataset_games = max(df["Name"].nunique(), 1)
game_cov_pct = min(total_unique_games / total_dataset_games * 100, 100.0)

active_sales_sum = float(filtered[active_col].sum())
unfiltered_sales_sum = float(df[active_col].sum())
sales_share_pct = min((active_sales_sum / unfiltered_sales_sum * 100), 100.0) if unfiltered_sales_sum > 0 else 0.0

avg_sales = float(filtered[active_col].mean())
median_sales = float(filtered[active_col].median())
global_avg = float(df[active_col].mean()) if float(df[active_col].mean()) > 0 else 1.0
avg_ratio_pct = min((avg_sales / (global_avg * 2)) * 100, 100.0)

top_row = filtered.sort_values(active_col, ascending=False).iloc[0]
top_game_name = str(top_row["Name"])
top_game_sales = float(top_row[active_col])
top_game_platform = str(top_row["Platform"])
top_game_year = f"{int(top_row['Year'])}" if pd.notna(top_row["Year"]) else "N/A"
top_share_pct = min((top_game_sales / active_sales_sum * 100 * 4), 100.0) if active_sales_sum > 0 else 0.0

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(
        f"""
        <div class="bento-kpi">
            <div class="bento-head"><span class="bento-label">Catalog Titles</span><span class="bento-icon">🎮</span></div>
            <div class="bento-val">{total_unique_games:,}</div>
            <div class="bento-foot"><strong>{len(filtered):,}</strong> platform releases ({game_cov_pct:.0f}% of titles)</div>
            <div class="bento-bar-bg"><div class="bento-bar-fill" style="width:{game_cov_pct:.1f}%"></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="bento-kpi">
            <div class="bento-head"><span class="bento-label">{html.escape(active_label)}</span><span class="bento-icon">💎</span></div>
            <div class="bento-val">{active_sales_sum:,.2f}M</div>
            <div class="bento-foot"><strong>{sales_share_pct:.1f}%</strong> of total unfiltered market</div>
            <div class="bento-bar-bg"><div class="bento-bar-fill" style="width:{sales_share_pct:.1f}%"></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="bento-kpi">
            <div class="bento-head"><span class="bento-label">Avg Sales / Release</span><span class="bento-icon">📈</span></div>
            <div class="bento-val">{avg_sales:,.2f}M</div>
            <div class="bento-foot">Median: <strong>{median_sales:,.2f}M</strong> · Baseline: {global_avg:,.2f}M</div>
            <div class="bento-bar-bg"><div class="bento-bar-fill" style="width:{avg_ratio_pct:.1f}%"></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="bento-kpi">
            <div class="bento-head"><span class="bento-label">Top-Selling Title</span><span class="bento-icon">🏆</span></div>
            <div class="bento-val bento-val-title" title="{html.escape(top_game_name)}">{html.escape(top_game_name)}</div>
            <div class="bento-foot"><strong>{top_game_sales:,.2f}M</strong> · {html.escape(top_game_platform)} ({top_game_year})</div>
            <div class="bento-bar-bg"><div class="bento-bar-fill" style="width:{top_share_pct:.1f}%"></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)


# =====================================================
# 7. WORKSPACE TABS
# =====================================================

tab_overview, tab_drill, tab_cluster, tab_compare, tab_explorer = st.tabs(
    [
        "Overview",
        "Regional & Drill-Down",
        "3D Clustering & Twins",
        "Battle Arena",
        "Explorer & Insights",
    ]
)

# -----------------------------------------------------
# TAB 1: OVERVIEW & CLICK-TO-CROSS-FILTER
# -----------------------------------------------------
with tab_overview:
    section_head(
        "Category & Hardware Performance",
        "Click any Genre bar to cross-filter Platforms & Top 10 Leaderboard (double-click background to reset)",
    )

    col_g, col_p = st.columns([1.05, 1])

    genre_df = (
        filtered.groupby("Genre", as_index=False)
        .agg(Sales=(active_col, "sum"), Titles=("Name", "count"))
        .sort_values("Sales", ascending=True)
    )

    prev_sel = st.session_state.get("ov_genre_chart") or {}
    prev_pts = prev_sel.get("selection", {}).get("points", []) if isinstance(prev_sel, dict) else []
    clicked_genres = [p.get("y") for p in prev_pts if p.get("y") in genre_df["Genre"].values]

    with col_g:
        if clicked_genres:
            bar_colors = ["#a855f7" if g in clicked_genres else "#1e293b" for g in genre_df["Genre"]]
        else:
            bar_colors = genre_df["Sales"]

        fig_genre = go.Figure(
            go.Bar(
                x=genre_df["Sales"],
                y=genre_df["Genre"],
                orientation="h",
                marker=dict(
                    color=bar_colors,
                    colorscale=["#312e81", "#6366f1", "#8b5cf6", "#c084fc"] if not clicked_genres else None,
                ),
                customdata=genre_df["Titles"],
                text=[f"{v:,.1f}M" for v in genre_df["Sales"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Sales: %{x:,.2f}M<br>Releases: %{customdata:,}<extra></extra>",
            )
        )
        fig_genre.update_layout(
            title=f"{active_label} by Genre",
            xaxis_title=f"{active_label} (M)",
            clickmode="event+select",
        )
        style_figure(fig_genre, height=430, showlegend=False)
        genre_event = render_chart(fig_genre, key="ov_genre_chart", selectable=True)

    active_clicked_genres = []
    if isinstance(genre_event, dict):
        pts = genre_event.get("selection", {}).get("points", [])
        active_clicked_genres = [p.get("y") for p in pts if p.get("y") in genre_df["Genre"].values]

    cross_df = filtered[filtered["Genre"].isin(active_clicked_genres)] if active_clicked_genres else filtered

    with col_p:
        p_head1, p_head2 = st.columns([1.4, 1])
        plat_metric = p_head1.radio(
            "Platform Metric",
            ["Total Sales", "Avg / Release"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if active_clicked_genres:
            p_head2.markdown(
                f"<div style='text-align:right; color:#c084fc; font-size:0.78rem; font-weight:700; padding-top:4px;'>"
                f"Filtered: {', '.join(active_clicked_genres)}</div>",
                unsafe_allow_html=True,
            )

        agg_fn = "sum" if plat_metric == "Total Sales" else "mean"
        plat_df = (
            cross_df.groupby("Platform", as_index=False)
            .agg(Sales=(active_col, agg_fn), Titles=("Name", "count"))
            .nlargest(10, "Sales")
            .sort_values("Sales", ascending=True)
        )
        fig_plat = px.bar(
            plat_df,
            x="Sales",
            y="Platform",
            orientation="h",
            color="Sales",
            color_continuous_scale=["#1e3a8a", "#3b82f6", "#38bdf8", "#818cf8"],
            custom_data=["Titles"],
            title=f"Top 10 Platforms · {plat_metric}",
            labels={"Sales": f"{active_label} (M)", "Platform": ""},
        )
        fig_plat.update_traces(
            texttemplate="%{x:,.2f}M" if agg_fn == "mean" else "%{x:,.1f}M",
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Value: %{x:,.2f}M<br>Releases: %{customdata[0]:,}<extra></extra>",
        )
        fig_plat.update_layout(coloraxis_showscale=False)
        style_figure(fig_plat, height=394, showlegend=False)
        render_chart(fig_plat)

    section_head(
        "Historical Trajectory & Genre Race",
        "Switch between zoomable sales timeline and playable year-by-year genre animation",
    )

    t_ctrl1, t_ctrl2 = st.columns([1.2, 1])
    timeline_mode = t_ctrl1.radio(
        "Timeline Mode",
        ["Sales & Releases Timeline", "Playable Genre Race ▶"],
        horizontal=True,
        label_visibility="collapsed",
    )

    yearly_src = cross_df.dropna(subset=["Year"]).copy()
    if yearly_src.empty:
        st.info("No release year data available in the current slice.")
    elif timeline_mode.startswith("Sales"):
        show_rel = t_ctrl2.checkbox("Overlay Release Count", value=True)
        yr_df = (
            yearly_src.groupby("Year", as_index=False)
            .agg(Sales=(active_col, "sum"), Releases=("Name", "count"))
            .sort_values("Year")
        )
        fig_tl = go.Figure()
        fig_tl.add_trace(
            go.Scatter(
                x=yr_df["Year"],
                y=yr_df["Sales"],
                name=active_label,
                mode="lines+markers",
                line=dict(color="#8b5cf6", width=2.8, shape="spline"),
                marker=dict(size=5, color="#38bdf8"),
                fill="tozeroy",
                fillcolor="rgba(139, 92, 246, 0.14)",
                hovertemplate="<b>%{x:.0f}</b><br>Sales: %{y:,.2f}M<extra></extra>",
            )
        )
        if show_rel:
            fig_tl.add_trace(
                go.Bar(
                    x=yr_df["Year"],
                    y=yr_df["Releases"],
                    name="Releases",
                    yaxis="y2",
                    marker_color="rgba(56, 189, 248, 0.22)",
                    hovertemplate="<b>%{x:.0f}</b><br>Releases: %{y:,}<extra></extra>",
                )
            )
        fig_tl.update_layout(
            title=f"{active_label} Over Time" + (f" · {', '.join(active_clicked_genres)}" if active_clicked_genres else ""),
            xaxis=dict(
                rangeslider=dict(visible=True, bgcolor="#070b16"),
                rangeselector=dict(
                    bgcolor="#111827",
                    activecolor="#7c3aed",
                    buttons=[
                        dict(count=5, label="5Y", step="year", stepmode="backward"),
                        dict(count=10, label="10Y", step="year", stepmode="backward"),
                        dict(step="all", label="All"),
                    ],
                ),
            ),
            yaxis_title=f"{active_label} (M)",
        )
        if show_rel:
            fig_tl.update_layout(
                yaxis2=dict(title="Releases", overlaying="y", side="right", showgrid=False, tickfont=dict(color="#38bdf8"))
            )
        style_figure(fig_tl, height=420, showlegend=True)
        render_chart(fig_tl)
    else:
        race_type = t_ctrl2.radio("Race Mode", ["Cumulative Sales", "Annual Sales"], horizontal=True, label_visibility="collapsed")
        yearly_src["YearInt"] = yearly_src["Year"].astype(int)
        years_sorted = sorted(yearly_src["YearInt"].unique())
        if len(years_sorted) < 2:
            st.info("Need at least 2 release years in the current selection to animate.")
        else:
            top_race_genres = yearly_src.groupby("Genre")[active_col].sum().nlargest(10).index.tolist()
            grid = pd.MultiIndex.from_product([years_sorted, top_race_genres], names=["YearInt", "Genre"]).to_frame(index=False)
            agg_yg = yearly_src[yearly_src["Genre"].isin(top_race_genres)].groupby(["YearInt", "Genre"], as_index=False)[active_col].sum()
            race_df = grid.merge(agg_yg, on=["YearInt", "Genre"], how="left").fillna({active_col: 0.0})
            if race_type == "Cumulative Sales":
                race_df[active_col] = race_df.groupby("Genre")[active_col].cumsum()
            max_val = max(float(race_df[active_col].max()) * 1.12, 1.0)

            fig_race = px.bar(
                race_df,
                x=active_col,
                y="Genre",
                color="Genre",
                orientation="h",
                animation_frame="YearInt",
                range_x=[0, max_val],
                color_discrete_sequence=PALETTE,
                title=f"{race_type} Race by Genre ({years_sorted[0]}–{years_sorted[-1]})",
                labels={active_col: f"{active_label} (M)", "Genre": "", "YearInt": "Year"},
            )
            fig_race.update_layout(yaxis={"categoryorder": "total ascending"})
            style_figure(fig_race, height=450, showlegend=False)
            render_chart(fig_race)

    section_head(
        "Top 10 Leaderboard" + (f" · {', '.join(active_clicked_genres)}" if active_clicked_genres else ""),
        "Highest-grossing releases in the active scope",
    )
    top10_cols = list(dict.fromkeys(["Name", "Platform", "Genre", "Year", active_col, "Global_Sales"]))
    top10 = cross_df.sort_values(active_col, ascending=False)[top10_cols].head(10).reset_index(drop=True)
    top10.insert(0, "Rank", range(1, len(top10) + 1))
    max_t = float(top10[active_col].max()) if not top10.empty and top10[active_col].max() > 0 else 1.0

    cfg = {
        "Rank": st.column_config.NumberColumn("#", format="%d", width="small"),
        "Name": st.column_config.TextColumn("Title", width="large"),
        "Year": st.column_config.NumberColumn("Year", format="%d", width="small"),
        active_col: st.column_config.ProgressColumn(f"{active_label} (M)", format="%.2fM", min_value=0.0, max_value=max_t),
    }
    if active_col != "Global_Sales":
        cfg["Global_Sales"] = st.column_config.NumberColumn("Global (M)", format="%.2fM")
    st.dataframe(top10, column_config=cfg, hide_index=True, height=388, **STRETCH_KW)


# -----------------------------------------------------
# TAB 2: REGIONAL & DRILL-DOWN
# -----------------------------------------------------
with tab_drill:
    section_head(
        "Hierarchy Drill-Down & Regional Affinity",
        "Click blocks or rings to zoom into Genre → Platform structure",
    )

    d_c1, d_c2 = st.columns([1.15, 1])

    with d_c1:
        hier_style = st.radio("Hierarchy View", ["Treemap", "Sunburst"], horizontal=True)
        tree_df = filtered.groupby(["Genre", "Platform"], as_index=False)[active_col].sum()
        tree_df = tree_df[tree_df[active_col] > 0]

        if tree_df.empty:
            st.info("No positive sales available for hierarchy visualization.")
        else:
            if hier_style == "Treemap":
                fig_hier = px.treemap(
                    tree_df,
                    path=[px.Constant("All"), "Genre", "Platform"],
                    values=active_col,
                    color=active_col,
                    color_continuous_scale=["#1e1b4b", "#4f46e5", "#7c3aed", "#c084fc"],
                    title=f"Market Treemap · {active_label}",
                )
            else:
                fig_hier = px.sunburst(
                    tree_df,
                    path=["Genre", "Platform"],
                    values=active_col,
                    color=active_col,
                    color_continuous_scale=["#1e1b4b", "#4f46e5", "#7c3aed", "#c084fc"],
                    title=f"Market Sunburst · {active_label}",
                )
            fig_hier.update_traces(hovertemplate="<b>%{label}</b><br>Sales: %{value:,.2f}M<extra></extra>")
            fig_hier.update_layout(coloraxis_showscale=False)
            style_figure(fig_hier, height=445, showlegend=False)
            render_chart(fig_hier)

    with d_c2:
        heat_mode = st.radio("Heatmap Metric", ["Preference (%)", "Volume (M)"], horizontal=True)
        reg_cols = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]
        reg_names = ["N. America", "Europe", "Japan", "Other"]
        hm_df = filtered.groupby("Genre")[reg_cols].sum()
        hm_df.columns = reg_names

        if heat_mode.startswith("Preference"):
            row_sums = hm_df.sum(axis=1).replace(0, np.nan)
            hm_vals = hm_df.div(row_sums, axis=0).fillna(0) * 100
            suffix, title_hm = "%", "Genre × Region Share (%)"
        else:
            hm_vals = hm_df
            suffix, title_hm = "M", "Genre × Region Volume (M)"

        fig_hm = go.Figure(
            go.Heatmap(
                z=hm_vals.values,
                x=hm_vals.columns.tolist(),
                y=hm_vals.index.tolist(),
                colorscale=[[0, "#0c1222"], [0.35, "#312e81"], [0.7, "#7c3aed"], [1, "#38bdf8"]],
                text=[[f"{val:.1f}{suffix}" for val in row] for row in hm_vals.values],
                texttemplate="%{text}",
                hovertemplate="<b>%{y} · %{x}</b><br>%{text}<extra></extra>",
            )
        )
        fig_hm.update_layout(title=title_hm, yaxis=dict(autorange="reversed"))
        style_figure(fig_hm, height=445, showlegend=False)
        render_chart(fig_hm)

    section_head("Regional Revenue Distribution", "Territory totals and proportional market share")
    REGIONS = {"North America": "NA_Sales", "Europe": "EU_Sales", "Japan": "JP_Sales", "Other Regions": "Other_Sales"}
    reg_df = pd.DataFrame({"Region": list(REGIONS.keys()), "Sales": [float(filtered[c].sum()) for c in REGIONS.values()]})
    reg_sum = reg_df["Sales"].sum()
    reg_df["Share"] = (reg_df["Sales"] / reg_sum * 100) if reg_sum > 0 else 0.0

    rb1, rb2 = st.columns([1.3, 1])
    with rb1:
        b_colors = PALETTE[:4] if region_choice == "All Regions (Global)" else ["#a855f7" if r == region_choice else "#1e293b" for r in reg_df["Region"]]
        fig_rbar = go.Figure(
            go.Bar(
                x=reg_df["Region"],
                y=reg_df["Sales"],
                marker_color=b_colors,
                text=[f"{v:,.1f}M ({s:.1f}%)" for v, s in zip(reg_df["Sales"], reg_df["Share"])],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_rbar.update_layout(title="Regional Sales Comparison", yaxis_title="Sales (M)")
        style_figure(fig_rbar, height=365, showlegend=False)
        render_chart(fig_rbar)

    with rb2:
        fig_rdonut = px.pie(reg_df, names="Region", values="Sales", hole=0.64, color="Region", color_discrete_sequence=PALETTE[:4], title="Regional Market Share")
        fig_rdonut.update_traces(textposition="inside", textinfo="percent")
        fig_rdonut.add_annotation(text=f"<b>{reg_sum:,.1f}M</b><br><span style='font-size:11px;color:#64748b'>Regional Sum</span>", x=0.5, y=0.5, showarrow=False, font=dict(size=15, color="#f8fafc"))
        style_figure(fig_rdonut, height=365, showlegend=True)
        render_chart(fig_rdonut)


# -----------------------------------------------------
# TAB 3: 3D CLUSTERING & GAME TWINS
# -----------------------------------------------------
with tab_cluster:
    section_head(
        "K-Means Segmentation & 3D Market Cube",
        "Tune clusters live, drag to rotate the 3D space, or spotlight a title to find its 5 closest market twins",
    )

    cl_c1, cl_c2, cl_c3, cl_c4 = st.columns([0.9, 1, 1.3, 0.8])
    k_clusters = cl_c1.slider("Clusters (k)", min_value=2, max_value=6, value=4)
    view_dim = cl_c2.radio("View Mode", ["3D Cube", "2D Scatter"], horizontal=True)

    clustered = run_kmeans(filtered, k_clusters)
    top_pick_list = clustered.sort_values("Global_Sales", ascending=False)["Name"].drop_duplicates().head(300).tolist()
    spotlight_game = cl_c3.selectbox("Spotlight & Similar Games", ["None"] + top_pick_list)
    max_pts = cl_c4.slider("Max Points", 200, max(200, min(4000, len(clustered))), min(1500, len(clustered)), step=100)

    plot_df = clustered.sort_values("Global_Sales", ascending=False).head(max_pts).copy()
    if spotlight_game != "None":
        plot_df = pd.concat([plot_df, clustered[clustered["Name"] == spotlight_game]]).drop_duplicates()

    sc_left, sc_right = st.columns([1.55, 1])

    with sc_left:
        if view_dim == "3D Cube":
            fig_cl = px.scatter_3d(
                plot_df,
                x="NA_Sales",
                y="EU_Sales",
                z="JP_Sales",
                color="Segment",
                size="Global_Sales" if plot_df["Global_Sales"].max() > 0 else None,
                size_max=22,
                opacity=0.84,
                hover_name="Name",
                hover_data=["Platform", "Genre", "Year", "Global_Sales"],
                color_discrete_sequence=PALETTE,
                title=f"3D Regional Sales Cube (k={min(k_clusters, len(clustered))})",
            )
            if spotlight_game != "None":
                sp = clustered[clustered["Name"] == spotlight_game].iloc[0]
                fig_cl.add_trace(
                    go.Scatter3d(
                        x=[sp["NA_Sales"]],
                        y=[sp["EU_Sales"]],
                        z=[sp["JP_Sales"]],
                        mode="markers+text",
                        text=[f"★ {sp['Name']}"],
                        textposition="top center",
                        marker=dict(size=10, color="#fbbf24", symbol="diamond", line=dict(color="#ffffff", width=2)),
                        name="Spotlight",
                    )
                )
            fig_cl.update_layout(
                scene=dict(
                    xaxis=dict(backgroundcolor="#080d1a", gridcolor="#1e293b", title="NA (M)"),
                    yaxis=dict(backgroundcolor="#080d1a", gridcolor="#1e293b", title="EU (M)"),
                    zaxis=dict(backgroundcolor="#080d1a", gridcolor="#1e293b", title="JP (M)"),
                )
            )
            style_figure(fig_cl, height=500, showlegend=True)
            render_chart(fig_cl)
        else:
            ax1, ax2, ax3 = st.columns([1, 1, 0.7])
            opts = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]
            xx = ax1.selectbox("X-Axis", opts, index=0)
            yy = ax2.selectbox("Y-Axis", opts, index=1)
            log_xy = ax3.checkbox("Log Scale", value=False)
            fig_2d = px.scatter(
                plot_df,
                x=xx,
                y=yy,
                color="Segment",
                size="Global_Sales" if plot_df["Global_Sales"].max() > 0 else None,
                size_max=26,
                opacity=0.8,
                hover_name="Name",
                hover_data=["Platform", "Genre", "Year", "Global_Sales"],
                color_discrete_sequence=PALETTE,
                log_x=log_xy,
                log_y=log_xy,
                title=f"2D Cluster Explorer · {xx} vs {yy}",
            )
            if spotlight_game != "None":
                sp = clustered[clustered["Name"] == spotlight_game].iloc[0]
                fig_2d.add_trace(
                    go.Scatter(
                        x=[sp[xx]],
                        y=[sp[yy]],
                        mode="markers+text",
                        text=[f"★ {sp['Name']}"],
                        textposition="top center",
                        marker=dict(size=16, color="#fbbf24", symbol="star", line=dict(color="#ffffff", width=1.5)),
                        name="Spotlight",
                    )
                )
            style_figure(fig_2d, height=455, showlegend=True)
            render_chart(fig_2d)

    with sc_right:
        seg_table = (
            clustered.groupby("Segment", as_index=False)
            .agg(
                Titles=("Name", "count"),
                Avg_Global=("Global_Sales", "mean"),
                Avg_NA=("NA_Sales", "mean"),
                Avg_EU=("EU_Sales", "mean"),
                Avg_JP=("JP_Sales", "mean"),
            )
            .sort_values("Avg_Global", ascending=False)
        )
        st.markdown("**Segment Profile (Mean Sales)**")
        st.dataframe(
            seg_table,
            column_config={
                "Avg_Global": st.column_config.NumberColumn("Global", format="%.2fM"),
                "Avg_NA": st.column_config.NumberColumn("NA", format="%.2fM"),
                "Avg_EU": st.column_config.NumberColumn("EU", format="%.2fM"),
                "Avg_JP": st.column_config.NumberColumn("JP", format="%.2fM"),
            },
            hide_index=True,
            **STRETCH_KW,
        )

        if spotlight_game != "None" and len(clustered) > 1:
            st.markdown(f"**Closest Market Twins · {spotlight_game}**")
            feat_cols = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]
            X_feat = np.log1p(clustered[feat_cols].values)
            target_idx = clustered[clustered["Name"] == spotlight_game].index[0]
            pos = clustered.index.get_loc(target_idx)
            dists = pairwise_distances(X_feat[pos : pos + 1], X_feat)[0]
            sim_df = clustered.copy()
            sim_df["_dist"] = dists
            sim_df = sim_df[sim_df["Name"] != spotlight_game].sort_values("_dist").head(5)
            st.dataframe(
                sim_df[["Name", "Platform", "Genre", "Global_Sales", "Segment"]],
                column_config={"Global_Sales": st.column_config.NumberColumn("Global", format="%.2fM")},
                hide_index=True,
                **STRETCH_KW,
            )
        else:
            st.info("Pick a title in **Spotlight & Similar Games** to pin it on the chart and find its 5 closest market twins.")


# -----------------------------------------------------
# TAB 4: HEAD-TO-HEAD BATTLE ARENA
# -----------------------------------------------------
with tab_compare:
    section_head(
        "Head-to-Head Battle Arena",
        "Compare any two Platforms, Genres, or Titles across regional footprint and historical curves",
    )

    arena_mode = st.radio("Dimension", ["Platforms", "Genres", "Individual Games"], horizontal=True)

    if arena_mode == "Platforms":
        choices = filtered.groupby("Platform")[active_col].sum().sort_values(ascending=False).index.tolist()
        col_key = "Platform"
    elif arena_mode == "Genres":
        choices = filtered.groupby("Genre")[active_col].sum().sort_values(ascending=False).index.tolist()
        col_key = "Genre"
    else:
        choices = filtered.sort_values(active_col, ascending=False)["Name"].drop_duplicates().head(250).tolist()
        col_key = "Name"

    if len(choices) < 2:
        st.info(f"Need at least 2 distinct {arena_mode.lower()} in the current filter scope to compare.")
    else:
        b1, b2 = st.columns(2)
        contender_a = b1.selectbox("Contender A (Violet)", choices, index=0)
        contender_b = b2.selectbox("Contender B (Cyan)", choices, index=min(1, len(choices) - 1))

        df_a = filtered[filtered[col_key] == contender_a]
        df_b = filtered[filtered[col_key] == contender_b]

        sum_a, sum_b = float(df_a[active_col].sum()), float(df_b[active_col].sum())
        avg_a, avg_b = float(df_a[active_col].mean()), float(df_b[active_col].mean())
        cnt_a, cnt_b = len(df_a), len(df_b)

        sc1, sc2 = st.columns(2)
        with sc1:
            crown_a = " 👑" if sum_a >= sum_b else ""
            cls_a = "arena-card arena-winner" if sum_a >= sum_b else "arena-card"
            st.markdown(
                f"""
                <div class="{cls_a}">
                    <div style="font-size:1.08rem;font-weight:800;color:#c084fc;">{html.escape(contender_a)}{crown_a}</div>
                    <div style="margin-top:8px;color:#cbd5e1;font-size:0.86rem;">
                        <strong>{active_label}:</strong> {sum_a:,.2f}M &nbsp;·&nbsp;
                        <strong>Avg:</strong> {avg_a:,.2f}M &nbsp;·&nbsp;
                        <strong>Releases:</strong> {cnt_a:,}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with sc2:
            crown_b = " 👑" if sum_b > sum_a else ""
            cls_b = "arena-card arena-winner" if sum_b > sum_a else "arena-card"
            st.markdown(
                f"""
                <div class="{cls_b}">
                    <div style="font-size:1.08rem;font-weight:800;color:#38bdf8;">{html.escape(contender_b)}{crown_b}</div>
                    <div style="margin-top:8px;color:#cbd5e1;font-size:0.86rem;">
                        <strong>{active_label}:</strong> {sum_b:,.2f}M &nbsp;·&nbsp;
                        <strong>Avg:</strong> {avg_b:,.2f}M &nbsp;·&nbsp;
                        <strong>Releases:</strong> {cnt_b:,}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        total_ab = sum_a + sum_b
        pct_a = (sum_a / total_ab * 100) if total_ab > 0 else 50.0
        pct_b = 100.0 - pct_a
        st.markdown(
            f"""
            <div class="vs-split-wrap">
                <div style="display:flex;justify-content:space-between;font-size:0.78rem;font-weight:700;">
                    <span style="color:#c084fc;">{html.escape(contender_a)} · {pct_a:.1f}%</span>
                    <span style="color:#64748b;">HEAD-TO-HEAD SHARE</span>
                    <span style="color:#38bdf8;">{pct_b:.1f}% · {html.escape(contender_b)}</span>
                </div>
                <div class="vs-bar">
                    <div style="width:{pct_a:.1f}%;background:linear-gradient(90deg,#7c3aed,#c084fc);"></div>
                    <div style="width:{pct_b:.1f}%;background:linear-gradient(90deg,#0ea5e9,#38bdf8);"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        rc1, rc2 = st.columns(2)
        with rc1:
            cats = ["NA", "EU", "JP", "Other", "Global"]
            cols_r = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]
            vals_a = [float(df_a[c].sum()) for c in cols_r]
            vals_b = [float(df_b[c].sum()) for c in cols_r]
            norm_a = [va / max(va, vb, 1e-9) * 100 for va, vb in zip(vals_a, vals_b)]
            norm_b = [vb / max(va, vb, 1e-9) * 100 for va, vb in zip(vals_a, vals_b)]

            fig_radar = go.Figure()
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=norm_a + [norm_a[0]],
                    theta=cats + [cats[0]],
                    fill="toself",
                    name=contender_a,
                    line=dict(color="#c084fc", width=2.4),
                    fillcolor="rgba(192, 132, 252, 0.2)",
                    customdata=vals_a + [vals_a[0]],
                    hovertemplate="<b>%{theta}</b><br>Sales: %{customdata:,.2f}M<extra></extra>",
                )
            )
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=norm_b + [norm_b[0]],
                    theta=cats + [cats[0]],
                    fill="toself",
                    name=contender_b,
                    line=dict(color="#38bdf8", width=2.4),
                    fillcolor="rgba(56, 189, 248, 0.18)",
                    customdata=vals_b + [vals_b[0]],
                    hovertemplate="<b>%{theta}</b><br>Sales: %{customdata:,.2f}M<extra></extra>",
                )
            )
            fig_radar.update_layout(
                title="Regional Strength Radar",
                polar=dict(
                    bgcolor="#080d1a",
                    radialaxis=dict(visible=True, range=[0, 105], gridcolor="rgba(148,163,184,0.14)", showticklabels=False),
                    angularaxis=dict(gridcolor="rgba(148,163,184,0.14)"),
                ),
            )
            style_figure(fig_radar, height=400, showlegend=True)
            render_chart(fig_radar)

        with rc2:
            duel_a = df_a.dropna(subset=["Year"]).groupby("Year", as_index=False)[active_col].sum()
            duel_b = df_b.dropna(subset=["Year"]).groupby("Year", as_index=False)[active_col].sum()
            fig_duel = go.Figure()
            fig_duel.add_trace(go.Scatter(x=duel_a["Year"], y=duel_a[active_col], name=contender_a, mode="lines+markers", line=dict(color="#c084fc", width=2.8)))
            fig_duel.add_trace(go.Scatter(x=duel_b["Year"], y=duel_b[active_col], name=contender_b, mode="lines+markers", line=dict(color="#38bdf8", width=2.8)))
            fig_duel.update_layout(title="Historical Duel Over Time", xaxis_title="Year", yaxis_title=f"{active_label} (M)")
            style_figure(fig_duel, height=400, showlegend=True)
            render_chart(fig_duel)


# -----------------------------------------------------
# TAB 5: EXPLORER & INSIGHTS
# -----------------------------------------------------
with tab_explorer:
    section_head("Executive Insights", "Key takeaways dynamically synthesized from your active filter slice")

    top_genre = filtered.groupby("Genre")[active_col].sum().idxmax()
    top_genre_sales = float(filtered.groupby("Genre")[active_col].sum().max())
    top_genre_pct = (top_genre_sales / active_sales_sum * 100) if active_sales_sum > 0 else 0.0
    top3_pct = (filtered.groupby("Genre")[active_col].sum().nlargest(3).sum() / active_sales_sum * 100) if active_sales_sum > 0 else 0.0

    top_plat = filtered.groupby("Platform")[active_col].sum().idxmax()
    top_plat_sales = float(filtered.groupby("Platform")[active_col].sum().max())

    reg_totals = {
        "North America": float(filtered["NA_Sales"].sum()),
        "Europe": float(filtered["EU_Sales"].sum()),
        "Japan": float(filtered["JP_Sales"].sum()),
        "Other Regions": float(filtered["Other_Sales"].sum()),
    }
    lead_reg = max(reg_totals, key=reg_totals.get)
    reg_tot_sum = sum(reg_totals.values())
    lead_reg_pct = (reg_totals[lead_reg] / reg_tot_sum * 100) if reg_tot_sum > 0 else 0.0

    yr_agg = filtered.dropna(subset=["Year"]).groupby("Year")[active_col].sum()
    peak_yr_txt = f"<strong>{int(yr_agg.idxmax())}</strong> ({yr_agg.max():,.2f}M)" if not yr_agg.empty else "unavailable"

    in1, in2 = st.columns(2)
    with in1:
        st.markdown(
            f"""
            <div class="insight-tile">
                <span class="insight-tag">MARKET SHARE</span>
                <div class="insight-text">
                    <strong>{html.escape(top_genre)}</strong> leads all genres at <strong>{top_genre_sales:,.2f}M</strong>
                    ({top_genre_pct:.1f}% share). Top 3 genres account for <strong>{top3_pct:.1f}%</strong> of this slice.
                </div>
            </div>
            <div class="insight-tile">
                <span class="insight-tag">HARDWARE LEADER</span>
                <div class="insight-text">
                    <strong>{html.escape(top_plat)}</strong> anchors platform sales with <strong>{top_plat_sales:,.2f}M</strong>,
                    led by <strong>{html.escape(top_game_name)}</strong> ({top_game_sales:,.2f}M).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with in2:
        st.markdown(
            f"""
            <div class="insight-tile">
                <span class="insight-tag insight-tag-cyan">GEOGRAPHY &amp; TIMING</span>
                <div class="insight-text">
                    <strong>{html.escape(lead_reg)}</strong> generates <strong>{lead_reg_pct:.1f}%</strong>
                    ({reg_totals[lead_reg]:,.2f}M) of regional volume. Peak annual sales occurred in {peak_yr_txt}.
                </div>
            </div>
            <div class="insight-tile">
                <span class="insight-tag insight-tag-cyan">RECOMMENDATION</span>
                <div class="insight-text">
                    Prioritize <strong>{html.escape(top_genre)}</strong> releases on <strong>{html.escape(top_plat)}</strong>
                    and concentrate localization investment in <strong>{html.escape(lead_reg)}</strong>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    section_head("Catalog Explorer", "Filter by sales threshold, sort dynamically, and export to CSV")
    ex1, ex2, ex3 = st.columns([1.2, 1, 0.8])
    max_s = float(filtered[active_col].max())
    min_sales_filter = ex1.slider(f"Min {active_label} (M)", 0.0, max(max_s, 0.1), 0.0, step=0.1)
    sort_col = ex2.selectbox("Sort By", [active_col, "Global_Sales", "NA_Sales", "EU_Sales", "JP_Sales", "Year", "Name"], index=0)
    row_limit = ex3.selectbox("Rows", [50, 100, 250, 500, "All"], index=1)

    exp_df = filtered[filtered[active_col] >= min_sales_filter].sort_values(sort_col, ascending=(sort_col == "Name"))
    if row_limit != "All":
        exp_df = exp_df.head(int(row_limit))

    show_cols = [c for c in ["Name", "Platform", "Genre", "Publisher", "Year", "NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"] if c in exp_df.columns]
    st.dataframe(
        exp_df[show_cols],
        column_config={
            "Year": st.column_config.NumberColumn("Year", format="%d"),
            "Global_Sales": st.column_config.ProgressColumn("Global (M)", format="%.2fM", min_value=0.0, max_value=max(float(filtered["Global_Sales"].max()), 1.0)),
            "NA_Sales": st.column_config.NumberColumn("NA (M)", format="%.2fM"),
            "EU_Sales": st.column_config.NumberColumn("EU (M)", format="%.2fM"),
            "JP_Sales": st.column_config.NumberColumn("JP (M)", format="%.2fM"),
            "Other_Sales": st.column_config.NumberColumn("Other (M)", format="%.2fM"),
        },
        hide_index=True,
        height=440,
        **STRETCH_KW,
    )

    st.download_button(
        label="⬇️ Export Filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="gamescope_filtered_export.csv",
        mime="text/csv",
    )

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#475569;font-size:0.78rem;'><strong>GAMESCOPE BI</strong> · Executive Market Intelligence</div>",
    unsafe_allow_html=True,
)