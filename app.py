"""
Netflix Movies Dataset — Interactive Data Cleaning Studio
Author: (Your Name)
A portfolio-grade Streamlit app that showcases an end-to-end data cleaning
pipeline (Pandas + NumPy) with a cinematic Netflix-style UI.
"""

import io
import random
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ──────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Netflix Data Cleaning Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────
# GLOBAL STYLE — Netflix dark theme
# ──────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }

.stApp {
    background: radial-gradient(1200px 600px at 10% -10%, #2b0a0a 0%, #000000 55%), #000000;
    color: #f5f5f1;
}

/* Hide default streamlit chrome for a cleaner look */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {background: transparent !important;}

/* Hero banner */
.hero {
    padding: 2.6rem 2.4rem;
    border-radius: 18px;
    background: linear-gradient(120deg, #140000 0%, #3a0505 45%, #140000 100%);
    border: 1px solid #3a0d0d;
    box-shadow: 0 10px 40px rgba(229,9,20,0.15);
    margin-bottom: 1.6rem;
}
.hero h1 {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 3.4rem;
    letter-spacing: 1px;
    color: #E50914;
    margin: 0;
    line-height: 1.05;
    text-shadow: 0 0 30px rgba(229,9,20,0.35);
}
.hero p {
    color: #d9d9d9;
    font-size: 1.05rem;
    margin-top: 0.6rem;
    max-width: 780px;
}
.badge-row { margin-top: 1rem; }
.badge {
    display: inline-block;
    padding: 0.28rem 0.8rem;
    margin: 0.15rem 0.4rem 0.15rem 0;
    border-radius: 999px;
    background: rgba(229,9,20,0.12);
    border: 1px solid rgba(229,9,20,0.5);
    color: #ff6b6b;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.3px;
}

/* Section headers */
.section-title {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2rem;
    letter-spacing: 1px;
    color: #ffffff;
    border-left: 5px solid #E50914;
    padding-left: 0.7rem;
    margin: 1.6rem 0 0.8rem 0;
}
.subtle { color: #a3a3a3; font-size: 0.92rem; }

/* KPI cards */
.kpi-card {
    background: linear-gradient(160deg, #161616 0%, #0c0c0c 100%);
    border: 1px solid #262626;
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    text-align: left;
    transition: transform 0.15s ease, border-color 0.15s ease;
}
.kpi-card:hover { transform: translateY(-3px); border-color: #E50914; }
.kpi-label { color: #9a9a9a; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.6px; }
.kpi-value { font-size: 2rem; font-weight: 800; color: #fff; margin-top: 0.15rem; }
.kpi-sub { font-size: 0.78rem; margin-top: 0.2rem; }
.good { color: #3ddc84; }
.bad { color: #ff5c5c; }
.neutral { color: #f5c542; }

/* Step cards for the pipeline walkthrough */
.step-card {
    background: #0d0d0d;
    border: 1px solid #262626;
    border-left: 4px solid #E50914;
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.7rem;
}
.step-title { font-weight: 700; color: #fff; font-size: 1.02rem; }
.step-desc { color: #b5b5b5; font-size: 0.88rem; margin-top: 0.15rem;}

/* Dataframe tweaks */
[data-testid="stDataFrame"] { border: 1px solid #262626; border-radius: 10px; overflow: hidden; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0a0a0a;
    border-right: 1px solid #262626;
}
section[data-testid="stSidebar"] .stRadio label { color: #e5e5e5; }

/* Buttons */
.stButton>button, .stDownloadButton>button {
    background: linear-gradient(120deg, #E50914, #b00610);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 1.3rem;
    font-weight: 700;
    letter-spacing: 0.3px;
    box-shadow: 0 4px 18px rgba(229,9,20,0.35);
}
.stButton>button:hover, .stDownloadButton>button:hover {
    background: linear-gradient(120deg, #ff0a16, #d10a14);
    box-shadow: 0 6px 24px rgba(229,9,20,0.5);
}

hr { border-color: #262626; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────
# DEMO / SAMPLE DATA GENERATOR  (used when no file is uploaded)
# ──────────────────────────────────────────────────────────────────────────
def generate_dirty_demo(n=500, seed=42):
    rng = random.Random(seed)
    titles = ["Inception", "The Crown", "Money Heist", "Stranger Things", "Dark",
               "Extraction", "Bird Box", "Roma", "The Irishman", "Okja",
               "His House", "Red Notice", "Enola Holmes", "The Platform", "Sandman"]
    genres_raw = ["action", "ACTION", "Action ", "Action, Drama", "Drama/Comedy",
                  "Comedy | Romance", " Fantasy", "\tDrama", "Thriller", "sci-fi",
                  "Horror", "Documentary", "Animation, Drama"]
    countries_raw = ["USA", "United States", "U.S.", "US", "U.S.A", "UK",
                      "United Kingdom", "Britain", "U.K.", "India", "South Korea",
                      "Spain", "Germany", "France", "Japan"]
    languages_raw = ["english", "ENGLISH", "English", "Eng", "Hin", "Kor",
                      "Ger", "Fre", "Jap", "Spa", "Ita", "Chinese"]
    durations_raw = ["3h 13m", "1h 45m", "160m", "95 min", "2h 2m", "110mins", None]
    date_formats = ["2024-05-01", "01/05/2024", "May 1, 2024", "20240501"]

    rows = []
    for i in range(1, n + 1):
        movie_id = i
        if rng.random() < 0.03 and i > 5:
            movie_id = rng.randint(1, i - 1)  # inject duplicate ID

        title = rng.choice(titles)
        if rng.random() < 0.15:
            title = title.upper()
        if rng.random() < 0.15:
            title = "  " + title + "  \n"
        if rng.random() < 0.1:
            title = title + "!!!"
        if rng.random() < 0.05:
            title = ""

        genre = rng.choice(genres_raw)
        if rng.random() < 0.08:
            genre = None

        year = rng.choice([1890, 2099] + list(range(1980, 2025)))
        rating = round(rng.uniform(1, 9.9), 1) if rng.random() > 0.06 else None
        imdb = round(rng.choice([rng.uniform(0, 10), 15.0, -1.0]), 1)
        votes = f"{rng.randint(100, 2000000):,}"
        budget = f"${rng.randint(-500000, 300000000):,}"
        revenue = f"{rng.choice([0, rng.randint(1000, 900000000)]):,}"
        duration = rng.choice(durations_raw)
        date_added = rng.choice(date_formats)
        country = rng.choice(countries_raw) if rng.random() > 0.05 else None
        language = rng.choice(languages_raw) if rng.random() > 0.05 else None
        director = rng.choice(["A. Nolan", "J. Doe", None, "K. Lee"])
        cast = rng.choice(["Actor A, Actor B", None, "Actor C"])
        production = rng.choice(["Studio X", None, "Studio Y"])

        rows.append({
            "Movie_ID": movie_id, "Title": title, "Genre": genre,
            "Release_Year": year, "Duration": duration, "Rating": rating,
            "IMDb_Rating": imdb, "Votes": votes, "Budget": budget,
            "Revenue": revenue, "Date_Added": date_added, "Country": country,
            "Language": language, "Director": director, "Cast": cast,
            "Production_House": production,
        })

    df = pd.DataFrame(rows)
    # sprinkle in some near-duplicate title+year rows
    dup_slice = df.sample(8, random_state=seed).copy()
    df = pd.concat([df, dup_slice], ignore_index=True)
    return df


# ──────────────────────────────────────────────────────────────────────────
# CLEANING FUNCTIONS  (ported from the original notebook)
# ──────────────────────────────────────────────────────────────────────────
COUNTRY_MAP = {
    'U.S.': 'United States', 'US': 'United States', 'USA': 'United States',
    'U.S.A': 'United States', 'united states': 'United States',
    'U.K.': 'United Kingdom', 'UK': 'United Kingdom', 'Britain': 'United Kingdom',
}
LANG_MAP = {
    'english': 'English', 'English': 'English', 'Eng': 'English',
    'Hin': 'Hindi', 'Kor': 'Korean', 'Ger': 'German', 'Fre': 'French',
    'Jap': 'Japanese', 'Spa': 'Spanish', 'Ita': 'Italian', 'Chinese': 'Chinese',
}


def clean_title(title):
    if pd.isnull(title):
        return np.nan
    title = str(title).replace("\n", " ").replace("\t", " ")
    title = " ".join(title.split())
    title = title.rstrip('!')
    if title == "":
        return np.nan
    return title.title()


def clean_genre(genre):
    if pd.isnull(genre):
        return np.nan
    genre = str(genre).replace('\n', ' ').replace('\t', ' ')
    genre = genre.replace('|', ',').replace('/', ',')
    genre = " ".join(genre.split())
    if genre == "":
        return np.nan
    first = genre.split(',')[0].strip()
    return first.title() if first else np.nan


def clean_year(year):
    try:
        if pd.isnull(year):
            return np.nan
        year = float(year)
        if year < 1900 or year > 2025:
            return np.nan
        return year
    except (ValueError, TypeError):
        return np.nan


def clean_duration(duration):
    if pd.isnull(duration):
        return np.nan
    duration = str(duration).strip()
    try:
        if 'h' in duration:
            hours, minutes = duration.split('h')
            hours = int(hours.strip()) * 60
            minutes = minutes.replace('m', '').strip()
            minutes = int(minutes) if minutes else 0
            total = hours + minutes
        elif 'min' in duration:
            total = int(duration.replace('mins', '').replace('min', '').strip())
        else:
            digits = ''.join(ch for ch in duration if ch.isdigit())
            total = int(digits) if digits else np.nan
    except (ValueError, TypeError):
        return np.nan
    if pd.isnull(total) or total < 30 or total > 600:
        return np.nan
    return total


def clean_imdb(rating):
    try:
        if pd.isnull(rating):
            return np.nan
        rating = float(rating)
        if rating > 10 or rating < 0:
            return np.nan
        return rating
    except (ValueError, TypeError):
        return np.nan


def clean_votes(votes):
    try:
        if pd.isnull(votes):
            return np.nan
        votes = str(votes).replace(',', '').strip()
        return int(votes)
    except (ValueError, TypeError):
        return np.nan


def clean_budget(budget):
    try:
        if pd.isnull(budget):
            return np.nan
        budget = str(budget).replace('$', '').replace(',', '').strip()
        budget = float(budget)
        return np.nan if budget < 0 else budget
    except (ValueError, TypeError):
        return np.nan


def clean_revenue(revenue):
    try:
        if pd.isnull(revenue):
            return np.nan
        revenue = str(revenue).replace(',', '').strip()
        revenue = float(revenue)
        return np.nan if revenue <= 0 else revenue
    except (ValueError, TypeError):
        return np.nan


def clean_country(value):
    if pd.isnull(value):
        return np.nan
    return COUNTRY_MAP.get(str(value).strip(), str(value).strip())


def clean_language(lang):
    if pd.isnull(lang):
        return np.nan
    lang = str(lang).strip()
    return LANG_MAP.get(lang, lang.title())


PIPELINE_STEPS = [
    ("Remove duplicate Movie_IDs", "Keeps the first occurrence of each Movie_ID; drops the rest.", "dedupe_id"),
    ("Clean Title", "Strips whitespace/newlines, trims '!!!', title-cases, drops empty titles.", "title"),
    ("Standardise Genre", "Splits multi-genre strings, keeps the primary genre, title-cased.", "genre"),
    ("Fix Release_Year outliers", "Values outside 1900–2025 become NaN.", "year"),
    ("Normalise Duration", "Parses '3h 13m' / '160m' / '95 min' into total minutes; filters 30–600 range.", "duration"),
    ("Convert Rating to numeric", "Casts text ratings to float.", "rating"),
    ("Fix IMDb_Rating range", "Values outside 0–10 become NaN.", "imdb"),
    ("Clean Votes", "Removes comma separators, converts to integer.", "votes"),
    ("Clean Budget", "Strips '$'/',' , converts to float, negatives → NaN.", "budget"),
    ("Clean Revenue", "Strips ',', converts to float, zero/negative → NaN.", "revenue"),
    ("Parse Date_Added", "Parses 4 mixed date formats into a single datetime type.", "date"),
    ("Standardise Country", "Maps every country-name variant to one official name.", "country"),
    ("Standardise Language", "Maps abbreviations/casing variants to full language names.", "language"),
    ("Remove near-duplicate rows", "Drops rows sharing the same Title + Release_Year.", "dedupe_title_year"),
    ("Fill remaining missing values", "Median/mean for numeric columns; 'Unknown' for Title.", "fillna"),
]


def run_pipeline_step(df, key):
    """Apply one cleaning step, return (new_df, info_dict)."""
    before_nulls = int(df.isnull().sum().sum())
    before_rows = len(df)

    if key == "dedupe_id" and "Movie_ID" in df.columns:
        df = df.drop_duplicates("Movie_ID", keep="first")
    elif key == "title" and "Title" in df.columns:
        df["Title"] = df["Title"].apply(clean_title)
    elif key == "genre" and "Genre" in df.columns:
        df["Genre"] = df["Genre"].apply(clean_genre)
    elif key == "year" and "Release_Year" in df.columns:
        df["Release_Year"] = pd.to_numeric(df["Release_Year"], errors="coerce").apply(clean_year)
    elif key == "duration" and "Duration" in df.columns:
        df["Duration"] = df["Duration"].apply(clean_duration)
    elif key == "rating" and "Rating" in df.columns:
        df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    elif key == "imdb" and "IMDb_Rating" in df.columns:
        df["IMDb_Rating"] = pd.to_numeric(df["IMDb_Rating"], errors="coerce").apply(clean_imdb)
    elif key == "votes" and "Votes" in df.columns:
        df["Votes"] = df["Votes"].apply(clean_votes)
    elif key == "budget" and "Budget" in df.columns:
        df["Budget"] = df["Budget"].apply(clean_budget)
    elif key == "revenue" and "Revenue" in df.columns:
        df["Revenue"] = df["Revenue"].apply(clean_revenue)
    elif key == "date" and "Date_Added" in df.columns:
        df["Date_Added"] = pd.to_datetime(df["Date_Added"], format="mixed", errors="coerce")
    elif key == "country" and "Country" in df.columns:
        df["Country"] = df["Country"].apply(clean_country)
    elif key == "language" and "Language" in df.columns:
        df["Language"] = df["Language"].apply(clean_language)
    elif key == "dedupe_title_year" and {"Title", "Release_Year"}.issubset(df.columns):
        df = df.drop_duplicates(subset=["Title", "Release_Year"], keep="first")
    elif key == "fillna":
        for col in ["Duration", "Rating", "IMDb_Rating", "Votes"]:
            if col in df.columns and df[col].notna().any():
                df[col] = df[col].fillna(df[col].median())
        if "Release_Year" in df.columns and df["Release_Year"].notna().any():
            df["Release_Year"] = df["Release_Year"].fillna(df["Release_Year"].median())
        if "Title" in df.columns:
            df["Title"] = df["Title"].fillna("Unknown")

    after_nulls = int(df.isnull().sum().sum())
    after_rows = len(df)
    info = {
        "rows_removed": before_rows - after_rows,
        "nulls_fixed": max(before_nulls - after_nulls, 0),
        "rows_before": before_rows,
        "rows_after": after_rows,
    }
    return df, info


def full_clean(df_raw):
    df = df_raw.copy()
    log = []
    for label, desc, key in PIPELINE_STEPS:
        df, info = run_pipeline_step(df, key)
        log.append({"step": label, "desc": desc, **info})
    # final dtype polish
    for col in ["Release_Year", "Votes", "Duration"]:
        if col in df.columns:
            try:
                df[col] = df[col].astype("Int64")
            except (TypeError, ValueError):
                pass
    return df.reset_index(drop=True), log


# ──────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ──────────────────────────────────────────────────────────────────────────
if "raw_df" not in st.session_state:
    st.session_state.raw_df = None
if "clean_df" not in st.session_state:
    st.session_state.clean_df = None
if "pipeline_log" not in st.session_state:
    st.session_state.pipeline_log = None

# ──────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎬 Netflix Data Studio")
    st.caption("End-to-end data cleaning, visualised.")
    st.markdown("---")

    uploaded = st.file_uploader("Upload your dirty CSV", type=["csv"])
    use_demo = st.button("✨ Load demo dataset instead", use_container_width=True)

    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Overview", "🔎 Data Quality Audit", "🧹 Cleaning Pipeline",
         "✅ Cleaned Dataset", "📊 Insights Dashboard", "ℹ️ About Project"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Built with Python · Pandas · NumPy · Streamlit · Plotly")

# Load data
if uploaded is not None:
    try:
        st.session_state.raw_df = pd.read_csv(uploaded)
        st.session_state.clean_df = None
        st.session_state.pipeline_log = None
    except Exception as e:
        st.error(f"Couldn't read that file: {e}")
elif use_demo:
    st.session_state.raw_df = generate_dirty_demo()
    st.session_state.clean_df = None
    st.session_state.pipeline_log = None
elif st.session_state.raw_df is None:
    st.session_state.raw_df = generate_dirty_demo()

raw_df = st.session_state.raw_df

# ──────────────────────────────────────────────────────────────────────────
# HERO
# ──────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>NETFLIX DATA CLEANING STUDIO</h1>
  <p>A real-world data wrangling project — messy, inconsistent Netflix movie records transformed
  into an analysis-ready dataset, step by step, with full transparency into every decision made.</p>
  <div class="badge-row">
    <span class="badge">PANDAS</span>
    <span class="badge">NUMPY</span>
    <span class="badge">STREAMLIT</span>
    <span class="badge">PLOTLY</span>
    <span class="badge">DATA QUALITY</span>
    <span class="badge">EDA</span>
  </div>
</div>
""", unsafe_allow_html=True)


def kpi(label, value, sub="", tone="neutral"):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub {tone}">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────
# PAGE: OVERVIEW
# ──────────────────────────────────────────────────────────────────────────
if page == "🏠 Overview":
    st.markdown('<div class="section-title">Dataset Snapshot</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Rows", f"{raw_df.shape[0]:,}")
    with c2: kpi("Columns", f"{raw_df.shape[1]}")
    with c3:
        dup_ids = raw_df["Movie_ID"].duplicated().sum() if "Movie_ID" in raw_df.columns else 0
        kpi("Duplicate IDs", f"{dup_ids}", "flagged for removal" if dup_ids else "none found",
            "bad" if dup_ids else "good")
    with c4:
        total_missing = int(raw_df.isnull().sum().sum())
        kpi("Missing Cells", f"{total_missing:,}", "across all columns", "bad" if total_missing else "good")

    st.markdown('<div class="section-title">Raw Data Preview</div>', unsafe_allow_html=True)
    st.dataframe(raw_df.head(20), use_container_width=True, height=380)

    st.markdown('<div class="section-title">Column Types</div>', unsafe_allow_html=True)
    dtypes_df = pd.DataFrame({"Column": raw_df.columns, "Dtype": raw_df.dtypes.astype(str).values})
    st.dataframe(dtypes_df, use_container_width=True, hide_index=True, height=300)

# ──────────────────────────────────────────────────────────────────────────
# PAGE: DATA QUALITY AUDIT
# ──────────────────────────────────────────────────────────────────────────
elif page == "🔎 Data Quality Audit":
    st.markdown('<div class="section-title">Where Are the Problems?</div>', unsafe_allow_html=True)
    st.markdown('<p class="subtle">Every issue below was uncovered before any cleaning happened — this is the diagnosis stage.</p>', unsafe_allow_html=True)

    miss = raw_df.isnull().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    if len(miss):
        fig = px.bar(
            x=miss.values, y=miss.index, orientation="h",
            labels={"x": "Missing Values", "y": ""},
            color=miss.values, color_continuous_scale=["#3a0505", "#E50914"],
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#e5e5e5", coloraxis_showscale=False, height=420,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("No missing values detected in this dataset.")

    colA, colB = st.columns(2)
    with colA:
        st.markdown('<div class="step-card"><div class="step-title">🆔 Duplicate Movie IDs</div>', unsafe_allow_html=True)
        if "Movie_ID" in raw_df.columns:
            dup_count = raw_df["Movie_ID"].duplicated().sum()
            st.markdown(f'<div class="step-desc">{dup_count} duplicate ID row(s) found. These will collapse to the first occurrence.</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="step-desc">No Movie_ID column present.</div></div>', unsafe_allow_html=True)

    with colB:
        st.markdown('<div class="step-card"><div class="step-title">🎯 Out-of-range values</div>', unsafe_allow_html=True)
        issues = []
        if "Release_Year" in raw_df.columns:
            yrs = pd.to_numeric(raw_df["Release_Year"], errors="coerce")
            bad_yrs = ((yrs < 1900) | (yrs > 2025)).sum()
            issues.append(f"Release_Year outside 1900–2025: {bad_yrs}")
        if "IMDb_Rating" in raw_df.columns:
            imdb = pd.to_numeric(raw_df["IMDb_Rating"], errors="coerce")
            bad_imdb = ((imdb < 0) | (imdb > 10)).sum()
            issues.append(f"IMDb_Rating outside 0–10: {bad_imdb}")
        st.markdown(f'<div class="step-desc">{"<br>".join(issues) if issues else "None found"}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Sample of Messy Values</div>', unsafe_allow_html=True)
    sample_cols = [c for c in ["Title", "Genre", "Duration", "Votes", "Budget", "Revenue", "Country", "Language"] if c in raw_df.columns]
    st.dataframe(raw_df[sample_cols].head(12), use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────
# PAGE: CLEANING PIPELINE
# ──────────────────────────────────────────────────────────────────────────
elif page == "🧹 Cleaning Pipeline":
    st.markdown('<div class="section-title">Step-by-Step Cleaning Walkthrough</div>', unsafe_allow_html=True)
    st.markdown('<p class="subtle">Each step mirrors a documented decision from the original notebook — nothing is a black box.</p>', unsafe_allow_html=True)

    run = st.button("▶ Run Full Cleaning Pipeline", use_container_width=False)

    if run:
        progress = st.progress(0, text="Starting…")
        df = raw_df.copy()
        log = []
        for i, (label, desc, key) in enumerate(PIPELINE_STEPS):
            progress.progress((i + 1) / len(PIPELINE_STEPS), text=f"Running: {label}")
            df, info = run_pipeline_step(df, key)
            log.append({"step": label, "desc": desc, **info})
        progress.empty()
        st.session_state.clean_df = df
        st.session_state.pipeline_log = log
        st.success(f"Pipeline complete — {raw_df.shape[0]:,} → {df.shape[0]:,} rows, "
                    f"{int(raw_df.isnull().sum().sum()):,} → {int(df.isnull().sum().sum()):,} missing cells.")

    if st.session_state.pipeline_log:
        for entry in st.session_state.pipeline_log:
            fixed_bits = []
            if entry["rows_removed"] > 0:
                fixed_bits.append(f"🗑️ {entry['rows_removed']} row(s) removed")
            if entry["nulls_fixed"] > 0:
                fixed_bits.append(f"🩹 {entry['nulls_fixed']} null(s) resolved")
            fixed_str = " · ".join(fixed_bits) if fixed_bits else "no structural change"
            st.markdown(f"""
            <div class="step-card">
                <div class="step-title">{entry['step']}</div>
                <div class="step-desc">{entry['desc']}</div>
                <div class="step-desc" style="margin-top:6px;color:#3ddc84;">{fixed_str}</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("Click **Run Full Cleaning Pipeline** to see each transformation applied live.")

# ──────────────────────────────────────────────────────────────────────────
# PAGE: CLEANED DATASET
# ──────────────────────────────────────────────────────────────────────────
elif page == "✅ Cleaned Dataset":
    st.markdown('<div class="section-title">Analysis-Ready Data</div>', unsafe_allow_html=True)

    if st.session_state.clean_df is None:
        st.warning("Run the cleaning pipeline first (see **🧹 Cleaning Pipeline** page).")
        if st.button("Run it now"):
            df, log = full_clean(raw_df)
            st.session_state.clean_df = df
            st.session_state.pipeline_log = log
            st.rerun()
    else:
        clean_df = st.session_state.clean_df
        c1, c2, c3, c4 = st.columns(4)
        with c1: kpi("Rows Before", f"{raw_df.shape[0]:,}")
        with c2: kpi("Rows After", f"{clean_df.shape[0]:,}", tone="good")
        with c3:
            before_m = int(raw_df.isnull().sum().sum())
            after_m = int(clean_df.isnull().sum().sum())
            kpi("Missing Before → After", f"{before_m:,} → {after_m:,}", tone="good")
        with c4:
            pct = round(100 * (1 - clean_df.isnull().sum().sum() / max(raw_df.size, 1)), 1)
            kpi("Data Completeness", f"{pct}%", tone="good")

        search = st.text_input("🔍 Search by Title", "")
        show_df = clean_df
        if search and "Title" in clean_df.columns:
            show_df = clean_df[clean_df["Title"].astype(str).str.contains(search, case=False, na=False)]
        st.dataframe(show_df, use_container_width=True, height=450)

        csv_buf = io.StringIO()
        clean_df.to_csv(csv_buf, index=False)
        st.download_button(
            "⬇ Download Cleaned CSV",
            data=csv_buf.getvalue(),
            file_name="netflix_movies_cleaned.csv",
            mime="text/csv",
        )

# ──────────────────────────────────────────────────────────────────────────
# PAGE: INSIGHTS DASHBOARD
# ──────────────────────────────────────────────────────────────────────────
elif page == "📊 Insights Dashboard":
    st.markdown('<div class="section-title">What the Clean Data Tells Us</div>', unsafe_allow_html=True)

    if st.session_state.clean_df is None:
        st.warning("Run the cleaning pipeline first (see **🧹 Cleaning Pipeline** page).")
        if st.button("Run it now", key="run_dash"):
            df, log = full_clean(raw_df)
            st.session_state.clean_df = df
            st.session_state.pipeline_log = log
            st.rerun()
    else:
        df = st.session_state.clean_df
        plot_theme = dict(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#e5e5e5")

        row1 = st.columns(2)
        with row1[0]:
            if "Genre" in df.columns and df["Genre"].notna().any():
                g = df["Genre"].value_counts().head(8)
                fig = px.pie(values=g.values, names=g.index, hole=0.55,
                             color_discrete_sequence=px.colors.sequential.Reds_r)
                fig.update_layout(**plot_theme, title="Top Genres", height=380)
                st.plotly_chart(fig, use_container_width=True)
        with row1[1]:
            if "Country" in df.columns and df["Country"].notna().any():
                c = df["Country"].value_counts().head(8)
                fig = px.bar(x=c.values, y=c.index, orientation="h",
                             color=c.values, color_continuous_scale=["#3a0505", "#E50914"])
                fig.update_layout(**plot_theme, title="Top Countries", coloraxis_showscale=False, height=380)
                st.plotly_chart(fig, use_container_width=True)

        row2 = st.columns(2)
        with row2[0]:
            if "IMDb_Rating" in df.columns and df["IMDb_Rating"].notna().any():
                fig = px.histogram(df, x="IMDb_Rating", nbins=20, color_discrete_sequence=["#E50914"])
                fig.update_layout(**plot_theme, title="IMDb Rating Distribution", height=380)
                st.plotly_chart(fig, use_container_width=True)
        with row2[1]:
            if "Release_Year" in df.columns and df["Release_Year"].notna().any():
                yr = df["Release_Year"].value_counts().sort_index()
                fig = px.line(x=yr.index, y=yr.values, markers=True,
                              color_discrete_sequence=["#E50914"])
                fig.update_layout(**plot_theme, title="Movies Released per Year",
                                   xaxis_title="Year", yaxis_title="Count", height=380)
                st.plotly_chart(fig, use_container_width=True)

        if {"Budget", "Revenue"}.issubset(df.columns) and df["Budget"].notna().any():
            fig = px.scatter(df.dropna(subset=["Budget", "Revenue"]), x="Budget", y="Revenue",
                              color="IMDb_Rating" if "IMDb_Rating" in df.columns else None,
                              color_continuous_scale=["#3a0505", "#E50914", "#ff9d9d"],
                              hover_data=["Title"] if "Title" in df.columns else None)
            fig.update_layout(**plot_theme, title="Budget vs Revenue", height=430)
            st.plotly_chart(fig, use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────
# PAGE: ABOUT
# ──────────────────────────────────────────────────────────────────────────
elif page == "ℹ️ About Project":
    st.markdown('<div class="section-title">About This Project</div>', unsafe_allow_html=True)
    st.markdown("""
This app is an interactive front-end for a real-world **data cleaning project** performed on a
messy Netflix movies dataset. It demonstrates the full workflow a data analyst follows in practice:

**Problems diagnosed & fixed**

| Issue | Technique |
|---|---|
| Duplicate Movie IDs | `drop_duplicates(subset="Movie_ID")` |
| Inconsistent title formatting (case, whitespace, `!!!`) | Custom cleaning function + `.apply()` |
| Multi-value / inconsistent genres | String splitting + title-casing |
| Release year outliers (e.g. 1890, 2099) | Domain-rule validation |
| Mixed duration formats (`"3h 13m"`, `"160m"`) | Custom parser to total minutes |
| Ratings stored as text | `pd.to_numeric()` |
| IMDb ratings outside 0–10 | Domain-rule validation |
| Votes with comma separators | String cleaning + `int()` |
| Budget with `$`, commas, negatives | Regex-free string cleaning + rule-based NaN |
| Revenue with commas & zero values | Same pattern as Budget |
| Dates in 4 different formats | `pd.to_datetime(format="mixed")` |
| Country/Language name variants & abbreviations | Lookup dictionaries |
| Near-duplicate rows (same title + year) | `drop_duplicates(subset=[...])` |
| Remaining missing numeric values | Median / mean imputation |
| Incorrect dtypes | `astype()`, nullable `"Int64"` |

**Tech stack:** Python · Pandas · NumPy · Streamlit · Plotly

**Why this matters:** dirty data is the norm, not the exception, in real analytics work. This
project shows a transparent, reproducible, and explainable approach to turning unreliable raw
data into something trustworthy enough to build dashboards, reports, or ML models on.
""")
    st.markdown("---")
    st.markdown('<p class="subtle">Feel free to fork, adapt the cleaning rules, and swap in your own dataset.</p>', unsafe_allow_html=True)