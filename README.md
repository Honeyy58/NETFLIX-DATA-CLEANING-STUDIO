# 🎬 Netflix Data Cleaning Studio

An interactive, portfolio-ready Streamlit app built on top of a real Netflix
movies data-cleaning project (Pandas + NumPy).

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

No CSV? No problem — the app ships with a built-in **"Load demo dataset"**
button that generates a realistic messy Netflix dataset with all the same
problems (duplicate IDs, mixed date formats, budget with `$`/commas, outlier
years, etc.), so it works out of the box for demos, screen recordings, or a
LinkedIn GIF.

To use your own data, upload a CSV with (a subset of) these columns:
`Movie_ID, Title, Genre, Release_Year, Duration, Rating, IMDb_Rating, Votes,
Budget, Revenue, Date_Added, Country, Language, Director, Cast,
Production_House`.

## Deploy it for free (so you can share a live link on LinkedIn/Naukri/Indeed)

The easiest option is **Streamlit Community Cloud**:

1. Push this folder to a public GitHub repo (include `app.py` and
   `requirements.txt`).
2. Go to https://share.streamlit.io, sign in with GitHub, and click
   "New app".
3. Point it at your repo and `app.py`. Deploy.
4. You'll get a public URL like `https://your-app.streamlit.app` — put that
   link directly in your LinkedIn post / resume / Naukri profile.

## What's inside

- **Overview** — dataset shape, dtypes, raw preview
- **Data Quality Audit** — missing-value chart, duplicate/outlier detection
- **Cleaning Pipeline** — run the full pipeline and watch each of the 15
  cleaning steps report exactly what it fixed
- **Cleaned Dataset** — searchable table + CSV download
- **Insights Dashboard** — genre/country breakdowns, rating distribution,
  release-year trend, budget vs. revenue scatter
- **About Project** — a written summary of every issue found and how it was
  fixed, ready to copy into a LinkedIn post or portfolio README
