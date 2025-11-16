import polars as pl
import re
import matplotlib.pyplot as plt
import streamlit as st
from pathlib import Path

# ---------- Paths ----------
DATA_DIR = Path("data")           # <-- inside project folder
CLEAN_DIR = DATA_DIR / "cleaned"
AGG_DIR = DATA_DIR / "agg"

CLEAN_PATH = CLEAN_DIR / "cleaned.parquet"
AGG1 = AGG_DIR / "agg_daily_close.parquet"
AGG2 = AGG_DIR / "agg_volume_by_sector.parquet"
AGG3 = AGG_DIR / "agg_daily_return.parquet"

RAW_URL = "https://raw.githubusercontent.com/gchandra10/filestorage/refs/heads/main/stock_market.csv"

# ---------- Helpers ----------
def snake_case(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s)
    return s.strip("_")

# ---------- Step 1: Clean Data ----------
def clean_data():
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading CSV from GitHub...")
    df = pl.read_csv(RAW_URL)

    # Normalize headers
    df = df.rename({col: snake_case(col) for col in df.columns})

    # Clean string columns and replace null-like values
    null_values = ["", "NA", "N/A", "null", "-"]
    string_cols = [col for col in df.columns if df[col].dtype == pl.Utf8]

    for col in string_cols:
        df = df.with_columns(
            pl.Series(
                col,
                [s.strip() if isinstance(s, str) and s not in null_values else None for s in df[col]]
            )
        )

    # Parse trade_date
    if "trade_date" in df.columns:
        df = df.with_columns(pl.col("trade_date").str.strptime(pl.Date, strict=False))

    # Deduplicate rows
    df = df.unique()

    # Save cleaned parquet
    df.write_parquet(CLEAN_PATH)
    print("✅ Saved cleaned parquet at:", CLEAN_PATH.resolve())
    return df

# ---------- Step 2: Aggregations ----------
def create_aggs(df):
    AGG_DIR.mkdir(parents=True, exist_ok=True)

    # Daily average close by ticker
    agg1 = df.group_by(["trade_date", "ticker"]).agg(
        pl.col("close_price").mean().alias("avg_close")
    )
    agg1.write_parquet(AGG1)
    print("✅ Saved agg1 parquet at:", AGG1.resolve())

    # Average volume by sector
    if "sector" in df.columns:
        agg2 = df.group_by("sector").agg(
            pl.col("volume").mean().alias("avg_volume")
        )
        agg2.write_parquet(AGG2)
        print("✅ Saved agg2 parquet at:", AGG2.resolve())

    # Daily return by ticker
    agg3 = df.sort(["ticker", "trade_date"]).with_columns(
        pl.col("close_price").pct_change().alias("daily_return")
    )
    agg3.write_parquet(AGG3)
    print("✅ Saved agg3 parquet at:", AGG3.resolve())

# ---------- Step 3: Streamlit Dashboard ----------
def run_dashboard():
    st.title("📈 Stock Market Dashboard")

    # Load aggregates
    daily_close = pl.read_parquet(AGG1)
    volume_sector = pl.read_parquet(AGG2)
    daily_return = pl.read_parquet(AGG3)

    # Filters
    ticker_options = [t for t in daily_close["ticker"].unique().to_list() if t is not None]
    selected_ticker = st.selectbox("Select Ticker", ticker_options)

    start_date = st.date_input("Start Date")
    end_date = st.date_input("End Date")

    # Filter daily avg close
    filtered = daily_close.filter(
        (pl.col("ticker") == selected_ticker) &
        (pl.col("trade_date").is_between(start_date, end_date))
    )

    st.subheader("Daily Avg Close")
    st.dataframe(filtered)

    fig, ax = plt.subplots()
    ax.plot(filtered["trade_date"].to_list(), filtered["avg_close"].to_list())
    ax.set_xlabel("Date")
    ax.set_ylabel("Avg Close")
    st.pyplot(fig)

    # Filter volume by sector and remove nulls
    volume_sector_clean = volume_sector.filter(
        (pl.col("sector").is_not_null()) & (pl.col("avg_volume").is_not_null())
    )

    st.subheader("Average Volume by Sector")
    st.dataframe(volume_sector_clean)

    fig2, ax2 = plt.subplots()
    ax2.bar(volume_sector_clean["sector"].to_list(), volume_sector_clean["avg_volume"].to_list())
    ax2.set_xlabel("Sector")
    ax2.set_ylabel("Avg Volume")
    st.pyplot(fig2)

    # Filter daily return and remove nulls
    ticker_returns = daily_return.filter(
        (pl.col("ticker") == selected_ticker) & (pl.col("daily_return").is_not_null())
    )

    st.subheader("Daily Return")
    st.dataframe(ticker_returns)

    fig3, ax3 = plt.subplots()
    ax3.plot(ticker_returns["trade_date"].to_list(), ticker_returns["daily_return"].to_list())
    ax3.set_xlabel("Date")
    ax3.set_ylabel("Daily Return")
    st.pyplot(fig3)

# ---------- Main ----------
if __name__ == "__main__":
    df = clean_data()
    create_aggs(df)
    run_dashboard()
