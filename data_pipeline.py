"""
Trading ML Lab - Data Pipeline
Methodology: Marcos López de Prado (Advances in Financial Machine Learning)

Supports two data sources (select via --source):
  csv       : legacy Kibot CSV tick data  (IVE_ticks.csv)
  databento : Databento .dbn.zst files    (raw_data/ folder, schema TBBO)

Pipeline:
  1. Ingest raw ticks
  2. Build Volume Bars
  3. Microstructure features (OFI, aggressor side)  ← Databento only
  4. Feature engineering
  5. Triple Barrier labeling
  6. Export to Parquet

Usage:
  # Databento MNQ (default)
  python data_pipeline.py --source databento --raw-dir raw_data/ --output mnq_dataset.parquet

  # Legacy Kibot CSV
  python data_pipeline.py --source csv --input IVE_ticks.csv --output ive_dataset.parquet
"""

import argparse
import logging
from pathlib import Path

import databento as db
import numpy as np
import polars as pl

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1A. INGESTION — Databento (.dbn.zst, schema TBBO)
# ---------------------------------------------------------------------------

# Outright front-month contracts only — exclude calendar spreads (contain "-")
_SPREAD_PATTERN = r"-"


def _front_month_symbol(df_pd) -> str:
    """Return the symbol with the highest traded volume (= front-month contract)."""
    outrights = df_pd[~df_pd["symbol"].str.contains(_SPREAD_PATTERN, regex=True)]
    return outrights.groupby("symbol")["size"].sum().idxmax()


def _file_to_polars(path: Path) -> pl.DataFrame | None:
    """
    Read one .dbn.zst file, keep only front-month trades, return a Polars
    DataFrame with the unified tick schema.

    TBBO schema columns we use:
      ts_event   — event timestamp (nanosecond UTC, becomes our 'timestamp')
      price      — trade price (already float after databento.to_df())
      size       — traded contracts (our 'volume')
      side       — aggressor: 'B'=buyer, 'A'=seller, 'N'=neutral
      bid_px_00  — best bid price at trade time
      ask_px_00  — best ask price at trade time
      bid_sz_00  — best bid size
      ask_sz_00  — best ask size

    All records in TBBO have action='T' (trade), so no filtering on action needed.
    """
    store  = db.DBNStore.from_file(str(path))
    df_pd  = store.to_df().reset_index()   # ts_recv is the index; bring it in

    # Keep only outrights and select front-month
    df_pd = df_pd[~df_pd["symbol"].str.contains(_SPREAD_PATTERN, regex=True)]
    if df_pd.empty:
        return None

    fm = _front_month_symbol(df_pd)
    df_pd = df_pd[df_pd["symbol"] == fm].copy()

    # Select only the columns we need
    df_pd = df_pd[["ts_event", "price", "size", "side", "bid_px_00", "ask_px_00",
                   "bid_sz_00", "ask_sz_00"]].copy()

    # Convert to Polars (fast, zero-copy via Arrow)
    pl_df = pl.from_pandas(df_pd).rename({
        "ts_event":   "timestamp",
        "size":       "volume",
        "bid_px_00":  "bid",
        "ask_px_00":  "ask",
        "bid_sz_00":  "bid_sz",
        "ask_sz_00":  "ask_sz",
    }).with_columns(
        # Ensure timestamp is Datetime (it arrives as datetime64[ns, UTC])
        pl.col("timestamp").dt.replace_time_zone(None).cast(pl.Datetime("us")),
        pl.col("volume").cast(pl.Int64),
    ).sort("timestamp")

    return pl_df


def load_databento_ticks(raw_dir: str | Path) -> pl.DataFrame:
    """
    Load all .dbn.zst files in `raw_dir`, keep front-month trades, and
    concatenate into a single time-sorted Polars DataFrame.

    Files are processed one at a time to keep peak RAM proportional to a
    single day's data (~10-50 MB), not the full dataset.
    """
    raw_dir = Path(raw_dir)
    files   = sorted(raw_dir.glob("*.dbn.zst"))
    if not files:
        raise FileNotFoundError(f"No .dbn.zst files found in {raw_dir}")

    log.info("Found %d .dbn.zst files in %s", len(files), raw_dir)

    frames: list[pl.DataFrame] = []
    for f in files:
        log.info("  Reading %s …", f.name)
        chunk = _file_to_polars(f)
        if chunk is not None:
            frames.append(chunk)

    ticks = pl.concat(frames, rechunk=False).sort("timestamp")
    log.info("Loaded %d total ticks from Databento", len(ticks))
    return ticks


# ---------------------------------------------------------------------------
# 1B. INGESTION — Legacy Kibot CSV
# ---------------------------------------------------------------------------

# Kibot tick format: Date, Time, Price, Bid, Ask, Volume
KIBOT_SCHEMA = {
    "date":   pl.Utf8,
    "time":   pl.Utf8,
    "price":  pl.Float64,
    "bid":    pl.Float64,
    "ask":    pl.Float64,
    "volume": pl.Int64,
}


def load_csv_ticks(path: str | Path) -> pl.DataFrame:
    """Load Kibot CSV tick file using Polars streaming scan (low RAM)."""
    log.info("Loading CSV ticks from %s …", path)

    df = (
        pl.scan_csv(
            path,
            has_header=False,
            new_columns=list(KIBOT_SCHEMA.keys()),
            schema_overrides=KIBOT_SCHEMA,
            low_memory=True,
        )
        .with_columns(
            pl.concat_str(["date", "time"], separator=" ")
            .str.strptime(pl.Datetime, "%m/%d/%Y %H:%M:%S")
            .alias("timestamp")
        )
        .drop(["date", "time"])
        .select(["timestamp", "price", "volume", "bid", "ask"])
        .collect(engine="streaming")
    )

    log.info("Loaded %d ticks", len(df))
    return df


# ---------------------------------------------------------------------------
# 2. MICROSTRUCTURE — OFI & Aggressor Side  (Cont, Kukanov & Stoikov, 2014)
# ---------------------------------------------------------------------------

def compute_microstructure(ticks: pl.DataFrame) -> pl.DataFrame:
    """
    Add tick-level microstructure signals to the raw tick DataFrame.

    Only called when the data source is Databento (requires bid_sz / ask_sz
    and side columns).

    Signals
    -------
    aggressor : +1 = buyer aggressor (hit ask), -1 = seller aggressor (hit bid)
                0 = neutral / unknown
                Directly from TBBO `side` field — no inference needed.

    ofi_tick  : Order Flow Imbalance per tick (Cont et al., 2014).
                Measures pressure at the best quote level:

                ΔBid = bid_sz  − bid_sz_prev  if bid_px unchanged
                     = +bid_sz               if bid_px improved  (bid moved up)
                     = −bid_sz_prev          if bid_px worsened  (bid moved down)

                ΔAsk = ask_sz_prev − ask_sz  if ask_px unchanged
                     = +ask_sz_prev         if ask_px worsened  (ask moved up)
                     = −ask_sz              if ask_px improved  (ask moved down)

                OFI = ΔBid − ΔAsk
                Positive OFI → net buying pressure; negative → net selling.
    """
    if "side" not in ticks.columns:
        log.warning("No 'side' column — skipping microstructure computation.")
        return ticks

    log.info("Computing tick-level microstructure (OFI + aggressor side) …")

    df = ticks.with_columns(
        # ── Aggressor side ────────────────────────────────────────────────
        pl.when(pl.col("side") == "B").then(pl.lit(1))
          .when(pl.col("side") == "A").then(pl.lit(-1))
          .otherwise(pl.lit(0))
          .cast(pl.Int8)
          .alias("aggressor"),

        # ── Lagged best-quote columns needed for OFI ─────────────────────
        pl.col("bid").shift(1).alias("bid_prev"),
        pl.col("ask").shift(1).alias("ask_prev"),
        pl.col("bid_sz").shift(1).alias("bid_sz_prev"),
        pl.col("ask_sz").shift(1).alias("ask_sz_prev"),
    ).with_columns(
        # ── ΔBid (signed change in best-bid liquidity) ────────────────────
        pl.when(pl.col("bid") > pl.col("bid_prev"))          # bid price improved
            .then(pl.col("bid_sz").cast(pl.Float64))
          .when(pl.col("bid") < pl.col("bid_prev"))          # bid price worsened
            .then(-pl.col("bid_sz_prev").cast(pl.Float64))
          .otherwise(                                          # bid price unchanged
            (pl.col("bid_sz") - pl.col("bid_sz_prev")).cast(pl.Float64)
          )
          .alias("_delta_bid"),

        # ── ΔAsk (signed change in best-ask liquidity, inverted) ──────────
        pl.when(pl.col("ask") < pl.col("ask_prev"))          # ask price improved
            .then(pl.col("ask_sz").cast(pl.Float64))
          .when(pl.col("ask") > pl.col("ask_prev"))          # ask price worsened
            .then(-pl.col("ask_sz_prev").cast(pl.Float64))
          .otherwise(                                          # ask price unchanged
            (pl.col("ask_sz_prev") - pl.col("ask_sz")).cast(pl.Float64)
          )
          .alias("_delta_ask"),
    ).with_columns(
        (pl.col("_delta_bid") - pl.col("_delta_ask")).alias("ofi_tick")
    ).drop(["bid_prev", "ask_prev", "bid_sz_prev", "ask_sz_prev",
            "_delta_bid", "_delta_ask"])

    return df


# ---------------------------------------------------------------------------
# 3. VOLUME BARS
# ---------------------------------------------------------------------------

def build_volume_bars(ticks: pl.DataFrame, threshold: int) -> pl.DataFrame:
    """
    Aggregate raw ticks into Volume Bars (López de Prado, Ch. 2).

    A new bar closes every time cumulative traded volume crosses `threshold`.
    When microstructure columns are present (Databento source), also aggregates:
      - ofi_bar   : sum of tick OFI over the bar  → net order-flow pressure
      - buy_vol   : volume traded by buyer aggressors
      - sell_vol  : volume traded by seller aggressors
      - vol_imb   : (buy_vol − sell_vol) / total_volume  → signed vol imbalance

    Parameters
    ----------
    threshold : MNQ starting point → 25_000 contracts/bar ≈ 50 bars/day.
                Tune until daily bar count is stable at 30–60.
    """
    log.info("Building Volume Bars (threshold=%d) …", threshold)

    has_micro = "aggressor" in ticks.columns

    df = ticks.with_columns(
        (pl.col("volume").cum_sum() // threshold).alias("bar_id")
    )

    # Base aggregations (always present)
    agg_exprs = [
        pl.col("timestamp").first().alias("open_time"),
        pl.col("timestamp").last().alias("close_time"),
        pl.col("price").first().alias("open"),
        pl.col("price").max().alias("high"),
        pl.col("price").min().alias("low"),
        pl.col("price").last().alias("close"),
        pl.col("volume").sum().alias("volume"),
        (pl.col("price") * pl.col("volume")).sum().alias("_pv"),
        pl.len().alias("tick_count"),
        (pl.col("ask") - pl.col("bid")).mean().alias("mean_spread"),
    ]

    # Microstructure aggregations (Databento only)
    if has_micro:
        agg_exprs += [
            pl.col("ofi_tick").sum().alias("ofi_bar"),
            # buy_vol: contracts where buyer was aggressor
            pl.when(pl.col("aggressor") == 1)
              .then(pl.col("volume")).otherwise(0).sum().alias("buy_vol"),
            # sell_vol: contracts where seller was aggressor
            pl.when(pl.col("aggressor") == -1)
              .then(pl.col("volume")).otherwise(0).sum().alias("sell_vol"),
        ]

    bars = (
        df.group_by("bar_id", maintain_order=True)
          .agg(agg_exprs)
          .with_columns(
              (pl.col("_pv") / pl.col("volume")).alias("vwap")
          )
          .drop(["_pv", "bar_id"])
          .sort("open_time")
    )

    if has_micro:
        bars = bars.with_columns(
            # Signed volume imbalance ∈ [-1, +1]
            ((pl.col("buy_vol") - pl.col("sell_vol")) / pl.col("volume"))
            .alias("vol_imb")
        )

    log.info("Created %d volume bars", len(bars))
    return bars


# ---------------------------------------------------------------------------
# 4. FEATURE ENGINEERING
# ---------------------------------------------------------------------------

def engineer_features(bars: pl.DataFrame) -> pl.DataFrame:
    """
    Compute features on Volume Bars (López de Prado, Ch. 17-18).

    Standard features (always):
      log_return     — log(close_t / close_{t-1})
      hl_range       — (high − low) / close
      bar_direction  — sign of previous bar return
      vol_20         — rolling 20-bar realised volatility
      vol_ratio      — vol_20 / vol_20.shift(20)
      tick_imbalance — tick_count / volume
      spread_norm    — mean_spread / close
      vwap_dev       — (close − vwap) / vwap

    Microstructure features (Databento only):
      ofi_norm       — ofi_bar / volume  (normalised order-flow imbalance)
      ofi_cumsum_10  — rolling 10-bar cumulative OFI / volume  (trend pressure)
      vol_imb        — already on bars; also lagged version
      buy_sell_ratio — buy_vol / (sell_vol + 1)  (avoids div-by-zero)
    """
    log.info("Engineering features …")

    has_micro = "ofi_bar" in bars.columns

    bars = bars.with_columns(
        (pl.col("close") / pl.col("close").shift(1)).log().alias("log_return"),
        ((pl.col("high") - pl.col("low")) / pl.col("close")).alias("hl_range"),
        (pl.col("tick_count") / pl.col("volume")).alias("tick_imbalance"),
        (pl.col("mean_spread") / pl.col("close")).alias("spread_norm"),
        ((pl.col("close") - pl.col("vwap")) / pl.col("vwap")).alias("vwap_dev"),
    ).with_columns(
        pl.col("log_return").shift(1).sign().alias("bar_direction"),
        pl.col("log_return").rolling_std(window_size=20, min_samples=2).alias("vol_20"),
    ).with_columns(
        (pl.col("vol_20") / pl.col("vol_20").shift(20)).alias("vol_ratio"),
    )

    if has_micro:
        bars = bars.with_columns(
            # Normalised OFI: order-flow pressure per contract traded
            (pl.col("ofi_bar") / pl.col("volume")).alias("ofi_norm"),
            # Buy/sell ratio (log-transformed for symmetry around 0)
            (pl.col("buy_vol") / (pl.col("sell_vol") + 1))
              .log().alias("buy_sell_ratio"),
        ).with_columns(
            # Rolling 10-bar OFI pressure: persistent imbalance signal
            pl.col("ofi_norm")
              .rolling_sum(window_size=10, min_samples=2)
              .alias("ofi_cumsum_10"),
            # Lagged volume imbalance (previous bar's aggressor dominance)
            pl.col("vol_imb").shift(1).alias("vol_imb_lag1"),
        )

    return bars


# ---------------------------------------------------------------------------
# 5. TRIPLE BARRIER LABELING  (López de Prado, Ch. 3)
# ---------------------------------------------------------------------------

def _ewm_volatility(bars: pl.DataFrame, lookback: int = 20) -> pl.Series:
    """
    Exponentially-weighted volatility from log-returns.
    More adaptive to vol-regime changes than a simple rolling std.
    """
    returns = bars["log_return"].to_numpy()
    alpha   = 2.0 / (lookback + 1)
    w       = (1 - alpha) ** np.arange(lookback)
    w      /= w.sum()

    vol = np.full(len(returns), np.nan)
    for i in range(lookback, len(returns)):
        window  = returns[i - lookback : i]
        vol[i]  = np.sqrt(np.dot(w, (window - window.mean()) ** 2))

    return pl.Series("daily_vol", vol)


def triple_barrier_labels(
    bars: pl.DataFrame,
    pt_sl_ratio: float = 1.0,
    sl_multiplier: float = 2.0,
    vertical_bars: int = 10,
) -> pl.DataFrame:
    """
    Triple Barrier labeling (López de Prado, Ch. 3).

    Barriers (all dynamic, set relative to EWMA volatility):
      Upper  (+1) : price rises   sl_multiplier × vol × pt_sl_ratio
      Lower  (-1) : price falls   sl_multiplier × vol
      Vertical(0) : neither hit within `vertical_bars` forward bars

    MNQ parameter guidance
    ----------------------
    sl_multiplier : 2.0 standard | 1.5 scalp | 3.0 swing
    pt_sl_ratio   : 1.0 symmetric | 1.5–2.0 to favour larger winners
    vertical_bars : 10 @ 25k-vol bars ≈ 20–30 min holding period
    """
    log.info(
        "Applying Triple Barrier (sl×%.1f, pt/sl=%.1f, vert=%d bars) …",
        sl_multiplier, pt_sl_ratio, vertical_bars,
    )

    bars   = bars.with_columns(_ewm_volatility(bars).alias("daily_vol"))
    closes = bars["close"].to_numpy()
    vols   = bars["daily_vol"].to_numpy()
    n      = len(bars)

    sl_width = sl_multiplier * vols
    pt_width = sl_width * pt_sl_ratio
    labels   = np.zeros(n, dtype=np.int8)

    for i in range(n):
        if np.isnan(vols[i]) or vols[i] == 0:
            continue
        entry   = closes[i]
        upper   = entry + pt_width[i]
        lower   = entry - sl_width[i]
        horizon = min(i + vertical_bars, n - 1)
        for j in range(i + 1, horizon + 1):
            if closes[j] >= upper:
                labels[i] = 1
                break
            if closes[j] <= lower:
                labels[i] = -1
                break

    labels[n - vertical_bars :] = 0

    return bars.with_columns(
        pl.Series("pt_width", pt_width),
        pl.Series("sl_width", sl_width),
        pl.Series("label", labels),
    )


# ---------------------------------------------------------------------------
# 6. EXPORT
# ---------------------------------------------------------------------------

def export_parquet(df: pl.DataFrame, path: str | Path) -> None:
    """Write labeled dataset to Parquet (Snappy). Drops uncomputable rows."""
    log.info("Exporting to %s …", path)
    df = df.drop_nulls(subset=["log_return", "vol_20", "label"])
    df.write_parquet(path, compression="snappy")
    log.info("Saved %d labeled bars → %s", len(df), path)


# ---------------------------------------------------------------------------
# 7. ORCHESTRATION
# ---------------------------------------------------------------------------

def run_pipeline(
    source: str,
    output_path: str,
    raw_dir: str | None        = None,
    input_path: str | None     = None,
    volume_threshold: int      = 25_000,
    sl_multiplier: float       = 2.0,
    pt_sl_ratio: float         = 1.0,
    vertical_bars: int         = 10,
) -> pl.DataFrame:

    # ── 1. Ingest ──────────────────────────────────────────────────────────
    if source == "databento":
        ticks = load_databento_ticks(raw_dir)
        ticks = compute_microstructure(ticks)
    else:
        ticks = load_csv_ticks(input_path)

    # ── 2–4. Bars + features ───────────────────────────────────────────────
    bars    = build_volume_bars(ticks, threshold=volume_threshold)
    bars    = engineer_features(bars)

    # ── 5. Labels ──────────────────────────────────────────────────────────
    labeled = triple_barrier_labels(
        bars,
        pt_sl_ratio=pt_sl_ratio,
        sl_multiplier=sl_multiplier,
        vertical_bars=vertical_bars,
    )

    # ── 6. Export ──────────────────────────────────────────────────────────
    export_parquet(labeled, output_path)

    dist = labeled["label"].value_counts().sort("label")
    log.info("Label distribution:\n%s", dist)

    return labeled


# ---------------------------------------------------------------------------
# 8. CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="López de Prado ML Pipeline")
    p.add_argument("--source", choices=["databento", "csv"], default="databento",
                   help="Data source (default: databento)")
    p.add_argument("--raw-dir",  default="raw_data/",
                   help="Folder with .dbn.zst files (databento source)")
    p.add_argument("--input",
                   help="Path to Kibot CSV file (csv source)")
    p.add_argument("--output",   required=True, help="Output .parquet path")
    p.add_argument("--volume-threshold", type=int,   default=25_000,
                   help="Contracts per volume bar (default 25 000 ≈ 50 bars/day for MNQ)")
    p.add_argument("--sl-multiplier",    type=float, default=2.0,
                   help="Stop-loss width in vol units (default 2.0)")
    p.add_argument("--pt-sl-ratio",      type=float, default=1.0,
                   help="Profit-target / stop-loss ratio (default 1.0 = symmetric)")
    p.add_argument("--vertical-bars",    type=int,   default=10,
                   help="Max holding period in bars (default 10)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_pipeline(
        source=args.source,
        output_path=args.output,
        raw_dir=args.raw_dir,
        input_path=args.input,
        volume_threshold=args.volume_threshold,
        sl_multiplier=args.sl_multiplier,
        pt_sl_ratio=args.pt_sl_ratio,
        vertical_bars=args.vertical_bars,
    )
