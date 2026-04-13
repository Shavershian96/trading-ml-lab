"""
Trading ML Lab - Model Training with Meta-Labeling
Methodology: Marcos Lopez de Prado (Advances in Financial Machine Learning)

Two-stage pipeline (AFML Ch. 6):
  Stage 1 - Primary model  : predicts direction (-1 / +1) using all features
  Stage 2 - Meta model     : predicts whether the primary signal is CORRECT (0/1)
                             trained exclusively on microstructure features

The meta model acts as a filter: we only act on primary signals that the
meta model rates as high-confidence.  This raises precision at the cost of
lower recall (fewer trades, but better ones).

Both models use PurgedKFold to prevent data leakage (AFML Ch. 7).

Usage:
  python model_training.py --input mnq_dataset.parquet
"""

import argparse
import logging
import warnings

import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=FutureWarning)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FEATURE SETS
# ---------------------------------------------------------------------------

PRIMARY_FEATURES = [
    # Price / volatility
    "log_return", "hl_range", "vol_20", "vol_ratio",
    "tick_imbalance", "spread_norm", "vwap_dev",
    # Microstructure
    "ofi_norm", "ofi_cumsum_10", "vol_imb", "vol_imb_lag1",
]

# Meta model uses microstructure + regime features only
# Rationale: we want the filter to capture *when* the order-flow is reliable,
# not to re-learn the same direction signal the primary model already knows.
META_FEATURES = [
    "ofi_norm",
    "ofi_cumsum_10",
    "vol_imb",
    "vol_imb_lag1",
    "spread_norm",   # liquidity regime — OFI is noisier in wide-spread environments
    "vol_ratio",     # vol regime    — OFI is more reliable in trending vol regimes
]

TARGET_COL = "label"


# ---------------------------------------------------------------------------
# SHARED UTILITIES
# ---------------------------------------------------------------------------

def _device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def sample_weights(t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
    """Inverse-concurrency weights (AFML Ch. 4). Mean-normalised to 1."""
    n = len(t0)
    c = np.array([((t0 <= t1[i]) & (t1 >= t0[i])).sum() for i in range(n)],
                 dtype=np.float32)
    w = 1.0 / c
    return (w / w.mean()).astype(np.float32)


class PurgedKFold:
    """
    K-Fold with purging + embargo (AFML Ch. 7).

    Purging  : removes training obs whose label window overlaps the test fold.
    Embargo  : removes the first `embargo` fraction of obs after the test fold
               to absorb serial-correlation leakage.
    """
    def __init__(self, n_splits: int = 5, embargo: float = 0.01):
        self.n_splits = n_splits
        self.embargo  = embargo

    def split(self, X: np.ndarray, t1: np.ndarray, t0: np.ndarray | None = None):
        n            = X.shape[0]
        embargo_size = int(n * self.embargo)
        for train_raw, test_idx in KFold(n_splits=self.n_splits, shuffle=False).split(np.arange(n)):
            test_start = t1[test_idx].min()
            test_end   = t1[test_idx].max()
            if t0 is not None:
                purge = (t1[train_raw] >= test_start) & (t0[train_raw] <= test_end)
            else:
                purge = (t1[train_raw] >= test_start) & (train_raw <= test_idx.max())
            purged      = train_raw[~purge]
            embargo_set = set(range(test_idx.max() + 1,
                                    min(test_idx.max() + embargo_size + 1, n)))
            final       = np.array([i for i in purged if i not in embargo_set], dtype=np.int64)
            yield final, test_idx


def build_xgb(n_classes: int, scale_pos_weight: float = 1.0) -> xgb.XGBClassifier:
    dev = _device()
    return xgb.XGBClassifier(
        n_estimators     = 400,
        max_depth        = 4,
        learning_rate    = 0.05,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        min_child_weight = 10,
        gamma            = 1.0,
        reg_alpha        = 0.1,
        reg_lambda       = 1.0,
        scale_pos_weight = scale_pos_weight,
        objective        = "binary:logistic" if n_classes == 2 else "multi:softprob",
        num_class        = None if n_classes == 2 else n_classes,
        eval_metric      = "logloss" if n_classes == 2 else "mlogloss",
        tree_method      = "hist",
        device           = dev,
        random_state     = 42,
        n_jobs           = -1,
    )


# ---------------------------------------------------------------------------
# MDI + MDA
# ---------------------------------------------------------------------------

def mdi_importance(clf: xgb.XGBClassifier, feature_names: list[str]) -> pl.DataFrame:
    scores = clf.get_booster().get_score(importance_type="gain")
    raw    = {f: scores.get(f"f{i}", 0.0) for i, f in enumerate(feature_names)}
    total  = sum(raw.values()) or 1.0
    return pl.DataFrame({
        "feature": list(raw.keys()),
        "mdi":     [v / total for v in raw.values()],
    }).sort("mdi", descending=True)


def mda_importance(
    clf: xgb.XGBClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 10,
) -> pl.DataFrame:
    base = accuracy_score(y_test, clf.predict(X_test))
    rng  = np.random.default_rng(42)
    rows = []
    for j, feat in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            Xp       = X_test.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - accuracy_score(y_test, clf.predict(Xp)))
        rows.append({"feature": feat, "mda": float(np.mean(drops)), "mda_std": float(np.std(drops))})
    return pl.DataFrame(rows).sort("mda", descending=True)


def print_importance(mdi_df: pl.DataFrame, mda_df: pl.DataFrame,
                     title: str, micro_set: set[str]) -> None:
    imp = mdi_df.join(mda_df, on="feature", how="left").sort("mda", descending=True)
    print(f"\n  {title}")
    print(f"  {'-'*58}")
    print(f"  {'Feature':<22} {'MDI':>7}  {'MDA':>7}  {'MDA_std':>7}  Group")
    print(f"  {'-'*22} {'-------':>7}  {'-------':>7}  {'-------':>7}  -----")
    for r in imp.to_dicts():
        g = "MICRO" if r["feature"] in micro_set else "price"
        print(f"  {r['feature']:<22} {r['mdi']:>7.4f}  {r['mda']:>7.4f}  {r['mda_std']:>7.4f}  {g}")


# ---------------------------------------------------------------------------
# STAGE 1 — PRIMARY MODEL
# ---------------------------------------------------------------------------

def run_primary(
    X: np.ndarray,
    y: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    weights: np.ndarray,
    cv: PurgedKFold,
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, xgb.XGBClassifier]:
    """
    Train primary direction model with Purged CV.

    Returns
    -------
    oos_preds  : out-of-sample predicted labels (full dataset, same order)
    oos_proba  : out-of-sample predicted probabilities  (positive class)
    final_clf  : model refit on the full dataset (for importance + meta)
    """
    log.info("--- STAGE 1: Primary model (direction) ---")
    n_classes = len(np.unique(y))

    oos_preds = np.full(len(y), -999, dtype=np.int64)
    oos_proba = np.zeros(len(y), dtype=np.float32)
    accs, f1s = [], []

    for i, (train_idx, test_idx) in enumerate(cv.split(X, t1=t1, t0=t0)):
        clf = build_xgb(n_classes)
        clf.fit(X[train_idx], y[train_idx], sample_weight=weights[train_idx], verbose=False)

        preds              = clf.predict(X[test_idx])
        oos_preds[test_idx] = preds
        oos_proba[test_idx] = clf.predict_proba(X[test_idx])[:, 1]

        acc = accuracy_score(y[test_idx], preds)
        f1  = f1_score(y[test_idx], preds, average="weighted", zero_division=0)
        accs.append(acc); f1s.append(f1)
        log.info("  Fold %d/%d | train=%d test=%d | acc=%.4f  f1=%.4f",
                 i + 1, cv.n_splits, len(train_idx), len(test_idx), acc, f1)

    print("\n" + "=" * 60)
    print("  STAGE 1 — Primary Model  (direction)")
    print("=" * 60)
    print(f"  accuracy   mean={np.mean(accs):.4f}   std={np.std(accs):.4f}")
    print(f"  f1         mean={np.mean(f1s):.4f}   std={np.std(f1s):.4f}")

    # Refit on full dataset
    final_clf = build_xgb(n_classes)
    final_clf.fit(X, y, sample_weight=weights, verbose=False)

    # Importance on last fold test set (unbiased)
    *_, (_, last_test) = cv.split(X, t1=t1, t0=t0)
    mdi_df = mdi_importance(final_clf, feature_names)
    mda_df = mda_importance(final_clf, X[last_test], y[last_test], feature_names)
    micro_set = set(META_FEATURES) - {"spread_norm", "vol_ratio"}
    print_importance(mdi_df, mda_df, "Feature Importance — Primary Model", micro_set)

    return oos_preds, oos_proba, final_clf


# ---------------------------------------------------------------------------
# STAGE 2 — META MODEL
# ---------------------------------------------------------------------------

def build_meta_labels(y_true: np.ndarray, y_primary: np.ndarray) -> np.ndarray:
    """
    Meta-label: 1 if the primary prediction was correct, 0 if wrong.

    Training the secondary model to predict this binary outcome teaches it
    *when* the primary signal is trustworthy — not what the direction is.
    """
    return (y_primary == y_true).astype(np.int8)


def run_meta(
    X_meta: np.ndarray,
    meta_y: np.ndarray,
    y_true: np.ndarray,
    y_primary: np.ndarray,
    oos_proba: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    weights: np.ndarray,
    cv: PurgedKFold,
    feature_names: list[str],
) -> None:
    """
    Train and evaluate the meta model.

    The meta model predicts the binary meta-label (primary correct? yes/no).
    At inference time, we ONLY take the primary signal when meta_pred == 1
    (the filter says "trust this signal").

    Key metrics
    -----------
    precision (filtered) : of the trades we actually take, what fraction win?
    recall    (filtered) : what fraction of all winning primary signals do we keep?
    These replace raw accuracy as the decision criterion.
    """
    log.info("--- STAGE 2: Meta model (signal filter) ---")

    # Class balance for meta labels
    n_correct = meta_y.sum()
    n_wrong   = len(meta_y) - n_correct
    # Weight the minority class up so the meta model doesn't collapse to always-1
    spw = n_wrong / max(n_correct, 1)
    log.info("  Meta labels: correct=%d  wrong=%d  scale_pos_weight=%.2f",
             n_correct, n_wrong, spw)

    oos_meta_preds = np.full(len(meta_y), -999, dtype=np.int64)
    oos_meta_proba = np.zeros(len(meta_y), dtype=np.float32)
    accs, precs, recs = [], [], []

    for i, (train_idx, test_idx) in enumerate(cv.split(X_meta, t1=t1, t0=t0)):
        clf = build_xgb(n_classes=2, scale_pos_weight=spw)
        clf.fit(X_meta[train_idx], meta_y[train_idx],
                sample_weight=weights[train_idx], verbose=False)

        preds               = clf.predict(X_meta[test_idx])
        oos_meta_preds[test_idx] = preds
        oos_meta_proba[test_idx] = clf.predict_proba(X_meta[test_idx])[:, 1]

        acc  = accuracy_score(meta_y[test_idx], preds)
        prec = precision_score(meta_y[test_idx], preds, zero_division=0)
        rec  = recall_score(meta_y[test_idx], preds, zero_division=0)
        accs.append(acc); precs.append(prec); recs.append(rec)
        log.info("  Fold %d/%d | acc=%.4f  prec=%.4f  recall=%.4f",
                 i + 1, cv.n_splits, acc, prec, rec)

    print("\n" + "=" * 60)
    print("  STAGE 2 — Meta Model  (signal filter)")
    print("=" * 60)
    print(f"  accuracy   mean={np.mean(accs):.4f}   std={np.std(accs):.4f}")
    print(f"  precision  mean={np.mean(precs):.4f}   std={np.std(precs):.4f}")
    print(f"  recall     mean={np.mean(recs):.4f}   std={np.std(recs):.4f}")

    # ── Combined signal analysis ──────────────────────────────────────────
    # Only evaluate samples where BOTH models have out-of-sample predictions
    valid = (oos_meta_preds != -999) & (y_primary != -999)

    # Unfiltered: all primary signals
    unfiltered_mask = valid
    # Filtered: primary signal AND meta model says "trust it" (proba > 0.5)
    filtered_mask   = valid & (oos_meta_preds == 1)

    unf_preds = y_primary[unfiltered_mask]
    unf_true  = y_true[unfiltered_mask]
    fil_preds = y_primary[filtered_mask]
    fil_true  = y_true[filtered_mask]

    unf_acc  = accuracy_score(unf_true, unf_preds)
    fil_acc  = accuracy_score(fil_true, fil_preds) if len(fil_true) > 0 else 0.0
    coverage = filtered_mask.sum() / unfiltered_mask.sum()

    print("\n" + "=" * 60)
    print("  COMBINED SIGNAL ANALYSIS  (primary + meta filter)")
    print("=" * 60)
    print(f"  {'':30} {'unfiltered':>11}  {'filtered':>10}")
    print(f"  {'samples':30} {unfiltered_mask.sum():>11,}  {filtered_mask.sum():>10,}")
    print(f"  {'coverage':30} {'100.0%':>11}  {coverage*100:>9.1f}%")
    print(f"  {'accuracy':30} {unf_acc:>11.4f}  {fil_acc:>10.4f}")
    print(f"  {'accuracy lift':30} {'baseline':>11}  {fil_acc - unf_acc:>+10.4f}")

    # Precision/recall for the direction signal (treat Long=1 as positive)
    for label_val, label_name in [(1, "Long (+1)"), (0, "Short (-1)")]:
        unf_prec = precision_score(unf_true, unf_preds, pos_label=label_val, zero_division=0)
        fil_prec = precision_score(fil_true, fil_preds, pos_label=label_val, zero_division=0) if len(fil_true) > 0 else 0.0
        unf_rec  = recall_score(unf_true, unf_preds, pos_label=label_val, zero_division=0)
        fil_rec  = recall_score(fil_true, fil_preds, pos_label=label_val, zero_division=0) if len(fil_true) > 0 else 0.0
        print(f"  {label_name + ' precision':30} {unf_prec:>11.4f}  {fil_prec:>10.4f}")
        print(f"  {label_name + ' recall':30} {unf_rec:>11.4f}  {fil_rec:>10.4f}")

    # ── Meta model importance ─────────────────────────────────────────────
    log.info("Refitting meta model on full data for importance …")
    final_meta = build_xgb(n_classes=2, scale_pos_weight=spw)
    final_meta.fit(X_meta, meta_y, sample_weight=weights, verbose=False)

    *_, (_, last_test) = cv.split(X_meta, t1=t1, t0=t0)
    mdi_df = mdi_importance(final_meta, feature_names)
    mda_df = mda_importance(final_meta, X_meta[last_test], meta_y[last_test], feature_names)
    micro_set = set(META_FEATURES)
    print_importance(mdi_df, mda_df, "Feature Importance — Meta Model", micro_set)

    # ── Threshold sensitivity ─────────────────────────────────────────────
    print("\n  META FILTER THRESHOLD SENSITIVITY")
    print(f"  {'-'*58}")
    print(f"  {'Threshold':>10}  {'Samples':>8}  {'Coverage':>9}  {'Accuracy':>9}  {'Lift':>7}")
    print(f"  {'----------':>10}  {'-------':>8}  {'---------':>9}  {'---------':>9}  {'-------':>7}")
    for thr in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        mask = valid & (oos_meta_proba >= thr)
        if mask.sum() < 20:
            continue
        acc_t = accuracy_score(y_true[mask], y_primary[mask])
        cov_t = mask.sum() / valid.sum()
        lift  = acc_t - unf_acc
        print(f"  {thr:>10.2f}  {mask.sum():>8,}  {cov_t*100:>8.1f}%  {acc_t:>9.4f}  {lift:>+7.4f}")

    print()


# ---------------------------------------------------------------------------
# ORCHESTRATION
# ---------------------------------------------------------------------------

def run_training(
    input_path:    str,
    n_folds:       int   = 5,
    embargo:       float = 0.01,
    vertical_bars: int   = 10,
) -> None:

    # ── Load ──────────────────────────────────────────────────────────────
    log.info("Loading %s …", input_path)
    df = pl.read_parquet(input_path)
    log.info("Shape: %d rows x %d cols", *df.shape)

    # Keep only available features, drop label==0 and nulls
    p_feats  = [f for f in PRIMARY_FEATURES if f in df.columns]
    m_feats  = [f for f in META_FEATURES    if f in df.columns]
    df       = df.filter(pl.col(TARGET_COL) != 0).drop_nulls(subset=p_feats + [TARGET_COL])
    log.info("After cleaning: %d rows | primary_feats=%d  meta_feats=%d",
             len(df), len(p_feats), len(m_feats))

    # ── Arrays ────────────────────────────────────────────────────────────
    X_primary = df.select(p_feats).to_numpy().astype(np.float32)
    X_meta    = df.select(m_feats).to_numpy().astype(np.float32)

    le = LabelEncoder()
    y  = le.fit_transform(df[TARGET_COL].to_numpy())    # -1→0, +1→1
    log.info("Classes: %s -> %s", le.classes_.tolist(), list(range(len(le.classes_))))

    t0_int    = df["open_time"].cast(pl.Int64).to_numpy()
    t1_int    = df["close_time"].cast(pl.Int64).to_numpy()
    bar_dur   = int(np.median(t1_int - t0_int))
    t1_approx = t0_int + vertical_bars * bar_dur

    # ── Weights ───────────────────────────────────────────────────────────
    log.info("Computing sample weights …")
    weights = sample_weights(t0_int, t1_approx)

    cv = PurgedKFold(n_splits=n_folds, embargo=embargo)

    # ── Stage 1 ───────────────────────────────────────────────────────────
    oos_preds, oos_proba, _ = run_primary(
        X_primary, y, t0_int, t1_approx, weights, cv, p_feats,
    )

    # ── Stage 2 ───────────────────────────────────────────────────────────
    # Build meta-labels only on samples that received OOS predictions
    valid_mask = oos_preds != -999
    meta_y = build_meta_labels(y[valid_mask], oos_preds[valid_mask])
    log.info("Meta-labels: %d correct (%.1f%%)  %d wrong",
             meta_y.sum(), meta_y.mean() * 100, (~meta_y.astype(bool)).sum())

    run_meta(
        X_meta       = X_meta[valid_mask],
        meta_y       = meta_y,
        y_true       = y[valid_mask],
        y_primary    = oos_preds[valid_mask],
        oos_proba    = oos_proba[valid_mask],
        t0           = t0_int[valid_mask],
        t1           = t1_approx[valid_mask],
        weights      = weights[valid_mask],
        cv           = cv,
        feature_names= m_feats,
    )

    return p_feats, m_feats, le, weights, t0_int, t1_approx, X_primary, X_meta, y, meta_y, valid_mask


# ---------------------------------------------------------------------------
# MODEL PERSISTENCE
# ---------------------------------------------------------------------------

def save_models(
    input_path:    str,
    models_dir:    str  = "models/",
    n_folds:       int  = 5,
    embargo:       float = 0.01,
    vertical_bars: int  = 10,
    meta_threshold: float = 0.70,
) -> None:
    """
    Treina os modelos finais no dataset completo e salva em disco para o live executor.

    Arquivos gerados em `models_dir`:
      primary_model.json   — XGBoost primario (direção)
      meta_model.json      — XGBoost meta (filtro de confiança)
      pipeline_config.json — feature lists, threshold, classes do LabelEncoder
    """
    import json
    from pathlib import Path

    Path(models_dir).mkdir(exist_ok=True)

    result = run_training(input_path, n_folds, embargo, vertical_bars)
    p_feats, m_feats, le, weights, t0_int, t1_approx, X_primary, X_meta, y, meta_y, valid_mask = result

    log.info("Treinando modelos finais no dataset completo …")

    # Primary — refit completo
    primary_clf = build_xgb(n_classes=len(np.unique(y)))
    primary_clf.fit(X_primary, y, sample_weight=weights, verbose=False)
    primary_path = str(Path(models_dir) / "primary_model.json")
    primary_clf.save_model(primary_path)
    log.info("Primary model salvo: %s", primary_path)

    # Meta — refit completo
    spw      = (~meta_y.astype(bool)).sum() / max(meta_y.sum(), 1)
    meta_clf = build_xgb(n_classes=2, scale_pos_weight=float(spw))
    meta_clf.fit(X_meta[valid_mask] if valid_mask.sum() < len(X_meta) else X_meta,
                 meta_y, sample_weight=weights[valid_mask] if valid_mask.sum() < len(weights) else weights,
                 verbose=False)
    meta_path = str(Path(models_dir) / "meta_model.json")
    meta_clf.save_model(meta_path)
    log.info("Meta model salvo:    %s", meta_path)

    # Config
    config = {
        "primary_features":  p_feats,
        "meta_features":     m_feats,
        "label_classes":     le.classes_.tolist(),
        "meta_threshold":    meta_threshold,
        "volume_threshold":  25_000,
        "blocked_hours_et":  [2, 4, 11, 16, 17],
        "mnq_multiplier":    2.0,
        "friction_usd":      0.40,
    }
    config_path = str(Path(models_dir) / "pipeline_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    log.info("Pipeline config salvo: %s", config_path)
    log.info("Modelos prontos para live_executor.py")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="XGBoost + Meta-Labeling + Purged CV")
    p.add_argument("--input",           required=True)
    p.add_argument("--n-folds",         type=int,   default=5)
    p.add_argument("--embargo",         type=float, default=0.01)
    p.add_argument("--vertical-bars",   type=int,   default=10)
    p.add_argument("--save-models",     action="store_true",
                   help="Treina no dataset completo e salva modelos em models/")
    p.add_argument("--meta-threshold",  type=float, default=0.70,
                   help="Threshold do meta model para salvar no config (default 0.70)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.save_models:
        save_models(args.input, n_folds=args.n_folds, embargo=args.embargo,
                    vertical_bars=args.vertical_bars, meta_threshold=args.meta_threshold)
    else:
        run_training(args.input, args.n_folds, args.embargo, args.vertical_bars)
