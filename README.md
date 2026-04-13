<div align="center">

# trading-ml-lab

**Production-grade XGBoost trading system for MNQ Micro Nasdaq futures**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.x-FF6600?style=flat-square)](https://xgboost.readthedocs.io)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docker.com)
[![Paper Trading](https://img.shields.io/badge/Mode-Paper%20Trading-yellow?style=flat-square)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

*Walk-forward validated · Meta-labeling (López de Prado) · Volume bar microstructure*

</div>

---

## Live Demo

The ML signals power **[luthi.xyz](https://luthi.xyz)** — a live trading dashboard where ML trades appear in real-time with a `ML` badge, alongside win rate, profit factor, and equity curve.

---

## Out-of-Sample Results

Walk-forward validation on 2025-01 → 2026-03 (MNQM6, volume bars, 25k threshold):

| Metric | Value |
|---|---|
| Win Rate | **52.7%** |
| Profit Factor | **1.678** |
| Sharpe Ratio | **7.28** |
| Filter Rate | ~68% (meta-label rejects low-confidence signals) |
| Signal Threshold | meta_conf ≥ 0.45 |
| Good Hours (ET) | 0h–3h, 5h–8h |
| Symbol | MNQM6 (Micro Nasdaq) |
| Bar Type | Volume bars (25,000 contracts) |

### Equity Curve — Unfiltered vs Filtered

| All Signals | Meta-Label Filtered |
|---|---|
| ![Backtest Results](models/backtest_results.png) | ![Filtered Results](models/backtest_filtered.png) |

> Images generated locally — run `python model_training.py --plot` to reproduce.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    trading-ml-lab (local PC)                │
│                                                             │
│  raw_data/          data_pipeline.py      model_training.py │
│  *.dbn (Databento) ──► Volume Bars ──────► XGBoost v3      │
│                         features            primary + meta  │
└──────────────────────────────┬──────────────────────────────┘
                               │  scp models/ → VPS
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                      VPS (luthi.xyz)                        │
│                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌───────────────┐  │
│  │ luthi-platform│◄──│  ml-bridge   │───►│  Tradovate    │  │
│  │   :8080      │    │    :8090     │    │  WebSocket    │  │
│  │  Dashboard   │    │  XGBoost     │    │  MNQM6 quotes │  │
│  │  luthi.xyz   │    │  inference   │    └───────────────┘  │
│  └──────────────┘    └──────┬───────┘                       │
│          │                  │                               │
│          └──────────────────┘                               │
│                  luthi.db (SQLite WAL)                      │
│              ml_signals + trades tables                     │
└─────────────────────────────────────────────────────────────┘
```

**Signal flow:**
1. Tradovate WebSocket → real-time MNQM6 quotes
2. `VolumeBarBuilder` accumulates ticks → closes bar at 25,000 contracts
3. `FeatureEngine` computes 11 microstructure features
4. **Primary XGBoost** → direction (long/short) + confidence
5. **Meta XGBoost** → reliability filter (López de Prado Ch.7)
6. `HourFilter` → only good hours ET `[0,1,2,3,5,6,7,8]`
7. `CrisisFilter` → blocks if vol_20 > 1.5× historical median
8. Order execution via Tradovate REST + signal persisted to `luthi.db`

---

## Methodology — López de Prado

This project implements four chapters from *Advances in Financial Machine Learning* (Wiley, 2018):

| Chapter | Concept | Implementation |
|---|---|---|
| **Ch. 2** | Financial Data Structures | Volume bars (equal-volume sampling) |
| **Ch. 3** | Labeling | Triple-barrier method with dynamic SL/TP |
| **Ch. 6** | Ensemble Methods | XGBoost with bagging + feature importance |
| **Ch. 7** | Cross-Validation in Finance | Purged walk-forward, embargo periods |

> Meta-labeling (Ch. 3): a secondary model learns *when* the primary model is reliable, dramatically improving precision at the cost of reduced recall — reflected in the 68% filter rate.

---

## Project Structure

```
trading-ml-lab/
├── data_pipeline.py        # Databento raw data → volume bars → features
├── model_training.py       # XGBoost training, walk-forward CV, plots
├── live_executor.py        # Standalone live executor (alternative to ml-bridge)
├── replay_buffer.py        # Signal replay & backtesting engine
├── healthcheck.sh          # VPS model health check script
├── models/
│   ├── primary_model.json  # Primary XGBoost (direction)
│   ├── meta_model.json     # Meta XGBoost (reliability filter)
│   └── pipeline_config.json # Feature list, thresholds, validated params
├── raw_data/               # Databento .dbn files (gitignored)
├── logs/                   # Executor & replay logs (gitignored)
└── venv/                   # Python virtualenv (gitignored)
```

---

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/trading-ml-lab
cd trading-ml-lab
python -m venv venv && source venv/bin/activate
pip install xgboost numpy pandas scikit-learn matplotlib databento

# 1. Run the data pipeline (requires Databento API key)
python data_pipeline.py --symbol MNQM6 --start 2025-01-01 --end 2026-03-31

# 2. Train models with walk-forward validation
python model_training.py --symbol MNQM6 --vol-threshold 25000

# 3. Inspect pipeline config
cat models/pipeline_config.json

# 4. Replay signals on historical data
python replay_buffer.py --model-dir models/ --plot
```

### Deploy models to VPS

```bash
# After training, push new models to production
scp models/primary_model.json models/meta_model.json models/pipeline_config.json \
    root@luthi.xyz:/home/daniel/trading-ml-lab/models/

# Restart ml-bridge to load new models (zero-downtime via on-failure restart)
ssh root@luthi.xyz "docker restart ml-bridge"
```

---

## luthi.xyz Integration

The `ml-bridge` container on the VPS reads models from `/home/daniel/trading-ml-lab/models/` via a read-only Docker volume mount:

```yaml
# docker-compose.yml (VPS)
volumes:
  - /home/daniel/trading-ml-lab/models:/ml/models:ro
```

The bridge exposes an internal HTTP API at `:8090`:

```bash
curl http://localhost:8090/health
# {"status": "ok", "model_loaded": true, "min_confidence": 0.45, ...}

curl http://localhost:8090/metrics
# {"total_signals": ..., "win_rate": ..., "filter_rate": ...}
```

ML trades appear in the luthi.xyz dashboard with a `ML` badge, including confidence scores, direction, and P&L.

---

## Academic References

- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*.
- Cao, C., Chen, Y., & Griffin, J. M. (2005). Informational Content of Option Volume Prior to Takeovers. *Journal of Business*.
- Easley, D., López de Prado, M., & O'Hara, M. (2012). The Volume Clock. *Journal of Portfolio Management*.

---

## Risk Disclaimer

> **This project is for educational and research purposes only.**
> Past performance is not indicative of future results. Trading futures involves substantial risk of loss and is not appropriate for all investors. The walk-forward results shown are simulated and do not account for slippage, execution latency, or market impact beyond the friction parameter used during training. Never trade with capital you cannot afford to lose.

---

<div align="center">

**[luthi.xyz](https://luthi.xyz)** · Built with López de Prado methodology · MIT License

</div>
