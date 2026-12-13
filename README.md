# TalPred AI

**A research-grade, fully automated cross-sectional equity alpha system: from raw market data to validated signal to live paper portfolios, on $0/month infrastructure.**

TalPred predicts which S&P 500 stocks will **outperform or underperform SPY over the next 5 trading days**, then trades those predictions through five simulated portfolio strategies with realistic costs. Every day, end to end, with no human in the loop.

> Research project. Predictions are informational only and do not constitute financial advice.

---

## At a Glance

| | Result | Evidence |
|---|---|---|
| 🎯 **Out-of-sample signal** | **IC 0.092**, AUC 0.550 on **7,516 never-seen rows** | Production model v1.0.709 OOS holdout ([details](#production-model-v10709)) |
| 🔁 **Reproducible, not lucky** | Validation IC **0.0545 ± 0.0030** across 5 random seeds | Seed-robustness study |
| 📈 **Alpha builds with horizon** | IC rises from **0.021 (1d)** to **0.041 (5d)** to **0.126 (20d)** | Alpha-decay study ([chart](#1-the-signal-is-real-and-it-grows-with-horizon)) |
| 🌪️ **Stronger in stress** | IC climbs from **0.024 to 0.069** going from low-VIX to high-VIX terciles (~145 days each) | Regime study ([chart](#2-the-signal-gets-stronger-when-markets-get-stressed)) |
| 🧭 **Broad, not one lucky sector** | Positive long/short Sharpe in **11 of 11 sectors** | Promotion-readiness study |
| ⚖️ **Ranks, not just classifies** | Realized return rises monotonically with predicted probability (−0.12% → +0.14% → +0.34%) | Probability-bin study |
| 🛡️ **Gates that bite** | Holm-Bonferroni gates **rejected our own best model**; the time-stability gate rejected another | [Promotion record](#promotion-gate-result) |
| ⚙️ **Production reliability** | **29 of 29** scheduled CI runs green from 2026-03-24 to 2026-04-24 (daily EOD, weekly fundamentals, monthly archive) | GitHub Actions history |
| 🏭 **Scale** | **505 symbols/day**, 11-step pipeline in ~10–15 min, ~250k-row training set, PIT fundamentals for 504 filers | Pipeline logs |
| 💸 **Cost** | **$0/month**: Supabase, Upstash, DagsHub, GitHub Actions free tiers | |

**What we have *not* proven yet:** live out-of-sample performance. Live tracking began 2026-03-26 and is far too short to judge ([Live Tracking](#live-tracking)). We report what failed alongside what worked ([Negative Results](#negative-results--what-did-not-work)).

---

## Key Research Findings

Unless marked otherwise, the studies below ran in March 2026 on **2024-03 → 2026-03** data (505 symbols, market-relative target), using the research-phase `all_features` profile. Artifacts are in [`artifacts/research/`](artifacts/research/).

### 1. The signal is real, and it grows with horizon

![Alpha decay across horizons](artifacts/research/alpha_decay_summary.png)

| Horizon | AUC | IC mean | IC IR | NW Sharpe (net) |
|---|---|---|---|---|
| 1d | 0.515 | 0.021 | 2.88 | **−1.22** |
| 3d | 0.521 | 0.038 | 3.09 | 2.38 |
| **5d** | 0.526 | 0.041 | 2.66 | 1.75 |
| 10d | 0.538 | 0.078 | 3.43 | 2.74 |
| 20d | 0.562 | 0.126 | 4.24 | 4.80 |

**Takeaways:**
- The signal does **not** decay; it accumulates. That is the signature of a slow-moving, fundamental-style cross-sectional effect rather than microstructure noise.
- At 1 day, costs overwhelm the edge, which is why the system trades a 5-day horizon.
- 10d and 20d look better still, but have far fewer independent periods (44 and 22 rank days), so they are follow-up candidates, not conclusions.

### 2. The signal gets stronger when markets get stressed

![IC vs VIX vs dispersion](artifacts/research/h5_ic_vix_dispersion.png)

| VIX tercile | IC mean | Days |
|---|---|---|
| Low | 0.024 | 145 |
| Mid | 0.037 | 148 |
| **High** | **0.069** | 144 |

| Regime | IC mean | Days |
|---|---|---|
| Bull, low vol | 0.032 | 342 |
| Bull, high vol | 0.073 | 71 |
| Sideways | 0.074 | 14 |
| Bear, high vol | 0.171 | 10 (small sample) |

IC rises steadily with volatility. As cross-sectional dispersion widens, winners and losers separate more, and a ranking model earns more. This is the opposite of most momentum strategies, which crash in stress, and it is the reason the strategy layer *keeps* exposure in calm regimes and scales it by VIX rather than switching off.

### 3. Where the alpha actually lives (ablation)

| Configuration | IC | NW Sharpe (net) | Δ vs baseline |
|---|---|---|---|
| Baseline (all features) | 0.043 | 2.15 | — |
| **Drop liquidity + size** | **0.007** | **0.54** | **Signal collapses** |
| Drop size only | 0.015 | 0.44 | −1.70 Sharpe |
| Liquidity features only | 0.047 | 2.37 | +0.22 Sharpe |
| Drop news / NLP | 0.044 | 2.47 | none lost |
| Drop macro / regime | 0.046 | 2.27 | none lost |
| Drop sector / benchmark | 0.041 | 2.74 | none lost |

**Takeaways:**
- The alpha is **conditioned on size and liquidity**: momentum and reversal effects behave differently across the cap and turnover spectrum, and the model learns that interaction.
- News sentiment and macro features add **nothing** cross-sectionally, so they were removed from production. The evidence-based feature set is smaller and better.

### 4. It ranks, and it is broad

- **Probability bins:** mean realized 5d market-relative return is −0.12% for p∈(0.4, 0.5], +0.14% for (0.5, 0.6], +0.34% for (0.6, 0.7]. Confidence carries information.
- **Sectors:** positive L/S Sharpe in **all 11 sectors**, strongest in Healthcare (4.5), Consumer Defensive (4.5) and Industrials (3.7). This is not a one-sector tech trade.
- **Costs:** in the expansion study, net L/S spread stayed positive (115 bps → 93 bps per rebalance) when transaction costs **tripled** from 10 to 30 bps.

### 5. Validation discipline

Every number above comes from a pipeline built to catch its own mistakes:

- **Chronological 70 / 15 / 15 split:** train + walk-forward, an isolated calibration window, and an OOS holdout that is never used for any decision.
- **Non-overlapping samples** (stride = horizon), so effective sample counts are honest.
- **Newey-West Sharpe** (lag 4) for overlapping-return autocorrelation.
- **Deflated Sharpe Ratio** (Bailey & López de Prado 2014), `n_trials = 40` (8 profiles × 5 seeds).
- **Holm-Bonferroni** multiple-testing correction on promotion gates (accuracy, AUC, IC, monotonicity, Sharpe, drawdown).
- **5-seed robustness** on every candidate.
- **Point-in-time fundamentals** from SEC EDGAR filing dates (no look-ahead on restatements).
- **Train/serve parity checks:** inference fails loudly on feature-schema mismatch.
- **FF5 + Momentum attribution** to separate alpha from factor beta.

---

## Negative Results & What Did Not Work

Reporting these is part of the research.

| Finding | Detail |
|---|---|
| **2024 was a losing year** | Yearly L/S Sharpe: 2024 **−1.13**, 2025 **+4.28**, 2026 YTD **+6.48**. The time-stability gate failed and the research candidate was **not promoted**. |
| **Drawdowns are real** | Research L/S max drawdown −27% to −33% (net, gross long/short). Rolling 63-day Sharpe was positive on 72% of days; the longest negative stretch lasted 60 days. |
| **The headline Sharpe was overstated, and we caught it** | An early stride-5 run reported Sharpe 2.12 / IC 0.038 / max DD −7.5%. Review found Newey-West wasn't applied in the retrain path, the simulator wasn't modelling multi-day holds, and `vol_price_divergence` differed between train and serve. All three were fixed; that number is retired. |
| **1-day horizon is untradeable** | IC 0.021 with NW Sharpe −1.22 after costs. |
| **News sentiment didn't help** | No cross-sectional lift; ingestion is disabled by default. |
| **Calibration didn't help** | Isotonic calibration left Brier unchanged (0.2508 → 0.2508); production serves uncalibrated probabilities. |
| **Production model failed its own gate** | v1.0.709 was promoted by manual override (see below). |

---

## Production Model: v1.0.709

| | |
|---|---|
| Algorithm | XGBoost classifier |
| Target | 5-day return of stock − SPY > 0 (`outperform` / `underperform`) |
| Features | `cross_sectional_alpha`, 39 features (ranks, cross-sectional z-scores, sector-neutral variants, idiosyncratic and vol-adjusted momentum, 52-week-high proximity, size/liquidity, regime dummies) |
| Training window | 2024-03-15 → 2025-08-08 (limited by `features_snapshot` history), stride 5 |
| Promoted | 2026-03-18/19, manual override |

```bash
python -m scripts.retrain_market_relative --years 7 --seeds 5 \
  --feature-profile cross_sectional_alpha --target-horizon-days 5 \
  --include-fundamentals --allow-promote
```

### Seed robustness

| Seed | Accuracy | AUC | Val IC |
|---|---|---|---|
| 42 | 0.5164 | 0.5341 | 0.0579 |
| 43 | 0.5196 | 0.5315 | 0.0551 |
| 44 | 0.5144 | 0.5295 | 0.0526 |
| 45 | 0.5146 | 0.5284 | 0.0497 |
| 46 | 0.5194 | 0.5309 | 0.0570 |
| **Mean ± std** | **0.5169 ± 0.0022** | **0.5309 ± 0.0019** | **0.0545 ± 0.0030** |

### OOS holdout (last 15%, never touched)

| Accuracy | AUC | **IC** | Rows |
|---|---|---|---|
| 0.5309 | 0.5505 | **0.0920** | 7,516 |

OOS IC is ~1.7× validation IC and AUC is *higher* out of sample than in sample, so there is no sign of overfitting. It is still **one window**, so read it as a strong point estimate, not proof.

### Promotion gate result

The model passed the raw gates (accuracy > 0.52, AUC > 0.51), but **Holm-Bonferroni rejected it** on margin:
- accuracy margin 0.021 < required 0.050
- AUC margin 0.031 < required 0.038

It was promoted by manual override on the strength of the OOS holdout and seed stability. This is recorded here so the decision stays auditable.

### Caveats specific to v1.0.709

- **Walk-forward not run:** only 71 unique dates in the train split (minimum 273).
- **Regime-dummy importance:** the top two gain importances are `regime_sideways` (0.081) and `regime_bull_high_vol` (0.059). Those features take the same value for every stock on a given day, so they act through interactions or the base rate, not ranking. An ablation is pending.
- **No fundamentals used:** `--include-fundamentals` merged them, but the `cross_sectional_alpha` profile doesn't select them (use `alpha_fundamental`).

---

## Live Tracking

The pipeline ran **unattended on every scheduled weekday from 2026-03-24 to 2026-04-24** (29/29 scheduled runs green), and the CI schedule was then paused. Step 9b writes one `simulation_runs` row per strategy per eligible date. v1.0.709's first eligible date was **2026-03-26**, because a 5-day horizon means a newly promoted model needs ~5 trading days before its first outcomes exist.

**First week (2026-03-26 → 2026-04-02), legacy confidence-weighted book, $100k:**

| Sim date | Net P&L | Win rate | SPY | `live_ic_avg` |
|---|---|---|---|---|
| 03-26 | −$279 | 30% | −1.07% | — |
| 03-27 | −$271 | 30% | −1.31% | −0.097 |
| 03-30 | +$297 | 90% | −1.27% | −0.120 |
| 03-31 | +$217 | 80% | +1.78% | −0.152 |
| 04-01 | +$199 | 70% | +0.20% | −0.124 |
| 04-02 | +$427 | 80% | +1.46% | −0.107 |
| **Total** | **+$590 (+0.59%)** | 4 of 6 days positive | | **negative** |

This window is **not statistically meaningful**: 6 days, with VIX around 25–27 and SPY 6–7% off its high. P&L was positive while rolling live IC was negative, which is exactly why the decision metric is **rolling live IC and decile spread over 60+ trading days**, not daily P&L.

**Reproduce or extend from the database:**

```sql
-- Daily live IC (rank correlation of probability_up vs realized 5d excess return)
SELECT target_date, count(*) AS n, corr(pr, rr) AS live_ic
FROM (
  SELECT target_date,
         percent_rank() OVER (PARTITION BY target_date ORDER BY probability_up)  AS pr,
         percent_rank() OVER (PARTITION BY target_date ORDER BY realized_return) AS rr
  FROM predictions
  WHERE model_version = 'v1.0.709' AND realized_return IS NOT NULL
) t
GROUP BY target_date ORDER BY target_date;

-- Strategy scoreboard
SELECT strategy_name, count(*) AS days,
       sum((result_metrics::json->>'net_profit')::float)       AS net_profit,
       avg((result_metrics::json->>'alpha_pct')::float)        AS avg_alpha_pct,
       avg((result_metrics::json->>'forward_win_rate')::float) AS fwd_win_rate
FROM simulation_runs WHERE model_version = 'v1.0.709'
GROUP BY strategy_name ORDER BY net_profit DESC;
```

How to read sim rows: each is a **1-day** sim, so ignore `annualized_return_pct` and `sharpe_ratio`. Use `forward_win_rate` (traded names only, available once outcomes are backfilled) rather than `win_rate`.

---

## System Architecture

```
 yfinance ─┐    FRED ─┐   SEC EDGAR ─┐
           ▼          ▼              ▼
  ┌─────────────── Supabase Postgres (hot store) ───────────────┐
  │ market_bars · macro · fundamental_features · features_snapshot │
  │ predictions · model_registry · simulation_runs · paper_trades  │
  └──────────────────────────────┬────────────────────────────────┘
                                 │
  GitHub Actions (cron) ─► 11-step daily pipeline ─► XGBoost (MLflow / DagsHub)
                                 │
              ┌──────────────────┼──────────────────────┐
              ▼                  ▼                      ▼
       Redis cache (Upstash)   5 strategy simulations   Monitoring (PSI drift,
       → FastAPI               (costs, impact, hedge)   accuracy, regime stress)
              ▼
       React ops dashboard (Netlify + Supabase Edge Function)
```

### Daily pipeline (`python -m scripts.daily_pipeline --step N` runs from step N onward)

| Step | What it does |
|---|---|
| 1 | Trading calendar sync |
| 2 | Market ingestion, 505 symbols, 8 workers + data-quality checks (gaps, unadjusted splits, outliers) |
| 3 | News ingestion (disabled by default; no measured lift) |
| 4 | Macro from FRED: Fed funds, CPI, WTI, trade-weighted USD, VIX |
| 5 | Feature generation + sector returns |
| 6 | Batch prediction + Redis cache (`target_date` = T+5 trading days) |
| 7 | Outcome backfill: realized 5d market-relative returns |
| 8 | Monitoring: freshness, PSI drift, rolling accuracy, alpha quality, capacity, regime stress |
| 9 | Paper-trading monitor → `artifacts/paper_trading/` |
| 10 | **9b:** DB simulations, legacy book + 4 strategies → `simulation_runs` / `paper_trades` |
| 11 | Fundamentals ingest: SEC EDGAR PIT (primary) + yfinance; Mondays only |

### Strategy layer

Five portfolios run daily on the same signal:
- **Legacy confidence-weighted**
- **MomentumLongShort**
- **SectorRotation**
- **MeanReversion** (RSI < 40 / > 60, |reversal| > 1%)
- **MomentumReversal**, which blends momentum and reversal with regime-adaptive weights (reversal weight 10% at VIX ≥ 30, 45% at VIX < 18, smoothly interpolated)

Shared risk and execution modelling:
- **Risk:** EWMA vol targeting (half-life 10d), VIX exposure scaling, drawdown breaker (−5% reduce, −10% halt), ADV filter, position/sector/side limits, 30-factor PCA exposure constraints (auto-disabled if the factor model fails to build)
- **Execution:** Almgren-Chriss market impact, short-borrow costs, partial fills capped at 5% ADV
- **Portfolio:** Vasicek-shrunk beta hedge to SPY, turnover-aware optimization, multi-day holds with costs charged only on turnover

### Scheduled workflows

| Workflow | Cron (UTC) | Notes |
|---|---|---|
| `daily-pipeline.yml` | `30 1 * * 1-5` | 90-min budget; GitHub usually starts it around 04:00 UTC |
| `fundamentals-pipeline.yml` | `0 3 * * 1` | `--step 11` only, 6h budget; manual `force_run` for recovery |
| `news-sentiment.yml` | `45 1 * * 2,4,6` | News sentiment batch |
| `monthly-archive.yml` | `15 3 2 * *` | Postgres → Supabase Storage (Parquet + manifests) |

---

## Research Integrity Log

Bugs and leakage risks found and fixed by internal review, all of which would have inflated results:

| Date | Fix |
|---|---|
| 03-17 | Newey-West lag 4 + stride 5 applied in walk-forward Sharpe (overlapping-return inflation) |
| 03-17 | `vol_price_divergence` train/serve mismatch (momentum_5d vs momentum_20d) |
| 03-17 | Zero-ADV names were slipping through the liquidity filter |
| 03-17 | Simulator rebuilt to model true multi-day holds |
| 03-18 | Missing one-hot regime columns misaligned in calibration / WF / OOS splits |
| 03-18 | Untouched 70/15/15 OOS holdout introduced |
| 03-19 | Simulations tagged to the registry production model, not a stale one |
| 04-06 | 52-week high from `adj_close` with a full 252 bars at train **and** inference (splits no longer distort it) |
| 04-06 | Market-relative labels mapped correctly inside strategies (`outperform` → `up`) |
| 04-06 | Stale PCA factor constraints no longer silently applied after a failed rebuild |
| 04-06 | Training medians stored as JSON instead of pickle |
| 04-09 | MeanReversion thresholds recalibrated (it never traded at 30/70, 2%); funnel logging added |
| 04-09 | `forward_win_rate` restricted to names actually traded |

**Open issue:** the 04-06 leakage guard compares `as_of_time` (wall-clock write time) with `target_session_date`. Snapshots are written the morning after their session, so it flags almost every row and currently **blocks retraining**. It needs to become an availability-time check.

---

## Research Roadmap

1. **Live validation:** 60+ trading days of rolling live IC and decile spread for v1.0.709 before any model or capital decision.
2. **Regime-dummy ablation:** does OOS IC survive without `regime_*`? If yes, ship the simpler model; if not, the edge is base-rate timing.
3. **Walk-forward on the production lineage:** extend `features_snapshot` back to 2019 (covering COVID and 2022) so WF has enough dates.
4. **Fundamentals:** test `alpha_fundamental` (accruals [Sloan 1996], ROE trend, earnings momentum) against `cross_sectional_alpha` under identical splits.
5. **Longer horizons:** IC peaks at 10–20d; evaluate a 10d model with honest non-overlapping counts.
6. **Second alpha source:** an uncorrelated signal (earnings revisions or surprise) so strategies stop sharing one model.
7. **Drift thresholds:** PSI alerts on VIX, RSI and momentum fired throughout the March–April drawdown; separate regime shift from genuine model drift.

---

## Reproducing

### Setup

```bash
cp .env.example .env          # DATABASE_URL, REDIS_URL, FRED_API_KEY, MLflow creds
python -m venv .venv && .venv\Scripts\Activate.ps1
pip install -r requirements.txt
alembic upgrade head
```

**GitHub Actions + Supabase:** `db.<project>.supabase.co` is IPv6-only from GitHub runners. Use the **Transaction pooler** URI (`aws-0-<region>.pooler.supabase.com:6543`, user `postgres.<project-ref>`, "Use IPv4 Shared Pooler" on). The workflows reject direct-host URLs up front.

### Run

```bash
python -m scripts.daily_pipeline --step 1          # full daily pipeline
python -m scripts.retrain_market_relative --seeds 5 --feature-profile cross_sectional_alpha --target-horizon-days 5
python -m scripts.retrain_market_relative --model-mode ranker | ensemble | regressor
python -m scripts.research_alpha_decay             # horizon study
python -m scripts.research_feature_ablation        # ablation study
python -m scripts.research_factor_attribution      # FF5 + MOM attribution
python -m scripts.prod_diagnostics                 # capacity, crash, feature stability
```

### Key runtime controls

| Variable | Default | Purpose |
|---|---|---|
| `PREDICT_MODEL_SOURCE` | `mlflow_first` (CI `local_first`) | Model load order |
| `STRATEGY_FRAMEWORK_ENABLED` | `1` | Run the 4 strategies in 9b |
| `SIM_FORCE_RERUN` | `0` | Delete and re-run 9b for date + production model |
| `BATCH_PREDICT_EXPLANATIONS` | `0` | SHAP top factors per prediction |
| `MIN_CONFIDENCE_TRADE` / `MAX_POSITION` / `PAPER_TOP_N` | `0.65` / `0.10` / `10` | Legacy book sizing |
| `MARKET_INGEST_WORKERS` / `MARKET_INGEST_LOOKBACK_DAYS` | `8` / `5` | Step 2 |
| `NEWS_INGEST_ENABLED` | `0` | Step 3 |
| `FUNDAMENTALS_INGEST_IN_CI` / `FUNDAMENTALS_FORCE_RUN` | `0` / `0` | Step 11 gating |
| `FUNDAMENTAL_LOOKBACK_YEARS` | `2` | Step 11 history |
| `PIPELINE_CALENDAR_TZ` | local (CI: UTC) | Timezone for the Monday check |

---

## Known Limitations

- **Short history:** features start on 2024-03-15. There is no COVID or 2022 coverage in training regardless of `--years`, and no delisted names (survivorship bias).
- **One alpha source** feeds all five strategies.
- **Capacity:** research estimates ($5M–$10M viable) came from the retired pre-fix backtest and must be re-run on the current model.
- **Paper-monitor artifact:** step 9 expects `train_medians.json`, but the committed production artifact is `train_medians.pkl`. Regenerate it, or step 9 exits non-zero (logged as a warning only).
- **Retraining is blocked** by the leakage-guard issue above.
- **Statistical factors:** PCA factors are unnamed, and beta estimates lag sharp regime turns.

## Documentation

[PRD](PRD-Stock-Prediction-AI-v1.1.md) · [Engineering spec](ENG-SPEC-Stock-Prediction-AI-v1.1.md) · [Sprint plan](SPRINT-PLAN-v1.md) · [Dashboard deploy](docs/DASHBOARD-NETLIFY.md) · [Archive runbook](docs/ARCHIVE-RUNBOOK.md)
