# Autonomous Quant Research & Engineering Log

- **Repository**: `nczracing/stock_with_ai`
- **Validation Standard**: Strict Out-of-Sample (OOS) Rolling Walk-Forward (`12M Train / 3M OOS Test`, 20 folds covering `2022-01-04 ~ 2026-11-27`, 1,187 trading days, continuous portfolio state, full A-share compliance: T+1, 100-share lots, limit up/down, two-sided fees/slippage, 1.6% cash pool yield).
- **Ultimate Target**: Achieve `OOS_Sharpe > 1.2` and `OOS_Max_Drawdown` better than `-15%` with statistically meaningful trade count and controlled turnover.
- **Safety Boundaries**: Zero edits to `app_config.json`, `.env`, `core/database.py` schema, `latest_pet_brief.json` structure, or A-share execution/cost rules.

## Experiment Ledger

| Round | Hypothesis | Files Modified | OOS Return | OOS MaxDD | OOS Sharpe | OOS Calmar | Turnover | Verdict (KEEP / REVERT) | Key Lesson |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0 (Baseline)** | Pre-loop Walk-Forward baseline (`V4 Sharpe Momentum + BIAS20 + No-Trade Zone + 20d Vol Targeting`, 12M/3M continuous OOS) | `walk_forward.py`, `backtest/engine.py`, `strategies/momentum_rotation.py`, `risk/risk_gateway.py`, `tests/test_mvp.py` | +0.72% | -20.45% | -0.100 | 0.035 | 2467.4% | **BASELINE** | Beat CSI 300 (-17.38% total) by +20.81%, but 2467% turnover, MA10 whipsaws, and sharp drawdowns in Fold 12 (-12.49%) & Fold 19 (-16.76%) drag OOS Sharpe below zero. |
| **1** | Replace raw Calmar in `score_training_report` with bounded Sortino + Ulcer Index penalty (`walk_forward.py`) | `walk_forward.py`, `tests/test_mvp.py` | +0.72% | -20.45% | -0.100 | 0.035 | 2467.4% | **REVERT** | Identical fold params selected across all 20 folds; bottleneck lies in the underlying signal, regime filter, and MA10 whipsaw exits rather than training objective weighting. |
| **2** | Multi-horizon Sharpe momentum (`0.40*20d + 0.35*60d + 0.25*120d`) in `features/quant_factors.py` | `features/quant_factors.py`, `strategies/momentum_rotation.py`, `tests/test_mvp.py` | -0.04% | -18.15% | -0.197 | -0.002 | 2501.5% | **REVERT** | Fold 19 DD improved (-16.76% -> -6.52%), but 120d inertia lagged sector rotation entries (Fold 11 +6.97% -> +2.66%, Fold 18 +6.33% -> -4.99%) and didn't reduce 345-trade MA10 whipsaw churn. |
| **3** | Entry gate requiring `close > MA10` & `not ma10_broken` on new buys (`strategies/momentum_rotation.py`) | `strategies/momentum_rotation.py`, `tests/test_mvp.py` | -2.71% | -21.96% | -0.475 | -0.124 | 2155.6% | **REVERT** | Slashed Fold 19 DD (-16.76% -> -3.79%) and turnover (2467% -> 2156%), but pinching entries between `MA10` and `BIAS20<=7%` missed healthy MA20 pullback entries; exit sensitivity (MA10 stop), not pullback entry, is the root flaw. |
| **4** | Expand Walk-Forward adaptive parameter grid to search `stop_loss_ma_window` (`10 / 15 / 20`) instead of fixed `MA10` | `walk_forward.py`, `tests/test_mvp.py` | +1.66% | -18.01% | -0.032 | 0.092 | 2486.7% | **KEEP** | Adaptive `MA15/MA20` stop-loss window curbed whipsaw exits in volatile chop (Fold 12 ret -7.42% -> -0.91%, Fold 19 DD -16.76% -> -7.15%), lifting OOS Sharpe +0.068 and Calmar 2.6x with MaxDD improved 2.44pp. |
