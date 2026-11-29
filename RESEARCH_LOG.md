# Autonomous Quant Research & Engineering Log

- **Repository**: `nczracing/stock_with_ai`
- **Validation Standard**: Strict Out-of-Sample (OOS) Rolling Walk-Forward (`12M Train / 3M OOS Test`, 20 folds covering `2022-01-04 ~ 2026-11-27`, 1,187 trading days, continuous portfolio state, full A-share compliance: T+1, 100-share lots, limit up/down, two-sided fees/slippage, 1.6% cash pool yield).
- **Ultimate Target**: Achieve `OOS_Sharpe > 1.2` and `OOS_Max_Drawdown` better than `-15%` with statistically meaningful trade count and controlled turnover.
- **Safety Boundaries**: Zero edits to `app_config.json`, `.env`, `core/database.py` schema, `latest_pet_brief.json` structure, or A-share execution/cost rules.

## Experiment Ledger

| Round | Hypothesis | Files Modified | OOS Return | OOS MaxDD | OOS Sharpe | OOS Calmar | Turnover | Verdict (KEEP / REVERT) | Key Lesson |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0 (Baseline)** | Pre-loop Walk-Forward baseline (`V4 Sharpe Momentum + BIAS20 + No-Trade Zone + 20d Vol Targeting`, 12M/3M continuous OOS) | `walk_forward.py`, `backtest/engine.py`, `strategies/momentum_rotation.py`, `risk/risk_gateway.py`, `tests/test_mvp.py` | +0.72% | -20.45% | -0.100 | 0.035 | 2467.4% | **BASELINE** | Beat CSI 300 (-17.38% total) by +20.81%, but 2467% turnover, MA10 whipsaws, and sharp drawdowns in Fold 12 (-12.49%) & Fold 19 (-16.76%) drag OOS Sharpe below zero. |
