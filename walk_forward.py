"""滾動窗口樣本外驗證框架（Walk-Forward Out-of-Sample Validation）。

設計原則：
1. 嚴格防前瞻洩漏（Zero Look-Ahead）：
   將歷史區間切分為「訓練窗口（預設 12 個月）+ 樣本外測試窗口（預設 3 個月）」的滾動序列；
   每個滾動折（Fold）的參數尋優僅可見 `trade_date <= train_end` 的數據，
   選出的最優參數隨後在完全未見的 `[test_start, test_end]` 區間評估真實淨值表現。
2. 完整保留 A 股真實交易規則（T+1、整手、漲跌停、雙邊費率、1.6% 現金池計息）與獨立風控網關。
3. 樣本外多折淨值連續複利拼接，統一計算累計年化收益率、最大回撤、夏普比率、卡瑪比率及換手率，
   並與改造前基線（年化 -6.36%、最大回撤 -37.36%、換手率 1913.6%）進行結構化對比。
"""

from __future__ import annotations

import argparse
import calendar
import itertools
import math
import sys
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Optional

import numpy as np
import pandas as pd

from backtest.engine import BacktestEngine, BacktestReport
from core.config_manager import BENCHMARK_SYMBOL, AppConfig, ConfigManager
from core.database import QuantDatabase


BASELINE_METRICS: dict[str, float] = {
    "annualized_return": -0.0636,
    "max_drawdown": -0.3736,
    "annualized_turnover": 19.136,
}


@dataclass(frozen=True)
class WalkForwardWindow:
    """單個滾動驗證窗口（訓練期 + 緊隨其後的樣本外測試期）。"""

    fold_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str


@dataclass
class WalkForwardFoldResult:
    """單折樣本內尋優與樣本外測試結果。"""

    fold_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    best_params: dict[str, Any]
    train_score: float
    train_annualized_return: float
    train_max_drawdown: float
    train_sharpe: float
    test_trading_days: int
    test_start_nav: float
    test_end_nav: float
    test_total_return: float
    test_max_drawdown: float
    test_filled_trades: int
    test_fees: float
    test_traded_notional: float
    test_cash_interest: float


@dataclass
class WalkForwardReport:
    """樣本外累計滾動驗證總報告。"""

    start_date: str
    end_date: str
    oos_start_date: str
    oos_end_date: str
    oos_trading_days: int
    train_months: int
    test_months: int
    initial_capital: float
    final_nav: float
    total_return: float
    annualized_return: float
    max_drawdown: float
    annualized_volatility: float
    sharpe_ratio: float
    calmar_ratio: float
    annualized_turnover: float
    cumulative_turnover: float
    benchmark_return: float
    benchmark_annualized_return: float
    excess_return: float
    total_filled_trades: int
    total_fees: float
    total_cash_interest: float
    baseline_comparison: dict[str, dict[str, float]] = field(default_factory=dict)
    folds: list[WalkForwardFoldResult] = field(default_factory=list)
    nav_series: list[dict[str, Any]] = field(default_factory=list)
    is_synthetic_data: bool = False


def _add_months(d: date, months: int) -> date:
    """日曆月偏移工具，避免月末日期溢位。"""
    month_idx = (d.month - 1) + months
    year = d.year + month_idx // 12
    month = (month_idx % 12) + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(d.day, last_day))


def build_walk_forward_windows(
    start_date: str,
    end_date: str,
    available_dates: list[str],
    train_months: int = 12,
    test_months: int = 3,
    min_train_days: int = 65,
    min_test_days: int = 15,
) -> list[WalkForwardWindow]:
    """切分嚴格時序無重疊測試區的滾動窗口序列。"""
    if train_months < 3 or test_months < 1:
        raise ValueError("train_months 需 >= 3 且 test_months 需 >= 1。")

    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()

    windows: list[WalkForwardWindow] = []
    cursor = start_dt
    fold_id = 1

    while True:
        train_end_dt = _add_months(cursor, train_months) - timedelta(days=1)
        test_start_dt = train_end_dt + timedelta(days=1)
        if test_start_dt > end_dt:
            break
        test_end_dt = min(end_dt, _add_months(test_start_dt, test_months) - timedelta(days=1))

        tr_s = cursor.strftime("%Y-%m-%d")
        tr_e = train_end_dt.strftime("%Y-%m-%d")
        te_s = test_start_dt.strftime("%Y-%m-%d")
        te_e = test_end_dt.strftime("%Y-%m-%d")

        n_train = sum(1 for dt in available_dates if tr_s <= dt <= tr_e)
        n_test = sum(1 for dt in available_dates if te_s <= dt <= te_e)
        if n_train >= min_train_days and n_test >= min_test_days:
            windows.append(
                WalkForwardWindow(
                    fold_id=fold_id,
                    train_start=tr_s,
                    train_end=tr_e,
                    test_start=te_s,
                    test_end=te_e,
                )
            )
            fold_id += 1

        cursor = _add_months(cursor, test_months)
        if cursor >= end_dt:
            break

    return windows


def default_param_grid() -> list[dict[str, Any]]:
    """預設低自由度抗過擬合參數尋優網格（Round 25：擴大換倉門檻上限至 4.0x 以進一步過濾邊際換倉摩擦）。"""
    grid_spec = {
        "switch_cost_multiplier": [2.0, 4.0],
        "min_holding_days": [5, 8],
        "stop_loss_ma_window": [10, 15, 20],
        "target_benchmark_volatility": [0.18, 0.22],
        "bear_market_max_exposure": [0.0, 0.25, 0.50],
    }
    keys = list(grid_spec.keys())
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid_spec[k] for k in keys))]


def apply_params_to_config(base_cfg: AppConfig, params: dict[str, Any]) -> AppConfig:
    """將單組候選參數套用至隔離的 AppConfig 副本，絕不污染全域配置。"""
    cfg = base_cfg.model_copy(deep=True)
    for k, v in params.items():
        if hasattr(cfg.trading, k):
            setattr(cfg.trading, k, v)
        elif hasattr(cfg.risk, k):
            setattr(cfg.risk, k, v)
    return cfg


def score_training_report(report: BacktestReport) -> float:
    """訓練期風險調整目標函數：綜合夏普比率、卡瑪比率與低換手懲罰，抑制過擬合。"""
    calmar = (
        report.annualized_return / abs(report.max_drawdown)
        if report.max_drawdown < -1e-6
        else (report.annualized_return * 10.0)
    )
    turnover_penalty = 0.005 * report.annualized_turnover
    return float(report.sharpe_ratio + 0.5 * calmar - turnover_penalty)


class WalkForwardValidator:
    """滾動窗口樣本外驗證執行器。"""

    def __init__(self, config_manager: ConfigManager, db: QuantDatabase) -> None:
        self.config_manager = config_manager
        self.db = db

    def run(
        self,
        start_date: str = "2021-01-01",
        end_date: str = "2026-11-27",
        train_months: int = 12,
        test_months: int = 3,
        param_grid: Optional[list[dict[str, Any]]] = None,
        continuous_portfolio: bool = True,
    ) -> WalkForwardReport:
        base_cfg = self.config_manager.get()
        engine = BacktestEngine(self.config_manager, self.db)

        # 預載全區間數據至記憶體（各折使用 _slice_df_until / bisect 嚴格截斷，杜絕任何未來數據洩漏）
        preloaded_bars: dict[str, pd.DataFrame] = {}
        preloaded_bar_lookup: dict[str, dict[str, dict]] = {}
        preloaded_prepared_series: dict[str, tuple[list[str], np.ndarray, np.ndarray]] = {}
        is_synthetic_any = False
        for inst in base_cfg.universe:
            if not inst.enabled:
                continue
            bars = self.db.load_daily_bars(inst.symbol, start_date=None, end_date=end_date)
            if not bars:
                continue
            df = pd.DataFrame([b.model_dump() for b in bars]).sort_values("trade_date").reset_index(drop=True)
            if df["is_synthetic"].any():
                is_synthetic_any = True
            preloaded_bars[inst.symbol] = df
            preloaded_bar_lookup[inst.symbol] = {
                row["trade_date"]: row for row in df.to_dict("records")
            }
            preloaded_prepared_series[inst.symbol] = (
                df["trade_date"].astype(str).tolist(),
                df["close"].to_numpy(dtype=float),
                df["amount"].to_numpy(dtype=float),
            )

        bench_bars = self.db.load_daily_bars(BENCHMARK_SYMBOL, start_date=None, end_date=end_date)
        preloaded_bench_df = (
            pd.DataFrame([b.model_dump() for b in bench_bars]).sort_values("trade_date").reset_index(drop=True)
            if bench_bars
            else pd.DataFrame()
        )
        preloaded_prepared_bench = (
            (
                preloaded_bench_df["trade_date"].astype(str).tolist(),
                preloaded_bench_df["close"].to_numpy(dtype=float),
            )
            if not preloaded_bench_df.empty
            else None
        )

        available_dates = sorted(
            {
                str(dt)
                for df in preloaded_bars.values()
                for dt in df["trade_date"].tolist()
                if start_date <= str(dt) <= end_date
            }
        )
        windows = build_walk_forward_windows(
            start_date=start_date,
            end_date=end_date,
            available_dates=available_dates,
            train_months=train_months,
            test_months=test_months,
        )
        if not windows:
            raise ValueError(
                f"可用區間不足以切分 {train_months}M 訓練 + {test_months}M 測試滾動窗口。"
            )

        candidates = param_grid if param_grid else default_param_grid()

        current_oos_nav = float(base_cfg.initial_capital)
        oos_state: Optional[dict[str, Any]] = None
        bench_base_nav: Optional[float] = None
        bench_lookup = (
            {str(r["trade_date"]): float(r["close"]) for r in preloaded_bench_df.to_dict("records")}
            if not preloaded_bench_df.empty
            else {}
        )

        fold_results: list[WalkForwardFoldResult] = []
        stitched_nav_series: list[dict[str, Any]] = []
        total_traded_notional = 0.0
        total_fees = 0.0
        total_cash_interest = 0.0
        total_filled_trades = 0

        for w_idx, win in enumerate(windows):
            # 1. 僅在訓練窗口 [train_start, train_end] 尋優（完全不見 test_start..test_end）
            best_params = candidates[0]
            best_score = -1e18
            best_train_rep: Optional[BacktestReport] = None

            for params in candidates:
                cand_cfg = apply_params_to_config(base_cfg, params)
                train_rep = engine.run(
                    start_date=win.train_start,
                    end_date=win.train_end,
                    config_override=cand_cfg,
                    preloaded_bars=preloaded_bars,
                    preloaded_bench_df=preloaded_bench_df,
                    preloaded_bar_lookup=preloaded_bar_lookup,
                    preloaded_prepared_series=preloaded_prepared_series,
                    preloaded_prepared_bench=preloaded_prepared_bench,
                    min_window_dates=65,
                )
                sc = score_training_report(train_rep)
                if sc > best_score:
                    best_score = sc
                    best_params = params
                    best_train_rep = train_rep

            assert best_train_rep is not None

            # 2. 在緊隨其後的未見測試窗口 [test_start, test_end] 評估真實樣本外表現
            oos_cfg = apply_params_to_config(base_cfg, best_params)
            fold_start_nav = current_oos_nav
            next_fold_first_date: Optional[str] = None
            if continuous_portfolio and w_idx + 1 < len(windows):
                next_win = windows[w_idx + 1]
                pos_idx = bisect_left(available_dates, next_win.test_start)
                if pos_idx < len(available_dates) and available_dates[pos_idx] <= next_win.test_end:
                    next_fold_first_date = available_dates[pos_idx]

            test_rep = engine.run(
                start_date=win.test_start,
                end_date=win.test_end,
                config_override=oos_cfg,
                preloaded_bars=preloaded_bars,
                preloaded_bench_df=preloaded_bench_df,
                preloaded_bar_lookup=preloaded_bar_lookup,
                preloaded_prepared_series=preloaded_prepared_series,
                preloaded_prepared_bench=preloaded_prepared_bench,
                initial_capital_override=None if (continuous_portfolio and oos_state is not None) else fold_start_nav,
                initial_state=oos_state if continuous_portfolio else None,
                next_date_after_end=next_fold_first_date,
                min_window_dates=10,
            )
            if continuous_portfolio:
                oos_state = test_rep.final_state

            for row in test_rep.nav_series:
                dt = str(row["trade_date"])
                b_px = bench_lookup.get(dt)
                if b_px and bench_base_nav is None:
                    bench_base_nav = b_px
                b_nav = (
                    float(base_cfg.initial_capital) * (b_px / bench_base_nav)
                    if (b_px and bench_base_nav)
                    else (
                        stitched_nav_series[-1]["benchmark_nav"]
                        if stitched_nav_series
                        else float(base_cfg.initial_capital)
                    )
                )
                stitched_nav_series.append(
                    {
                        "fold_id": win.fold_id,
                        "trade_date": dt,
                        "nav": float(row["nav"]),
                        "cash": float(row["cash"]),
                        "market_value": float(row["market_value"]),
                        "benchmark_nav": round(b_nav, 2),
                    }
                )

            current_oos_nav = float(test_rep.final_nav)
            total_traded_notional += float(test_rep.total_traded_notional)
            total_fees += float(test_rep.total_fees)
            total_cash_interest += float(test_rep.total_cash_interest)
            total_filled_trades += int(test_rep.total_filled_trades)

            fold_results.append(
                WalkForwardFoldResult(
                    fold_id=win.fold_id,
                    train_start=win.train_start,
                    train_end=win.train_end,
                    test_start=win.test_start,
                    test_end=win.test_end,
                    best_params=dict(best_params),
                    train_score=round(best_score, 4),
                    train_annualized_return=best_train_rep.annualized_return,
                    train_max_drawdown=best_train_rep.max_drawdown,
                    train_sharpe=best_train_rep.sharpe_ratio,
                    test_trading_days=test_rep.trading_days,
                    test_start_nav=round(fold_start_nav, 2),
                    test_end_nav=test_rep.final_nav,
                    test_total_return=test_rep.total_return,
                    test_max_drawdown=test_rep.max_drawdown,
                    test_filled_trades=test_rep.total_filled_trades,
                    test_fees=test_rep.total_fees,
                    test_traded_notional=test_rep.total_traded_notional,
                    test_cash_interest=test_rep.total_cash_interest,
                )
            )

        # 3. 彙總樣本外累計績效指標
        nav_arr = np.array([r["nav"] for r in stitched_nav_series], dtype=float)
        bench_arr = np.array([r["benchmark_nav"] for r in stitched_nav_series], dtype=float)
        daily_rets = np.diff(nav_arr) / nav_arr[:-1] if len(nav_arr) > 1 else np.array([0.0])

        init_cap = float(base_cfg.initial_capital)
        final_nav = float(nav_arr[-1])
        total_ret = final_nav / init_cap - 1.0
        n_days = len(stitched_nav_series)
        years = max(n_days / 252.0, 1.0 / 252.0)
        ann_ret = (1.0 + total_ret) ** (1.0 / years) - 1.0 if (1.0 + total_ret) > 0 else -1.0

        bench_ret = (float(bench_arr[-1]) / float(bench_arr[0]) - 1.0) if bench_arr[0] > 0 else 0.0
        bench_ann_ret = (1.0 + bench_ret) ** (1.0 / years) - 1.0 if (1.0 + bench_ret) > 0 else -1.0

        running_peak = np.maximum.accumulate(nav_arr)
        max_dd = float(np.min((nav_arr - running_peak) / running_peak))

        ann_vol = float(np.std(daily_rets, ddof=1) * math.sqrt(252.0)) if len(daily_rets) > 1 else 0.0
        rf = 0.02
        sharpe = ((ann_ret - rf) / ann_vol) if ann_vol > 1e-8 else 0.0
        calmar = (ann_ret / abs(max_dd)) if max_dd < -1e-8 else 0.0

        avg_nav = float(np.mean(nav_arr)) if len(nav_arr) > 0 else init_cap
        cum_turnover = (total_traded_notional / avg_nav) if avg_nav > 0 else 0.0
        ann_turnover = (cum_turnover / years) if years > 0 else 0.0

        baseline_comp = {
            "annualized_return": {
                "baseline": BASELINE_METRICS["annualized_return"],
                "oos": round(ann_ret, 4),
                "delta": round(ann_ret - BASELINE_METRICS["annualized_return"], 4),
            },
            "max_drawdown": {
                "baseline": BASELINE_METRICS["max_drawdown"],
                "oos": round(max_dd, 4),
                "delta": round(max_dd - BASELINE_METRICS["max_drawdown"], 4),
            },
            "annualized_turnover": {
                "baseline": BASELINE_METRICS["annualized_turnover"],
                "oos": round(ann_turnover, 4),
                "delta": round(ann_turnover - BASELINE_METRICS["annualized_turnover"], 4),
            },
        }

        return WalkForwardReport(
            start_date=start_date,
            end_date=end_date,
            oos_start_date=stitched_nav_series[0]["trade_date"],
            oos_end_date=stitched_nav_series[-1]["trade_date"],
            oos_trading_days=n_days,
            train_months=train_months,
            test_months=test_months,
            initial_capital=init_cap,
            final_nav=round(final_nav, 2),
            total_return=round(total_ret, 4),
            annualized_return=round(ann_ret, 4),
            max_drawdown=round(max_dd, 4),
            annualized_volatility=round(ann_vol, 4),
            sharpe_ratio=round(sharpe, 3),
            calmar_ratio=round(calmar, 3),
            annualized_turnover=round(ann_turnover, 4),
            cumulative_turnover=round(cum_turnover, 4),
            benchmark_return=round(bench_ret, 4),
            benchmark_annualized_return=round(bench_ann_ret, 4),
            excess_return=round(total_ret - bench_ret, 4),
            total_filled_trades=total_filled_trades,
            total_fees=round(total_fees, 2),
            total_cash_interest=round(total_cash_interest, 2),
            baseline_comparison=baseline_comp,
            folds=fold_results,
            nav_series=stitched_nav_series,
            is_synthetic_data=is_synthetic_any,
        )


def format_walk_forward_summary(report: WalkForwardReport) -> str:
    """格式化輸出滾動樣本外驗證摘要。"""
    lines = [
        f"=== Walk-Forward Out-of-Sample Validation ({report.oos_start_date} ~ {report.oos_end_date}, {report.oos_trading_days} days, {len(report.folds)} folds) ===",
        f"Window Scheme       : {report.train_months}M Train / {report.test_months}M OOS Test",
        f"Initial -> Final NAV: CNY {report.initial_capital:,.2f} -> CNY {report.final_nav:,.2f}",
        f"OOS Total Return    : {report.total_return * 100:+.2f}% (CSI 300: {report.benchmark_return * 100:+.2f}%, Alpha: {report.excess_return * 100:+.2f}%)",
        f"OOS Annualized Ret  : {report.annualized_return * 100:+.2f}% (Baseline: {BASELINE_METRICS['annualized_return'] * 100:+.2f}%)",
        f"OOS Max Drawdown    : {report.max_drawdown * 100:.2f}% (Baseline: {BASELINE_METRICS['max_drawdown'] * 100:.2f}%)",
        f"OOS Sharpe (Rf=2%)  : {report.sharpe_ratio:.3f}",
        f"OOS Calmar Ratio    : {report.calmar_ratio:.3f}",
        f"OOS Ann. Turnover   : {report.annualized_turnover * 100:.1f}% (Baseline: {BASELINE_METRICS['annualized_turnover'] * 100:.1f}%, Cum. Turnover: {report.cumulative_turnover * 100:.1f}%)",
        f"Trades / Fees / Int : {report.total_filled_trades} trades | Fees CNY {report.total_fees:,.2f} | Cash Int CNY {report.total_cash_interest:,.2f}",
        "",
        "Per-Fold OOS Breakdown:",
    ]
    for f in report.folds:
        lines.append(
            f"  Fold {f.fold_id:02d} | Train {f.train_start}..{f.train_end} | Test {f.test_start}..{f.test_end} ({f.test_trading_days}d) "
            f"| Ret {f.test_total_return * 100:+.2f}% | DD {f.test_max_drawdown * 100:.2f}% | Params={f.best_params}"
        )
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="AI_AutoInvest.exe walkforward" if getattr(sys, "frozen", False) else "python walk_forward.py",
        description="Run 2021-2026 Walk-Forward Out-of-Sample Validation",
    )
    parser.add_argument("--start", default="2021-01-01", help="Overall start date YYYY-MM-DD")
    parser.add_argument("--end", default="2026-11-27", help="Overall end date YYYY-MM-DD")
    parser.add_argument("--train-months", type=int, default=12, help="Training window length in months")
    parser.add_argument("--test-months", type=int, default=3, help="OOS test window length in months")
    args = parser.parse_args(argv)

    cfg_mgr = ConfigManager()
    cfg_mgr.load()
    db = QuantDatabase()
    validator = WalkForwardValidator(cfg_mgr, db)
    report = validator.run(
        start_date=args.start,
        end_date=args.end,
        train_months=args.train_months,
        test_months=args.test_months,
    )
    print(format_walk_forward_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
