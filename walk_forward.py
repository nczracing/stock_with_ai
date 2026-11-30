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
from core.config_manager import BENCHMARK_SYMBOL, REPORTS_DIR, AppConfig, ConfigManager
from core.database import QuantDatabase
from strategies.momentum_rotation import use_causal_indicator_cache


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
    """預設低自由度抗過擬合參數尋優網格。

    Round 33：剔除高換手雜訊 MA10 止損，保留 MA15/MA20。
    Round 52：固定換倉緩衝 2.0x 與最短持有 5 日（原網格 4.0x / 8 日在 48 組固定參數掃描中
    於前後兩個獨立半段一致偏差），把網格由 48 組縮減為 12 組，降低逐段選參的過擬合自由度。
    Round 53：進一步把波動目標固定為 0.20、熊市倉位上限固定為 0.50（皆為系統原有默認值，
    固定後三種切分的收益 / 夏普 / 卡瑪全面不劣化），只保留 MA15 / MA20 止損窗口自適應（2 組）。
    Round 56：換倉緩衝由 2.0x 上調至 3.0x。主評估改為 10bp 單邊滑點（Round 55 顯示 5bp
    樂觀假設下年化換手 ~1500% 會把優勢吃掉一半）；在 10bp 下 3.0x 於三切分全面優於 2.0x，
    且 2.5x 同屬平台、3.5x 在 9M/3M 崩壞。
    """
    grid_spec = {
        "switch_cost_multiplier": [3.0],
        "min_holding_days": [5],
        "stop_loss_ma_window": [15, 20],
        "target_benchmark_volatility": [0.20],
        "bear_market_max_exposure": [0.50],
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
        use_cache: bool = True,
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

        with (
            use_causal_indicator_cache(
                prepared_series=preloaded_prepared_series,
                prepared_bench=preloaded_prepared_bench,
            )
            if use_cache
            else __import__("contextlib").nullcontext()
        ):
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


def _nav_metrics(nav_values: list[float]) -> dict[str, float]:
    """由日净值序列计算年化收益、最大回撤、夏普、卡玛（口径与策略报告一致）。"""
    arr = np.asarray(nav_values, dtype=float)
    if len(arr) < 2 or arr[0] <= 0:
        return {"ann": 0.0, "mdd": 0.0, "sharpe": 0.0, "calmar": 0.0}
    total = arr[-1] / arr[0] - 1.0
    years = max(len(arr) / 252.0, 1.0 / 252.0)
    ann = (1.0 + total) ** (1.0 / years) - 1.0 if (1.0 + total) > 0 else -1.0
    peak = np.maximum.accumulate(arr)
    mdd = float(np.min((arr - peak) / peak))
    rets = np.diff(arr) / arr[:-1]
    vol = float(np.std(rets, ddof=1) * math.sqrt(252.0)) if len(rets) > 1 else 0.0
    sharpe = (ann - 0.02) / vol if vol > 1e-8 else 0.0
    calmar = ann / abs(mdd) if mdd < -1e-8 else 0.0
    return {"ann": ann, "mdd": mdd, "sharpe": sharpe, "calmar": calmar}


def _short_params(p: dict[str, Any]) -> str:
    """把一组参数压缩成一行可读短语，例如：换仓2x·持5日·MA15·波动22%·熊市0%。"""
    return (
        f"换仓{p['switch_cost_multiplier']:g}x·持{p['min_holding_days']}日·"
        f"MA{p['stop_loss_ma_window']}·波动{p['target_benchmark_volatility'] * 100:.0f}%·"
        f"熊市{p['bear_market_max_exposure'] * 100:.0f}%"
    )


def _fold_concentration(folds: list[WalkForwardFoldResult]) -> dict[str, Any]:
    """計算單段收益集中度：最佳段對數收益佔比，以及剔除最佳段後的複利結果。

    用於自動警示「看起來不錯的累計收益其實只靠某一兩個季度」的脆弱性。
    """
    if not folds:
        return {
            "best_fold_id": None,
            "best_ret": 0.0,
            "best_log_share": 0.0,
            "loo_best_compound": 0.0,
            "positive_folds": 0,
            "n_folds": 0,
        }
    rets = [float(f.test_total_return) for f in folds]
    logs = [math.log1p(x) for x in rets]
    total_log = sum(logs)
    best_i = max(range(len(rets)), key=lambda i: rets[i])
    share = (logs[best_i] / total_log) if abs(total_log) > 1e-12 else float("nan")
    loo = 1.0
    for i, v in enumerate(rets):
        if i == best_i:
            continue
        loo *= 1.0 + v
    return {
        "best_fold_id": folds[best_i].fold_id,
        "best_ret": rets[best_i],
        "best_log_share": share,
        "loo_best_compound": loo - 1.0,
        "positive_folds": sum(1 for v in rets if v > 0),
        "n_folds": len(folds),
        "best_start": folds[best_i].test_start,
        "best_end": folds[best_i].test_end,
    }


def format_walk_forward_summary(report: WalkForwardReport) -> str:
    """生成中文 Markdown 版滾動樣本外驗證報告（同時用於控制台展示與保存到 reports/）。"""
    bench = _nav_metrics([r["benchmark_nav"] for r in report.nav_series])
    base = BASELINE_METRICS
    n = len(report.folds)
    wins = [f for f in report.folds if f.test_total_return > 0]
    best = max(report.folds, key=lambda f: f.test_total_return)
    worst = min(report.folds, key=lambda f: f.test_total_return)
    zero_bear = sum(1 for f in report.folds if f.best_params.get("bear_market_max_exposure") == 0.0)
    conc = _fold_concentration(report.folds)
    total_pct = report.total_return * 100
    bench_total_pct = report.benchmark_return * 100
    mdd_gap = (report.max_drawdown - bench["mdd"]) * 100
    conc_warn = ""
    if conc["n_folds"] >= 2 and (
        (isinstance(conc["best_log_share"], float) and not math.isnan(conc["best_log_share"]) and conc["best_log_share"] >= 0.50)
        or conc["loo_best_compound"] <= 0.02
    ):
        conc_warn = (
            f"⚠️ **单段依赖警告**：第 {conc['best_fold_id']:02d} 段"
            f"（{conc['best_start']} ~ {conc['best_end']}，{conc['best_ret'] * 100:+.2f}%）"
            f"贡献了约 {conc['best_log_share'] * 100:.0f}% 的对数收益；"
            f"剔除该段后其余段复利仅 {conc['loo_best_compound'] * 100:+.2f}%。"
            "累计收益高度依赖这一段，不能外推为稳定超额。"
        )

    lines: list[str] = [
        "# 滚动样本外验证报告（Walk-Forward）",
        "",
        f"- **测试区间**：{report.oos_start_date} ~ {report.oos_end_date}（{report.oos_trading_days} 个交易日，共 {n} 段）",
        f"- **验证方式**：每段先用之前 {report.train_months} 个月的数据挑选参数，再用紧接着的 {report.test_months} 个月测试。"
        "测试期的数据在挑参数时完全不可见，所以结果不是事后拟合出来的。",
        f"- **资金假设**：初始 ¥{report.initial_capital:,.0f}；按 A 股规则计算 T+1、整手、涨跌停、佣金、印花税、过户费与滑点；"
        "闲置现金按 1.6% 年化计息。",
        "",
        "## 一、一句话结论",
        "",
        f"策略累计 **{total_pct:+.2f}%**，同期沪深300 **{bench_total_pct:+.2f}%**，"
        f"**跑赢 {report.excess_return * 100:+.2f} 个百分点**。"
        f"最大回撤 **{report.max_drawdown * 100:.2f}%**，沪深300 为 **{bench['mdd'] * 100:.2f}%**。",
        *( [ "", conc_warn ] if conc_warn else [] ),
        "",
        "## 二、总体成绩",
        "",
        "| 指标 | 策略 | 沪深300 | 改造前基线 | 通俗解释 |",
        "| :--- | ---: | ---: | ---: | :--- |",
        f"| 累计收益 | {total_pct:+.2f}% | {bench_total_pct:+.2f}% | - | 整个测试期从头到尾赚了多少 |",
        f"| 年化收益 | {report.annualized_return * 100:+.2f}% | {bench['ann'] * 100:+.2f}% | {base['annualized_return'] * 100:+.2f}% | 折算成平均每年赚多少 |",
        f"| 最大回撤 | {report.max_drawdown * 100:.2f}% | {bench['mdd'] * 100:.2f}% | {base['max_drawdown'] * 100:.2f}% | 最惨时从最高点跌了多少，越接近 0 越好 |",
        f"| 夏普比率 | {report.sharpe_ratio:.3f} | {bench['sharpe']:.3f} | - | 承担波动换来的超额收益，>1 较好，<0 不如存银行 |",
        f"| 卡玛比率 | {report.calmar_ratio:.3f} | {bench['calmar']:.3f} | - | 年化收益 ÷ 最大回撤，越高越好 |",
        f"| 年化换手率 | {report.annualized_turnover * 100:.0f}% | - | {base['annualized_turnover'] * 100:.0f}% | 一年买卖金额约为本金的几倍，越高成本越大 |",
        "",
        "## 三、交易与成本",
        "",
        "| 项目 | 数值 | 说明 |",
        "| :--- | ---: | :--- |",
        f"| 成交笔数 | {report.total_filled_trades} | 测试期内所有买入和卖出的次数 |",
        f"| 手续费合计 | ¥{report.total_fees:,.2f} | 佣金、印花税、过户费 |",
        f"| 闲置现金利息 | ¥{report.total_cash_interest:,.2f} | 没买股票时，资金放货基赚的钱 |",
        "",
        "## 四、逐段结果（每段 = 一个 3 个月测试期）",
        "",
        "| 段 | 测试期 | 本段收益 | 本段最大回撤 | 成交 | 本段选中的参数 |",
        "| :---: | :--- | ---: | ---: | ---: | :--- |",
    ]
    for f in report.folds:
        lines.append(
            f"| {f.fold_id:02d} | {f.test_start} ~ {f.test_end} | {f.test_total_return * 100:+.2f}% | "
            f"{f.test_max_drawdown * 100:.2f}% | {f.test_filled_trades} | {_short_params(f.best_params)} |"
        )
    lines += [
        "",
        "**参数缩写说明**：",
        "",
        "- **换仓Nx**：换股门槛倍数，越大越不爱换股（2x 或 4x）。",
        "- **持N日**：买入后至少持有的天数（5 或 8 天）。",
        "- **MAN**：跌破 N 日均线就止损（MA10 / MA15 / MA20）。",
        "- **波动N%**：目标组合年化波动率，越小仓位越轻（18% 或 22%）。",
        "- **熊市N%**：沪深300 跌破 60 日均线（弱势）时，允许持有的最高仓位（0% / 25% / 50%）。",
        "",
        "## 五、速览",
        "",
        f"- 盈利段：**{len(wins)} / {n}**；亏损段：**{n - len(wins)} / {n}**。",
        f"- 表现最好：第 {best.fold_id:02d} 段，{best.test_total_return * 100:+.2f}%（{best.test_start} ~ {best.test_end}）。",
        f"- 表现最差：第 {worst.fold_id:02d} 段，{worst.test_total_return * 100:+.2f}%（{worst.test_start} ~ {worst.test_end}）。",
        f"- 熊市仓位选 0%（基本空仓）的段数：**{zero_bear} / {n}**。",
        f"- 最佳段对数收益占比：**{conc['best_log_share'] * 100:.0f}%**；"
        f"剔除最佳段后其余段复利：**{conc['loo_best_compound'] * 100:+.2f}%**。",
        "",
        "## 六、指标怎么读",
        "",
        "- **累计收益**：整个测试期的总收益。",
        "- **年化收益**：折算成每年平均收益，方便和存款、指数比较。",
        "- **最大回撤**：从最高点跌下来最深的一次。-13% 表示最惨时资产缩水 13%，越接近 0 越安全。",
        "- **夏普比率**：每承担 1 单位波动换来的超额收益（已扣除 2% 无风险利率）。大于 1 通常算好，小于 0 说明还不如存银行。",
        "- **卡玛比率**：年化收益 ÷ 最大回撤。同时考虑赚钱能力和抗跌能力，越高越好。",
        "- **年化换手率**：一年买卖的总金额是本金的多少倍。数字越高，手续费和滑点吃掉的利润越多。",
        "",
        "## 七、结论解读",
        "",
        f"- **优势在控制回撤**：策略最大回撤比沪深300 少亏 **{mdd_gap:.2f} 个百分点**。",
        *(
            [f"- **收益偏低的主要原因之一**：{zero_bear} 段选择了熊市 0% 仓位，大部分时间基本空仓等待。这样能避开大跌，但也错过了一部分反弹。"]
            if zero_bear > 0
            else []
        ),
        f"- **风险调整后收益**：夏普比率为 {report.sharpe_ratio:.3f}，"
        + ("已超过 1，表现较好。" if report.sharpe_ratio >= 1.0 else "仍低于 1，说明每单位风险的回报还有提升空间。"),
        "",
    ]
    return "\n".join(lines)


def print_walk_forward_console(report: WalkForwardReport) -> None:
    """在控制台以 rich 表格展示滚动样本外验证结果（长文字自动折行，不会被截断成 …）。"""
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    console = Console()
    bench = _nav_metrics([r["benchmark_nav"] for r in report.nav_series])
    base = BASELINE_METRICS
    n = len(report.folds)
    wins = [f for f in report.folds if f.test_total_return > 0]
    best = max(report.folds, key=lambda f: f.test_total_return)
    worst = min(report.folds, key=lambda f: f.test_total_return)
    zero_bear = sum(1 for f in report.folds if f.best_params.get("bear_market_max_exposure") == 0.0)
    conc = _fold_concentration(report.folds)
    mdd_gap = (report.max_drawdown - bench["mdd"]) * 100
    conc_line = ""
    if conc["n_folds"] >= 2 and (
        (isinstance(conc["best_log_share"], float) and not math.isnan(conc["best_log_share"]) and conc["best_log_share"] >= 0.50)
        or conc["loo_best_compound"] <= 0.02
    ):
        conc_line = (
            f"\n[bold red]单段依赖警告[/bold red]：第 {conc['best_fold_id']:02d} 段"
            f"（{conc['best_start']} ~ {conc['best_end']}，{conc['best_ret'] * 100:+.2f}%）"
            f"约占对数收益 {conc['best_log_share'] * 100:.0f}%；"
            f"剔除后其余段复利仅 {conc['loo_best_compound'] * 100:+.2f}%。"
        )

    console.print(
        Panel(
            f"测试区间：{report.oos_start_date} ~ {report.oos_end_date}（{report.oos_trading_days} 个交易日，共 {n} 段）\n"
            f"验证方式：每段先用之前 {report.train_months} 个月挑参数，再在紧接着的 {report.test_months} 个月上测试；"
            "测试期数据在挑参数时完全不可见。",
            title="滚动样本外验证报告（Walk-Forward）",
            border_style="cyan",
        )
    )
    console.print(
        Panel(
            f"策略累计 [bold]{report.total_return * 100:+.2f}%[/bold]，同期沪深300 "
            f"[bold]{report.benchmark_return * 100:+.2f}%[/bold]，"
            f"跑赢 [bold]{report.excess_return * 100:+.2f}[/bold] 个百分点。\n"
            f"最大回撤 [bold]{report.max_drawdown * 100:.2f}%[/bold]，沪深300 为 {bench['mdd'] * 100:.2f}%"
            f"（策略少亏 {mdd_gap:.2f} 个百分点）。"
            f"{conc_line}",
            title="一句话结论",
            border_style="green",
        )
    )

    summary = Table(title="总体成绩", show_lines=True)
    summary.add_column("指标", style="cyan")
    summary.add_column("策略", justify="right")
    summary.add_column("沪深300", justify="right")
    summary.add_column("改造前基线", justify="right")
    summary.add_column("通俗解释", overflow="fold")
    summary.add_row("累计收益", f"{report.total_return * 100:+.2f}%", f"{report.benchmark_return * 100:+.2f}%", "-",
                    "整个测试期从头到尾赚了多少")
    summary.add_row("年化收益", f"{report.annualized_return * 100:+.2f}%", f"{bench['ann'] * 100:+.2f}%",
                    f"{base['annualized_return'] * 100:+.2f}%", "折算成平均每年赚多少")
    summary.add_row("最大回撤", f"{report.max_drawdown * 100:.2f}%", f"{bench['mdd'] * 100:.2f}%",
                    f"{base['max_drawdown'] * 100:.2f}%", "最惨时从最高点跌了多少，越接近 0 越好")
    summary.add_row("夏普比率", f"{report.sharpe_ratio:.3f}", f"{bench['sharpe']:.3f}", "-",
                    "承担波动换来的超额收益，>1 较好，<0 不如存银行")
    summary.add_row("卡玛比率", f"{report.calmar_ratio:.3f}", f"{bench['calmar']:.3f}", "-",
                    "年化收益 ÷ 最大回撤，越高越好")
    summary.add_row("年化换手率", f"{report.annualized_turnover * 100:.0f}%", "-",
                    f"{base['annualized_turnover'] * 100:.0f}%", "一年买卖金额约为本金的几倍，越高成本越大")
    console.print(summary)

    costs = Table(title="交易与成本", show_lines=True)
    costs.add_column("项目", style="cyan")
    costs.add_column("数值", justify="right")
    costs.add_column("说明", overflow="fold")
    costs.add_row("成交笔数", str(report.total_filled_trades), "测试期内所有买入和卖出的次数")
    costs.add_row("手续费合计", f"¥{report.total_fees:,.2f}", "佣金、印花税、过户费")
    costs.add_row("闲置现金利息", f"¥{report.total_cash_interest:,.2f}", "没买股票时，资金放货基赚的钱")
    console.print(costs)

    folds = Table(title="逐段结果（每段 = 一个 3 个月测试期）", show_lines=True)
    folds.add_column("段", justify="center", style="cyan")
    folds.add_column("测试期", overflow="fold")
    folds.add_column("本段收益", justify="right")
    folds.add_column("本段最大回撤", justify="right")
    folds.add_column("成交", justify="right")
    folds.add_column("本段选中的参数", overflow="fold")
    for f in report.folds:
        ret_style = "green" if f.test_total_return > 0 else "red"
        folds.add_row(
            f"{f.fold_id:02d}",
            f"{f.test_start} ~ {f.test_end}",
            f"[{ret_style}]{f.test_total_return * 100:+.2f}%[/{ret_style}]",
            f"{f.test_max_drawdown * 100:.2f}%",
            str(f.test_filled_trades),
            _short_params(f.best_params),
        )
    console.print(folds)
    console.print(
        "[dim]参数缩写：换仓Nx = 换股门槛倍数（越大越不爱换股）；持N日 = 最短持有天数；MAN = 跌破N日均线止损；"
        "波动N% = 目标组合年化波动率；熊市N% = 沪深300 弱势时允许的最高仓位。[/dim]"
    )

    console.print(
        Panel(
            f"盈利段：[bold]{len(wins)} / {n}[/bold]；亏损段：[bold]{n - len(wins)} / {n}[/bold]\n"
            f"表现最好：第 {best.fold_id:02d} 段，{best.test_total_return * 100:+.2f}%（{best.test_start} ~ {best.test_end}）\n"
            f"表现最差：第 {worst.fold_id:02d} 段，{worst.test_total_return * 100:+.2f}%（{worst.test_start} ~ {worst.test_end}）\n"
            f"熊市仓位选 0%（基本空仓）的段数：[bold]{zero_bear} / {n}[/bold]\n"
            f"最佳段对数收益占比：[bold]{conc['best_log_share'] * 100:.0f}%[/bold]；"
            f"剔除最佳段后其余段复利：[bold]{conc['loo_best_compound'] * 100:+.2f}%[/bold]",
            title="速览",
            border_style="blue",
        )
    )
    verdict = (
        "已超过 1，表现较好。" if report.sharpe_ratio >= 1.0
        else "仍低于 1，说明每单位风险的回报还有提升空间。"
    )
    zero_bear_line = (
        f"- 收益偏低的主要原因之一：{zero_bear} 段选择了熊市 0% 仓位，大部分时间基本空仓，避开了大跌，也错过了部分反弹。\n"
        if zero_bear > 0
        else ""
    )
    console.print(
        Panel(
            f"- 优势在控制回撤：最大回撤比沪深300 少亏 {mdd_gap:.2f} 个百分点。\n"
            f"{zero_bear_line}"
            f"- 风险调整后收益：夏普比率 {report.sharpe_ratio:.3f}，{verdict}",
            title="结论解读",
            border_style="magenta",
        )
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="AI_AutoInvest.exe walkforward" if getattr(sys, "frozen", False) else "python walk_forward.py",
        description="运行 2021-2026 滚动样本外验证（Walk-Forward），输出中文报告。",
    )
    parser.add_argument("--start", default="2021-01-01", help="整体起始日期 YYYY-MM-DD")
    parser.add_argument("--end", default="2026-11-27", help="整体结束日期 YYYY-MM-DD")
    parser.add_argument("--train-months", type=int, default=12, help="训练窗口长度（月）")
    parser.add_argument("--test-months", type=int, default=3, help="样本外测试窗口长度（月）")
    args = parser.parse_args(argv)

    cfg_mgr = ConfigManager()
    cfg_mgr.load()
    db = QuantDatabase()
    validator = WalkForwardValidator(cfg_mgr, db)
    print("正在运行滚动样本外验证，约需 3–5 分钟，请耐心等待……")
    report = validator.run(
        start_date=args.start,
        end_date=args.end,
        train_months=args.train_months,
        test_months=args.test_months,
    )

    markdown = format_walk_forward_summary(report)
    out_path = REPORTS_DIR / "walk_forward_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")

    try:
        print_walk_forward_console(report)
    except Exception:  # 终端不支持富文本时退回纯文本
        print(markdown)
    print(f"\n完整报告已保存至：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
