"""A 股日线历史回测引擎（2021–2026）。

严格遵循：
1. 无未来函数（Look-ahead Bias）：T 日收盘生成信号，T+1 日开盘按滑点与涨跌停规则撮合；
2. 完整落实 A 股 T+1、100 股（1 手）最小买入单位、佣金/最低佣金/印花税/过户费；
3. 闲置现金按配置年化收益率（默认 1.6%）每日计入模拟货币基金 ETF 无风险收益；
4. 独立接入 RiskGateway 硬编码风控网关（单票 20%、行业 ETF 50%、-4.5% 与 MA10 破位硬止损、-12% 回撤熔断）；
5. 输出完整绩效指标（含年化换手率与现金利息）及与沪深300（000300）基准的对比报告。
"""

from __future__ import annotations

import copy
import math
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from core.config_manager import BENCHMARK_SYMBOL, AppConfig, ConfigManager
from core.database import QuantDatabase
from core.models import ProposedOrder, TradeExecution
from risk.risk_gateway import RiskGateway, compute_benchmark_volatility, execute_order_with_a_share_rules
from strategies.momentum_rotation import (
    MomentumRotationStrategy,
    _slice_df_until,
    evaluate_benchmark_regime,
    is_effective_ma_breakdown,
)


@dataclass
class BacktestReport:
    """回测绩效与基准对比报告。"""

    start_date: str
    end_date: str
    trading_days: int
    initial_capital: float
    final_nav: float
    total_return: float
    annualized_return: float
    benchmark_return: float
    benchmark_annualized_return: float
    excess_return: float
    max_drawdown: float
    annualized_volatility: float
    sharpe_ratio: float
    win_rate: float
    closed_sell_trades: int
    total_filled_trades: int
    total_rejected_orders: int
    total_fees: float
    annualized_turnover: float = 0.0
    total_traded_notional: float = 0.0
    total_cash_interest: float = 0.0
    kill_switch_dates: list[str] = field(default_factory=list)
    kill_switch_events: list[dict] = field(default_factory=list)
    rejected_orders_detail: list[dict] = field(default_factory=list)
    skipped_unaffordable_symbols: dict[str, int] = field(default_factory=dict)
    is_synthetic_data: bool = False
    nav_series: list[dict] = field(default_factory=list)
    trades: list[TradeExecution] = field(default_factory=list)
    final_state: Optional[dict[str, Any]] = field(default=None, repr=False)


class BacktestEngine:
    """日线波段回测引擎。"""

    def __init__(self, config_manager: ConfigManager, db: QuantDatabase) -> None:
        self.config_manager = config_manager
        self.db = db

    def run(
        self,
        start_date: str = "2021-01-01",
        end_date: str = "2026-11-22",
        config_override: Optional[AppConfig] = None,
        preloaded_bars: Optional[dict[str, pd.DataFrame]] = None,
        preloaded_bench_df: Optional[pd.DataFrame] = None,
        preloaded_bar_lookup: Optional[dict[str, dict[str, dict]]] = None,
        preloaded_prepared_series: Optional[dict[str, tuple[list[str], np.ndarray, np.ndarray]]] = None,
        preloaded_prepared_bench: Optional[tuple[list[str], np.ndarray]] = None,
        initial_capital_override: Optional[float] = None,
        initial_state: Optional[dict[str, Any]] = None,
        next_date_after_end: Optional[str] = None,
        min_window_dates: int = 65,
    ) -> BacktestReport:
        cfg = config_override if config_override is not None else self.config_manager.get()
        if initial_capital_override is not None:
            cfg = cfg.model_copy(update={"initial_capital": float(initial_capital_override)})
        strategy = MomentumRotationStrategy(cfg)
        risk_gateway = RiskGateway(cfg)

        bars_by_symbol: dict[str, pd.DataFrame] = {}
        bar_lookup: dict[str, dict[str, dict]] = {}
        prepared_series: dict[str, tuple[list[str], np.ndarray, np.ndarray]] = {}
        is_synthetic_any = False

        for inst in cfg.universe:
            if not inst.enabled:
                continue
            if preloaded_bars is not None:
                raw_df = preloaded_bars.get(inst.symbol)
                if raw_df is None or raw_df.empty:
                    continue
                df = _slice_df_until(raw_df, end_date)
                if df.empty:
                    continue
            else:
                df = pd.DataFrame(
                    [b.model_dump() for b in self.db.load_daily_bars(inst.symbol, start_date=None, end_date=end_date)]
                )
                if df.empty:
                    continue
                df = df.sort_values("trade_date").reset_index(drop=True)
            if "is_synthetic" in df.columns and bool(df["is_synthetic"].any()):
                is_synthetic_any = True
            bars_by_symbol[inst.symbol] = df
            if preloaded_bar_lookup is not None and inst.symbol in preloaded_bar_lookup:
                bar_lookup[inst.symbol] = preloaded_bar_lookup[inst.symbol]
            else:
                bar_lookup[inst.symbol] = {
                    row["trade_date"]: row for row in df.to_dict("records")
                }
            if preloaded_prepared_series is not None and inst.symbol in preloaded_prepared_series:
                s_dates, s_cl, s_am = preloaded_prepared_series[inst.symbol]
                cut = bisect_right(s_dates, end_date)
                prepared_series[inst.symbol] = (s_dates[:cut], s_cl[:cut], s_am[:cut])
            else:
                prepared_series[inst.symbol] = (
                    df["trade_date"].astype(str).tolist(),
                    df["close"].to_numpy(dtype=float),
                    df["amount"].to_numpy(dtype=float),
                )

        if preloaded_bench_df is not None:
            bench_df = _slice_df_until(preloaded_bench_df, end_date)
            if preloaded_prepared_bench is not None:
                b_dates, b_cl = preloaded_prepared_bench
                b_cut = bisect_right(b_dates, end_date)
                prepared_bench: Optional[tuple[list[str], np.ndarray]] = (b_dates[:b_cut], b_cl[:b_cut])
                b_start_cut = bisect_right(b_dates, start_date)
                if b_start_cut > 0 and b_dates[b_start_cut - 1] == start_date:
                    b_start_cut -= 1
                bench_map = {
                    b_dates[k]: float(b_cl[k]) for k in range(b_start_cut, b_cut)
                }
            else:
                prepared_bench = (
                    (bench_df["trade_date"].astype(str).tolist(), bench_df["close"].to_numpy(dtype=float))
                    if not bench_df.empty
                    else None
                )
                bench_map = {
                    str(r["trade_date"]): float(r["close"])
                    for r in bench_df.to_dict("records")
                    if start_date <= str(r["trade_date"]) <= end_date
                }
        else:
            bench_bars_all = self.db.load_daily_bars(BENCHMARK_SYMBOL, start_date=None, end_date=end_date)
            bench_df = (
                pd.DataFrame([b.model_dump() for b in bench_bars_all])
                .sort_values("trade_date")
                .reset_index(drop=True)
                if bench_bars_all
                else pd.DataFrame()
            )
            prepared_bench = (
                (bench_df["trade_date"].astype(str).tolist(), bench_df["close"].to_numpy(dtype=float))
                if not bench_df.empty
                else None
            )
            bench_map = {
                b.trade_date: b.close
                for b in bench_bars_all
                if start_date <= b.trade_date <= end_date
            }

        if preloaded_prepared_series is not None:
            date_sets = set()
            for s_dates, _, _ in prepared_series.values():
                i0 = bisect_right(s_dates, start_date)
                if i0 > 0 and s_dates[i0 - 1] == start_date:
                    i0 -= 1
                date_sets.update(s_dates[i0:])
            all_dates = sorted(date_sets)
        else:
            all_dates = sorted(
                {
                    dt
                    for sym_map in bar_lookup.values()
                    for dt in sym_map.keys()
                    if start_date <= dt <= end_date
                }
            )
        if len(all_dates) < int(min_window_dates):
            raise ValueError(
                f"可用交易日不足（仅 {len(all_dates)} 天，至少需要 {min_window_dates} 个交易日）。请先运行 fetch 更新行情。"
            )

        if initial_state is not None:
            cash = float(initial_state["cash"])
            peak_nav = float(initial_state["peak_nav"])
            kill_switch_active = bool(initial_state["kill_switch_active"])
            cooldown_elapsed = int(initial_state["cooldown_elapsed"])
            positions = copy.deepcopy(initial_state["positions"])
            pending_orders = list(initial_state["pending_orders"])
            pending_signal_date = str(initial_state["pending_signal_date"])
            prev_closes = dict(initial_state["prev_closes"])
            last_known_prices = dict(initial_state["last_known_prices"])
            active_ks_event = initial_state.get("active_ks_event")
            start_equity_base = float(initial_state.get("start_equity", cash + sum(
                int(p.get("shares", 0)) * last_known_prices.get(s, float(p.get("avg_cost", 0.0)))
                for s, p in positions.items()
            )))
        else:
            cash = float(cfg.initial_capital)
            peak_nav = cash
            kill_switch_active = False
            cooldown_elapsed = 0
            positions = {}
            pending_orders = []
            pending_signal_date = ""
            prev_closes = {}
            last_known_prices = {}
            active_ks_event = None
            start_equity_base = cash

        kill_switch_dates: list[str] = []
        kill_switch_events: list[dict] = []
        cooldown_days = int(cfg.risk.kill_switch_cooldown_days)
        inst_map = {inst.symbol: inst for inst in cfg.universe}

        nav_series: list[dict] = []
        trades: list[TradeExecution] = []
        rejected_count = 0
        rejected_orders_detail: list[dict] = []
        skipped_unaffordable_symbols: dict[str, int] = {}
        total_fees = 0.0
        total_traded_notional = 0.0
        total_cash_interest = 0.0
        win_sells = 0
        total_sells = 0

        if initial_state is None:
            prev_closes = {}
            last_known_prices = {}
        bench_base: Optional[float] = None

        for idx, trade_date in enumerate(all_dates):
            # 1. 在 T 日开盘撮合 T-1 日盘后生成的待执行订单
            if pending_orders:
                for order in pending_orders:
                    bar = bar_lookup.get(order.symbol, {}).get(trade_date)
                    if not bar:
                        rejected_count += 1
                        pre_mv = sum(
                            p["shares"] * last_known_prices.get(s, p["avg_cost"])
                            for s, p in positions.items()
                        )
                        rejected_orders_detail.append(
                            {
                                "signal_date": pending_signal_date,
                                "exec_date": trade_date,
                                "symbol": order.symbol,
                                "name": order.name,
                                "side": order.side,
                                "shares": order.shares,
                                "nav": round(cash + pre_mv, 2),
                                "reason": "执行日停牌或缺少行情数据",
                            }
                        )
                        continue
                    exec_open = float(bar["open"])
                    prev_close = prev_closes.get(order.symbol, exec_open)

                    exe = execute_order_with_a_share_rules(
                        order=order,
                        signal_date=pending_signal_date,
                        exec_date=trade_date,
                        exec_open_price=exec_open,
                        prev_close_price=prev_close,
                        available_cash=cash,
                        current_positions=positions,
                        trading_cfg=cfg.trading,
                    )
                    if exe.status == "FILLED":
                        trades.append(exe)
                        total_fees += exe.total_fee
                        total_traded_notional += exe.gross_amount
                        cash += exe.net_cash_flow
                        if exe.side == "BUY":
                            cur = positions.get(exe.symbol)
                            if cur and cur["shares"] > 0:
                                new_sh = cur["shares"] + exe.shares
                                new_cost = (cur["shares"] * cur["avg_cost"] + exe.gross_amount + exe.total_fee) / new_sh
                                cur["shares"] = new_sh
                                cur["avg_cost"] = new_cost
                                cur["last_buy_date"] = trade_date
                            else:
                                positions[exe.symbol] = {
                                    "symbol": exe.symbol,
                                    "name": exe.name,
                                    "asset_type": order.asset_type,
                                    "sector": order.sector,
                                    "shares": exe.shares,
                                    "avg_cost": (exe.gross_amount + exe.total_fee) / exe.shares,
                                    "last_buy_date": trade_date,
                                    "holding_days": 0,
                                }
                        else:
                            cur = positions.get(exe.symbol)
                            if cur:
                                total_sells += 1
                                realized_pnl = exe.net_cash_flow - cur["avg_cost"] * exe.shares
                                if realized_pnl > 0:
                                    win_sells += 1
                                remain = cur["shares"] - exe.shares
                                if remain <= 0:
                                    positions.pop(exe.symbol, None)
                                else:
                                    cur["shares"] = remain
                    else:
                        rejected_count += 1
                        pre_mv = sum(
                            p["shares"] * last_known_prices.get(s, p["avg_cost"])
                            for s, p in positions.items()
                        )
                        rejected_orders_detail.append(
                            {
                                "signal_date": pending_signal_date,
                                "exec_date": trade_date,
                                "symbol": order.symbol,
                                "name": order.name,
                                "side": order.side,
                                "shares": order.shares,
                                "nav": round(cash + pre_mv, 2),
                                "reason": exe.reason,
                            }
                        )

                pending_orders = []
                pending_signal_date = ""

            # 1.5 闲置现金模拟货币基金 ETF 无风险收益按日计息
            daily_interest = 0.0
            if (idx > 0 or initial_state is not None) and cash > 0 and cfg.trading.cash_yield_annual_rate > 0:
                daily_interest = cash * (cfg.trading.cash_yield_annual_rate / 252.0)
                cash += daily_interest
                total_cash_interest += daily_interest

            # 2. 日终收盘盯市（Mark-to-Market）
            for sym, sym_map in bar_lookup.items():
                bar = sym_map.get(trade_date)
                if bar:
                    c_px = float(bar["close"])
                    last_known_prices[sym] = c_px
                    prev_closes[sym] = c_px

            for sym, pos in positions.items():
                pos["holding_days"] = int(pos.get("holding_days", 0)) + 1

            market_value = sum(
                pos["shares"] * last_known_prices.get(sym, pos["avg_cost"])
                for sym, pos in positions.items()
            )
            total_nav = cash + market_value
            if total_nav > peak_nav:
                peak_nav = total_nav
            drawdown = (total_nav - peak_nav) / peak_nav if peak_nav > 0 else 0.0

            # 2.5 熔断冷静期计数与大盘趋势企稳重启（清仓空仓满冷静期，且 000300 站上 MA20 或 MA60）
            if kill_switch_active and cooldown_days > 0 and len(positions) == 0:
                if active_ks_event is not None and active_ks_event["flat_date"] is None:
                    active_ks_event["flat_date"] = trade_date
                cooldown_elapsed += 1
                regime = evaluate_benchmark_regime(bench_df, trade_date, prepared_bench=prepared_bench)
                can_restart, restart_note = risk_gateway.can_restart_after_kill_switch(
                    cooldown_elapsed=cooldown_elapsed,
                    benchmark_above_ma20=bool(regime["above_ma20"]),
                    benchmark_above_ma60=bool(regime["above_ma60"]),
                )
                if can_restart:
                    kill_switch_active = False
                    actual_wait = cooldown_elapsed
                    cooldown_elapsed = 0
                    peak_nav = total_nav  # 重置当前净值为新基准继续运行
                    drawdown = 0.0
                    if active_ks_event is not None:
                        active_ks_event["restart_date"] = trade_date
                        active_ks_event["restart_nav"] = round(total_nav, 2)
                        active_ks_event["actual_wait_days"] = actual_wait
                        active_ks_event["restart_note"] = restart_note
                        active_ks_event = None

            bench_px = bench_map.get(trade_date)
            if bench_px and bench_base is None:
                bench_base = bench_px
            bench_nav = (
                cfg.initial_capital * (bench_px / bench_base)
                if (bench_px and bench_base)
                else (nav_series[-1]["benchmark_nav"] if nav_series else cfg.initial_capital)
            )

            nav_series.append(
                {
                    "trade_date": trade_date,
                    "nav": round(total_nav, 2),
                    "cash": round(cash, 2),
                    "cash_interest": round(daily_interest, 2),
                    "market_value": round(market_value, 2),
                    "drawdown": round(drawdown, 4),
                    "benchmark_nav": round(bench_nav, 2),
                }
            )

            # 3. 盘后生成次日交易日调仓指令（最后一日仅在延续跨折状态时挂下一折首日单）
            if idx < len(all_dates) - 1 or next_date_after_end is not None:
                next_trade_date = (
                    all_dates[idx + 1]
                    if idx < len(all_dates) - 1
                    else str(next_date_after_end)
                )
                allocs, proposed = strategy.generate_targets(
                    as_of_date=trade_date,
                    bars_by_symbol=bars_by_symbol,
                    current_positions=positions,
                    total_equity=total_nav,
                    ai_results=None,  # 历史回测纯量价规则运行（防未来新闻泄漏）
                    benchmark_df=bench_df,
                    prepared_series=prepared_series,
                    prepared_bench=prepared_bench,
                )
                for alloc in allocs:
                    if alloc.reason.startswith("资金不足一手上限，跳过"):
                        key = f"{alloc.symbol}({alloc.name})"
                        skipped_unaffordable_symbols[key] = skipped_unaffordable_symbols.get(key, 0) + 1

                ma10_broken_symbols: set[str] = set()
                for sym, pos in positions.items():
                    if int(pos.get("shares", 0)) <= 0:
                        continue
                    if sym in prepared_series:
                        s_dates, s_closes, _ = prepared_series[sym]
                        broken, _ = is_effective_ma_breakdown(
                            s_closes[: bisect_right(s_dates, trade_date)],
                            ma_window=cfg.trading.stop_loss_ma_window,
                            confirm_days=cfg.trading.stop_loss_ma_confirm_days,
                        )
                        if broken:
                            ma10_broken_symbols.add(sym)
                    else:
                        sym_df = bars_by_symbol.get(sym)
                        if sym_df is not None and not sym_df.empty:
                            sub_df = _slice_df_until(sym_df, trade_date)
                            broken, _ = is_effective_ma_breakdown(
                                sub_df["close"].to_numpy(dtype=float),
                                ma_window=cfg.trading.stop_loss_ma_window,
                                confirm_days=cfg.trading.stop_loss_ma_confirm_days,
                            )
                            if broken:
                                ma10_broken_symbols.add(sym)

                bench_vol_val: Optional[float] = None
                if cfg.risk.vol_targeting_enabled and prepared_bench is not None:
                    b_dates, b_closes = prepared_bench
                    b_cut = bisect_right(b_dates, trade_date)
                    win = int(cfg.risk.vol_target_window)
                    if b_cut >= win + 1:
                        bc = b_closes[b_cut - (win + 1) : b_cut]
                        if not np.any(bc <= 0):
                            brets = np.diff(bc) / bc[:-1]
                            if len(brets) >= 2:
                                bench_vol_val = float(np.std(brets, ddof=1) * math.sqrt(252.0))

                risk_report = risk_gateway.evaluate_and_filter(
                    exec_date=next_trade_date,
                    proposed_orders=proposed,
                    current_positions=positions,
                    latest_prices=last_known_prices,
                    current_cash=cash,
                    peak_nav=peak_nav,
                    kill_switch_already_active=kill_switch_active,
                    ma10_broken_symbols=ma10_broken_symbols,
                    benchmark_df=None if bench_vol_val is not None else bench_df,
                    benchmark_volatility=bench_vol_val,
                    signal_date=trade_date,
                )
                if risk_report.kill_switch_triggered and not kill_switch_active:
                    kill_switch_dates.append(trade_date)
                    active_ks_event = {
                        "trigger_date": trade_date,
                        "trigger_nav": round(total_nav, 2),
                        "trigger_peak_nav": round(peak_nav, 2),
                        "trigger_drawdown": round(drawdown, 4),
                        "flat_date": trade_date if len(positions) == 0 else None,
                        "restart_date": None,
                        "restart_nav": None,
                        "cooldown_days": cooldown_days,
                    }
                    kill_switch_events.append(active_ks_event)
                    cooldown_elapsed = 0

                kill_switch_active = risk_report.kill_switch_active
                pending_orders = list(risk_report.approved_orders)

                # 熔断触发/锁定期间：强制将所有剩余可卖持仓清仓，进入空仓冷静期
                if kill_switch_active and positions:
                    scheduled_sell_shares: dict[str, int] = {}
                    for o in pending_orders:
                        if o.side == "SELL":
                            scheduled_sell_shares[o.symbol] = scheduled_sell_shares.get(o.symbol, 0) + o.shares
                    for sym, pos in positions.items():
                        held = int(pos.get("shares", 0))
                        remain_to_sell = held - scheduled_sell_shares.get(sym, 0)
                        last_buy = str(pos.get("last_buy_date", ""))
                        if remain_to_sell <= 0 or (last_buy and last_buy >= next_trade_date):
                            continue
                        inst = inst_map.get(sym)
                        pending_orders.append(
                            ProposedOrder(
                                symbol=sym,
                                name=inst.name if inst else str(pos.get("name", sym)),
                                asset_type=inst.asset_type if inst else str(pos.get("asset_type", "stock")),  # type: ignore[arg-type]
                                sector=inst.sector if inst else str(pos.get("sector", "未知")),
                                side="SELL",
                                shares=remain_to_sell,
                                limit_pct=inst.limit_pct if inst else 0.10,
                                ref_price=last_known_prices.get(sym, float(pos.get("avg_cost", 0.0))),
                                target_weight=0.0,
                                reason="触发回撤熔断强制清仓",
                                forced_by_risk=True,
                            )
                        )

                pending_signal_date = trade_date

        # 4. 汇总绩效统计
        nav_arr = np.array([r["nav"] for r in nav_series], dtype=float)
        bench_arr = np.array([r["benchmark_nav"] for r in nav_series], dtype=float)
        daily_rets = np.diff(nav_arr) / nav_arr[:-1] if len(nav_arr) > 1 else np.array([0.0])

        final_nav = float(nav_arr[-1])
        total_ret = final_nav / start_equity_base - 1.0
        n_days = len(nav_series)
        years = max(n_days / 252.0, 1.0 / 252.0)
        ann_ret = (1.0 + total_ret) ** (1.0 / years) - 1.0 if (1.0 + total_ret) > 0 else -1.0

        bench_ret = (float(bench_arr[-1]) / float(bench_arr[0]) - 1.0) if bench_arr[0] > 0 else 0.0
        bench_ann_ret = (1.0 + bench_ret) ** (1.0 / years) - 1.0 if (1.0 + bench_ret) > 0 else -1.0

        running_peak = np.maximum.accumulate(nav_arr)
        dd_series = (nav_arr - running_peak) / running_peak
        max_dd = float(np.min(dd_series))

        ann_vol = float(np.std(daily_rets, ddof=1) * math.sqrt(252.0)) if len(daily_rets) > 1 else 0.0
        rf = 0.02
        sharpe = ((ann_ret - rf) / ann_vol) if ann_vol > 1e-8 else 0.0
        win_rate = (win_sells / total_sells) if total_sells > 0 else 0.0
        avg_nav = float(np.mean(nav_arr)) if len(nav_arr) > 0 else start_equity_base
        ann_turnover = (total_traded_notional / avg_nav) / years if (avg_nav > 0 and years > 0) else 0.0

        end_state = {
            "cash": cash,
            "peak_nav": peak_nav,
            "kill_switch_active": kill_switch_active,
            "cooldown_elapsed": cooldown_elapsed,
            "positions": copy.deepcopy(positions),
            "pending_orders": list(pending_orders),
            "pending_signal_date": pending_signal_date,
            "prev_closes": dict(prev_closes),
            "last_known_prices": dict(last_known_prices),
            "active_ks_event": active_ks_event,
            "start_equity": final_nav,
        }

        return BacktestReport(
            start_date=all_dates[0],
            end_date=all_dates[-1],
            trading_days=n_days,
            initial_capital=start_equity_base,
            final_nav=round(final_nav, 2),
            total_return=round(total_ret, 4),
            annualized_return=round(ann_ret, 4),
            benchmark_return=round(bench_ret, 4),
            benchmark_annualized_return=round(bench_ann_ret, 4),
            excess_return=round(total_ret - bench_ret, 4),
            max_drawdown=round(max_dd, 4),
            annualized_volatility=round(ann_vol, 4),
            sharpe_ratio=round(sharpe, 3),
            win_rate=round(win_rate, 4),
            closed_sell_trades=total_sells,
            total_filled_trades=len(trades),
            total_rejected_orders=rejected_count,
            total_fees=round(total_fees, 2),
            annualized_turnover=round(ann_turnover, 4),
            total_traded_notional=round(total_traded_notional, 2),
            total_cash_interest=round(total_cash_interest, 2),
            kill_switch_dates=kill_switch_dates,
            kill_switch_events=kill_switch_events,
            rejected_orders_detail=rejected_orders_detail,
            skipped_unaffordable_symbols=skipped_unaffordable_symbols,
            is_synthetic_data=is_synthetic_any,
            nav_series=nav_series,
            trades=trades,
            final_state=end_state,
        )
