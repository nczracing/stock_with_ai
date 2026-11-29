"""量化动量与趋势轮动策略模块（V4 夏普动量 + 乖离率防追高 + 分层动态持有期）。

设计特点：
1. 严格防未来函数（Look-ahead Bias）：仅使用 `trade_date <= as_of_date` 的收盘及历史数据进行信号计算；
2. 波动率调整动量（夏普动量）：`Score = 区间累计收益率 / 区间日收益率标准差` + 均线趋势过滤（Close > MA20 且 MA20 > MA60）+ 流动性过滤；
3. 正乖离率防追高：最新收盘价相对 20 日均线正乖离率 `BIAS_20 > 7%` 判定为短期超买，禁止追高买入并顺延考察下一位；
4. 标的池分层与动态持有期：
   - 进攻型默认最短持有 5 个交易日，防御型（如红利低波ETF）自动延长至 10 个交易日；
   - 硬止损破位例外：单日收盘跌破成本价 4.5% 或连续有效跌破 10 日均线，不受锁定期限制无条件止损；
   - 单只 ETF 目标仓位上限提升至 50%，最多同时持有 2 只标的（总仓位上限 100%）；
5. 融合 Agnes AI 负面风险一票否决制：仅 `risk_score >= 7` 触发禁止买入或清仓，绝不因利好新闻加权。
"""

from __future__ import annotations

import logging
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from core.config_manager import AppConfig, TradingConfig
from core.models import AgnesAnalysisResult, Instrument, ProposedOrder, TargetAllocation

logger = logging.getLogger(__name__)


def _floor_lot(shares: float, lot_size: int = 100) -> int:
    if shares <= 0:
        return 0
    return int(shares // lot_size) * lot_size


def is_defensive_symbol(
    symbol: str,
    inst: Optional[Instrument],
    trading_cfg: TradingConfig,
) -> bool:
    """判断标的是否属于防御型分层（受防御标的列表或 Instrument.tier 标识控制）。"""
    if symbol in set(trading_cfg.defensive_symbols):
        return True
    return bool(inst is not None and inst.tier == "defensive")


def is_effective_ma_breakdown(
    closes: np.ndarray,
    ma_window: int = 10,
    confirm_days: int = 2,
) -> tuple[bool, Optional[float]]:
    """判断是否有效跌破均线（连续 `confirm_days` 个交易日收盘低于当日 MA_N）。"""
    if len(closes) < ma_window + confirm_days - 1 or ma_window <= 0 or confirm_days <= 0:
        return False, None
    latest_ma = float(np.mean(closes[-ma_window:]))
    broken = True
    n = len(closes)
    for offset in range(confirm_days):
        end_idx = n - offset
        start_idx = end_idx - ma_window
        ma_at_day = float(np.mean(closes[start_idx:end_idx]))
        if float(closes[end_idx - 1]) >= ma_at_day:
            broken = False
            break
    return broken, latest_ma


def evaluate_benchmark_regime(
    benchmark_df: Optional[pd.DataFrame],
    as_of_date: str,
) -> dict[str, object]:
    """基于沪深300（000300）截至 as_of_date 的日线数据判断牛熊环境（防未来函数）。

    - `is_bull`: 收盘价站稳 MA60 上方（若基准历史不足 60 日则默认 True）；
    - `above_ma20` / `above_ma60`: 分别指示收盘价是否站上 MA20 / MA60；
    - `restart_trend_ok`: 满足站上 MA20 或 MA60（用于熔断冷静期满后的重启前置过滤）。
    """
    if benchmark_df is None or benchmark_df.empty:
        return {
            "close": None,
            "ma20": None,
            "ma60": None,
            "above_ma20": True,
            "above_ma60": True,
            "is_bull": True,
            "restart_trend_ok": True,
        }

    df = benchmark_df[benchmark_df["trade_date"] <= as_of_date]
    if df.empty:
        return {
            "close": None,
            "ma20": None,
            "ma60": None,
            "above_ma20": True,
            "above_ma60": True,
            "is_bull": True,
            "restart_trend_ok": True,
        }

    closes = df["close"].to_numpy(dtype=float)
    close = float(closes[-1])
    ma20 = float(np.mean(closes[-20:])) if len(closes) >= 20 else None
    ma60 = float(np.mean(closes[-60:])) if len(closes) >= 60 else None
    above_ma20 = bool(ma20 is not None and close > ma20)
    above_ma60 = bool(ma60 is not None and close > ma60)
    is_bull = True if ma60 is None else (close >= ma60)
    restart_trend_ok = True if (ma20 is None and ma60 is None) else (above_ma20 or above_ma60)
    return {
        "close": close,
        "ma20": ma20,
        "ma60": ma60,
        "above_ma20": above_ma20,
        "above_ma60": above_ma60,
        "is_bull": is_bull,
        "restart_trend_ok": restart_trend_ok,
    }


class MomentumRotationStrategy:
    """日线波段动量趋势轮动策略（V4 夏普动量 + 乖离率过滤 + 动态持有期版）。"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def generate_targets(
        self,
        as_of_date: str,
        bars_by_symbol: Mapping[str, pd.DataFrame],
        current_positions: Mapping[str, dict],
        total_equity: float,
        ai_results: Optional[Mapping[str, AgnesAnalysisResult]] = None,
        benchmark_df: Optional[pd.DataFrame] = None,
    ) -> tuple[list[TargetAllocation], list[ProposedOrder]]:
        """基于 T 日及之前数据生成 T+1 日待执行调仓意图。"""
        trading_cfg = self.config.trading
        risk_cfg = self.config.risk
        ai_map = ai_results or {}
        enabled_instruments: dict[str, Instrument] = {
            inst.symbol: inst for inst in self.config.universe if inst.enabled
        }

        regime = evaluate_benchmark_regime(benchmark_df, as_of_date)
        is_bull = bool(regime["is_bull"])
        bear_defensive_set = set(trading_cfg.defensive_symbols)

        scored_candidates: list[dict] = []
        latest_prices: dict[str, float] = {}

        for sym, inst in enabled_instruments.items():
            raw_df = bars_by_symbol.get(sym)
            if raw_df is None or raw_df.empty:
                continue

            # 严格截断至 as_of_date，杜绝任何未来函数泄漏
            df = raw_df[raw_df["trade_date"] <= as_of_date]
            if len(df) < 62:
                continue

            closes = df["close"].to_numpy(dtype=float)
            amounts = df["amount"].to_numpy(dtype=float)
            ref_price = float(closes[-1])
            latest_prices[sym] = ref_price
            if ref_price <= 0:
                continue

            # 流动性过滤：近 20 日日均成交额
            avg_amount_20 = float(np.mean(amounts[-20:]))
            liquid_ok = avg_amount_20 >= trading_cfg.min_daily_turnover

            # 单手（100 股）资金上限前置校验
            cap_pct = (
                risk_cfg.max_single_stock_pct
                if inst.asset_type == "stock"
                else risk_cfg.max_sector_etf_pct
            )
            max_pos_budget = total_equity * cap_pct
            min_lot_cost = ref_price * 100.0 * (1.0 + trading_cfg.slippage_bps / 10000.0)
            lot_affordable = (total_equity > 0.0) and (min_lot_cost <= max_pos_budget)
            if not lot_affordable:
                logger.debug(
                    "[%s] %s(%s) 资金不足一手上限，跳过（1手约¥%.2f > 单票上限¥%.2f）",
                    as_of_date,
                    sym,
                    inst.name,
                    min_lot_cost,
                    max_pos_budget,
                )

            # 夏普动量：20 日区间累计收益率 / 区间日收益率标准差 + 均线趋势过滤
            mom20 = float(closes[-1] / closes[-21] - 1.0)
            rets_20 = np.diff(closes[-21:]) / closes[-21:-1]
            daily_std_20 = max(float(np.std(rets_20, ddof=1)), 1e-4)
            sharpe_momentum = mom20 / daily_std_20

            ma20 = float(np.mean(closes[-20:]))
            ma60 = float(np.mean(closes[-60:]))
            bias_20 = ((ref_price - ma20) / ma20) if ma20 > 0 else 0.0
            overbought_blocked = bias_20 > trading_cfg.max_bias_20_pct
            trend_ok = (ref_price > ma20) and (ma20 > ma60) and (mom20 > 0.0)

            ma10_broken, ma10 = is_effective_ma_breakdown(
                closes,
                ma_window=trading_cfg.stop_loss_ma_window,
                confirm_days=trading_cfg.stop_loss_ma_confirm_days,
            )

            quant_score = sharpe_momentum if (liquid_ok and trend_ok) else 0.0

            pos_info = current_positions.get(sym)
            cur_shares = int(pos_info.get("shares", 0)) if pos_info else 0
            holding_days = int(pos_info.get("holding_days", 0)) if pos_info else 0
            avg_cost = float(pos_info.get("avg_cost", 0.0)) if pos_info else 0.0
            pnl_pct = (ref_price / avg_cost - 1.0) if (cur_shares > 0 and avg_cost > 0) else 0.0

            # Agnes AI 仅作为负面风险一票否决过滤器（risk_score >= 7 触发，不因利好吹票加权）
            ai_res = ai_map.get(sym)
            vetoed = bool(ai_res and (ai_res.risk_score >= 7 or ai_res.veto))
            adj_factor = 1.0
            conflict = bool(ai_res and ai_res.narrative_conflict)

            cost_stop_hit = (
                cur_shares > 0
                and avg_cost > 0
                and pnl_pct <= risk_cfg.single_position_stop_loss_pct
            )
            early_stop_hit = cur_shares > 0 and (cost_stop_hit or ma10_broken)

            is_defensive = is_defensive_symbol(sym, inst, trading_cfg)
            eff_min_hold = (
                trading_cfg.defensive_min_holding_days
                if is_defensive
                else trading_cfg.min_holding_days
            )
            is_hold_locked = (
                cur_shares > 0
                and (not vetoed)
                and (not early_stop_hit)
                and (holding_days < eff_min_hold)
            )

            if early_stop_hit or vetoed:
                quant_score = 0.0

            scored_candidates.append(
                {
                    "inst": inst,
                    "ref_price": ref_price,
                    "quant_score": quant_score,
                    "daily_std_20": daily_std_20,
                    "bias_20": bias_20,
                    "overbought_blocked": overbought_blocked,
                    "vetoed": vetoed,
                    "conflict": conflict,
                    "adj_factor": adj_factor,
                    "cur_shares": cur_shares,
                    "holding_days": holding_days,
                    "eff_min_hold": eff_min_hold,
                    "is_defensive": is_defensive,
                    "is_hold_locked": is_hold_locked,
                    "cost_stop_hit": cost_stop_hit,
                    "ma10_broken": ma10_broken,
                    "ma10": ma10,
                    "early_stop_hit": early_stop_hit,
                    "pnl_pct": pnl_pct,
                    "mom20": mom20,
                    "liquid_ok": liquid_ok,
                    "trend_ok": trend_ok,
                    "lot_affordable": lot_affordable,
                    "min_lot_cost": min_lot_cost,
                    "max_pos_budget": max_pos_budget,
                    "ai_mode": ai_res.mode if ai_res else "degraded_quant_only",
                    "ai_risk_score": ai_res.risk_score if ai_res else 0,
                    "ai_event_type": ai_res.event_type if ai_res else "无重大风险",
                    "veto_reasons": ai_res.veto_reasons if ai_res else [],
                }
            )

        # 锁定中的持仓优先占用仓位名额（未满 5日/防御10日 且未触发硬止损/MA10破位/AI否决）
        cand_map = {c["inst"].symbol: c for c in scored_candidates}
        locked_holdings: list[dict] = [c for c in scored_candidates if c["is_hold_locked"]]
        locked_symbols = {c["inst"].symbol for c in locked_holdings}
        open_slots = max(0, trading_cfg.max_positions - len(locked_holdings))

        # 选出未遭一票否决、未触发止损破位、未超买（仅新开仓禁止追高）、符合牛熊与一手门槛的前 N 名候选
        eligible = [
            c
            for c in scored_candidates
            if not c["vetoed"]
            and not c["early_stop_hit"]
            and c["inst"].symbol not in locked_symbols
            and c["lot_affordable"]
            and c["quant_score"] > 0
            and (is_bull or c["inst"].symbol in bear_defensive_set)
            and (c["cur_shares"] > 0 or not c["overbought_blocked"])
        ]
        eligible.sort(key=lambda x: x["quant_score"], reverse=True)
        selected_new = eligible[:open_slots]
        selected_symbols = {c["inst"].symbol for c in selected_new}

        full_budget = max(0.0, 1.0 - risk_cfg.min_cash_buffer_pct)
        investable_budget = (
            full_budget if is_bull else min(full_budget, trading_cfg.bear_market_max_exposure)
        )

        target_weights: dict[str, float] = {}
        locked_weight_sum = 0.0
        for c in locked_holdings:
            sym = c["inst"].symbol
            cur_w = (c["cur_shares"] * c["ref_price"] / total_equity) if total_equity > 0 else 0.0
            target_weights[sym] = cur_w
            locked_weight_sum += cur_w

        remaining_budget = max(0.0, investable_budget - locked_weight_sum)
        inv_vols = {c["inst"].symbol: (1.0 / c["daily_std_20"]) for c in selected_new}
        total_inv_vol = sum(inv_vols.values())

        new_weights: dict[str, float] = {}
        for c in selected_new:
            sym = c["inst"].symbol
            base_w = remaining_budget * (inv_vols[sym] / total_inv_vol) if total_inv_vol > 0 else 0.0
            cur_w = (c["cur_shares"] * c["ref_price"] / total_equity) if total_equity > 0 else 0.0

            # 已持仓若短期超买（BIAS_20 > 7%），禁止加仓但允许继续持有
            if c["cur_shares"] > 0 and c["overbought_blocked"]:
                final_w = min(base_w, cur_w)
            else:
                final_w = base_w

            cap = risk_cfg.max_single_stock_pct if c["inst"].asset_type == "stock" else risk_cfg.max_sector_etf_pct
            new_weights[sym] = min(cap, max(0.0, final_w))

        total_new_w = sum(new_weights.values())
        if total_new_w > remaining_budget and total_new_w > 0:
            scale = remaining_budget / total_new_w
            new_weights = {k: v * scale for k, v in new_weights.items()}

        target_weights.update(new_weights)

        allocations: list[TargetAllocation] = []
        for c in scored_candidates:
            inst: Instrument = c["inst"]
            sym = inst.symbol
            tw = target_weights.get(sym, 0.0)
            filter_reason = ""

            if c["vetoed"]:
                reason = (
                    f"Agnes一票否决(risk_score={c['ai_risk_score']},"
                    f"{c['ai_event_type']}:{','.join(c['veto_reasons']) or '重大风险'})"
                )
                filter_reason = f"{sym}({inst.name})触发Agnes一票否决(risk_score={c['ai_risk_score']},{c['ai_event_type']})"
            elif c["cost_stop_hit"]:
                reason = f"硬止损触发(浮亏{c['pnl_pct']*100:.2f}%<={risk_cfg.single_position_stop_loss_pct*100:.1f}%)"
                filter_reason = f"{sym}({inst.name})成本止损({c['pnl_pct']*100:.2f}%)"
            elif c["ma10_broken"] and c["cur_shares"] > 0:
                ma10_val = c["ma10"] or 0.0
                reason = f"有效跌破{trading_cfg.stop_loss_ma_window}日均线止损(收盘{c['ref_price']:.3f}<MA{trading_cfg.stop_loss_ma_window}:{ma10_val:.3f})"
                filter_reason = f"{sym}({inst.name})跌破MA{trading_cfg.stop_loss_ma_window}止损"
            elif c["is_hold_locked"]:
                tier_tag = "防御10日" if c["is_defensive"] else "进攻5日"
                reason = f"持仓锁定期({tier_tag}，已持{c['holding_days']}/{c['eff_min_hold']}日)"
            elif not c["lot_affordable"]:
                reason = (
                    f"资金不足一手上限，跳过(1手约¥{c['min_lot_cost']:,.0f}>单票上限¥{c['max_pos_budget']:,.0f})"
                )
            elif not is_bull and sym not in bear_defensive_set:
                reason = (
                    f"大盘弱势过滤(000300<MA60，总仓位上限{trading_cfg.bear_market_max_exposure*100:.0f}%，仅保留防御标的)"
                )
            elif not c["liquid_ok"]:
                reason = "流动性不足(低于日均成交额门槛)"
            elif not c["trend_ok"]:
                reason = "均线/动量未达趋势过滤条件"
            elif c["overbought_blocked"] and c["cur_shares"] == 0:
                reason = (
                    f"BIAS_20={c['bias_20']*100:.1f}%>{trading_cfg.max_bias_20_pct*100:.1f}%短期超买禁止追高"
                )
                filter_reason = f"{sym}({inst.name})BIAS_20={c['bias_20']*100:.1f}%超买禁追高"
            elif tw > 0 and sym in selected_symbols:
                regime_tag = "牛市夏普" if is_bull else "熊市防御"
                tier_tag = "防御" if c["is_defensive"] else "进攻"
                ob_note = ",超买禁加" if c["overbought_blocked"] else ""
                if c["overbought_blocked"]:
                    filter_reason = f"{sym}({inst.name})BIAS_20={c['bias_20']*100:.1f}%超买禁加仓"
                reason = (
                    f"夏普动量入选[{regime_tag}/{tier_tag}](Score={c['quant_score']:.2f},"
                    f"20日{c['mom20']*100:+.1f}%,BIAS={c['bias_20']*100:+.1f}%{ob_note})"
                )
            else:
                reason = "夏普动量排名未进入前N池"

            allocations.append(
                TargetAllocation(
                    symbol=sym,
                    name=inst.name,
                    asset_type=inst.asset_type,
                    sector=inst.sector,
                    quant_score=round(c["quant_score"], 4),
                    base_weight=round(tw, 4),
                    ai_adjustment_factor=1.0,
                    final_target_weight=round(tw, 4),
                    ref_price=c["ref_price"],
                    bias_20=round(c["bias_20"], 4),
                    filter_reason=filter_reason,
                    vetoed=c["vetoed"],
                    narrative_conflict=c["conflict"],
                    holding_days=c["holding_days"],
                    reason=reason,
                )
            )

        # 生成先卖后买的建议调仓单（落实分层最短持有期 + 硬止损/破位/AI否决提前离场 + 调仓死区）
        sell_orders: list[ProposedOrder] = []
        buy_orders: list[ProposedOrder] = []
        alloc_map = {a.symbol: a for a in allocations}
        rebalance_buffer = float(trading_cfg.rebalance_buffer_pct)
        forced_exit_symbols: set[str] = set()

        # 1. 现有持仓减仓或清仓
        for sym, pos in current_positions.items():
            cur_shares = int(pos.get("shares", 0))
            if cur_shares <= 0:
                continue
            inst = enabled_instruments.get(sym)
            if not inst:
                continue
            ref_price = latest_prices.get(sym, float(pos.get("avg_cost", 0.0)))
            if ref_price <= 0:
                continue

            cand = cand_map.get(sym)
            ai_res = ai_map.get(sym)
            vetoed = bool(cand["vetoed"]) if cand else bool(ai_res and (ai_res.risk_score >= 7 or ai_res.veto))
            early_stop_hit = bool(cand["early_stop_hit"]) if cand else False
            if not cand:
                avg_cost = float(pos.get("avg_cost", 0.0))
                if avg_cost > 0 and (ref_price / avg_cost - 1.0) <= risk_cfg.single_position_stop_loss_pct:
                    early_stop_hit = True
                raw_df = bars_by_symbol.get(sym)
                if raw_df is not None and not raw_df.empty:
                    sub_df = raw_df[raw_df["trade_date"] <= as_of_date]
                    ma_broken, _ = is_effective_ma_breakdown(
                        sub_df["close"].to_numpy(dtype=float),
                        ma_window=trading_cfg.stop_loss_ma_window,
                        confirm_days=trading_cfg.stop_loss_ma_confirm_days,
                    )
                    if ma_broken:
                        early_stop_hit = True

            if early_stop_hit or vetoed:
                forced_exit_symbols.add(sym)
                sell_reason = (
                    alloc_map[sym].reason
                    if sym in alloc_map
                    else ("Agnes一票否决清仓" if vetoed else "触发硬止损/破位提前离场")
                )
                sell_orders.append(
                    ProposedOrder(
                        symbol=sym,
                        name=inst.name,
                        asset_type=inst.asset_type,
                        sector=inst.sector,
                        side="SELL",
                        shares=cur_shares,
                        limit_pct=inst.limit_pct,
                        ref_price=ref_price,
                        target_weight=0.0,
                        reason=sell_reason,
                        forced_by_risk=early_stop_hit,
                    )
                )
                continue

            holding_days = int(pos.get("holding_days", 0))
            eff_min_hold = (
                trading_cfg.defensive_min_holding_days
                if is_defensive_symbol(sym, inst, trading_cfg)
                else trading_cfg.min_holding_days
            )
            if holding_days < eff_min_hold:
                continue

            tw = target_weights.get(sym, 0.0)
            cur_weight = (cur_shares * ref_price / total_equity) if total_equity > 0 else 0.0

            # 调仓死区阈值：非清仓且偏离幅度未超 rebalance_buffer_pct 时跳过微调
            if tw > 0.0 and abs(cur_weight - tw) < rebalance_buffer:
                continue

            target_shares = _floor_lot((total_equity * tw) / ref_price) if tw > 0 else 0
            if target_shares < cur_shares:
                sell_shares = cur_shares if target_shares == 0 else _floor_lot(cur_shares - target_shares)
                if sell_shares > 0:
                    sell_orders.append(
                        ProposedOrder(
                            symbol=sym,
                            name=inst.name,
                            asset_type=inst.asset_type,
                            sector=inst.sector,
                            side="SELL",
                            shares=sell_shares,
                            limit_pct=inst.limit_pct,
                            ref_price=ref_price,
                            target_weight=tw,
                            reason=alloc_map[sym].reason if sym in alloc_map else "轮动调出",
                        )
                    )

        # 2. 新开仓或加仓
        for sym, tw in target_weights.items():
            if tw <= 0 or sym in forced_exit_symbols:
                continue
            cand = cand_map.get(sym)
            if cand and (cand["vetoed"] or cand["early_stop_hit"] or cand["is_hold_locked"]):
                continue
            inst = enabled_instruments[sym]
            ref_price = latest_prices.get(sym, 0.0)
            if ref_price <= 0:
                continue
            cur_shares = int(current_positions.get(sym, {}).get("shares", 0))
            if cand and cand["overbought_blocked"]:
                continue
            cur_weight = (cur_shares * ref_price / total_equity) if total_equity > 0 else 0.0

            # 调仓死区阈值：目标仓位与当前实际仓位偏离不超过 rebalance_buffer_pct 时跳过买入微调
            if abs(tw - cur_weight) < rebalance_buffer:
                continue

            target_shares = _floor_lot((total_equity * tw) / ref_price)
            delta = _floor_lot(target_shares - cur_shares)
            if delta >= 100:
                buy_orders.append(
                    ProposedOrder(
                        symbol=sym,
                        name=inst.name,
                        asset_type=inst.asset_type,
                        sector=inst.sector,
                        side="BUY",
                        shares=delta,
                        limit_pct=inst.limit_pct,
                        ref_price=ref_price,
                        target_weight=tw,
                        reason=alloc_map[sym].reason if sym in alloc_map else "夏普动量轮动买入",
                    )
                )

        return allocations, sell_orders + buy_orders
