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

import contextlib
import contextvars
import logging
import math
from bisect import bisect_right
from typing import Iterator, Mapping, Optional

import numpy as np
import pandas as pd

from core.config_manager import AppConfig, TradingConfig
from core.models import AgnesAnalysisResult, Instrument, ProposedOrder, TargetAllocation
from features.quant_factors import compute_conservative_sharpe_momentum

logger = logging.getLogger(__name__)


class CausalBacktestCache:
    """Walk-Forward 专用只读因果指标缓存（严格保证条目仅读取 `<= as_of_date` 切片）。"""

    def __init__(
        self,
        prepared_series: Optional[Mapping[str, tuple[list[str], np.ndarray, np.ndarray]]] = None,
        prepared_bench: Optional[tuple[list[str], np.ndarray]] = None,
    ) -> None:
        self.symbol_features: dict[tuple[str, int], tuple[float, float, float, float, float, float]] = {}
        self.ma_break_sym: dict[tuple[str, int, int, int], tuple[bool, Optional[float]]] = {}
        self.ma_break: dict[tuple[int, int, int, int], tuple[bool, Optional[float]]] = {}
        self.bench_regime: dict[int, dict[str, object]] = {}
        self.bench_vol: dict[tuple[int, int], float] = {}
        self.series_bases: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.bench_base: Optional[np.ndarray] = None
        self._pinned_bases: dict[int, object] = {}
        if prepared_series:
            for sym, (_, s_cl, s_am) in prepared_series.items():
                b_cl = s_cl.base if isinstance(s_cl.base, np.ndarray) else s_cl
                b_am = s_am.base if isinstance(s_am.base, np.ndarray) else s_am
                self.series_bases[sym] = (b_cl, b_am)
                self._pinned_bases[id(b_cl)] = b_cl
                self._pinned_bases[id(b_am)] = b_am
        if prepared_bench:
            b_bc = prepared_bench[1].base if isinstance(prepared_bench[1].base, np.ndarray) else prepared_bench[1]
            self.bench_base = b_bc
            self._pinned_bases[id(b_bc)] = b_bc

    def pin_array(self, arr: np.ndarray) -> int:
        base = arr.base if isinstance(arr.base, np.ndarray) else arr
        bid = id(base)
        if bid not in self._pinned_bases:
            self._pinned_bases[bid] = base
        return int(arr.ctypes.data)


_ACTIVE_CAUSAL_CACHE: contextvars.ContextVar[Optional[CausalBacktestCache]] = contextvars.ContextVar(
    "active_causal_backtest_cache",
    default=None,
)


@contextlib.contextmanager
def use_causal_indicator_cache(
    prepared_series: Optional[Mapping[str, tuple[list[str], np.ndarray, np.ndarray]]] = None,
    prepared_bench: Optional[tuple[list[str], np.ndarray]] = None,
) -> Iterator[CausalBacktestCache]:
    """在作用域内启用因果指标缓存，退出时自动释放，绝不污染常规回测或实盘。"""
    cache = CausalBacktestCache(prepared_series=prepared_series, prepared_bench=prepared_bench)
    token = _ACTIVE_CAUSAL_CACHE.set(cache)
    try:
        yield cache
    finally:
        cache.symbol_features.clear()
        cache.ma_break_sym.clear()
        cache.ma_break.clear()
        cache.bench_regime.clear()
        cache.bench_vol.clear()
        cache.series_bases.clear()
        cache.bench_base = None
        cache._pinned_bases.clear()
        _ACTIVE_CAUSAL_CACHE.reset(token)


MIN_ENTRY_SHARPE_CONVICTION = 1.50
TRAILING_PROFIT_ACTIVATE_PCT = 0.08
TRAILING_PROFIT_DRAWDOWN_PCT = -0.05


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


def estimate_roundtrip_friction_rate(
    sell_asset_type: str,
    buy_asset_type: str,
    trading_cfg: TradingConfig,
    position_notional: float = 50_000.0,
) -> float:
    """估算一次「卖出旧持仓 + 买入新标的」的双边摩擦成本比例。"""
    notional = max(float(position_notional), 1.0)
    slip = float(trading_cfg.slippage_bps) / 10000.0
    sell_comm = max(float(trading_cfg.commission_rate), float(trading_cfg.min_commission) / notional)
    buy_comm = max(float(trading_cfg.commission_rate), float(trading_cfg.min_commission) / notional)
    sell_stamp = float(trading_cfg.stamp_duty_rate) if sell_asset_type == "stock" else 0.0
    sell_trans = float(trading_cfg.transfer_fee_rate) if sell_asset_type == "stock" else 0.0
    buy_trans = float(trading_cfg.transfer_fee_rate) if buy_asset_type == "stock" else 0.0
    return (slip + sell_comm + sell_stamp + sell_trans) + (slip + buy_comm + buy_trans)


def evaluate_switch_advantage(
    incumbent: Mapping[str, object],
    challenger: Mapping[str, object],
    trading_cfg: TradingConfig,
    total_equity: float,
) -> tuple[bool, float, float]:
    """判断候选标的相对当前持仓的预期动量优势是否显著覆盖换仓摩擦成本。

    返回 `(should_switch, expected_advantage, required_threshold)`：
    - `expected_advantage`: 按评估窗口折算后的预期动量收益差；
    - `required_threshold`: `switch_cost_multiplier * roundtrip_friction`（默认 2.5 倍双边预估摩擦）。
    """
    inc_score = float(incumbent.get("quant_score", 0.0))  # type: ignore[arg-type]
    chg_score = float(challenger.get("quant_score", 0.0))  # type: ignore[arg-type]
    score_diff = chg_score - inc_score

    inc_inst = incumbent["inst"]
    chg_inst = challenger["inst"]
    pos_notional = max(float(total_equity) / max(int(trading_cfg.max_positions), 1), 10_000.0)
    roundtrip_cost = estimate_roundtrip_friction_rate(
        sell_asset_type=inc_inst.asset_type,  # type: ignore[attr-defined]
        buy_asset_type=chg_inst.asset_type,  # type: ignore[attr-defined]
        trading_cfg=trading_cfg,
        position_notional=pos_notional,
    )
    multiplier = float(trading_cfg.switch_cost_multiplier)
    required_threshold = multiplier * roundtrip_cost

    if score_diff <= 0.0:
        return False, 0.0, required_threshold

    inc_std = float(incumbent.get("daily_std_20", 0.015))  # type: ignore[arg-type]
    chg_std = float(challenger.get("daily_std_20", 0.015))  # type: ignore[arg-type]
    ref_std = max(0.5 * (inc_std + chg_std), 1e-4)
    horizon_ratio = min(1.0, max(1, int(trading_cfg.switch_eval_horizon_days)) / 20.0)
    expected_advantage = score_diff * ref_std * horizon_ratio
    if multiplier <= 0.0:
        return True, expected_advantage, 0.0
    return expected_advantage > required_threshold, expected_advantage, required_threshold


def is_effective_ma_breakdown(
    closes: np.ndarray,
    ma_window: int = 10,
    confirm_days: int = 2,
) -> tuple[bool, Optional[float]]:
    """判断是否有效跌破均线（连续 `confirm_days` 个交易日收盘低于当日 MA_N）。"""
    n = len(closes)
    if n < ma_window + confirm_days - 1 or ma_window <= 0 or confirm_days <= 0:
        return False, None
    cache = _ACTIVE_CAUSAL_CACHE.get()
    if cache is not None:
        key = (cache.pin_array(closes), n, ma_window, confirm_days)
        cached = cache.ma_break.get(key)
        if cached is not None:
            return cached
    latest_ma = float(np.mean(closes[-ma_window:]))
    broken = True
    for offset in range(confirm_days):
        end_idx = n - offset
        start_idx = end_idx - ma_window
        ma_at_day = float(np.mean(closes[start_idx:end_idx]))
        if float(closes[end_idx - 1]) >= ma_at_day:
            broken = False
            break
    res = (broken, latest_ma)
    if cache is not None:
        cache.ma_break[key] = res
    return res


def _slice_df_until(df: pd.DataFrame, as_of_date: str) -> pd.DataFrame:
    """严格截断 DataFrame 至 `trade_date <= as_of_date`（有序序列走 O(log N) 二分切片）。"""
    if df.empty:
        return df
    col = df["trade_date"]
    if col.is_monotonic_increasing:
        end_idx = int(col.searchsorted(as_of_date, side="right"))
        return df.iloc[:end_idx]
    return df[col <= as_of_date]


def evaluate_benchmark_regime(
    benchmark_df: Optional[pd.DataFrame],
    as_of_date: str,
    prepared_bench: Optional[tuple[list[str], np.ndarray]] = None,
) -> dict[str, object]:
    """基于沪深300（000300）截至 as_of_date 的日线数据判断牛熊环境（防未来函数）。

    - `is_bull`: 收盘价站稳 MA60 上方（若基准历史不足 60 日则默认 True）；
    - `above_ma20` / `above_ma60`: 分别指示收盘价是否站上 MA20 / MA60；
    - `restart_trend_ok`: 满足站上 MA20 或 MA60（用于熔断冷静期满后的重启前置过滤）。
    """
    if prepared_bench is not None:
        b_dates, b_closes = prepared_bench
        end_idx = bisect_right(b_dates, as_of_date)
        cache = _ACTIVE_CAUSAL_CACHE.get()
        if (
            cache is not None
            and cache.bench_base is not None
            and (b_closes is cache.bench_base or b_closes.base is cache.bench_base)
        ):
            cached_regime = cache.bench_regime.get(end_idx)
            if cached_regime is not None:
                return cached_regime
            closes = b_closes[:end_idx]
        else:
            closes = b_closes[:end_idx]
    else:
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

        df = _slice_df_until(benchmark_df, as_of_date)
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

    if len(closes) == 0:
        return {
            "close": None,
            "ma20": None,
            "ma60": None,
            "above_ma20": True,
            "above_ma60": True,
            "is_bull": True,
            "restart_trend_ok": True,
        }

    close = float(closes[-1])
    ma20 = float(np.mean(closes[-20:])) if len(closes) >= 20 else None
    ma60 = float(np.mean(closes[-60:])) if len(closes) >= 60 else None
    above_ma20 = bool(ma20 is not None and close > ma20)
    above_ma60 = bool(ma60 is not None and close > ma60)
    is_bull = True if ma60 is None else (close >= ma60)
    restart_trend_ok = True if (ma20 is None and ma60 is None) else (above_ma20 or above_ma60)
    res = {
        "close": close,
        "ma20": ma20,
        "ma60": ma60,
        "above_ma20": above_ma20,
        "above_ma60": above_ma60,
        "is_bull": is_bull,
        "restart_trend_ok": restart_trend_ok,
    }
    if prepared_bench is not None:
        cache = _ACTIVE_CAUSAL_CACHE.get()
        if (
            cache is not None
            and cache.bench_base is not None
            and (b_closes is cache.bench_base or b_closes.base is cache.bench_base)
        ):
            cache.bench_regime[end_idx] = res
    return res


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
        prepared_series: Optional[Mapping[str, tuple[list[str], np.ndarray, np.ndarray]]] = None,
        prepared_bench: Optional[tuple[list[str], np.ndarray]] = None,
    ) -> tuple[list[TargetAllocation], list[ProposedOrder]]:
        """基于 T 日及之前数据生成 T+1 日待执行调仓意图。"""
        trading_cfg = self.config.trading
        risk_cfg = self.config.risk
        ai_map = ai_results or {}
        enabled_instruments: dict[str, Instrument] = {
            inst.symbol: inst for inst in self.config.universe if inst.enabled
        }

        regime = evaluate_benchmark_regime(benchmark_df, as_of_date, prepared_bench=prepared_bench)
        is_bull = bool(regime["is_bull"])
        bench_entry_ok = True if regime["ma20"] is None else bool(regime["above_ma20"])
        bear_defensive_set = set(trading_cfg.defensive_symbols)

        scored_candidates: list[dict] = []
        latest_prices: dict[str, float] = {}

        cache = _ACTIVE_CAUSAL_CACHE.get()
        stop_win = int(trading_cfg.stop_loss_ma_window)
        stop_conf = int(trading_cfg.stop_loss_ma_confirm_days)
        for sym, inst in enabled_instruments.items():
            sym_reg = False
            if prepared_series is not None and sym in prepared_series:
                s_dates, s_closes, s_amounts = prepared_series[sym]
                end_idx = bisect_right(s_dates, as_of_date)
                if end_idx < 62:
                    continue
                closes = s_closes[:end_idx]
                amounts = s_amounts[:end_idx]
                if cache is not None:
                    reg = cache.series_bases.get(sym)
                    if reg is not None and (s_closes is reg[0] or s_closes.base is reg[0]) and (s_amounts is reg[1] or s_amounts.base is reg[1]):
                        sym_reg = True
            else:
                raw_df = bars_by_symbol.get(sym)
                if raw_df is None or raw_df.empty:
                    continue

                # 严格截断至 as_of_date，杜绝任何未来函数泄漏
                df = _slice_df_until(raw_df, as_of_date)
                if len(df) < 62:
                    continue

                closes = df["close"].to_numpy(dtype=float)
                amounts = df["amount"].to_numpy(dtype=float)
            ref_price = float(closes[-1])
            latest_prices[sym] = ref_price
            if ref_price <= 0:
                continue

            # 单手（100 股）资金上限前置校验
            cap_pct = (
                risk_cfg.max_single_stock_pct
                if inst.asset_type == "stock"
                else risk_cfg.max_sector_etf_pct
            )
            max_pos_budget = total_equity * cap_pct
            min_lot_cost = ref_price * 100.0 * (1.0 + trading_cfg.slippage_bps / 10000.0)
            lot_affordable = (total_equity > 0.0) and (min_lot_cost <= max_pos_budget)
            if not lot_affordable and logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "[%s] %s(%s) 资金不足一手上限，跳过（1手约¥%.2f > 单票上限¥%.2f）",
                    as_of_date,
                    sym,
                    inst.name,
                    min_lot_cost,
                    max_pos_budget,
                )

            if sym_reg and cache is not None:
                fkey = (sym, end_idx)
                cached_feat = cache.symbol_features.get(fkey)
                if cached_feat is not None:
                    avg_amount_20, mom20, daily_std_20, sharpe_momentum, ma20, ma60 = cached_feat
                else:
                    avg_amount_20 = float(np.mean(amounts[-20:]))
                    mom20, daily_std_20, sharpe_momentum = compute_conservative_sharpe_momentum(closes)
                    ma20 = float(np.mean(closes[-20:]))
                    ma60 = float(np.mean(closes[-60:]))
                    cache.symbol_features[fkey] = (
                        avg_amount_20,
                        mom20,
                        daily_std_20,
                        sharpe_momentum,
                        ma20,
                        ma60,
                    )
                mkey = (sym, end_idx, stop_win, stop_conf)
                cached_ma = cache.ma_break_sym.get(mkey)
                if cached_ma is not None:
                    ma10_broken, ma10 = cached_ma
                else:
                    ma10_broken, ma10 = is_effective_ma_breakdown(
                        closes,
                        ma_window=stop_win,
                        confirm_days=stop_conf,
                    )
                    cache.ma_break_sym[mkey] = (ma10_broken, ma10)
            else:
                avg_amount_20 = float(np.mean(amounts[-20:]))
                mom20, daily_std_20, sharpe_momentum = compute_conservative_sharpe_momentum(closes)
                ma20 = float(np.mean(closes[-20:]))
                ma60 = float(np.mean(closes[-60:]))
                ma10_broken, ma10 = is_effective_ma_breakdown(
                    closes,
                    ma_window=stop_win,
                    confirm_days=stop_conf,
                )

            liquid_ok = avg_amount_20 >= trading_cfg.min_daily_turnover
            bias_20 = ((ref_price - ma20) / ma20) if ma20 > 0 else 0.0
            overbought_blocked = bias_20 > trading_cfg.max_bias_20_pct
            trend_ok = (ref_price > ma20) and (ma20 > ma60) and (mom20 > 0.0)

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
            trailing_profit_hit = False
            peak_since_entry = ref_price
            peak_gain_pct = 0.0
            drawdown_from_peak_pct = 0.0
            if cur_shares > 0 and avg_cost > 0 and holding_days > 0 and len(closes) > 0:
                held_window = closes[-min(len(closes), holding_days):]
                peak_since_entry = max(ref_price, float(np.max(held_window)))
                peak_gain_pct = peak_since_entry / avg_cost - 1.0
                drawdown_from_peak_pct = (ref_price / peak_since_entry - 1.0) if peak_since_entry > 0 else 0.0
                trailing_profit_hit = (
                    peak_gain_pct >= TRAILING_PROFIT_ACTIVATE_PCT
                    and drawdown_from_peak_pct <= TRAILING_PROFIT_DRAWDOWN_PCT
                )
            early_stop_hit = cur_shares > 0 and (cost_stop_hit or ma10_broken or trailing_profit_hit)

            is_defensive = (sym in bear_defensive_set) or (inst.tier == "defensive")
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
                    "trailing_profit_hit": trailing_profit_hit,
                    "peak_gain_pct": peak_gain_pct,
                    "drawdown_from_peak_pct": drawdown_from_peak_pct,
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

        # 选出未遭一票否决、未触发止损破位、未超买（仅新开仓禁止追高且需满足最低信念动量门槛）、符合牛熊与一手门槛的前 N 名候选
        eligible = [
            c
            for c in scored_candidates
            if not c["vetoed"]
            and not c["early_stop_hit"]
            and c["inst"].symbol not in locked_symbols
            and c["lot_affordable"]
            and c["quant_score"] > 0
            and (is_bull or c["inst"].symbol in bear_defensive_set)
            and (
                c["cur_shares"] > 0
                or (
                    bench_entry_ok
                    and not c["overbought_blocked"]
                    and c["quant_score"] >= MIN_ENTRY_SHARPE_CONVICTION
                )
            )
        ]
        eligible.sort(key=lambda x: x["quant_score"], reverse=True)

        # 换仓成本缓冲区（No-Trade Zone）：
        # 当现有持仓仍处于有效上升趋势且合格时，仅在候选标的预期动量优势 > 2.5x 双边预估摩擦成本时才触发换仓
        no_trade_blocked: dict[str, tuple[float, float, str]] = {}
        if float(trading_cfg.switch_cost_multiplier) > 0.0 and open_slots > 0:
            eligible_incumbents = [c for c in eligible if c["cur_shares"] > 0]
            eligible_challengers = [c for c in eligible if c["cur_shares"] == 0]
            selected_new = list(eligible_incumbents[:open_slots])
            rem_slots = open_slots - len(selected_new)
            if rem_slots > 0:
                selected_new.extend(eligible_challengers[:rem_slots])
                eligible_challengers = eligible_challengers[rem_slots:]

            for challenger in eligible_challengers:
                # 优先尝试替换当前入选持仓中动量最弱的旧持仓
                held_in_selected = sorted(
                    (x for x in selected_new if x["cur_shares"] > 0),
                    key=lambda x: x["quant_score"],
                )
                if not held_in_selected:
                    break
                weakest_inc = held_in_selected[0]
                if challenger["quant_score"] <= weakest_inc["quant_score"]:
                    continue
                should_switch, exp_adv, req_thr = evaluate_switch_advantage(
                    weakest_inc,
                    challenger,
                    trading_cfg,
                    total_equity,
                )
                if should_switch:
                    idx_replace = selected_new.index(weakest_inc)
                    selected_new[idx_replace] = challenger
                else:
                    no_trade_blocked[challenger["inst"].symbol] = (
                        exp_adv,
                        req_thr,
                        weakest_inc["inst"].symbol,
                    )
        else:
            selected_new = eligible[:open_slots]

        selected_symbols = {c["inst"].symbol for c in selected_new}

        # 若启用基准波动率目标仓位，策略预算与风控网关对齐，避免持续生成会被风控裁剪的补仓单
        vol_scale = 1.0
        if risk_cfg.vol_targeting_enabled:
            b_closes = np.array([], dtype=float)
            if prepared_bench is not None:
                b_dates, b_all_closes = prepared_bench
                b_closes = b_all_closes[: bisect_right(b_dates, as_of_date)]
            elif benchmark_df is not None and not benchmark_df.empty:
                b_sub = _slice_df_until(benchmark_df, as_of_date)
                b_closes = b_sub["close"].to_numpy(dtype=float) if not b_sub.empty else np.array([], dtype=float)
            win = int(risk_cfg.vol_target_window)
            if len(b_closes) >= win + 1:
                if (
                    cache is not None
                    and cache.bench_base is not None
                    and (b_closes is cache.bench_base or b_closes.base is cache.bench_base)
                ):
                    bv_key = (len(b_closes), win)
                    b_vol = cache.bench_vol.get(bv_key)
                    if b_vol is None:
                        b_rets = np.diff(b_closes[-(win + 1):]) / b_closes[-(win + 1):-1]
                        b_vol = float(np.std(b_rets, ddof=1) * math.sqrt(252.0))
                        cache.bench_vol[bv_key] = b_vol
                else:
                    b_rets = np.diff(b_closes[-(win + 1):]) / b_closes[-(win + 1):-1]
                    b_vol = float(np.std(b_rets, ddof=1) * math.sqrt(252.0))
                if b_vol > risk_cfg.target_benchmark_volatility:
                    vol_scale = max(
                        float(risk_cfg.min_vol_exposure_scale),
                        min(1.0, float(risk_cfg.target_benchmark_volatility) / b_vol),
                    )

        full_budget = max(0.0, 1.0 - risk_cfg.min_cash_buffer_pct)
        investable_budget = (
            full_budget if is_bull else min(full_budget, trading_cfg.bear_market_max_exposure)
        )
        investable_budget = min(investable_budget, full_budget * vol_scale)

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

            base_cap = risk_cfg.max_single_stock_pct if c["inst"].asset_type == "stock" else risk_cfg.max_sector_etf_pct
            cap = base_cap * vol_scale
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
            elif c["trailing_profit_hit"]:
                reason = (
                    f"移动止盈保护(峰值+{c['peak_gain_pct']*100:.1f}%后回撤"
                    f"{c['drawdown_from_peak_pct']*100:.2f}%<={TRAILING_PROFIT_DRAWDOWN_PCT*100:.1f}%)"
                )
                filter_reason = f"{sym}({inst.name})移动止盈保护(回撤{c['drawdown_from_peak_pct']*100:.2f}%)"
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
            elif c["cur_shares"] == 0 and not bench_entry_ok:
                reason = "大盘短期走弱(000300<MA20)，暂停新开仓、保留已持强势仓位"
                filter_reason = f"{sym}({inst.name})大盘000300<MA20暂停新开仓"
            elif c["cur_shares"] == 0 and c["quant_score"] < MIN_ENTRY_SHARPE_CONVICTION:
                reason = (
                    f"动量信念度不足(Score={c['quant_score']:.2f}<{MIN_ENTRY_SHARPE_CONVICTION:.2f})，留存现金计息"
                )
                filter_reason = f"{sym}({inst.name})动量信念不足(<{MIN_ENTRY_SHARPE_CONVICTION:.2f})"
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
            elif sym in no_trade_blocked:
                exp_adv, req_thr, inc_sym = no_trade_blocked[sym]
                reason = (
                    f"换仓成本缓冲区拦截(相对{inc_sym}预期优势{exp_adv*100:.2f}%<="
                    f"{trading_cfg.switch_cost_multiplier:.1f}x双边摩擦{req_thr*100:.2f}%，保留原持仓)"
                )
                filter_reason = (
                    f"{sym}({inst.name})换仓缓冲区拦截(优势{exp_adv*100:.2f}%<=阈值{req_thr*100:.2f}%)"
                )
            else:
                reason = "夏普动量排名未进入前N池"

            alloc_factory = TargetAllocation.model_construct if cache is not None else TargetAllocation
            allocations.append(
                alloc_factory(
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
                if sym in prepared_series if prepared_series is not None else False:
                    s_dates, s_closes, _ = prepared_series[sym]  # type: ignore[index]
                    ma_broken, _ = is_effective_ma_breakdown(
                        s_closes[: bisect_right(s_dates, as_of_date)],
                        ma_window=trading_cfg.stop_loss_ma_window,
                        confirm_days=trading_cfg.stop_loss_ma_confirm_days,
                    )
                    if ma_broken:
                        early_stop_hit = True
                else:
                    raw_df = bars_by_symbol.get(sym)
                    if raw_df is not None and not raw_df.empty:
                        sub_df = _slice_df_until(raw_df, as_of_date)
                        ma_broken, _ = is_effective_ma_breakdown(
                            sub_df["close"].to_numpy(dtype=float),
                            ma_window=trading_cfg.stop_loss_ma_window,
                            confirm_days=trading_cfg.stop_loss_ma_confirm_days,
                        )
                        if broken := ma_broken:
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
