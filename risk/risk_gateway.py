"""完全独立于 AI 之外的硬编码风控网关与 A 股交易规则校验引擎。

核心硬性约束（不可被 AI 或策略绕过）：
1. 单只个股持仓上限 20%（可配置）；
2. 单个行业 ETF 持仓上限 50%（可配置，最多持有 2 只可达 100% 仓位）；
3. 常态现金缓冲比例可配置（默认 0%，允许配合闲置现金货基增强实现 100% 资金效率）；
4. 单笔持仓浮亏达 -4.5% 或有效跌破 10 日均线触发硬止损（绕过最短持仓期强制平仓，遵守 T+1）；
5. 账户历史最大回撤达 -12% 触发系统级熔断开关（Kill Switch），锁定开仓并要求人工确认重置；
6. A 股制度硬校验：T+1 交收、100 股（1 手）最小买入单位、涨跌停不可成交、真实摩擦成本（佣金/最低佣金/印花税/过户费/滑点）。
"""

from __future__ import annotations

from typing import Mapping, Optional

from core.config_manager import AppConfig, TradingConfig
from core.models import ProposedOrder, RiskCheckReport, TradeExecution
from strategies.momentum_rotation import is_defensive_symbol


def floor_lot(shares: float, lot_size: int = 100) -> int:
    """按 100 股（1 手）向下取整。"""
    if shares <= 0:
        return 0
    return int(shares // lot_size) * lot_size


def calculate_fees(
    side: str,
    asset_type: str,
    gross_amount: float,
    trading_cfg: TradingConfig,
) -> tuple[float, float, float, float]:
    """计算 A 股真实交易费用：(佣金, 印花税, 过户费, 合计)。"""
    if gross_amount <= 0:
        return 0.0, 0.0, 0.0, 0.0

    commission = max(trading_cfg.min_commission, gross_amount * trading_cfg.commission_rate)
    # 印花税：仅股票卖出单边征收，ETF 免征
    stamp_duty = (
        gross_amount * trading_cfg.stamp_duty_rate
        if (side == "SELL" and asset_type == "stock")
        else 0.0
    )
    # 过户费：股票双边征收，ETF 通常免征
    transfer_fee = (
        gross_amount * trading_cfg.transfer_fee_rate
        if asset_type == "stock"
        else 0.0
    )
    total = commission + stamp_duty + transfer_fee
    return round(commission, 2), round(stamp_duty, 2), round(transfer_fee, 2), round(total, 2)


def is_limit_up_blocked(open_price: float, prev_close: float, limit_pct: float) -> bool:
    """判断次日开盘是否一字涨停（接近涨停价视作无法买入成交）。"""
    if prev_close <= 0:
        return False
    limit_up_price = prev_close * (1.0 + limit_pct)
    return open_price >= limit_up_price * 0.997


def is_limit_down_blocked(open_price: float, prev_close: float, limit_pct: float) -> bool:
    """判断次日开盘是否一字跌停（接近跌停价视作无法卖出成交）。"""
    if prev_close <= 0:
        return False
    limit_down_price = prev_close * (1.0 - limit_pct)
    return open_price <= limit_down_price * 1.003


def execute_order_with_a_share_rules(
    order: ProposedOrder,
    signal_date: str,
    exec_date: str,
    exec_open_price: float,
    prev_close_price: float,
    available_cash: float,
    current_positions: Mapping[str, dict],
    trading_cfg: TradingConfig,
) -> TradeExecution:
    """按 A 股硬规则在 T+1 日撮合单笔订单。"""
    if exec_open_price <= 0:
        return TradeExecution(
            symbol=order.symbol,
            name=order.name,
            side=order.side,
            signal_date=signal_date,
            exec_date=exec_date,
            shares=0,
            exec_price=0.0,
            gross_amount=0.0,
            commission=0.0,
            stamp_duty=0.0,
            transfer_fee=0.0,
            total_fee=0.0,
            net_cash_flow=0.0,
            status="REJECTED",
            reason="执行日缺少有效开盘价",
        )

    slip = trading_cfg.slippage_bps / 10000.0

    if order.side == "SELL":
        pos = current_positions.get(order.symbol)
        held_shares = int(pos.get("shares", 0)) if pos else 0
        last_buy_date = str(pos.get("last_buy_date", "")) if pos else ""

        if held_shares <= 0:
            return TradeExecution(
                symbol=order.symbol,
                name=order.name,
                side="SELL",
                signal_date=signal_date,
                exec_date=exec_date,
                shares=0,
                exec_price=exec_open_price,
                gross_amount=0.0,
                commission=0.0,
                stamp_duty=0.0,
                transfer_fee=0.0,
                total_fee=0.0,
                net_cash_flow=0.0,
                status="REJECTED",
                reason="无可用持仓可卖",
            )

        # T+1 强制校验：当日买入持仓不可当日卖出
        if last_buy_date and last_buy_date >= exec_date:
            return TradeExecution(
                symbol=order.symbol,
                name=order.name,
                side="SELL",
                signal_date=signal_date,
                exec_date=exec_date,
                shares=0,
                exec_price=exec_open_price,
                gross_amount=0.0,
                commission=0.0,
                stamp_duty=0.0,
                transfer_fee=0.0,
                total_fee=0.0,
                net_cash_flow=0.0,
                status="REJECTED",
                reason=f"触发 A 股 T+1 锁定（买入日 {last_buy_date} >= 执行日 {exec_date}）",
            )

        if is_limit_down_blocked(exec_open_price, prev_close_price, order.limit_pct):
            return TradeExecution(
                symbol=order.symbol,
                name=order.name,
                side="SELL",
                signal_date=signal_date,
                exec_date=exec_date,
                shares=0,
                exec_price=exec_open_price,
                gross_amount=0.0,
                commission=0.0,
                stamp_duty=0.0,
                transfer_fee=0.0,
                total_fee=0.0,
                net_cash_flow=0.0,
                status="REJECTED",
                reason="开盘一字跌停不可成交",
            )

        sell_shares = min(order.shares, held_shares)
        exec_price = round(exec_open_price * (1.0 - slip), 4)
        gross = round(sell_shares * exec_price, 2)
        comm, stamp, trans, total_fee = calculate_fees("SELL", order.asset_type, gross, trading_cfg)
        net_cash = round(gross - total_fee, 2)
        return TradeExecution(
            symbol=order.symbol,
            name=order.name,
            side="SELL",
            signal_date=signal_date,
            exec_date=exec_date,
            shares=sell_shares,
            exec_price=exec_price,
            gross_amount=gross,
            commission=comm,
            stamp_duty=stamp,
            transfer_fee=trans,
            total_fee=total_fee,
            net_cash_flow=net_cash,
            status="FILLED",
            reason=order.reason,
        )

    # BUY 订单撮合
    if is_limit_up_blocked(exec_open_price, prev_close_price, order.limit_pct):
        return TradeExecution(
            symbol=order.symbol,
            name=order.name,
            side="BUY",
            signal_date=signal_date,
            exec_date=exec_date,
            shares=0,
            exec_price=exec_open_price,
            gross_amount=0.0,
            commission=0.0,
            stamp_duty=0.0,
            transfer_fee=0.0,
            total_fee=0.0,
            net_cash_flow=0.0,
            status="REJECTED",
            reason="开盘一字涨停不可买入",
        )

    exec_price = round(exec_open_price * (1.0 + slip), 4)
    buy_shares = floor_lot(order.shares)
    if buy_shares < 100:
        return TradeExecution(
            symbol=order.symbol,
            name=order.name,
            side="BUY",
            signal_date=signal_date,
            exec_date=exec_date,
            shares=0,
            exec_price=exec_price,
            gross_amount=0.0,
            commission=0.0,
            stamp_duty=0.0,
            transfer_fee=0.0,
            total_fee=0.0,
            net_cash_flow=0.0,
            status="REJECTED",
            reason="买入数量不足 100 股（1手）最小交易单位",
        )

    # 按实际可用现金动态向下调整整手数，避免资金透支
    while buy_shares >= 100:
        gross = round(buy_shares * exec_price, 2)
        comm, stamp, trans, total_fee = calculate_fees("BUY", order.asset_type, gross, trading_cfg)
        if gross + total_fee <= available_cash + 1e-6:
            return TradeExecution(
                symbol=order.symbol,
                name=order.name,
                side="BUY",
                signal_date=signal_date,
                exec_date=exec_date,
                shares=buy_shares,
                exec_price=exec_price,
                gross_amount=gross,
                commission=comm,
                stamp_duty=stamp,
                transfer_fee=trans,
                total_fee=total_fee,
                net_cash_flow=-round(gross + total_fee, 2),
                status="FILLED",
                reason=order.reason,
            )
        buy_shares -= 100

    return TradeExecution(
        symbol=order.symbol,
        name=order.name,
        side="BUY",
        signal_date=signal_date,
        exec_date=exec_date,
        shares=0,
        exec_price=exec_price,
        gross_amount=0.0,
        commission=0.0,
        stamp_duty=0.0,
        transfer_fee=0.0,
        total_fee=0.0,
        net_cash_flow=0.0,
        status="REJECTED",
        reason="可用现金不足买入 1 手（100 股）",
    )


class RiskGateway:
    """独立于 AI 的硬编码风控网关。"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def can_restart_after_kill_switch(
        self,
        cooldown_elapsed: int,
        benchmark_above_ma20: bool,
        benchmark_above_ma60: bool,
    ) -> tuple[bool, str]:
        """判断熔断清仓后是否满足冷静期与大盘企稳前置条件（000300 站上 MA20 或 MA60）。"""
        cooldown_days = int(self.config.risk.kill_switch_cooldown_days)
        if cooldown_days <= 0:
            return False, "已配置为永久锁定（不自动重启）"
        if cooldown_elapsed < cooldown_days:
            return False, f"冷静期未满({cooldown_elapsed}/{cooldown_days}日)"
        if not (benchmark_above_ma20 or benchmark_above_ma60):
            return False, "冷静期已满但沪深300仍低于MA20与MA60，继续空仓等待企稳"
        trend_tag = "MA20与MA60" if (benchmark_above_ma20 and benchmark_above_ma60) else ("MA20" if benchmark_above_ma20 else "MA60")
        return True, f"冷静期满({cooldown_elapsed}日)且沪深300站上{trend_tag}"

    def evaluate_and_filter(
        self,
        exec_date: str,
        proposed_orders: list[ProposedOrder],
        current_positions: Mapping[str, dict],
        latest_prices: Mapping[str, float],
        current_cash: float,
        peak_nav: float,
        kill_switch_already_active: bool,
        ma10_broken_symbols: Optional[set[str]] = None,
    ) -> RiskCheckReport:
        """在执行前对全部建议订单进行独立硬风控审查、止损注入、限仓裁剪与熔断拦截。"""
        risk_cfg = self.config.risk
        trading_cfg = self.config.trading
        inst_map = {i.symbol: i for i in self.config.universe}
        ma_broken_set = ma10_broken_symbols or set()

        market_value = sum(
            int(pos.get("shares", 0)) * latest_prices.get(sym, float(pos.get("avg_cost", 0.0)))
            for sym, pos in current_positions.items()
        )
        current_nav = current_cash + market_value
        effective_peak = max(peak_nav, current_nav)
        drawdown = ((current_nav - effective_peak) / effective_peak) if effective_peak > 0 else 0.0

        kill_triggered = drawdown <= risk_cfg.max_portfolio_drawdown_pct
        kill_active = kill_switch_already_active or kill_triggered

        approved_sells: list[ProposedOrder] = []
        approved_buys: list[ProposedOrder] = []
        rejected_reasons: list[str] = []
        stop_loss_hits: list[str] = []
        forced_sell_symbols: set[str] = set()

        # 1. 硬止损检查：单笔持仓浮亏 <= -4.5% 或有效跌破 10 日均线（绕过最短持仓锁定期）
        for sym, pos in current_positions.items():
            shares = int(pos.get("shares", 0))
            avg_cost = float(pos.get("avg_cost", 0.0))
            if shares <= 0 or avg_cost <= 0:
                continue
            ref_price = latest_prices.get(sym, avg_cost)
            pnl_pct = ref_price / avg_cost - 1.0
            cost_stop = pnl_pct <= risk_cfg.single_position_stop_loss_pct
            ma_stop = sym in ma_broken_set
            if cost_stop or ma_stop:
                inst = inst_map.get(sym)
                name = inst.name if inst else str(pos.get("name", sym))
                asset_type = inst.asset_type if inst else str(pos.get("asset_type", "stock"))
                sector = inst.sector if inst else str(pos.get("sector", "未知"))
                limit_pct = inst.limit_pct if inst else 0.10
                last_buy = str(pos.get("last_buy_date", ""))

                reasons_parts: list[str] = []
                if cost_stop:
                    reasons_parts.append(
                        f"浮亏{pnl_pct * 100:.2f}%<={risk_cfg.single_position_stop_loss_pct * 100:.1f}%"
                    )
                if ma_stop:
                    reasons_parts.append(f"有效跌破{trading_cfg.stop_loss_ma_window}日均线")
                reason_detail = "且".join(reasons_parts)

                stop_loss_hits.append(f"{sym}({name}) {reason_detail}")
                if last_buy and last_buy >= exec_date:
                    rejected_reasons.append(
                        f"[止损延后-T+1] {sym} 触发止损({reason_detail})，但受 T+1 限制将于次日平仓"
                    )
                else:
                    forced_sell_symbols.add(sym)
                    approved_sells.append(
                        ProposedOrder(
                            symbol=sym,
                            name=name,
                            asset_type=asset_type,  # type: ignore[arg-type]
                            sector=sector,
                            side="SELL",
                            shares=shares,
                            limit_pct=limit_pct,
                            ref_price=ref_price,
                            target_weight=0.0,
                            reason=f"风控硬止损触发({reason_detail})",
                            forced_by_risk=True,
                        )
                    )

        # 2. 审核策略提交的 SELL 订单（避免与强平重复，强校验 T+1 与分层最短持有期）
        for order in proposed_orders:
            if order.side != "SELL":
                continue
            if order.symbol in forced_sell_symbols:
                continue
            pos = current_positions.get(order.symbol)
            if not pos or int(pos.get("shares", 0)) <= 0:
                continue
            last_buy = str(pos.get("last_buy_date", ""))
            if last_buy and last_buy >= exec_date:
                rejected_reasons.append(
                    f"[T+1拦截] {order.symbol} 买入日 {last_buy}，执行日 {exec_date} 不可卖出"
                )
                continue
            # 最短持有期硬校验：除硬止损/跌破均线/熔断强平或 AI 一票否决外，未满对应分层最短持有期禁止常规卖出
            reason_txt = order.reason or ""
            is_veto_sell = "一票否决" in reason_txt
            is_stop_sell = ("止损" in reason_txt) or ("跌破" in reason_txt)
            eff_min_hold = (
                trading_cfg.defensive_min_holding_days
                if is_defensive_symbol(order.symbol, inst_map.get(order.symbol), trading_cfg)
                else trading_cfg.min_holding_days
            )
            if (
                not order.forced_by_risk
                and not is_veto_sell
                and not is_stop_sell
                and "holding_days" in pos
                and int(pos["holding_days"]) < eff_min_hold
            ):
                rejected_reasons.append(
                    f"[最短持有期锁定] {order.symbol} 已持有 {pos['holding_days']} 日 < {eff_min_hold} 日，跳过常规卖出"
                )
                continue
            approved_sells.append(order)

        # 预计卖出回笼现金（扣除估算费用）
        projected_cash = current_cash
        projected_shares: dict[str, int] = {
            sym: int(pos.get("shares", 0)) for sym, pos in current_positions.items()
        }
        for s_order in approved_sells:
            sell_px = s_order.ref_price * (1.0 - trading_cfg.slippage_bps / 10000.0)
            gross = s_order.shares * sell_px
            _, _, _, fee = calculate_fees("SELL", s_order.asset_type, gross, trading_cfg)
            projected_cash += max(0.0, gross - fee)
            projected_shares[s_order.symbol] = max(0, projected_shares.get(s_order.symbol, 0) - s_order.shares)

        # 3. 熔断网关：账户最大回撤达 -12% 时锁定所有新开仓与加仓
        if kill_active:
            for order in proposed_orders:
                if order.side == "BUY":
                    rejected_reasons.append(
                        f"[Kill Switch熔断锁定] 回撤 {drawdown * 100:.2f}%，拦截买单 {order.symbol} {order.shares}股（需人工确认重置）"
                    )
            return RiskCheckReport(
                approved_orders=approved_sells,
                rejected_reasons=rejected_reasons,
                triggered_stop_losses=stop_loss_hits,
                kill_switch_triggered=kill_triggered,
                kill_switch_active=True,
                current_drawdown=round(drawdown, 4),
            )

        # 4. 审核 BUY 订单：单票上限 20%、行业 ETF 上限 50%、可配现金缓冲、100 股整手
        min_cash_required = current_nav * risk_cfg.min_cash_buffer_pct

        # 按板块预计算当前 ETF 暴露
        sector_etf_value: dict[str, float] = {}
        for sym, sh in projected_shares.items():
            if sh <= 0:
                continue
            inst = inst_map.get(sym)
            if inst and inst.asset_type == "etf":
                px = latest_prices.get(sym, float(current_positions.get(sym, {}).get("avg_cost", 0.0)))
                sector_etf_value[inst.sector] = sector_etf_value.get(inst.sector, 0.0) + sh * px

        for order in proposed_orders:
            if order.side != "BUY":
                continue
            if order.symbol in forced_sell_symbols:
                rejected_reasons.append(f"[止损冲突拦截] {order.symbol} 已触发硬止损，禁止买入")
                continue
            if order.ref_price <= 0:
                continue

            # 单只个股 20% / 单个行业 ETF 50% 上限检查
            cur_sym_shares = projected_shares.get(order.symbol, 0)
            cur_sym_val = cur_sym_shares * order.ref_price
            if order.asset_type == "stock":
                max_val = current_nav * risk_cfg.max_single_stock_pct
                headroom_val = max(0.0, max_val - cur_sym_val)
            else:
                max_single_etf = current_nav * risk_cfg.max_sector_etf_pct
                cur_sec_val = sector_etf_value.get(order.sector, 0.0)
                headroom_val = max(0.0, min(max_single_etf - cur_sym_val, max_single_etf - cur_sec_val))

            max_shares_by_cap = floor_lot(headroom_val / (order.ref_price * (1.0 + trading_cfg.slippage_bps / 10000.0)))
            capped_shares = min(floor_lot(order.shares), max_shares_by_cap)

            if capped_shares < order.shares:
                rejected_reasons.append(
                    f"[集中度限仓] {order.symbol}({order.sector}) 买入由 {order.shares} 股裁剪为 {capped_shares} 股"
                )

            if capped_shares < 100:
                continue

            # 现金缓冲校验：保留 >= 10% 总资产现金
            buy_px = order.ref_price * (1.0 + trading_cfg.slippage_bps / 10000.0)
            available_for_buy = max(0.0, projected_cash - min_cash_required)
            # 预留约千分之一覆盖佣金与过户费
            max_shares_by_cash = floor_lot(available_for_buy / (buy_px * 1.0015))
            final_shares = min(capped_shares, max_shares_by_cash)

            # 精确扣费校验
            while final_shares >= 100:
                gross = final_shares * buy_px
                _, _, _, fee = calculate_fees("BUY", order.asset_type, gross, trading_cfg)
                if projected_cash - (gross + fee) >= min_cash_required - 1e-6:
                    break
                final_shares -= 100

            if final_shares < 100:
                rejected_reasons.append(
                    f"[现金缓冲拦截] 为保持 >={risk_cfg.min_cash_buffer_pct * 100:.0f}% 现金缓冲，拦截买单 {order.symbol}"
                )
                continue

            if final_shares < capped_shares:
                rejected_reasons.append(
                    f"[现金缓冲裁剪] {order.symbol} 买入由 {capped_shares} 股缩减至 {final_shares} 股"
                )

            gross = final_shares * buy_px
            _, _, _, fee = calculate_fees("BUY", order.asset_type, gross, trading_cfg)
            projected_cash -= (gross + fee)
            projected_shares[order.symbol] = projected_shares.get(order.symbol, 0) + final_shares
            if order.asset_type == "etf":
                sector_etf_value[order.sector] = sector_etf_value.get(order.sector, 0.0) + final_shares * order.ref_price

            approved_buys.append(order.model_copy(update={"shares": final_shares}))

        return RiskCheckReport(
            approved_orders=approved_sells + approved_buys,
            rejected_reasons=rejected_reasons,
            triggered_stop_losses=stop_loss_hits,
            kill_switch_triggered=kill_triggered,
            kill_switch_active=kill_active,
            current_drawdown=round(drawdown, 4),
        )
