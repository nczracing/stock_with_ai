"""模拟资金试运行（Paper Trading）与每日归因简报引擎。

特点：
1. 在本地 SQLite 中持久化虚拟账户现金、持仓明细（记录买入日期 `last_buy_date` 以强制执行 T+1）、
   次日待执行挂单、成交流水与每日净值曲线；
2. 严格执行 T 日盘后分析与信号生成 -> T+1 日开盘撮合执行，不发生未来函数；
3. 支持单日盘后运行与连续 1 周（5 个交易日）模拟试运行演练；
4. 每次运行自动生成 <= 300 汉字的当日归因简报，并保存到 `reports/`。
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from collectors.news_collector import NewsCollector
from core.config_manager import BENCHMARK_SYMBOL, REPORTS_DIR, ConfigManager, resolve_pet_brief_path
from core.database import QuantDatabase
from core.models import AgnesAnalysisResult, ProposedOrder, TradeExecution
from features.agnes_analyzer import AgnesAnalyzer
from risk.risk_gateway import RiskGateway, execute_order_with_a_share_rules
from strategies.momentum_rotation import MomentumRotationStrategy, is_effective_ma_breakdown


def _truncate_brief(text: str, max_chars: int = 300) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1] + "…"


_REASON_SYMBOL_PATTERN = re.compile(r"^(\d{6})\([^)]*\)\s*(.+)$")
_BRIEF_MA_STOP_PATTERN = re.compile(r"跌破MA\d+止损")


def _is_detailed_stop_reason(body: str) -> bool:
    return ("有效跌破" in body) or ("浮亏" in body and "<=" in body)


def _is_brief_stop_reason(body: str) -> bool:
    return bool(_BRIEF_MA_STOP_PATTERN.search(body)) or ("成本止损" in body)


def _deduplicate_reasons(items: list[str], limit: int = 5) -> list[str]:
    seen: set[str] = set()
    normalized: list[str] = []
    for item in items:
        text = " ".join(str(item).split())
        if text and text not in seen:
            seen.add(text)
            normalized.append(text)#哈希去重+存答案

    symbols_with_detailed_stop: set[str] = set()#含有详细熔断原因的列表数据
    for text in normalized:
        match = _REASON_SYMBOL_PATTERN.match(text)
        if match and _is_detailed_stop_reason(match.group(2)):
            symbols_with_detailed_stop.add(match.group(1))

    unique: list[str] = []
    for text in normalized:
        match = _REASON_SYMBOL_PATTERN.match(text)
        if match and match.group(1) in symbols_with_detailed_stop and _is_brief_stop_reason(match.group(2)):
            continue
        unique.append(text)

    if len(unique) > limit:
        remain = len(unique) - limit
        return unique[:limit] + [f"等{remain}项"]
    return unique


def _resolve_next_trade_date(target_date: str, all_dates: list[str]) -> str:
    """优先从本地交易日历查找 target_date 之后的下一交易日，否则跳过周末推算下一工作日。"""
    for dt in all_dates:
        if dt > target_date:
            return dt
    next_day = datetime.strptime(target_date, "%Y-%m-%d").date() + timedelta(days=1)
    while next_day.weekday() >= 5:
        next_day += timedelta(days=1)
    return next_day.strftime("%Y-%m-%d")


def _classify_agnes_degrade_reason(res: AgnesAnalysisResult, has_news: bool) -> str:
    """区分 Agnes AI 安全降级的具体原因。"""
    warn = res.warning or ""
    if any(token in warn for token in ("HTTP", "异常", "解析", "校验失败", "超时", "Timeout", "Agnes API")):
        return "API异常"
    if "未配置" in warn or "AGNES_API_KEY" in warn:
        return "未配置"
    if not has_news or "无新闻" in warn:
        return "无新闻覆盖"
    return "API异常"


def _round_clean(val: float, ndigits: int = 2) -> float:
    """四舍五入并将 -0.0 规范化为 0.0，避免 JSON 出现负零。"""
    rounded = round(float(val), ndigits)
    return 0.0 if rounded == 0 else rounded


def _atomic_write_json(target_path: Path, payload: dict) -> Path:
    """先写入同目录临时文件再 os.replace 原子替换，避免桌面宠物轮询读到半截 JSON 或遭遇文件锁。"""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(target_path.parent),
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        max_attempts = 5
        for attempt in range(max_attempts):
            try:
                os.replace(tmp_path, target_path)
                tmp_path = None
                break
            except PermissionError:
                if attempt >= max_attempts - 1:
                    raise
                time.sleep(0.05 * (attempt + 1))
        return target_path
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _determine_alert_level(
    kill_active: bool,
    triggered_stop_losses: list[str],
    veto_notes: list[str],
    drawdown: float,
    daily_ret: float,
) -> str:
    """根据熔断、止损、AI 排雷及回撤/单日跌幅判定桌面宠物提醒级别。"""
    if kill_active:
        return "critical"
    if triggered_stop_losses or veto_notes or drawdown <= -0.05 or daily_ret <= -0.02:
        return "warning"
    return "normal"


def _build_pet_speech_text(
    total_nav: float,
    daily_pct: float,
    daily_interest: float,
    positions_list: list[dict],
    executions: list[TradeExecution],
    approved_orders: list[ProposedOrder],
    kill_active: bool,
    triggered_stop_losses: list[str],
    veto_notes: list[str],
) -> str:
    """生成适合桌面宠物气泡直接播报的精简口语化简报。"""
    clean_daily_pct = _round_clean(daily_pct, 2)
    prefix = "【熔断警报】" if kill_active else ""
    clauses: list[str] = [f"今日净值{total_nav:,.0f}元（{clean_daily_pct:+.2f}%）"]

    if daily_interest > 0:
        clauses.append(f"货基日息+{daily_interest:.2f}元")

    if kill_active:
        clauses.append("账户已触发风控熔断锁定，暂停新开仓，请人工核查")
    else:
        if triggered_stop_losses:
            clauses.append(f"触发风控止损{len(triggered_stop_losses)}笔")
        if veto_notes:
            clauses.append(f"AI排雷拦截{len(veto_notes)}只标的")

    holding_names = "、".join(p["name"] for p in positions_list[:3])
    if len(positions_list) > 3:
        holding_names += f"等{len(positions_list)}只"

    filled_execs = [e for e in executions if e.status == "FILLED"]
    if not filled_execs and not approved_orders:
        if positions_list:
            clauses.append(f"继续持有{holding_names}，无调仓动作")
        else:
            clauses.append("当前空仓观望，无调仓动作")
    else:
        if filled_execs:
            exec_desc = "、".join(
                f"{'买入' if e.side == 'BUY' else '卖出'}{e.name}" for e in filled_execs[:2]
            )
            if len(filled_execs) > 2:
                exec_desc += f"等{len(filled_execs)}笔"
            clauses.append(f"今日成交{exec_desc}")
        if approved_orders:
            plan_desc = "、".join(
                f"{'买入' if o.side == 'BUY' else '卖出'}{o.name}" for o in approved_orders[:2]
            )
            if len(approved_orders) > 2:
                plan_desc += f"等{len(approved_orders)}笔"
            clauses.append(f"次日拟{plan_desc}")
        if positions_list:
            clauses.append(f"当前持有{holding_names}")
        else:
            clauses.append("当前空仓")

    return f"{prefix}{'，'.join(clauses)}。"


class PaperTradingSimulator:
    """A 股盘后模拟资金试运行管理器。"""

    def __init__(
        self,
        config_manager: ConfigManager,
        db: QuantDatabase,
        pet_brief_path: Optional[Path] = None,
    ) -> None:
        self.config_manager = config_manager
        self.db = db
        self.pet_brief_path = pet_brief_path
        self.news_collector = NewsCollector(db)
        self.agnes = AgnesAnalyzer(config_manager, db)

    def _ensure_account(self) -> dict:
        cfg = self.config_manager.get()
        now_str = datetime.now().isoformat(timespec="seconds")
        return self.db.init_paper_account_if_needed(cfg.initial_capital, now_str)

    def _load_positions(
        self,
        all_dates: Optional[list[str]] = None,
        target_date: Optional[str] = None,
    ) -> dict[str, dict]:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM paper_positions WHERE shares > 0").fetchall()
        positions: dict[str, dict] = {}
        for r in rows:
            last_buy = str(r["last_buy_date"] or "")
            if all_dates and target_date and last_buy:
                holding_days = max(1, sum(1 for dt in all_dates if last_buy <= dt <= target_date))
            else:
                holding_days = 1
            positions[r["symbol"]] = {
                "symbol": r["symbol"],
                "name": r["name"],
                "asset_type": r["asset_type"],
                "sector": r["sector"],
                "shares": int(r["shares"]),
                "avg_cost": float(r["avg_cost"]),
                "last_buy_date": last_buy,
                "holding_days": holding_days,
            }
        return positions

    def _save_positions_and_account(
        self,
        cash: float,
        peak_nav: float,
        kill_active: bool,
        kill_reason: str,
        last_trade_date: str,
        positions: dict[str, dict],
    ) -> None:
        now_str = datetime.now().isoformat(timespec="seconds")
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE paper_account
                SET cash = ?, peak_nav = ?, kill_switch_active = ?,
                    kill_switch_reason = ?, last_trade_date = ?, updated_at = ?
                WHERE id = 1
                """,
                (cash, peak_nav, 1 if kill_active else 0, kill_reason, last_trade_date, now_str),
            )
            conn.execute("DELETE FROM paper_positions")
            for sym, pos in positions.items():
                if int(pos["shares"]) <= 0:
                    continue
                conn.execute(
                    """
                    INSERT INTO paper_positions (
                        symbol, name, asset_type, sector, shares, avg_cost, last_buy_date, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sym,
                        pos["name"],
                        pos["asset_type"],
                        pos["sector"],
                        int(pos["shares"]),
                        float(pos["avg_cost"]),
                        str(pos["last_buy_date"]),
                        now_str,
                    ),
                )

    def get_snapshot(self) -> dict:
        """获取当前模拟账户快照（含持仓浮盈、T+1 状态、历史净值与最近成交）。"""
        acct = self._ensure_account()
        all_dates = self.db.get_available_trade_dates()
        last_dt = acct["last_trade_date"] or (all_dates[-1] if all_dates else datetime.now().strftime("%Y-%m-%d"))
        positions = self._load_positions(all_dates=all_dates, target_date=last_dt)

        latest_prices: dict[str, float] = {}
        for sym in positions:
            bars = self.db.load_daily_bars(sym)
            if bars:
                latest_prices[sym] = bars[-1].close

        pos_list: list[dict] = []
        market_value = 0.0
        for sym, pos in positions.items():
            px = latest_prices.get(sym, pos["avg_cost"])
            mv = pos["shares"] * px
            market_value += mv
            pnl_pct = (px / pos["avg_cost"] - 1.0) if pos["avg_cost"] > 0 else 0.0
            t1_locked = bool(pos["last_buy_date"] and pos["last_buy_date"] >= last_dt)
            pos_list.append(
                {
                    **pos,
                    "last_price": round(px, 3),
                    "market_value": round(mv, 2),
                    "pnl_pct": round(pnl_pct, 4),
                    "t1_locked": t1_locked,
                }
            )

        total_nav = float(acct["cash"]) + market_value
        peak_nav = max(float(acct["peak_nav"]), total_nav)
        drawdown = (total_nav - peak_nav) / peak_nav if peak_nav > 0 else 0.0

        with self.db.connect() as conn:
            nav_rows = conn.execute(
                "SELECT * FROM paper_nav_history ORDER BY trade_date DESC LIMIT 10"
            ).fetchall()
            order_rows = conn.execute(
                "SELECT * FROM paper_orders ORDER BY id DESC LIMIT 15"
            ).fetchall()
        pending = self.db.load_pending_orders()

        return {
            "account": {
                **acct,
                "market_value": round(market_value, 2),
                "total_nav": round(total_nav, 2),
                "drawdown": round(drawdown, 4),
                "total_return": round(total_nav / float(acct["initial_capital"]) - 1.0, 4),
            },
            "positions": pos_list,
            "pending_orders": pending,
            "recent_orders": [dict(r) for r in order_rows],
            "nav_history": [dict(r) for r in reversed(nav_rows)],
        }

    def reset_account(self) -> None:
        cfg = self.config_manager.get()
        self.db.reset_paper_account(cfg.initial_capital, datetime.now().isoformat(timespec="seconds"))

    def reset_kill_switch(self, confirmation_code: str) -> tuple[bool, str]:
        """人工确认解除账户回撤熔断开关。"""
        if confirmation_code.strip() != "CONFIRM_RESET":
            return False, "确认口令不匹配（需输入 CONFIRM_RESET），熔断状态保持锁定。"
        snap = self.get_snapshot()
        cur_nav = snap["account"]["total_nav"]
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE paper_account
                SET kill_switch_active = 0,
                    kill_switch_reason = '',
                    peak_nav = ?,
                    updated_at = ?
                WHERE id = 1
                """,
                (cur_nav, datetime.now().isoformat(timespec="seconds")),
            )
        return True, f"已人工确认解除熔断开关，新峰值净值基准已重置为 ¥{cur_nav:,.2f}。"

    def run_daily_cycle(
        self,
        trade_date: Optional[str] = None,
        use_live_news: bool = True,
        save_brief_file: bool = True,
    ) -> dict:
        """执行指定交易日的盘后模拟调仓闭环，并生成 <= 300 字每日简报。"""
        cfg = self.config_manager.get()
        acct = self._ensure_account()

        all_dates = self.db.get_available_trade_dates()
        if not all_dates:
            raise ValueError("本地 SQLite 无任何行情数据，请先运行 `python main.py fetch` 更新行情。")

        target_date = trade_date or all_dates[-1]
        if target_date not in all_dates:
            raise ValueError(f"指定日期 {target_date} 不在本地行情交易日历中。")
        positions = self._load_positions(all_dates=all_dates, target_date=target_date)

        # 加载截至 target_date 的行情数据（防未来函数）
        bars_by_symbol: dict[str, pd.DataFrame] = {}
        day_bars: dict[str, dict] = {}
        prev_closes: dict[str, float] = {}
        latest_closes: dict[str, float] = {}

        for inst in cfg.universe:
            if not inst.enabled:
                continue
            bars = self.db.load_daily_bars(inst.symbol, end_date=target_date)
            if not bars:
                continue
            df = pd.DataFrame([b.model_dump() for b in bars]).sort_values("trade_date").reset_index(drop=True)
            bars_by_symbol[inst.symbol] = df
            latest_closes[inst.symbol] = float(df.iloc[-1]["close"])
            if df.iloc[-1]["trade_date"] == target_date:
                day_bars[inst.symbol] = df.iloc[-1].to_dict()
                prev_closes[inst.symbol] = (
                    float(df.iloc[-2]["close"]) if len(df) >= 2 else float(df.iloc[-1]["open"])
                )
            else:
                prev_closes[inst.symbol] = float(df.iloc[-1]["close"])

        cash = float(acct["cash"])
        peak_nav = float(acct["peak_nav"])
        kill_active = bool(acct["kill_switch_active"])
        kill_reason = str(acct["kill_switch_reason"] or "")

        # 1. 结算上一交易日挂出的待执行订单（于 target_date 开盘撮合）
        pending_items = self.db.load_pending_orders()
        executions: list[TradeExecution] = []
        processed_pending_ids: list[int] = []
        deferred_pending_orders: list[tuple[int, ProposedOrder]] = []
        for item in pending_items:
            order = ProposedOrder.model_validate(item["order"])
            sig_date = item["signal_date"]
            if sig_date >= target_date:
                continue
            bar = day_bars.get(order.symbol)
            if not bar:
                deferred_pending_orders.append((int(item["id"]), order))
                continue
            exe = execute_order_with_a_share_rules(
                order=order,
                signal_date=sig_date,
                exec_date=target_date,
                exec_open_price=float(bar["open"]),
                prev_close_price=prev_closes.get(order.symbol, float(bar["open"])),
                available_cash=cash,
                current_positions=positions,
                trading_cfg=cfg.trading,
            )
            self.db.record_paper_execution(exe)
            executions.append(exe)
            processed_pending_ids.append(int(item["id"]))
            if exe.status == "FILLED":
                cash += exe.net_cash_flow
                if exe.side == "BUY":
                    cur = positions.get(exe.symbol)
                    if cur and cur["shares"] > 0:
                        new_sh = cur["shares"] + exe.shares
                        cur["avg_cost"] = (cur["shares"] * cur["avg_cost"] + exe.gross_amount + exe.total_fee) / new_sh
                        cur["shares"] = new_sh
                        cur["last_buy_date"] = target_date
                    else:
                        positions[exe.symbol] = {
                            "symbol": exe.symbol,
                            "name": exe.name,
                            "asset_type": order.asset_type,
                            "sector": order.sector,
                            "shares": exe.shares,
                            "avg_cost": (exe.gross_amount + exe.total_fee) / exe.shares,
                            "last_buy_date": target_date,
                            "holding_days": 1,
                        }
                else:
                    cur = positions.get(exe.symbol)
                    if cur:
                        remain = cur["shares"] - exe.shares
                        if remain <= 0:
                            positions.pop(exe.symbol, None)
                        else:
                            cur["shares"] = remain
        if processed_pending_ids:
            self.db.mark_pending_orders_done(order_ids=processed_pending_ids)

        # 1.5 闲置现金货基增强日利息计提（同日重跑保持幂等，不重复计息；内部保持高精度浮点累加）
        prev_last_trade_date = str(acct.get("last_trade_date") or "")
        daily_interest = 0.0
        if cash > 0 and cfg.trading.cash_yield_annual_rate > 0:
            if target_date > prev_last_trade_date:
                daily_interest = cash * (cfg.trading.cash_yield_annual_rate / 252.0)
                cash += daily_interest
            else:
                with self.db.connect() as conn:
                    existing_row = conn.execute(
                        "SELECT cash_interest FROM paper_nav_history WHERE trade_date = ?",
                        (target_date,),
                    ).fetchone()
                if existing_row and existing_row["cash_interest"] is not None:
                    daily_interest = float(existing_row["cash_interest"])

        # 2. 日终估值与净值记录
        market_value = sum(
            pos["shares"] * latest_closes.get(sym, pos["avg_cost"])
            for sym, pos in positions.items()
        )
        total_nav = cash + market_value
        if total_nav > peak_nav:
            peak_nav = total_nav
        drawdown = (total_nav - peak_nav) / peak_nav if peak_nav > 0 else 0.0

        with self.db.connect() as conn:
            prev_nav_row = conn.execute(
                "SELECT total_nav FROM paper_nav_history WHERE trade_date < ? ORDER BY trade_date DESC LIMIT 1",
                (target_date,),
            ).fetchone()
        prev_nav = float(prev_nav_row["total_nav"]) if prev_nav_row else float(acct["initial_capital"])
        daily_ret = (total_nav / prev_nav - 1.0) if prev_nav > 0 else 0.0

        # 3. Agnes 新闻排雷（仅针对持仓 + 量化前排候选；未配置密钥自动降级）
        bench_bars = self.db.load_daily_bars(BENCHMARK_SYMBOL, end_date=target_date)
        bench_df = (
            pd.DataFrame([b.model_dump() for b in bench_bars]).sort_values("trade_date").reset_index(drop=True)
            if bench_bars
            else pd.DataFrame()
        )
        ai_results: dict[str, AgnesAnalysisResult] = {}
        strategy = MomentumRotationStrategy(cfg)
        pre_allocs, _ = strategy.generate_targets(
            as_of_date=target_date,
            bars_by_symbol=bars_by_symbol,
            current_positions=positions,
            total_equity=total_nav,
            ai_results=None,
            benchmark_df=bench_df,
        )
        focus_symbols = {
            a.symbol for a in pre_allocs if a.final_target_weight > 0 or a.symbol in positions
        }
        ai_mode_used = "degraded_quant_only"
        degrade_tags: set[str] = set()
        veto_notes: list[str] = []
        for sym in sorted(focus_symbols):
            news_items = self.news_collector.fetch_recent_news(sym, limit=6) if use_live_news else []
            res = self.agnes.analyze(sym, news_items)
            ai_results[sym] = res
            if res.mode == "agnes_api":
                ai_mode_used = "agnes_api"
            else:
                degrade_tags.add(_classify_agnes_degrade_reason(res, has_news=bool(news_items)))
            if res.veto:
                veto_notes.append(f"{sym}(risk={res.risk_score},{res.event_type})")

        # 4. 策略生成次日调仓单 + 硬风控网关审核
        allocs, proposed = strategy.generate_targets(
            as_of_date=target_date,
            bars_by_symbol=bars_by_symbol,
            current_positions=positions,
            total_equity=total_nav,
            ai_results=ai_results,
            benchmark_df=bench_df,
        )
        ma10_broken_symbols: set[str] = set()
        for sym, pos in positions.items():
            if int(pos.get("shares", 0)) <= 0:
                continue
            sym_df = bars_by_symbol.get(sym)
            if sym_df is not None and not sym_df.empty:
                broken, _ = is_effective_ma_breakdown(
                    sym_df["close"].to_numpy(dtype=float),
                    ma_window=cfg.trading.stop_loss_ma_window,
                    confirm_days=cfg.trading.stop_loss_ma_confirm_days,
                )
                if broken:
                    ma10_broken_symbols.add(sym)

        next_exec_date = _resolve_next_trade_date(target_date, all_dates)
        risk_gateway = RiskGateway(cfg)
        risk_report = risk_gateway.evaluate_and_filter(
            exec_date=next_exec_date,
            proposed_orders=proposed,
            current_positions=positions,
            latest_prices=latest_closes,
            current_cash=cash,
            peak_nav=peak_nav,
            kill_switch_already_active=kill_active,
            ma10_broken_symbols=ma10_broken_symbols,
            benchmark_df=bench_df,
            signal_date=target_date,
        )
        if risk_report.kill_switch_triggered:
            kill_active = True
            kill_reason = f"{target_date} 账户回撤 {drawdown * 100:.2f}% 触发 -12% 系统熔断"

        # 持久化次日待执行单与账户状态（保留因停牌/无行情顺延的未撮合挂单并去重）
        approved_by_symbol_side = {(o.symbol, o.side) for o in risk_report.approved_orders}
        preserve_ids: list[int] = []
        preserved_symbol_sides: set[tuple[str, str]] = set()
        preserved_orders: list[ProposedOrder] = []
        for d_id, d_order in deferred_pending_orders:
            opposite_side = "SELL" if d_order.side == "BUY" else "BUY"
            if (d_order.symbol, opposite_side) in approved_by_symbol_side:
                continue
            preserve_ids.append(d_id)
            preserved_symbol_sides.add((d_order.symbol, d_order.side))
            preserved_orders.append(d_order)

        new_orders_to_save = [
            o for o in risk_report.approved_orders if (o.symbol, o.side) not in preserved_symbol_sides
        ]
        effective_next_orders = preserved_orders + new_orders_to_save
        self.db.save_pending_orders(
            target_date,
            [o.model_dump_json() for o in new_orders_to_save],
            preserve_ids=preserve_ids,
        )
        self._save_positions_and_account(
            cash=cash,
            peak_nav=peak_nav,
            kill_active=kill_active,
            kill_reason=kill_reason,
            last_trade_date=target_date,
            positions=positions,
        )

        # 5. 生成 <= 300 汉字归因简报
        bench_bars = self.db.load_daily_bars(BENCHMARK_SYMBOL, end_date=target_date)
        bench_close = bench_bars[-1].close if bench_bars else 0.0

        filled_cnt = sum(1 for e in executions if e.status == "FILLED")
        top_holdings = sorted(
            [
                f"{p['name']}({p['shares']}股)"
                for p in positions.values()
            ]
        )
        holdings_str = "、".join(top_holdings[:3]) if top_holdings else "空仓观望"
        if ai_mode_used == "agnes_api":
            mode_cn = "AgnesAI增强"
        elif "API异常" in degrade_tags:
            mode_cn = "纯量化安全降级(API异常)"
        elif degrade_tags == {"无新闻覆盖"}:
            mode_cn = "纯量化安全降级(无新闻)"
        else:
            mode_cn = "纯量化安全降级"
        risk_str = (
            f"熔断锁定"
            if kill_active
            else (f"止损{len(risk_report.triggered_stop_losses)}笔" if risk_report.triggered_stop_losses else "风控正常")
        )
        next_str = (
            f"拟次日调仓{len(effective_next_orders)}笔"
            if effective_next_orders
            else "次日维持仓位"
        )
        veto_str = f"；AI排雷:{','.join(veto_notes)}" if veto_notes else ""

        display_nav = _round_clean(total_nav, 2)
        display_cash = _round_clean(cash, 2)
        display_interest = _round_clean(daily_interest, 2)
        display_mv = _round_clean(market_value, 2)

        raw_brief = (
            f"【{target_date} 模拟盘简报】净值¥{display_nav:,.0f}（日{daily_ret*100:+.2f}%，回撤{drawdown*100:.2f}%），"
            f"现金¥{display_cash:,.2f}（占比{cash/total_nav*100:.1f}%，日息¥{display_interest:.2f}）。"
            f"今日成交{filled_cnt}笔，当前持仓：{holdings_str}。"
            f"引擎：{mode_cn}{veto_str}；{risk_str}；{next_str}。"
        )
        brief = _truncate_brief(raw_brief, max_chars=300)

        raw_filter_reasons: list[str] = [a.filter_reason for a in allocs if a.filter_reason]
        raw_filter_reasons.extend(risk_report.triggered_stop_losses)
        raw_filter_reasons.extend(risk_report.rejected_reasons)
        filter_reasons = _deduplicate_reasons(raw_filter_reasons, limit=5)

        extra_line = (
            f"当日现金利息收益：¥{display_interest:.2f}（年化{cfg.trading.cash_yield_annual_rate * 100:.2f}%货基增强）"
            f"｜触发过滤原因：{'；'.join(filter_reasons) if filter_reasons else '无'}"
        )

        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO paper_nav_history (
                    trade_date, total_nav, cash, market_value,
                    daily_return, drawdown, benchmark_close, brief_text, cash_interest
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trade_date) DO UPDATE SET
                    total_nav = excluded.total_nav,
                    cash = excluded.cash,
                    market_value = excluded.market_value,
                    daily_return = excluded.daily_return,
                    drawdown = excluded.drawdown,
                    benchmark_close = excluded.benchmark_close,
                    brief_text = excluded.brief_text,
                    cash_interest = excluded.cash_interest
                """,
                (
                    target_date,
                    display_nav,
                    display_cash,
                    display_mv,
                    round(daily_ret, 4),
                    round(drawdown, 4),
                    bench_close,
                    brief,
                    display_interest,
                ),
            )

        pet_positions = [
            {
                "code": sym,
                "name": pos["name"],
                "shares": int(pos["shares"]),
            }
            for sym, pos in sorted(positions.items())
            if int(pos.get("shares", 0)) > 0
        ]
        pet_actions: list[dict] = [
            {
                "stage": "executed",
                "side": exe.side,
                "code": exe.symbol,
                "name": exe.name,
                "shares": int(exe.shares),
                "price": _round_clean(exe.exec_price, 4),
                "reason": exe.reason,
            }
            for exe in executions
            if exe.status == "FILLED"
        ]
        pet_actions.extend(
            {
                "stage": "planned",
                "side": order.side,
                "code": order.symbol,
                "name": order.name,
                "shares": int(order.shares),
                "price": _round_clean(order.ref_price, 4),
                "reason": order.reason,
            }
            for order in effective_next_orders
        )
        daily_pct = _round_clean(daily_ret * 100.0, 2)
        drawdown_pct = _round_clean(drawdown * 100.0, 2)
        filter_reason_str = "；".join(filter_reasons) if filter_reasons else "无"
        alert_level = _determine_alert_level(
            kill_active=kill_active,
            triggered_stop_losses=risk_report.triggered_stop_losses,
            veto_notes=veto_notes,
            drawdown=drawdown,
            daily_ret=daily_ret,
        )
        speech_text = _build_pet_speech_text(
            total_nav=display_nav,
            daily_pct=daily_pct,
            daily_interest=display_interest,
            positions_list=pet_positions,
            executions=executions,
            approved_orders=effective_next_orders,
            kill_active=kill_active,
            triggered_stop_losses=risk_report.triggered_stop_losses,
            veto_notes=veto_notes,
        )
        pet_brief = {
            "date": target_date,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "nav": display_nav,
            "daily_pct": daily_pct,
            "drawdown_pct": drawdown_pct,
            "cash": display_cash,
            "cash_interest": display_interest,
            "actions": pet_actions,
            "positions": pet_positions,
            "filter_reason": filter_reason_str,
            "alert_level": alert_level,
            "speech_text": speech_text,
        }

        brief_path: Optional[Path] = None
        pet_brief_out: Optional[Path] = None
        if save_brief_file:
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            brief_path = REPORTS_DIR / f"paper_brief_{target_date}.md"
            brief_path.write_text(
                f"# 模拟盘每日简报 ({target_date})\n\n{brief}\n\n- {extra_line}\n",
                encoding="utf-8",
            )
            target_pet_path = self.pet_brief_path if self.pet_brief_path is not None else resolve_pet_brief_path()
            pet_brief_out = _atomic_write_json(target_pet_path, pet_brief)

        return {
            "trade_date": target_date,
            "total_nav": display_nav,
            "cash": display_cash,
            "cash_interest": display_interest,
            "filter_reasons": filter_reasons,
            "daily_return": round(daily_ret, 4),
            "drawdown": round(drawdown, 4),
            "executions": executions,
            "next_pending_orders": effective_next_orders,
            "risk_report": risk_report,
            "ai_mode": ai_mode_used,
            "brief": brief,
            "brief_path": str(brief_path) if brief_path else None,
            "pet_brief": pet_brief,
            "pet_brief_path": str(pet_brief_out) if pet_brief_out else None,
        }

    def run_one_week_simulation(self, days: int = 5, use_live_news: bool = False) -> list[dict]:
        """连续运行最近 N 个交易日（默认 5 天即 1 周）的盘后模拟试运行演练。"""
        all_dates = self.db.get_available_trade_dates()
        if len(all_dates) < max(65, days + 1):
            raise ValueError("本地行情历史天数不足，请先运行 `python main.py fetch` 同步行情数据。")

        sim_dates = all_dates[-days:]
        results: list[dict] = []
        for idx, dt in enumerate(sim_dates):
            # 仅最后一天可按需拉取实时新闻，历史演练日防未来新闻泄漏
            live = use_live_news and (idx == len(sim_dates) - 1)
            res = self.run_daily_cycle(trade_date=dt, use_live_news=live, save_brief_file=True)
            results.append(res)
        return results
