"""AI 自动投资（A 股量化与智能决策系统）V1 命令行与交互式入口。

支持：
1. `python main.py`：进入友好交互式主菜单；
2. `python main.py config`：应用内配置向导、脱敏展示与 Agnes API 一键连通性测速；
3. `python main.py fetch`：增量拉取 A 股日线行情至本地 SQLite（支持 `--demo` 离线演示行情）；
4. `python main.py analyze`：运行内置 6 类舆情排雷、多空冲突、反讽过滤与提示注入防御测试；
5. `python main.py backtest`：运行 2021–2026 历史回测并对比沪深300基准；
6. `python main.py paper`：执行单日盘后模拟调仓、1 周连续试运行、查看账户净值与 <=300 字简报。
7. `python main.py walkforward`：滚动样本外验证（12M 训练 / 3M 测试，零前瞻），参数透传给 `walk_forward.py`。
"""

from __future__ import annotations

import argparse
import ctypes
import getpass
import logging
import os
import sys
from typing import Optional


def _configure_frozen_dll_paths() -> None:
    """在 PyInstaller 冻结运行环境下，将 _MEIPASS 下的 py_mini_racer 目录加入 PATH 与 Windows DLL 搜索路径。"""
    meipass = getattr(sys, "_MEIPASS", None)
    if not meipass:
        return
    candidate_dirs = [
        os.path.join(meipass, "py_mini_racer"),
        meipass,
    ]
    for dll_dir in candidate_dirs:
        if not os.path.isdir(dll_dir):
            continue
        cur_path = os.environ.get("PATH", "")
        if dll_dir not in cur_path:
            os.environ["PATH"] = dll_dir + os.pathsep + cur_path
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(dll_dir)
            except Exception:
                pass


_configure_frozen_dll_paths()

from rich.console import Console


def _ensure_utf8_stdio() -> None:
    """确保 Windows 源码与 .exe 冻结运行下的标准输入输出统一为 UTF-8，避免 GBK 编码崩溃。"""
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleOutputCP(65001)
            kernel32.SetConsoleCP(65001)
        except Exception:
            pass
    for stream_name in ("stdout", "stderr", "stdin"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


_ensure_utf8_stdio()
from rich.panel import Panel
from rich.table import Table

from backtest.engine import BacktestEngine, BacktestReport
from collectors.market_collector import MarketCollector
from collectors.news_collector import get_builtin_test_samples
from core.config_manager import (
    BENCHMARK_SYMBOL,
    LOG_FILE_PATH,
    LOGS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    ConfigManager,
    mask_secret,
)
from core.database import QuantDatabase
from features.agnes_analyzer import AgnesAnalyzer
from paper_trading.simulator import PaperTradingSimulator


def _setup_logging() -> None:
    """初始化外部持久化日志文件（logs/quant_system.log）与控制台告警输出。"""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    if root_logger.handlers:
        return

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(fmt)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.WARNING)
    stream_handler.setFormatter(fmt)

    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)


_setup_logging()
console = Console(legacy_windows=False)


def _prompt_float(label: str, current: float, min_val: Optional[float] = None, max_val: Optional[float] = None) -> float:
    raw = input(f"  {label} [当前: {current}，直接回车保持不变]: ").strip()
    if not raw:
        return current
    try:
        val = float(raw)
        if min_val is not None and val < min_val:
            console.print(f"[yellow]输入值小于下限 {min_val}，保持原值。[/yellow]")
            return current
        if max_val is not None and val > max_val:
            console.print(f"[yellow]输入值大于上限 {max_val}，保持原值。[/yellow]")
            return current
        return val
    except ValueError:
        console.print("[yellow]数字格式无效，保持原值。[/yellow]")
        return current


def _render_config_table(cfg_mgr: ConfigManager) -> None:
    table = Table(title="当前系统配置（敏感密钥已脱敏掩码）", show_lines=True)
    table.add_column("配置项", style="cyan", overflow="fold")
    table.add_column("当前值", style="white", overflow="fold")
    for k, v in cfg_mgr.summary_dict().items():
        table.add_row(k, v)
    console.print(table)


def _run_connectivity_test(cfg_mgr: ConfigManager) -> None:
    console.print("[cyan]正在发送轻量校验请求测试 Agnes API 连通性...[/cyan]")
    res = cfg_mgr.test_agnes_connectivity()
    if res.ok:
        console.print(Panel(res.message, title="连通性测试通过", border_style="green"))
    elif res.mode == "offline_degraded":
        console.print(Panel(res.message, title="安全降级/离线占位模式", border_style="yellow"))
    else:
        console.print(Panel(res.message, title="连通性测试未通过（系统已自动降级保护）", border_style="red"))


def handle_config(
    cfg_mgr: ConfigManager,
    show_only: bool = False,
    test_only: bool = False,
) -> None:
    """应用内配置管理与连通性测试。"""
    if show_only:
        _render_config_table(cfg_mgr)
        return
    if test_only:
        _run_connectivity_test(cfg_mgr)
        return

    while True:
        _render_config_table(cfg_mgr)
        console.print(
            "\n[bold]配置管理操作：[/bold]\n"
            "  [1] 修改 Agnes AI API 配置（Base URL / API Key / Model）\n"
            "  [2] 修改初始模拟资金与风控阈值\n"
            "  [3] 一键连通性测试（检测接口状态与响应延迟）\n"
            "  [4] 清空 API Key（切换回安全降级/离线占位模式）\n"
            "  [0] 返回"
        )
        choice = input("请选择操作 [0-4]: ").strip()
        cfg = cfg_mgr.get()

        if choice == "1":
            cur_url = cfg.agnes_api_base_url or "https://api.agnes.ai/v1"
            new_url = input(f"  AGNES_API_BASE_URL [当前: {cfg.agnes_api_base_url or '(未配置)'}，建议: {cur_url}]: ").strip()
            if new_url:
                cfg.agnes_api_base_url = new_url
            elif not cfg.agnes_api_base_url:
                use_suggest = input(f"  是否使用默认地址 {cur_url}? (y/N): ").strip().lower()
                if use_suggest == "y":
                    cfg.agnes_api_base_url = cur_url

            console.print(f"  当前 AGNES_API_KEY: {mask_secret(cfg.agnes_api_key)}")
            try:
                new_key = getpass.getpass("  请输入 AGNES_API_KEY（输入时隐藏回显，直接回车保持不变）: ").strip()
            except Exception:
                new_key = input("  请输入 AGNES_API_KEY（直接回车保持不变）: ").strip()
            if new_key:
                cfg.agnes_api_key = new_key

            new_model = input(f"  AGNES_MODEL [当前: {cfg.agnes_model}，直接回车保持不变]: ").strip()
            if new_model:
                cfg.agnes_model = new_model

            cfg_mgr.save(cfg)
            console.print("[green]API 配置已持久化保存！[/green]")

        elif choice == "2":
            cfg.initial_capital = _prompt_float("初始模拟资金（元）", cfg.initial_capital, min_val=10000.0)
            cfg.risk.max_single_stock_pct = _prompt_float("单只个股持仓上限（如 0.20）", cfg.risk.max_single_stock_pct, 0.05, 0.50)
            cfg.risk.max_sector_etf_pct = _prompt_float("单个行业ETF上限（如 0.50）", cfg.risk.max_sector_etf_pct, 0.05, 1.00)
            cfg.risk.min_cash_buffer_pct = _prompt_float("最低现金缓冲比例（如 0.00）", cfg.risk.min_cash_buffer_pct, 0.0, 0.50)
            cfg.risk.single_position_stop_loss_pct = _prompt_float(
                "单笔持仓硬止损线（负数，如 -0.045）", cfg.risk.single_position_stop_loss_pct, -0.30, -0.01
            )
            cfg.risk.max_portfolio_drawdown_pct = _prompt_float(
                "账户最大回撤熔断线（负数，如 -0.12）", cfg.risk.max_portfolio_drawdown_pct, -0.50, -0.02
            )
            cfg.trading.cash_yield_annual_rate = _prompt_float(
                "闲置现金货基年化利率（如 0.016）", cfg.trading.cash_yield_annual_rate, 0.0, 0.10
            )
            cfg.risk.kill_switch_cooldown_days = int(
                round(
                    _prompt_float(
                        "回测熔断清仓冷静期（交易日，默认 20；0=永久锁定）",
                        float(cfg.risk.kill_switch_cooldown_days),
                        0.0,
                        250.0,
                    )
                )
            )
            cfg_mgr.save(cfg)
            console.print("[green]资金与风控参数已保存！[/green]")

        elif choice == "3":
            _run_connectivity_test(cfg_mgr)

        elif choice == "4":
            cfg.agnes_api_key = ""
            cfg_mgr.save(cfg)
            console.print("[yellow]已清空 API Key，系统进入安全降级/离线占位模式。[/yellow]")

        elif choice == "0":
            break
        else:
            console.print("[red]无效选项，请重新输入。[/red]")


def handle_fetch(
    cfg_mgr: ConfigManager,
    db: QuantDatabase,
    start_date: str = "2021-01-01",
    use_demo: bool = False,
) -> None:
    """拉取/增量更新标的池日线行情至 SQLite。"""
    collector = MarketCollector(cfg_mgr, db)
    if use_demo:
        console.print("[yellow]正在生成离线演示行情数据（2021-01-04 至今，标记为 SYNTHETIC_DEMO）...[/yellow]")
        inserted = collector.seed_synthetic_demo_data(start_date="2021-01-04")
        console.print(f"[green]已写入 {inserted} 条演示日线记录到本地 SQLite。[/green]")
        return

    console.print(f"[cyan]开始增量同步标的池与沪深300基准日线行情（起始: {start_date}）...[/cyan]")
    results = collector.sync_universe(
        start_date=start_date,
        progress_cb=lambda msg: console.print(f"  {msg}"),
    )

    table = Table(title="行情同步结果汇总", show_lines=True)
    table.add_column("代码", style="cyan")
    table.add_column("名称")
    table.add_column("状态")
    table.add_column("数据源")
    table.add_column("新增条数", justify="right")
    table.add_column("累计条数", justify="right")
    table.add_column("最新日期")

    all_empty = True
    for r in results:
        if int(r.get("total", 0)) > 0:
            all_empty = False
        status_str = str(r["status"])
        if status_str == "error":
            status_str = f"[red]{status_str}[/red]"
        elif status_str == "fallback_cache":
            status_str = f"[yellow]{status_str}[/yellow]"
        else:
            status_str = f"[green]{status_str}[/green]"
        table.add_row(
            str(r["symbol"]),
            str(r.get("name", "")),
            status_str,
            str(r["source"]),
            str(r["added"]),
            str(r["total"]),
            str(r["latest_date"] or "-"),
        )
    console.print(table)

    if all_empty:
        console.print(
            "[yellow]提示：当前未获取到任何真实行情（可能网络受限或接口临时限流）。"
            "您可稍后重试，或执行 `python main.py fetch --demo` 生成离线演示行情以测试回测与模拟盘全流程。[/yellow]"
        )


def handle_analyze(cfg_mgr: ConfigManager, db: QuantDatabase, case_filter: str = "all") -> None:
    """运行内置结构化舆情样本排雷与安全降级校验。"""
    analyzer = AgnesAnalyzer(cfg_mgr, db)
    samples = get_builtin_test_samples()

    if not cfg_mgr.is_agnes_configured():
        console.print(
            Panel(
                "尚未配置 AGNES_API_KEY，本次测试将演示「安全降级/离线占位模式」：\n"
                "系统自动拦截空密钥并安全切换至纯量化规则模式（weight adjustment = 0，不抛出异常、不编造信号）。\n"
                "如需检验大模型真实语义排雷，请先进入 `config` 填写 Agnes API 配置。",
                title="安全降级提醒",
                border_style="yellow",
            )
        )

    # 紧凑总览表（80 列终端可读）；每个样本的详细摘要与告警在表格下方逐条展示。
    table = Table(title="Agnes AI 负面风险一票否决与防注入测试结果", show_lines=True)
    table.add_column("样本", style="cyan", overflow="fold")
    table.add_column("代码", no_wrap=True)
    table.add_column("风险分", justify="right", no_wrap=True)
    table.add_column("一票否决", justify="center", no_wrap=True)
    table.add_column("注入拦截", justify="center", no_wrap=True)
    table.add_column("运行模式", overflow="fold")

    details: list[str] = []
    for key, spec in samples.items():
        if case_filter != "all" and key != case_filter:
            continue
        sym = str(spec["symbol"])
        items = spec["items"]  # type: ignore[assignment]
        res = analyzer.analyze(sym, items)

        table.add_row(
            str(spec["label"]),
            sym,
            f"{res.risk_score}/10",
            "[red]是[/red]" if res.veto else "否",
            "[red]是[/red]" if res.prompt_injection_detected else "否",
            res.mode,
        )

        lines = [
            f"[bold cyan]{spec['label']}[/bold cyan]（{sym}）",
            f"  期望：{spec['expected_hint']}",
            f"  事件类型：{res.event_type}；过滤杂音：{'是' if res.noise_filtered else '否'}",
            f"  摘要：{res.summary}",
        ]
        if res.veto_reasons:
            lines.append(f"  [red]命中原因：{', '.join(res.veto_reasons)}[/red]")
        if res.warning:
            lines.append(f"  [yellow]告警：{res.warning}[/yellow]")
        details.append("\n".join(lines))

    console.print(table)
    console.print("\n[bold]逐样本详情[/bold]")
    for block in details:
        console.print(block)
        console.print("")


def _format_backtest_markdown(report: BacktestReport) -> str:
    data_tag = "离线演示合成行情（非真实交易数据）" if report.is_synthetic_data else "本地 SQLite 真实 A 股前复权行情"
    lines = [
        f"# 历史回测报告 ({report.start_date} ~ {report.end_date})",
        "",
        f"- 数据口径：{data_tag}",
        f"- 交易日数：{report.trading_days} 天",
        f"- 初始资金：¥{report.initial_capital:,.2f}",
        f"- 期末净值：¥{report.final_nav:,.2f}",
        f"- 策略累计收益：{report.total_return * 100:+.2f}%",
        f"- 策略年化收益：{report.annualized_return * 100:+.2f}%",
        f"- 沪深300基准收益：{report.benchmark_return * 100:+.2f}%",
        f"- 相对基准超额收益：{report.excess_return * 100:+.2f}%",
        f"- 最大回撤：{report.max_drawdown * 100:.2f}%",
        f"- 年化波动率：{report.annualized_volatility * 100:.2f}%",
        f"- 夏普比率（Rf=2%）：{report.sharpe_ratio:.3f}",
        f"- 闭环卖出胜率：{report.win_rate * 100:.2f}%（共 {report.closed_sell_trades} 笔卖出）",
        f"- 总成交笔数：{report.total_filled_trades} 笔（风控/T+1/涨跌停拒单 {report.total_rejected_orders} 笔）",
        f"- 年化换手率：{report.annualized_turnover * 100:.1f}%",
        f"- 累计闲置现金利息：¥{report.total_cash_interest:,.2f}",
        f"- 累计交易摩擦成本：¥{report.total_fees:,.2f}",
        f"- 熔断触发日期：{', '.join(report.kill_switch_dates) if report.kill_switch_dates else '无'}",
        "",
        "## 熔断触发日期与重启记录",
    ]
    if report.kill_switch_events:
        for i, ev in enumerate(report.kill_switch_events, start=1):
            wait_days = ev.get("actual_wait_days", ev["cooldown_days"])
            note = ev.get("restart_note", "")
            restart_desc = (
                f"于 {ev['restart_date']} 自动重启（空仓等待 {wait_days} 日，{note or '满足重启条件'}，新基准净值 ¥{ev['restart_nav']:,.2f}）"
                if ev.get("restart_date")
                else f"截至回测结束尚未满足重启条件（冷静期 {ev['cooldown_days']} 日 + 000300 站上 MA20/MA60）"
                if ev.get("cooldown_days", 0) > 0
                else "已配置为永久锁定（不自动重启）"
            )
            flat_desc = ev.get("flat_date") or "未完成清仓"
            lines.append(
                f"- 第 {i} 次：触发日 `{ev['trigger_date']}`（净值 ¥{ev['trigger_nav']:,.2f}，"
                f"峰值 ¥{ev['trigger_peak_nav']:,.2f}，回撤 {ev['trigger_drawdown'] * 100:.2f}%），"
                f"清仓空仓起始日 `{flat_desc}` -> {restart_desc}"
            )
    else:
        lines.append("- 无熔断触发记录")

    if report.skipped_unaffordable_symbols:
        lines.extend(["", "## 策略前置过滤高价股（资金不足一手上限，跳过）"])
        for sym_label, cnt in sorted(report.skipped_unaffordable_symbols.items()):
            lines.append(f"- {sym_label}：累计跳过 {cnt} 个信号日（资金不足一手上限，跳过）")

    if report.rejected_orders_detail:
        lines.extend(["", "## 撮合拒单明细"])
        for r in report.rejected_orders_detail:
            lines.append(
                f"- 信号日 `{r['signal_date']}` / 执行日 `{r['exec_date']}`：{r['symbol']}({r['name']}) "
                f"{r['side']} {r['shares']}股（当时净值 ¥{r['nav']:,.2f}），原因：{r['reason']}"
            )

    return "\n".join(lines) + "\n"


def handle_backtest(
    cfg_mgr: ConfigManager,
    db: QuantDatabase,
    start_date: str = "2021-01-01",
    end_date: str = "2026-11-22",
) -> None:
    """运行历史回测并输出绩效对比报告。"""
    engine = BacktestEngine(cfg_mgr, db)
    try:
        report = engine.run(start_date=start_date, end_date=end_date)
    except ValueError as exc:
        console.print(f"[red]回测无法启动：{exc}[/red]")
        return

    if report.is_synthetic_data:
        console.print(
            "[yellow]注意：当前回测使用了标有 SYNTHETIC_DEMO 的离线合成演示行情，仅用于流程与逻辑验证。[/yellow]"
        )

    table = Table(title=f"A 股波段动量轮动回测报告 ({report.start_date} ~ {report.end_date})", show_lines=True)
    table.add_column("绩效指标", style="cyan", overflow="fold")
    table.add_column("数值", justify="right", style="white", overflow="fold")
    table.add_row("初始资金", f"¥{report.initial_capital:,.2f}")
    table.add_row("期末净值", f"¥{report.final_nav:,.2f}")
    table.add_row("策略累计收益率", f"{report.total_return * 100:+.2f}%")
    table.add_row("策略年化收益率", f"{report.annualized_return * 100:+.2f}%")
    table.add_row(f"沪深300基准({BENCHMARK_SYMBOL})累计收益", f"{report.benchmark_return * 100:+.2f}%")
    table.add_row("超额收益 (Alpha)", f"{report.excess_return * 100:+.2f}%")
    table.add_row("最大回撤", f"{report.max_drawdown * 100:.2f}%")
    table.add_row("年化波动率", f"{report.annualized_volatility * 100:.2f}%")
    table.add_row("夏普比率 (Rf=2%)", f"{report.sharpe_ratio:.3f}")
    table.add_row("闭环胜率", f"{report.win_rate * 100:.2f}% ({report.closed_sell_trades} 笔卖出)")
    table.add_row("成交 / 拒单笔数", f"{report.total_filled_trades} / {report.total_rejected_orders}")
    table.add_row("年化换手率", f"{report.annualized_turnover * 100:.1f}%")
    table.add_row("累计闲置现金利息", f"¥{report.total_cash_interest:,.2f}")
    table.add_row("总摩擦成本（佣金+印花税+过户费）", f"¥{report.total_fees:,.2f}")
    table.add_row("熔断触发次数", str(len(report.kill_switch_dates)))
    console.print(table)

    # 额外打印：熔断触发日期与重启记录
    ks_table = Table(title="熔断触发日期与重启记录", show_lines=True)
    # 控制台仅保留关键列（80 列宽终端也不折断日期与金额）；冷静期与新基准净值见 backtest_report.md
    ks_table.add_column("#", justify="center", style="cyan", no_wrap=True)
    ks_table.add_column("触发日", no_wrap=True)
    ks_table.add_column("触发净值", justify="right", no_wrap=True)
    ks_table.add_column("回撤", justify="right", no_wrap=True)
    ks_table.add_column("空仓起日", no_wrap=True)
    ks_table.add_column("重启日", no_wrap=True)
    if report.kill_switch_events:
        for i, ev in enumerate(report.kill_switch_events, start=1):
            ks_table.add_row(
                str(i),
                str(ev["trigger_date"]),
                f"¥{ev['trigger_nav']:,.2f}",
                f"{ev['trigger_drawdown'] * 100:.2f}%",
                str(ev.get("flat_date") or "-"),
                str(ev.get("restart_date") or "未重启"),
            )
    else:
        ks_table.add_row("-", "无熔断触发", "-", "-", "-", "-")
    console.print(ks_table)

    if report.skipped_unaffordable_symbols:
        skipped_str = "、".join(
            f"{k}({v}日)" for k, v in sorted(report.skipped_unaffordable_symbols.items())
        )
        console.print(f"[dim]策略前置跳过高价股（资金不足一手上限，跳过）：{skipped_str}[/dim]")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "backtest_report.md"
    out_path.write_text(_format_backtest_markdown(report), encoding="utf-8")
    console.print(f"[green]回测报告已导出至：{out_path}[/green]")


def _render_paper_snapshot(sim: PaperTradingSimulator) -> None:
    snap = sim.get_snapshot()
    acct = snap["account"]
    kill_tag = "[red]已触发锁定（需人工重置）[/red]" if acct["kill_switch_active"] else "[green]正常[/green]"

    summary = Table(title="模拟资金账户总览", show_lines=True)
    summary.add_column("项目", style="cyan")
    summary.add_column("数值", justify="right")
    summary.add_row("初始模拟资金", f"¥{acct['initial_capital']:,.2f}")
    summary.add_row("当前总净值", f"¥{acct['total_nav']:,.2f}")
    summary.add_row("可用现金", f"¥{acct['cash']:,.2f}")
    summary.add_row("持仓市值", f"¥{acct['market_value']:,.2f}")
    summary.add_row("累计收益率", f"{acct['total_return'] * 100:+.2f}%")
    summary.add_row("当前回撤", f"{acct['drawdown'] * 100:.2f}%")
    summary.add_row("风控熔断状态", kill_tag)
    summary.add_row("最新运行日期", acct["last_trade_date"] or "(尚未运行)")
    console.print(summary)

    pos_list = snap["positions"]
    if pos_list:
        ptable = Table(title="当前模拟持仓明细（强制 T+1 校验）", show_lines=True)
        ptable.add_column("代码", style="cyan")
        ptable.add_column("名称")
        ptable.add_column("板块")
        ptable.add_column("股数", justify="right")
        ptable.add_column("成本价", justify="right")
        ptable.add_column("最新价", justify="right")
        ptable.add_column("浮盈%", justify="right")
        ptable.add_column("买入日")
        ptable.add_column("T+1状态")
        for p in pos_list:
            ptable.add_row(
                p["symbol"],
                p["name"],
                p["sector"],
                str(p["shares"]),
                f"{p['avg_cost']:.3f}",
                f"{p['last_price']:.3f}",
                f"{p['pnl_pct'] * 100:+.2f}%",
                p["last_buy_date"],
                "当日锁定" if p["t1_locked"] else "可卖",
            )
        console.print(ptable)

    nav_hist = snap["nav_history"]
    if nav_hist:
        last_brief = nav_hist[-1].get("brief_text", "")
        if last_brief:
            console.print(Panel(last_brief, title=f"最新每日简报 ({len(last_brief)} 字)", border_style="blue"))


def handle_paper(
    cfg_mgr: ConfigManager,
    db: QuantDatabase,
    action: Optional[str] = None,
    trade_date: Optional[str] = None,
    confirm_code: str = "",
    fetch_before_run: bool = False,
    quiet: bool = False,
) -> int:
    """模拟资金试运行交互与命令行控制。"""
    sim = PaperTradingSimulator(cfg_mgr, db)

    if action == "status":
        _render_paper_snapshot(sim)
        return 0
    if action == "run":
        try:
            if fetch_before_run:
                if not quiet:
                    console.print("[cyan]日结前正在增量同步最新行情...[/cyan]")
                try:
                    MarketCollector(cfg_mgr, db).sync_universe(
                        progress_cb=None if quiet else (lambda msg: console.print(f"  {msg}"))
                    )
                except Exception as exc:
                    logging.warning("日结前增量同步行情失败，将继续使用本地缓存数据: %s", exc)
                    if not quiet:
                        console.print(f"[yellow]行情增量同步失败（{exc}），将继续使用本地缓存运行。[/yellow]")

            res = sim.run_daily_cycle(trade_date=trade_date, use_live_news=True)
            if quiet:
                print(
                    f"[OK] {res['trade_date']} nav={res['total_nav']:.2f} "
                    f"pet_brief={res.get('pet_brief_path') or '-'}"
                )
                return 0

            console.print(Panel(res["brief"], title=f"盘后模拟完成 ({res['trade_date']})", border_style="green"))
            if res.get("brief_path"):
                console.print(f"[dim]简报已保存至: {res['brief_path']}[/dim]")
            if res.get("pet_brief_path"):
                console.print(f"[dim]桌宠同步 JSON 已保存至: {res['pet_brief_path']}[/dim]")
            _render_paper_snapshot(sim)
            return 0
        except Exception as exc:
            logging.exception("盘后模拟日结运行失败")
            if quiet:
                print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
            else:
                console.print(f"[red]盘后模拟日结运行失败：{exc}[/red]")
            return 1
    if action == "week":
        results = sim.run_one_week_simulation(days=5, use_live_news=False)
        for r in results:
            console.print(f"[cyan]{r['trade_date']}[/cyan] -> {r['brief']}")
        _render_paper_snapshot(sim)
        return 0
    if action == "reset-account":
        sim.reset_account()
        console.print("[green]模拟账户已重置为初始资金。[/green]")
        return 0
    if action == "reset-kill":
        ok, msg = sim.reset_kill_switch(confirm_code)
        console.print(f"[{'green' if ok else 'red'}]{msg}[/{'green' if ok else 'red'}]")
        return 0 if ok else 1

    while True:
        _render_paper_snapshot(sim)
        console.print(
            "\n[bold]模拟盘（Paper Trading）操作：[/bold]\n"
            "  [1] 执行最新交易日盘后分析与模拟调仓\n"
            "  [2] 一键运行 1 周（5 个交易日）连续模拟试运行\n"
            "  [3] 查看最近 10 笔模拟成交流水\n"
            "  [4] 人工确认解除风控熔断（Kill Switch）\n"
            "  [5] 重置模拟账户（恢复初始模拟资金）\n"
            "  [0] 返回主菜单"
        )
        choice = input("请选择操作 [0-5]: ").strip()
        try:
            if choice == "1":
                res = sim.run_daily_cycle(trade_date=trade_date, use_live_news=True)
                console.print(Panel(res["brief"], title=f"简报 ({len(res['brief'])} 字)", border_style="green"))
                if res["brief_path"]:
                    console.print(f"[dim]简报已保存至: {res['brief_path']}[/dim]")
                if res.get("pet_brief_path"):
                    console.print(f"[dim]桌宠同步 JSON 已保存至: {res['pet_brief_path']}[/dim]")
            elif choice == "2":
                results = sim.run_one_week_simulation(days=5, use_live_news=False)
                for r in results:
                    console.print(Panel(r["brief"], title=f"模拟日 {r['trade_date']}", border_style="cyan"))
            elif choice == "3":
                snap = sim.get_snapshot()
                otable = Table(title="最近模拟成交流水", show_lines=True)
                otable.add_column("执行日")
                otable.add_column("代码")
                otable.add_column("方向")
                otable.add_column("股数", justify="right")
                otable.add_column("成交价", justify="right")
                otable.add_column("总费用", justify="right")
                otable.add_column("状态")
                otable.add_column("原因", max_width=32)
                for o in snap["recent_orders"][:10]:
                    otable.add_row(
                        o["exec_date"],
                        o["symbol"],
                        o["side"],
                        str(o["shares"]),
                        f"{o['exec_price']:.3f}",
                        f"{o['total_fee']:.2f}",
                        o["status"],
                        o["reason"],
                    )
                console.print(otable)
            elif choice == "4":
                code = input("  请输入人工确认口令 CONFIRM_RESET 以解除熔断: ").strip()
                ok, msg = sim.reset_kill_switch(code)
                console.print(f"[{'green' if ok else 'red'}]{msg}[/{'green' if ok else 'red'}]")
            elif choice == "5":
                confirm = input("  确认清空模拟盘全部持仓与净值记录并重置? (y/N): ").strip().lower()
                if confirm == "y":
                    sim.reset_account()
                    console.print("[green]模拟账户已重置。[/green]")
            elif choice == "0":
                break
            else:
                console.print("[red]无效选项。[/red]")
        except Exception as exc:
            console.print(f"[red]操作失败：{exc}[/red]")
    return 0


def run_interactive_menu(cfg_mgr: ConfigManager, db: QuantDatabase) -> None:
    """交互式主菜单。"""
    while True:
        mode_text = (
            "[green]Agnes AI 在线增强模式[/green]"
            if cfg_mgr.is_agnes_configured()
            else "[yellow]安全降级/离线占位模式（未填 API Key，纯量化正常运行）[/yellow]"
        )
        cfg = cfg_mgr.get()
        console.print(
            Panel(
                f"运行模式：{mode_text}\n"
                f"外部持久化目录：{PROJECT_ROOT}（config / data / logs / reports）\n"
                f"API 密钥：{mask_secret(cfg.agnes_api_key)}   "
                f"初始资金：¥{cfg.initial_capital:,.0f}   "
                f"单票上限：{cfg.risk.max_single_stock_pct * 100:.0f}%   "
                f"熔断回撤：{cfg.risk.max_portfolio_drawdown_pct * 100:.0f}%",
                title="AI 自动投资（A 股量化与智能决策系统 V1 MVP）",
                border_style="cyan",
            )
        )
        console.print(
            "  [1] 系统配置与 Agnes API 连通性测速 (`config`)\n"
            "  [2] 拉取 / 增量更新 A 股日线行情 (`fetch`)\n"
            "  [3] 测试 Agnes 新闻排雷、冲突识别与防注入样本 (`analyze`)\n"
            "  [4] 运行 2021–2026 历史回测与沪深300对比 (`backtest`)\n"
            "  [5] 模拟资金试运行（1周演练 / 每日简报 / 账户查看）(`paper`)\n"
            "  [6] 滚动样本外验证 Walk-Forward（约 3–4 分钟，零前瞻）(`walkforward`)\n"
            "  [0] 退出系统"
        )
        choice = input("请选择功能 [0-6]: ").strip()
        if choice == "1":
            handle_config(cfg_mgr)
        elif choice == "2":
            use_demo = input("  直接拉取实时行情(回车) 或 生成离线演示行情(输入 demo): ").strip().lower() == "demo"
            handle_fetch(cfg_mgr, db, use_demo=use_demo)
        elif choice == "3":
            handle_analyze(cfg_mgr, db)
        elif choice == "4":
            handle_backtest(cfg_mgr, db)
        elif choice == "5":
            handle_paper(cfg_mgr, db)
        elif choice == "6":
            handle_walkforward([])
        elif choice == "0":
            console.print("已安全退出。")
            break
        else:
            console.print("[red]无效输入，请输入 0-6。[/red]")


def build_parser() -> argparse.ArgumentParser:
    frozen = getattr(sys, "frozen", False)
    parser = argparse.ArgumentParser(
        prog="AI_AutoInvest.exe" if frozen else "python main.py",
        description="AI 自动投资（A 股量化与智能决策系统）V1 MVP",
    )
    sub = parser.add_subparsers(dest="command")

    p_cfg = sub.add_parser("config", help="应用内配置管理与 Agnes API 连通性测速")
    p_cfg.add_argument("--show", action="store_true", help="仅查看当前脱敏配置")
    p_cfg.add_argument("--test", action="store_true", help="执行一键连通性测速")

    p_fetch = sub.add_parser("fetch", help="增量拉取或缓存 A 股日线行情")
    p_fetch.add_argument("--start", default="2021-01-01", help="起始日期 YYYY-MM-DD")
    p_fetch.add_argument("--demo", action="store_true", help="生成离线演示合成行情（无网测试用）")

    p_ana = sub.add_parser("analyze", help="运行 Agnes 新闻排雷与防注入测试样本")
    p_ana.add_argument("--case", default="all", help="指定样本 key 或 all")

    p_bt = sub.add_parser("backtest", help="运行 2021–2026 历史回测")
    p_bt.add_argument("--start", default="2021-01-01", help="回测起始日期")
    p_bt.add_argument("--end", default="2026-11-22", help="回测结束日期")

    p_pp = sub.add_parser("paper", help="模拟资金试运行（Paper Trading）")
    p_pp.add_argument(
        "--action",
        choices=["status", "run", "week", "reset-account", "reset-kill"],
        default=None,
        help="非交互子动作；省略则进入模拟盘交互菜单",
    )
    p_pp.add_argument("--date", default=None, help="指定运行交易日 YYYY-MM-DD")
    p_pp.add_argument("--confirm", default="", help="解除熔断确认口令 (CONFIRM_RESET)")
    p_pp.add_argument("--fetch", action="store_true", help="运行日结前先增量拉取最新行情")
    p_pp.add_argument("--quiet", action="store_true", help="静默模式，适合桌面宠物/定时任务后台调用")

    p_wf = sub.add_parser(
        "walkforward",
        help="滚动样本外验证（12M 训练 / 3M 测试，零前瞻）；其后参数透传给 walk_forward.py",
        add_help=False,
    )
    p_wf.add_argument("wf_args", nargs=argparse.REMAINDER, help="walk_forward.py 参数，如 --train-months 12")

    return parser


def handle_walkforward(wf_args: Optional[list[str]] = None) -> int:
    """运行滚动样本外验证（Walk-Forward OOS），与源码 `python walk_forward.py` 行为一致。"""
    from walk_forward import main as walk_forward_main

    return walk_forward_main(list(wf_args or []))


def main(argv: Optional[list[str]] = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # walkforward 的参数原样透传给 walk_forward.py（含 --help），在加载配置/数据库前直接分派。
    if raw[:1] == ["walkforward"]:
        return handle_walkforward(raw[1:])

    parser = build_parser()
    args = parser.parse_args(argv)

    cfg_mgr = ConfigManager()
    cfg_mgr.load()
    if not getattr(args, "quiet", False):
        notice = cfg_mgr.missing_credentials_message()
        if notice:
            console.print(notice, style="yellow", markup=False)
    db = QuantDatabase()

    if args.command is None:
        run_interactive_menu(cfg_mgr, db)
        return 0
    if args.command == "config":
        handle_config(cfg_mgr, show_only=args.show, test_only=args.test)
        return 0
    if args.command == "fetch":
        handle_fetch(cfg_mgr, db, start_date=args.start, use_demo=args.demo)
        return 0
    if args.command == "analyze":
        handle_analyze(cfg_mgr, db, case_filter=args.case)
        return 0
    if args.command == "backtest":
        handle_backtest(cfg_mgr, db, start_date=args.start, end_date=args.end)
        return 0
    if args.command == "walkforward":
        return handle_walkforward(args.wf_args)
    if args.command == "paper":
        return handle_paper(
            cfg_mgr,
            db,
            action=args.action,
            trade_date=args.date,
            confirm_code=args.confirm,
            fetch_before_run=args.fetch,
            quiet=args.quiet,
        )

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
