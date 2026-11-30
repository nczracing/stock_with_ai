"""V1 MVP 核心规则、风控网关、安全降级与端到端闭环测试。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from backtest.engine import BacktestEngine
from collectors.market_collector import MarketCollector
from collectors.news_collector import get_builtin_test_samples
from core.config_manager import (
    AppConfig,
    ConfigManager,
    mask_secret,
    resolve_pet_brief_path,
    resolve_runtime_root,
)
from core.database import QuantDatabase
from core.models import AgnesAnalysisResult, DailyBar, NewsItem, ProposedOrder, TradeExecution
from features.agnes_analyzer import AgnesAnalyzer, compute_sentiment_decay
from paper_trading.simulator import (
    PaperTradingSimulator,
    _build_pet_speech_text,
    _deduplicate_reasons,
    _determine_alert_level,
    _resolve_next_trade_date,
)
from risk.risk_gateway import (
    RiskGateway,
    calculate_fees,
    execute_order_with_a_share_rules,
    floor_lot,
)
from strategies.momentum_rotation import MomentumRotationStrategy, is_effective_ma_breakdown


def test_mask_secret_and_offline_connectivity(tmp_path: Path) -> None:
    assert mask_secret("sk-1234567890abcd1234") == "sk-****1234"
    assert "未配置" in mask_secret("")

    cfg_mgr = ConfigManager(tmp_path / "app_config.json")
    cfg = cfg_mgr.load()
    assert cfg.initial_capital == 100000.0

    # 未配置密钥时安全进入离线降级模式
    conn_res = cfg_mgr.test_agnes_connectivity()
    assert conn_res.ok is False
    assert conn_res.mode == "offline_degraded"

    # 配置密钥后脱敏持久化，且模拟 HTTP 200 连通成功
    cfg.agnes_api_base_url = "https://mock.agnes.local/v1"
    cfg.agnes_api_key = "sk-test-secret-9988"
    cfg_mgr.save(cfg)
    assert cfg_mgr.summary_dict()["AGNES_API_KEY"] == "sk-****9988"

    mock_resp = httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})
    with patch("httpx.Client.post", return_value=mock_resp):
        ok_res = cfg_mgr.test_agnes_connectivity()
    assert ok_res.ok is True
    assert ok_res.mode == "connected"
    assert ok_res.latency_ms is not None


def test_agnes_analyzer_schema_validation_and_safe_degradation(tmp_path: Path) -> None:
    cfg_mgr = ConfigManager(tmp_path / "app_config.json")
    db = QuantDatabase(tmp_path / "quant.db")
    analyzer = AgnesAnalyzer(cfg_mgr, db)
    samples = get_builtin_test_samples()

    # 1. 无新闻覆盖 -> 安全降级
    res_no_news = analyzer.analyze("512890", [])
    assert res_no_news.mode == "degraded_quant_only"
    assert res_no_news.sentiment_score == 0.0
    assert res_no_news.veto is False

    # 2. 未填 API Key 时遇到提示注入样本 -> 安全降级且记录注入检测标记
    inj_items = samples["case_5_prompt_injection"]["items"]
    res_offline_inj = analyzer.analyze("510300", inj_items)  # type: ignore[arg-type]
    assert res_offline_inj.mode == "degraded_quant_only"
    assert res_offline_inj.prompt_injection_detected is True

    # 3. 弱模型返回缺字段非法 JSON -> 严格校验失败并自动安全降级
    cfg = cfg_mgr.get()
    cfg.agnes_api_base_url = "https://mock.agnes.local/v1"
    cfg.agnes_api_key = "sk-mock-1234"
    cfg_mgr.save(cfg)

    bad_llm_resp = httpx.Response(
        200,
        json={"choices": [{"message": {"content": '{"risk_score": 8, "summary": "missing event_type"}'}}]},
    )
    with patch("httpx.Client.post", return_value=bad_llm_resp):
        res_bad = analyzer.analyze("601318", samples["case_1_veto_investigation"]["items"])  # type: ignore[arg-type]
    assert res_bad.mode == "degraded_quant_only"
    assert res_bad.warning is not None
    assert res_bad.risk_score == 0
    assert res_bad.veto is False

    # 4. 合法强约束 JSON 正常解析：risk_score >= 7 触发一票否决；< 7 不触发否决也不正向加权
    import json

    good_payload = {
        "risk_score": 9,
        "event_type": "监管立案与业绩预亏",
        "summary": "收到证监会立案告知书且年度业绩预亏，触发重大风险一票否决。",
        "noise_filtered": False,
        "prompt_injection_detected": False,
        "narrative_conflict": False,
        "veto_reasons": ["监管处罚/立案调查", "业绩暴雷/大幅预亏"],
    }
    good_llm_resp = httpx.Response(
        200,
        json={"choices": [{"message": {"content": json.dumps(good_payload, ensure_ascii=False)}}]},
    )
    with patch("httpx.Client.post", return_value=good_llm_resp):
        res_good = analyzer.analyze("601318", samples["case_1_veto_investigation"]["items"])  # type: ignore[arg-type]
    assert res_good.mode == "agnes_api"
    assert res_good.risk_score == 9
    assert res_good.event_type == "监管立案与业绩预亏"
    assert res_good.veto is True
    assert res_good.sentiment_score == 0.0
    assert "监管处罚/立案调查" in res_good.veto_reasons

    low_risk_payload = {
        "risk_score": 4,
        "event_type": "一般市场波动",
        "summary": "存在轻微机构分歧但无黑天鹅风险，不触发否决。",
        "noise_filtered": False,
        "prompt_injection_detected": False,
        "narrative_conflict": True,
        "veto_reasons": [],
    }
    low_llm_resp = httpx.Response(
        200,
        json={"choices": [{"message": {"content": json.dumps(low_risk_payload, ensure_ascii=False)}}]},
    )
    with patch("httpx.Client.post", return_value=low_llm_resp):
        res_low = analyzer.analyze("512480", samples["case_4_social_irony_noise"]["items"])  # type: ignore[arg-type]
    assert res_low.mode == "agnes_api"
    assert res_low.risk_score == 4
    assert res_low.veto is False
    assert res_low.veto_reasons == []

    # 5. 2-3 日情绪衰减窗口验证
    assert compute_sentiment_decay("2026-11-20T18:00:00", "2026-11-20") == pytest.approx(1.0)
    assert compute_sentiment_decay("2026-11-20T18:00:00", "2026-11-21") == pytest.approx(2.0 / 3.0)
    assert compute_sentiment_decay("2026-11-20T18:00:00", "2026-11-23") == pytest.approx(0.0)


def test_a_share_rules_and_risk_gateway() -> None:
    cfg = AppConfig()
    gateway = RiskGateway(cfg)

    # 100 股整手 & 费用差异（股票收印花税，ETF 免印花税）
    assert floor_lot(299) == 200
    assert floor_lot(99) == 0
    _, stamp_stock, trans_stock, _ = calculate_fees("SELL", "stock", 100000.0, cfg.trading)
    _, stamp_etf, trans_etf, _ = calculate_fees("SELL", "etf", 100000.0, cfg.trading)
    assert stamp_stock > 0 and trans_stock > 0
    assert stamp_etf == 0.0 and trans_etf == 0.0

    # T+1 与涨跌停撮合测试
    positions = {
        "600519": {"shares": 100, "avg_cost": 1500.0, "last_buy_date": "2026-11-20"}
    }
    sell_order = ProposedOrder(
        symbol="600519",
        name="贵州茅台",
        asset_type="stock",
        sector="消费-白酒",
        side="SELL",
        shares=100,
        limit_pct=0.10,
        ref_price=1500.0,
    )
    # 当天买入当天不可卖出
    exe_same_day = execute_order_with_a_share_rules(
        sell_order, "2026-11-20", "2026-11-20", 1510.0, 1500.0, 50000.0, positions, cfg.trading
    )
    assert exe_same_day.status == "REJECTED"
    assert "T+1" in exe_same_day.reason

    # 跌停不可卖出
    exe_limit_down = execute_order_with_a_share_rules(
        sell_order, "2026-11-20", "2026-11-21", 1350.0, 1500.0, 50000.0, positions, cfg.trading
    )
    assert exe_limit_down.status == "REJECTED"
    assert "跌停" in exe_limit_down.reason

    # 次日正常价格可卖出
    exe_ok = execute_order_with_a_share_rules(
        sell_order, "2026-11-20", "2026-11-21", 1520.0, 1500.0, 50000.0, positions, cfg.trading
    )
    assert exe_ok.status == "FILLED"

    # 风控硬止损 (-8%) + 现金缓冲 (10%) + 单票上限 (20%) + -12% 熔断
    buy_huge_stock = ProposedOrder(
        symbol="600036",
        name="招商银行",
        asset_type="stock",
        sector="金融-银行",
        side="BUY",
        shares=2000,  # 2000 * 35 = 70000 (70% > 20% 上限)
        limit_pct=0.10,
        ref_price=35.0,
    )
    pos_losing = {
        "601318": {
            "symbol": "601318",
            "name": "中国平安",
            "asset_type": "stock",
            "sector": "金融-保险",
            "shares": 300,
            "avg_cost": 50.0,
            "last_buy_date": "2026-11-18",
        }
    }
    report = gateway.evaluate_and_filter(
        exec_date="2026-11-21",
        proposed_orders=[buy_huge_stock],
        current_positions=pos_losing,
        latest_prices={"601318": 45.0, "600036": 35.0},  # 601318 浮亏 -10% <= -8%
        current_cash=86500.0,  # nav = 86500 + 300*45 = 100000
        peak_nav=100000.0,
        kill_switch_already_active=False,
    )
    assert len(report.triggered_stop_losses) == 1
    assert any(o.symbol == "601318" and o.side == "SELL" and o.forced_by_risk for o in report.approved_orders)
    buy_600036 = next(o for o in report.approved_orders if o.symbol == "600036")
    # 20% 上限 = 20000元 / 35元 ≈ 571股 -> 向下取整 500股
    assert buy_600036.shares == 500

    # 回撤 -15% 触发熔断，买单全被拦截
    kill_report = gateway.evaluate_and_filter(
        exec_date="2026-11-21",
        proposed_orders=[buy_huge_stock],
        current_positions={},
        latest_prices={"600036": 35.0},
        current_cash=85000.0,
        peak_nav=100000.0,
        kill_switch_already_active=False,
    )
    assert kill_report.kill_switch_triggered is True
    assert kill_report.kill_switch_active is True
    assert all(o.side != "BUY" for o in kill_report.approved_orders)


def test_end_to_end_backtest_and_paper_trading_week(tmp_path: Path) -> None:
    cfg_mgr = ConfigManager(tmp_path / "app_config.json")
    cfg_mgr.load()
    db = QuantDatabase(tmp_path / "quant.db")

    collector = MarketCollector(cfg_mgr, db)
    inserted = collector.seed_synthetic_demo_data(start_date="2024-01-02", end_date="2026-11-20")
    assert inserted > 0

    # 回测闭环验证
    bt = BacktestEngine(cfg_mgr, db).run(start_date="2024-01-02", end_date="2026-11-20")
    assert bt.trading_days > 200
    assert bt.final_nav > 0
    assert bt.total_filled_trades > 0
    assert bt.total_cash_interest > 0
    assert bt.annualized_turnover > 0
    assert bt.is_synthetic_data is True

    # 模拟盘 1 周（5 个交易日）闭环验证 + 300字简报 + 利息/过滤原因新行 + 熔断人工重置
    sim = PaperTradingSimulator(cfg_mgr, db, pet_brief_path=tmp_path / "dist" / "latest_pet_brief.json")
    week_results = sim.run_one_week_simulation(days=5, use_live_news=False)
    assert len(week_results) == 5
    for res in week_results:
        assert len(res["brief"]) <= 300
        assert res["total_nav"] > 0
        assert res["brief_path"] is not None
        brief_md = Path(res["brief_path"]).read_text(encoding="utf-8")
        assert "当日现金利息收益：" in brief_md
        assert "触发过滤原因：" in brief_md

    ok_bad, _ = sim.reset_kill_switch("WRONG")
    assert ok_bad is False
    ok_good, _ = sim.reset_kill_switch("CONFIRM_RESET")
    assert ok_good is True


def test_frozen_exe_external_persistence_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import core.config_manager as cm

    # 1. 环境变量显式覆写
    custom_home = tmp_path / "custom_home"
    monkeypatch.setenv("AI_INVEST_HOME", str(custom_home))
    assert resolve_runtime_root() == custom_home.resolve()
    monkeypatch.delenv("AI_INVEST_HOME")

    # 2. 模拟冻结 .exe 模式：若 .exe 同级已有外部持久化配置，优先使用同级目录
    exe_dir = tmp_path / "portable_app"
    (exe_dir / "config").mkdir(parents=True)
    (exe_dir / "config" / "app_config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cm.sys, "frozen", True, raising=False)
    monkeypatch.setattr(cm.sys, "executable", str(exe_dir / "AI自动投资系统.exe"))
    assert resolve_runtime_root() == exe_dir

    # 3. 模拟冻结 .exe 模式（无同级数据时同样落盘到 .exe 同级目录，不依赖任何硬编码本机路径）
    fresh_dir = tmp_path / "fresh_dist"
    fresh_dir.mkdir(parents=True)
    monkeypatch.setattr(cm.sys, "executable", str(fresh_dir / "AI自动投资系统.exe"))
    assert resolve_runtime_root() == fresh_dir


def test_high_price_stock_prefilter_skips_unaffordable_lot() -> None:
    import pandas as pd

    cfg = AppConfig(initial_capital=100000.0)
    strategy = MomentumRotationStrategy(cfg)

    dates = pd.date_range("2025-01-01", periods=70, freq="B").strftime("%Y-%m-%d").tolist()
    # 贵州茅台（1750 元，一手 17.5 万 > 2 万单票上限），构造强劲上升趋势
    moutai_closes = [1500.0 + i * 5.0 for i in range(70)]
    etf_closes = [1.0 + i * 0.005 for i in range(70)]
    bars_by_symbol = {
        "600519": pd.DataFrame(
            {"trade_date": dates, "close": moutai_closes, "amount": [5e9] * 70}
        ),
        "510300": pd.DataFrame(
            {"trade_date": dates, "close": etf_closes, "amount": [3e9] * 70}
        ),
    }

    allocs, orders = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_by_symbol,
        current_positions={},
        total_equity=100000.0,
        ai_results=None,
    )
    alloc_map = {a.symbol: a for a in allocs}
    assert "600519" in alloc_map
    assert alloc_map["600519"].final_target_weight == 0.0
    assert "资金不足一手上限，跳过" in alloc_map["600519"].reason
    assert all(o.symbol != "600519" for o in orders)
    assert any(o.symbol == "510300" and o.side == "BUY" for o in orders)


def test_market_collector_retry_and_random_sleep(tmp_path: Path) -> None:
    from core.models import DailyBar

    cfg_mgr = ConfigManager(tmp_path / "app_config.json")
    cfg_mgr.load()
    db = QuantDatabase(tmp_path / "quant.db")
    collector = MarketCollector(cfg_mgr, db)

    call_count = 0
    sample_bar = DailyBar(
        symbol="510300",
        trade_date="2026-11-20",
        open=4.1,
        high=4.2,
        low=4.0,
        close=4.15,
        volume=1e7,
        amount=4.15e7,
        pct_chg=1.2,
        is_synthetic=False,
    )

    def flaky_fetch(symbol: str, start_ymd: str, end_ymd: str):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise ConnectionError("rate limit")
        return [sample_bar], "akshare_em"

    sleep_calls: list[float] = []
    with patch.object(collector, "_fetch_etf_from_ak", side_effect=flaky_fetch), patch(
        "collectors.market_collector.time.sleep", side_effect=lambda s: sleep_calls.append(s)
    ):
        res = collector.sync_symbol("510300", "etf", start_date="2026-11-01", end_date="2026-11-20", max_retries=2)

    assert res["status"] == "updated"
    assert res["attempts"] == 3
    assert len(sleep_calls) == 2
    assert all(0.3 <= s <= 0.5 for s in sleep_calls)


def test_v3_low_frequency_and_benchmark_regime_filter() -> None:
    import pandas as pd

    cfg = AppConfig(initial_capital=100000.0)
    strategy = MomentumRotationStrategy(cfg)
    gateway = RiskGateway(cfg)

    dates = pd.date_range("2025-01-01", periods=70, freq="B").strftime("%Y-%m-%d").tolist()
    up_closes = [1.0 + i * 0.01 for i in range(70)]
    # 512480 温和慢涨且最后两日仍站稳 MA10 上方，但排名落后于 512890，用来检验正常轮动锁定期
    flat_hold_closes = [1.35 + (i % 2) * 0.002 for i in range(70)]

    # 1. 最短持有期锁定（未满 5 日且未破位止损时禁止常规卖出；AI 一票否决/止损破位可豁免）
    bars_map = {
        "512480": pd.DataFrame({"trade_date": dates, "close": flat_hold_closes, "amount": [3e9] * 70}),
        "512890": pd.DataFrame({"trade_date": dates, "close": up_closes, "amount": [1e9] * 70}),
    }
    pos_locked = {
        "512480": {"shares": 10000, "avg_cost": 1.35, "last_buy_date": dates[-3], "holding_days": 3}
    }
    _, orders_locked = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_map,
        current_positions=pos_locked,
        total_equity=100000.0,
        ai_results=None,
    )
    assert all(not (o.symbol == "512480" and o.side == "SELL") for o in orders_locked)

    # AI 一票否决（risk_score >= 7）绕过最短持有期锁定
    veto_res = AgnesAnalysisResult(
        symbol="512480", risk_score=8, event_type="行业重大利空", veto=True, veto_reasons=["行业重大利空"], mode="agnes_api"
    )
    _, orders_veto = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_map,
        current_positions=pos_locked,
        total_equity=100000.0,
        ai_results={"512480": veto_res},
    )
    assert any(o.symbol == "512480" and o.side == "SELL" for o in orders_veto)

    # 2. 调仓死区阈值（偏离 < 10% 跳过微调）
    # 512890 在单标的牛市中上限 50%，若当前持仓约 45%（偏离 5% < 10%），不产生买卖微调单
    pos_near_target = {
        "512890": {
            "shares": int((45000.0 / up_closes[-1]) // 100 * 100),
            "avg_cost": up_closes[-1],
            "last_buy_date": dates[-12],
            "holding_days": 12,
        }
    }
    _, orders_deadband = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol={"512890": bars_map["512890"]},
        current_positions=pos_near_target,
        total_equity=100000.0,
        ai_results=None,
    )
    assert len(orders_deadband) == 0

    # 3. 沪深300 < MA60 熊市过滤：总仓位压缩至 <= 50%，且仅允许防御标的 512890
    bear_bench_df = pd.DataFrame({"trade_date": dates, "close": [4000.0 - i * 10.0 for i in range(70)]})
    bars_bull_assets = {
        "512480": pd.DataFrame({"trade_date": dates, "close": up_closes, "amount": [3e9] * 70}),
        "512890": pd.DataFrame({"trade_date": dates, "close": up_closes, "amount": [1e9] * 70}),
    }
    allocs_bear, orders_bear = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_bull_assets,
        current_positions={},
        total_equity=100000.0,
        ai_results=None,
        benchmark_df=bear_bench_df,
    )
    alloc_bear_map = {a.symbol: a for a in allocs_bear}
    assert alloc_bear_map["512480"].final_target_weight == 0.0
    assert alloc_bear_map["512890"].final_target_weight <= 0.50 + 1e-6
    assert sum(a.final_target_weight for a in allocs_bear) <= 0.50 + 1e-6
    assert all(o.symbol == "512890" for o in orders_bear if o.side == "BUY")

    # 4. 熔断重启前置条件：满 20 日但 000300 低于 MA20 与 MA60 时不允许重启；站上 MA20 或 MA60 后允许重启
    ok_bear, _ = gateway.can_restart_after_kill_switch(20, benchmark_above_ma20=False, benchmark_above_ma60=False)
    assert ok_bear is False
    ok_ma20, _ = gateway.can_restart_after_kill_switch(20, benchmark_above_ma20=True, benchmark_above_ma60=False)
    assert ok_ma20 is True
    ok_wait, _ = gateway.can_restart_after_kill_switch(19, benchmark_above_ma20=True, benchmark_above_ma60=True)
    assert ok_wait is False


def test_v4_cash_management_and_50pct_etf_allocation(tmp_path: Path) -> None:
    import pandas as pd

    cfg = AppConfig(initial_capital=100000.0)
    assert cfg.risk.max_sector_etf_pct == pytest.approx(0.50)
    assert cfg.trading.max_positions == 2
    assert cfg.trading.cash_yield_annual_rate == pytest.approx(0.016)

    strategy = MomentumRotationStrategy(cfg)
    dates = pd.date_range("2025-01-01", periods=70, freq="B").strftime("%Y-%m-%d").tolist()
    up_a = [1.0 + i * 0.005 for i in range(70)]
    up_b = [1.0 + i * 0.004 for i in range(70)]
    up_c = [1.0 + i * 0.003 for i in range(70)]

    # 最多持有 2 只 ETF，单只上限 50%，合计可达 100%
    bars_3 = {
        "512480": pd.DataFrame({"trade_date": dates, "close": up_a, "amount": [2e9] * 70}),
        "512880": pd.DataFrame({"trade_date": dates, "close": up_b, "amount": [2e9] * 70}),
        "510500": pd.DataFrame({"trade_date": dates, "close": up_c, "amount": [2e9] * 70}),
    }
    allocs, orders = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_3,
        current_positions={},
        total_equity=100000.0,
    )
    active = [a for a in allocs if a.final_target_weight > 0]
    assert len(active) == 2
    assert all(a.final_target_weight <= 0.50 + 1e-6 for a in active)
    assert sum(a.final_target_weight for a in active) == pytest.approx(1.0, abs=0.02)
    assert len([o for o in orders if o.side == "BUY"]) == 2

    # 模拟盘同日现金利息计算与同日重跑幂等校验
    cfg_mgr = ConfigManager(tmp_path / "app_config.json")
    cfg_mgr.load()
    db = QuantDatabase(tmp_path / "quant.db")
    bar_list = [
        DailyBar(
            symbol="512890",
            trade_date=dt,
            open=1.20,
            high=1.21,
            low=1.19,
            close=1.20,
            volume=1e7,
            amount=1.2e7,
            pct_chg=0.0,
        )
        for dt in dates[-5:]
    ]
    db.upsert_daily_bars(bar_list)
    sim = PaperTradingSimulator(cfg_mgr, db, pet_brief_path=tmp_path / "dist" / "latest_pet_brief.json")
    res1 = sim.run_daily_cycle(trade_date=dates[-1], use_live_news=False, save_brief_file=True)
    expected_int = round(100000.0 * (0.016 / 252.0), 2)
    assert res1["cash_interest"] == pytest.approx(expected_int)
    assert res1["cash"] == pytest.approx(100000.0 + expected_int)

    # 同日重复运行不能重复计息
    res2 = sim.run_daily_cycle(trade_date=dates[-1], use_live_news=False, save_brief_file=True)
    assert res2["cash_interest"] == pytest.approx(expected_int)
    assert res2["cash"] == pytest.approx(100000.0 + expected_int)


def test_v4_sharpe_momentum_and_bias20_filter() -> None:
    import pandas as pd

    cfg = AppConfig(initial_capital=100000.0)
    strategy = MomentumRotationStrategy(cfg)
    dates = pd.date_range("2025-01-01", periods=70, freq="B").strftime("%Y-%m-%d").tolist()

    # 512480 末日暴涨导致 BIAS_20 远超 7%（短期超买禁止追高）
    overbought_closes = [1.0 + i * 0.002 for i in range(69)] + [1.45]
    # 512880 稳健上行且 BIAS_20 <= 7%（低波动夏普动量更高）
    steady_closes = [1.0 + i * 0.003 for i in range(70)]
    # 510500 涨幅相近但高波动锯齿（夏普动量低于 512880）
    noisy_closes = [1.0 + i * 0.003 + (0.04 if i % 2 == 0 else -0.04) for i in range(69)] + [1.207]

    bars_map = {
        "512480": pd.DataFrame({"trade_date": dates, "close": overbought_closes, "amount": [2e9] * 70}),
        "512880": pd.DataFrame({"trade_date": dates, "close": steady_closes, "amount": [2e9] * 70}),
        "510500": pd.DataFrame({"trade_date": dates, "close": noisy_closes, "amount": [2e9] * 70}),
    }
    allocs, orders = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_map,
        current_positions={},
        total_equity=100000.0,
    )
    alloc_map = {a.symbol: a for a in allocs}
    assert alloc_map["512480"].bias_20 > 0.07
    assert alloc_map["512480"].final_target_weight == 0.0
    assert "超买" in alloc_map["512480"].filter_reason
    assert alloc_map["512880"].quant_score > alloc_map["510500"].quant_score
    assert alloc_map["512880"].final_target_weight > 0.0
    assert all(o.symbol != "512480" for o in orders if o.side == "BUY")


def test_v4_tiered_holding_lock_and_early_stop_loss() -> None:
    import numpy as np
    import pandas as pd

    cfg = AppConfig(initial_capital=100000.0)
    strategy = MomentumRotationStrategy(cfg)
    gateway = RiskGateway(cfg)
    dates = pd.date_range("2025-01-01", periods=70, freq="B").strftime("%Y-%m-%d").tolist()

    # 1. 防御型 ETF (512890) 持仓第 7 天（< 10天）即使排名落后也保持锁定；进攻型第 7 天（>= 5天）允许轮出
    flat_closes = [1.35 + (i % 2) * 0.002 for i in range(70)]
    up_closes = [1.0 + i * 0.005 for i in range(70)]
    bars_map = {
        "512890": pd.DataFrame({"trade_date": dates, "close": flat_closes, "amount": [2e9] * 70}),
        "512480": pd.DataFrame({"trade_date": dates, "close": flat_closes, "amount": [2e9] * 70}),
        "512880": pd.DataFrame({"trade_date": dates, "close": up_closes, "amount": [2e9] * 70}),
    }
    pos_day7 = {
        "512890": {"shares": 10000, "avg_cost": 1.35, "last_buy_date": dates[-7], "holding_days": 7},
        "512480": {"shares": 10000, "avg_cost": 1.35, "last_buy_date": dates[-7], "holding_days": 7},
    }
    _, orders_day7 = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_map,
        current_positions=pos_day7,
        total_equity=100000.0,
    )
    assert all(not (o.symbol == "512890" and o.side == "SELL") for o in orders_day7)
    assert any(o.symbol == "512480" and o.side == "SELL" for o in orders_day7)

    # 2. 成本跌破 -4.5% 绕过 10 天锁定期无条件止损
    drop_cost_closes = [1.50] * 69 + [1.42]  # 相对 1.50 跌 -5.33% <= -4.5%
    pos_cost_stop = {
        "512890": {"shares": 10000, "avg_cost": 1.50, "last_buy_date": dates[-2], "holding_days": 2}
    }
    _, orders_cost_stop = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol={"512890": pd.DataFrame({"trade_date": dates, "close": drop_cost_closes, "amount": [2e9] * 70})},
        current_positions=pos_cost_stop,
        total_equity=100000.0,
    )
    assert any(o.symbol == "512890" and o.side == "SELL" and o.forced_by_risk for o in orders_cost_stop)

    # 3. 连续 2 日有效跌破 10 日均线绕过锁定期无条件止损（即使未达 -4.5% 成本止损）
    ma10_break_closes = [1.50] * 68 + [1.48, 1.47]  # 相对 1.50 仅跌 -2.0%，但连续 2 日低于 MA10
    broken, _ = is_effective_ma_breakdown(np.array(ma10_break_closes), ma_window=10, confirm_days=2)
    assert broken is True
    _, orders_ma10_stop = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol={"512890": pd.DataFrame({"trade_date": dates, "close": ma10_break_closes, "amount": [2e9] * 70})},
        current_positions=pos_cost_stop,
        total_equity=100000.0,
    )
    assert any(o.symbol == "512890" and o.side == "SELL" and o.forced_by_risk for o in orders_ma10_stop)

    report = gateway.evaluate_and_filter(
        exec_date=dates[-1],
        proposed_orders=[],
        current_positions=pos_cost_stop,
        latest_prices={"512890": 1.47},
        current_cash=85000.0,
        peak_nav=100000.0,
        kill_switch_already_active=False,
        ma10_broken_symbols={"512890"},
    )
    assert len(report.triggered_stop_losses) == 1
    assert any(o.symbol == "512890" and o.side == "SELL" and o.forced_by_risk for o in report.approved_orders)


def test_v4_agnes_veto_only_and_paper_brief_line(tmp_path: Path) -> None:
    import pandas as pd

    cfg = AppConfig(initial_capital=100000.0)
    strategy = MomentumRotationStrategy(cfg)
    dates = pd.date_range("2025-01-01", periods=70, freq="B").strftime("%Y-%m-%d").tolist()
    up_closes = [1.0 + i * 0.004 for i in range(70)]
    bars_map = {
        "512480": pd.DataFrame({"trade_date": dates, "close": up_closes, "amount": [2e9] * 70}),
        "512880": pd.DataFrame({"trade_date": dates, "close": up_closes, "amount": [2e9] * 70}),
    }

    # 利好新闻 (risk_score=0, sentiment_score=1.0) 绝对不能提高权重
    bullish_hype = AgnesAnalysisResult(
        symbol="512480",
        risk_score=0,
        event_type="无重大风险",
        sentiment_score=1.0,
        confidence=1.0,
        veto=False,
        mode="agnes_api",
    )
    # 风险分 6 (<7) 不触发否决；风险分 7 (>=7) 触发禁止买入与清仓
    mild_risk = AgnesAnalysisResult(
        symbol="512880",
        risk_score=6,
        event_type="短期扰动",
        veto=False,
        mode="agnes_api",
    )
    allocs_ok, _ = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_map,
        current_positions={},
        total_equity=100000.0,
        ai_results={"512480": bullish_hype, "512880": mild_risk},
    )
    alloc_ok_map = {a.symbol: a for a in allocs_ok}
    assert alloc_ok_map["512480"].ai_adjustment_factor == pytest.approx(1.0)
    assert alloc_ok_map["512480"].final_target_weight == pytest.approx(alloc_ok_map["512880"].final_target_weight)

    veto_7 = AgnesAnalysisResult(
        symbol="512480",
        risk_score=7,
        event_type="监管处罚",
        veto=True,
        veto_reasons=["监管处罚"],
        mode="agnes_api",
    )
    pos_held = {"512480": {"shares": 10000, "avg_cost": 1.25, "last_buy_date": dates[-2], "holding_days": 2}}
    allocs_veto, orders_veto = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_map,
        current_positions=pos_held,
        total_equity=100000.0,
        ai_results={"512480": veto_7},
    )
    alloc_v_map = {a.symbol: a for a in allocs_veto}
    assert alloc_v_map["512480"].vetoed is True
    assert alloc_v_map["512480"].final_target_weight == 0.0
    assert any(o.symbol == "512480" and o.side == "SELL" for o in orders_veto)

    # 验证每日简报 Markdown 新增当日现金利息收益及触发过滤原因行
    cfg_mgr = ConfigManager(tmp_path / "app_config.json")
    cfg_mgr.load()
    db = QuantDatabase(tmp_path / "quant.db")
    MarketCollector(cfg_mgr, db).seed_synthetic_demo_data(start_date="2025-01-02", end_date="2025-06-30")
    sim = PaperTradingSimulator(cfg_mgr, db, pet_brief_path=tmp_path / "dist" / "latest_pet_brief.json")
    res = sim.run_daily_cycle(use_live_news=False, save_brief_file=True)
    brief_text = Path(res["brief_path"]).read_text(encoding="utf-8")
    assert "当日现金利息收益：" in brief_text
    assert "触发过滤原因：" in brief_text


def test_pet_brief_path_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import core.config_manager as cm

    monkeypatch.delenv("AI_INVEST_PET_BRIEF_PATH", raising=False)
    monkeypatch.delenv("AI_INVEST_HOME", raising=False)
    monkeypatch.setattr(cm.sys, "frozen", False, raising=False)

    # 1. 源码开发模式
    source_root = tmp_path / "repo"
    assert resolve_pet_brief_path(source_root) == source_root / "dist" / "latest_pet_brief.json"

    # 2. 冻结 .exe 模式：固定写入可执行文件同级目录（如 dist\latest_pet_brief.json），不受工作目录影响
    exe_dist_dir = tmp_path / "app" / "dist"
    exe_dist_dir.mkdir(parents=True)
    monkeypatch.setattr(cm.sys, "frozen", True, raising=False)
    monkeypatch.setattr(cm.sys, "executable", str(exe_dist_dir / "AI_AutoInvest.exe"))
    assert resolve_pet_brief_path() == exe_dist_dir / "latest_pet_brief.json"

    # 3. AI_INVEST_HOME 覆盖模式
    custom_home = tmp_path / "custom_home"
    monkeypatch.setenv("AI_INVEST_HOME", str(custom_home))
    assert resolve_pet_brief_path() == custom_home.resolve() / "dist" / "latest_pet_brief.json"

    # 4. AI_INVEST_PET_BRIEF_PATH 显式覆盖最高优先级
    explicit_json = tmp_path / "pet_sync" / "custom_brief.json"
    monkeypatch.setenv("AI_INVEST_PET_BRIEF_PATH", str(explicit_json))
    assert resolve_pet_brief_path() == explicit_json.resolve()


def test_pet_brief_atomic_json_and_speech_helpers(tmp_path: Path) -> None:
    import json

    cfg_mgr = ConfigManager(tmp_path / "app_config.json")
    cfg_mgr.load()
    db = QuantDatabase(tmp_path / "quant.db")
    MarketCollector(cfg_mgr, db).seed_synthetic_demo_data(start_date="2025-01-02", end_date="2025-06-30")

    pet_json_path = tmp_path / "dist" / "latest_pet_brief.json"
    sim = PaperTradingSimulator(cfg_mgr, db, pet_brief_path=pet_json_path)
    res = sim.run_daily_cycle(use_live_news=False, save_brief_file=True)

    assert res["pet_brief_path"] == str(pet_json_path)
    assert pet_json_path.exists()
    leftover_tmps = list(pet_json_path.parent.glob("*.tmp"))
    assert leftover_tmps == []

    payload = json.loads(pet_json_path.read_text(encoding="utf-8"))
    expected_keys = {
        "date",
        "updated_at",
        "nav",
        "daily_pct",
        "drawdown_pct",
        "cash",
        "cash_interest",
        "actions",
        "positions",
        "filter_reason",
        "alert_level",
        "speech_text",
    }
    assert set(payload.keys()) == expected_keys
    assert payload["date"] == res["trade_date"]
    assert isinstance(payload["updated_at"], str) and len(payload["updated_at"]) == 19
    assert isinstance(payload["nav"], float)
    assert isinstance(payload["daily_pct"], float)
    assert isinstance(payload["drawdown_pct"], float)
    assert isinstance(payload["cash"], float)
    assert isinstance(payload["cash_interest"], float)
    assert isinstance(payload["actions"], list)
    assert isinstance(payload["positions"], list)
    assert isinstance(payload["filter_reason"], str) and payload["filter_reason"]
    assert payload["alert_level"] in {"normal", "warning", "critical"}
    assert isinstance(payload["speech_text"], str) and payload["speech_text"].endswith("。")

    # 校验正常持有场景的精确播报文案与提醒级别
    assert _determine_alert_level(False, [], [], -0.0027, -0.0009) == "normal"
    speech_normal = _build_pet_speech_text(
        total_nav=99832.04,
        daily_pct=-0.09,
        daily_interest=5.08,
        positions_list=[{"code": "512890", "name": "红利低波ETF", "shares": 15800}],
        executions=[],
        approved_orders=[],
        kill_active=False,
        triggered_stop_losses=[],
        veto_notes=[],
    )
    assert speech_normal == "今日净值99,832元（-0.09%），货基日息+5.08元，继续持有红利低波ETF，无调仓动作。"

    # 校验空仓、调仓、warning 与 critical 场景
    speech_empty = _build_pet_speech_text(
        total_nav=100000.0,
        daily_pct=-0.0,
        daily_interest=0.0,
        positions_list=[],
        executions=[],
        approved_orders=[],
        kill_active=False,
        triggered_stop_losses=[],
        veto_notes=[],
    )
    assert speech_empty == "今日净值100,000元（+0.00%），当前空仓观望，无调仓动作。"

    assert _determine_alert_level(False, ["512890 止损"], [], -0.03, -0.01) == "warning"
    assert _determine_alert_level(False, [], ["512480(risk=8,监管)"], -0.01, 0.0) == "warning"
    assert _determine_alert_level(False, [], [], -0.055, 0.0) == "warning"
    assert _determine_alert_level(True, [], [], -0.125, -0.03) == "critical"

    sample_exec = TradeExecution(
        symbol="512890",
        name="红利低波ETF",
        side="BUY",
        signal_date="2026-11-23",
        exec_date="2026-11-24",
        shares=15800,
        exec_price=1.26,
        gross_amount=19908.0,
        commission=5.0,
        stamp_duty=0.0,
        transfer_fee=0.0,
        total_fee=5.0,
        net_cash_flow=-19913.0,
        status="FILLED",
        reason="动量轮动入选",
    )
    sample_plan = ProposedOrder(
        symbol="510300",
        name="沪深300ETF",
        asset_type="etf",
        sector="宽基-沪深300",
        side="BUY",
        shares=5000,
        limit_pct=0.10,
        ref_price=4.0,
    )
    speech_active = _build_pet_speech_text(
        total_nav=100500.0,
        daily_pct=0.50,
        daily_interest=4.50,
        positions_list=[{"code": "512890", "name": "红利低波ETF", "shares": 15800}],
        executions=[sample_exec],
        approved_orders=[sample_plan],
        kill_active=False,
        triggered_stop_losses=["止损1笔"],
        veto_notes=[],
    )
    assert "触发风控止损1笔" in speech_active
    assert "今日成交买入红利低波ETF" in speech_active
    assert "次日拟买入沪深300ETF" in speech_active
    assert "当前持有红利低波ETF" in speech_active

    speech_kill = _build_pet_speech_text(
        total_nav=87500.0,
        daily_pct=-3.20,
        daily_interest=0.0,
        positions_list=[],
        executions=[],
        approved_orders=[],
        kill_active=True,
        triggered_stop_losses=[],
        veto_notes=[],
    )
    assert speech_kill.startswith("【熔断警报】")
    assert "暂停新开仓" in speech_kill


def test_cli_paper_run_quiet_and_fetch_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import main as cli_main

    parser = cli_main.build_parser()
    parsed = parser.parse_args(["paper", "--action", "run", "--fetch", "--quiet", "--date", "2026-11-24"])
    assert parsed.command == "paper"
    assert parsed.action == "run"
    assert parsed.fetch is True
    assert parsed.quiet is True
    assert parsed.date == "2026-11-24"

    cfg_mgr = ConfigManager(tmp_path / "app_config.json")
    cfg_mgr.load()
    db = QuantDatabase(tmp_path / "quant.db")
    MarketCollector(cfg_mgr, db).seed_synthetic_demo_data(start_date="2025-01-02", end_date="2025-06-30")

    pet_json = tmp_path / "dist" / "latest_pet_brief.json"
    monkeypatch.setenv("AI_INVEST_PET_BRIEF_PATH", str(pet_json))
    monkeypatch.setattr(cli_main, "ConfigManager", lambda: cfg_mgr)
    monkeypatch.setattr(cli_main, "QuantDatabase", lambda: db)
    monkeypatch.setattr("paper_trading.simulator.REPORTS_DIR", tmp_path / "reports")

    sync_called = {"count": 0}

    def fake_sync(self, *args, **kwargs):
        sync_called["count"] += 1
        return []

    monkeypatch.setattr(cli_main.MarketCollector, "sync_universe", fake_sync)

    rc = cli_main.main(["paper", "--action", "run", "--fetch", "--quiet"])
    assert rc == 0
    assert sync_called["count"] == 1
    assert pet_json.exists()
    out = capsys.readouterr().out
    assert "[OK]" in out
    assert str(pet_json) in out

    # 无效日期触发异常时应返回非零退出码 1
    rc_err = cli_main.main(["paper", "--action", "run", "--quiet", "--date", "1999-01-01"])
    assert rc_err == 1
    err = capsys.readouterr().err
    assert "[ERROR]" in err


def test_paper_simulator_3day_carryover_ma10_stoploss_and_interest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import pandas as pd

    monkeypatch.setattr("paper_trading.simulator.REPORTS_DIR", tmp_path / "reports")

    cfg_mgr = ConfigManager(tmp_path / "app_config.json")
    cfg_mgr.load()
    db = QuantDatabase(tmp_path / "quant.db")

    # 构造 70 个交易日 + 2026-11-25, 2026-11-26, 2026-11-27（周五）
    hist_dates = pd.date_range("2026-08-17", periods=70, freq="B").strftime("%Y-%m-%d").tolist()
    day1, day2, day3 = "2026-11-25", "2026-11-26", "2026-11-27"

    bars: list[DailyBar] = []
    # 512890: 前 68 日平稳 1.50，最后连续 2 日 (hist_dates[-1], day1) 跌破 MA10；
    # day2 停牌/无行情；day3 恢复开盘成交
    for i, dt in enumerate(hist_dates):
        px = 1.50 if i < len(hist_dates) - 1 else 1.48
        bars.append(
            DailyBar(
                symbol="512890",
                trade_date=dt,
                open=px,
                high=px,
                low=px,
                close=px,
                volume=1e7,
                amount=2e9,
                pct_chg=0.0,
            )
        )
    # day1 (2026-11-25): 512890 收盘 1.47，触发连续 2 日跌破 MA10 止损
    bars.append(
        DailyBar(
            symbol="512890",
            trade_date=day1,
            open=1.48,
            high=1.48,
            low=1.46,
            close=1.47,
            volume=1e7,
            amount=2e9,
            pct_chg=-0.68,
        )
    )
    # 故意跳过 day2 (2026-11-26) 的 512890 行情（模拟停牌/缺K线）
    # day3 (2026-11-27): 512890 复牌开盘 1.46
    bars.append(
        DailyBar(
            symbol="512890",
            trade_date=day3,
            open=1.46,
            high=1.47,
            low=1.45,
            close=1.46,
            volume=1e7,
            amount=2e9,
            pct_chg=-0.68,
        )
    )

    # 510300 在所有交易日均有行情（确保 day2 在 all_dates 中存在，且不触发买单：下跌趋势）
    for i, dt in enumerate(hist_dates + [day1, day2, day3]):
        px = 4.00 - i * 0.01
        bars.append(
            DailyBar(
                symbol="510300",
                trade_date=dt,
                open=px,
                high=px,
                low=px,
                close=px,
                volume=1e7,
                amount=2e9,
                pct_chg=0.0,
            )
        )
    db.upsert_daily_bars(bars)

    pet_json = tmp_path / "dist" / "latest_pet_brief.json"
    sim = PaperTradingSimulator(cfg_mgr, db, pet_brief_path=pet_json)
    sim._ensure_account()
    sim._save_positions_and_account(
        cash=80030.0,
        peak_nav=105000.0,
        kill_active=False,
        kill_reason="",
        last_trade_date=hist_dates[-1],
        positions={
            "512890": {
                "symbol": "512890",
                "name": "红利低波ETF",
                "asset_type": "etf",
                "sector": "防御-红利",
                "shares": 15800,
                "avg_cost": 1.49,
                "last_buy_date": hist_dates[-5],
                "holding_days": 5,
            }
        },
    )

    # Day 1: 触发 MA10 破位止损，生成次日 SELL 挂单；过滤原因不重复；现金精确计息
    res1 = sim.run_daily_cycle(trade_date=day1, use_live_news=False, save_brief_file=True)
    assert res1["cash"] == pytest.approx(80035.08)
    assert res1["cash_interest"] == pytest.approx(5.08)
    assert any("有效跌破10日均线" in r for r in res1["filter_reasons"])
    assert not any("跌破MA10止损" in r for r in res1["filter_reasons"])
    assert len(res1["next_pending_orders"]) == 1
    assert res1["next_pending_orders"][0].symbol == "512890"
    assert res1["next_pending_orders"][0].side == "SELL"
    with db.connect() as conn:
        raw_cash_d1 = float(conn.execute("SELECT cash FROM paper_account WHERE id = 1").fetchone()["cash"])
    assert raw_cash_d1 > 80035.08

    # Day 2: 512890 无当日行情，挂单顺延保留（不销毁、不重复生成），现金继续高精度计息
    res2 = sim.run_daily_cycle(trade_date=day2, use_live_news=False, save_brief_file=True)
    assert res2["executions"] == []
    assert res2["cash"] == pytest.approx(80040.16)
    pending_d2 = db.load_pending_orders()
    assert len(pending_d2) == 1
    assert pending_d2[0]["signal_date"] == day1
    assert pending_d2[0]["order"]["symbol"] == "512890"
    assert pending_d2[0]["order"]["side"] == "SELL"

    # Day 3: 512890 恢复行情，顺延的止损挂单于 Day 3 开盘成交，持仓清空，挂单标记 DONE
    res3 = sim.run_daily_cycle(trade_date=day3, use_live_news=False, save_brief_file=True)
    assert len(res3["executions"]) == 1
    exe = res3["executions"][0]
    assert exe.status == "FILLED"
    assert exe.symbol == "512890"
    assert exe.side == "SELL"
    assert exe.signal_date == day1
    assert exe.exec_date == day3
    assert db.load_pending_orders() == []
    assert sim._load_positions() == {}

    # 校验 latest_pet_brief.json 字段与类型完全兼容
    payload = json.loads(pet_json.read_text(encoding="utf-8"))
    expected_keys = {
        "date",
        "updated_at",
        "nav",
        "daily_pct",
        "drawdown_pct",
        "cash",
        "cash_interest",
        "actions",
        "positions",
        "filter_reason",
        "alert_level",
        "speech_text",
    }
    assert set(payload.keys()) == expected_keys
    assert isinstance(payload["nav"], float)
    assert isinstance(payload["cash"], float)
    assert isinstance(payload["cash_interest"], float)
    assert isinstance(payload["actions"], list) and len(payload["actions"]) == 1
    assert payload["actions"][0]["stage"] == "executed"
    assert payload["positions"] == []


def test_paper_cash_interest_precision_and_next_trade_date(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("paper_trading.simulator.REPORTS_DIR", tmp_path / "reports")

    # 1. next_exec_date 优先取 all_dates 下一交易日，若已为最新日则跳过周六周日
    cal = ["2026-11-23", "2026-11-25", "2026-11-27"]
    assert _resolve_next_trade_date("2026-11-23", cal) == "2026-11-25"
    assert _resolve_next_trade_date("2026-11-25", cal) == "2026-11-27"
    assert _resolve_next_trade_date("2026-11-27", cal) == "2026-11-30"  # 周五 -> 下周一

    # 2. 连续 3 日纯现金计息高精度累加：80030.00 -> 80035.08 -> 80040.16 -> 80045.24
    cfg_mgr = ConfigManager(tmp_path / "app_config.json")
    cfg_mgr.load()
    db = QuantDatabase(tmp_path / "quant.db")
    dates = ["2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]
    db.upsert_daily_bars(
        [
            DailyBar(
                symbol="510300",
                trade_date=dt,
                open=4.0,
                high=4.0,
                low=4.0,
                close=4.0,
                volume=1e6,
                amount=4e6,
                pct_chg=0.0,
            )
            for dt in dates
        ]
    )
    sim = PaperTradingSimulator(cfg_mgr, db, pet_brief_path=tmp_path / "dist" / "latest_pet_brief.json")
    sim._ensure_account()
    sim._save_positions_and_account(
        cash=80030.0,
        peak_nav=100000.0,
        kill_active=False,
        kill_reason="",
        last_trade_date=dates[0],
        positions={},
    )

    r1 = sim.run_daily_cycle(trade_date=dates[1], use_live_news=False, save_brief_file=True)
    r2 = sim.run_daily_cycle(trade_date=dates[2], use_live_news=False, save_brief_file=True)
    r3 = sim.run_daily_cycle(trade_date=dates[3], use_live_news=False, save_brief_file=True)
    assert r1["cash"] == pytest.approx(80035.08)
    assert r2["cash"] == pytest.approx(80040.16)
    assert r3["cash"] == pytest.approx(80045.24)
    assert "现金¥80,045.24" in r3["brief"]


def test_deduplicate_reasons_and_agnes_degrade_observability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pandas as pd

    # 1. 语义去重：同一标的同时出现策略简化版与风控详细版时保留详细版
    dedup1 = _deduplicate_reasons(
        [
            "512890(红利低波ETF)跌破MA10止损",
            "512480(半导体ETF)BIAS_20=8.2%超买禁追高",
            "512890(红利低波ETF) 有效跌破10日均线",
        ]
    )
    assert dedup1 == [
        "512480(半导体ETF)BIAS_20=8.2%超买禁追高",
        "512890(红利低波ETF) 有效跌破10日均线",
    ]
    # 反向顺序输入同样保留详细版
    dedup2 = _deduplicate_reasons(
        [
            "512890(红利低波ETF) 浮亏-5.10%<=-4.5%且有效跌破10日均线",
            "512890(红利低波ETF)成本止损(-5.10%)",
        ]
    )
    assert dedup2 == ["512890(红利低波ETF) 浮亏-5.10%<=-4.5%且有效跌破10日均线"]

    # 2. Agnes 降级原因可观测性：区分 无新闻覆盖 与 API异常
    monkeypatch.setattr("paper_trading.simulator.REPORTS_DIR", tmp_path / "reports")
    cfg_mgr = ConfigManager(tmp_path / "app_config.json")
    cfg = cfg_mgr.load()
    cfg.agnes_api_base_url = "https://mock.agnes.local/v1"
    cfg.agnes_api_key = "sk-mock-1234"
    cfg_mgr.save(cfg)
    db = QuantDatabase(tmp_path / "quant.db")

    dates = pd.date_range("2026-08-17", periods=70, freq="B").strftime("%Y-%m-%d").tolist()
    db.upsert_daily_bars(
        [
            DailyBar(
                symbol="512480",
                trade_date=dt,
                open=1.0 + i * 0.005,
                high=1.0 + i * 0.005,
                low=1.0 + i * 0.005,
                close=1.0 + i * 0.005,
                volume=1e7,
                amount=2e9,
                pct_chg=0.5,
            )
            for i, dt in enumerate(dates)
        ]
    )

    sim = PaperTradingSimulator(cfg_mgr, db, pet_brief_path=tmp_path / "dist" / "latest_pet_brief.json")

    # 无新闻覆盖 -> 纯量化安全降级(无新闻)
    res_no_news = sim.run_daily_cycle(trade_date=dates[-1], use_live_news=False, save_brief_file=True)
    assert res_no_news["ai_mode"] == "degraded_quant_only"
    assert "纯量化安全降级(无新闻)" in res_no_news["brief"]

    # 有新闻但 Agnes API 返回 HTTP 500 -> 纯量化安全降级(API异常)
    sample_news = [
        NewsItem(
            news_id="n1",
            symbol="512480",
            title="行业快讯",
            content="半导体行业景气度跟踪",
            source="test",
            published_at=dates[-1],
            category="news",
        )
    ]
    with patch.object(sim.news_collector, "fetch_recent_news", return_value=sample_news), patch(
        "httpx.Client.post",
        return_value=httpx.Response(500, json={"error": "server error"}),
    ):
        res_api_err = sim.run_daily_cycle(trade_date=dates[-1], use_live_news=True, save_brief_file=True)
    assert res_api_err["ai_mode"] == "degraded_quant_only"
    assert "纯量化安全降级(API异常)" in res_api_err["brief"]


def test_no_trade_zone_blocks_marginal_swaps_and_allows_decisive_alpha() -> None:
    import pandas as pd
    from strategies.momentum_rotation import (
        estimate_roundtrip_friction_rate,
        evaluate_switch_advantage,
    )

    cfg = AppConfig(initial_capital=100000.0)
    cfg.trading.max_positions = 1
    cfg.trading.switch_cost_multiplier = 2.5
    cfg.trading.switch_eval_horizon_days = 5
    strategy = MomentumRotationStrategy(cfg)

    # 双边预估摩擦：ETF-ETF 约 0.15% (15bps), 2.5 倍阈值约 0.375%
    rt_etf = estimate_roundtrip_friction_rate("etf", "etf", cfg.trading, 50000.0)
    assert rt_etf == pytest.approx(0.0015, abs=1e-6)
    rt_stock = estimate_roundtrip_friction_rate("stock", "stock", cfg.trading, 50000.0)
    assert rt_stock > rt_etf

    dates = pd.date_range("2025-01-01", periods=70, freq="B").strftime("%Y-%m-%d").tolist()
    # 构造 512880(已持仓，稳健上行) 与 512480(微弱领跑，不足以覆盖 2.5x 双边摩擦)
    inc_closes = [1.0 + i * 0.0030 + (0.004 if i % 2 == 0 else -0.004) for i in range(70)]
    marginal_closes = [1.0 + i * 0.0031 + (0.004 if i % 2 == 0 else -0.004) for i in range(70)]
    strong_closes = [1.0 + i * 0.0055 + (0.004 if i % 2 == 0 else -0.004) for i in range(70)]

    cur_shares = int((50000.0 / inc_closes[-1]) // 100 * 100)
    pos_held = {
        "512880": {
            "shares": cur_shares,
            "avg_cost": inc_closes[-10],
            "last_buy_date": dates[-10],
            "holding_days": 10,
        }
    }

    # 1. 微弱优势场景：换仓成本缓冲区拦截无效换手，保留 512880
    bars_marginal = {
        "512880": pd.DataFrame({"trade_date": dates, "close": inc_closes, "amount": [2e9] * 70}),
        "512480": pd.DataFrame({"trade_date": dates, "close": marginal_closes, "amount": [2e9] * 70}),
    }
    allocs_blk, orders_blk = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_marginal,
        current_positions=pos_held,
        total_equity=100000.0,
    )
    alloc_blk_map = {a.symbol: a for a in allocs_blk}
    assert alloc_blk_map["512480"].quant_score > alloc_blk_map["512880"].quant_score
    assert alloc_blk_map["512880"].final_target_weight > 0.0
    assert alloc_blk_map["512480"].final_target_weight == 0.0
    assert "换仓缓冲区拦截" in alloc_blk_map["512480"].filter_reason
    assert orders_blk == []

    # 2. 显著优势场景（预期优势 > 2.5x 双边摩擦）：正常触发换仓
    bars_strong = {
        "512880": pd.DataFrame({"trade_date": dates, "close": inc_closes, "amount": [2e9] * 70}),
        "512480": pd.DataFrame({"trade_date": dates, "close": strong_closes, "amount": [2e9] * 70}),
    }
    allocs_sw, orders_sw = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_strong,
        current_positions=pos_held,
        total_equity=100000.0,
    )
    alloc_sw_map = {a.symbol: a for a in allocs_sw}
    assert alloc_sw_map["512480"].final_target_weight > 0.0
    assert alloc_sw_map["512880"].final_target_weight == 0.0
    assert any(o.symbol == "512880" and o.side == "SELL" for o in orders_sw)
    assert any(o.symbol == "512480" and o.side == "BUY" for o in orders_sw)

    # 3. 关闭换仓缓冲区（switch_cost_multiplier=0）时，微弱优势也会触发换仓
    cfg_no_buf = cfg.model_copy(deep=True)
    cfg_no_buf.trading.switch_cost_multiplier = 0.0
    _, orders_no_buf = MomentumRotationStrategy(cfg_no_buf).generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_marginal,
        current_positions=pos_held,
        total_equity=100000.0,
    )
    assert any(o.symbol == "512880" and o.side == "SELL" for o in orders_no_buf)
    assert any(o.symbol == "512480" and o.side == "BUY" for o in orders_no_buf)


def test_volatility_targeting_scales_exposure_and_preserves_cash() -> None:
    import pandas as pd
    from risk.risk_gateway import compute_benchmark_volatility

    cfg = AppConfig(initial_capital=100000.0)
    cfg.risk.vol_targeting_enabled = True
    cfg.risk.vol_target_window = 20
    cfg.risk.target_benchmark_volatility = 0.20
    cfg.risk.min_vol_exposure_scale = 0.25
    gateway = RiskGateway(cfg)

    dates = pd.date_range("2025-01-01", periods=30, freq="B").strftime("%Y-%m-%d").tolist()
    # 构造近期高波动市场基准（每日交替 +/-2.5%，年化波动率约 40% >> 20% 阈值）
    prices = [4000.0]
    for i in range(1, 30):
        step = 0.025 if i % 2 == 0 else -0.025
        prices.append(prices[-1] * (1.0 + step))
    # 末日以后故意塞入极低波动数据，验证严格截断至 signal_date（防未来函数）
    future_dates = dates + ["2025-02-12", "2025-02-13"]
    future_prices = prices + [prices[-1], prices[-1]]
    bench_df = pd.DataFrame({"trade_date": future_dates, "close": future_prices})

    vol_20 = compute_benchmark_volatility(bench_df, as_of_date=dates[-1], window=20)
    assert vol_20 is not None and vol_20 > 0.35

    scale, max_exp, note = gateway.compute_volatility_exposure_limit(vol_20)
    assert 0.45 <= scale <= 0.60
    assert max_exp == pytest.approx(scale)
    assert note is not None and "波动率目标缩仓" in note

    # 1. 新开仓场景：两只满额 50% ETF 买单在高波动下按比例降仓，多余资金自动留存计息现金池
    buy_a = ProposedOrder(
        symbol="512480",
        name="半导体ETF",
        asset_type="etf",
        sector="科技-半导体",
        side="BUY",
        shares=50000,
        limit_pct=0.10,
        ref_price=1.0,
    )
    buy_b = ProposedOrder(
        symbol="512880",
        name="证券ETF",
        asset_type="etf",
        sector="金融-证券",
        side="BUY",
        shares=50000,
        limit_pct=0.10,
        ref_price=1.0,
    )
    report_high_vol = gateway.evaluate_and_filter(
        exec_date="2025-02-12",
        proposed_orders=[buy_a, buy_b],
        current_positions={},
        latest_prices={"512480": 1.0, "512880": 1.0},
        current_cash=100000.0,
        peak_nav=100000.0,
        kill_switch_already_active=False,
        benchmark_df=bench_df,
        signal_date=dates[-1],
    )
    assert report_high_vol.vol_scale == pytest.approx(scale, abs=1e-3)
    assert report_high_vol.max_risk_exposure == pytest.approx(max_exp, abs=1e-3)
    total_buy_value = sum(o.shares * o.ref_price for o in report_high_vol.approved_orders if o.side == "BUY")
    assert 0.0 < total_buy_value <= 100000.0 * (max_exp + 0.01)
    assert (100000.0 - total_buy_value) >= 100000.0 * (1.0 - max_exp - 0.01)
    assert any("波动率目标" in r for r in report_high_vol.rejected_reasons)

    # 2. 已持仓高暴露场景：波动率骤升至 40%（上限 50%）时自动对未锁定持仓减仓回笼现金
    pos_heavy = {
        "512480": {
            "symbol": "512480",
            "name": "半导体ETF",
            "asset_type": "etf",
            "sector": "科技-半导体",
            "shares": 45000,
            "avg_cost": 1.0,
            "last_buy_date": dates[-10],
            "holding_days": 10,
        },
        "512880": {
            "symbol": "512880",
            "name": "证券ETF",
            "asset_type": "etf",
            "sector": "金融-证券",
            "shares": 45000,
            "avg_cost": 1.0,
            "last_buy_date": dates[-10],
            "holding_days": 10,
        },
    }
    report_trim = gateway.evaluate_and_filter(
        exec_date="2025-02-12",
        proposed_orders=[],
        current_positions=pos_heavy,
        latest_prices={"512480": 1.0, "512880": 1.0},
        current_cash=10000.0,
        peak_nav=100000.0,
        kill_switch_already_active=False,
        benchmark_volatility=0.40,
    )
    sell_trimmed = sum(o.shares for o in report_trim.approved_orders if o.side == "SELL")
    assert report_trim.vol_scale == pytest.approx(0.50)
    assert sell_trimmed > 0
    remaining_mv = 90000.0 - sell_trimmed * 1.0
    assert remaining_mv <= 52000.0

    # 3. 低波动正常环境（12% <= 20%）：不触发缩仓，满额放行
    report_low_vol = gateway.evaluate_and_filter(
        exec_date="2025-02-12",
        proposed_orders=[buy_a, buy_b],
        current_positions={},
        latest_prices={"512480": 1.0, "512880": 1.0},
        current_cash=100000.0,
        peak_nav=100000.0,
        kill_switch_already_active=False,
        benchmark_volatility=0.12,
    )
    assert report_low_vol.vol_scale == pytest.approx(1.0)
    assert sum(o.shares for o in report_low_vol.approved_orders if o.side == "BUY") >= 99000


def test_walk_forward_windows_zero_lookahead_and_continuity(tmp_path: Path) -> None:
    import math
    import pandas as pd
    from walk_forward import WalkForwardValidator, build_walk_forward_windows

    cfg_mgr = ConfigManager(tmp_path / "app_config.json")
    cfg = cfg_mgr.load()
    db = QuantDatabase(tmp_path / "wf.db")

    # 构造 420 个交易日（约 19 个月），足以产生 2 个 12M 训练 + 3M 样本外测试窗口
    dates = pd.date_range("2024-01-02", periods=420, freq="B").strftime("%Y-%m-%d").tolist()
    symbols = [inst.symbol for inst in cfg.universe if inst.enabled]
    all_bars: list[DailyBar] = []
    for i, dt in enumerate(dates):
        bench_px = 3600.0 + i * 0.8 + 40.0 * math.sin(i / 11.0)
        all_bars.append(
            DailyBar(
                symbol="000300",
                trade_date=dt,
                open=bench_px * 0.999,
                high=bench_px * 1.01,
                low=bench_px * 0.99,
                close=bench_px,
                volume=1_000_000.0,
                amount=500_000_000.0,
                is_synthetic=False,
            )
        )
        for j, sym in enumerate(symbols):
            phase = (j + 1) * 0.7
            px = 2.0 + 0.002 * i + 0.15 * math.sin(i / (7.0 + j) + phase)
            all_bars.append(
                DailyBar(
                    symbol=sym,
                    trade_date=dt,
                    open=px * 0.998,
                    high=px * 1.015,
                    low=px * 0.985,
                    close=px,
                    volume=500_000.0,
                    amount=300_000_000.0,
                    is_synthetic=False,
                )
            )
    db.upsert_daily_bars(all_bars)

    windows = build_walk_forward_windows(
        start_date=dates[0],
        end_date=dates[-1],
        available_dates=dates,
        train_months=12,
        test_months=3,
    )
    assert len(windows) >= 2
    for idx, w in enumerate(windows):
        assert w.train_end < w.test_start
        assert w.test_start <= w.test_end
        if idx > 0:
            assert windows[idx - 1].test_end < w.test_start

    validator = WalkForwardValidator(cfg_mgr, db)
    grid = [
        {"switch_cost_multiplier": 1.5, "min_holding_days": 3, "target_benchmark_volatility": 0.20},
        {"switch_cost_multiplier": 3.5, "min_holding_days": 8, "target_benchmark_volatility": 0.18},
    ]
    rep1 = validator.run(
        start_date=dates[0],
        end_date=dates[-1],
        train_months=12,
        test_months=3,
        param_grid=grid,
        continuous_portfolio=True,
    )
    assert len(rep1.folds) == len(windows)

    # 1. 验证连续仓位无缝拼接（单组参数下，多折 OOS 应与整段 OOS 回测完全一致）
    fixed_param = [{"switch_cost_multiplier": 3.0, "min_holding_days": 5, "target_benchmark_volatility": 0.20}]
    wf_fixed = validator.run(
        start_date=dates[0],
        end_date=dates[-1],
        train_months=12,
        test_months=3,
        param_grid=fixed_param,
        continuous_portfolio=True,
    )
    single_rep = BacktestEngine(cfg_mgr, db).run(
        start_date=wf_fixed.oos_start_date,
        end_date=wf_fixed.oos_end_date,
        min_window_dates=10,
    )
    assert wf_fixed.final_nav == pytest.approx(single_rep.final_nav, abs=0.05)
    assert wf_fixed.total_filled_trades == single_rep.total_filled_trades
    assert wf_fixed.max_drawdown == pytest.approx(single_rep.max_drawdown, abs=1e-4)

    # 2. 防未来函数泄漏验证：恶意篡改 Fold 1 结束之后的未来行情，Fold 1 的训练选参与训练指标不得改变
    future_bars = [
        DailyBar(
            symbol=sym,
            trade_date=dt,
            open=100.0,
            high=105.0,
            low=95.0,
            close=100.0,
            volume=500_000.0,
            amount=300_000_000.0,
            is_synthetic=False,
        )
        for dt in dates
        if dt > windows[0].train_end
        for sym in symbols
    ]
    db.upsert_daily_bars(future_bars)
    rep_after_tamper = validator.run(
        start_date=dates[0],
        end_date=dates[-1],
        train_months=12,
        test_months=3,
        param_grid=grid,
        continuous_portfolio=True,
    )
    assert rep_after_tamper.folds[0].best_params == rep1.folds[0].best_params
    assert rep_after_tamper.folds[0].train_score == pytest.approx(rep1.folds[0].train_score)
    assert rep_after_tamper.folds[0].train_annualized_return == pytest.approx(rep1.folds[0].train_annualized_return)
    assert rep_after_tamper.folds[0].train_max_drawdown == pytest.approx(rep1.folds[0].train_max_drawdown)


def test_apply_params_to_config_isolates_stop_loss_ma_window() -> None:
    from walk_forward import apply_params_to_config, default_param_grid

    base = AppConfig()
    assert base.trading.stop_loss_ma_window == 10
    grid = default_param_grid()
    assert any(p.get("stop_loss_ma_window") == 20 for p in grid)
    # Round 52/53 有意收縮網格：僅保留 MA15 / MA20 止損窗口自適應，其餘固定為系統原默認值
    assert {p["switch_cost_multiplier"] for p in grid} == {3.0}
    assert {p["min_holding_days"] for p in grid} == {5}
    assert {p["target_benchmark_volatility"] for p in grid} == {0.20}
    assert {p["bear_market_max_exposure"] for p in grid} == {0.50}
    assert {p["stop_loss_ma_window"] for p in grid} == {15, 20}
    assert len(grid) == 2
    mutated = apply_params_to_config(
        base,
        {"stop_loss_ma_window": 20, "min_holding_days": 8, "bear_market_max_exposure": 0.25},
    )
    assert mutated.trading.stop_loss_ma_window == 20
    assert mutated.trading.min_holding_days == 8
    assert mutated.trading.bear_market_max_exposure == 0.25
    assert base.trading.stop_loss_ma_window == 10
    assert base.trading.bear_market_max_exposure == 0.50


def test_min_entry_sharpe_conviction_blocks_weak_coinflip_entries() -> None:
    import pandas as pd

    cfg = AppConfig(initial_capital=100000.0)
    strategy = MomentumRotationStrategy(cfg)
    dates = pd.date_range("2025-01-01", periods=70, freq="B").strftime("%Y-%m-%d").tolist()

    # 构造微弱趋势资产（close > MA20 > MA60 且 mom20 > 0，但高波动下夏普动量 < 1.50）
    weak_chop = [1.0 + i * 0.0004 + (0.015 if i % 2 == 0 else -0.015) for i in range(69)] + [1.045]
    bars_map = {
        "512480": pd.DataFrame({"trade_date": dates, "close": weak_chop, "amount": [2e9] * 70}),
    }
    allocs, orders = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_map,
        current_positions={},
        total_equity=100000.0,
    )
    alloc_map = {a.symbol: a for a in allocs}
    assert 0.0 < alloc_map["512480"].quant_score < 1.50
    assert alloc_map["512480"].final_target_weight == 0.0
    assert "动量信念不足" in alloc_map["512480"].filter_reason
    assert orders == []


def test_trailing_profit_protection_stop_locks_gains() -> None:
    import pandas as pd

    cfg = AppConfig(initial_capital=100000.0)
    cfg.trading.stop_loss_ma_window = 20
    strategy = MomentumRotationStrategy(cfg)
    dates = pd.date_range("2025-01-01", periods=70, freq="B").strftime("%Y-%m-%d").tolist()

    # 持仓成本 1.00，最高冲至 1.15 (+15% >= +8%)，随后最后一日回撤至 1.09 (-5.22% <= -5%，但仍高于 MA20 与成本)
    closes = [1.0 + i * 0.001 for i in range(62)] + [1.02, 1.05, 1.09, 1.12, 1.15, 1.14, 1.12, 1.09]
    bars_map = {
        "512480": pd.DataFrame({"trade_date": dates, "close": closes, "amount": [2e9] * 70}),
    }
    pos_held = {
        "512480": {
            "shares": 10000,
            "avg_cost": 1.00,
            "last_buy_date": dates[-8],
            "holding_days": 8,
        }
    }
    allocs, orders = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_map,
        current_positions=pos_held,
        total_equity=100000.0,
    )
    alloc_map = {a.symbol: a for a in allocs}
    assert "移动止盈保护" in alloc_map["512480"].filter_reason
    assert any(o.symbol == "512480" and o.side == "SELL" and o.forced_by_risk for o in orders)


def test_conservative_dual_window_volatility_penalizes_recent_spikes() -> None:
    import pandas as pd

    cfg = AppConfig(initial_capital=100000.0)
    strategy = MomentumRotationStrategy(cfg)
    dates = pd.date_range("2025-01-01", periods=70, freq="B").strftime("%Y-%m-%d").tolist()

    # 512880: 稳定平缓上行；512480: 前60日平稳，近10日剧烈锯齿（20日累计涨幅相近但近10日波动突增）
    steady = [1.0 + i * 0.003 for i in range(70)]
    spiky = [1.0 + i * 0.003 for i in range(60)] + [
        1.18 + (i - 60) * 0.003 + (0.035 if i % 2 == 0 else -0.035) for i in range(60, 69)
    ] + [1.207]
    bars_map = {
        "512880": pd.DataFrame({"trade_date": dates, "close": steady, "amount": [2e9] * 70}),
        "512480": pd.DataFrame({"trade_date": dates, "close": spiky, "amount": [2e9] * 70}),
    }
    allocs, _ = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_map,
        current_positions={},
        total_equity=100000.0,
    )
    alloc_map = {a.symbol: a for a in allocs}
    assert alloc_map["512880"].quant_score > alloc_map["512480"].quant_score
    assert alloc_map["512880"].final_target_weight > alloc_map["512480"].final_target_weight


def test_cli_walkforward_subcommand_passes_args_through(monkeypatch: pytest.MonkeyPatch) -> None:
    import main as cli_main
    import walk_forward

    captured: dict[str, object] = {}

    def fake_wf_main(argv: list[str] | None = None) -> int:
        captured["argv"] = argv
        return 0

    monkeypatch.setattr(walk_forward, "main", fake_wf_main)
    assert cli_main.main(["walkforward", "--train-months", "12", "--test-months", "3"]) == 0
    assert captured["argv"] == ["--train-months", "12", "--test-months", "3"]

    assert cli_main.main(["walkforward"]) == 0
    assert captured["argv"] == []

    # 顶层帮助信息中应列出 walkforward 子命令
    assert "walkforward" in cli_main.build_parser().format_help()


def test_walk_forward_causal_cache_matches_uncached_bit_for_bit(tmp_path: Path) -> None:
    from walk_forward import WalkForwardValidator

    cfg_mgr = ConfigManager(tmp_path / "app_config.json")
    cfg_mgr.load()
    db = QuantDatabase(tmp_path / "quant.db")
    MarketCollector(cfg_mgr, db).seed_synthetic_demo_data(
        start_date="2023-01-03",
        end_date="2024-03-29",
    )
    validator = WalkForwardValidator(cfg_mgr, db)
    grid = [
        {
            "switch_cost_multiplier": 2.0,
            "min_holding_days": 5,
            "stop_loss_ma_window": 10,
            "target_benchmark_volatility": 0.18,
            "bear_market_max_exposure": 0.0,
        },
        {
            "switch_cost_multiplier": 4.0,
            "min_holding_days": 8,
            "stop_loss_ma_window": 20,
            "target_benchmark_volatility": 0.22,
            "bear_market_max_exposure": 0.50,
        },
    ]
    rep_cached = validator.run(
        start_date="2023-01-03",
        end_date="2024-03-29",
        train_months=9,
        test_months=3,
        param_grid=grid,
        use_cache=True,
    )
    rep_uncached = validator.run(
        start_date="2023-01-03",
        end_date="2024-03-29",
        train_months=9,
        test_months=3,
        param_grid=grid,
        use_cache=False,
    )
    assert rep_cached.final_nav == rep_uncached.final_nav
    assert rep_cached.total_return == rep_uncached.total_return
    assert rep_cached.max_drawdown == rep_uncached.max_drawdown
    assert rep_cached.sharpe_ratio == rep_uncached.sharpe_ratio
    assert rep_cached.total_filled_trades == rep_uncached.total_filled_trades
    assert rep_cached.total_fees == rep_uncached.total_fees
    assert rep_cached.total_cash_interest == rep_uncached.total_cash_interest
    assert rep_cached.nav_series == rep_uncached.nav_series



def test_walk_forward_report_is_readable_chinese_markdown() -> None:
    from walk_forward import WalkForwardFoldResult, WalkForwardReport, format_walk_forward_summary

    params = {
        "switch_cost_multiplier": 4.0,
        "min_holding_days": 5,
        "stop_loss_ma_window": 15,
        "target_benchmark_volatility": 0.22,
        "bear_market_max_exposure": 0.0,
    }
    folds = [
        WalkForwardFoldResult(
            fold_id=1, train_start="2021-01-01", train_end="2021-12-31",
            test_start="2022-01-01", test_end="2022-03-31", best_params=params,
            train_score=0.1, train_annualized_return=0.1, train_max_drawdown=-0.05, train_sharpe=0.5,
            test_trading_days=58, test_start_nav=100000.0, test_end_nav=99500.0,
            test_total_return=-0.005, test_max_drawdown=-0.02, test_filled_trades=7,
            test_fees=50.0, test_traded_notional=20000.0, test_cash_interest=10.0,
        ),
        WalkForwardFoldResult(
            fold_id=2, train_start="2021-04-01", train_end="2022-03-31",
            test_start="2022-04-01", test_end="2022-06-30", best_params=params,
            train_score=0.2, train_annualized_return=0.2, train_max_drawdown=-0.04, train_sharpe=0.8,
            test_trading_days=59, test_start_nav=99500.0, test_end_nav=105000.0,
            test_total_return=0.0553, test_max_drawdown=-0.01, test_filled_trades=9,
            test_fees=60.0, test_traded_notional=30000.0, test_cash_interest=12.0,
        ),
    ]
    nav_series = [
        {"trade_date": f"2022-01-{d:02d}", "nav": 100000.0 + d, "benchmark_nav": 100000.0 - d * 10}
        for d in range(1, 21)
    ]
    report = WalkForwardReport(
        start_date="2021-01-01", end_date="2022-06-30", oos_start_date="2022-01-01", oos_end_date="2022-06-30",
        oos_trading_days=117, train_months=12, test_months=3, initial_capital=100000.0,
        final_nav=105000.0, total_return=0.05, annualized_return=0.1, max_drawdown=-0.02,
        annualized_volatility=0.1, sharpe_ratio=0.5, calmar_ratio=5.0, annualized_turnover=19.0,
        cumulative_turnover=9.5, benchmark_return=-0.03, benchmark_annualized_return=-0.05,
        excess_return=0.08, total_filled_trades=16, total_fees=110.0, total_cash_interest=22.0,
        folds=folds, nav_series=nav_series,
    )
    text = format_walk_forward_summary(report)
    assert text.startswith("# 滚动样本外验证报告")
    assert "一句话结论" in text and "逐段结果" in text and "指标怎么读" in text
    assert "| 01 | 2022-01-01 ~ 2022-03-31 | -0.50% |" in text
    assert "换仓4x·持5日·MA15·波动22%·熊市0%" in text
    assert "盈利段：**1 / 2**" in text
    assert "熊市仓位选 0%（基本空仓）的段数：**2 / 2**" in text
    assert "最佳段对数收益占比" in text
    assert "剔除最佳段后其余段复利" in text
    assert "单段依赖警告" in text


def test_volatility_floor_shrinkage_prevents_ultra_low_vol_score_inflation() -> None:


    import pandas as pd

    cfg = AppConfig(initial_capital=100000.0)
    strategy = MomentumRotationStrategy(cfg)
    dates = pd.date_range("2025-01-01", periods=70, freq="B").strftime("%Y-%m-%d").tolist()

    # 512890 极窄幅慢爬（20日仅 +1.4%，无波动下若无 1.0% 下限会虚高到 >3）；应因 Score < 1.50 被现金池取代
    tiny_crawl = [1.0 + i * 0.0007 for i in range(70)]
    bars_map = {
        "512890": pd.DataFrame({"trade_date": dates, "close": tiny_crawl, "amount": [2e9] * 70}),
    }
    allocs, orders = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_map,
        current_positions={},
        total_equity=100000.0,
    )
    alloc_map = {a.symbol: a for a in allocs}
    assert alloc_map["512890"].quant_score < 1.50
    assert alloc_map["512890"].final_target_weight == 0.0
    assert orders == []


def test_benchmark_below_ma20_blocks_new_entries_but_keeps_held_winners() -> None:
    import pandas as pd

    cfg = AppConfig(initial_capital=100000.0)
    strategy = MomentumRotationStrategy(cfg)
    dates = pd.date_range("2025-01-01", periods=70, freq="B").strftime("%Y-%m-%d").tolist()

    # 沪深300仍高于 MA60（维持牛市判定），但近 5 日小幅回踩跌破 MA20
    bench_closes = [3800.0 + i * 8.0 for i in range(60)] + [4270.0, 4240.0, 4210.0, 4190.0, 4180.0, 4170.0, 4160.0, 4150.0, 4145.0, 4140.0]
    bench_df = pd.DataFrame({"trade_date": dates, "close": bench_closes})

    held_up = [1.0 + i * 0.004 for i in range(70)]
    new_up = [1.0 + i * 0.005 for i in range(70)]
    bars_map = {
        "512480": pd.DataFrame({"trade_date": dates, "close": held_up, "amount": [2e9] * 70}),
        "588000": pd.DataFrame({"trade_date": dates, "close": new_up, "amount": [2e9] * 70}),
    }
    cur_pos = {
        "512480": {
            "shares": 30000,
            "avg_cost": 1.05,
            "holding_days": 10,
            "last_buy_date": dates[-15],
        }
    }
    allocs, orders = strategy.generate_targets(
        as_of_date=dates[-1],
        bars_by_symbol=bars_map,
        current_positions=cur_pos,
        total_equity=100000.0,
        benchmark_df=bench_df,
    )
    alloc_map = {a.symbol: a for a in allocs}
    assert alloc_map["512480"].final_target_weight > 0.0
    assert alloc_map["588000"].final_target_weight == 0.0
    assert "000300<MA20" in alloc_map["588000"].reason
    assert not any(o.symbol == "588000" and o.side == "BUY" for o in orders)
    assert not any(o.symbol == "512480" and o.side == "SELL" for o in orders)


def test_default_vol_exposure_floor_prevents_overthrottling() -> None:
    cfg = AppConfig(initial_capital=100000.0)
    assert cfg.risk.min_vol_exposure_scale == pytest.approx(0.60)
    gateway = RiskGateway(cfg)
    # 即使极端高波（45% 年化），默认波动率降仓下限仍保留至少 60% 风险曝险空间
    scale, max_exp, note = gateway.compute_volatility_exposure_limit(0.45)
    assert scale == pytest.approx(0.60)
    assert max_exp == pytest.approx(0.60)
    assert note is not None and "60.0%" in note













