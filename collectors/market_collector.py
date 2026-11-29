"""A 股日线行情采集与本地 SQLite 增量缓存模块。

支持：
1. 优先通过 akshare（东方财富接口 + 新浪财经自动容灾回退）拉取前复权（qfq）日线数据；
2. 本地 SQLite 增量更新与断点续传，自动计算日涨跌幅；
3. 网络不可用或接口限流时自动回退至本地 SQLite 历史缓存；
4. 流动性（近 N 日日均成交额）过滤接口；
5. 显式调用 `--demo` 时生成带 `is_synthetic=True` 标记的 2021–2026 离线演示行情。
"""

from __future__ import annotations

import logging
import math
import random
import time
from datetime import date, datetime, timedelta
from typing import Callable, Optional

import akshare as ak
import pandas as pd

from core.config_manager import BENCHMARK_SYMBOL, ConfigManager
from core.database import QuantDatabase
from core.models import DailyBar, Instrument

logger = logging.getLogger(__name__)


def _to_sina_symbol(symbol: str, is_index: bool = False) -> str:
    """将 6 位证券代码转换为新浪财经所需的 sh/sz 前缀格式。"""
    if is_index:
        return f"sh{symbol}" if symbol.startswith("000") else f"sz{symbol}"
    if symbol.startswith(("5", "6", "9")):
        return f"sh{symbol}"
    return f"sz{symbol}"


def _next_day_str(date_str: str) -> str:
    dt = datetime.strptime(date_str, "%Y-%m-%d").date() + timedelta(days=1)
    return dt.strftime("%Y%m%d")


def _normalize_df_to_bars(
    df: pd.DataFrame,
    symbol: str,
    start_date: str,
    end_date: str,
) -> list[DailyBar]:
    """将东财或新浪返回的 DataFrame 统一标准化为 DailyBar 列表。"""
    if df is None or df.empty:
        return []

    rename_map = {
        "日期": "date",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
        "涨跌幅": "pct_chg",
    }
    work = df.rename(columns=rename_map).copy()
    work["date"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m-%d")

    start_iso = f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:8]}" if "-" not in start_date else start_date
    end_iso = f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:8]}" if "-" not in end_date else end_date
    work = work[(work["date"] >= start_iso) & (work["date"] <= end_iso)]
    work = work.sort_values("date").drop_duplicates(subset=["date"])

    if work.empty:
        return []

    if "amount" not in work.columns:
        work["amount"] = work["close"].astype(float) * work["volume"].astype(float)
    if "pct_chg" not in work.columns:
        work["pct_chg"] = work["close"].astype(float).pct_change().fillna(0.0) * 100.0

    bars: list[DailyBar] = []
    for _, row in work.iterrows():
        close_val = float(row["close"])
        if close_val <= 0:
            continue
        bars.append(
            DailyBar(
                symbol=symbol,
                trade_date=str(row["date"]),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=close_val,
                volume=float(row.get("volume", 0.0) or 0.0),
                amount=float(row.get("amount", 0.0) or 0.0),
                pct_chg=float(row.get("pct_chg", 0.0) or 0.0),
                is_synthetic=False,
            )
        )
    return bars


class MarketCollector:
    """行情采集与增量持久化控制器。"""

    def __init__(self, config_manager: ConfigManager, db: QuantDatabase) -> None:
        self.config_manager = config_manager
        self.db = db

    def _fetch_etf_from_ak(self, symbol: str, start_ymd: str, end_ymd: str) -> tuple[list[DailyBar], str]:
        # 多源兜底：优先东财(qfq) -> 腾讯(qfq，不依赖 py_mini_racer) -> 新浪
        errors: list[str] = []
        try:
            df = ak.fund_etf_hist_em(
                symbol=symbol,
                period="daily",
                start_date=start_ymd,
                end_date=end_ymd,
                adjust="qfq",
            )
            bars = _normalize_df_to_bars(df, symbol, start_ymd, end_ymd)
            if bars:
                return bars, "akshare_em"
        except Exception as exc:
            errors.append(f"em:{type(exc).__name__}")

        tx_fn = getattr(ak, "stock_zh_a_hist_tx", None)
        if tx_fn is not None:
            try:
                df_tx = tx_fn(
                    symbol=_to_sina_symbol(symbol),
                    start_date=start_ymd,
                    end_date=end_ymd,
                    adjust="qfq",
                )
                bars = _normalize_df_to_bars(df_tx, symbol, start_ymd, end_ymd)
                if bars:
                    return bars, "akshare_tx"
            except Exception as exc:
                errors.append(f"tx:{type(exc).__name__}")

        try:
            df_sina = ak.fund_etf_hist_sina(symbol=_to_sina_symbol(symbol))
            bars = _normalize_df_to_bars(df_sina, symbol, start_ymd, end_ymd)
            return bars, "akshare_sina"
        except Exception as exc:
            errors.append(f"sina:{type(exc).__name__}:{exc}")
            raise RuntimeError("; ".join(errors)) from exc

    def _fetch_stock_from_ak(self, symbol: str, start_ymd: str, end_ymd: str) -> tuple[list[DailyBar], str]:
        # 多源兜底：优先东财(qfq) -> 腾讯(qfq，不依赖 py_mini_racer) -> 新浪(qfq)
        errors: list[str] = []
        try:
            stock_fn = getattr(ak, "stock_zh_a_hist_em", None) or getattr(ak, "stock_zh_a_hist")
            df = stock_fn(
                symbol=symbol,
                period="daily",
                start_date=start_ymd,
                end_date=end_ymd,
                adjust="qfq",
            )
            bars = _normalize_df_to_bars(df, symbol, start_ymd, end_ymd)
            if bars:
                return bars, "akshare_em"
        except Exception as exc:
            errors.append(f"em:{type(exc).__name__}")

        tx_fn = getattr(ak, "stock_zh_a_hist_tx", None)
        if tx_fn is not None:
            try:
                df_tx = tx_fn(
                    symbol=_to_sina_symbol(symbol),
                    start_date=start_ymd,
                    end_date=end_ymd,
                    adjust="qfq",
                )
                bars = _normalize_df_to_bars(df_tx, symbol, start_ymd, end_ymd)
                if bars:
                    return bars, "akshare_tx"
            except Exception as exc:
                errors.append(f"tx:{type(exc).__name__}")

        try:
            sina_fn = getattr(ak, "stock_zh_a_hist_sina", None) or getattr(ak, "stock_zh_a_daily")
            df_sina = sina_fn(
                symbol=_to_sina_symbol(symbol),
                start_date=start_ymd,
                end_date=end_ymd,
                adjust="qfq",
            )
            bars = _normalize_df_to_bars(df_sina, symbol, start_ymd, end_ymd)
            return bars, "akshare_sina"
        except Exception as exc:
            errors.append(f"sina:{type(exc).__name__}:{exc}")
            raise RuntimeError("; ".join(errors)) from exc

    def _fetch_index_from_ak(self, symbol: str, start_ymd: str, end_ymd: str) -> tuple[list[DailyBar], str]:
        # 多源兜底：优先东财 -> 腾讯(不依赖 py_mini_racer) -> 新浪
        errors: list[str] = []
        try:
            idx_fn = getattr(ak, "index_zh_hist_em", None) or getattr(ak, "index_zh_a_hist")
            df = idx_fn(
                symbol=symbol,
                period="daily",
                start_date=start_ymd,
                end_date=end_ymd,
            )
            bars = _normalize_df_to_bars(df, symbol, start_ymd, end_ymd)
            if bars:
                return bars, "akshare_em"
        except Exception as exc:
            errors.append(f"em:{type(exc).__name__}")

        tx_idx_fn = getattr(ak, "index_zh_daily_tx", None)
        if tx_idx_fn is not None:
            try:
                df_tx = tx_idx_fn(
                    symbol=_to_sina_symbol(symbol, is_index=True),
                    start_date=start_ymd,
                    end_date=end_ymd,
                )
                bars = _normalize_df_to_bars(df_tx, symbol, start_ymd, end_ymd)
                if bars:
                    return bars, "akshare_tx"
            except Exception as exc:
                errors.append(f"tx:{type(exc).__name__}")

        try:
            sina_idx_fn = getattr(ak, "index_zh_daily_sina", None) or getattr(ak, "stock_zh_index_daily")
            df_sina = sina_idx_fn(symbol=_to_sina_symbol(symbol, is_index=True))
            bars = _normalize_df_to_bars(df_sina, symbol, start_ymd, end_ymd)
            return bars, "akshare_sina"
        except Exception as exc:
            errors.append(f"sina:{type(exc).__name__}:{exc}")
            raise RuntimeError("; ".join(errors)) from exc

    def sync_symbol(
        self,
        symbol: str,
        asset_type: str,
        start_date: str = "2021-01-01",
        end_date: Optional[str] = None,
        max_retries: int = 2,
        retry_delay_range: tuple[float, float] = (0.3, 0.5),
    ) -> dict[str, object]:
        """增量同步单个标的行情到 SQLite；支持最多 max_retries 次防限流重试，失败则自动回退本地缓存。"""
        today_str = end_date or date.today().strftime("%Y-%m-%d")
        latest = self.db.get_latest_bar_date(symbol)

        if latest and latest >= today_str:
            cached = self.db.load_daily_bars(symbol)
            return {
                "symbol": symbol,
                "status": "cached_up_to_date",
                "source": "sqlite_cache",
                "added": 0,
                "total": len(cached),
                "latest_date": latest,
            }

        start_ymd = _next_day_str(latest) if latest else start_date.replace("-", "")
        end_ymd = today_str.replace("-", "")

        total_attempts = max(1, int(max_retries) + 1)
        delay_lo, delay_hi = min(retry_delay_range), max(retry_delay_range)
        last_exc: Optional[Exception] = None

        for attempt in range(1, total_attempts + 1):
            try:
                if asset_type == "etf":
                    bars, source = self._fetch_etf_from_ak(symbol, start_ymd, end_ymd)
                elif asset_type == "index":
                    bars, source = self._fetch_index_from_ak(symbol, start_ymd, end_ymd)
                else:
                    bars, source = self._fetch_stock_from_ak(symbol, start_ymd, end_ymd)

                # 初次全量拉取若返回空数据，视为接口疑似限流并重试
                if not bars and not latest and attempt < total_attempts:
                    raise RuntimeError("接口返回空行情数据，触发重试")

                # 若新拉取的第一条缺 pct_chg，结合本地最后一条收盘价补算
                if bars and latest:
                    prev_bars = self.db.load_daily_bars(symbol, end_date=latest)
                    if prev_bars and abs(bars[0].pct_chg) < 1e-9:
                        prev_close = prev_bars[-1].close
                        if prev_close > 0:
                            bars[0].pct_chg = round((bars[0].close / prev_close - 1.0) * 100.0, 4)

                added = self.db.upsert_daily_bars(bars)
                all_bars = self.db.load_daily_bars(symbol)
                return {
                    "symbol": symbol,
                    "status": "updated",
                    "source": source,
                    "added": added,
                    "total": len(all_bars),
                    "latest_date": all_bars[-1].trade_date if all_bars else None,
                    "attempts": attempt,
                }
            except Exception as exc:
                last_exc = exc
                if attempt < total_attempts:
                    sleep_sec = random.uniform(delay_lo, delay_hi)
                    logger.warning(
                        "拉取 %s 第 %d/%d 次失败 (%s: %s)，%.2fs 后重试...",
                        symbol,
                        attempt,
                        total_attempts,
                        type(exc).__name__,
                        exc,
                        sleep_sec,
                    )
                    time.sleep(sleep_sec)

        cached = self.db.load_daily_bars(symbol)
        return {
            "symbol": symbol,
            "status": "fallback_cache" if cached else "error",
            "source": "sqlite_cache" if cached else "none",
            "added": 0,
            "total": len(cached),
            "latest_date": cached[-1].trade_date if cached else None,
            "attempts": total_attempts,
            "error": f"{type(last_exc).__name__}: {last_exc}" if last_exc else "unknown error",
        }

    def sync_universe(
        self,
        start_date: str = "2021-01-01",
        end_date: Optional[str] = None,
        delay_range: tuple[float, float] = (0.3, 0.5),
        max_retries: int = 2,
        request_delay_sec: Optional[float] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> list[dict[str, object]]:
        """同步配置中的所有启用标的及沪深300基准指数（标的间随机休眠 0.3~0.5s + 最多 2 次重试）。"""
        cfg = self.config_manager.get()
        targets: list[tuple[str, str, str]] = [
            (BENCHMARK_SYMBOL, "沪深300指数", "index")
        ]
        for inst in cfg.universe:
            if inst.enabled:
                targets.append((inst.symbol, inst.name, inst.asset_type))

        delay_lo, delay_hi = min(delay_range), max(delay_range)
        results: list[dict[str, object]] = []
        for idx, (sym, name, atype) in enumerate(targets):
            if progress_cb:
                progress_cb(f"[{idx + 1}/{len(targets)}] 正在增量同步 {sym} ({name})...")
            res = self.sync_symbol(
                sym,
                atype,
                start_date=start_date,
                end_date=end_date,
                max_retries=max_retries,
                retry_delay_range=(delay_lo, delay_hi),
            )
            res["name"] = name
            results.append(res)
            if idx < len(targets) - 1 and res["status"] != "cached_up_to_date":
                sleep_sec = (
                    float(request_delay_sec)
                    if request_delay_sec is not None
                    else random.uniform(delay_lo, delay_hi)
                )
                if sleep_sec > 0:
                    time.sleep(sleep_sec)
        return results

    def load_bars_frame(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """从本地 SQLite 读取指定标的行情为 DataFrame（按日期升序）。"""
        bars = self.db.load_daily_bars(symbol, start_date=start_date, end_date=end_date)
        if not bars:
            return pd.DataFrame()
        df = pd.DataFrame([b.model_dump() for b in bars])
        df = df.sort_values("trade_date").reset_index(drop=True)
        return df

    @staticmethod
    def check_liquidity(bars_df: pd.DataFrame, min_avg_turnover: float, lookback: int = 20) -> bool:
        """流动性/成交额过滤：要求近 lookback 个交易日日均成交额不低于阈值。"""
        if bars_df.empty or len(bars_df) < min(5, lookback):
            return False
        recent = bars_df.tail(lookback)
        avg_amount = float(recent["amount"].mean())
        return avg_amount >= min_avg_turnover

    def seed_synthetic_demo_data(
        self,
        start_date: str = "2021-01-04",
        end_date: Optional[str] = None,
    ) -> int:
        """生成带 `is_synthetic=True` 标记的离线演示行情数据（仅用于无网或离线演示）。"""
        cfg = self.config_manager.get()
        end_dt = datetime.strptime(end_date or date.today().strftime("%Y-%m-%d"), "%Y-%m-%d").date()
        cur = datetime.strptime(start_date, "%Y-%m-%d").date()

        trade_dates: list[str] = []
        while cur <= end_dt:
            if cur.weekday() < 5:
                trade_dates.append(cur.strftime("%Y-%m-%d"))
            cur += timedelta(days=1)

        rng = random.Random(20261123)
        total_inserted = 0

        # 生成基准 + 全部启用标的的关联随机游走行情（带板块周期轮动特征）
        specs: list[tuple[str, float, float, float, float]] = [
            (BENCHMARK_SYMBOL, 4200.0, 0.00015, 0.011, 1.8e11),
        ]
        base_prices: dict[str, tuple[float, float, float, float]] = {
            "510300": (4.20, 0.00018, 0.011, 2.5e9),
            "588000": (1.15, 0.00030, 0.018, 1.8e9),
            "512890": (0.95, 0.00032, 0.009, 6.5e8),
            "510500": (6.10, 0.00022, 0.013, 1.4e9),
            "512480": (0.92, 0.00035, 0.020, 1.2e9),
            "512010": (0.58, 0.00010, 0.015, 7.5e8),
            "512880": (0.98, 0.00020, 0.017, 1.6e9),
            "600519": (1750.0, 0.00012, 0.016, 4.2e9),
            "601318": (52.0, 0.00015, 0.015, 2.8e9),
            "600036": (36.0, 0.00022, 0.014, 2.4e9),
            "300750": (210.0, 0.00032, 0.022, 5.1e9),
            "601899": (11.5, 0.00040, 0.019, 2.9e9),
            "000333": (62.0, 0.00025, 0.015, 2.1e9),
        }
        for inst in cfg.universe:
            if inst.enabled:
                p0, drift, vol, amt = base_prices.get(inst.symbol, (25.0, 0.0002, 0.016, 5.0e8))
                specs.append((inst.symbol, p0, drift, vol, amt))

        market_factors = [rng.gauss(0.0, 0.008) for _ in trade_dates]

        for idx_s, (sym, p0, drift, vol, base_amt) in enumerate(specs):
            bars: list[DailyBar] = []
            price = p0
            phase_shift = idx_s * 0.7
            for i, dt_str in enumerate(trade_dates):
                # 叠加行业周期波段以测试动量轮动有效性
                regime = 0.0006 * math.sin(i / 45.0 + phase_shift)
                ret = drift + regime + 0.65 * market_factors[i] + rng.gauss(0.0, vol)
                ret = max(-0.095, min(0.095, ret))
                open_p = round(price * (1.0 + rng.gauss(0.0, 0.0025)), 3)
                close_p = round(price * (1.0 + ret), 3)
                high_p = round(max(open_p, close_p) * (1.0 + abs(rng.gauss(0.0, 0.004))), 3)
                low_p = round(min(open_p, close_p) * (1.0 - abs(rng.gauss(0.0, 0.004))), 3)
                amount = round(base_amt * rng.uniform(0.7, 1.45), 2)
                volume = round(amount / max(close_p, 0.01), 2)
                pct = round((close_p / price - 1.0) * 100.0, 4)

                bars.append(
                    DailyBar(
                        symbol=sym,
                        trade_date=dt_str,
                        open=open_p,
                        high=high_p,
                        low=low_p,
                        close=close_p,
                        volume=volume,
                        amount=amount,
                        pct_chg=pct,
                        is_synthetic=True,
                    )
                )
                price = close_p

            total_inserted += self.db.upsert_daily_bars(bars)

        return total_inserted
