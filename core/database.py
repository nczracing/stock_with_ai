"""SQLite 本地持久化存储层。

统一管理行情日线缓存、新闻与 AI 分析日志、模拟盘账户状态、持仓明细（含买入日期以强制执行 T+1）、
模拟委托/成交流水及每日净值曲线。
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from core.config_manager import DB_FILE_PATH
from core.models import AgnesAnalysisResult, DailyBar, NewsItem, TradeExecution


class QuantDatabase:
    """轻量 SQLite 存储管理器。"""

    def __init__(self, db_path: Path = DB_FILE_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS daily_bars (
                    symbol TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    amount REAL NOT NULL,
                    pct_chg REAL NOT NULL DEFAULT 0.0,
                    is_synthetic INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (symbol, trade_date)
                );

                CREATE INDEX IF NOT EXISTS idx_daily_bars_date
                ON daily_bars (trade_date);

                CREATE TABLE IF NOT EXISTS news_items (
                    news_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    category TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ai_analysis_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    analyzed_at TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    sentiment_score REAL NOT NULL,
                    confidence REAL NOT NULL,
                    veto INTEGER NOT NULL,
                    narrative_conflict INTEGER NOT NULL,
                    noise_filtered INTEGER NOT NULL,
                    prompt_injection_detected INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS paper_account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    initial_capital REAL NOT NULL,
                    cash REAL NOT NULL,
                    peak_nav REAL NOT NULL,
                    kill_switch_active INTEGER NOT NULL DEFAULT 0,
                    kill_switch_reason TEXT DEFAULT '',
                    last_trade_date TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS paper_positions (
                    symbol TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    asset_type TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    shares INTEGER NOT NULL,
                    avg_cost REAL NOT NULL,
                    last_buy_date TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS paper_pending_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_date TEXT NOT NULL,
                    order_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING'
                );

                CREATE TABLE IF NOT EXISTS paper_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    name TEXT NOT NULL,
                    side TEXT NOT NULL,
                    signal_date TEXT NOT NULL,
                    exec_date TEXT NOT NULL,
                    shares INTEGER NOT NULL,
                    exec_price REAL NOT NULL,
                    gross_amount REAL NOT NULL,
                    commission REAL NOT NULL,
                    stamp_duty REAL NOT NULL,
                    transfer_fee REAL NOT NULL,
                    total_fee REAL NOT NULL,
                    net_cash_flow REAL NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS paper_nav_history (
                    trade_date TEXT PRIMARY KEY,
                    total_nav REAL NOT NULL,
                    cash REAL NOT NULL,
                    market_value REAL NOT NULL,
                    daily_return REAL NOT NULL,
                    drawdown REAL NOT NULL,
                    benchmark_close REAL DEFAULT 0.0,
                    brief_text TEXT DEFAULT '',
                    cash_interest REAL NOT NULL DEFAULT 0.0
                );
                """
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(paper_nav_history)").fetchall()
            }
            if "cash_interest" not in cols:
                conn.execute(
                    "ALTER TABLE paper_nav_history ADD COLUMN cash_interest REAL NOT NULL DEFAULT 0.0"
                )

    # ---------------- 行情操作 ----------------

    def get_latest_bar_date(self, symbol: str) -> Optional[str]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT MAX(trade_date) AS max_dt FROM daily_bars WHERE symbol = ?",
                (symbol,),
            ).fetchone()
            return row["max_dt"] if row and row["max_dt"] else None

    def upsert_daily_bars(self, bars: list[DailyBar]) -> int:
        if not bars:
            return 0
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO daily_bars (
                    symbol, trade_date, open, high, low, close,
                    volume, amount, pct_chg, is_synthetic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, trade_date) DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    volume = excluded.volume,
                    amount = excluded.amount,
                    pct_chg = excluded.pct_chg,
                    is_synthetic = excluded.is_synthetic
                """,
                [
                    (
                        b.symbol,
                        b.trade_date,
                        b.open,
                        b.high,
                        b.low,
                        b.close,
                        b.volume,
                        b.amount,
                        b.pct_chg,
                        1 if b.is_synthetic else 0,
                    )
                    for b in bars
                ],
            )
        return len(bars)

    def load_daily_bars(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> list[DailyBar]:
        query = "SELECT * FROM daily_bars WHERE symbol = ?"
        params: list[object] = [symbol]
        if start_date:
            query += " AND trade_date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND trade_date <= ?"
            params.append(end_date)
        query += " ORDER BY trade_date ASC"
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            DailyBar(
                symbol=r["symbol"],
                trade_date=r["trade_date"],
                open=r["open"],
                high=r["high"],
                low=r["low"],
                close=r["close"],
                volume=r["volume"],
                amount=r["amount"],
                pct_chg=r["pct_chg"],
                is_synthetic=bool(r["is_synthetic"]),
            )
            for r in rows
        ]

    def get_available_trade_dates(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> list[str]:
        query = "SELECT DISTINCT trade_date FROM daily_bars WHERE 1=1"
        params: list[object] = []
        if start_date:
            query += " AND trade_date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND trade_date <= ?"
            params.append(end_date)
        query += " ORDER BY trade_date ASC"
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [r["trade_date"] for r in rows]

    def has_only_synthetic_data(self) -> bool:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS total, SUM(is_synthetic) AS syn FROM daily_bars"
            ).fetchone()
            if not row or row["total"] == 0:
                return False
            return row["total"] == row["syn"]

    # ---------------- 新闻与 AI 日志 ----------------

    def upsert_news_items(self, items: list[NewsItem]) -> int:
        if not items:
            return 0
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO news_items (
                    news_id, symbol, title, content, source, published_at, category
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(news_id) DO UPDATE SET
                    title = excluded.title,
                    content = excluded.content,
                    source = excluded.source,
                    published_at = excluded.published_at,
                    category = excluded.category
                """,
                [
                    (i.news_id, i.symbol, i.title, i.content, i.source, i.published_at, i.category)
                    for i in items
                ],
            )
        return len(items)

    def log_ai_analysis(self, result: AgnesAnalysisResult) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO ai_analysis_logs (
                    symbol, analyzed_at, mode, sentiment_score, confidence,
                    veto, narrative_conflict, noise_filtered,
                    prompt_injection_detected, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.symbol,
                    result.analyzed_at,
                    result.mode,
                    result.sentiment_score,
                    result.confidence,
                    1 if result.veto else 0,
                    1 if result.narrative_conflict else 0,
                    1 if result.noise_filtered else 0,
                    1 if result.prompt_injection_detected else 0,
                    result.model_dump_json(),
                ),
            )

    def get_latest_ai_analysis(self, symbol: str) -> Optional[AgnesAnalysisResult]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT payload_json FROM ai_analysis_logs
                WHERE symbol = ?
                ORDER BY id DESC LIMIT 1
                """,
                (symbol,),
            ).fetchone()
        if not row:
            return None
        return AgnesAnalysisResult.model_validate_json(row["payload_json"])

    # ---------------- 模拟盘持久化 ----------------

    def init_paper_account_if_needed(self, initial_capital: float, now_str: str) -> dict:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM paper_account WHERE id = 1").fetchone()
            if not row:
                conn.execute(
                    """
                    INSERT INTO paper_account (
                        id, initial_capital, cash, peak_nav,
                        kill_switch_active, kill_switch_reason, last_trade_date, updated_at
                    ) VALUES (1, ?, ?, ?, 0, '', '', ?)
                    """,
                    (initial_capital, initial_capital, initial_capital, now_str),
                )
                row = conn.execute("SELECT * FROM paper_account WHERE id = 1").fetchone()
            return dict(row)

    def reset_paper_account(self, initial_capital: float, now_str: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM paper_positions")
            conn.execute("DELETE FROM paper_pending_orders")
            conn.execute("DELETE FROM paper_orders")
            conn.execute("DELETE FROM paper_nav_history")
            conn.execute("DELETE FROM paper_account")
            conn.execute(
                """
                INSERT INTO paper_account (
                    id, initial_capital, cash, peak_nav,
                    kill_switch_active, kill_switch_reason, last_trade_date, updated_at
                ) VALUES (1, ?, ?, ?, 0, '', '', ?)
                """,
                (initial_capital, initial_capital, initial_capital, now_str),
            )

    def record_paper_execution(self, exe: TradeExecution) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO paper_orders (
                    symbol, name, side, signal_date, exec_date, shares, exec_price,
                    gross_amount, commission, stamp_duty, transfer_fee, total_fee,
                    net_cash_flow, status, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exe.symbol,
                    exe.name,
                    exe.side,
                    exe.signal_date,
                    exe.exec_date,
                    exe.shares,
                    exe.exec_price,
                    exe.gross_amount,
                    exe.commission,
                    exe.stamp_duty,
                    exe.transfer_fee,
                    exe.total_fee,
                    exe.net_cash_flow,
                    exe.status,
                    exe.reason,
                ),
            )

    def save_pending_orders(
        self,
        signal_date: str,
        orders_json: list[str],
        preserve_ids: Optional[list[int]] = None,
    ) -> None:
        with self.connect() as conn:
            if preserve_ids:
                placeholders = ",".join("?" for _ in preserve_ids)
                conn.execute(
                    f"UPDATE paper_pending_orders SET status = 'CANCELLED' WHERE status = 'PENDING' AND id NOT IN ({placeholders})",
                    preserve_ids,
                )
            else:
                conn.execute(
                    "UPDATE paper_pending_orders SET status = 'CANCELLED' WHERE status = 'PENDING'"
                )
            for item in orders_json:
                conn.execute(
                    "INSERT INTO paper_pending_orders (signal_date, order_json, status) VALUES (?, ?, 'PENDING')",
                    (signal_date, item),
                )

    def load_pending_orders(self) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, signal_date, order_json FROM paper_pending_orders WHERE status = 'PENDING' ORDER BY id ASC"
            ).fetchall()
        return [
            {"id": r["id"], "signal_date": r["signal_date"], "order": json.loads(r["order_json"])}
            for r in rows
        ]

    def mark_pending_orders_done(self, order_ids: Optional[list[int]] = None) -> None:
        with self.connect() as conn:
            if order_ids is None:
                conn.execute("UPDATE paper_pending_orders SET status = 'DONE' WHERE status = 'PENDING'")
            elif order_ids:
                placeholders = ",".join("?" for _ in order_ids)
                conn.execute(
                    f"UPDATE paper_pending_orders SET status = 'DONE' WHERE status = 'PENDING' AND id IN ({placeholders})",
                    order_ids,
                )
