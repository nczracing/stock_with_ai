# A-Share Quantitative Simulation & AI Event-Driven Engine

[![CI](https://github.com/nczracing/stock_with_ai/actions/workflows/ci.yml/badge.svg)](https://github.com/nczracing/stock_with_ai/actions/workflows/ci.yml)

A daily-bar, swing-trading research system for the Chinese A-share market. It combines a
volatility-adjusted momentum rotation strategy with an **independent, hard-coded risk gateway**
and a **narrow-task LLM filter** (Agnes AI) that can only *veto* trades on major negative events.
It ships with a historical backtester and an after-close paper-trading simulator that both
reproduce real A-share trading rules.

> **Disclaimer:** This project is for research and education only. It is not investment advice,
> and it never places real orders.

---

## Highlights

- **No look-ahead bias** – signals use data up to and including day *T* close; orders execute at the *T+1* open.
- **Faithful A-share mechanics** – T+1 settlement, 100-share lots, price-limit blocking, two-sided frictions, cash interest.
- **AI as a veto, never a booster** – the LLM can only block or exit a position (`risk_score >= 7`); positive news never raises weights.
- **Safe degradation** – with no API key, malformed LLM output, or a network failure, the engine falls back to pure quantitative rules (`degraded_quant_only`) without raising or inventing signals.
- **Risk gateway independent of AI and strategy** – stop-loss, position caps, and a drawdown kill switch cannot be bypassed.

## Architecture

```text
.
├── main.py                      # Interactive menu + CLI entry point
├── app_config.example.json      # Fully redacted config template
├── .env.example                 # Optional environment-variable template
├── core/
│   ├── models.py                # Pydantic models: Instrument, DailyBar, NewsItem, AgnesAnalysisResult,
│   │                            #   TargetAllocation, ProposedOrder, RiskCheckReport, TradeExecution
│   ├── config_manager.py        # AppConfig / RiskConfig / TradingConfig, secret loading & masking, API connectivity test
│   └── database.py              # SQLite persistence (bars, news, AI logs, paper account/positions/orders/NAV)
├── collectors/
│   ├── market_collector.py      # akshare daily bars (dual-source failover, incremental cache, synthetic demo data)
│   └── news_collector.py        # News collection + built-in adversarial test samples
├── features/
│   └── agnes_analyzer.py        # Agnes AI risk filter: strict JSON schema, prompt-injection defense, safe degradation
├── strategies/
│   └── momentum_rotation.py     # Sharpe-momentum rotation + trend / liquidity / overbought filters
├── risk/
│   └── risk_gateway.py          # Hard risk gateway + A-share order matching and fee model
├── backtest/
│   └── engine.py                # Historical backtest vs. CSI 300 benchmark
├── paper_trading/
│   └── simulator.py             # After-close paper trading + short daily brief (+ desktop-pet JSON sync)
└── tests/
    └── test_mvp.py              # Rules, persistence and end-to-end tests
```

| Module | Responsibility |
| --- | --- |
| `models.py` | Strongly typed contracts shared by all layers, so layers stay decoupled. |
| `config_manager.py` | Loads/saves `config/app_config.json`, resolves runtime paths (source and PyInstaller `.exe`), masks secrets (`sk-****1234`), and tests Agnes connectivity. |
| `database.py` | `QuantDatabase`: SQLite tables `daily_bars`, `news_items`, `ai_analysis_logs`, `paper_account`, `paper_positions`, `paper_pending_orders`, `paper_orders`, `paper_nav_history`. |
| `agnes_analyzer.py` | Sends news inside an `<UNTRUSTED_NEWS_DATA>` boundary, validates a strict schema (`risk_score` 0-10, `event_type`, `summary`), flags sarcasm/noise, narrative conflict and prompt injection. `risk_score >= 7` sets `veto=True`. |
| `momentum_rotation.py` | Score = 20-day return / 20-day daily-return std. Requires `Close > MA20 > MA60`, positive momentum and minimum turnover. Inverse-volatility weights, up to 2 positions, bear-market exposure cap via CSI 300 vs. MA60. |
| `risk_gateway.py` | Independent hard stops, position caps, kill switch, plus `execute_order_with_a_share_rules` for T+1 matching. |
| `engine.py` | `BacktestEngine` produces `BacktestReport` (returns, drawdown, kill-switch events, benchmark comparison). |
| `simulator.py` | `PaperTradingSimulator` runs end-of-day analysis, queues next-open orders, accrues cash interest, writes a short daily brief. |

### Decision flow

```text
Daily bars + news
      │
      ▼
 Agnes analyzer (veto only) ──┐
      │                       ▼
      └────────► Momentum rotation strategy ──► Proposed orders (signal at T close)
                                                      │
                                                      ▼
                                       Risk gateway (stops, caps, kill switch)
                                                      │
                                                      ▼
                           A-share matching at T+1 open (lots, limits, T+1, fees)
```

## A-Share Trading Rules Reproduced

| Rule | Implementation |
| --- | --- |
| **T+1 settlement** | Shares bought on date *D* cannot be sold on or before *D*; such sells are rejected (`last_buy_date >= exec_date`). Signals are generated at *T* close and matched at the *T+1* open. |
| **100-share lots** | Buys are floored to multiples of 100 shares and shrunk lot-by-lot until affordable with fees; fewer than 100 shares is rejected. |
| **Price limits** | Per-instrument `limit_pct` (default 10%; 20% for STAR/ChiNext instruments such as 588000 and 300750). A buy is blocked when the open is at/near limit-up; a sell is blocked when the open is at/near limit-down (within 0.3% of the limit price). |
| **Commission** | `0.025%` of turnover, minimum **CNY 5** per order, both sides. |
| **Stamp duty** | `0.05%`, **stocks only, sell side only**; ETFs exempt. |
| **Transfer fee** | `0.001%`, **stocks only, both sides**; ETFs exempt. |
| **Slippage** | `5 bps` per side, applied against the trader (buy higher, sell lower). |
| **Cash interest** | Idle cash accrues `1.6%` annualized (money-market-fund proxy), credited daily at `rate / 252`. |
| **Liquidity filter** | 20-day average turnover must be at least CNY 50M. |

All of the above are configurable in `TradingConfig` (`core/config_manager.py`).

### Risk gateway defaults (independent of AI)

- Single stock cap: **20%**; single sector ETF cap: **50%**; max **2** simultaneous positions.
- Hard stop-loss: **-4.5%** vs. cost, or a confirmed MA10 breakdown (2 consecutive closes below MA10); bypasses the minimum holding period but still respects T+1.
- Minimum holding period: 5 trading days (offensive), 10 (defensive, e.g. dividend low-vol ETF).
- Overbought filter: no new buys when 20-day BIAS exceeds 7%.
- Bear regime (CSI 300 below MA60): total exposure capped at 50%, only defensive symbols allowed.
- **Kill switch:** portfolio drawdown of **-12%** liquidates and locks new positions; automatic restart requires a 20-trading-day cool-down and CSI 300 back above MA20 or MA60 (cool-down `0` = permanent lock until manual reset).

## Getting Started

### 1. Prerequisites

- Python 3.12+ (pinned runtime and test dependencies in `requirements.txt`)
- Windows is the primary target (a PyInstaller build script is provided); the source runs on any OS with the dependencies installed.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure your API key (never commit it)

Copy the redacted template and fill in your real key. The runtime config lives in `config/app_config.json`, which is git-ignored.

```bash
# Windows PowerShell
New-Item -ItemType Directory -Force config | Out-Null
Copy-Item app_config.example.json config/app_config.json
# macOS / Linux
# mkdir -p config && cp app_config.example.json config/app_config.json
```

Edit `config/app_config.json` and replace `"YOUR_API_KEY_HERE"` with your Agnes AI key
(also set `agnes_api_base_url` / `agnes_model` if needed).

**Alternative – environment variables / `.env`:** copy `.env.example` to `.env` and set
`AGNES_API_KEY`, `AGNES_API_BASE_URL`, `AGNES_MODEL`.

Resolution order: **non-empty value in local `config/app_config.json` > process environment variable > `.env` file > built-in default.**
Values supplied through the environment are never written back into the JSON file.
The placeholder `YOUR_API_KEY_HERE` is treated as "not configured".

If credentials are missing, startup prints a clear notice explaining how to configure them and the
system runs in **safe degraded mode** (pure quantitative rules, AI veto unavailable).

You can also configure interactively (the key is entered with hidden input and shown masked):

```bash
python main.py config          # wizard
python main.py config --show   # show masked configuration
python main.py config --test   # connectivity + latency test
```

### 3. Run

```bash
python main.py                         # interactive menu

python main.py fetch                   # incremental A-share daily bars into local SQLite
python main.py fetch --demo            # offline synthetic demo data (no network needed)
python main.py analyze                 # AI risk-veto, conflict, sarcasm and prompt-injection samples
python main.py backtest                # historical backtest, report in reports/backtest_report.md

python main.py paper --action week     # 5-day paper-trading rehearsal
python main.py paper --action run      # after-close analysis for the latest trading day
python main.py paper --action status   # NAV, positions and latest brief
```

### 4. Testing & Development Guidelines

Run the full test suite locally (all unit, rule-verification, and end-to-end tests):

```bash
pytest -v
```

**Development & CI standards:**

- **Continuous Integration**: Every `push` and `pull_request` targeting `main` triggers [`.github/workflows/ci.yml`](.github/workflows/ci.yml), which installs pinned dependencies from `requirements.txt` and runs `pytest -v` on Ubuntu. All tests must pass locally before pushing.
- **Deterministic Dependencies**: Runtime, packaging, and test dependencies (`numpy`, `pandas`, `akshare`, `pydantic`, `httpx`, `rich`, `pyinstaller`, `pytest`) are pinned to exact tested versions in `requirements.txt`.
- **No Look-Ahead Bias**: Strategy signals computed for date *T* may only read bars with `trade_date <= T`; orders execute no earlier than *T+1* open.
- **Zero-Secret Commits**: Never hardcode or commit API keys, `.env`, `app_config.json`, SQLite databases (`*.db`), generated `reports/`, or build artifacts (`dist/`, `build/`). Always run offline-safe tests using `tmp_path` isolation and mocked network responses.

### 5. Optional: build a Windows executable

```bat
build_exe.bat
```

Runtime data (`config/`, `data/`, `logs/`, `reports/`) is always stored outside the PyInstaller temp
directory. Override the location with `AI_INVEST_HOME`, and the desktop-pet sync file with
`AI_INVEST_PET_BRIEF_PATH`.

## Repository Hygiene

The following are intentionally excluded by `.gitignore`: real secrets (`.env`, `app_config.json`),
local databases and market caches, logs, generated `reports/`, the desktop-pet runtime file `latest_pet_brief.json`, and
PyInstaller output (`build/`, `dist/`, `*.spec`, `*.exe`).
