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
│   ├── agnes_analyzer.py        # Agnes AI risk filter: strict JSON schema, prompt-injection defense, safe degradation
│   └── quant_factors.py         # Conservative dual-window volatility factor: max(std_10, std_20, 0.010) Sharpe momentum
├── strategies/
│   └── momentum_rotation.py     # Sharpe-momentum rotation + conviction/BIAS20/trailing-profit & No-Trade Zone filters
├── risk/
│   └── risk_gateway.py          # Hard risk gateway + A-share order matching and fee model
├── backtest/
│   └── engine.py                # Historical backtest vs. CSI 300 benchmark
├── walk_forward.py              # Strict zero-lookahead 12M/3M rolling Walk-Forward OOS validator
├── paper_trading/
│   └── simulator.py             # After-close paper trading + short daily brief (+ desktop-pet JSON sync)
├── RESEARCH_LOG.md              # Structured autonomous Walk-Forward & structural experiment ledger
└── tests/
    └── test_mvp.py              # Rules, persistence, factor and end-to-end tests
```

| Module | Responsibility |
| --- | --- |
| `models.py` | Strongly typed contracts shared by all layers, so layers stay decoupled. |
| `config_manager.py` | Loads/saves `config/app_config.json`, resolves runtime paths (source and PyInstaller `.exe`), masks secrets (`sk-****1234`), and tests Agnes connectivity. |
| `database.py` | `QuantDatabase`: SQLite tables `daily_bars`, `news_items`, `ai_analysis_logs`, `paper_account`, `paper_positions`, `paper_pending_orders`, `paper_orders`, `paper_nav_history`. |
| `agnes_analyzer.py` | Sends news inside an `<UNTRUSTED_NEWS_DATA>` boundary, validates a strict schema (`risk_score` 0-10, `event_type`, `summary`), flags sarcasm/noise, narrative conflict and prompt injection. `risk_score >= 7` sets `veto=True`. |
| `quant_factors.py` | Computes `compute_conservative_sharpe_momentum` using `max(std_10, std_20, 0.010)` to penalize 10-day volatility spikes and prevent low-vol crawl inflation. |
| `momentum_rotation.py` | Combines conservative Sharpe momentum (`Score >= 1.50` entry bar), `Close > MA20 > MA60`, `BIAS_20 <= 7%`, No-Trade Zone switch cost buffer, trailing profit protection (`+8% / -5%`), inverse-vol sizing, and CSI 300 regime filtering. |
| `risk_gateway.py` | Independent hard stops, position caps, kill switch, plus `execute_order_with_a_share_rules` for T+1 matching. |
| `engine.py` | `BacktestEngine` produces `BacktestReport` (returns, drawdown, kill-switch events, benchmark comparison). |
| `walk_forward.py` | Runs 20 continuous rolling `12M Train / 3M OOS Test` folds with strict `trade_date <= train_end` tuning and zero look-ahead. |
| `simulator.py` | `PaperTradingSimulator` runs end-of-day analysis, queues next-open orders, accrues cash interest, writes a short daily brief. |

## Out-of-Sample Walk-Forward Benchmark (`2022-01-04 ~ 2026-11-27`)

Evaluated under strict continuous `12M Train / 3M OOS Test` rolling validation (`1,187` OOS trading days, `20` non-overlapping folds) with full A-share frictions (T+1, 100-share lots, limit up/down, two-sided slippage/fees, 1.6% cash pool yield). Full ablation and structural experiment history is logged in [`RESEARCH_LOG.md`](RESEARCH_LOG.md).

| Strategy / Benchmark | OOS Total Return | OOS Ann. Return | OOS Max Drawdown | OOS Sharpe (Rf=2%) | OOS Calmar Ratio | OOS Ann. Turnover | Trades |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CSI 300 Benchmark (`000300`)** | -17.38% | -3.97% | -35.76% | -0.330 | -0.111 | — | — |
| **Pre-Loop V4 Baseline (Round 0)** | +3.44% | +0.72% | -20.45% | -0.100 | 0.035 | 2467.4% | 327 |
| **Evolved Architecture (Round 25 KEEP)** | +17.33% | +3.45% | -13.04% | +0.127 | 0.265 | 1931.4% | 265 |
| **Round 33 KEEP (grid without MA10)** | +22.05% | +4.32% | -13.32% | +0.215 | 0.325 | 1404.0% | 195 |
| **Round 51 KEEP (vol floor 60%)** | +22.80% | +4.46% | -13.32% | +0.225 | 0.335 | 1412.8% | 195 |
| **Round 52 KEEP (12-combo grid)** | +30.24% | +5.77% | -13.89% | +0.353 | 0.415 | 1516.8% | 209 |
| **Round 53 KEEP (2-combo grid @ 5bp)** | +34.42% | +6.48% | -13.82% | +0.416 | 0.469 | 1565.8% | 213 |
| **Current Best (Round 56 KEEP, switch 3.0x @ 5bp)** | **+34.67%** | **+6.52%** | **-13.65%** | **+0.420** | **0.478** | **1555.7%** | **211** |
| **Same config @ 10bp slippage (primary gate)** | **+26.71%** | **+5.15%** | **-13.05%** | **+0.312** | **0.395** | **1420.6%** | **197** |

*Fold concentration (Round 57, critical): about **94–101% of the log OOS return** comes from **Fold 15 alone** (`2025-07-01 ~ 2025-09-30`). Leave-one-out without that quarter: **`+1.70%` at 5bp**, **`-0.31%` at 10bp**. The walk-forward report now prints a 「单段依赖警告」 automatically. Headline totals must not be read as a stable edge.*

*Round 56 note: switch-cost buffer raised to `3.0x` (Walk-Forward grid + `TradingConfig` default). **Primary evaluation is now 10bp one-way slippage** after Round 55 showed the 5bp assumption roughly halves the edge. At 10bp, R56 beats R53 on every split (`12M/3M` `+26.71%` / Sharpe `0.312` vs `+21.79%` / `0.228`; `9M/3M` `+18.42%` / `0.146` vs `+15.09%` / `0.088`; `12M/6M` `+26.22%` / `0.304` vs `+23.31%` / `0.257`) with lower turnover. Plateau: `2.5x` similar, `3.5x` fails `9M/3M`. At legacy 5bp, R56 is nearly flat vs R53.*

*Cost sensitivity (Round 55): under R53, doubling slippage `5 -> 10 bps` cut `12M/3M` from `+34.42%` (Sharpe `0.416`) to `+21.79%` (Sharpe `0.228`); at `20 bps` the edge disappeared. Annualised turnover ~`1500%` makes friction the binding constraint.*

*Round 53 note: the grid was reduced to 2 combos (only the stop-loss MA window `[15, 20]` stays adaptive; vol target `0.20`, bear exposure `0.50`, min hold `5` days fixed). Across the three splits at 5bp: `12M/3M` `+34.42%` / Sharpe `0.416`; `9M/3M` `+27.82%` / `0.289`; `12M/6M` `+37.58%` / `0.470`. **Read 5bp numbers as an optimistic upper bound:** rounds 52–53 reused the same 2022–2026 OOS sample for selection; fixing bear exposure at 50% also removes the 0% insurance option.*

*Round 52 note: the Walk-Forward grid was shrunk from 48 to 12 combos by fixing the switch-cost buffer (`2.0x`) and minimum holding period (`5` days); across all three splits return, Sharpe and Calmar improve (`12M/3M` `+30.24%` / `0.353`; `9M/3M` `+23.90%` / `0.230`; `12M/6M` `+35.46%` / `0.440`), with max drawdown within `-13.9%`. Caveats: the gains are concentrated in the 2022–2024 weak phase (second-half returns are flat-to-slightly-lower at `12M/3M`), and the choice of fixed values used full-sample information, partly mitigated by identical direction in both independent halves. Details in `RESEARCH_LOG.md` Round 52.*

*Multi-split robustness note (Round 51, previous best): Round 51 (`min_vol_exposure_scale = 0.60`, centered in the `[0.50, 0.70]` non-degrading plateau) beats or matches both Round 33 and the pre-R33 MA10 grid across all three walk-forward splits (`12M/3M`: `+22.80%` / Sharpe `0.225`; `9M/3M`: `+8.20%` / Sharpe `-0.039`, MDD `-13.24%`; `12M/6M`: `+23.03%` / Sharpe `0.233`, MDD `-13.24%`). Caveat: `9M/3M` absolute OOS Sharpe remains slightly negative (`-0.039`), reflecting weak absolute beta in the 2022–2024 bear phases. See [`RESEARCH_LOG.md`](RESEARCH_LOG.md) for all structural and parameter ablation rounds.*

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
- Hard stop-loss: **-4.5%** vs. cost, or a confirmed `MA` breakdown (2 consecutive closes below `stop_loss_ma_window`, default `MA10`; Walk-Forward adaptively tunes across `[15, 20]` since Round 33; `MA10` was dropped from the search grid; note that live backtest/paper runs use the fixed value in `config/app_config.json`, and the Walk-Forward study shows fixed `MA15` is far better than fixed `MA10` — see `RESEARCH_LOG.md` F1 — so consider setting `"stop_loss_ma_window": 15`), plus a post-entry **trailing profit stop** (activates at `>= +8%` gain over cost, exits on `<= -5%` pullback from peak); bypasses the minimum holding period but still respects T+1.
- Minimum holding period: 5 trading days (offensive; fixed in the Walk-Forward grid since Round 52), 10 (defensive, e.g. dividend low-vol ETF).
- Signal conviction & overbought filter: new entries require conservative Sharpe momentum `Score >= 1.50` (with `eff_std = max(std_10, std_20, 0.010)`) and `BIAS_20 <= 7%`.
- Bear regime (CSI 300 below MA60): total exposure capped at `bear_market_max_exposure` (default 50%; the Walk-Forward grid fixes it at 50% since Round 53), only defensive symbols allowed. High-volatility targeting scales exposure down to a `min_vol_exposure_scale` floor of **60%** (raised from 25% in Round 51 to avoid over-throttling bull V-rebounds).
- Rebalance hysteresis: No-Trade Zone blocks swaps whose annualized Sharpe improvement does not exceed `switch_cost_multiplier` times round-trip transaction friction (Walk-Forward and the system default fix this at `3.0` since Round 56).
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
python walk_forward.py                 # 20-fold 12M/3M rolling Out-of-Sample Walk-Forward benchmark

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

### 5. Build and run the Windows executable (recommended for daily use)

```bat
build_exe.bat
```

The build outputs `dist\AI_AutoInvest.exe`. Before building, the script stops any running `AI_AutoInvest.exe`
(a running copy locks the file and causes `PermissionError`). After building, it copies `config\app_config.json`
and `data\quant_system.db` into `dist\` **only when those files are missing**, so existing data in `dist\` is never overwritten.

The exe reads and writes its runtime data **next to itself** (`dist\config\`, `dist\data\`, `dist\logs\`, `dist\reports\`).
If you ever need to copy the files manually:

```powershell
New-Item -ItemType Directory -Force dist\config, dist\data | Out-Null
Copy-Item config\app_config.json dist\config\ -Force
Copy-Item data\quant_system.db dist\data\ -Force
```

Then run everything from the exe (double-click for the interactive menu, or use subcommands):

```powershell
dist\AI_AutoInvest.exe                          # interactive menu (0-6)
dist\AI_AutoInvest.exe config --show            # view masked config
dist\AI_AutoInvest.exe fetch                    # incremental A-share daily bars
dist\AI_AutoInvest.exe backtest                 # 2021-2026 backtest vs CSI 300
dist\AI_AutoInvest.exe paper --action run       # after-close paper trading
dist\AI_AutoInvest.exe paper --action status    # account / positions / brief
dist\AI_AutoInvest.exe walkforward              # 20-fold OOS Walk-Forward (~3-4 min)
```

Override the runtime location with `AI_INVEST_HOME` (for example, to share one data directory between
the source tree and the exe), and the desktop-pet sync file with `AI_INVEST_PET_BRIEF_PATH`.

Note: `dist\` is git-ignored and holds your API key and local database, so never commit it.

## Repository Hygiene

The following are intentionally excluded by `.gitignore`: real secrets (`.env`, `app_config.json`),
local databases and market caches, logs, generated `reports/`, the desktop-pet runtime file `latest_pet_brief.json`, and
PyInstaller output (`build/`, `dist/`, `*.spec`, `*.exe`).
