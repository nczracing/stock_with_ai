"""应用内配置管理与 Agnes AI 连通性测试模块。

严格禁止要求用户手工修改内部配置文件或源码：
- 所有 API 地址、密钥、模型名、初始模拟资金、风控参数均可通过交互式 CLI
  或子命令 `python main.py config` 完成配置并自动持久化到底层 JSON。
- 展示密钥时强制执行脱敏掩码（如 sk-****1234）。
- 提供一键连通性测试；未填写密钥时自动识别并安全进入离线占位/纯量化降级模式。
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx
from pydantic import BaseModel, Field

from core.models import Instrument


def resolve_runtime_root() -> Path:
    """解析外部持久化根目录（兼容源码运行与 PyInstaller .exe 打包运行）。

    优先级：
    1. 环境变量 `AI_INVEST_HOME`；
    2. 源码运行模式：项目源码根目录；
    3. PyInstaller `.exe` 冻结运行模式（`sys.frozen`）：
       - 使用可执行文件同级目录落盘（绝不写入 PyInstaller 临时目录 `_MEIPASS`）。
    """
    env_home = os.environ.get("AI_INVEST_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()

    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent

    return Path(__file__).resolve().parent.parent


def resolve_pet_brief_path(runtime_root: Optional[Path] = None) -> Path:
    """解析桌面宠物状态同步 JSON 文件（latest_pet_brief.json）的外部写入路径。

    优先级：
    1. 环境变量 `AI_INVEST_PET_BRIEF_PATH`；
    2. 环境变量 `AI_INVEST_HOME`（写入 `<AI_INVEST_HOME>/dist/latest_pet_brief.json`）；
    3. PyInstaller `.exe` 冻结运行模式：写入可执行文件同级目录（如 `dist\\latest_pet_brief.json`），
       确保无论调用方工作目录如何均精确落盘到 `dist\\latest_pet_brief.json`；
    4. 源码开发调试模式：写入 `<runtime_root>/dist/latest_pet_brief.json`。
    """
    env_pet_path = os.environ.get("AI_INVEST_PET_BRIEF_PATH", "").strip()
    if env_pet_path:
        return Path(env_pet_path).expanduser().resolve()

    env_home = os.environ.get("AI_INVEST_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve() / "dist" / "latest_pet_brief.json"

    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "latest_pet_brief.json"

    root = runtime_root if runtime_root is not None else resolve_runtime_root()
    return root / "dist" / "latest_pet_brief.json"


PROJECT_ROOT = resolve_runtime_root()

# 环境变量 / .env 键名 -> AppConfig 字段名（仅用于“本地 JSON 缺失该值时”的安全回退）
ENV_FIELD_MAP: dict[str, str] = {
    "AGNES_API_KEY": "agnes_api_key",
    "AGNES_API_BASE_URL": "agnes_api_base_url",
    "AGNES_MODEL": "agnes_model",
}
DEFAULT_AGNES_MODEL = "agnes-chat"
API_KEY_PLACEHOLDER = "YOUR_API_KEY_HERE"  # app_config.example.json / .env.example 中的占位符，视为未配置


def load_dotenv_file(env_path: Path) -> dict[str, str]:
    """解析简易 `.env` 文件（KEY=VALUE，支持 # 注释与引号），不引入额外依赖。

    仅返回解析结果，不修改 `os.environ`；调用方决定优先级，进程级环境变量始终优先于 `.env`。
    """
    result: dict[str, str] = {}
    try:
        if not env_path.is_file():
            return result
        for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key:
                result[key] = value
    except OSError:
        return {}
    return result


def read_env_overrides(root: Optional[Path] = None) -> dict[str, str]:
    """汇总可用的环境凭据：进程环境变量 > `<root>/.env`。仅返回非空值。"""
    dotenv_values = load_dotenv_file((root or PROJECT_ROOT) / ".env")
    merged: dict[str, str] = {}
    for env_key in ENV_FIELD_MAP:
        value = os.environ.get(env_key, "").strip() or dotenv_values.get(env_key, "").strip()
        if value:
            merged[env_key] = value
    return merged


CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
REPORTS_DIR = PROJECT_ROOT / "reports"
PET_BRIEF_PATH = resolve_pet_brief_path(PROJECT_ROOT)
CONFIG_FILE_PATH = CONFIG_DIR / "app_config.json"
LEGACY_CONFIG_FILE_PATH = DATA_DIR / "app_config.json"
DB_FILE_PATH = DATA_DIR / "quant_system.db"
LOG_FILE_PATH = LOGS_DIR / "quant_system.log"

BENCHMARK_SYMBOL = "000300"
BENCHMARK_NAME = "沪深300指数"


def default_universe() -> list[Instrument]:
    """返回内置首批标的池：进攻型/防御型行业宽基 ETF + 沪深300 流动性龙头子集。"""
    return [
        # 宽基与行业 ETF
        Instrument(symbol="510300", name="沪深300ETF", asset_type="etf", sector="宽基-沪深300", tier="defensive", limit_pct=0.10),
        Instrument(symbol="588000", name="科创50ETF", asset_type="etf", sector="科技-科创50", tier="offensive", limit_pct=0.20),
        Instrument(symbol="512890", name="红利低波ETF", asset_type="etf", sector="防御-红利低波", tier="defensive", limit_pct=0.10),
        Instrument(symbol="510500", name="中证500ETF", asset_type="etf", sector="宽基-中证500", tier="offensive", limit_pct=0.10),
        Instrument(symbol="512480", name="半导体ETF", asset_type="etf", sector="科技-半导体", tier="offensive", limit_pct=0.10),
        Instrument(symbol="512010", name="医药ETF", asset_type="etf", sector="医疗-医药", tier="offensive", limit_pct=0.10),
        Instrument(symbol="512880", name="证券ETF", asset_type="etf", sector="金融-证券", tier="offensive", limit_pct=0.10),
        # 沪深300 流动性龙头子集
        Instrument(symbol="600519", name="贵州茅台", asset_type="stock", sector="消费-白酒", tier="offensive", limit_pct=0.10),
        Instrument(symbol="601318", name="中国平安", asset_type="stock", sector="金融-保险", tier="offensive", limit_pct=0.10),
        Instrument(symbol="600036", name="招商银行", asset_type="stock", sector="金融-银行", tier="offensive", limit_pct=0.10),
        Instrument(symbol="300750", name="宁德时代", asset_type="stock", sector="新能源-电池", tier="offensive", limit_pct=0.20),
        Instrument(symbol="601899", name="紫金矿业", asset_type="stock", sector="周期-有色金属", tier="offensive", limit_pct=0.10),
        Instrument(symbol="000333", name="美的集团", asset_type="stock", sector="消费-家电", tier="offensive", limit_pct=0.10),
    ]


class RiskConfig(BaseModel):
    """独立硬编码风控网关默认阈值（可在应用内配置调整）。"""

    max_single_stock_pct: float = Field(default=0.20, gt=0.0, le=0.50, description="单只个股持仓上限")
    max_sector_etf_pct: float = Field(default=0.50, gt=0.0, le=1.00, description="单个行业 ETF 持仓上限")
    min_cash_buffer_pct: float = Field(default=0.0, ge=0.0, le=0.50, description="常态最低现金缓冲比例")
    single_position_stop_loss_pct: float = Field(default=-0.045, ge=-0.30, lt=0.0, description="单笔持仓浮亏硬止损线")
    max_portfolio_drawdown_pct: float = Field(default=-0.12, ge=-0.50, lt=0.0, description="账户最大回撤熔断线")
    kill_switch_cooldown_days: int = Field(
        default=20,
        ge=0,
        le=250,
        description="回测熔断清仓后强制空仓冷静交易日数（0表示永久锁定不自动重启）",
    )
    vol_targeting_enabled: bool = Field(
        default=True,
        description="是否启用基于基准波动率的动态仓位缩放（Volatility Targeting）",
    )
    vol_target_window: int = Field(
        default=20,
        ge=5,
        le=120,
        description="市场基准已实现波动率计算窗口（交易日数）",
    )
    target_benchmark_volatility: float = Field(
        default=0.20,
        gt=0.05,
        le=1.0,
        description="市场基准年化波动率阈值（超过时按比例缩减总风险曝险上限，多余资金留存现金池计息）",
    )
    min_vol_exposure_scale: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description="高波动自动降仓时的最低风险曝险比例下限（0.60 避免高波 V 型反转期过度砍仓）",
    )


class TradingConfig(BaseModel):
    """A 股交易摩擦成本与波段节奏配置。"""

    commission_rate: float = Field(default=0.00025, ge=0.0, description="券商佣金费率（默认万2.5）")
    min_commission: float = Field(default=5.0, ge=0.0, description="单笔最低佣金（元）")
    stamp_duty_rate: float = Field(default=0.0005, ge=0.0, description="卖出单边印花税（股票万5，ETF免）")
    transfer_fee_rate: float = Field(default=0.00001, ge=0.0, description="过户费（股票万0.1双边，ETF免）")
    slippage_bps: float = Field(default=5.0, ge=0.0, description="单边滑点（基点 bps，5bps=0.05%）")
    min_holding_days: int = Field(default=5, ge=1, description="进攻型标的最短持仓交易日（硬止损/破位/熔断/AI否决除外）")
    defensive_min_holding_days: int = Field(default=10, ge=1, description="防御型标的（如红利低波ETF）最短持仓交易日")
    max_holding_days: int = Field(default=15, ge=3, description="波段最长持仓评估交易日")
    rebalance_buffer_pct: float = Field(
        default=0.10,
        ge=0.0,
        le=0.50,
        description="调仓死区阈值（目标仓位与当前仓位偏离超过该比例才调仓）",
    )
    switch_cost_multiplier: float = Field(
        default=3.0,
        ge=0.0,
        le=20.0,
        description="换仓成本缓冲区倍数（目标预期动量优势需超过双边预估摩擦成本的 N 倍才换仓；Round 56 自 2.5 上调至 3.0，对齐 10bp 真实摩擦下的稳健性）",
    )
    switch_eval_horizon_days: int = Field(
        default=5,
        ge=1,
        le=20,
        description="换仓预期收益优势评估窗口交易日数（默认与进攻型最短持有期一致）",
    )
    bear_market_max_exposure: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="沪深300低于MA60偏弱/熊市环境下的总仓位上限",
    )
    defensive_symbols: list[str] = Field(
        default_factory=lambda: ["512890"],
        description="熊市防御标的列表（默认红利低波ETF 512890）",
    )
    cash_yield_annual_rate: float = Field(
        default=0.016,
        ge=0.0,
        le=0.10,
        description="闲置现金模拟货币基金ETF年化收益率（默认1.6%）",
    )
    max_bias_20_pct: float = Field(
        default=0.07,
        gt=0.0,
        le=0.50,
        description="20日均线正乖离率上限过滤（默认7%，超过判定短期超买禁止追高）",
    )
    stop_loss_ma_window: int = Field(
        default=10,
        ge=3,
        le=60,
        description="技术破位止损均线周期（默认10日均线）",
    )
    stop_loss_ma_confirm_days: int = Field(
        default=2,
        ge=1,
        le=5,
        description="有效跌破均线所需连续收盘确认交易日数（默认2日）",
    )
    min_daily_turnover: float = Field(default=50_000_000.0, ge=0.0, description="近20日日均成交额过滤门槛（元）")
    max_positions: int = Field(default=2, ge=1, le=20, description="最大同时持有标的数量")


class AppConfig(BaseModel):
    """系统持久化总配置。"""

    agnes_api_base_url: str = Field(default="", description="Agnes AI API Base URL（OpenAI 兼容格式）")
    agnes_api_key: str = Field(default="", description="Agnes AI API Key")
    agnes_model: str = Field(default="agnes-chat", description="Agnes AI 模型名称")
    agnes_timeout_seconds: float = Field(default=20.0, ge=3.0, le=120.0)
    initial_capital: float = Field(default=100000.0, ge=10000.0, description="初始模拟资金（元）")
    risk: RiskConfig = Field(default_factory=RiskConfig)
    trading: TradingConfig = Field(default_factory=TradingConfig)
    universe: list[Instrument] = Field(default_factory=default_universe)


@dataclass
class ConnectivityResult:
    """Agnes API 连通性测试返回结构。"""

    ok: bool
    mode: str  # "connected" | "offline_degraded" | "error"
    latency_ms: Optional[float]
    message: str


def mask_secret(secret: str) -> str:
    """对密钥执行安全脱敏掩码展示（例如 sk-1234567890abcd -> sk-****abcd）。"""
    cleaned = secret.strip()
    if not cleaned:
        return "(未配置 - 安全降级/离线占位模式)"
    if len(cleaned) <= 4:
        return "****"
    if len(cleaned) <= 8:
        return f"{cleaned[:2]}****{cleaned[-2:]}"
    prefix = cleaned[:3] if cleaned.startswith("sk-") else cleaned[:4]
    return f"{prefix}****{cleaned[-4:]}"


class ConfigManager:
    """应用内配置管理器：负责读取、保存、掩码展示与连通性测速。"""

    def __init__(self, config_path: Path = CONFIG_FILE_PATH) -> None:
        self.config_path = config_path
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        self._config: Optional[AppConfig] = None
        # 记录由环境变量/.env 补全的字段：{字段名: (环境值, 本地 JSON 原值)}，保存时不得把环境密钥写回 JSON
        self._env_filled: dict[str, tuple[str, str]] = {}

    def _apply_env_fallback(self, cfg: AppConfig) -> None:
        """优先级：本地 app_config.json 的非空值 > 环境变量 / .env > 内置默认值。

        仅对默认配置路径生效（测试或自定义路径的隔离配置不受外部环境影响）。
        """
        self._env_filled = {}
        if self.config_path != CONFIG_FILE_PATH:
            return
        overrides = read_env_overrides()
        for env_key, field_name in ENV_FIELD_MAP.items():
            env_value = overrides.get(env_key)
            if not env_value:
                continue
            file_value = str(getattr(cfg, field_name) or "")
            is_unset = (
                not file_value.strip()
                or file_value.strip() == API_KEY_PLACEHOLDER
                or (field_name == "agnes_model" and file_value == DEFAULT_AGNES_MODEL)
            )
            if is_unset:
                setattr(cfg, field_name, env_value)
                self._env_filled[field_name] = (env_value, file_value)

    def credential_source(self) -> str:
        """返回当前 Agnes 密钥来源，供脱敏展示（绝不返回密钥本身）。"""
        if "agnes_api_key" in self._env_filled:
            return "环境变量 / .env"
        if self._has_real_key(self.get()):
            return "本地 config/app_config.json"
        return "未配置"

    def missing_credentials_message(self) -> Optional[str]:
        """若 Agnes 凭据缺失，返回清晰的启动提示；已配置则返回 None。"""
        cfg = self.get()
        missing = []
        if not self._has_real_key(cfg):
            missing.append("AGNES_API_KEY")
        if not cfg.agnes_api_base_url.strip():
            missing.append("AGNES_API_BASE_URL")
        if not missing:
            return None
        return (
            f"[启动提示] 缺少 Agnes AI 凭据：{', '.join(missing)}。\n"
            "  系统将以「安全降级/离线占位模式」运行（仅纯量化规则，AI 排雷不可用）。\n"
            "  配置方式（任选其一）：\n"
            f"    1) 复制 app_config.example.json 为 {CONFIG_FILE_PATH}，并填写真实密钥；\n"
            f"    2) 复制 .env.example 为 {PROJECT_ROOT / '.env'}，填写 AGNES_API_KEY / AGNES_API_BASE_URL；\n"
            "    3) 运行 `python main.py config` 通过交互式向导配置。\n"
            "  优先级：本地 app_config.json 非空值 > 环境变量 / .env。"
        )

    def load(self) -> AppConfig:
        """从本地 JSON 加载配置；若存在旧版路径配置则自动迁移，不存在时初始化落盘。"""
        if not self.config_path.exists() and self.config_path == CONFIG_FILE_PATH and LEGACY_CONFIG_FILE_PATH.exists():
            try:
                self.config_path.write_text(LEGACY_CONFIG_FILE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
            except Exception:
                pass
        if self.config_path.exists():
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                self._config = AppConfig.model_validate(raw)
                self._apply_env_fallback(self._config)
                return self._config
            except Exception:
                # 配置文件损坏时安全回退默认配置，避免系统崩溃
                self._config = AppConfig()
                self._apply_env_fallback(self._config)
                return self._config
        self._config = AppConfig()
        self.save(self._config)
        self._apply_env_fallback(self._config)
        return self._config

    def save(self, config: AppConfig) -> None:
        """将配置持久化到本地 JSON 文件（由环境变量/.env 补全且未被用户修改的值不会写入磁盘）。"""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = config.model_dump(mode="json")
        for field_name, (env_value, file_value) in self._env_filled.items():
            if payload.get(field_name) == env_value:
                payload[field_name] = file_value
        self.config_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self._config = config

    def get(self) -> AppConfig:
        if self._config is None:
            return self.load()
        return self._config

    def is_agnes_configured(self) -> bool:
        cfg = self.get()
        return bool(self._has_real_key(cfg) and cfg.agnes_api_base_url.strip())

    @staticmethod
    def _has_real_key(cfg: AppConfig) -> bool:
        key = cfg.agnes_api_key.strip()
        return bool(key) and key != API_KEY_PLACEHOLDER

    def summary_dict(self) -> dict[str, str]:
        """返回用于终端展示的配置摘要（含脱敏掩码密钥）。"""
        cfg = self.get()
        mode_desc = (
            "Agnes AI 在线增强模式"
            if self.is_agnes_configured()
            else "安全降级/离线占位模式（纯量化量价规则）"
        )
        return {
            "运行模式": mode_desc,
            "持久化根目录": str(PROJECT_ROOT),
            "配置文件路径": str(self.config_path),
            "SQLite 数据库": str(DB_FILE_PATH),
            "日志文件路径": str(LOG_FILE_PATH),
            "AGNES_API_BASE_URL": cfg.agnes_api_base_url or "(未配置)",
            "AGNES_API_KEY": mask_secret(cfg.agnes_api_key),
            "密钥来源": self.credential_source(),
            "AGNES_MODEL": cfg.agnes_model,
            "初始模拟资金": f"¥{cfg.initial_capital:,.2f}",
            "单只个股持仓上限": f"{cfg.risk.max_single_stock_pct * 100:.1f}%",
            "单个行业ETF上限": f"{cfg.risk.max_sector_etf_pct * 100:.1f}%",
            "最低现金缓冲": f"{cfg.risk.min_cash_buffer_pct * 100:.1f}%",
            "单笔硬止损线": f"{cfg.risk.single_position_stop_loss_pct * 100:.1f}%",
            "账户最大回撤熔断线": f"{cfg.risk.max_portfolio_drawdown_pct * 100:.1f}%",
            "回测熔断冷静期": (
                f"{cfg.risk.kill_switch_cooldown_days} 个交易日（且需000300站上MA20/MA60）"
                if cfg.risk.kill_switch_cooldown_days > 0
                else "永久锁定（不自动重启）"
            ),
            "最短持有期(进攻/防御) / 调仓死区": (
                f"{cfg.trading.min_holding_days}日 / {cfg.trading.defensive_min_holding_days}日 / {cfg.trading.rebalance_buffer_pct * 100:.0f}%"
            ),
            "换仓成本缓冲区": (
                f"{cfg.trading.switch_cost_multiplier:.1f}x 双边预估摩擦成本（评估期 {cfg.trading.switch_eval_horizon_days} 日）"
            ),
            "波动率目标仓位": (
                f"{'启用' if cfg.risk.vol_targeting_enabled else '关闭'}（{cfg.risk.vol_target_window}日阈值 {cfg.risk.target_benchmark_volatility * 100:.1f}%，下限 {cfg.risk.min_vol_exposure_scale * 100:.0f}%）"
            ),
            "防御标的锁定期": f"{cfg.trading.defensive_min_holding_days} 个交易日",
            "最大同时持有标的数": f"{cfg.trading.max_positions} 只",
            "正乖离率上限(BIAS20)": f"{cfg.trading.max_bias_20_pct * 100:.1f}%",
            "技术破位止损均线": f"MA{cfg.trading.stop_loss_ma_window}（连续{cfg.trading.stop_loss_ma_confirm_days}日有效跌破）",
            "闲置现金货基年化": f"{cfg.trading.cash_yield_annual_rate * 100:.2f}%",
            "熊市仓位上限(000300<MA60)": f"{cfg.trading.bear_market_max_exposure * 100:.0f}%（防御标的: {','.join(cfg.trading.defensive_symbols) or '空仓'}）",
            "启用的标的数": f"{sum(1 for i in cfg.universe if i.enabled)} 只",
        }

    def test_agnes_connectivity(self) -> ConnectivityResult:
        """发送轻量校验请求测试 Agnes AI API 连通性与响应延迟。"""
        cfg = self.get()
        if not self._has_real_key(cfg) or not cfg.agnes_api_base_url.strip():
            return ConnectivityResult(
                ok=False,
                mode="offline_degraded",
                latency_ms=None,
                message="尚未配置 AGNES_API_KEY 或 AGNES_API_BASE_URL，已进入「安全降级/离线占位模式」，纯量化功能可正常使用。",
            )

        base_url = cfg.agnes_api_base_url.strip().rstrip("/")
        endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {cfg.agnes_api_key.strip()}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": cfg.agnes_model.strip() or "agnes-chat",
            "messages": [{"role": "user", "content": "Reply with OK"}],
            "max_tokens": 5,
            "temperature": 0.0,
        }

        started = time.perf_counter()
        try:
            with httpx.Client(timeout=cfg.agnes_timeout_seconds) as client:
                resp = client.post(endpoint, headers=headers, json=payload)
            elapsed_ms = (time.perf_counter() - started) * 1000.0

            if resp.status_code == 200:
                return ConnectivityResult(
                    ok=True,
                    mode="connected",
                    latency_ms=round(elapsed_ms, 1),
                    message=f"Agnes API 连通成功（HTTP 200，模型 {cfg.agnes_model}，延迟 {elapsed_ms:.1f} ms）。",
                )
            return ConnectivityResult(
                ok=False,
                mode="error",
                latency_ms=round(elapsed_ms, 1),
                message=f"Agnes API 返回异常状态 HTTP {resp.status_code}（延迟 {elapsed_ms:.1f} ms）：{resp.text[:160]}",
            )
        except httpx.TimeoutException:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return ConnectivityResult(
                ok=False,
                mode="error",
                latency_ms=round(elapsed_ms, 1),
                message=f"Agnes API 请求超时（>{cfg.agnes_timeout_seconds:.0f}s），分析引擎将自动降级为纯量化规则。",
            )
        except Exception as exc:
            return ConnectivityResult(
                ok=False,
                mode="error",
                latency_ms=None,
                message=f"Agnes API 连接失败（{type(exc).__name__}: {exc}），分析引擎将自动降级为纯量化规则。",
            )
