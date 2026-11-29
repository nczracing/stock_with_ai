"""核心数据模型定义。

定义全系统共享的数据结构（标的、日线行情、新闻样本、Agnes 分析结果、
策略信号、风控审核订单、回测与模拟盘状态），确保五层架构之间以强类型解耦通信。
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


AssetType = Literal["etf", "stock", "index"]
OrderSide = Literal["BUY", "SELL"]
AnalysisMode = Literal["agnes_api", "degraded_quant_only"]


class Instrument(BaseModel):
    """可交易标的元信息。"""

    symbol: str = Field(..., description="6位证券代码，如 510300 / 600519")
    name: str = Field(..., description="证券简称")
    asset_type: Literal["etf", "stock"] = Field(..., description="资产类别：etf 或 stock")
    sector: str = Field(..., description="所属板块/行业标签")
    tier: Literal["offensive", "defensive"] = Field(
        default="offensive",
        description="标的池分层：offensive(进攻型) 或 defensive(防御型)",
    )
    limit_pct: float = Field(default=0.10, ge=0.05, le=0.30, description="日涨跌幅限制比例")
    enabled: bool = Field(default=True, description="是否纳入当前交易标的池")


class DailyBar(BaseModel):
    """单日日线行情（统一前复权口径）。"""

    symbol: str
    trade_date: str  # YYYY-MM-DD
    open: float
    high: float
    low: float
    close: float
    volume: float
    amount: float  # 成交额（元）
    pct_chg: float = 0.0
    is_synthetic: bool = False  # 标记是否为离线演示合成行情


class NewsItem(BaseModel):
    """结构化新闻/公告/舆情样本。"""

    news_id: str
    symbol: str
    title: str
    content: str
    source: str
    published_at: str  # YYYY-MM-DD 或 ISO 时间
    category: Literal["announcement", "news", "research", "social", "synthetic_test"] = "news"


class AgnesAnalysisResult(BaseModel):
    """Agnes AI 窄任务风控与情绪分析强约束输出 Schema。"""

    symbol: str
    risk_score: int = Field(default=0, ge=0, le=10, description="重大负面风险评分 0-10（>=7 触发一票否决）")
    event_type: str = Field(default="无重大风险", description="识别到的负面风险事件类型")
    sentiment_score: float = Field(default=0.0, ge=-1.0, le=1.0, description="情绪微调分 [-1, 1]")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="置信度 [0, 1]")
    veto: bool = Field(default=False, description="是否触发重大负面一票否决")
    veto_reasons: list[str] = Field(default_factory=list, description="命中的重大负面风险清单")
    narrative_conflict: bool = Field(default=False, description="是否存在多空表态冲突（需观望）")
    noise_filtered: bool = Field(default=False, description="是否过滤了社交媒体反讽/玩笑杂音")
    prompt_injection_detected: bool = Field(default=False, description="是否检测到外部文本提示注入企图")
    summary: str = Field(default="", max_length=200, description="客观摘要")
    mode: AnalysisMode = Field(default="degraded_quant_only", description="执行模式")
    analyzed_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    warning: Optional[str] = Field(default=None, description="降级或异常告警信息")

    @field_validator("risk_score", mode="before")
    @classmethod
    def _clamp_risk_score(cls, v: object) -> int:
        try:
            score = int(round(float(v)))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            score = 0
        return max(0, min(10, score))

    @field_validator("sentiment_score")
    @classmethod
    def _clamp_sentiment(cls, v: float) -> float:
        return max(-1.0, min(1.0, float(v)))

    @field_validator("confidence")
    @classmethod
    def _clamp_confidence(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))


class TargetAllocation(BaseModel):
    """策略层输出的目标仓位与建议调仓意图。"""

    symbol: str
    name: str
    asset_type: Literal["etf", "stock"]
    sector: str
    quant_score: float
    base_weight: float
    ai_adjustment_factor: float
    final_target_weight: float
    ref_price: float  # T日收盘参考价（仅用于估算股数，实际成交以T+1日开盘价撮合）
    bias_20: float = 0.0
    filter_reason: str = ""
    vetoed: bool = False
    narrative_conflict: bool = False
    holding_days: int = 0
    reason: str = ""


class ProposedOrder(BaseModel):
    """待风控审核及撮合的交易指令。"""

    symbol: str
    name: str
    asset_type: Literal["etf", "stock"]
    sector: str
    side: OrderSide
    shares: int = Field(..., ge=0)
    limit_pct: float = 0.10
    ref_price: float = 0.0
    target_weight: float = 0.0
    reason: str = ""
    forced_by_risk: bool = False  # 是否为风控网关强制触发（如 -8% 硬止损）


class RiskCheckReport(BaseModel):
    """风控网关审批结果。"""

    approved_orders: list[ProposedOrder] = Field(default_factory=list)
    rejected_reasons: list[str] = Field(default_factory=list)
    triggered_stop_losses: list[str] = Field(default_factory=list)
    kill_switch_triggered: bool = False
    kill_switch_active: bool = False
    current_drawdown: float = 0.0
    vol_scale: float = 1.0
    max_risk_exposure: float = 1.0
    benchmark_volatility: Optional[float] = None


class TradeExecution(BaseModel):
    """实际成交记录。"""

    symbol: str
    name: str
    side: OrderSide
    signal_date: str
    exec_date: str
    shares: int
    exec_price: float
    gross_amount: float
    commission: float
    stamp_duty: float
    transfer_fee: float
    total_fee: float
    net_cash_flow: float  # 买入为负，卖出为正
    status: Literal["FILLED", "REJECTED"]
    reason: str = ""
