"""量化因子模組（Round 22：保守雙窗口波動率調整夏普動量，嚴格防未來函數）。"""

from __future__ import annotations

import numpy as np


def compute_conservative_sharpe_momentum(closes: np.ndarray) -> tuple[float, float, float]:
    """計算 20 日累計報酬與雙窗口保守日波動率 `max(std_10, std_20)` 調整夏普動量。

    返回 `(mom20, eff_daily_std, sharpe_momentum)`：
    - 近 10 日波動率突增時立即放大風險分母，抑制短期劇烈震盪或衝高回落風險；
    - 平穩趨勢中 `std_10 <= std_20` 則退化為標準 20 日夏普動量。
    """
    mom20 = float(closes[-1] / closes[-21] - 1.0)
    rets_20 = np.diff(closes[-21:]) / closes[-21:-1]
    daily_std_20 = max(float(np.std(rets_20, ddof=1)), 1e-4)
    rets_10 = np.diff(closes[-11:]) / closes[-11:-1]
    daily_std_10 = max(float(np.std(rets_10, ddof=1)), 1e-4)
    eff_std = max(daily_std_10, daily_std_20)
    return mom20, eff_std, (mom20 / eff_std)
