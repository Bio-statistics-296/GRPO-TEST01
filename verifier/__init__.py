"""
保险理赔可验证推理 — 通用验证器。

零 case-specific 逻辑。所有验证规则通用于所有题目。
"""

from .rules import compute_reward

__all__ = ["compute_reward"]
