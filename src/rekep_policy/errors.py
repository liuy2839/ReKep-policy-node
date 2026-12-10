"""策略侧结构化错误。

``PolicyError`` 带稳定错误码 + 人读消息，调用方（CLI / HTTP / 宿主程序）可据此
判断是否需要新 episode，而不是靠解析日志。

``UnreachablePose`` 由仿真环境在 IK 无解时抛出；策略核心不吞掉它。
"""

from __future__ import annotations


class PolicyError(RuntimeError):
    """策略的结构化失败（不可恢复到本 episode 内），带稳定错误码。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class UnreachablePose(RuntimeError):
    """A commanded end-effector pose has no IK solution for this robot."""


__all__ = ["PolicyError", "UnreachablePose"]
