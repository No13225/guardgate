"""GuardGate：企業 LLM 客服的多層防護閘道。"""
from .pipeline import CONFIGS, GuardGate, Result

__all__ = ["GuardGate", "Result", "CONFIGS"]
