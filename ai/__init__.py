"""
ai — modular AI pipeline for the Meta Ads assistant.

Public surface:
    get_manager()  -> the singleton ModelManager (DI container for AI modules)
    AnalysisResult -> uniform {score, confidence, explanation, source, metadata}
    Source         -> canonical source labels

Business code should depend only on these, never on a concrete backend.
"""

from .base import AnalysisResult, AIModule, BackendUnavailable, Source, is_ai_source
from .model_manager import ModelManager, get_manager

__all__ = [
    "AnalysisResult", "AIModule", "BackendUnavailable", "Source", "is_ai_source",
    "ModelManager", "get_manager",
]
