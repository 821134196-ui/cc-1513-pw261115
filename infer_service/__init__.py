"""Three-stage CPU inference service (preprocess -> model -> postprocess).

Pure-stdlib implementation with explicit byte-format contracts, conversion-aware
routing, pointwise exactly-once delivery, cooperative cancellation and queue
reference auditing.
"""

from .errors import (
    StageCancelled,
    ConversionError,
    ExecutorError,
    DuplicateDelivery,
    QueueClosed,
)
from .formats import FormatId, ConversionService, ConversionResult
from .service import InferenceService, ServiceConfig, StageConfig
from .scenarios import run_all_scenarios, ScenarioReport

__all__ = [
    "StageCancelled",
    "ConversionError",
    "ExecutorError",
    "DuplicateDelivery",
    "QueueClosed",
    "FormatId",
    "ConversionService",
    "ConversionResult",
    "InferenceService",
    "ServiceConfig",
    "StageConfig",
    "run_all_scenarios",
    "ScenarioReport",
]

__version__ = "1.0.0"
