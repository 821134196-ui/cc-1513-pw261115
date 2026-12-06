"""Exception types for the inference service."""


class InferServiceError(Exception):
    """Base class for all service errors."""


class StageCancelled(InferServiceError):
    """Raised at cooperative checkpoint when a request token is cancelled."""

    def __init__(self, request_id: str, stage: str | None = None, reason: str = ""):
        self.request_id = request_id
        self.stage = stage
        self.reason = reason
        super().__init__(
            f"request {request_id!r} cancelled"
            + (f" at stage {stage!r}" if stage else "")
            + (f": {reason}" if reason else "")
        )


class ConversionError(InferServiceError):
    """No byte-format converter exists or a payload fails validation."""


class ExecutorError(InferServiceError):
    """An executor failed while running a chunk."""

    def __init__(self, executor: str, message: str):
        self.executor = executor
        super().__init__(f"executor {executor!r} failed: {message}")


class DuplicateDelivery(InferServiceError):
    """A delivery item was already emitted (pointwise dedup rejected a replay)."""

    def __init__(self, request_id: str, seq: int, key: tuple):
        self.request_id = request_id
        self.seq = seq
        self.key = key
        super().__init__(f"duplicate delivery for {request_id!r} seq={seq} key={key}")


class QueueClosed(InferServiceError):
    """A queue was closed while a producer/consumer waited."""
