"""Conversion-aware execution routing and the direct-vs-convert cost model.

The router connects two decisions that are usually kept apart:

1. *Data conversion* — the incoming chunk byte format may differ from an
   executor's declared input format, so a converter edge must run first and its
   cost is priced.
2. *Execution routing* — among same-semantics executors of one stage, pick the
   minimum total modeled cost (conversion + execution + queue wait + memory
   pressure), optionally honoring a governor pin that releases when a stage is
   observed to be too slow.

The headline comparison is always available:

* **direct pass-through** — the executor whose input format already equals the
  incoming format (zero conversion);
* **convert-then-route** — pay the explicit format conversion and route to the
  alternative same-semantics executor.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from .formats import ConversionService, FormatId
from .model import StageWork
from .executors import Executor


# Abstract cost units; the exact coefficients encode relative CPU work.
QUEUE_WAIT_UNITS_PER_DEPTH = 220.0
MEMORY_PRESSURE_THRESHOLD = 0.75
MEMORY_PRESSURE_UNITS = 1500.0
LOAD_FACTOR_CLAMP = (0.4, 24.0)


class MetricsRegistry:
    """EWMA wall-time metrics and calibrated baselines per executor."""

    def __init__(self, alpha: float = 0.35):
        self.alpha = alpha
        self._lock = threading.Lock()
        self.ewma_ns: dict[str, float] = {}
        self.count: dict[str, int] = {}
        self.baseline_ns: dict[str, float] = {}
        self.total_ns: dict[str, int] = {}

    def set_baseline(self, name: str, ns: float) -> None:
        with self._lock:
            self.baseline_ns[name] = max(1.0, ns)
            if name not in self.ewma_ns:
                self.ewma_ns[name] = self.baseline_ns[name]

    def observe(self, name: str, ns: int) -> None:
        with self._lock:
            self.count[name] = self.count.get(name, 0) + 1
            self.total_ns[name] = self.total_ns.get(name, 0) + ns
            if name not in self.ewma_ns:
                self.ewma_ns[name] = float(ns)
            else:
                a = self.alpha
                self.ewma_ns[name] = a * ns + (1 - a) * self.ewma_ns[name]

    def factor(self, name: str) -> float:
        with self._lock:
            base = self.baseline_ns.get(name)
            ew = self.ewma_ns.get(name)
        if not base or not ew:
            return 1.0
        lo, hi = LOAD_FACTOR_CLAMP
        return min(hi, max(lo, ew / base))

    def snapshot(self) -> dict[str, dict]:
        with self._lock:
            return {
                name: {
                    "count": self.count.get(name, 0),
                    "ewma_ms": self.ewma_ns.get(name, 0.0) / 1e6,
                    "baseline_ms": self.baseline_ns.get(name, 0.0) / 1e6,
                    "factor": self.factor(name),
                    "total_ms": self.total_ns.get(name, 0) / 1e6,
                }
                for name in self.count
            }


@dataclass
class Signals:
    queue_depth: int = 0
    concurrency_active: int = 0
    concurrency_max: int = 1
    memory_used: int = 0
    memory_limit: int = 1

    def wait_units(self) -> float:
        return QUEUE_WAIT_UNITS_PER_DEPTH * max(0, self.queue_depth)

    def memory_units(self) -> float:
        if self.memory_limit <= 0:
            return 0.0
        pressure = self.memory_used / self.memory_limit
        if pressure <= MEMORY_PRESSURE_THRESHOLD:
            return 0.0
        return MEMORY_PRESSURE_UNITS * (pressure - MEMORY_PRESSURE_THRESHOLD) / (
            1.0 - MEMORY_PRESSURE_THRESHOLD
        )


@dataclass
class OptionCost:
    stage: str
    executor_name: str
    family: str
    incoming_format: FormatId
    executor_in_format: FormatId
    entry_conv_units: float
    exec_units_base: float
    load_factor: float
    exec_units: float
    wait_units: float
    memory_units: float
    total_units: float
    needs_conversion: bool

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "executor": self.executor_name,
            "family": self.family,
            "incoming_format": self.incoming_format.value,
            "executor_in_format": self.executor_in_format.value,
            "needs_conversion": self.needs_conversion,
            "entry_conv_units": round(self.entry_conv_units, 1),
            "exec_units_base": round(self.exec_units_base, 1),
            "load_factor": round(self.load_factor, 3),
            "exec_units": round(self.exec_units, 1),
            "wait_units": round(self.wait_units, 1),
            "memory_units": round(self.memory_units, 1),
            "total_units": round(self.total_units, 1),
        }


@dataclass
class RoutePlan:
    stage: str
    chunk_index: int
    chosen: OptionCost
    options: list[OptionCost]
    pin_family: str | None
    reason: str

    @property
    def direct_option(self) -> OptionCost | None:
        """The zero-conversion option (format already matches)."""
        for opt in self.options:
            if not opt.needs_conversion:
                return opt
        return None

    @property
    def convert_option(self) -> OptionCost | None:
        """The cheapest option that requires a format conversion."""
        conv = [o for o in self.options if o.needs_conversion]
        return min(conv, key=lambda o: o.total_units) if conv else None

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "chunk_index": self.chunk_index,
            "chosen": self.chosen.to_dict(),
            "pin_family": self.pin_family,
            "reason": self.reason,
            "options": [o.to_dict() for o in self.options],
        }


@dataclass
class CostComparison:
    stage: str
    incoming_format: FormatId
    work: StageWork
    direct: OptionCost
    convert: OptionCost | None
    recommended: OptionCost
    saving_units: float
    saving_pct: float

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "incoming_format": self.incoming_format.value,
            "work": {
                "rows": self.work.rows,
                "input_elements": self.work.input_elements,
                "macs": self.work.macs,
            },
            "direct_pass_through": self.direct.to_dict(),
            "convert_then_route": self.convert.to_dict() if self.convert else None,
            "recommended": self.recommended.executor_name,
            "saving_units": round(self.saving_units, 1),
            "saving_pct": round(self.saving_pct, 1),
        }


class ConversionRouter:
    def __init__(
        self,
        conversion: ConversionService | None = None,
        metrics: MetricsRegistry | None = None,
    ):
        self.conversion = conversion or ConversionService()
        self.metrics = metrics or MetricsRegistry()
        self._executors: dict[str, Executor] = {}
        self._lock = threading.Lock()

    def register(self, executor: Executor) -> None:
        with self._lock:
            self._executors[executor.name] = executor

    def replace(self, executor: Executor) -> None:
        self.register(executor)

    def get(self, name: str) -> Executor:
        with self._lock:
            return self._executors[name]

    def executors_for(self, stage: str) -> list[Executor]:
        with self._lock:
            return [e for e in self._executors.values() if e.stage == stage]

    # ------------------------------------------------------------------ #
    def evaluate_options(
        self,
        stage: str,
        incoming_fmt: FormatId,
        work: StageWork,
        signals: Signals | None = None,
        exclude: frozenset[str] | set[str] = frozenset(),
    ) -> list[OptionCost]:
        signals = signals or Signals()
        opts: list[OptionCost] = []
        for ex in self.executors_for(stage):
            if ex.name in exclude:
                continue
            needs_conv = incoming_fmt != ex.in_fmt
            conv_units = (
                self.conversion.estimate_units(incoming_fmt, ex.in_fmt, work.input_elements)
                if needs_conv
                else 0.0
            )
            base_exec = float(ex.estimate_units(work))
            factor = self.metrics.factor(ex.name)
            exec_units = base_exec * factor
            wait_units = signals.wait_units()
            mem_units = signals.memory_units()
            total = conv_units + exec_units + wait_units + mem_units
            opts.append(
                OptionCost(
                    stage=stage,
                    executor_name=ex.name,
                    family=ex.family,
                    incoming_format=incoming_fmt,
                    executor_in_format=ex.in_fmt,
                    entry_conv_units=conv_units,
                    exec_units_base=base_exec,
                    load_factor=factor,
                    exec_units=exec_units,
                    wait_units=wait_units,
                    memory_units=mem_units,
                    total_units=total,
                    needs_conversion=needs_conv,
                )
            )
        opts.sort(key=lambda o: (o.total_units, o.executor_name))
        return opts

    def plan(
        self,
        stage: str,
        chunk_index: int,
        incoming_fmt: FormatId,
        work: StageWork,
        signals: Signals | None = None,
        pin_family: str | None = None,
        exclude: frozenset[str] | set[str] = frozenset(),
    ) -> RoutePlan:
        opts = self.evaluate_options(stage, incoming_fmt, work, signals, exclude)
        if not opts:
            raise RuntimeError(f"no executable option for stage {stage!r}")
        reason = "minimum modeled total cost"
        if pin_family is not None:
            pinned = [o for o in opts if o.family == pin_family]
            if pinned:
                chosen = pinned[0]
                reason = f"governor pin on family {pin_family!r} (SLA/stickiness)"
            else:
                chosen = opts[0]
                reason = f"pin {pin_family!r} unavailable after exclusions; cost fallback"
        else:
            chosen = opts[0]
            if chosen.needs_conversion:
                reason = (
                    f"convert {incoming_fmt.value}->{chosen.executor_in_format.value} "
                    f"then route to {chosen.executor_name}; total {chosen.total_units:.0f} units"
                )
            else:
                reason = f"direct pass-through to {chosen.executor_name} (format matches)"
        return RoutePlan(
            stage=stage,
            chunk_index=chunk_index,
            chosen=chosen,
            options=opts,
            pin_family=pin_family,
            reason=reason,
        )

    def compare_direct_vs_convert(
        self,
        stage: str,
        incoming_fmt: FormatId,
        work: StageWork,
        signals: Signals | None = None,
    ) -> CostComparison:
        """Price the two archetypes for one stage on one chunk shape."""
        opts = self.evaluate_options(stage, incoming_fmt, work, signals)
        direct = next((o for o in opts if not o.needs_conversion), opts[0])
        conv_opts = [o for o in opts if o.needs_conversion]
        convert = min(conv_opts, key=lambda o: o.total_units) if conv_opts else None
        candidates = [direct] + ([convert] if convert else [])
        recommended = min(candidates, key=lambda o: o.total_units)
        baseline = direct.total_units
        saving = baseline - recommended.total_units
        pct = (saving / baseline * 100.0) if baseline > 0 else 0.0
        return CostComparison(
            stage=stage,
            incoming_format=incoming_fmt,
            work=work,
            direct=direct,
            convert=convert,
            recommended=recommended,
            saving_units=saving,
            saving_pct=pct,
        )


@dataclass
class GovernorSwitch:
    stage: str
    chunk_index: int
    released_family: str
    executor: str
    factor: float
    ewma_ms: float
    baseline_ms: float
    streak: int
    threshold: float


class SwitchGovernor:
    """Watches pinned executors and releases the pin when latency degrades.

    A pin is released after ``consecutive`` slow observations whose EWMA factor
    exceeds ``threshold_factor``. The next routing decision then uses the full
    conversion-aware cost model (which may pick the alternative family and
    insert the required byte conversion).
    """

    def __init__(self, threshold_factor: float = 3.0, consecutive: int = 2):
        self.threshold_factor = threshold_factor
        self.consecutive = consecutive
        self.pins: dict[str, str | None] = {}
        self._streak: dict[str, int] = {}
        self.events: list[GovernorSwitch] = []
        self._lock = threading.Lock()

    def set_pin(self, stage: str, family: str | None) -> None:
        with self._lock:
            self.pins[stage] = family
            self._streak[stage] = 0

    def pin_for(self, stage: str) -> str | None:
        with self._lock:
            return self.pins.get(stage)

    def observe(
        self,
        stage: str,
        chunk_index: int,
        family: str,
        executor_name: str,
        metrics: MetricsRegistry,
    ) -> GovernorSwitch | None:
        factor = metrics.factor(executor_name)
        with self._lock:
            pin = self.pins.get(stage)
            if pin == family and factor >= self.threshold_factor:
                self._streak[stage] = self._streak.get(stage, 0) + 1
                streak = self._streak[stage]
                if streak >= self.consecutive:
                    self.pins[stage] = None
                    ev = GovernorSwitch(
                        stage=stage,
                        chunk_index=chunk_index,
                        released_family=family,
                        executor=executor_name,
                        factor=factor,
                        ewma_ms=metrics.ewma_ns.get(executor_name, 0.0) / 1e6,
                        baseline_ms=metrics.baseline_ns.get(executor_name, 0.0) / 1e6,
                        streak=streak,
                        threshold=self.threshold_factor,
                    )
                    self.events.append(ev)
                    return ev
            elif pin == family:
                self._streak[stage] = 0
        return None
