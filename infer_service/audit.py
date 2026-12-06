"""Post-cancellation reference auditor.

After a request is cancelled and the pipeline has quiesced, the auditor proves
that no shared queue, stage worker slot, delivery buffer, weak registry or GC
object still references the request's chunks/payloads. It also verifies queue
byte accounting invariants.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Any

from .model import Chunk


@dataclass
class AuditReport:
    request_id: str
    leftovers: list[dict[str, Any]] = field(default_factory=list)
    queue_stats: dict[str, dict] = field(default_factory=dict)
    stage_snapshots: dict[str, dict] = field(default_factory=dict)
    sink_audit: dict = field(default_factory=dict)
    registry_alive: int = 0
    gc_chunk_count: int = 0
    accounting_ok: bool = True
    gc_runs: int = 0

    @property
    def ok(self) -> bool:
        return not self.leftovers and self.accounting_ok

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "ok": self.ok,
            "leftover_count": len(self.leftovers),
            "leftovers": self.leftovers,
            "queue_stats": self.queue_stats,
            "stage_snapshots": self.stage_snapshots,
            "sink": self.sink_audit,
            "registry_alive_chunks": self.registry_alive,
            "gc_chunk_count": self.gc_chunk_count,
            "accounting_ok": self.accounting_ok,
            "gc_runs": self.gc_runs,
        }

    def format_text(self) -> str:
        lines = [
            f"  audit request={self.request_id} -> {'PASS (no leftover references)' if self.ok else 'FAIL'}",
            f"    leftovers={len(self.leftovers)}  gc_chunks={self.gc_chunk_count}  "
            f"registry_alive={self.registry_alive}  accounting_ok={self.accounting_ok}",
        ]
        for item in self.leftovers:
            lines.append(f"    LEFTOVER {item}")
        for name, stats in self.queue_stats.items():
            lines.append(
                f"    queue {name}: items={stats['items']} bytes={stats['bytes']} "
                f"removed_items={stats['removed_items']} accounting={stats['accounting_consistent']}"
            )
        for name, snap in self.stage_snapshots.items():
            lines.append(
                f"    stage {name}: inflight={snap['inflight']} "
                f"concurrency_peak={snap['concurrency_peak']}/{snap['concurrency_max']} "
                f"mem_peak={snap['mem_peak_used']}/{snap['mem_limit']}"
            )
        return "\n".join(lines)


class ReferenceAuditor:
    def __init__(self, service: Any):
        self.service = service

    def audit(self, request_id: str, gc_rounds: int = 2) -> AuditReport:
        report = AuditReport(request_id=request_id)

        # 1) Force collections so unreachable chunks are actually reclaimed.
        for _ in range(gc_rounds):
            report.gc_runs += gc.collect()

        # 2) Structural scan of every shared queue (including the client outbox).
        for q in self.service.all_queues:
            report.queue_stats[q.name] = q.stats()
            if not q.accounting_consistent():
                report.accounting_ok = False
            for item in q.snapshot():
                if getattr(item, "request_id", None) == request_id:
                    report.leftovers.append(
                        {
                            "where": f"queue:{q.name}",
                            "kind": type(item).__name__,
                            "chunk_index": getattr(item, "chunk_index", None),
                            "seq": getattr(item, "seq", None),
                            "bytes": q._item_bytes(item),
                        }
                    )

        # 3) Stage worker in-flight sets.
        for stage_id, stage in self.service.stages.items():
            inflight = stage.snapshot_inflight(request_id)
            conc = stage.concurrency_gate.snapshot()
            mem = stage.memory_budget.snapshot()
            report.stage_snapshots[stage_id] = {
                "inflight": len(inflight),
                "concurrency_peak": conc["peak"],
                "concurrency_max": conc["max"],
                "mem_peak_used": mem["peak_used_bytes"],
                "mem_limit": mem["limit_bytes"],
            }
            for ch in inflight:
                report.leftovers.append(
                    {
                        "where": f"inflight:{stage_id}",
                        "kind": "Chunk",
                        "chunk_index": ch.chunk_index,
                        "format": ch.format.value,
                        "bytes": ch.size_bytes,
                    }
                )

        # Delivery pump's current chunk.
        di = getattr(self.service, "delivery_inflight", None)
        if di is not None and getattr(di, "request_id", None) == request_id:
            report.leftovers.append(
                {"where": "delivery-pump", "kind": type(di).__name__,
                 "chunk_index": getattr(di, "chunk_index", None)}
            )

        # 4) Sink reorder buffer.
        report.sink_audit = self.service.sink.audit(request_id)
        if report.sink_audit["pending"]:
            report.leftovers.append(
                {"where": "sink:pending", "kind": "DeliveryItem",
                 "count": report.sink_audit["pending"]}
            )

        # 5) Weak registry: any Chunk still reachable through a weakref target.
        alive = self.service.registry.live_for_request(request_id)
        report.registry_alive = len(alive)
        for ch in alive:
            report.leftovers.append(
                {"where": "registry-weakref", "kind": "Chunk",
                 "chunk_index": ch.chunk_index, "format": ch.format.value}
            )
        self.service.registry.prune()

        # 6) Whole-heap scan for Chunk instances of this request (catches frame
        #    locals, tracebacks, caches or any accidental strong reference).
        gc_chunks = [o for o in gc.get_objects() if isinstance(o, Chunk) and o.request_id == request_id]
        report.gc_chunk_count = len(gc_chunks)
        for ch in gc_chunks:
            refs = gc.get_referrers(ch)
            referrers = sorted({type(r).__name__ for r in refs})[:8]
            report.leftovers.append(
                {
                    "where": "gc-heap",
                    "kind": "Chunk",
                    "chunk_index": ch.chunk_index,
                    "format": ch.format.value,
                    "referrer_types": referrers,
                }
            )

        return report
