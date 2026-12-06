"""Named end-to-end scenarios that exercise every requirement.

Scenarios
---------
1. ``cost_tradeoff``        -- direct pass-through vs convert-then-route cost.
2. ``happy_pointwise``      -- full pipeline, exactly-once ordered delivery,
                              duplicate replay rejection, reference labels.
3. ``switch_when_slow``     -- pinned slow f32 model degrades; governor releases
                              the pin; router inserts conversions and switches
                              remaining chunks to the i8 executor; no resend.
4. ``cancel_at_preprocess`` -- cancellation injected with a gate in preprocess.
5. ``cancel_at_model``      -- cancellation injected with a gate in the model.
6. ``cancel_at_postprocess``-- cancellation injected with a gate in postprocess.
7. ``resource_limits``      -- tight concurrency/memory/queue caps, backpressure.

Every cancellation scenario ends with a :class:`~infer_service.audit.AuditReport`
that must show zero leftover references in shared queues / worker slots / heap.
"""

from __future__ import annotations

import json
import statistics
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .delivery import PublishOutcome
from .executors import (
    ExecContext,
    ModelF32Scalar,
    ModelI8Quant,
    PostprocessF32Scalar,
    PostprocessI8Bulk,
    PreprocessF32Scalar,
    PreprocessI8Bulk,
    build_weights,
    make_raw_rows,
    reference_predictions,
)
from .formats import ConversionService, FormatId, encode_u8
from .model import (
    POSTPROCESS,
    MODEL,
    PREPROCESS,
    StageWork,
)
from .router import ConversionRouter, MetricsRegistry, Signals
from .resources import CancelToken
from .service import InferenceService, ServiceConfig, StageConfig


@dataclass
class ScenarioReport:
    name: str
    title: str
    stopped_at: str | None
    status: str
    ok: bool
    checks: dict[str, Any] = field(default_factory=dict)
    text: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "stopped_at": self.stopped_at,
            "status": self.status,
            "ok": self.ok,
            "checks": self.checks,
            "data": self.data,
            "text": self.text,
        }


def _banner(title: str) -> str:
    bar = "=" * 78
    return f"\n{bar}\n{title}\n{bar}"


def _fmt_cost_table(comp: dict) -> list[str]:
    lines = []
    d = comp["direct_pass_through"]
    c = comp["convert_then_route"]
    lines.append(
        f"  [{comp['stage']:>11}] incoming={comp['incoming_format']:<14} "
        f"chunk rows={comp['work']['rows']} macs={comp['work']['macs']}"
    )
    lines.append(
        f"    A 直接传递 direct      : executor={d['executor']:<26} "
        f"conv={d['entry_conv_units']:>7.0f}u  exec={d['exec_units']:>8.0f}u "
        f"(factor {d['load_factor']:.2f})  wait={d['wait_units']:>6.0f}u  "
        f"TOTAL={d['total_units']:>9.0f}u"
    )
    if c:
        lines.append(
            f"    B 先转换再分流 convert : executor={c['executor']:<26} "
            f"conv={c['entry_conv_units']:>7.0f}u  exec={c['exec_units']:>8.0f}u "
            f"(factor {c['load_factor']:.2f})  wait={c['wait_units']:>6.0f}u  "
            f"TOTAL={c['total_units']:>9.0f}u"
        )
        lines.append(
            f"    => 推荐 {comp['recommended']}；"
            f"节省 {comp['saving_units']:.0f} units ({comp['saving_pct']:.1f}%)"
        )
    return lines


# --------------------------------------------------------------------------- #
# Scenario 1: cost trade-off
# --------------------------------------------------------------------------- #
def scenario_cost_tradeoff() -> ScenarioReport:
    lines = [_banner("场景 1/7  数据转换 × 执行路由：直接传递 vs 先转换再分流的成本")]
    checks: dict[str, Any] = {}
    data: dict[str, Any] = {}

    conv = ConversionService()
    router = ConversionRouter(conv, MetricsRegistry())
    for ex in [
        PreprocessF32Scalar(), PreprocessI8Bulk(),
        ModelF32Scalar(), ModelI8Quant(),
        PostprocessF32Scalar(), PostprocessI8Bulk(),
    ]:
        router.register(ex)

    # Shape used by the service demo chunks (4 rows/chunk, D=8, K=4).
    model_work = StageWork(MODEL, rows=4)
    post_work = StageWork(POSTPROCESS, rows=4)
    comp_model = router.compare_direct_vs_convert(
        MODEL, FormatId.F32_TENSOR, model_work, Signals(queue_depth=0)
    )
    comp_post = router.compare_direct_vs_convert(
        POSTPROCESS, FormatId.F32_LOGITS, post_work, Signals(queue_depth=0)
    )
    lines += _fmt_cost_table(comp_model.to_dict())
    lines += _fmt_cost_table(comp_post.to_dict())
    data["model_comparison"] = comp_model.to_dict()
    data["post_comparison"] = comp_post.to_dict()

    # Crossover sweep for the model stage as chunk size grows.
    sweep = []
    lines.append("  model 阶段随块大小的成本交叉点 (units，越小越优):")
    lines.append("    rows   direct-f32   convert(f32->i8)+i8   winner")
    for rows in [1, 2, 4, 8, 16, 64]:
        cmp_ = router.compare_direct_vs_convert(
            MODEL, FormatId.F32_TENSOR, StageWork(MODEL, rows=rows), Signals()
        )
        d_tot = cmp_.direct.total_units
        c_tot = cmp_.convert.total_units if cmp_.convert else float("nan")
        winner = "direct" if d_tot <= c_tot else "convert-route"
        sweep.append({"rows": rows, "direct": round(d_tot, 1),
                      "convert": round(c_tot, 1), "winner": winner})
        lines.append(
            f"    {rows:>4}   {d_tot:>11.0f}   {c_tot:>21.0f}   {winner}"
        )
    data["crossover_sweep"] = sweep

    # Real wall-clock benchmark on a larger representative tensor (rows=256).
    bench = _benchmark_route_wallclock(rows=256)
    data["wallclock_benchmark"] = bench
    lines.append("  实测 wall-clock 基准 (rows=256, D=8, K=4, 中位数, 5 次):")
    for seg, ms in bench["segments_ms"].items():
        lines.append(f"    {seg:<34} {ms:>9.3f} ms")
    lines.append(
        f"    端到端 direct-f32 家族            {bench['direct_total_ms']:>9.3f} ms"
    )
    lines.append(
        f"    端到端 convert->i8 家族          {bench['convert_total_ms']:>9.3f} ms"
    )
    lines.append(
        f"    量化路线标签一致率: {bench['label_agreement']}/{bench['label_count']}"
    )

    checks["model_convert_cheaper_at_demo_shape"] = (
        comp_model.recommended.executor_name == "model-i8-quant"
        and comp_model.saving_units > 0
    )
    checks["comparisons_have_both_options"] = (
        comp_model.convert is not None and comp_post.convert is not None
    )
    checks["benchmark_ran"] = bench["direct_total_ms"] > 0 and bench["convert_total_ms"] > 0
    ok = all(checks.values())
    lines.append(f"  CHECKS {checks} -> {'PASS' if ok else 'FAIL'}")
    text = "\n".join(lines)
    return ScenarioReport(
        name="cost_tradeoff",
        title="直接传递 vs 先转换再分流（成本模型 + 实测）",
        stopped_at=None,
        status="reported",
        ok=ok,
        checks=checks,
        text=text,
        data=data,
    )


def _benchmark_route_wallclock(rows: int = 256, repeats: int = 5) -> dict[str, Any]:
    d, k = 8, 4
    W = build_weights(d, k)
    raw_frame = encode_u8(make_raw_rows(rows, d, seed=123))
    ctx = ExecContext("bench", -1, CancelToken("bench"))
    pre_f32 = PreprocessF32Scalar()
    pre_i8 = PreprocessI8Bulk()
    m_f32 = ModelF32Scalar(W, d=d, k=k)
    m_i8 = ModelI8Quant(W, d=d, k=k)
    p_f32 = PostprocessF32Scalar(k=k)
    p_i8 = PostprocessI8Bulk(k=k)
    conv_svc = ConversionService()

    f32_tensor = pre_f32.run(raw_frame, ctx)
    i8_tensor = pre_i8.run(raw_frame, ctx)  # noqa: F841 (family payload sanity)

    def median_time(fn, repeats=repeats):
        samples = []
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            out = fn()
            samples.append((time.perf_counter_ns() - t0) / 1e6)
        return statistics.median(samples), out

    # Warmup.
    m_f32.run(f32_tensor, ctx)
    conv_svc.convert(f32_tensor, FormatId.F32_TENSOR, FormatId.I8_Q_TENSOR, rows * d)

    seg: dict[str, float] = {}
    t, _ = median_time(lambda: m_f32.run(f32_tensor, ctx))
    seg["model-f32-scalar (float matmul)"] = t
    t, conv_res = median_time(
        lambda: conv_svc.convert(f32_tensor, FormatId.F32_TENSOR,
                                FormatId.I8_Q_TENSOR, rows * d)
    )
    seg["convert f32_tensor -> i8q_tensor"] = t
    t, i8_logits = median_time(lambda: m_i8.run(conv_res.data, ctx))
    seg["model-i8-quant (int accum matmul)"] = t
    t, _ = median_time(lambda: p_i8.run(i8_logits, ctx))
    seg["postprocess-i8-bulk"] = t
    f32_logits = m_f32.run(f32_tensor, ctx)
    t, _ = median_time(lambda: p_f32.run(f32_logits, ctx))
    seg["postprocess-f32-scalar"] = t

    _, direct_out = median_time(
        lambda: p_f32.run(m_f32.run(f32_tensor, ctx), ctx)
    )
    _, convert_out = median_time(
        lambda: p_i8.run(
            m_i8.run(
                conv_svc.convert(f32_tensor, FormatId.F32_TENSOR,
                                  FormatId.I8_Q_TENSOR, rows * d).data,
                ctx,
            ),
            ctx,
        )
    )
    from .formats import decode_result

    direct_records = decode_result(direct_out)
    convert_records = decode_result(convert_out)
    agree = sum(a[0] == b[0] for a, b in zip(direct_records, convert_records))
    direct_total = seg["model-f32-scalar (float matmul)"] + seg["postprocess-f32-scalar"]
    convert_total = (
        seg["convert f32_tensor -> i8q_tensor"]
        + seg["model-i8-quant (int accum matmul)"]
        + seg["postprocess-i8-bulk"]
    )
    return {
        "rows": rows,
        "segments_ms": {k: round(v, 4) for k, v in seg.items()},
        "direct_total_ms": round(direct_total, 4),
        "convert_total_ms": round(convert_total, 4),
        "label_agreement": agree,
        "label_count": len(direct_records),
    }


# --------------------------------------------------------------------------- #
# Scenario 2: happy path + pointwise exactly-once
# --------------------------------------------------------------------------- #
def _route_table(state) -> list[str]:
    lines = []
    for ci in sorted(state.route_trails):
        hops = state.route_trails[ci]
        parts = []
        for h in hops:
            conv = f" |conv {h.conversion.src}->{h.conversion.dst} {h.conversion.model_units:.0f}u" if h.conversion else ""
            fb = f" |fallback<-{h.fallback_from}" if h.fallback_from else ""
            parts.append(f"{h.stage}:{h.executor}{conv}{fb}")
        lines.append(f"    chunk {ci}: " + "  ->  ".join(parts))
    return lines


def scenario_happy_path() -> ScenarioReport:
    lines = [_banner("场景 2/7  正常三段式流水线：点级有序投递 + 去重 + 语义正确性")]
    checks: dict[str, Any] = {}
    data: dict[str, Any] = {}
    svc = InferenceService(ServiceConfig()).start()
    rid = "happy-pointwise-001"
    try:
        spec = svc.make_spec(rid, rows=24, chunk_rows=4, seed=20261107)
        handle = svc.submit(spec)
        done = handle.wait_done(15)
        state = svc.get_state(rid)
        frames = svc.collect_frames(rid, spec.rows, timeout=10)

        ref = reference_predictions(spec.raw)
        got_labels = [f.label for f in frames]
        ref_labels = [lab for lab, _ in ref]
        label_matches = sum(g == r for g, r in zip(got_labels, ref_labels))
        max_conf_diff = max(
            abs(f.confidence - c) for f, (_, c) in zip(frames, ref)
        ) if frames else 1.0

        # Replay an already-sent frame: must be rejected, never re-sent.
        replay_result = svc.sink.replay(frames[0]) if frames else None
        replay_again = svc.sink.publish(frames[1].to_item()) if len(frames) > 1 else None
        dup_rejected = svc.sink.duplicates_rejected

        audit = svc.audit(rid)

        checks["request_done"] = done
        checks["status_completed"] = state.status.value == "completed"
        checks["frame_count_exact"] = len(frames) == spec.rows
        checks["seq_contiguous_0..N-1"] = [f.seq for f in frames] == list(range(spec.rows))
        checks["all_keys_unique"] = len({f.dedup_key for f in frames}) == spec.rows
        checks["labels_match_f32_oracle"] = label_matches == spec.rows
        checks["max_confidence_abs_diff_lt_0.05"] = max_conf_diff < 0.05
        checks["replay_duplicate_rejected"] = (
            replay_result is not None and replay_result.outcome == PublishOutcome.DUPLICATE
            and replay_again is not None and replay_again.outcome == PublishOutcome.DUPLICATE
            and dup_rejected >= 2
        )
        checks["audit_no_leftover_refs"] = audit.ok

        data["summary"] = svc.request_summary(rid)
        data["label_matches"] = label_matches
        data["max_conf_diff"] = round(max_conf_diff, 5)
        data["duplicate_rejections"] = dup_rejected
        data["audit"] = audit.to_dict()
        data["routes"] = {
            str(ci): [h.to_dict() for h in hops]
            for ci, hops in state.route_trails.items()
        }

        lines.append(f"  request={rid} status={state.status.value} "
                     f"points={len(frames)}/{spec.rows} label_match={label_matches}/{spec.rows} "
                     f"max_conf_diff={max_conf_diff:.4f}")
        lines.append("  投递序列 seq: " + ",".join(str(f.seq) for f in frames))
        lines.append(f"  重放已发送帧 -> outcome={replay_result.outcome.value if replay_result else '-'}；"
                     f"sink 累计拒绝重复={dup_rejected}")
        lines.append("  路由轨迹（转换与路由已连接）:")
        lines += _route_table(state)
        # Family usage histogram.
        usage: dict[str, int] = {}
        conv_count = 0
        for hops in state.route_trails.values():
            for h in hops:
                usage[f"{h.stage}:{h.family}"] = usage.get(f"{h.stage}:{h.family}", 0) + 1
                if h.conversion:
                    conv_count += 1
        lines.append(f"  执行器使用次数: {usage}")
        lines.append(f"  插入格式转换次数: {conv_count}")
        lines.append(audit.format_text())
        ok = all(checks.values())
        lines.append(f"  CHECKS {checks} -> {'PASS' if ok else 'FAIL'}")
        return ScenarioReport(
            name="happy_pointwise", title="正常流水线与点级不重复投递",
            stopped_at=None, status=state.status.value, ok=ok,
            checks=checks, text="\n".join(lines), data=data,
        )
    finally:
        svc.close()


# --------------------------------------------------------------------------- #
# Scenario 3: slow stage -> switch alternative executor with conversion
# --------------------------------------------------------------------------- #
def scenario_switch_under_slowdown() -> ScenarioReport:
    lines = [_banner("场景 3/7  阶段过慢 -> 切换同语义执行器（字节格式转换 + 断点续路由，已发不重发）")]
    checks: dict[str, Any] = {}
    data: dict[str, Any] = {}
    cfg = ServiceConfig(
        pins={PREPROCESS: "f32-legacy", MODEL: "f32-legacy", POSTPROCESS: "f32-legacy"},
        governor_threshold=3.0,
        governor_consecutive=2,
    )
    svc = InferenceService(cfg).start()
    rid = "switch-slow-model-001"
    try:
        svc.apply_delay("model-f32-scalar", 0.030)  # the pinned model executor degrades
        spec = svc.make_spec(rid, rows=24, chunk_rows=4, seed=77123)
        handle = svc.submit(spec)
        done = handle.wait_done(20)
        state = svc.get_state(rid)
        frames = svc.collect_frames(rid, spec.rows, timeout=12)
        ref = reference_predictions(spec.raw)
        label_matches = sum(f.label == r[0] for f, r in zip(frames, ref))

        model_hops = {
            ci: [h for h in hops if h.stage == MODEL]
            for ci, hops in state.route_trails.items()
        }
        model_routes = []
        for ci in sorted(model_hops):
            for h in model_hops[ci]:
                model_routes.append({
                    "chunk": ci, "executor": h.executor, "family": h.family,
                    "conversion": h.conversion.to_dict() if h.conversion else None,
                    "exec_ms": round(h.exec_ms, 3), "reason": h.route_reason,
                })
        switched_chunks = [r["chunk"] for r in model_routes
                           if r["executor"] == "model-i8-quant"]
        slow_chunks = [r["chunk"] for r in model_routes
                       if r["executor"] == "model-f32-scalar"]
        boundary_conversions = [r for r in model_routes if r["conversion"]]

        replay = svc.sink.replay(frames[-1]) if frames else None
        audit = svc.audit(rid)

        checks["request_done"] = done
        checks["status_completed"] = state.status.value == "completed"
        checks["exact_24_points_once"] = (
            len(frames) == 24 and [f.seq for f in frames] == list(range(24))
        )
        checks["governor_switch_emitted"] = len(state.switch_events) >= 1
        checks["some_chunks_ran_slow_f32_first"] = len(slow_chunks) >= 1
        checks["some_chunks_rerouted_to_i8"] = len(switched_chunks) >= 1
        checks["switch_route_has_format_conversion"] = len(boundary_conversions) >= 1
        checks["labels_still_match_oracle"] = label_matches == spec.rows
        checks["replay_rejected_after_switch"] = (
            replay is not None and replay.outcome == PublishOutcome.DUPLICATE
        )
        checks["audit_clean"] = audit.ok

        data["summary"] = svc.request_summary(rid)
        data["model_routes"] = model_routes
        data["switch_events"] = state.switch_events
        data["label_matches"] = label_matches
        data["duplicate_rejections"] = svc.sink.duplicates_rejected
        data["audit"] = audit.to_dict()

        lines.append(f"  注入: model-f32-scalar 每块 +30ms 延迟；治理阈值 factor>3 且连续 2 次")
        for ev in state.switch_events:
            lines.append(f"  GOVERNOR SWITCH @chunk {ev['chunk_index']}: "
                         f"{ev['released_family']} 被判定过慢 "
                         f"(ewma={ev['ewma_ms']}ms baseline={ev['baseline_ms']}ms "
                         f"factor={ev['factor']}) -> 释放 pin，成本模型重路由")
        lines.append("  model 阶段逐块路由:")
        for r in model_routes:
            conv = (f" 转换 {r['conversion']['src']}->{r['conversion']['dst']} "
                    f"({r['conversion']['model_units']:.0f}u)") if r["conversion"] else " 直接传递"
            lines.append(
                f"    chunk {r['chunk']}: {r['executor']:<26} {r['exec_ms']:>8.3f}ms{conv}"
            )
        lines.append(f"  慢路径块={slow_chunks}；切换后 i8 块={switched_chunks}")
        lines.append(f"  最终交付 {len(frames)} 点，seq 完整无重复；标签与 f32 参考一致 "
                     f"{label_matches}/{spec.rows}")
        lines.append(f"  切换后重放最后一帧 -> {replay.outcome.value if replay else '-'}，"
                     f"重复拒绝总数={svc.sink.duplicates_rejected}（已输出部分未重发）")
        lines.append(audit.format_text())
        ok = all(checks.values())
        lines.append(f"  CHECKS {checks} -> {'PASS' if ok else 'FAIL'}")
        return ScenarioReport(
            name="switch_when_slow",
            title="慢阶段切换同语义执行器（转换衔接 + 点级不重发）",
            stopped_at=None, status=state.status.value, ok=ok,
            checks=checks, text="\n".join(lines), data=data,
        )
    finally:
        svc.close()


# --------------------------------------------------------------------------- #
# Cancellation scenarios (one explicit stop stage each)
# --------------------------------------------------------------------------- #
def _cancel_scenario(name: str, title: str, target_stage: str, seed: int) -> ScenarioReport:
    lines = [_banner(f"场景 {name}  取消场景：明确停在 {target_stage}，并核对共享队列无遗留引用")]
    checks: dict[str, Any] = {}
    data: dict[str, Any] = {}
    svc = InferenceService(ServiceConfig()).start()
    rid = f"cancel-at-{target_stage}"
    gate = svc.install_gate(target_stage, poll_interval=0.005)
    try:
        spec = svc.make_spec(rid, rows=24, chunk_rows=4, seed=seed)
        handle = svc.submit(spec)
        entered = gate.wait_entered(timeout=8.0)
        entered_count = gate.enter_count
        # Give the pipeline a moment to place other chunks in adjacent queues.
        time.sleep(0.02)
        svc.cancel(rid, reason=f"external cancellation while blocked at {target_stage}",
                   target_stage=target_stage)
        gate.release()
        state = svc.quiesce(rid, timeout=12)
        audit = svc.audit(rid)
        frames = svc.collect_frames(rid, expected=0, timeout=0.3)

        summary = svc.request_summary(rid)
        checks["gate_entered_at_target_stage"] = entered and entered_count >= 1
        checks["handle_done"] = handle.state.done.is_set()
        checks["status_cancelled"] = state.status.value == "cancelled"
        checks["stopped_at_is_target"] = state.stop_stage == target_stage
        checks["target_in_aborted_stages"] = target_stage in state.aborted_stages
        checks["zero_points_delivered"] = len(state.delivered_items) == 0 and len(frames) == 0
        checks["audit_zero_leftovers"] = audit.ok and len(audit.leftovers) == 0
        checks["gc_no_chunk_objects"] = audit.gc_chunk_count == 0
        checks["all_queues_empty_for_request"] = all(
            all(it.request_id != rid for it in q.snapshot()) for q in svc.all_queues
        )

        data["summary"] = summary
        data["audit"] = audit.to_dict()
        data["gate_enter_count"] = entered_count
        data["queue_stats"] = {q.name: q.stats() for q in svc.all_queues}

        lines.append(f"  闸门阶段: {target_stage}（enter_count={entered_count}）")
        lines.append(f"  阶段进入时间线: {state.stages_entered}")
        lines.append(f"  取消后观测到的中止阶段: {state.aborted_stages}")
        lines.append(f"  >>> 场景停止阶段 STOPPED_AT = {state.stop_stage} "
                     f"(设计注入点={target_stage})")
        lines.append(f"  请求终态: {state.status.value}；各块去向: {state.outcomes}")
        lines.append(f"  已交付点数: {len(state.delivered_items)}（取消场景必须为 0）")
        for qname, st in data["queue_stats"].items():
            lines.append(
                f"  队列 {qname:<14} 当前 items={st['items']} bytes={st['bytes']} "
                f"累计摘除 request 项={st['removed_items']} 记账一致={st['accounting_consistent']}"
            )
        lines.append(audit.format_text())
        ok = all(checks.values())
        lines.append(f"  CHECKS {checks} -> {'PASS' if ok else 'FAIL'}")
        return ScenarioReport(
            name=f"cancel_at_{target_stage}",
            title=title,
            stopped_at=target_stage,
            status=state.status.value,
            ok=ok,
            checks=checks,
            text="\n".join(lines),
            data=data,
        )
    finally:
        svc.close()


def scenario_cancel_preprocess() -> ScenarioReport:
    return _cancel_scenario("4/7", "取消 @ 预处理阶段", PREPROCESS, seed=3101)


def scenario_cancel_model() -> ScenarioReport:
    return _cancel_scenario("5/7", "取消 @ 模型计算阶段", MODEL, seed=3102)


def scenario_cancel_postprocess() -> ScenarioReport:
    return _cancel_scenario("6/7", "取消 @ 后处理阶段", POSTPROCESS, seed=3103)


# --------------------------------------------------------------------------- #
# Scenario 7: concurrency + memory + queue constraints
# --------------------------------------------------------------------------- #
def scenario_resource_limits() -> ScenarioReport:
    lines = [_banner("场景 7/7  并发上限 + 内存预算 + 队列字节上限（背压不死锁）")]
    checks: dict[str, Any] = {}
    data: dict[str, Any] = {}
    tight = StageConfig(concurrency=2, memory_bytes=6000,
                        queue_max_items=16, queue_max_bytes=512)
    cfg = ServiceConfig(
        chunk_rows=4, chunk_count=8,
        stages={PREPROCESS: tight, MODEL: tight, POSTPROCESS: tight},
        outbox_max_items=64, outbox_max_bytes=4096,
    )
    svc = InferenceService(cfg).start()
    try:
        for name in [
            "preprocess-f32-scalar", "preprocess-i8-bulk",
            "model-f32-scalar", "model-i8-quant",
            "postprocess-f32-scalar", "postprocess-i8-bulk",
        ]:
            svc.apply_delay(name, 0.008)
        rid = "limits-001"
        spec = svc.make_spec(rid, rows=32, chunk_rows=4, seed=505)
        handle = svc.submit(spec)
        done = handle.wait_done(25)
        state = svc.get_state(rid)
        frames = svc.collect_frames(rid, 32, timeout=15)
        ref = reference_predictions(spec.raw)
        label_matches = sum(f.label == r[0] for f, r in zip(frames, ref))
        audit = svc.audit(rid)

        snap = {sid: {
            "concurrency_peak": st.concurrency_gate.peak_active,
            "concurrency_max": st.concurrency_gate.max_concurrency,
            "memory_peak": st.memory_budget.peak_used_bytes,
            "memory_limit": st.memory_budget.limit_bytes,
            "memory_blocked_acquisitions": st.memory_budget.blocked_acquisitions,
        } for sid, st in svc.stages.items()}
        queue_stats = {q.name: q.stats() for q in svc.all_queues}
        total_blocked_puts = sum(q.stats()["blocked_puts"] for q in svc.all_queues)

        checks["completed"] = done and state.status.value == "completed"
        checks["all_32_points_once"] = len(frames) == 32 and [f.seq for f in frames] == list(range(32))
        checks["labels_match_oracle"] = label_matches == 32
        checks["concurrency_caps_respected"] = all(
            s["concurrency_peak"] <= s["concurrency_max"] for s in snap.values()
        )
        checks["memory_budgets_respected"] = all(
            s["memory_peak"] <= s["memory_limit"] for s in snap.values()
        )
        checks["pipeline_not_deadlocked"] = state.status.value == "completed"
        checks["audit_clean"] = audit.ok

        data["stage_limits"] = snap
        data["queue_stats"] = queue_stats
        data["total_blocked_puts"] = total_blocked_puts
        data["label_matches"] = label_matches
        data["audit"] = audit.to_dict()

        lines.append("  每阶段: concurrency=2, memory=6000B, 输入/下游队列 16 项 / 512B；执行器 +8ms")
        for sid, s in snap.items():
            lines.append(
                f"    {sid:<11} 并发峰值={s['concurrency_peak']}/{s['concurrency_max']} "
                f"内存峰值={s['memory_peak']}/{s['memory_limit']}B "
                f"内存等待次数={s['memory_blocked_acquisitions']}"
            )
        for qname, qs in queue_stats.items():
            lines.append(
                f"    queue {qname:<14} 峰值 items={qs['peak_items']} bytes={qs['peak_bytes']} "
                f"阻塞 put 次数={qs['blocked_puts']} 等待={qs['put_wait_ms']:.2f}ms"
            )
        lines.append(f"  交付 {len(frames)}/32 点，标签一致 {label_matches}/32；"
                     f"队列背压阻塞 put 合计={total_blocked_puts}（有背压但无死锁）")
        lines.append(audit.format_text())
        ok = all(checks.values())
        lines.append(f"  CHECKS {checks} -> {'PASS' if ok else 'FAIL'}")
        return ScenarioReport(
            name="resource_limits", title="并发/内存/队列约束与背压",
            stopped_at=None, status=state.status.value, ok=ok,
            checks=checks, text="\n".join(lines), data=data,
        )
    finally:
        svc.close()


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
SCENARIO_FUNCS: list[Callable[[], ScenarioReport]] = [
    scenario_cost_tradeoff,
    scenario_happy_path,
    scenario_switch_under_slowdown,
    scenario_cancel_preprocess,
    scenario_cancel_model,
    scenario_cancel_postprocess,
    scenario_resource_limits,
]


def _name_of(fn: Callable) -> str:
    return fn.__name__.replace("scenario_", "")


def run_all_scenarios(verbose: bool = True, only: str | None = None) -> list[ScenarioReport]:
    reports: list[ScenarioReport] = []
    funcs = SCENARIO_FUNCS
    if only:
        funcs = [f for f in funcs if _name_of(f) == only or f.__name__ == only]
        if not funcs:
            raise KeyError(f"unknown scenario {only!r}; choose from "
                           f"{[_name_of(f) for f in SCENARIO_FUNCS]}")
    for fn in funcs:
        try:
            report = fn()
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            report = ScenarioReport(
                name=_name_of(fn), title=fn.__doc__ or fn.__name__,
                stopped_at=None, status="error", ok=False,
                checks={"exception": False},
                text=_banner(f"场景 {_name_of(fn)} 抛出异常\n{tb}"),
                data={"traceback": tb},
            )
        reports.append(report)
        if verbose:
            print(report.text, flush=True)
    if verbose:
        _print_summary(reports)
    return reports


def _print_summary(reports: list[ScenarioReport]) -> None:
    print("\n" + "#" * 78)
    print("场景汇总 SCENARIO SUMMARY")
    print("#" * 78)
    for r in reports:
        stop = f" STOPPED_AT={r.stopped_at}" if r.stopped_at else ""
        print(f"  [{'PASS' if r.ok else 'FAIL'}] {r.name:<24} status={r.status}{stop}")
    all_ok = all(r.ok for r in reports)
    print(f"\n  OVERALL: {'ALL SCENARIOS PASS' if all_ok else 'SOME SCENARIOS FAILED'}")
    print("#" * 78, flush=True)


def write_json_report(reports: list[ScenarioReport], path: str) -> None:
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump([r.to_dict() for r in reports], fh, ensure_ascii=False, indent=2)
