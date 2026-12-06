# IFS 三段式 CPU 推理服务（pointwise-delivery）

纯 Python 标准库实现的三段式 CPU 推理服务：**预处理 → 模型计算 → 后处理**。
每个阶段都有独立的**并发上限**与**内存预算**，队列带条数/字节双上限与背压；
每个阶段提供两个**同语义、不同字节格式**的执行器家族，阶段过慢时由 EWMA
治理器释放固定路由并切换到另一执行器，跨家族边界自动插入**显式计价的格式转换器**；
交付采用请求内单调 `seq` 的**点级有序去重账本**，切换/重试/重放都不会重复发送
已输出的部分；取消可被**确定性闸门**定位到具体阶段，取消后由引用审计器扫描
全部共享队列、在途槽位、弱引用注册表与 GC 堆，证明**没有遗留引用**。

- Python 3.11，**仅依赖标准库**（无 numpy、无 pytest；测试用 `unittest`）。
- 所有"计算"都是真实 CPU 工作：固定权重的 D=8→K=4 线性分类器 + softmax，
  以及逐字节归一化 / 对称 int8 量化 / 整数累加，不是 sleep 模拟。
- 七个命名场景一键演示，全部通过；46 个 `unittest` 测试连续多轮稳定通过。

---

## 1. 需求 → 实现 → 验证证据

| 原始要求 | 实现位置 | 可验证证据 |
|---|---|---|
| 三段式 CPU 推理（预处理/模型/后处理） | `infer_service/stages.py`、`executors.py` | 端到端真实分类；`scenarios.happy_pointwise` 24/24 标签与 f32 参考预言机一致 |
| 各阶段并发约束 | `resources.py::ConcurrencyGate`（`BoundedSemaphore` + active/peak  gauge） | `resource_limits` 场景三阶段并发峰值均为 2/2；`tests/test_resources_queues.py` 信号量阻塞测试 |
| 各阶段内存约束 | `resources.py::MemoryBudget`（字节预算 + Condition 阻塞背压） | 紧预算 6000B 下峰值 pre=5161 / model=4489 / post=3081，均 ≤ 上限，内存等待 1/6/2 次，无死锁 |
| 共享队列约束 | `queues.py::SharedQueue`（max_items + max_bytes，记账不变量） | 单测覆盖条数上限、字节上限、阻塞 put 背压、`remove_request`、记账一致性 |
| 阶段太慢可改用另一个同语义执行器 | `executors.py` 六个执行器（`f32-legacy` 标量浮点族 / `i8-quant` 量化族）；`router.py::SwitchGovernor` | `switch_when_slow`：注入 30ms 延迟，`factor=24.0`、连续 2 次后在 chunk 1 释放 pin；chunk 0–2 走慢 f32，chunk 3–5 切到 i8 |
| 字节格式不一致 | `formats.py` 六种自描述线格式（magic `IFS1`+tag+count）与四条转换边 | f32↔i8q 张量/ logits 转换；`tests/test_formats.py` 往返与量化误差测试 |
| 已输出部分不能重复发送 | `delivery.py::PointwiseSink`（seq 高水位 + `(rid,chunk,row)` 键集合 + 乱序重排） | 重放/重发返回 `DUPLICATE`；happy 与 switch 场景各验证重复拒绝；`tests/test_delivery.py` 6 个用例 |
| 数据转换与执行路由连接 | `router.py::ConversionRouter.plan/evaluate_options`：选项总价 = 转换成本 + 执行成本×负载因子 + 队列等待 + 内存压力；`stages.py` 在选中项需要转换时先跑 `ConversionService.convert` 并把 `ConversionInfo` 记入 `HopRecord` | 切换场景 chunk 3–5 的 model 跳均带 `f32_tensor→i8q_tensor` 转换（440 units）；故障回退测试断言转换跳存在 |
| 给出直接传递 vs 先转换再分流的成本 | `router.py::CostComparison` + `scenarios.scenario_cost_tradeoff`（成本表 + 块大小交叉扫描 + rows=256 实测 wall-clock） | 演示形状（4 行/块）：model 直接 1068u vs 转换路由 764.8u（**省 28.4%**，转换边 440u）；post 510u vs 460u（**省 9.8%**，边 280u） |
| 场景明确停在哪个阶段 | `resources.py::StageGate`（`entered`/`release` 事件 + 检查点钩子）；`Service.cancel(target_stage=...)`；`RequestState.stop_stage` | `cancel_at_preprocess/model/postprocess` 输出 `>>> STOPPED_AT = <stage>`，且 `stop_stage` 等于注入点；终态模式均为 2 个在途块 `aborted` + 其余 `purged`，交付 0 点 |
| 取消后核对共享队列无遗留引用 | `audit.py::ReferenceAuditor`：队列 deque 扫描、stage `_inflight` 集、delivery 在途槽、sink pending、`ChunkRegistry` 弱引用、`gc.get_objects()` 堆扫描 + referrers、队列字节记账 | 三个取消场景审计均 `ok=True, leftovers=0, gc_chunk_count=0, registry_alive=0, accounting_ok=True`；负向对照测试证明审计能抓出人为滞留块，purge 后转干净 |

---

## 2. 架构与数据流

```
 client submit(RequestSpec)
   │  每块一个 Chunk(seq_base = chunk_index*chunk_rows, format=u8_raw)
   ▼
 ingress (SharedQueue: items+bytes cap)
   │  preprocess workers × concurrency(2)
   │  router.plan() → [entry conversion?] → ConcurrencyGate.slot()
   │     → MemoryBudget.reserve(resident_bytes) → executor.run()
   │  产出新一代 Chunk（新 format/payload，trail 复制并追加 HopRecord）
   ▼
 q_pre_model ── model workers ──▶ q_model_post ── postprocess workers ──▶ q_result
                                                                          │
                                              delivery-pump 线程 decode_result
                                                                          ▼
                                              PointwiseSink（乱序重排 + 去重账本）
                                                                          │ 连续前缀
                                                                          ▼
                                                                      outbox ──▶ client
```

取消路径：`Service.cancel(rid, target_stage)` → 置 `CancelToken` →
`purge_request` 从全部 5 个队列 `remove_request(rid)` 并逐块记账 →
`sink.abort_request` 丢弃重排缓冲 → 被 `StageGate` 挡住的在途块在检查点收到
`StageCancelled` 并记 `aborted` → `quiesce` 等终态 + 在途排空 + GC + 末次 purge
 sweep → `ReferenceAuditor` 出报告。

### 模块一览

| 文件 | 职责 |
|---|---|
| `infer_service/formats.py` | `IFS1` 帧编解码、f32/int8 量化、四条转换边、确定性成本系数、`ConversionService` |
| `infer_service/resources.py` | `CancelToken`、`ConcurrencyGate`、`MemoryBudget`、`StageGate` |
| `infer_service/queues.py` | 有界 `SharedQueue`（双上限、Condition 背压、`remove_request`、记账统计） |
| `infer_service/model.py` | `Chunk`（身份相等、可弱引用）、`RequestSpec/State`、`HopRecord`、`DeliveryItem/Frame`、`ChunkRegistry` |
| `infer_service/executors.py` | 两个家族共 6 个执行器、确定性权重、参考预言机 `reference_predictions`、延迟/故障注入代理 `ExecutorProxy` |
| `infer_service/router.py` | `MetricsRegistry`（EWMA+基线）、`Signals`、`OptionCost/RoutePlan/CostComparison`、`ConversionRouter`、`SwitchGovernor` |
| `infer_service/delivery.py` | `PointwiseSink`：重排、连续前缀冲刷、双重去重、重放判定、取消丢弃 |
| `infer_service/stages.py` | `Stage` worker 池：规划→转换→资源槽→执行→指标/治理→回退重试→转发 |
| `infer_service/audit.py` | `ReferenceAuditor` / `AuditReport`（结构 + 弱引用 + GC 堆 + 记账） |
| `infer_service/service.py` | `InferenceService` 组装拓扑、提交/收集、delivery pump、取消/静默/审计、基线校准、故障与延迟注入 |
| `infer_service/scenarios.py` | 7 个命名场景 + `run_all_scenarios` + JSON 报告 |
| `infer_service/demo.py` / `__main__.py` | CLI 入口 |
| `tests/` | 46 个 `unittest` 用例（见第 5 节） |

---

## 3. 成本模型与路由（直接传递 vs 先转换再分流）

每个执行器选项的总成本（抽象单位，确定性、可回归）：

```
total = entry_conversion_units                         # 格式不一致时才有
      + estimate_units(work) * load_factor            # 执行系数 × EWMA/基线负载因子（钳制 0.4~24）
      + 220 * queue_depth                              # 队列等待信号
      + 1500 * max(0, (mem_used/mem_limit - 0.75)/0.25)  # 内存压力（>75% 起 ramp）
```

转换成本：固定开销 120u + 每元素 10u（f32→i8）/ 8u（i8→f32）。

`compare_direct_vs_convert` 总是并排给出：

- **A 直接传递**：入站格式已等于某执行器 `in_fmt`，零转换（演示形状下 model 为
  `model-f32-scalar`，1068u）；
- **B 先转换再分流**：支付显式转换边后走同阶段另一族（`f32_tensor→i8q_tensor`
  440u + `model-i8-quant` 324.8u ≈ **764.8u**）。

路由决策只依赖该确定性模型 + 实时信号，因此测试不依赖墙钟快慢；墙钟基准
（`scenario_cost_tradeoff` 内 rows=256、5 次中位数）作为附带实测输出，同时报告
量化路线与 f32 路线的标签一致率（**256/256**）。

> 诚实说明：在纯 Python 微基准里，i8 家族仍使用相近的朴素循环，整数路径的
> 墙钟未必快于标量 f32（rows=256 端到端中位数 direct≈0.92ms、convert≈1.41ms，
> 其中转换≈0.32ms）。成本模型表达的是按字节宽度/MAC 系数的相对 CPU 工作量；
> "阶段太慢则切换"的端到端行为由**真实的延迟注入 + EWMA 治理器**驱动验证
> （`switch_when_slow` 注入 30ms 退化，factor 钳到 24 并触发切换），
> 不依赖量化家族在本解释器上的原生速度优势。

---

## 4. 运行方式

```bash
# 七个场景（默认写 reports/demo_report.json）
python3 -m infer_service.demo

# 只跑一个场景（CLI key 为函数名）
python3 -m infer_service.demo --only happy_path
python3 -m infer_service.demo --only cancel_at_model
python3 -m infer_service.demo --list

# 不写 JSON
python3 -m infer_service.demo --no-json

# 全部单元/集成测试（标准库 unittest）
python3 -m unittest discover -s tests -p 'test_*.py' -v

# 一键：编译检查 + 46 个测试 + 七场景 + JSON 报告
bash run_checks.sh
```

> 在 `/workspace` 目录下执行；无需安装任何依赖。`reports/demo_report.json`
> 是机器可读的完整场景报告（含每个 CHECK、路由轨迹、审计明细）。

### 场景与标记

| CLI `--only` key | 报告名 / 标题 | 关键标记 |
|---|---|---|
| `cost_tradeoff` | `cost_tradeoff` 成本权衡 | 成本表 A/B、`=> 推荐 ... 节省 ...%`、交叉扫描、`CHECKS ... -> PASS` |
| `happy_path` | `happy_pointwise` 正常流水线 | `points=24/24 label_match=24/24`、seq `0..23`、重放 `duplicate`、`audit ... -> PASS` |
| `switch_under_slowdown` | `switch_when_slow` 慢阶段切换 | `GOVERNOR SWITCH @chunk 1 ... factor=24.0`、逐块路由含 `转换 f32_tensor->i8q_tensor` |
| `cancel_preprocess` | `cancel_at_preprocess` | `>>> 场景停止阶段 STOPPED_AT = preprocess` |
| `cancel_model` | `cancel_at_model` | `STOPPED_AT = model` |
| `cancel_postprocess` | `cancel_at_postprocess` | `STOPPED_AT = postprocess` |
| `resource_limits` | `resource_limits` 约束与背压 | 每阶段并发/内存峰值、队列 `blocked put`、`CHECKS ... -> PASS` |

全部通过时末尾打印 `OVERALL: ALL SCENARIOS PASS`，CLI 退出码 0；任一失败退出码 1。

### 测试清单（46 个）

- `tests/test_formats.py`（9）：六种帧往返、量化有界/近真、f32↔i8 容差、
  同格式零成本透传、未知边/坏魔数报错、成本单调性。
- `tests/test_router.py`（6）：direct/convert 成本对比、格式匹配直连、
  信号加压、治理器连续慢样本释放 pin、快样本重置 streak、释放后成本模型改路由。
- `tests/test_delivery.py`（6）：有序冲刷、乱序重排、重复/重放拒绝、
  跨请求序列独立、取消丢弃重排缓冲、dedup key 身份。
- `tests/test_resources_queues.py`（13）：并发上限与峰值、内存阻塞/释放/
  超限/上下文/取消中止、队列条数与字节 cap、超大项、按请求摘除与记账、
  阻塞背压排空、取消唤醒 put、关闭语义。
- `tests/test_pipeline.py`（3）：12 点端到端 + 预言机标签 + 重放拒绝 + 审计；
  注入单次故障触发同语义回退并插入转换；30ms 慢化触发治理切换、边界转换、
  24 点不重发且标签全对。
- `tests/test_cancellation_audit.py`（4）：三阶段确定性取消各一（STOPPED_AT、
  终态、零交付、审计全零、队列清空、outcome 恰好一次）+ 审计器滞留负向对照。
- `tests/test_scenarios.py`（5）：`run_all_scenarios` 七场景全绿、
  取消场景 STOPPED_AT、成本场景双选项与扫描、资源上限断言、CLI key 映射。

---

## 5. 本轮验证结果（2026-12-07）

- `python3 -m compileall infer_service tests`：通过。
- `python3 -m unittest discover -s tests`：**Ran 46 tests … OK**，连续 3 轮
  （每轮约 2.46s）全部通过，取消/切换时序用例无抖动。
- `bash run_checks.sh`：退出码 0；演示七场景全部 `[PASS]`，
  `OVERALL: ALL SCENARIOS PASS`，`reports/demo_report.json` 含 7 份 `ok=true` 报告。
- 关键实测数据（来自当次 JSON 报告，确定性代码可复现）：
  - 成本：model `1068u → 764.8u`（−28.4%）；post `510u → 460u`（−9.8%）。
  - 语义：happy 24/24 标签一致、最大置信度差 0.00441；成本基准量化路线 256/256 一致；
    资源场景 32/32；回退/切换集成测试 12/12、24/24。
  - 取消：三阶段均 `status=cancelled`、`delivered=0`、
    `leftovers=0 / gc_chunk_count=0 / registry_alive=0 / accounting_ok=True`；
    outcome 固定为 `{0,1: aborted, 2..5: purged}`（6 块演示形状）。
  - 资源：并发峰值 2/2/2（上限 2）；内存峰值 5161/4489/3081 B（上限 6000 B）。

## 6. 目录结构

```
/workspace
├── infer_service/          # 服务包（见模块表）
├── tests/                  # 46 个 unittest 用例
├── reports/demo_report.json# 最近一次七场景机器可读报告（运行 demo 生成）
├── run_checks.sh           # 编译 + 测试 + 演示 一键检查
└── README.md
```

未做 git 提交（按约定等用户明确指示）；当前分支 `pointwise-delivery`。
