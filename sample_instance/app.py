"""带延迟 Histogram 的样例 HTTP 实例。

设计要点
========
* 用 prometheus_client 的 Histogram 记录请求延迟，但为了能模拟
  「滚动发布后新旧实例分桶不同」，不使用全局默认注册表，而是把
  CollectorRegistry 挂在 app.state 上——重启时直接丢弃旧注册表、
  用新的 BUCKETS 布局重建，累计计数同时清零，真实模拟进程重启。
* 每次「重启」都会把进程代次 ``generation`` 加一，并通过
  ``X-Instance-Generation`` 响应头随每份 /metrics 快照带出。
  核验页据此识别跨重启窗口与迟到的旧进程快照，不再依赖
  ``_count`` 回退（同布局重启且新进程计数很快超过旧值时，
  计数回退检测会失效）。
* /control/fault 可让接下来 N 次 /metrics 抓取超时（慢速挂起，
  等客户端断开）、慢速送达（延迟后仍返回快照）或返回 500；
  故障次数消耗完自动恢复。
* /work 接收 delay_ms，可人为制造落在任意桶区间的延迟；不传则
  按指数分布随机，便于产生跨桶流量。

并发约定
--------
/metrics 只在「登记故障」和「取本次要序列化的注册表/代次」时
短暂持有 state.lock；超时挂起/慢速等待都在锁外进行，因此抓取
卡住时，网页发起的 /control/restart 不会被阻塞到抓取超时。
"""

from __future__ import annotations

import asyncio
import os
import random

from fastapi import FastAPI, Query, Request
from prometheus_client import CONTENT_TYPE_LATEST, Histogram, generate_latest

METRIC_NAME = os.getenv("METRIC_NAME", "http_request_duration_seconds")
INSTANCE_ID = os.getenv("INSTANCE_ID", "instance")

# 两套分桶布局，模拟滚动发布中旧版本(v1)与新版本(v2)的桶定义差异
LAYOUTS = {
    "v1": [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
    "v2": [0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0],
}

# slow 故障默认延迟：模拟「抓取卡住但最终仍送达一份快照」
SLOW_METRICS_DELAY_SECONDS = float(os.getenv("SLOW_METRICS_DELAY_SECONDS", "1.5"))


def _parse_buckets(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


DEFAULT_LAYOUT = os.getenv("BUCKET_LAYOUT", "v1")
if DEFAULT_LAYOUT not in LAYOUTS:
    # 也允许直接传桶边界列表
    LAYOUTS[DEFAULT_LAYOUT] = _parse_buckets(DEFAULT_LAYOUT)


class InstanceState:
    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.registry = None
        self.histogram = None
        self.layout = DEFAULT_LAYOUT
        # 进程代次：每个模拟进程（含初始进程）一个单调编号，
        # 每次 /control/restart 加一；随 /metrics 响应头导出。
        self.generation = 1
        self.restarts = 0
        self.pending_timeouts = 0
        self.pending_errors = 0
        self.pending_slow = 0
        self.slow_delay_seconds = SLOW_METRICS_DELAY_SECONDS
        self.metrics_in_flight = 0
        self._build_registry()

    def _build_registry(self) -> None:
        from prometheus_client import CollectorRegistry

        self.registry = CollectorRegistry()
        self.histogram = Histogram(
            METRIC_NAME,
            "HTTP request latency in seconds",
            labelnames=("instance",),
            buckets=LAYOUTS[self.layout],
            registry=self.registry,
        )

    def snapshot(self) -> dict:
        return {
            "instance_id": INSTANCE_ID,
            "layout": self.layout,
            "generation": self.generation,
            "restarts": self.restarts,
            "pending_timeouts": self.pending_timeouts,
            "pending_errors": self.pending_errors,
            "pending_slow": self.pending_slow,
            "slow_delay_seconds": self.slow_delay_seconds,
            "metrics_in_flight": self.metrics_in_flight,
        }


app = FastAPI(title=f"sample-instance-{INSTANCE_ID}")
app.state.instance = InstanceState()
state: InstanceState = app.state.instance


@app.get("/health")
def health():
    return {"status": "ok", "instance": INSTANCE_ID, "generation": state.generation}


@app.post("/work")
async def work(delay_ms: float | None = Query(default=None, ge=0, le=60000)):
    if delay_ms is None:
        # 指数分布，均值约 80ms，少量长尾自然跨越多个桶
        delay = random.expovariate(1.0 / 0.08)
        delay = min(delay, 4.0)
    else:
        delay = delay_ms / 1000.0

    with state.histogram.labels(instance=INSTANCE_ID).time():
        await asyncio.sleep(delay)
    return {"slept_seconds": delay, "instance": INSTANCE_ID}


@app.get("/metrics")
async def metrics(request: Request):
    from fastapi.responses import PlainTextResponse, Response

    # 锁内一次性决定本次响应的故障类型，并捕获「本次要序列化的
    # 注册表 + 进程代次」。捕获之后即使 /control/restart 换了注册表、
    # 代次 +1，本请求仍忠实产出开抓时那个进程的快照——核验页靠
    # X-Instance-Generation 识别这种重启确认后才送达的旧快照。
    async with state.lock:
        if state.pending_errors > 0:
            state.pending_errors -= 1
            return PlainTextResponse("simulated scrape failure", status_code=500)

        fault = None
        if state.pending_timeouts > 0:
            state.pending_timeouts -= 1
            fault = "timeout"
        elif state.pending_slow > 0:
            state.pending_slow -= 1
            fault = "slow"

        if fault is not None:
            state.metrics_in_flight += 1
        registry = state.registry
        generation = state.generation
        slow_delay = state.slow_delay_seconds

    try:
        if fault == "timeout":
            # 故障立即记账：抓取方会先超时断开。轮询连接状态，
            # 客户端一断开就结束；等待期间【不持有 state.lock】，
            # 保证网页重启请求无需等抓取超时即可完成。
            deadline = asyncio.get_event_loop().time() + 30.0
            while asyncio.get_event_loop().time() < deadline:
                if await request.is_disconnected():
                    break
                await asyncio.sleep(0.1)
            if await request.is_disconnected():
                # 客户端已断开，响应体已无意义，直接结束请求
                return Response(status_code=200)
            # 抓取方超时设置很长（>30s）时落到下面，用开抓时捕获的
            # 旧代次注册表生成响应（即迟到旧快照场景）。

        elif fault == "slow":
            # 模拟抓取卡住但最终送达：延迟在锁外等待，重启可立即进行；
            # 延迟结束后仍序列化开抓时捕获的注册表。
            await asyncio.sleep(max(0.0, slow_delay))
    finally:
        if fault is not None:
            async with state.lock:
                state.metrics_in_flight -= 1

    data = generate_latest(registry)
    return Response(
        content=data,
        media_type=CONTENT_TYPE_LATEST,
        headers={"X-Instance-Generation": str(generation)},
    )


@app.post("/control/restart")
async def restart(layout: str | None = Query(default=None)):
    """模拟进程重启：丢弃注册表 -> 计数器清零、代次 +1，可同时换桶布局。

    不传 layout 时沿用当前分桶布局（即「同布局重启」）。
    本接口只在短暂的状态切换期间持锁，不会被卡住的 /metrics 阻塞。
    """
    from fastapi import HTTPException

    async with state.lock:
        if layout is not None:
            if layout not in LAYOUTS:
                raise HTTPException(400, f"未知布局 {layout}，可选 {list(LAYOUTS)}")
            state.layout = layout
        state._build_registry()
        state.generation += 1
        state.restarts += 1
        # 新进程不携带旧进程的待发故障；已在途的故障请求各自结束。
        state.pending_timeouts = 0
        state.pending_errors = 0
        state.pending_slow = 0
    return state.snapshot()


@app.post("/control/fault")
async def inject_fault(
    mode: str = Query("timeout", pattern="^(timeout|error500|slow)$"),
    count: int = Query(1, ge=1, le=10),
    delay_ms: float | None = Query(default=None, ge=0, le=10000),
):
    async with state.lock:
        if mode == "timeout":
            state.pending_timeouts += count
        elif mode == "error500":
            state.pending_errors += count
        else:
            state.pending_slow += count
            if delay_ms is not None:
                state.slow_delay_seconds = delay_ms / 1000.0
    return state.snapshot()


@app.get("/control/state")
def control_state():
    return state.snapshot()
