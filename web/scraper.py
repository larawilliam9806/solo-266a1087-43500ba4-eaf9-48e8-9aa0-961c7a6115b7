"""抓取调度与轮次存储（内存态）。

每个实例维护「上一次被接受的成功快照」作为下一轮相减基线，并记录该
基线所属的**进程代次**（sample_instance 每次模拟重启代次 +1，随
``X-Instance-Generation`` 响应头带出；重启代理接口也会登记确认代次）。

重启/交错语义（修复「同布局重启且计数很快超过旧值 -> 误报可放量」）
--------------------------------------------------------------------
旧实现只靠 ``_count`` 回退或桶边界变化判断重启。同布局重启后新进程
计数迅速超过旧值时，两条检测都不触发，跨进程的累计桶被逐桶相减，
可能造出比例 >100% 的假窗口并误判 go。

现在以进程代次为准，并处理重启与抓取的交错：

* 基线代次与本快照代次不一致 -> 取样窗口跨过重启：本轮证据不足，
  并用**首份确认来自新进程的快照重建基线**，下一轮恢复判定；
* 重启已确认到代次 G，而本轮送达的快照代次 < G -> 这是重启确认后
  才到达的旧进程快照：本轮证据不足，且**丢弃该快照、不推进基线**；
* 代次缺失（外部/测试构造）时回退到计数回退、桶布局变化检测；
* 抓取失败的实例不更新基线——下一次成功抓取的窗口自然覆盖失败期间；
* 每轮记录自包含基线快照，历史轮次换门槛试算不需要再回源。

``fetcher`` 参数仅供确定性单测注入脚本化抓取结果；生产路径走真实
httpx 抓取。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import httpx

from .evaluation import HistogramSnapshot, InstanceState, RoundRecord
from .promparser import MetricsParseError, parse_histogram


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class InstanceConfig:
    instance_id: str
    base_url: str
    metric_name: str


@dataclass
class FetchOutcome:
    """单个实例一次抓取的原始结果（尚未做重启/基线分类）。"""

    instance_id: str
    ok: bool
    snapshot: Optional[HistogramSnapshot] = None
    generation: Optional[int] = None
    error: Optional[str] = None


# 注入式抓取器签名：async (client, cfg) -> FetchOutcome
Fetcher = Callable[[Optional[httpx.AsyncClient], InstanceConfig], Any]


class ScrapeStore:
    def __init__(
        self,
        instances: list[InstanceConfig],
        timeout_seconds: float = 2.0,
        max_rounds: int = 100,
        fetcher: Optional[Fetcher] = None,
    ) -> None:
        self._instances = instances
        self._timeout = timeout_seconds
        self._max_rounds = max_rounds
        self._fetcher = fetcher
        # 每实例当前被接受的基线快照（含其进程代次）
        self._baselines: dict[str, HistogramSnapshot] = {}
        # 经核验页重启代理确认过的最新新进程代次（重启响应带回）
        self._confirmed_generation: dict[str, int] = {}
        self._rounds: list[RoundRecord] = []
        self._next_round_id = 1
        self._lock = asyncio.Lock()

    @property
    def instances(self) -> list[InstanceConfig]:
        return list(self._instances)

    @property
    def rounds(self) -> list[RoundRecord]:
        return list(self._rounds)

    def get_round(self, round_id: int) -> Optional[RoundRecord]:
        for r in self._rounds:
            if r.round_id == round_id:
                return r
        return None

    def last_valid_round_id(self) -> Optional[int]:
        for r in reversed(self._rounds):
            if r.valid:
                return r.round_id
        return None

    def note_restart(self, instance_id: str, generation: Optional[int] = None) -> None:
        """登记一次经核验页代理确认的实例重启。

        可在某轮抓取进行中调用（重启与抓取交错）：分类发生在
        gather 完成之后的同步阶段，因此登记对当轮立即可见。
        """
        if generation is not None:
            self._confirmed_generation[instance_id] = max(
                self._confirmed_generation.get(instance_id, 0), int(generation)
            )

    def baseline_generation(self, instance_id: str) -> Optional[int]:
        base = self._baselines.get(instance_id)
        return base.process_generation if base is not None else None

    async def _http_fetch(
        self, client: httpx.AsyncClient, cfg: InstanceConfig
    ) -> FetchOutcome:
        """真实 HTTP 抓取 + 解析，返回原始结果。"""
        resp: Optional[httpx.Response] = None
        try:
            resp = await client.get(f"{cfg.base_url.rstrip('/')}/metrics")
            resp.raise_for_status()
            snapshot = parse_histogram(resp.text, cfg.metric_name)
        except httpx.TimeoutException as exc:
            return FetchOutcome(
                cfg.instance_id, ok=False, error=f"抓取超时: {exc!r}"
            )
        except httpx.HTTPError as exc:
            return FetchOutcome(
                cfg.instance_id, ok=False, error=f"HTTP 错误: {exc!r}"
            )
        except MetricsParseError as exc:
            return FetchOutcome(
                cfg.instance_id, ok=False, error=f"指标解析失败: {exc}"
            )

        gen_header = resp.headers.get("x-instance-generation") if resp is not None else None
        generation: Optional[int] = None
        if gen_header and gen_header.strip().isdigit():
            generation = int(gen_header.strip())
            snapshot = replace(snapshot, process_generation=generation)
        return FetchOutcome(
            cfg.instance_id, ok=True, snapshot=snapshot, generation=generation
        )

    def _round_id_of_baseline(self, instance_id: str) -> Optional[int]:
        # 基线来自最近一次该实例成功且被接受的轮次
        for r in reversed(self._rounds):
            for st in r.instances:
                if st.instance_id == instance_id and st.ok and not st.stale_snapshot:
                    return r.round_id
        return None

    def _classify(
        self, out: FetchOutcome
    ) -> tuple[InstanceState, Optional[str]]:
        """把单个抓取结果分类为 InstanceState，并返回需追加的无效原因。

        同时按规则更新基线字典。必须在轮次的所有抓取都返回后调用，
        以便看到抓取期间到达的重启确认登记。
        """
        iid = out.instance_id
        if not out.ok or out.snapshot is None:
            return (
                InstanceState(iid, ok=False, error=out.error),
                f"{iid} 抓取失败（{out.error}）",
            )

        snap = out.snapshot
        gen = out.generation if out.generation is not None else snap.process_generation
        baseline = self._baselines.get(iid)
        confirmed_gen = self._confirmed_generation.get(iid)

        # 情形 A：重启已确认到更新代次，而本快照仍来自旧进程——
        # 「重启确认后才送达的旧进程快照」。整轮证据不足，快照丢弃，
        # 既有基线保持不动（不能让旧进程的更晚计数推进基线）。
        if gen is not None and confirmed_gen is not None and gen < confirmed_gen:
            state = InstanceState(
                instance_id=iid,
                ok=True,
                snapshot=snap,
                restarted=True,
                stale_snapshot=True,
                restart_reason=(
                    f"{iid} 重启已确认（新进程第 {confirmed_gen} 代），"
                    f"本轮却收到旧进程第 {gen} 代快照；该旧快照已丢弃，"
                    f"不推进基线，等待新进程首份快照重建基线"
                ),
                generation=gen,
                baseline_round_id=(
                    self._round_id_of_baseline(iid) if baseline is not None else None
                ),
                baseline=baseline,
            )
            return state, state.restart_reason

        # 情形 B：与已接受基线相比，进程代次发生变化 -> 窗口跨过重启。
        gen_crossed = (
            baseline is not None
            and gen is not None
            and baseline.process_generation is not None
            and gen != baseline.process_generation
        )
        # 兜底检测：未带代次的来源，或代次缺失时沿用旧保护。
        count_rolled_back = (
            baseline is not None and snap.sample_count < baseline.sample_count
        )
        buckets_changed = (
            baseline is not None
            and bool(baseline.upper_bounds)
            and bool(snap.upper_bounds)
            and snap.upper_bounds != baseline.upper_bounds
        )

        if gen_crossed or count_rolled_back or buckets_changed:
            if gen_crossed:
                old_gen = baseline.process_generation
                reason = (
                    f"{iid} 取样窗口跨过实例重启（基线为第 {old_gen} 代、"
                    f"本快照为第 {gen} 代），跨进程累计计数器不可比；"
                    f"已用首份确认来自新进程的快照重建基线，本轮证据不足"
                )
            elif buckets_changed:
                reason = (
                    f"{iid} 分桶布局变化（{list(baseline.upper_bounds)} -> "
                    f"{list(snap.upper_bounds)}），旧基线作废并以新快照重建，"
                    f"本轮证据不足"
                )
            else:
                reason = (
                    f"{iid} 计数器回退（{baseline.sample_count} -> "
                    f"{snap.sample_count}），按实例重启处理，基线已重建，"
                    f"本轮证据不足"
                )
            # 首份确认来自新进程的快照：重建基线，下一轮恢复判定。
            self._baselines[iid] = snap
            state = InstanceState(
                instance_id=iid,
                ok=True,
                snapshot=snap,
                restarted=True,
                restart_reason=reason,
                generation=gen,
                baseline_round_id=None,
                baseline=None,
            )
            return state, reason

        # 情形 C：同一进程代次、同一布局的正常窗口 -> 推进基线。
        self._baselines[iid] = snap
        state = InstanceState(
            instance_id=iid,
            ok=True,
            snapshot=snap,
            restarted=False,
            generation=gen,
            baseline_round_id=(
                self._round_id_of_baseline(iid) if baseline is not None else None
            ),
            baseline=baseline,
        )
        return state, None

    async def perform_scrape(self) -> RoundRecord:
        """执行一轮抓取并落盘（内存）。串行化，避免自动/手动并发交错。"""
        async with self._lock:
            started = _now_iso()
            round_id = self._next_round_id
            self._next_round_id += 1

            if self._fetcher is not None:
                outcomes = await asyncio.gather(
                    *(self._fetcher(None, cfg) for cfg in self._instances)
                )
            else:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    outcomes = await asyncio.gather(
                        *(self._http_fetch(client, cfg) for cfg in self._instances)
                    )

            by_id = {cfg.instance_id: cfg for cfg in self._instances}
            states: list[InstanceState] = []
            invalid_reasons: list[str] = []
            for out in outcomes:
                # 注入式抓取器可能返回未在配置中的 id 时也能容错归类
                if out.instance_id not in by_id:
                    raise RuntimeError(f"抓取结果来自未配置实例: {out.instance_id}")
                state, reason = self._classify(out)
                states.append(state)
                if reason:
                    invalid_reasons.append(reason)

            valid = not invalid_reasons
            record = RoundRecord(
                round_id=round_id,
                started_at=started,
                finished_at=_now_iso(),
                instances=states,
                valid=valid,
                invalid_reason=None if valid else "；".join(invalid_reasons),
            )
            self._rounds.append(record)
            if len(self._rounds) > self._max_rounds:
                del self._rounds[: -self._max_rounds]
            return record
