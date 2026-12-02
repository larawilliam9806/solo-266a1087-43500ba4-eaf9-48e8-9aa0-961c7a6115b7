"""ScrapeStore 重启代次与抓取交错的确定性单测。

用注入式 fetcher 脚本化抓取结果，精确复现并锁定以下语义：

* 同布局重启、新进程计数很快超过旧值时，不得把跨进程快照当连续窗口
  相减（旧实现会误判 go，甚至造出 >100% 的比例）；
* 重启确认在抓取进行中登记时，当轮分类立即生效；
* 重启确认后才送达的旧代次快照：当轮证据不足、快照丢弃、不推进基线；
* 首份新代次快照重建基线，之后恢复正常判定；
* 抓取失败不推进基线；无代次来源时回退到计数回退/换桶检测；
* 重启前的有效轮次仍可对已存储记录离线试算。
"""

import asyncio
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web.evaluation import INCONCLUSIVE, GO, HistogramSnapshot, evaluate  # noqa: E402
from web.scraper import FetchOutcome, InstanceConfig, ScrapeStore  # noqa: E402

V1 = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
V2 = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0)
ZEROS9 = (0, 0, 0, 0, 0, 0, 0, 0, 0)
# 100 个请求全部 <= 0.1s（落在 v1 的 le=0.1 桶，索引 3）
FAST100 = (0, 0, 0, 100, 100, 100, 100, 100, 100)


def outcome(iid, counts, generation, bounds=V1, error=None):
    """构造一个抓取结果；generation=None 模拟不带代次的来源。"""
    ok = error is None
    snap = None
    if ok:
        snap = HistogramSnapshot(
            metric_name="http_request_duration_seconds",
            upper_bounds=bounds,
            cumulative=tuple(counts),
            sample_count=int(counts[-1]),
            process_generation=generation,
        )
    return FetchOutcome(
        instance_id=iid, ok=ok, snapshot=snap, generation=generation, error=error
    )


def b_zero(generation=1):
    return outcome("instance-b", ZEROS9, generation)


def make_store(fetcher, ids=("instance-a", "instance-b")):
    cfgs = [
        InstanceConfig(iid, f"http://example.invalid/{iid}", "m") for iid in ids
    ]
    return ScrapeStore(cfgs, timeout_seconds=1.0, fetcher=fetcher)


class SameLayoutRestartRegressionTest(unittest.IsolatedAsyncioTestCase):
    async def test_count_overflow_after_same_layout_restart_not_false_go(self):
        """核心回归：v1 同布局重启，新进程 120 个快请求超过旧基线 100。"""
        a_calls = {"n": 0}

        async def fetcher(client, cfg):
            if cfg.instance_id == "instance-b":
                return b_zero(1)
            a_calls["n"] += 1
            if a_calls["n"] == 1:
                # 重启前：旧进程第 1 代，100 个全部 <=100ms
                return outcome("instance-a", FAST100, generation=1)
            if a_calls["n"] == 2:
                # 同布局重启后（代次 2），已涌入 120 个 <=100ms 请求，
                # 计数 120 > 旧值 100：旧的回退检测完全失效。
                return outcome(
                    "instance-a",
                    (0, 0, 0, 120, 120, 120, 120, 120, 120),
                    generation=2,
                )
            # 重建基线后的新窗口：再增 20 个 <=100ms
            return outcome(
                "instance-a",
                (0, 0, 0, 140, 140, 140, 140, 140, 140),
                generation=2,
            )

        store = make_store(fetcher)

        r1 = await store.perform_scrape()
        self.assertTrue(r1.valid)
        # 首轮只建立基线，离线判定为证据不足
        self.assertEqual(
            evaluate(r1, threshold_seconds=0.1, target_ratio=0.95).status,
            INCONCLUSIVE,
        )

        # 值班员在原网页触发「保持原桶布局重启」，重启确认带回新代次
        store.note_restart("instance-a", generation=2)

        r_cross = await store.perform_scrape()
        self.assertFalse(r_cross.valid, r_cross.invalid_reason)
        a_state = next(s for s in r_cross.instances if s.instance_id == "instance-a")
        self.assertTrue(a_state.restarted)
        self.assertFalse(a_state.stale_snapshot)
        self.assertEqual(a_state.generation, 2)
        self.assertIn("跨过实例重启", r_cross.invalid_reason)
        self.assertIn("第 1 代", r_cross.invalid_reason)
        self.assertIn("第 2 代", r_cross.invalid_reason)

        # 误报场景下旧逻辑会在此轮算出 go（且桶差会大于总差，比例 >100%）；
        # 修复后必须是证据不足。
        verdict = evaluate(r_cross, 0.1, 0.95)
        self.assertEqual(verdict.status, INCONCLUSIVE)
        self.assertIn("跨过实例重启", verdict.reason)

        # 首份新代次快照已重建基线
        self.assertEqual(store.baseline_generation("instance-a"), 2)
        self.assertEqual(store._baselines["instance-a"].sample_count, 120)

        # 下一轮新窗口 +20 个全达标请求 -> 恢复正常判定并可放量
        r_recover = await store.perform_scrape()
        self.assertTrue(r_recover.valid, r_recover.invalid_reason)
        v = evaluate(r_recover, threshold_seconds=0.1, target_ratio=0.95)
        self.assertEqual(v.status, GO, v.reason)
        self.assertEqual(v.total_new, 20)
        self.assertAlmostEqual(v.lower_ratio, 1.0, places=6)


class RestartScrapeInterleavingTest(unittest.IsolatedAsyncioTestCase):
    async def test_late_old_snapshot_after_confirmation_is_discarded(self):
        """重启确认先于旧快照送达：当轮不足、基线不推进，随后重建恢复。"""
        entered = asyncio.Event()
        release_old = asyncio.Event()
        a_calls = {"n": 0}

        async def fetcher(client, cfg):
            if cfg.instance_id == "instance-b":
                return b_zero(1)
            a_calls["n"] += 1
            if a_calls["n"] == 1:
                return outcome("instance-a", FAST100, generation=1)
            # 第 2 次抓取在途：测试在此时登记重启确认，再放行旧代次快照
            entered.set()
            await asyncio.wait_for(release_old.wait(), timeout=5)
            return outcome("instance-a", FAST100, generation=1)

        store = make_store(fetcher)
        r_base = await store.perform_scrape()
        self.assertTrue(r_base.valid)
        self.assertEqual(store.baseline_generation("instance-a"), 1)

        task = asyncio.create_task(store.perform_scrape())
        await asyncio.wait_for(entered.wait(), timeout=5)
        # 重启确认（网页代理在重启接口返回后登记）
        store.note_restart("instance-a", generation=2)
        release_old.set()
        r_stale = await asyncio.wait_for(task, timeout=5)

        self.assertFalse(r_stale.valid)
        self.assertIn("旧进程第 1 代", r_stale.invalid_reason)
        self.assertIn("不推进基线", r_stale.invalid_reason)
        a = next(s for s in r_stale.instances if s.instance_id == "instance-a")
        self.assertTrue(a.restarted)
        self.assertTrue(a.stale_snapshot)
        self.assertEqual(a.generation, 1)
        # 旧快照绝不能推进基线
        self.assertEqual(store.baseline_generation("instance-a"), 1)
        self.assertEqual(store._baselines["instance-a"].sample_count, 100)
        # 该轮离线试算同样是证据不足
        self.assertEqual(
            evaluate(r_stale, 0.1, 0.95).status, INCONCLUSIVE
        )

        # 下一轮送达首份新进程快照（空注册表）-> 跨窗轮，重建基线
        async def new_gen_fetcher(client, cfg):
            if cfg.instance_id == "instance-b":
                return b_zero(1)
            return outcome("instance-a", ZEROS9, generation=2)

        store._fetcher = new_gen_fetcher
        r_new = await store.perform_scrape()
        self.assertFalse(r_new.valid)
        self.assertIn("跨过实例重启", r_new.invalid_reason)
        self.assertEqual(store.baseline_generation("instance-a"), 2)
        self.assertEqual(store._baselines["instance-a"].sample_count, 0)

        # 再来流量并抓取 -> 恢复判定
        async def traffic_fetcher(client, cfg):
            if cfg.instance_id == "instance-b":
                return b_zero(1)
            return outcome(
                "instance-a",
                (0, 0, 0, 20, 20, 20, 20, 20, 20),
                generation=2,
            )

        store._fetcher = traffic_fetcher
        r_ok = await store.perform_scrape()
        self.assertTrue(r_ok.valid, r_ok.invalid_reason)
        v = evaluate(r_ok, 0.1, 0.95)
        self.assertEqual(v.status, GO, v.reason)
        self.assertEqual(v.total_new, 20)

    async def test_new_generation_snapshot_during_flight_rebuilds_baseline(self):
        """抓取在途时重启确认到达，而响应已是新代次：当轮跨窗并重建。"""
        entered = asyncio.Event()
        release_new = asyncio.Event()

        async def fetcher(client, cfg):
            if cfg.instance_id == "instance-b":
                return b_zero(1)
            entered.set()
            await asyncio.wait_for(release_new.wait(), timeout=5)
            # 新进程第 2 代，30 个快请求
            return outcome(
                "instance-a",
                (0, 0, 0, 30, 30, 30, 30, 30, 30),
                generation=2,
            )

        store = make_store(fetcher)
        # 先建第 1 代基线
        store._baselines["instance-a"] = HistogramSnapshot(
            metric_name="m", upper_bounds=V1, cumulative=FAST100,
            sample_count=100, process_generation=1,
        )

        task = asyncio.create_task(store.perform_scrape())
        await asyncio.wait_for(entered.wait(), timeout=5)
        store.note_restart("instance-a", generation=2)
        release_new.set()
        r = await asyncio.wait_for(task, timeout=5)

        self.assertFalse(r.valid)
        a = next(s for s in r.instances if s.instance_id == "instance-a")
        self.assertTrue(a.restarted)
        self.assertFalse(a.stale_snapshot)
        self.assertEqual(a.generation, 2)
        self.assertEqual(store.baseline_generation("instance-a"), 2)
        self.assertEqual(store._baselines["instance-a"].sample_count, 30)


class FailureAndLegacyDetectionTest(unittest.IsolatedAsyncioTestCase):
    async def test_failed_fetch_keeps_baseline_then_recovers(self):
        calls = {"a": 0}

        async def fetcher(client, cfg):
            if cfg.instance_id == "instance-b":
                return b_zero(1)
            calls["a"] += 1
            if calls["a"] == 1:
                return outcome("instance-a", FAST100, generation=1)
            if calls["a"] == 2:
                return outcome("instance-a", None, generation=None,
                               error="抓取超时: boom")
            return outcome(
                "instance-a",
                (0, 0, 0, 110, 110, 110, 110, 110, 110),
                generation=1,
            )

        store = make_store(fetcher)
        r1 = await store.perform_scrape()
        self.assertTrue(r1.valid)

        r_fail = await store.perform_scrape()
        self.assertFalse(r_fail.valid)
        self.assertIn("抓取失败", r_fail.invalid_reason)
        # 失败不推进基线
        self.assertEqual(store._baselines["instance-a"].sample_count, 100)

        r_ok = await store.perform_scrape()
        self.assertTrue(r_ok.valid, r_ok.invalid_reason)
        # 窗口自然覆盖失败期间：110-100=10 个新增
        v = evaluate(r_ok, 0.1, 0.95)
        self.assertEqual(v.status, GO, v.reason)
        self.assertEqual(v.total_new, 10)

    async def test_legacy_rollback_and_bucket_change_without_generation(self):
        """无代次来源时，旧的计数回退/换桶保护仍然生效。"""
        calls = {"a": 0}

        async def fetcher(client, cfg):
            if cfg.instance_id == "instance-b":
                return b_zero(None)
            calls["a"] += 1
            if calls["a"] == 1:
                return outcome(
                    "instance-a", (5, 5, 5, 5, 5, 5, 5, 5, 5), generation=None
                )
            if calls["a"] == 2:
                # 计数回退
                return outcome(
                    "instance-a", (1, 1, 1, 1, 1, 1, 1, 1, 1), generation=None
                )
            # 换桶布局 v1 -> v2
            return outcome(
                "instance-a", (0, 1, 2, 3, 4, 5, 6, 6, 6),
                generation=None, bounds=V2,
            )

        store = make_store(fetcher)
        r1 = await store.perform_scrape()
        self.assertTrue(r1.valid)

        r_rollback = await store.perform_scrape()
        self.assertFalse(r_rollback.valid)
        self.assertIn("计数器回退", r_rollback.invalid_reason)
        self.assertEqual(store._baselines["instance-a"].sample_count, 1)

        r_buckets = await store.perform_scrape()
        self.assertFalse(r_buckets.valid)
        self.assertIn("分桶布局变化", r_buckets.invalid_reason)
        self.assertEqual(store._baselines["instance-a"].upper_bounds, V2)


class HistoricalRoundRecomputeTest(unittest.IsolatedAsyncioTestCase):
    async def test_pre_restart_valid_round_still_recomputable_after_restart(self):
        """重启前已完成的有效轮次自包含基线，重启后仍可离线试算。"""
        calls = {"a": 0}

        async def fetcher(client, cfg):
            if cfg.instance_id == "instance-b":
                return b_zero(1)
            calls["a"] += 1
            if calls["a"] == 1:
                return outcome("instance-a", ZEROS9, generation=1)
            if calls["a"] == 2:
                # 重启前的有效窗口：4 个 80ms + 4 个 300ms
                # v1: le0.1=4, le0.5=8, count=8
                return outcome(
                    "instance-a", (0, 0, 0, 4, 4, 8, 8, 8, 8), generation=1
                )
            # 重启 + 同布局大量快流量（后续轮次）
            return outcome(
                "instance-a", (0, 0, 0, 20, 20, 20, 20, 20, 20), generation=2
            )

        store = make_store(fetcher)
        await store.perform_scrape()  # r1 基线
        r_good = await store.perform_scrape()  # r2 重启前有效轮
        self.assertTrue(r_good.valid, r_good.invalid_reason)
        v_before = evaluate(r_good, 0.1, 0.5)
        self.assertEqual(v_before.status, GO)
        self.assertEqual(v_before.total_new, 8)

        store.note_restart("instance-a", 2)
        r_after = await store.perform_scrape()  # r3 跨重启轮
        self.assertFalse(r_after.valid)

        # 重启之后再试算旧轮次：结果不变，不回源
        v_again = evaluate(r_good, 0.1, 0.5)
        self.assertEqual(v_again.status, GO)
        self.assertEqual(v_again.total_new, 8)
        v_cross = evaluate(r_good, 0.3, 0.75)
        self.assertEqual(v_cross.status, INCONCLUSIVE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
