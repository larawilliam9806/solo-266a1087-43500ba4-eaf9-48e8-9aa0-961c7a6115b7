"""端到端自测。

启动两个真实 uvicorn 样例实例（v1/v2 两套分桶），核验页以 ASGI
进程内方式运行，覆盖：正常跨桶判定、换门槛离线试算、抓取超时、
抓取 500、实例重启/换桶、零新增流量；以及修复后的重点交错场景
（RestartInterleaveE2ETest）：

* 同布局重启且新进程计数迅速超过旧值 -> 不得误报可放量，
  重启轮证据不足、新代次快照重建基线、之后恢复；
* 抓取慢速在途时网页重启立即返回（不等抓取结束）；
* 重启确认后才送达的旧代次快照 -> 当轮证据不足且不推进基线；
* 超时挂起轮进行中重启同样立即返回，随后跨窗轮 + 恢复轮；
* 重启前的有效轮次在重启后仍可离线试算。

运行（依赖见 web/requirements.txt）：
    python -m unittest tests.test_e2e -v
"""

import asyncio
import os
import socket
import subprocess
import sys
import time
import unittest
from urllib.request import urlopen

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_ready(port: int, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    return
        except OSError as exc:
            last = exc
        time.sleep(0.25)
    raise RuntimeError(f"实例 :{port} 未就绪: {last}")


class E2ETest(unittest.IsolatedAsyncioTestCase):
    proc_a = None
    proc_b = None
    port_a = None
    port_b = None
    client = None

    @classmethod
    def setUpClass(cls):
        cls.port_a = _free_port()
        cls.port_b = _free_port()
        env_base = dict(os.environ)
        cls.proc_a = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn", "app:app",
                "--host", "127.0.0.1", "--port", str(cls.port_a),
            ],
            cwd=os.path.join(ROOT, "sample_instance"),
            env={**env_base, "INSTANCE_ID": "instance-a", "BUCKET_LAYOUT": "v1"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        cls.proc_b = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn", "app:app",
                "--host", "127.0.0.1", "--port", str(cls.port_b),
            ],
            cwd=os.path.join(ROOT, "sample_instance"),
            env={**env_base, "INSTANCE_ID": "instance-b", "BUCKET_LAYOUT": "v2"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        _wait_ready(cls.port_a)
        _wait_ready(cls.port_b)

        # 核验页指向这两个本地实例后再导入 app
        os.environ["INSTANCES"] = (
            f"instance-a:http://127.0.0.1:{cls.port_a},"
            f"instance-b:http://127.0.0.1:{cls.port_b}"
        )
        os.environ["SCRAPE_TIMEOUT_SECONDS"] = "1.5"

    @classmethod
    def tearDownClass(cls):
        for p in (cls.proc_a, cls.proc_b):
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5)
            if p and p.stdout is not None:
                p.stdout.close()

    async def asyncSetUp(self):
        import httpx
        from web.app import app

        self.transport = httpx.ASGITransport(app=app)
        self.client = httpx.AsyncClient(
            transport=self.transport, base_url="http://web"
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    async def _post(self, path, **body):
        r = await self.client.post(path, json=body)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    async def test_full_flow(self):
        # 1) 首轮抓取：只建立基线，无窗口可判
        r1 = await self._post("/api/scrape")
        self.assertTrue(r1["valid"], r1)

        # 2) 基线之后立刻再抓、且无流量 -> 证据不足（全站没有新增请求）
        r_idle = await self._post("/api/scrape")
        v_idle = await self._post(
            "/api/evaluate",
            round_id=r_idle["round_id"],
            threshold_ms=200,
            target_percent=95,
        )
        self.assertEqual(v_idle["status"], "inconclusive")
        self.assertIn("没有新增请求", v_idle["reason"])

        # 3) 制造跨桶流量：每实例 4 个 80ms + 4 个 300ms
        for iid in ("instance-a", "instance-b"):
            for delay in (80, 300):
                await self._post(
                    "/api/sample-request",
                    instance_id=iid,
                    count=4,
                    latency_ms=delay,
                )

        # 4) 再抓一轮，两实例均采齐
        r2 = await self._post("/api/scrape")
        self.assertTrue(r2["valid"], r2)
        self.assertEqual(
            [i["instance_id"] for i in r2["instances"]],
            ["instance-a", "instance-b"],
        )

        # 5) 门槛 100ms（同时是 v1 的桶边界 0.1，也是 v2 的桶边界 0.1）
        #    每实例 8 个请求中 4 个 <=100ms，全站精确比例 50%
        v50 = await self._post(
            "/api/evaluate",
            round_id=r2["round_id"],
            threshold_ms=100,
            target_percent=50,
        )
        self.assertEqual(v50["status"], "go", v50["reason"])
        self.assertEqual(v50["total_new"], 16)
        self.assertAlmostEqual(v50["lower_ratio"], 0.5, places=6)
        self.assertAlmostEqual(v50["upper_ratio"], 0.5, places=6)
        self.assertEqual(sum(p["delta_total"] for p in v50["per_instance"]), 16)

        # 6) 门槛落在桶间隙 300ms：v1 边界 0.25/0.5，v2 边界 0.2/0.4
        #    每实例：必然达标 4（80ms），可能达标 8（含 300ms）
        #    全站区间 [50%, 100%]；目标 75% 落在区间内 -> 证据不足（跨桶判定）
        v_cross = await self._post(
            "/api/evaluate",
            round_id=r2["round_id"],
            threshold_ms=300,
            target_percent=75,
        )
        self.assertEqual(v_cross["status"], "inconclusive", v_cross["reason"])
        self.assertAlmostEqual(v_cross["lower_ratio"], 0.5, places=6)
        self.assertAlmostEqual(v_cross["upper_ratio"], 1.0, places=6)
        # 同一目标下，把门槛放宽到 500ms（两边界之上）-> 精确 100% -> 可放量
        v_loose = await self._post(
            "/api/evaluate",
            round_id=r2["round_id"],
            threshold_ms=500,
            target_percent=75,
        )
        self.assertEqual(v_loose["status"], "go", v_loose["reason"])
        # 门槛收紧到 10ms：上界 0 < 目标 -> 暂停
        v_tight = await self._post(
            "/api/evaluate",
            round_id=r2["round_id"],
            threshold_ms=10,
            target_percent=50,
        )
        self.assertEqual(v_tight["status"], "pause", v_tight["reason"])

        # 7) 换门槛试算不产生新抓取：轮次数保持不变
        rounds_before = (await self.client.get("/api/rounds")).json()
        n_before = len(rounds_before["rounds"])
        for t in (20, 60, 150, 250, 900):
            await self._post(
                "/api/evaluate",
                round_id=r2["round_id"],
                threshold_ms=t,
                target_percent=80,
            )
        rounds_after = (await self.client.get("/api/rounds")).json()
        self.assertEqual(len(rounds_after["rounds"]), n_before)

        # 8) 模拟抓取超时：下一轮整轮证据不足，且不影响对历史采齐轮次复算
        await self._post(
            "/api/control/timeout",
            instance_id="instance-a",
            mode="timeout",
            count=1,
        )
        r_to = await self._post("/api/scrape")
        self.assertFalse(r_to["valid"])
        self.assertIn("超时", r_to["invalid_reason"])
        v_old = await self._post(
            "/api/evaluate",
            round_id=r2["round_id"],
            threshold_ms=100,
            target_percent=50,
        )
        self.assertEqual(v_old["status"], "go")  # 历史轮次仍可试算

        # 故障消耗后自动恢复：下一轮重新采齐（基线已跨过失败窗口推进）
        r_ok = await self._post("/api/scrape")
        self.assertTrue(r_ok, r_ok)

        # 9) 模拟抓取 500
        await self._post(
            "/api/control/timeout",
            instance_id="instance-b",
            mode="error500",
            count=1,
        )
        r_500 = await self._post("/api/scrape")
        self.assertFalse(r_500["valid"])
        self.assertIn("500", r_500["invalid_reason"])

        # 10) 实例重启 + 换分桶布局：检测为重启，证据不足
        await self._post(
            "/api/control/restart",
            instance_id="instance-b",
            bucket_layout="v1",
        )
        r_restart = await self._post("/api/scrape")
        self.assertFalse(r_restart["valid"])
        self.assertIn("重启", r_restart["invalid_reason"])

        # 11) 重启后新一轮只建立基线；再来流量+抓取后恢复正常判定
        r_base = await self._post("/api/scrape")
        self.assertTrue(r_base["valid"], r_base)
        await self._post(
            "/api/sample-request",
            instance_id="instance-b",
            count=2,
            latency_ms=80,
        )
        r_recover = await self._post("/api/scrape")
        self.assertTrue(r_recover["valid"], r_recover)
        v_recover = await self._post(
            "/api/evaluate",
            round_id=r_recover["round_id"],
            threshold_ms=100,
            target_percent=50,
        )
        # B 新增 2 个全达标；A 无新增 -> 全站比例仍由 B 决定
        self.assertEqual(v_recover["total_new"], 2)
        self.assertEqual(v_recover["status"], "go", v_recover["reason"])

    async def test_sampler_start_stop(self):
        s = await self._post("/api/sampler/start", interval_seconds=1)
        self.assertTrue(s["running"])
        await asyncio.sleep(2.2)
        s = (await self.client.get("/api/sampler")).json()
        self.assertTrue(s["running"])
        rounds = (await self.client.get("/api/rounds")).json()
        self.assertGreaterEqual(len(rounds["rounds"]), 1)
        s = await self._post("/api/sampler/stop")
        self.assertFalse(s["running"])


class RestartInterleaveE2ETest(unittest.IsolatedAsyncioTestCase):
    """独立的一套实例 + 独立 ScrapeStore/app，专测重启与抓取交错。

    每个测试方法使用全新的 store/app（通过 create_app 注入），
    但类级两个 uvicorn 进程在方法间共享——样例实例的进程代次与
    计数会单调变化，因此断言一律基于「重启前后代次 +1」与轮次
    自身数据，不假设起始代次/计数。
    """

    proc_a = None
    proc_b = None
    port_a = None
    port_b = None
    log_a = None
    log_b = None
    client = None
    direct = None
    store = None

    @classmethod
    def setUpClass(cls):
        cls.port_a = _free_port()
        cls.port_b = _free_port()
        env_base = dict(os.environ)
        log_dir = "/tmp"
        cls.log_a = open(os.path.join(log_dir, "e2e-interleave-a.log"), "wb")
        cls.log_b = open(os.path.join(log_dir, "e2e-interleave-b.log"), "wb")
        cls.proc_a = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn", "app:app",
                "--host", "127.0.0.1", "--port", str(cls.port_a),
            ],
            cwd=os.path.join(ROOT, "sample_instance"),
            env={
                **env_base,
                "INSTANCE_ID": "instance-a",
                "BUCKET_LAYOUT": "v1",
                "SLOW_METRICS_DELAY_SECONDS": "1.2",
            },
            stdout=cls.log_a,
            stderr=subprocess.STDOUT,
        )
        cls.proc_b = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn", "app:app",
                "--host", "127.0.0.1", "--port", str(cls.port_b),
            ],
            cwd=os.path.join(ROOT, "sample_instance"),
            env={**env_base, "INSTANCE_ID": "instance-b", "BUCKET_LAYOUT": "v2"},
            stdout=cls.log_b,
            stderr=subprocess.STDOUT,
        )
        _wait_ready(cls.port_a)
        _wait_ready(cls.port_b)

    @classmethod
    def tearDownClass(cls):
        for p in (cls.proc_a, cls.proc_b):
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5)
        for f in (cls.log_a, cls.log_b):
            if f is not None:
                f.close()

    async def asyncSetUp(self):
        import httpx
        from web.app import create_app
        from web.scraper import InstanceConfig, ScrapeStore

        cfgs = [
            InstanceConfig(
                "instance-a",
                f"http://127.0.0.1:{self.port_a}",
                "http_request_duration_seconds",
            ),
            InstanceConfig(
                "instance-b",
                f"http://127.0.0.1:{self.port_b}",
                "http_request_duration_seconds",
            ),
        ]
        # 慢送达故障延迟 1.5s，抓取超时给到 3s 以保证旧快照能被收到
        self.store = ScrapeStore(cfgs, timeout_seconds=3.0)
        app = create_app(self.store)
        self.transport = httpx.ASGITransport(app=app)
        self.client = httpx.AsyncClient(
            transport=self.transport, base_url="http://web"
        )
        self.direct = httpx.AsyncClient(timeout=5.0)

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.direct.aclose()

    async def _post(self, path, **body):
        r = await self.client.post(path, json=body)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    async def _instance_state(self, port):
        r = await self.direct.get(f"http://127.0.0.1:{port}/control/state")
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    async def _wait_metrics_in_flight(self, port, timeout=5.0):
        """轮询样例实例状态，直到有 /metrics 请求在途（故障处理已开始）。"""
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            try:
                state = await self._instance_state(port)
                last = state
                if state.get("metrics_in_flight", 0) >= 1:
                    return state
            except Exception as exc:  # 启动/连接抖动
                last = exc
            await asyncio.sleep(0.05)
        raise RuntimeError(f"等待 /metrics 在途超时: {last!r}")

    async def test_same_layout_restart_count_overflow_does_not_false_go(self):
        # 1) 新存储的首轮：建立当前代次基线
        r1 = await self._post("/api/scrape")
        self.assertTrue(r1["valid"], r1)

        # 2) 重启前完成一个有效窗口：A 上 4×80ms + 4×300ms
        await self._post(
            "/api/sample-request", instance_id="instance-a",
            count=4, latency_ms=80,
        )
        await self._post(
            "/api/sample-request", instance_id="instance-a",
            count=4, latency_ms=300,
        )
        r_good = await self._post("/api/scrape")
        self.assertTrue(r_good["valid"], r_good)
        v_good = await self._post(
            "/api/evaluate", round_id=r_good["round_id"],
            threshold_ms=100, target_percent=50,
        )
        self.assertEqual(v_good["status"], "go", v_good["reason"])
        self.assertEqual(v_good["total_new"], 8)

        # 3) 沿用 v1 布局重启 A（不传 bucket_layout），随后立刻灌入
        #    20 个 80ms 快请求——新进程计数很快超过旧基线计数。
        before = await self._instance_state(self.port_a)
        restart = await self._post(
            "/api/control/restart", instance_id="instance-a"
        )
        self.assertEqual(restart["layout"], "v1")  # 沿用原分桶
        self.assertEqual(restart["generation"], before["generation"] + 1)
        new_gen = restart["generation"]

        await self._post(
            "/api/sample-request", instance_id="instance-a",
            count=20, latency_ms=80,
        )
        r_cross = await self._post("/api/scrape")
        self.assertFalse(r_cross["valid"], r_cross)
        self.assertIn("跨过实例重启", r_cross["invalid_reason"])
        a = next(i for i in r_cross["instances"] if i["instance_id"] == "instance-a")
        self.assertTrue(a["ok"])
        self.assertTrue(a["restarted"])
        self.assertFalse(a["stale_snapshot"])
        self.assertEqual(a["generation"], new_gen)

        # 修复前此轮会被误判可放量（甚至比例 >100%）；现在必须证据不足
        v_cross = await self._post(
            "/api/evaluate", round_id=r_cross["round_id"],
            threshold_ms=100, target_percent=95,
        )
        self.assertEqual(v_cross["status"], "inconclusive")

        # 重启前的有效轮次不受影响，仍可离线试算
        v_old = await self._post(
            "/api/evaluate", round_id=r_good["round_id"],
            threshold_ms=100, target_percent=50,
        )
        self.assertEqual(v_old["status"], "go", v_old["reason"])
        self.assertEqual(v_old["total_new"], 8)

        # 4) 首份新代次快照已重建基线：无流量的下一轮采齐
        r_base = await self._post("/api/scrape")
        self.assertTrue(r_base["valid"], r_base)

        # 5) 新窗口 +10 个全达标请求 -> 判定恢复为可放量
        await self._post(
            "/api/sample-request", instance_id="instance-a",
            count=10, latency_ms=80,
        )
        r_recover = await self._post("/api/scrape")
        self.assertTrue(r_recover["valid"], r_recover)
        v_recover = await self._post(
            "/api/evaluate", round_id=r_recover["round_id"],
            threshold_ms=100, target_percent=95,
        )
        self.assertEqual(v_recover["status"], "go", v_recover["reason"])
        self.assertEqual(v_recover["total_new"], 10)
        self.assertAlmostEqual(v_recover["lower_ratio"], 1.0, places=6)

    async def test_restart_during_slow_scrape_late_old_snapshot_discarded(self):
        # 基线轮
        r0 = await self._post("/api/scrape")
        self.assertTrue(r0["valid"], r0)
        gen_before = (await self._instance_state(self.port_a))["generation"]

        # A 的下一次 /metrics 慢速送达（1.5s 后返回快照）
        await self._post(
            "/api/control/timeout",
            instance_id="instance-a", mode="slow", count=1, delay_ms=1500,
        )

        # 抓取轮在途
        scrape_task = asyncio.create_task(self.client.post("/api/scrape"))
        await self._wait_metrics_in_flight(self.port_a)

        # 值班员在原网页重启 A：必须立即返回，不等 1.5s 的慢速响应
        t0 = time.monotonic()
        restart = await self._post(
            "/api/control/restart", instance_id="instance-a"
        )
        restart_elapsed = time.monotonic() - t0
        self.assertLess(
            restart_elapsed, 1.0,
            f"重启被在途抓取阻塞，耗时 {restart_elapsed:.2f}s",
        )
        self.assertEqual(restart["generation"], gen_before + 1)
        new_gen = restart["generation"]

        resp = await asyncio.wait_for(scrape_task, timeout=10)
        self.assertEqual(resp.status_code, 200, resp.text)
        r_stale = resp.json()

        # 慢速请求用的是重启前捕获的旧注册表/旧代次 -> 迟到旧快照
        self.assertFalse(r_stale["valid"], r_stale)
        self.assertIn("旧进程", r_stale["invalid_reason"])
        self.assertIn("不推进基线", r_stale["invalid_reason"])
        a = next(i for i in r_stale["instances"] if i["instance_id"] == "instance-a")
        self.assertTrue(a["restarted"])
        self.assertTrue(a["stale_snapshot"])
        self.assertEqual(a["generation"], gen_before)
        # 基线仍停留在重启前的代次
        self.assertEqual(
            self.store.baseline_generation("instance-a"), gen_before
        )

        # 下一轮收到首份新代次快照 -> 跨窗轮并重建基线
        r_new = await self._post("/api/scrape")
        self.assertFalse(r_new["valid"], r_new)
        self.assertIn("跨过实例重启", r_new["invalid_reason"])
        self.assertEqual(
            self.store.baseline_generation("instance-a"), new_gen
        )

        # 之后流量 + 抓取，判定恢复
        await self._post(
            "/api/sample-request", instance_id="instance-a",
            count=10, latency_ms=80,
        )
        r_ok = await self._post("/api/scrape")
        self.assertTrue(r_ok["valid"], r_ok)
        v = await self._post(
            "/api/evaluate", round_id=r_ok["round_id"],
            threshold_ms=100, target_percent=95,
        )
        self.assertEqual(v["status"], "go", v["reason"])
        self.assertEqual(v["total_new"], 10)

    async def test_restart_while_timeout_hang_returns_without_waiting(self):
        # 基线轮
        r0 = await self._post("/api/scrape")
        self.assertTrue(r0["valid"], r0)
        gen_before = (await self._instance_state(self.port_a))["generation"]

        # A 的下一次 /metrics 模拟超时挂起（等客户端断开）
        await self._post(
            "/api/control/timeout",
            instance_id="instance-a", mode="timeout", count=1,
        )
        scrape_task = asyncio.create_task(self.client.post("/api/scrape"))
        await self._wait_metrics_in_flight(self.port_a)

        # 网页重启不应等待抓取超时（store 超时 3s）
        t0 = time.monotonic()
        restart = await self._post(
            "/api/control/restart", instance_id="instance-a"
        )
        restart_elapsed = time.monotonic() - t0
        self.assertLess(
            restart_elapsed, 1.0,
            f"重启被卡住的抓取阻塞，耗时 {restart_elapsed:.2f}s",
        )
        self.assertEqual(restart["generation"], gen_before + 1)
        new_gen = restart["generation"]

        resp = await asyncio.wait_for(scrape_task, timeout=10)
        self.assertEqual(resp.status_code, 200, resp.text)
        r_hang = resp.json()
        self.assertFalse(r_hang["valid"], r_hang)
        self.assertIn("超时", r_hang["invalid_reason"])

        # 超时轮中 A 抓取失败，基线不动；重启后的首轮是跨窗重建轮
        r_cross = await self._post("/api/scrape")
        self.assertFalse(r_cross["valid"], r_cross)
        self.assertIn("跨过实例重启", r_cross["invalid_reason"])
        self.assertEqual(
            self.store.baseline_generation("instance-a"), new_gen
        )

        # 再下一轮采齐，加流量后恢复判定
        r_base = await self._post("/api/scrape")
        self.assertTrue(r_base["valid"], r_base)
        await self._post(
            "/api/sample-request", instance_id="instance-a",
            count=5, latency_ms=80,
        )
        r_ok = await self._post("/api/scrape")
        self.assertTrue(r_ok["valid"], r_ok)
        v = await self._post(
            "/api/evaluate", round_id=r_ok["round_id"],
            threshold_ms=100, target_percent=95,
        )
        self.assertEqual(v["status"], "go", v["reason"])
        self.assertEqual(v["total_new"], 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
