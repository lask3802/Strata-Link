"""Unit tests for stage_yield_watchdog.py co-tenant GPU yield & auto-restore state machine."""
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import stage_yield_watchdog as wd  # noqa: E402


class StageYieldWatchdogTests(unittest.TestCase):
    def test_unloaded_server_stays_asleep_even_with_restore_or_yield_pending(self):
        for mode in ("dual", "single"):
            state = wd.WatchdogState(mode=mode, pending_yield=True, idle_since=0)
            self.assertEqual(wd.step_once(
                state, wd.WatchdogConfig(), 1000, get_topology=lambda: (200, {"mode": mode, "loaded": False}),
                probe_gpu=self.fail, start_worker=self.fail, stop_worker=self.fail, set_topology=self.fail), "none")
            self.assertFalse(state.pending_yield)
            self.assertIsNone(state.idle_since)

    def test_topology_outage_preserves_emergency_yield_and_blocks_restore(self):
        state = wd.WatchdogState()
        stops = []
        for tick, (get, post) in enumerate([(0, 409), (503, 0), (200, 200)]):
            action = wd.step_once(state, wd.WatchdogConfig(), tick, get_topology=lambda: (get, {"mode": "dual"}),
                                  probe_gpu=lambda: {"other_sm_pct": int(tick == 0)}, start_worker=self.fail,
                                  stop_worker=lambda: stops.append(tick), set_topology=lambda *a, **kw: post)
            self.assertEqual(action, "yielded" if tick == 2 else "yield_pending")
            self.assertEqual(state.pending_yield, tick != 2)
        self.assertEqual((stops, state.mode), ([0], "single"))
        state.idle_since = 3
        self.assertEqual(wd.step_once(state, wd.WatchdogConfig(), 1000, get_topology=lambda: (0, {}),
                                     probe_gpu=dict, start_worker=self.fail, stop_worker=self.fail,
                                     set_topology=self.fail), "none")

    def test_yield_on_vram_spike_and_restore_after_cooldown(self):
        cfg = wd.WatchdogConfig(baseline_vram_mib=504, vram_spike_mib=200, sm_threshold_pct=1,
                                min_free_mib=1200, cooldown_s=60.0)
        state = wd.WatchdogState(mode="dual")
        events = []
        snap = {"other_vram_mib": 504, "other_sm_pct": 0, "gpus": [{"free_mib": 2600}]}
        busy_flag = [False]

        def stop_w():
            events.append("stop_worker")

        def start_w():
            events.append("start_worker")
            return True

        def set_topo(mode, reason="", wait_s=0.0):
            events.append(("topology", mode))
            return 200

        # 1. Idle in dual -> no action
        self.assertEqual(wd.step_once(state, cfg, 0.0, probe_gpu=lambda: snap, stop_worker=stop_w,
                                      start_worker=start_w, set_topology=set_topo), "none")
        self.assertEqual(events, [])

        # 2. Halpas spikes VRAM 504 -> 930 MiB -> stop_worker FIRST, then topology=single
        snap = {"other_vram_mib": 930, "other_sm_pct": 20, "gpus": [{"free_mib": 2200}]}
        self.assertEqual(wd.step_once(state, cfg, 10.0, probe_gpu=lambda: snap, stop_worker=stop_w,
                                      start_worker=start_w, set_topology=set_topo), "yielded")
        self.assertEqual(events, ["stop_worker", ("topology", "single")])
        self.assertEqual(state.mode, "single")
        self.assertEqual(state.yield_count, 1)

        # 3. Halpas still busy -> idle_since stays None
        self.assertEqual(wd.step_once(state, cfg, 30.0, probe_gpu=lambda: snap, stop_worker=stop_w,
                                      start_worker=start_w, set_topology=set_topo), "none")
        self.assertIsNone(state.idle_since)

        # 4. Halpas becomes idle at t=100 -> cooldown starts, does NOT restore at t=130
        snap = {"other_vram_mib": 504, "other_sm_pct": 0, "gpus": [{"free_mib": 9360}]}
        self.assertEqual(wd.step_once(state, cfg, 100.0, probe_gpu=lambda: snap, stop_worker=stop_w,
                                      start_worker=start_w, set_topology=set_topo), "none")
        self.assertEqual(state.idle_since, 100.0)
        self.assertEqual(wd.step_once(state, cfg, 130.0, probe_gpu=lambda: snap, stop_worker=stop_w,
                                      start_worker=start_w, set_topology=set_topo), "none")

        # 5. Cooldown elapsed at t=161, but server is currently serving a request -> defer_busy
        busy_flag[0] = True
        self.assertEqual(wd.step_once(state, cfg, 161.0, probe_gpu=lambda: snap, stop_worker=stop_w,
                                      start_worker=start_w, set_topology=set_topo,
                                      server_busy=lambda: busy_flag[0]), "defer_busy")
        self.assertEqual(state.mode, "single")

        # 6. Server idle at t=165 -> starts worker and restores dual
        busy_flag[0] = False
        self.assertEqual(wd.step_once(state, cfg, 165.0, probe_gpu=lambda: snap, stop_worker=stop_w,
                                      start_worker=start_w, set_topology=set_topo,
                                      server_busy=lambda: busy_flag[0]), "restored")
        self.assertEqual(state.mode, "dual")
        self.assertEqual(state.restore_count, 1)
        self.assertEqual(events[-2:], ["start_worker", ("topology", "dual")])

    def test_race_409_stops_worker_cleanly(self):
        cfg = wd.WatchdogConfig(baseline_vram_mib=504, cooldown_s=10.0)
        state = wd.WatchdogState(mode="single", idle_since=0.0)
        events = []
        snap = {"other_vram_mib": 504, "other_sm_pct": 0, "gpus": [{"free_mib": 9360}]}
        act = wd.step_once(
            state, cfg, 20.0, probe_gpu=lambda: snap,
            stop_worker=lambda: events.append("stop_worker"),
            start_worker=lambda: (events.append("start_worker"), True)[1],
            set_topology=lambda m, reason="", wait_s=0.0: 409,
        )
        self.assertEqual(act, "defer_busy")
        self.assertEqual(state.mode, "single")
        self.assertEqual(events, ["start_worker", "stop_worker"])

    def test_syncs_server_auto_failover_mode_every_tick_and_restores_dual(self):
        """Opus #3 / RF-5: Watchdog reads GET /topology every tick; if server auto-failed over to single, restore dual."""
        cfg = wd.WatchdogConfig(baseline_vram_mib=504, cooldown_s=30.0)
        state = wd.WatchdogState(mode="dual")
        server_mode = ["single"]   # server already auto-failed over without watchdog
        events = []
        snap = {"other_vram_mib": 504, "other_sm_pct": 0, "gpus": [{"free_mib": 9360}]}

        def get_topo():
            return 200, {"mode": server_mode[0]}

        def set_topo(m, reason="", wait_s=0.0):
            events.append(("topology", m))
            server_mode[0] = m
            return 200

        # Tick 1 at t=10: syncs mode dual -> single and starts idle cooldown
        act1 = wd.step_once(
            state, cfg, 10.0, probe_gpu=lambda: snap,
            stop_worker=lambda: events.append("stop_worker"),
            start_worker=lambda: (events.append("start_worker"), True)[1],
            set_topology=set_topo, get_topology=get_topo,
        )
        self.assertEqual(act1, "none")
        self.assertEqual(state.mode, "single")
        self.assertEqual(state.idle_since, 10.0)

        # Tick 2 at t=45 (past cooldown): restarts worker and restores dual!
        act2 = wd.step_once(
            state, cfg, 45.0, probe_gpu=lambda: snap,
            stop_worker=lambda: events.append("stop_worker"),
            start_worker=lambda: (events.append("start_worker"), True)[1],
            set_topology=set_topo, get_topology=get_topo,
        )
        self.assertEqual(act2, "restored")
        self.assertEqual(state.mode, "dual")
        self.assertEqual(events, ["start_worker", ("topology", "dual")])

    def test_yield_checks_set_topology_code_and_retries_until_200(self):
        """Opus #3 / RF-5: If POST /topology single returns 409 during yield, keep retrying until 200."""
        cfg = wd.WatchdogConfig(baseline_vram_mib=504, vram_spike_mib=200, cooldown_s=60.0)
        state = wd.WatchdogState(mode="dual")
        events = []
        codes = [409, 200]
        snap_busy = {"other_vram_mib": 1200, "other_sm_pct": 50, "gpus": [{"free_mib": 1000}]}

        def set_topo(m, reason="", wait_s=0.0):
            c = codes.pop(0)
            events.append(("topology", m, c))
            return c

        # Tick 1: Halpas spikes -> worker stopped immediately, but server returns 409 (busy request)
        act1 = wd.step_once(
            state, cfg, 10.0, probe_gpu=lambda: snap_busy,
            stop_worker=lambda: events.append("stop_worker"),
            start_worker=lambda: True, set_topology=set_topo,
        )
        self.assertEqual(act1, "yield_pending")
        self.assertEqual(state.mode, "dual")   # NOT falsely marked single!
        self.assertTrue(state.pending_yield)

        # Tick 2: Even if Halpas spike subsided, pending_yield must finish switching server to single!
        snap_idle = {"other_vram_mib": 504, "other_sm_pct": 0, "gpus": [{"free_mib": 9360}]}
        act2 = wd.step_once(
            state, cfg, 12.0, probe_gpu=lambda: snap_idle,
            stop_worker=lambda: events.append("stop_worker"),
            start_worker=lambda: True, set_topology=set_topo,
        )
        self.assertEqual(act2, "yielded")
        self.assertEqual(state.mode, "single")
        self.assertFalse(state.pending_yield)
        self.assertEqual(events, ["stop_worker", ("topology", "single", 409), ("topology", "single", 200)])

    def test_restore_409_applies_backoff_no_thrash(self):
        """Opus #6: After restore 409, watchdog must back off instead of thrashing start_worker every tick."""
        cfg = wd.WatchdogConfig(baseline_vram_mib=504, cooldown_s=10.0, retry_backoff_s=30.0)
        state = wd.WatchdogState(mode="single", idle_since=0.0)
        starts = []
        snap = {"other_vram_mib": 504, "other_sm_pct": 0, "gpus": [{"free_mib": 9360}]}

        act1 = wd.step_once(
            state, cfg, 20.0, probe_gpu=lambda: snap,
            stop_worker=lambda: None,
            start_worker=lambda: (starts.append(20.0), True)[1],
            set_topology=lambda m, reason="", wait_s=0.0: 409,
        )
        self.assertEqual(act1, "defer_busy")
        self.assertEqual(len(starts), 1)

        # Immediately following tick at t=21 and t=40 must NOT restart worker during 30s backoff!
        for t in (21.0, 40.0):
            act = wd.step_once(
                state, cfg, t, probe_gpu=lambda: snap,
                stop_worker=lambda: None,
                start_worker=lambda: (starts.append(t), True)[1],
                set_topology=lambda m, reason="", wait_s=0.0: 200,
            )
            self.assertEqual(act, "none")
        self.assertEqual(len(starts), 1)

        # After backoff expires at t=51 -> restores cleanly
        act3 = wd.step_once(
            state, cfg, 51.0, probe_gpu=lambda: snap,
            stop_worker=lambda: None,
            start_worker=lambda: (starts.append(51.0), True)[1],
            set_topology=lambda m, reason="", wait_s=0.0: 200,
        )
        self.assertEqual(act3, "restored")
        self.assertEqual(len(starts), 2)

    def test_restore_aborts_if_cotenant_wakes_during_worker_start_no_oom(self):
        """RF-5 #3: Re-probe GPU after start_worker() before POST /topology dual; abort & stop if co-tenant woke up."""
        cfg = wd.WatchdogConfig(baseline_vram_mib=504, vram_spike_mib=200, cooldown_s=10.0)
        state = wd.WatchdogState(mode="single", idle_since=0.0)
        events = []
        snaps = [
            {"other_vram_mib": 504, "other_sm_pct": 0, "gpus": [{"free_mib": 9360}]},    # pre-start probe: idle
            {"other_vram_mib": 2400, "other_sm_pct": 65, "gpus": [{"free_mib": 1200}]},  # post-start probe: Halpas woke!
        ]

        act = wd.step_once(
            state, cfg, 20.0,
            probe_gpu=lambda: snaps.pop(0),
            stop_worker=lambda: events.append("stop_worker"),
            start_worker=lambda: (events.append("start_worker"), True)[1],
            set_topology=lambda m, reason="", wait_s=0.0: (events.append(("topology", m)), 200)[1],
        )
        self.assertEqual(act, "yielded")
        self.assertEqual(state.mode, "single")
        self.assertIsNone(state.idle_since)
        # Must stop worker immediately and NEVER call set_topology("dual")!
        self.assertEqual(events, ["start_worker", "stop_worker"])

    def test_stage_node_gpu_processes_includes_pmon_non_compute_sm(self):
        """RF-5 #4: stage_node.gpu_processes must include pmon-only Graphics/C+G PIDs with SM>0."""
        from unittest import mock
        import stage_node

        pmon_out = (
            "# gpu        pid  type    sm    mem    enc    dec    command\n"
            "# Idx          #   C/G     %      %      %      %    name\n"
            "    0       7777     G    45     12      0      0    halpas-gfx\n"
            "    0       8888     C    10     20      0      0    strata\n"
        )
        compute_out = "8888, /opt/strata/strata, 5800\n"

        class FakeProc:
            def __init__(self, stdout):
                self.stdout = stdout

        def fake_run(cmd, **kw):
            if "pmon" in cmd:
                return FakeProc(pmon_out)
            return FakeProc(compute_out)

        with mock.patch("shutil.which", return_value="/usr/bin/nvidia-smi"), \
             mock.patch("subprocess.run", side_effect=fake_run):
            info = stage_node.gpu_processes(exclude_pids={8888})
        self.assertEqual(info["other_sm_pct"], 45)
        pids = [p["pid"] for p in info["processes"]]
        self.assertIn(7777, pids)

    def test_main_uses_stage_node_https_opener_and_force_stop_on_yield(self):
        """main(--once) must talk to stage_node via stage_node.https_opener (not nonexistent http_json)
        and send force=True on yield /stop for <1s VRAM release."""
        import io
        import json
        from unittest import mock
        import stage_node

        node_calls = []

        class FakeResp(io.BytesIO):
            def __init__(self, obj, status=200):
                super().__init__(json.dumps(obj).encode("utf-8"))
                self.status = status

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class FakeOpener:
            def open(self, req, timeout=None):
                url = req.full_url if hasattr(req, "full_url") else str(req)
                body = json.loads(req.data.decode("utf-8")) if getattr(req, "data", None) else None
                node_calls.append((url, body))
                if url.endswith("/gpu"):
                    return FakeResp({"ok": True, "other_vram_mib": 1200, "other_sm_pct": 40,
                                     "gpus": [{"free_mib": 1000}]})
                if url.endswith("/stop"):
                    return FakeResp({"ok": True, "stopped": [7842]})
                raise AssertionError(f"unexpected node url {url}")

        srv_calls = []

        def fake_http_json(url, *, method="GET", payload=None, api_key=None, timeout=30.0):
            srv_calls.append((method, url, payload))
            if method == "GET" and url.endswith("/topology"):
                return 200, {"mode": "dual", "loaded": True}
            if method == "POST" and url.endswith("/topology"):
                return 200, {"ok": True, "mode": payload["mode"]}
            raise AssertionError(f"unexpected server call {method} {url}")

        with mock.patch.object(stage_node, "tls_context", return_value=object()), \
             mock.patch.object(stage_node, "https_opener", return_value=FakeOpener()), \
             mock.patch.object(wd, "_http_json", side_effect=fake_http_json):
            rc = wd.main([
                "--node-url", "https://192.0.2.2:7845",
                "--tls-dir", "/tmp/fake-tls",
                "--server-url", "http://127.0.0.1:8080",
                "--worker-port", "7842",
                "--once",
            ])
        self.assertEqual(rc, 0)
        self.assertTrue(any(u.endswith("/gpu") for u, _ in node_calls), node_calls)
        stop_calls = [(u, b) for u, b in node_calls if u.endswith("/stop")]
        self.assertEqual(len(stop_calls), 1, node_calls)
        self.assertEqual(stop_calls[0][1], {"port": 7842, "force": True})
        self.assertTrue(any(m == "POST" and p["mode"] == "single" for m, _, p in srv_calls), srv_calls)

    def test_stage_node_stop_force_kills_immediately(self):
        """stage_node.Workers.stop(port, force=True) must SIGKILL immediately instead of waiting STOP_TIMEOUT_S."""
        import stage_node

        class StubProc:
            def __init__(self):
                self.actions = []
                self.alive = True

            def poll(self):
                return None if self.alive else -9

            def terminate(self):
                self.actions.append("terminate")

            def kill(self):
                self.actions.append("kill")
                self.alive = False

            def wait(self, timeout=None):
                self.actions.append(("wait", timeout))
                return -9

        w = stage_node.Workers({"bind": "127.0.0.1", "log_dir": "/tmp"})
        p_force = StubProc()
        p_grace = StubProc()
        w.procs[7842] = p_force
        w.procs[7843] = p_grace

        self.assertEqual(w.stop(7842, force=True), [7842])
        self.assertEqual(p_force.actions[0], "kill")
        self.assertNotIn("terminate", p_force.actions)

        self.assertEqual(w.stop(7843), [7843])
        self.assertEqual(p_grace.actions[0], "terminate")

    def test_r2_1_single_mode_busy_stops_surviving_worker(self):
        """R2-1: If the server auto-failed over to single while the remote worker is still alive on GPU,
        seeing co-tenant activity in single mode must still call stop_worker() so the co-tenant cannot OOM."""
        cfg = wd.WatchdogConfig(baseline_vram_mib=1450, vram_spike_mib=200, sm_threshold_pct=1, cooldown_s=60.0)
        state = wd.WatchdogState(mode="dual")
        events = []
        snap_busy = {"other_vram_mib": 2100, "other_sm_pct": 35, "gpus": [{"free_mib": 400}]}

        # Server already auto-failed over to single on its own while worker is still running; Halpas wakes up.
        act = wd.step_once(
            state, cfg, 10.0,
            probe_gpu=lambda: snap_busy,
            stop_worker=lambda: events.append("stop_worker"),
            start_worker=lambda: True,
            set_topology=lambda m, reason="", wait_s=0.0: (events.append(("topology", m)), 200)[1],
            get_topology=lambda: (200, {"mode": "single"}),
        )
        self.assertEqual(act, "none")
        self.assertEqual(state.mode, "single")
        self.assertIsNone(state.idle_since)
        self.assertEqual(events, ["stop_worker"])


if __name__ == "__main__":
    unittest.main()
