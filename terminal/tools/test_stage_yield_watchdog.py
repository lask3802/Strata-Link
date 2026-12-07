"""Unit tests for stage_yield_watchdog.py co-tenant GPU yield & auto-restore state machine."""
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import stage_yield_watchdog as wd  # noqa: E402


class StageYieldWatchdogTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
