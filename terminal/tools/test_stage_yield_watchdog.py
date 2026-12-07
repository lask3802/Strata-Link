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


if __name__ == "__main__":
    unittest.main()
