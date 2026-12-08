"""Tests for opt-in in-process topology hot-swap (dual <-> single) and RemoteStageLost pre-first-token auto-failover."""
import json
import sys
import threading
import time
import unittest
from http.client import HTTPConnection
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import server as srv  # noqa: E402


class FakeTok:
    def __init__(self):
        self.eos_token_id = 2
        self.special_tokens = {"<|im_end|>": 2}
        self._w = {9: "</think>", 10: "Hello", 11: " single", 12: " dual", 13: " world"}

    def encode(self, text, parse_special=False):
        return [1, 3, 4]

    def decode(self, ids, skip_special=False):
        return "".join(self._w.get(i, "") for i in ids)

    def piece(self, tid):
        return self._w.get(tid, "")


class FakeTemplate:
    def render(self, messages, tools=None, add_generation_prompt=True, **kw):
        return "prompt"


class TopologyMockEngine:
    """Mock engine supporting topology hot-swap and injecting RemoteStageLost before or after first token."""

    def __init__(self, fail_once_before_first=False, fail_after_first=False):
        self.max_context = 131072
        self.mode = "dual"
        self.loaded_flag = True
        self.fail_once_before_first = fail_once_before_first
        self.fail_after_first = fail_after_first
        self.calls = []
        self.switches = []
        self.last = None

    def alive(self):
        return self.loaded_flag

    def apply_topology_profile(self, target, profile, reload_engine=True):
        self.switches.append((target, list(profile["args"]), dict(profile["env"]), reload_engine))
        self.mode = target
        self.loaded_flag = bool(reload_engine)

    def settle_stage_exit(self):
        pass

    def generate(self, prompt, max_new, sampling=None, cancel=None, embeddings=None):
        self.calls.append(self.mode)
        if self.mode == "dual" and self.fail_once_before_first:
            self.fail_once_before_first = False
            raise srv.RemoteStageLost("remote stage: the peer closed the connection")
        if self.mode == "dual" and self.fail_after_first:
            yield 9
            yield 10
            raise srv.RemoteStageLost("remote stage: the peer closed the connection")
        toks = [9, 10, 11, 13, 2] if self.mode == "single" else [9, 10, 12, 13, 2]
        for t in toks:
            yield t
        self.last = {"generated": len(toks) - 1, "prompt_tokens": len(prompt),
                     "prompt_ms": 1.0, "decode_ms": 10.0, "finish": "stop"}


def _make_service(engine):
    svc = srv.Service(engine, FakeTok(), FakeTemplate(), model_name="qwen4-test")
    svc.topology_profiles = srv.topology_profiles_setting({
        "default": "dual",
        "auto_failover": True,
        "profiles": {
            "dual": {"args": ["--layer-split", "16", "--remote-stage", "192.0.2.2:7842"],
                     "env": {"STRATA_REMOTE_ROWS": "bf16"}},
            "single": {"args": ["--expert-cache", "auto"], "env": {}},
        },
    })
    svc.topology_mode = "dual"
    return svc


class TopologyHotSwapTests(unittest.TestCase):
    def test_validator_rejects_bad_configs(self):
        self.assertIsNone(srv.topology_profiles_setting(None))
        with self.assertRaises(ValueError):
            srv.topology_profiles_setting({"profiles": {}})
        with self.assertRaises(ValueError):
            srv.topology_profiles_setting({"default": "missing", "profiles": {"single": {"args": []}}})

    def test_http_topology_switch_keeps_port_open(self):
        eng = TopologyMockEngine()
        svc = _make_service(eng)
        httpd = srv.ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(svc))
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            conn = HTTPConnection("127.0.0.1", port, timeout=5)
            # Initial /health reports dual topology
            conn.request("GET", "/health")
            r = conn.getresponse()
            h0 = json.loads(r.read())
            self.assertEqual(r.status, 200)
            self.assertEqual(h0["topology"], "dual")

            # POST /topology -> single without closing HTTP server
            body = json.dumps({"mode": "single", "reason": "halpas_active"})
            conn.request("POST", "/topology", body=body, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            res = json.loads(r.read())
            self.assertEqual(r.status, 200)
            self.assertEqual(res["status"], "switched")
            self.assertEqual(res["mode"], "single")
            self.assertEqual(eng.mode, "single")

            # Inference immediately works on single topology
            chat = json.dumps({"model": "qwen4-test", "messages": [{"role": "user", "content": "hi"}]})
            conn.request("POST", "/v1/chat/completions", body=chat, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            out = json.loads(r.read())
            self.assertEqual(r.status, 200)
            self.assertEqual(out["choices"][0]["message"]["content"], "Hello single world")

            # Promote back to dual
            body2 = json.dumps({"mode": "dual", "reason": "halpas_idle"})
            conn.request("POST", "/topology", body=body2, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            res2 = json.loads(r.read())
            self.assertEqual(r.status, 200)
            self.assertEqual(res2["mode"], "dual")

            conn.request("POST", "/v1/chat/completions", body=chat, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            out2 = json.loads(r.read())
            self.assertEqual(r.status, 200)
            self.assertEqual(out2["choices"][0]["message"]["content"], "Hello dual world")
            conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_auto_failover_before_first_token_transparent(self):
        eng = TopologyMockEngine(fail_once_before_first=True)
        svc = _make_service(eng)
        evs = list(svc.run([1, 3, 4], True, None, 16, {}, threading.Event()))
        content = "".join(ev.text for kind, ev in evs if kind == "event" and ev.kind == "content")
        self.assertEqual(content, "Hello single world")
        self.assertEqual(eng.calls, ["dual", "single"])
        self.assertEqual(svc.topology_mode, "single")
        self.assertEqual(svc.topology_failovers, 1)

    def test_no_duplicate_retry_after_first_token(self):
        eng = TopologyMockEngine(fail_after_first=True)
        svc = _make_service(eng)
        gen = svc.run([1, 3, 4], True, None, 16, {}, threading.Event())
        emitted = []
        with self.assertRaises(srv.RemoteStageLost):
            for kind, ev in gen:
                if kind == "event" and ev.kind == "content":
                    emitted.append(ev.text)
        self.assertEqual("".join(emitted), "Hello")
        self.assertEqual(svc.topology_mode, "dual")
        self.assertEqual(svc.topology_failovers, 0)

    def test_spawn_env_isolation_between_profiles(self):
        class SpawnEngine:
            def __init__(self):
                self.spawn = ("/bin/strata", ["--layer-split", "16"], ".", None,
                              {"PATH": "/usr/bin", "STRATA_VERIFY_DEVICE_HITS": "1", "STRATA_REMOTE_ASYNC_REFILL": "1"})
                self.is_loaded = True
            def loaded(self):
                return self.is_loaded
            def unload(self):
                self.is_loaded = False
            def restart(self):
                self.is_loaded = True

        eng = SpawnEngine()
        svc = _make_service(eng)
        svc.topology_profiles["profiles"]["dual"]["env"] = {
            "STRATA_VERIFY_DEVICE_HITS": "1",
            "STRATA_REMOTE_ASYNC_REFILL": "1",
        }
        svc.topology_profiles["profiles"]["single"]["env"] = {"STRATA_HOST_NICE": "-10"}
        # Mimic server startup stripping profile-owned keys from base_env
        base = dict(eng.spawn[4])
        for pspec in svc.topology_profiles["profiles"].values():
            for k in pspec.get("env", ()):
                base.pop(k, None)
        svc.topology_base_env = base

        code, body = svc.switch_topology("single", reason="halpas_active")
        self.assertEqual(code, 200)
        self.assertEqual(body["mode"], "single")
        env_single = eng.spawn[4]
        self.assertNotIn("STRATA_VERIFY_DEVICE_HITS", env_single)
        self.assertNotIn("STRATA_REMOTE_ASYNC_REFILL", env_single)
        self.assertEqual(env_single.get("STRATA_HOST_NICE"), "-10")
        self.assertEqual(env_single.get("PATH"), "/usr/bin")

        code2, body2 = svc.switch_topology("dual", reason="halpas_idle")
        self.assertEqual(code2, 200)
        self.assertEqual(body2["mode"], "dual")
        env_dual = eng.spawn[4]
        self.assertEqual(env_dual.get("STRATA_VERIFY_DEVICE_HITS"), "1")
        self.assertNotIn("STRATA_HOST_NICE", env_dual)

    def test_rf1_switch_failure_rolls_back_spawn_and_reloads_single(self):
        """RF-1: If POST /topology dual fails during restart(), spawn must roll back to single (no split-brain)."""
        class FailingDualSpawnEngine:
            def __init__(self):
                self.max_context = 131072
                self.single_spawn = ("/bin/strata", ["--expert-cache", "auto"], ".", None, {"PATH": "/usr/bin"})
                self.spawn = self.single_spawn
                self.is_loaded = True
                self.restarts = []

            def alive(self):
                return self.is_loaded

            def loaded(self):
                return self.is_loaded

            def unload(self):
                self.is_loaded = False

            def restart(self):
                self.restarts.append(list(self.spawn[1]))
                if "--remote-stage" in self.spawn[1]:
                    self.is_loaded = False
                    raise srv.EngineDied("cannot connect to remote stage")
                self.is_loaded = True

        eng = FailingDualSpawnEngine()
        svc = _make_service(eng)
        svc.topology_mode = "single"
        svc.topology_base_env = {"PATH": "/usr/bin"}

        code, body = svc.switch_topology("dual", reason="halpas_idle")
        self.assertEqual(code, 500)
        # Must roll back to healthy single spawn, NOT leave broken dual spawn in self.engine.spawn!
        self.assertEqual(svc.topology_mode, "single")
        self.assertNotIn("--remote-stage", eng.spawn[1])
        self.assertTrue(eng.loaded())

    def test_rf2_midstream_remote_stage_lost_fails_over_on_next_request(self):
        """RF-2: After mid-stream (n>0) RemoteStageLost, next request must auto-failover to single, not 503 EngineDied."""
        class MidStreamDieEngine(TopologyMockEngine):
            def __init__(self):
                super().__init__(fail_after_first=True)
                self.died_after_stream = False

            def alive(self):
                return self.loaded_flag

            def restart(self, tries=3):
                if self.mode == "dual":
                    raise srv.EngineDied("remote stage unreachable")
                self.loaded_flag = True

            def generate(self, prompt, max_new, sampling=None, cancel=None, embeddings=None):
                self.calls.append(self.mode)
                if self.mode == "dual" and self.fail_after_first:
                    self.fail_after_first = False
                    yield 9
                    yield 10
                    self.loaded_flag = False   # mimics main strata exiting after ERR remote stage
                    raise srv.RemoteStageLost("remote stage: the peer closed the connection")
                toks = [9, 10, 11, 13, 2] if self.mode == "single" else [9, 10, 12, 13, 2]
                for t in toks:
                    yield t
                self.last = {"generated": len(toks) - 1, "prompt_tokens": len(prompt),
                             "prompt_ms": 1.0, "decode_ms": 10.0, "finish": "stop"}

        eng = MidStreamDieEngine()
        svc = _make_service(eng)
        # Request 1: fails mid-stream after emitting "Hello" (must NOT duplicate tokens)
        emitted = []
        with self.assertRaises(srv.RemoteStageLost):
            for kind, ev in svc.run([1, 3, 4], True, None, 16, {}, threading.Event()):
                if kind == "event" and ev.kind == "content":
                    emitted.append(ev.text)
        self.assertEqual("".join(emitted), "Hello")

        # Request 2: must auto-failover to single and succeed (NOT raise EngineDied 503!)
        evs2 = list(svc.run([1, 3, 4], True, None, 16, {}, threading.Event()))
        content2 = "".join(ev.text for kind, ev in evs2 if kind == "event" and ev.kind == "content")
        self.assertEqual(content2, "Hello single world")
        self.assertEqual(svc.topology_mode, "single")
        self.assertEqual(svc.topology_failovers, 1)

    def test_rf2_ensure_loaded_engine_died_fails_over_to_single(self):
        """RF-2b: If dual engine died between requests so ensure_loaded() raises EngineDied, failover to single."""
        class DeadDualEngine(TopologyMockEngine):
            def __init__(self):
                super().__init__()
                self.loaded_flag = False

            def restart(self, tries=3):
                if self.mode == "dual":
                    raise srv.EngineDied("remote stage connection refused")
                self.loaded_flag = True

        eng = DeadDualEngine()
        svc = _make_service(eng)
        evs = list(svc.run([1, 3, 4], True, None, 16, {}, threading.Event()))
        content = "".join(ev.text for kind, ev in evs if kind == "event" and ev.kind == "content")
        self.assertEqual(content, "Hello single world")
        self.assertEqual(svc.topology_mode, "single")
        self.assertEqual(svc.topology_failovers, 1)

    def test_rf3_startup_applies_default_topology_profile_and_hotswap_uses_engine_args(self):
        """RF-3: Config with only topology_profiles resolves default args/env at startup; hot-swap runs engine_args."""
        from unittest import mock
        from serve import qwen4_kind as Q4K

        cfg = {
            "exe": "/opt/strata/bin/strata",
            "arch": "qwen4exp_q4_lite",
            "model_name": "qwen4-35b-a3b-abl",
            "vision": {"exe": "/opt/strata/bin/strata-vision", "mmproj": "/m/mmproj.gguf"},
            "topology_profiles": {
                "default": "dual",
                "auto_failover": True,
                "profiles": {
                    "dual": {
                        "args": ["--pack", "/m/pack", "--native", "/m/qwen4.gguf", "--layer-split", "16"],
                        "env": {"STRATA_REMOTE_ROWS": "bf16"},
                    },
                    "single": {
                        "args": ["--pack", "/m/pack", "--native", "/m/qwen4.gguf"],
                        "env": {"STRATA_HOST_NICE": "-10"},
                    },
                },
            },
        }
        merged, tp = srv.apply_topology_startup_config(cfg)
        self.assertIsNotNone(tp)
        self.assertEqual(merged["args"], ["--pack", "/m/pack", "--native", "/m/qwen4.gguf", "--layer-split", "16"])
        self.assertEqual(merged["env"].get("STRATA_REMOTE_ROWS"), "bf16")
        self.assertNotIn("STRATA_HOST_NICE", merged["env"])

        # Hot-swap must pass through engine_args (e.g. respecting images=0 probe instead of blindly appending --vision)
        class SpawnRecEngine:
            def __init__(self):
                self.spawn = ("/opt/strata/bin/strata", list(merged["args"]), ".", None, {"PATH": "/usr/bin"})
                self.is_loaded = True
            def loaded(self): return self.is_loaded
            def unload(self): self.is_loaded = False
            def restart(self): self.is_loaded = True

        eng = SpawnRecEngine()
        svc = srv.Service(eng, FakeTok(), FakeTemplate(), model_name="qwen4-35b-a3b-abl", vision=object())
        svc.topology_profiles = tp
        svc.topology_mode = "dual"
        svc.topology_cfg = merged
        svc.topology_base_env = {"PATH": "/usr/bin"}
        with mock.patch.object(Q4K, "probe", return_value={"arch": "qwen4", "images": "0"}):
            code, _ = svc.switch_topology("single", reason="halpas_active")
        self.assertEqual(code, 200)
        self.assertNotIn("--vision", eng.spawn[1])

    def test_reason_type_validation(self):
        eng = TopologyMockEngine()
        svc = _make_service(eng)
        code, _ = svc.switch_topology("single", reason=12345)
        self.assertEqual(code, 400)

    def test_rf2_load_consumes_pending_failover_and_recovers_from_dead_dual(self):
        """HTTP requests call svc.load() -> ensure_loaded() BEFORE svc.run(): ensure_loaded() itself must consume
        _pending_failover_reason without retrying the dead dual spawn, and fail over on EngineDied."""
        class CountingDeadDualEngine(TopologyMockEngine):
            def __init__(self):
                super().__init__()
                self.loaded_flag = False
                self.dual_restart_calls = 0

            def loaded(self):
                return self.loaded_flag

            def restart(self, tries=3):
                if self.mode == "dual":
                    self.dual_restart_calls += 1
                    raise srv.EngineDied("remote stage connection refused")
                self.loaded_flag = True

        # Case A: mid-stream RemoteStageLost scheduled _pending_failover_reason -> svc.load() must switch to single
        # immediately WITHOUT ever attempting to restart the dead dual engine!
        eng_a = CountingDeadDualEngine()
        svc_a = _make_service(eng_a)
        svc_a._pending_failover_reason = "remote stage: the peer closed the connection"
        svc_a.load()
        self.assertEqual(svc_a.topology_mode, "single")
        self.assertTrue(svc_a.loaded())
        self.assertEqual(eng_a.dual_restart_calls, 0)
        self.assertEqual(svc_a.topology_failovers, 1)

        # Case B: dual engine died between requests (no _pending_failover_reason) -> svc.load() fails over on EngineDied!
        eng_b = CountingDeadDualEngine()
        svc_b = _make_service(eng_b)
        svc_b.load()
        self.assertEqual(svc_b.topology_mode, "single")
        self.assertTrue(svc_b.loaded())
        self.assertEqual(svc_b.topology_failovers, 1)


if __name__ == "__main__":
    unittest.main()
