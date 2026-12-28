"""serve/test_model_control.py - the after_unload hook and the Monitor's model card ("model_control"), both opt-in.

after_unload runs once the engine stopped on an unload (POST /unload, the idle unload), not when nothing was loaded or
a request runs; a failure or a timeout is kept for the card and the model stays unloaded.  model_control: the config is
checked at start; GET /model-control lists the models; POST /model-control runs the switch command with the target id
in a session of its own (202), refuses this server's own model (400), an unknown id (404), a running request or a
second switch (409), a form or a foreign page (415 / 403); while the switch runs a load is refused with 503 and
Retry-After; a switch command that ends while the server still runs clears the switch.

    python -m unittest serve.test_model_control -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, after_unload_setting, model_control_setting, serve  # noqa: E402
from serve.test_server import CTX, ROOT, UnloadableEngine  # noqa: E402

PY = sys.executable


def wait_for(pred, s=10.0):
    deadline = time.time() + s
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.05)
    return pred()


class Base(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def req(self, path, body=None, headers=None):
        h = {"Content-Type": "application/json", **(headers or {})}
        r = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                   headers=h, method="GET" if body is None else "POST")
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, dict(resp.headers), json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, dict(e.headers), json.loads(e.read())

    def chat(self):
        return self.req("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})


class AfterUnload(Base):
    def test_off_by_default(self):
        self.assertIsNone(self.svc.after_unload)
        self.assertEqual(self.req("/unload", {})[2], {"status": "unloaded"})
        self.assertIsNone(self.svc.after_unload_result)

    def test_runs_after_the_engine_stopped(self):
        mark = self.tmp / "ran"
        self.svc.after_unload = [PY, "-c", f"open({str(mark)!r}, 'w').close()"]
        self.assertEqual(self.req("/unload", {})[2], {"status": "unloaded"})
        self.assertFalse(self.engine.alive())
        self.assertTrue(mark.exists())
        self.assertEqual(self.svc.after_unload_result, "ok")

    def test_not_run_when_nothing_was_unloaded(self):
        mark = self.tmp / "ran"
        self.svc.after_unload = [PY, "-c", f"open({str(mark)!r}, 'w').close()"]
        self.svc.unload()
        mark.unlink()
        self.assertEqual(self.req("/unload", {})[2], {"status": "not loaded"})
        self.assertFalse(mark.exists())
        with self.svc.fifo:                                 # a request runs: busy, nothing stopped, nothing run
            self.svc.ensure_loaded()
            self.assertEqual(self.svc.unload(), "busy")
        self.assertFalse(mark.exists())

    def test_owed_after_a_crashed_engine_or_a_failed_load(self):
        # what before_load took is still held with no engine here: the next idle turn or POST /unload gives it back
        log = self.tmp / "runs"
        self.svc.after_unload = [PY, "-c", f"open({str(log)!r}, 'a').write('x')"]
        self.svc.unload()
        self.assertEqual(log.read_text(), "x")
        with self.svc.fifo:
            self.svc.ensure_loaded()
        self.engine.unload()                                # the engine goes away by itself
        self.svc.last_request_at = time.time()
        self.assertEqual(self.svc.unload(idle_for=60), "not loaded")
        self.assertEqual(log.read_text(), "x")              # not idle long enough yet
        self.svc.last_request_at = time.time() - 120
        self.assertEqual(self.svc.unload(idle_for=60), "not loaded")
        self.assertEqual(self.svc.unload(idle_for=60), "not loaded")
        self.assertEqual(log.read_text(), "xx")             # once
        self.svc.before_load = [PY, "-c", "import sys; sys.exit(1)"]
        self.svc.before_load_strict = True
        self.assertEqual(self.chat()[0], 503)
        self.assertEqual(self.req("/unload", {})[2], {"status": "not loaded"})
        self.assertEqual(log.read_text(), "xxx")

    def test_an_owed_one_that_failed_is_tried_again(self):
        log = self.tmp / "runs"
        self.svc.after_unload = [PY, "-c", f"import sys; open({str(log)!r}, 'a').write('x'); sys.exit(3)"]
        self.svc.unload()
        self.svc.unload()
        self.assertEqual(log.read_text(), "xx")

    def test_a_failure_is_kept_and_the_model_stays_unloaded(self):
        self.svc.after_unload = [PY, "-c", "import sys; sys.exit(3)"]
        self.assertEqual(self.req("/unload", {})[2], {"status": "unloaded"})
        self.assertFalse(self.engine.alive())
        self.assertIn("code 3", self.svc.after_unload_result)
        self.assertEqual(self.chat()[0], 200)               # the next request loads as usual

    def test_a_timeout_is_a_failure(self):
        self.svc.after_unload = [PY, "-c", "import time; time.sleep(30)"]
        self.svc.after_unload_timeout_s = 0.5
        t0 = time.time()
        self.assertEqual(self.svc.unload(), "unloaded")
        self.assertLess(time.time() - t0, 10)
        self.assertIn("after_unload_timeout_s", self.svc.after_unload_result)

    def test_a_timeout_ends_what_the_command_started_too(self):
        # a script's own children (its curl, a stop it waits for) end with it: none is left to meet the next load
        mark = self.tmp / "late"
        child = f"import time; time.sleep(3); open({str(mark)!r}, 'w').close()"
        self.svc.after_unload = [PY, "-c", f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"]
        self.svc.after_unload_timeout_s = 0.5
        self.assertEqual(self.svc.unload(), "unloaded")
        self.assertIn("after_unload_timeout_s", self.svc.after_unload_result)
        time.sleep(5)
        self.assertFalse(mark.exists(), "the command's child outlived its timeout")

    def test_the_idle_unload_runs_it_too(self):
        mark = self.tmp / "ran"
        self.svc.after_unload = [PY, "-c", f"open({str(mark)!r}, 'w').close()"]
        self.svc.idle_unload_s = 1
        self.svc.last_request_at = time.time() - 5
        self.assertEqual(self.svc.unload(idle_for=1), "unloaded")
        self.assertTrue(mark.exists())

    def test_setting(self):
        self.assertIsNone(after_unload_setting(None))
        self.assertIsNone(after_unload_setting(""))
        self.assertEqual(after_unload_setting("echo hi"), "echo hi")
        self.assertEqual(after_unload_setting(["a", "b"]), ["a", "b"])
        for bad in (["a", 1], 5, {"cmd": "x"}):
            with self.assertRaises(ValueError):
                after_unload_setting(bad)


MODELS = [{"id": "qwen-sc117", "label": "Qwen3.8 Next Flash SC117"}, {"id": "deepseek", "label": "DeepSeek V4.1 Flash"}]


class ModelControlSetting(unittest.TestCase):
    def test_absent_is_off(self):
        self.assertIsNone(model_control_setting(None))

    def test_good(self):
        mc = model_control_setting({"this": "qwen-sc117", "models": MODELS, "switch": ["bash", "s.sh", "to"],
                                    "log": "/tmp/x"})
        self.assertEqual((mc["this"], [m["id"] for m in mc["models"]], mc["switch"], mc["log"]),
                         ("qwen-sc117", ["qwen-sc117", "deepseek"], ["bash", "s.sh", "to"], "/tmp/x"))
        one = model_control_setting({"this": "a", "models": [{"id": "a"}]})   # one model: no switch needed
        self.assertEqual((one["models"][0]["label"], one["switch"]), ("a", []))

    def test_bad(self):
        good = {"this": "qwen-sc117", "models": MODELS, "switch": ["s"]}
        for bad in ([], {"models": MODELS, "switch": ["s"]}, {**good, "this": "other"}, {**good, "models": []},
                    {**good, "models": [{"id": "a b"}, {"id": "qwen-sc117"}]},
                    {**good, "models": [{"id": "qwen-sc117"}, {"id": "qwen-sc117"}]},
                    {**good, "models": [{"id": "qwen-sc117", "label": 3}]},
                    {**good, "switch": []}, {**good, "switch": "s.sh"}, {**good, "switch": ["s", 1]},
                    {**good, "log": 5}, {**good, "models": [{"id": "../x"}, {"id": "qwen-sc117"}]}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                model_control_setting(bad)


class ModelControl(Base):
    def configure(self, script):
        self.args = self.tmp / "args.json"
        self.svc.model_control = model_control_setting(
            {"this": "qwen-sc117", "models": MODELS, "switch": [PY, "-c", script, str(self.args)],
             "log": str(self.tmp / "switch.out")})

    def test_off_by_default(self):
        # off: the path is unknown, as before the card existed - the same answers as any other unknown path, also
        # with an API key and without it, and for a POST that is not JSON
        self.assertEqual(self.req("/model-control")[0], 404)
        for key in (None, "k"):
            self.svc.api_key = key
            for body, headers in ((None, None), ({"model": "deepseek"}, None),
                                  ({"model": "deepseek"}, {"Content-Type": "text/plain"})):
                self.assertEqual(self.req("/model-control", body, headers)[:1], self.req("/no-such-path", body, headers)[:1],
                                 (key, body, headers))

    def test_view(self):
        self.configure("pass")
        s, _, b = self.req("/model-control")
        self.assertEqual(s, 200)
        self.assertEqual((b["enabled"], b["this"], [m["id"] for m in b["models"]], b["loaded"], b["switching"]),
                         (True, "qwen-sc117", ["qwen-sc117", "deepseek"], True, None))

    def test_switch_runs_the_command_with_the_target_and_clears_when_it_ends_here(self):
        # the command writes its argv and prints a line (to the log), then ends while this server still runs
        self.configure("import json, sys; json.dump(sys.argv[1:], open(sys.argv[1], 'w')); print('switch says hi')")
        s, _, b = self.req("/model-control", {"model": "deepseek"})
        self.assertEqual((s, b), (202, {"status": "switching", "to": "deepseek"}))
        self.assertTrue(wait_for(lambda: self.args.exists() and self.args.stat().st_size > 0))
        self.assertEqual(json.loads(self.args.read_text())[-1], "deepseek")
        self.assertTrue(wait_for(lambda: self.svc.switching is None), "a command that ended here: the switch is over")
        self.assertIn("switch says hi", (self.tmp / "switch.out").read_text())
        self.assertIsNone(self.req("/model-control")[2]["switching"])

    def test_while_switching_a_second_switch_and_a_load_are_refused(self):
        self.configure("import time; time.sleep(30)")
        self.svc.unload()
        self.assertEqual(self.req("/model-control", {"model": "deepseek"})[0], 202)
        view = self.req("/model-control")[2]
        self.assertEqual(view["switching"]["to"], "deepseek")
        self.assertEqual(self.req("/model-control", {"model": "deepseek"})[0], 409)
        s, h, b = self.chat()
        self.assertEqual(s, 503)
        self.assertIn("switching to deepseek", b["error"]["message"])
        self.assertTrue(int(h["Retry-After"]) > 0)
        self.assertEqual(self.engine.starts, 0)
        self.assertEqual(self.req("/load", {})[0], 503)
        import os
        import signal
        os.kill(self.svc.switching["pid"], signal.SIGTERM if hasattr(signal, "SIGTERM") else 15)
        self.assertTrue(wait_for(lambda: self.svc.switching is None))

    def test_while_switching_a_loaded_model_takes_nothing_new_and_is_not_unloaded(self):
        # the command is about to stop this server: a request would be cut off midway, and an unload (POST /unload,
        # the idle unload) would run after_unload under the switch's feet
        self.configure("import time; time.sleep(30)")
        mark = self.tmp / "after"
        self.svc.after_unload = [PY, "-c", f"open({str(mark)!r}, 'w').close()"]
        self.assertTrue(self.svc.loaded())
        self.assertEqual(self.req("/model-control", {"model": "deepseek"})[0], 202)
        self.assertEqual(self.chat()[0], 503)
        self.engine.batch = 2                               # parallel requests skip the fifo on a loaded engine
        try:
            self.assertEqual(self.chat()[0], 503)
        finally:
            self.engine.batch = 0
        self.assertEqual(self.svc.unload(), "busy")
        self.svc.last_request_at = time.time() - 600
        self.assertEqual(self.svc.unload(idle_for=1), "busy")
        self.assertTrue(self.engine.alive())
        self.assertFalse(mark.exists())
        import os
        import signal
        os.kill(self.svc.switching["pid"], signal.SIGTERM if hasattr(signal, "SIGTERM") else 15)
        self.assertTrue(wait_for(lambda: self.svc.switching is None))
        self.assertEqual(self.chat()[0], 200)

    def test_refusals(self):
        self.configure("pass")
        self.assertEqual(self.req("/model-control", {"model": "qwen-sc117"})[0], 400)    # this server's: POST /load
        self.assertEqual(self.req("/model-control", {"model": "nope"})[0], 404)
        self.assertEqual(self.req("/model-control", {"model": 5})[0], 404)
        self.assertEqual(self.req("/model-control", ["deepseek"])[0], 400)
        with self.svc.fifo:                                                               # a request runs
            self.assertEqual(self.req("/model-control", {"model": "deepseek"})[0], 409)
        for key in ("busy", "queued"):                                     # one waits for the fifo / is admitted
            with self.svc.status_lock:
                old = self.svc.status.get(key)
                self.svc.status[key] = 1
            try:
                self.assertEqual(self.req("/model-control", {"model": "deepseek"})[0], 409, key)
            finally:
                with self.svc.status_lock:
                    self.svc.status[key] = old
        self.assertEqual(self.req("/model-control", {"model": "deepseek"}, {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.req("/model-control", {"model": "deepseek"}, {"Origin": "https://example.com"})[0], 403)
        self.assertIsNone(self.svc.switching)
        self.assertFalse(self.args.exists())

    def test_the_command_runs_in_a_session_of_its_own(self):
        # it stops this server: it must not be in its process group (a stop that signals the group would end it)
        from unittest import mock
        import serve.server as server
        self.configure("pass")
        real = server.subprocess.Popen
        seen = {}

        def popen(cmd, **kw):
            seen.update(kw, switching=dict(self.svc.switching or {}))   # already set: no request slips in before
            return real(cmd, **kw)
        with mock.patch.object(server.subprocess, "Popen", popen):
            self.assertEqual(self.req("/model-control", {"model": "deepseek"})[0], 202)
        if server.os.name == "nt":
            self.assertTrue(seen["creationflags"] & server.subprocess.DETACHED_PROCESS)
        else:
            self.assertIs(seen.get("start_new_session"), True)
        self.assertIs(seen.get("close_fds"), True)
        self.assertEqual(seen["switching"].get("to"), "deepseek")
        self.assertTrue(wait_for(lambda: self.svc.switching is None))

    def test_a_command_that_cannot_run(self):
        self.svc.model_control = model_control_setting(
            {"this": "qwen-sc117", "models": MODELS, "switch": [str(self.tmp / "missing-binary")]})
        s, _, b = self.req("/model-control", {"model": "deepseek"})
        self.assertEqual(s, 500)
        self.assertIn("could not run", b["error"]["message"])
        self.assertIsNone(self.svc.switching)

    def test_the_api_key_guards_it(self):
        self.configure("pass")
        self.svc.api_key = "k"
        self.assertEqual(self.req("/model-control")[0], 401)
        self.assertEqual(self.req("/model-control", {"model": "deepseek"})[0], 401)
        self.assertEqual(self.req("/model-control", None, {"Authorization": "Bearer k"})[0], 200)


class MainReadsTheConfig(unittest.TestCase):
    """server.main: the run config's after_unload, after_unload_timeout_s and model_control reach the Service, a bad
    model_control stops the start, --offline refuses both; session_on_unload (serve/test_session_on_unload.py) needs
    slot_save_path and is off with parallel requests."""

    def start(self, extra, argv=()):
        from unittest import mock
        import serve.server as server
        from tools.strata_tokenizer import BYTE_TO_UNICODE

        class Served(Exception):
            pass
        root = Path(tempfile.mkdtemp())
        tok = root / "tokenizer"
        tok.mkdir()
        tokens = [BYTE_TO_UNICODE[i] for i in range(256)] + ["ab", "<|im_start|>", "<|im_end|>", "<|endoftext|>"]
        (tok / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}))
        (tok / "merges.txt").write_text("a b")
        (tok / "token_type.json").write_text(json.dumps([0] * 257 + [3, 3, 3]))
        config = root / "run.json"
        config.write_text(json.dumps({"exe": "engine/strata", "cwd": str(root), "tokenizer": str(tok), "args": [],
                                      **extra}))
        got = {}

        def serve_(svc, **kw):
            got["svc"] = svc
            raise Served

        def engine(*a, **kw):                                # a fake engine: nothing is started
            e = UnloadableEngine(ByteTokenizer(), "ok", max_context=CTX)
            e.info, e.spawn = {}, (a[0] if a else "strata", list(a[1]) if len(a) > 1 else [])
            return e
        with mock.patch.object(server, "serve", serve_), mock.patch.object(server, "StrataEngine", engine):
            try:
                server.main(["--engine", "strata", "--config", str(config), "--port", "0", "--lazy", *argv])
            except Served:
                pass
        return got.get("svc")

    def test_link_worker_config_and_offline_guard(self):
        worker = {"agent": "https://node:7845", "address": "node:7842", "tls_dir": "tls",
                  "start": {"port": 7842, "begin": 16}}
        cfg = {"link_worker": worker, "args": ["--remote-stage", "node:7842", "--layer-split", "16"]}
        svc = self.start(cfg)
        self.assertEqual(svc._active_worker().port, 7842)
        self.assertTrue(svc.model_control)
        with self.assertRaises(SystemExit):
            self.start(cfg, ["--offline"])
        with self.assertRaises(SystemExit):
            self.start({**cfg, "args": []})

    def test_the_keys_reach_the_service(self):
        svc = self.start({"after_unload": ["x", "down"], "after_unload_timeout_s": 42,
                          "model_control": {"this": "deepseek", "models": MODELS, "switch": ["s", "to"]}})
        self.assertIsNotNone(svc, "server.main did not get to serve()")
        self.assertEqual((svc.after_unload, svc.after_unload_timeout_s, svc.model_control["this"]),
                         (["x", "down"], 42.0, "deepseek"))

    def test_absent_keys_leave_it_off(self):
        svc = self.start({})
        self.assertEqual((svc.after_unload, svc.after_unload_timeout_s, svc.model_control), (None, 300.0, None))

    def test_a_bad_timeout_keeps_the_default(self):
        import contextlib
        import io
        for bad in ("soon", -5, "inf", "nan", 1e300, 0, True, False):   # (true was 1 s, 0 the default silently)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(self.start({"after_unload_timeout_s": bad}).after_unload_timeout_s, 300.0, bad)
            self.assertIn("\"after_unload_timeout_s\" in the config is not a positive number", out.getvalue(), bad)

    def test_session_on_unload(self):
        # opt-in; it needs slot_save_path, is true or false, and is ignored with parallel requests
        save = tempfile.mkdtemp()
        self.assertFalse(self.start({"slot_save_path": save}).session_on_unload)
        self.assertTrue(self.start({"slot_save_path": save, "session_on_unload": True}).session_on_unload)
        self.assertFalse(self.start({"slot_save_path": save, "session_on_unload": False}).session_on_unload)
        with self.assertRaises(SystemExit):
            self.start({"session_on_unload": True})
        for bad in ("yes", 1, None):
            with self.assertRaises(SystemExit):
                self.start({"slot_save_path": save, "session_on_unload": bad})
        self.assertEqual(self.start({"slot_save_path": save, "session_on_unload": True}).session_on_unload_timeout_s, 120.0)
        self.assertEqual(self.start({"slot_save_path": save, "session_on_unload": True,
                                     "session_on_unload_timeout_s": 600}).session_on_unload_timeout_s, 600.0)
        self.assertEqual(self.start({"slot_save_path": save, "session_on_unload": True,
                                     "session_on_unload_timeout_s": 0.5}).session_on_unload_timeout_s, 0.5)
        for bad in ("soon", -5, 3601, "inf", "nan", 0, False, True, "x", 4000, "600", float("nan")):   # warning, default
            self.assertEqual(self.start({"slot_save_path": save, "session_on_unload": True,
                                         "session_on_unload_timeout_s": bad}).session_on_unload_timeout_s, 120.0, bad)
        svc = self.start({"slot_save_path": save, "session_on_unload": True, "parallel": 2})
        self.assertFalse(svc.session_on_unload)
        self.assertTrue(svc.session_on_unload_said)

    def test_a_bad_model_control_stops_the_start(self):
        with self.assertRaises(SystemExit):
            self.start({"model_control": {"this": "x", "models": MODELS}})

    def test_offline_refuses_them(self):
        for extra in ({"after_unload": ["x"]}, {"model_control": {"this": "deepseek", "models": MODELS, "switch": ["s"]}}):
            with self.assertRaises(SystemExit):
                self.start(extra, ["--offline"])


if __name__ == "__main__":
    unittest.main()
