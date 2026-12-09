"""Tests for tools/stage_service.py against the node agent's own HTTPS handler on 127.0.0.1: no GPU, no engine.
The keys are made with the openssl command (skipped without it).

    python -m unittest tools.test_stage_service
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import stage_node as sn  # noqa: E402
import stage_service as ss  # noqa: E402
from test_stage_node import OPENSSL, make_keys, trust  # noqa: E402


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class StageServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.keydir = tempfile.TemporaryDirectory()
        k = Path(cls.keydir.name)
        cls.node, cls.main = make_keys(k / "node", "node"), make_keys(k / "main", "main")
        trust(cls.node, cls.main)
        trust(cls.main, cls.node)

    @classmethod
    def tearDownClass(cls):
        cls.keydir.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        py = sys.executable
        cfg = {"_tls": self.node, "bind": "127.0.0.1", "data_dir": self.tmp.name, "drop_cache": False,
               "_services": sn.check_services({
                   "worker": {"start": [py, "-c", "print('the card has 100 MiB free: not started'); print('1, x'); "
                                                  "raise SystemExit(1)"],
                              "stop": [py, "-c", "print('STOPPED')"]},
                   "slow": {"start": [py, "-c", "import time; time.sleep(1.5)"],
                            "stop": [py, "-c", "print('STOPPED')"]}})}
        self.services = sn.Services(cfg)
        self.quiet = mock.patch.object(sys, "stderr", io.StringIO())   # the agent's request lines
        with mock.patch.object(sn, "Services", return_value=self.services):
            handler = sn.make_handler(cfg, sn.Workers(cfg), sn.Store(cfg))
        self.quiet.start()
        self.srv = sn.TlsServer(("127.0.0.1", 0), handler, sn.tls_context(self.node, True))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"https://127.0.0.1:{self.srv.server_address[1]}"
        env = {k: v for k, v in os.environ.items() if k != "STRATA_STAGE_TLS"}
        self.env = mock.patch.dict(os.environ, env, clear=True)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.srv.shutdown()
        self.srv.server_close()
        self.quiet.stop()
        self.tmp.cleanup()

    def run_tool(self, *args, url=None):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = ss.main(["--agent", url or self.url, "--tls-dir", str(self.main), *args])
        return rc, out.getvalue().splitlines(), err.getvalue().splitlines()

    def test_a_command_that_ends_0(self):
        rc, out, _ = self.run_tool("worker", "stop")
        self.assertEqual((rc, out), (0, ["STOPPED"]))

    def test_a_failed_start_says_the_commands_first_line_on_stderr(self):
        rc, out, err = self.run_tool("worker", "start")
        self.assertEqual((rc, out[-1]), (1, "1, x"))
        self.assertEqual(err[-1], "worker start failed: the card has 100 MiB free: not started")

    def test_an_unknown_service_says_the_agents_error(self):
        rc, _, err = self.run_tool("nothing", "stop")
        self.assertEqual(rc, 1)
        self.assertIn("no service 'nothing' in node.json", err[-1])

    def test_a_busy_agent_is_tried_again(self):
        first = threading.Thread(target=self.services.run, args=("slow", "start"))
        first.start()
        deadline = time.time() + 10
        while not self.services.lock.locked() and time.time() < deadline:
            time.sleep(0.02)
        try:
            ctx = sn.tls_context(self.main, False)
            busy = ss.call(sn.https_opener(ctx), self.url, "slow", "stop", 10, busy_wait=0)
            self.assertEqual((busy["ok"], busy["error"]), (False, "another /service is still running"))
            done = ss.call(sn.https_opener(ctx), self.url, "slow", "stop", 10, busy_wait=20, pause=0.1)
            self.assertEqual((done["ok"], done["output"]), (True, ["STOPPED"]))
        finally:
            first.join()

    def test_no_agent_there(self):
        self.srv.shutdown()
        self.srv.server_close()
        rc, _, err = self.run_tool("worker", "stop")
        self.assertEqual(rc, 1)
        self.assertIn("the stage agent did not answer", err[-1])


if __name__ == "__main__":
    unittest.main()
