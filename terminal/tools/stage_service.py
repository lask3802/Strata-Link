#!/usr/bin/env python3
"""stage_service.py - run one of a node agent's named commands (POST /service) from a server's hooks.

On a remote stage an unload ends only the main process: the worker on the other PC keeps its VRAM.  With the worker
in the node agent's "services" (node.json), a server gives that VRAM back when it unloads and takes it again before
it loads:

    "idle_unload_s": 600,
    "after_unload": ["python3", ".../stage_service.py", "--agent", "https://NODE:7840", "--tls-dir", "DIR",
                     "WORKER", "stop"],
    "before_load": ["python3", ".../stage_service.py", "--agent", "https://NODE:7840", "--tls-dir", "DIR",
                    "WORKER", "start"],
    "before_load_strict": true

The command's output goes to stdout.  Exit 0 when it ran and ended 0; else 1, with one line on stderr that says why
(with "before_load_strict" the server answers 503 with that line).  The agent runs one /service at a time: a 409 is
tried again for --busy-wait seconds.
"""
from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_node import SERVICE_ACTIONS, agent_url, client_context, https_opener, tls_dir  # noqa: E402


def call(opener, url: str, name: str, action: str, timeout: float, busy_wait: float, pause: float = 2.0) -> dict:
    """The agent's answer to POST /service; a 409 (another /service runs) is tried again until busy_wait is over."""
    body = json.dumps({"name": name, "action": action}).encode()
    deadline = time.monotonic() + busy_wait
    while True:
        req = urllib.request.Request(agent_url(url) + "/service", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            try:
                with opener.open(req, timeout=timeout) as r:
                    answer = json.load(r)
            except urllib.error.HTTPError as e:
                with e:
                    if e.code == 409 and time.monotonic() < deadline:
                        time.sleep(pause)
                        continue
                    answer = json.load(e)
        except (OSError, http.client.HTTPException, ValueError) as e:
            return {"ok": False, "error": f"the stage agent did not answer ({e})"}
        return answer if isinstance(answer, dict) else {"ok": False, "error": "the stage agent's answer is not an object"}


def reason(name: str, action: str, answer: dict) -> str:
    """One line for a command that failed: the agent's own error, else the command's first line of output."""
    why = answer.get("error")
    if not why:
        why = next((s.strip() for s in answer.get("output") or [] if s.strip()), f"exit code {answer.get('rc')}")
    return f"{name} {action} failed: {why}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="run a node agent's named command (POST /service)")
    ap.add_argument("--agent", required=True, help="the node agent, https://HOST:PORT")
    ap.add_argument("--tls-dir", help="this PC's stage key folder (STRATA_STAGE_TLS takes precedence)")
    ap.add_argument("--timeout", type=float, default=200.0, help="seconds to wait for the answer (default 200)")
    ap.add_argument("--busy-wait", type=float, default=60.0, help="seconds to retry while another /service runs")
    ap.add_argument("name")
    ap.add_argument("action", choices=SERVICE_ACTIONS)
    a = ap.parse_args(argv)
    ctx = client_context(tls_dir(a.tls_dir, "stage_service"), "stage_service")
    answer = call(https_opener(ctx), a.agent, a.name, a.action, a.timeout, a.busy_wait)
    for line in answer.get("output") or []:
        print(line, flush=True)
    if answer.get("ok"):
        return 0
    print(reason(a.name, a.action, answer), file=sys.stderr, flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
