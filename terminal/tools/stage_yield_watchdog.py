#!/usr/bin/env python3
"""stage_yield_watchdog.py - Co-tenant GPU yield & auto-restore controller for Strata dual-node setups.

Monitors a remote stage worker GPU (via stage_node.py `GET /gpu`) so that when a co-tenant workload (such as Halpas
Studio) starts using the worker GPU, this watchdog:
  1. Immediately stops the remote stage worker (`POST /stop`, releasing worker VRAM in < 1 s).
  2. Tells the Strata HTTP server (`POST /topology {"mode": "single"}`) to hot-swap in-process to single-GPU mode
     without closing the HTTP listener (`:8080` stays up; queued requests receive SSE pings).
  3. Once the co-tenant returns to idle for `cooldown_s` seconds and the HTTP server is idle, restarts the remote
     stage worker (`POST /start`) and promotes the server back to `dual` mode (`POST /topology {"mode": "dual"}`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class WatchdogConfig:
    baseline_vram_mib: int = 550
    vram_spike_mib: int = 200
    sm_threshold_pct: int = 1
    min_free_mib: int = 1200
    cooldown_s: float = 90.0
    poll_s: float = 1.0
    yield_wait_s: float = 20.0
    dual_mode: str = "dual"
    single_mode: str = "single"
    dry_run: bool = False


@dataclass
class WatchdogState:
    mode: str = "dual"                  # "dual" | "single"
    idle_since: float | None = None     # monotonic timestamp when co-tenant became idle while in single mode
    yield_count: int = 0
    restore_count: int = 0
    last_reason: str = ""
    last_event_at: float = 0.0
    history: list[dict] = field(default_factory=list)


def co_tenant_busy(gpu_snap: dict, cfg: WatchdogConfig) -> tuple[bool, str]:
    """Decide whether a co-tenant process needs the worker GPU."""
    other_vram = int(gpu_snap.get("other_vram_mib", 0) or 0)
    other_sm = int(gpu_snap.get("other_sm_pct", 0) or 0)
    gpus = gpu_snap.get("gpus") or []
    free_mib = int(gpus[0].get("free_mib", 999999)) if gpus else 999999

    if other_sm >= cfg.sm_threshold_pct:
        return True, f"co-tenant SM {other_sm}% >= {cfg.sm_threshold_pct}%"
    if other_vram > cfg.baseline_vram_mib + cfg.vram_spike_mib:
        return True, f"co-tenant VRAM {other_vram} MiB > {cfg.baseline_vram_mib + cfg.vram_spike_mib} MiB"
    if free_mib < cfg.min_free_mib and other_vram > cfg.baseline_vram_mib:
        return True, f"GPU free {free_mib} MiB < {cfg.min_free_mib} MiB (co-tenant {other_vram} MiB)"
    return False, "idle"


def step_once(state: WatchdogState, cfg: WatchdogConfig, now: float, *,
              probe_gpu, stop_worker, start_worker, set_topology, server_busy=None) -> str:
    """Execute one state-machine tick. Returns action taken: 'none' | 'yielded' | 'restored' | 'defer_busy' | 'error'."""
    snap = probe_gpu()
    busy, why = co_tenant_busy(snap, cfg)

    if state.mode == cfg.dual_mode:
        if not busy:
            state.idle_since = None
            return "none"
        # Immediate yield: stop worker FIRST so GPU VRAM is freed in < 1 s before co-tenant hits peak allocation.
        if not cfg.dry_run:
            stop_worker()
            set_topology(cfg.single_mode, reason=f"watchdog_yield: {why}", wait_s=cfg.yield_wait_s)
        state.mode = cfg.single_mode
        state.idle_since = None
        state.yield_count += 1
        state.last_reason = why
        state.last_event_at = now
        state.history.append({"at": now, "action": "yield", "reason": why})
        return "yielded"

    # Currently in single mode (yielded)
    if busy:
        state.idle_since = None
        return "none"
    if state.idle_since is None:
        state.idle_since = now
        return "none"
    if now - state.idle_since < cfg.cooldown_s:
        return "none"
    if server_busy is not None and server_busy():
        return "defer_busy"
    # Promote back to dual only when co-tenant has stayed idle for cooldown_s and server has no active request.
    if not cfg.dry_run:
        ok = start_worker()
        if not ok:
            state.idle_since = now   # backoff before retrying start
            return "error"
        code = set_topology(cfg.dual_mode, reason="watchdog_restore: co-tenant idle", wait_s=0.0)
        if code == 409:
            # Request started racing us; stop worker so we don't leave unused VRAM parked while server is single.
            stop_worker()
            return "defer_busy"
        if code >= 400:
            stop_worker()
            state.idle_since = now
            return "error"
    state.mode = cfg.dual_mode
    state.idle_since = None
    state.restore_count += 1
    state.last_reason = "co-tenant idle"
    state.last_event_at = now
    state.history.append({"at": now, "action": "restore", "reason": "co-tenant idle"})
    return "restored"


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None,
               api_key: str | None = None, timeout: float = 30.0) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw or "{}")
        except ValueError:
            body = {"error": raw}
        return e.code, body


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Co-tenant GPU yield & auto-restore watchdog for Strata dual-node")
    ap.add_argument("--node-url", required=True, help="stage_node.py base URL, e.g. https://10.10.10.2:7840")
    ap.add_argument("--tls-dir", required=True, help="STRATA_STAGE_TLS directory for mutual TLS with stage_node.py")
    ap.add_argument("--server-url", required=True, help="Strata HTTP server base URL, e.g. http://127.0.0.1:8080")
    ap.add_argument("--api-key-file", default="", help="Path to Strata HTTP API key file (never printed)")
    ap.add_argument("--worker-port", type=int, default=7842, help="Remote stage worker TCP port")
    ap.add_argument("--worker-start-json", default="", help="JSON file with POST /start body for stage_node.py")
    ap.add_argument("--baseline-vram-mib", type=int, default=550)
    ap.add_argument("--vram-spike-mib", type=int, default=200)
    ap.add_argument("--sm-threshold", type=int, default=1)
    ap.add_argument("--min-free-mib", type=int, default=1200)
    ap.add_argument("--cooldown-s", type=float, default=90.0)
    ap.add_argument("--poll-s", type=float, default=1.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    # Import stage_node's TLS helper from the same tools directory
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import stage_node  # noqa: E402

    ctx = stage_node.tls_context(Path(a.tls_dir), server=False)
    api_key = Path(a.api_key_file).read_text(encoding="utf-8").strip() if a.api_key_file else os.environ.get("STRATA_API_KEY", "")
    start_body = json.loads(Path(a.worker_start_json).read_text(encoding="utf-8")) if a.worker_start_json else {"port": a.worker_port}

    def probe_gpu() -> dict:
        return stage_node.http_json(f"{a.node_url.rstrip('/')}/gpu", ctx=ctx, timeout=5.0)

    def stop_worker() -> None:
        stage_node.http_json(f"{a.node_url.rstrip('/')}/stop", ctx=ctx, body={"port": a.worker_port}, timeout=15.0)

    def start_worker() -> bool:
        r = stage_node.http_json(f"{a.node_url.rstrip('/')}/start", ctx=ctx, body=start_body, timeout=180.0)
        return bool(r.get("ok"))

    def set_topology(mode: str, reason: str, wait_s: float) -> int:
        code, _ = _http_json(f"{a.server_url.rstrip('/')}/topology", method="POST",
                             payload={"mode": mode, "reason": reason, "wait_s": wait_s},
                             api_key=api_key, timeout=max(30.0, wait_s + 120.0))
        return code

    def server_busy() -> bool:
        code, st = _http_json(f"{a.server_url.rstrip('/')}/status", method="GET", api_key=api_key, timeout=5.0)
        return code != 200 or bool(st.get("busy") or st.get("queued"))

    cfg = WatchdogConfig(baseline_vram_mib=a.baseline_vram_mib, vram_spike_mib=a.vram_spike_mib,
                         sm_threshold_pct=a.sm_threshold, min_free_mib=a.min_free_mib,
                         cooldown_s=a.cooldown_s, poll_s=a.poll_s, dry_run=a.dry_run)
    state = WatchdogState()
    code, tv = _http_json(f"{a.server_url.rstrip('/')}/topology", method="GET", api_key=api_key, timeout=5.0)
    if code == 200 and tv.get("mode"):
        state.mode = str(tv["mode"])

    print(f"[stage-yield-watchdog] started mode={state.mode} baseline={cfg.baseline_vram_mib}MiB "
          f"spike=+{cfg.vram_spike_mib}MiB cooldown={cfg.cooldown_s}s dry_run={cfg.dry_run}", flush=True)
    while True:
        try:
            act = step_once(state, cfg, time.monotonic(), probe_gpu=probe_gpu, stop_worker=stop_worker,
                            start_worker=start_worker, set_topology=set_topology, server_busy=server_busy)
            if act != "none":
                print(f"[stage-yield-watchdog] action={act} mode={state.mode} reason={state.last_reason}", flush=True)
        except Exception as e:
            print(f"[stage-yield-watchdog] poll error: {e}", flush=True)
        if a.once:
            return 0
        time.sleep(cfg.poll_s)


if __name__ == "__main__":
    raise SystemExit(main())
