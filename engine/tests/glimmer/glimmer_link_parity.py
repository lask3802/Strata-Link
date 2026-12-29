#!/usr/bin/env python3
"""Parity and negative-guard harness for Muse-Glimmer Strata-Link (loopback 2-process mTLS 1.3)."""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_port_open(port: int, proc: subprocess.Popen, timeout_s: float = 120.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"worker exited early with code {proc.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"worker did not open port {port} within {timeout_s}s")


def parse_ids_line(stdout: str) -> list[int]:
    for line in stdout.splitlines():
        if line.startswith("ids:"):
            return [int(x) for x in line.split()[1:]]
    raise RuntimeError(f"missing 'ids:' line in stdout:\n{stdout}")


def parse_serve_tokens(stdout: str) -> list[list[int]]:
    seqs: list[list[int]] = []
    cur: list[int] = []
    saw_ready = False
    for line in stdout.splitlines():
        if line.startswith("READY "):
            saw_ready = True
        elif line.startswith("T "):
            cur.append(int(line.split()[1]))
        elif line.startswith("DONE "):
            seqs.append(cur)
            cur = []
        elif line.startswith("ERR "):
            raise RuntimeError(f"--serve returned error: {line}")
    if not saw_ready:
        raise RuntimeError(f"--serve never printed READY:\n{stdout}")
    return seqs


def setup_mtls(exe: str, workdir: Path) -> tuple[Path, Path]:
    main_tls = workdir / "main-tls"
    worker_tls = workdir / "worker-tls"
    subprocess.run([exe, "--stage-keygen", str(main_tls), "glimmer-main"], check=True, capture_output=True)
    subprocess.run([exe, "--stage-keygen", str(worker_tls), "glimmer-worker"], check=True, capture_output=True)
    (main_tls / "peers").mkdir(parents=True, exist_ok=True)
    (worker_tls / "peers").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(worker_tls / "cert.pem", main_tls / "peers" / "worker.pem")
    shutil.copyfile(main_tls / "cert.pem", worker_tls / "peers" / "main.pem")
    return main_tls, worker_tls


def run_cli_case(exe: str, model: str, extra_args: list[str], env: dict[str, str], log_path: Path) -> list[int]:
    cmd = [exe, "--model", model] + extra_args
    res = subprocess.run(cmd, env=env, text=True, capture_output=True, check=False)
    log_path.write_text(f"CMD: {' '.join(cmd)}\nRC: {res.returncode}\n--- STDOUT ---\n{res.stdout}\n--- STDERR ---\n{res.stderr}\n")
    if res.returncode != 0:
        raise RuntimeError(f"command failed (rc={res.returncode}): see {log_path}\n{res.stderr[-800:]}")
    return parse_ids_line(res.stdout)


def main() -> int:
    if len(sys.argv) < 4:
        print(f"Usage: {sys.argv[0]} <strata-glimmer> <model.gguf> <out-dir> [cut=26] [ctx=8192] [kv=q8_0] [vram_gib=2.6]")
        return 2

    exe = sys.argv[1]
    model = sys.argv[2]
    out_dir = Path(sys.argv[3])
    cut = int(sys.argv[4]) if len(sys.argv) > 4 else 26
    ctx = int(sys.argv[5]) if len(sys.argv) > 5 else 8192
    kv = sys.argv[6] if len(sys.argv) > 6 else "q8_0"
    vram_gib = sys.argv[7] if len(sys.argv) > 7 else "2.6"
    other_model = sys.argv[8] if len(sys.argv) > 8 else ""

    out_dir.mkdir(parents=True, exist_ok=True)
    main_tls, worker_tls = setup_mtls(exe, out_dir)

    base_env = os.environ.copy()
    # Keep deterministic KV & chunking on both sides; cap VRAM per process when sharing one 8G card.
    base_env["GLIMMER_VRAM_GIB"] = vram_gib

    # 24-token prompt + 32 generated tokens
    prompt_csv = "200000,100,200,300,400,500,600,700,100,200,300,400,500,600,700,100,200,300,400,500,600,700,100,200"
    common = [
        "--ctx", str(ctx),
        "--kv", kv,
        "--kv-swa", "fp16",
        "--prefill-chunk", "128",
        "--cpu-ffn", "78",
    ]
    # Note: --cpu-ffn 78 makes both solo and 2-process loopback share identical CPU/GPU FFN split
    # regardless of per-process VRAM sharing on a single 8G card, AND keeps both processes <1.5 GiB VRAM each!
    if os.environ.get("GLIMMER_LINK_PARITY_GPU_FFN") == "1":
        common = ["--ctx", str(ctx), "--kv", kv, "--kv-swa", "fp16", "--prefill-chunk", "128"]

    # 1. Solo references (before starting worker so single 8 GiB GPU never shares VRAM with solo)
    solo_s0 = run_cli_case(
        exe, model,
        common + ["--suffix", "0", "--ids", prompt_csv, "--max-tokens", "24", "--temp", "0", "--seed", "42"],
        base_env, out_dir / "solo_s0.log",
    )
    solo_s1 = run_cli_case(
        exe, model,
        common + ["--suffix", "1", "--ids", prompt_csv, "--max-tokens", "24", "--temp", "0", "--seed", "42"],
        base_env, out_dir / "solo_s1.log",
    )
    if solo_s0 != solo_s1:
        raise RuntimeError(f"solo suffix=0 vs suffix=1 diverged:\n  s0={solo_s0}\n  s1={solo_s1}")

    serve_in = (
        f"GEN 16 temperature=0 seed=42 {prompt_csv}\n"
        f"GEN 16 temperature=0 seed=42 {prompt_csv},300,400\n"
        "QUIT\n"
    )
    solo_srv = subprocess.run(
        [exe, "--model", model] + common + ["--suffix", "1", "--serve"],
        input=serve_in, env=base_env, text=True, capture_output=True, check=False,
    )
    (out_dir / "solo_serve.log").write_text(f"RC: {solo_srv.returncode}\n" + solo_srv.stdout + "\n--- STDERR ---\n" + solo_srv.stderr)
    if solo_srv.returncode != 0:
        raise RuntimeError(f"solo --serve failed rc={solo_srv.returncode}: see {out_dir / 'solo_serve.log'}")
    solo_seqs = parse_serve_tokens(solo_srv.stdout)

    # 2. Start Stage Worker
    port = pick_free_port()
    w_env = base_env.copy()
    w_env["STRATA_STAGE_TLS"] = str(worker_tls)
    w_log = open(out_dir / "worker.log", "w")
    w_cmd = [exe, "--model", model] + common + [
        "--stage-worker", str(port),
        "--stage-begin", str(cut),
        "--stage-bind", "127.0.0.1",
    ]
    worker = subprocess.Popen(w_cmd, env=w_env, stdout=w_log, stderr=subprocess.STDOUT, text=True)
    try:
        wait_port_open(port, worker, timeout_s=180.0)

        m_env = base_env.copy()
        m_env["STRATA_STAGE_TLS"] = str(main_tls)
        link_args = ["--remote-stage", f"127.0.0.1:{port}", "--layer-split", str(cut)]

        # 2a. Link CLI parity (suffix=0)
        link_s0 = run_cli_case(
            exe, model,
            common + link_args + ["--suffix", "0", "--ids", prompt_csv, "--max-tokens", "24", "--temp", "0", "--seed", "42"],
            m_env, out_dir / "link_s0.log",
        )
        if link_s0 != solo_s0:
            raise RuntimeError(f"link suffix=0 mismatch!\n  solo={solo_s0}\n  link={link_s0}")

        # 2b. Link CLI parity (suffix=1 speculative lookahead over Strata-Link!)
        link_s1 = run_cli_case(
            exe, model,
            common + link_args + ["--suffix", "1", "--ids", prompt_csv, "--max-tokens", "24", "--temp", "0", "--seed", "42"],
            m_env, out_dir / "link_s1.log",
        )
        if link_s1 != solo_s0:
            raise RuntimeError(f"link suffix=1 mismatch!\n  solo={solo_s0}\n  link={link_s1}")

        # 2c. Link --serve line protocol + prefix reuse (2 consecutive GEN requests)
        link_srv = subprocess.run(
            [exe, "--model", model] + common + link_args + ["--suffix", "1", "--serve"],
            input=serve_in, env=m_env, text=True, capture_output=True, check=False,
        )
        (out_dir / "link_serve.log").write_text(f"RC: {link_srv.returncode}\n" + link_srv.stdout + "\n--- STDERR ---\n" + link_srv.stderr)
        if link_srv.returncode != 0:
            raise RuntimeError(f"link --serve failed rc={link_srv.returncode}: see {out_dir / 'link_serve.log'}")
        link_seqs = parse_serve_tokens(link_srv.stdout)
        if solo_seqs != link_seqs or len(solo_seqs) != 2:
            raise RuntimeError(f"--serve parity mismatch!\n  solo={solo_seqs}\n  link={link_seqs}")

        # 2d. Negative guards: mismatched cut, mismatched ctx, and optional mismatched model pack_hash
        guards_passed = 0
        bad_cut = subprocess.run(
            [exe, "--model", model] + common + ["--remote-stage", f"127.0.0.1:{port}", "--layer-split", str(cut - 1 if cut > 1 else cut + 1), "--ids", "200000", "--max-tokens", "2"],
            env=m_env, text=True, capture_output=True, check=False,
        )
        (out_dir / "bad_cut.log").write_text(bad_cut.stdout + "\n" + bad_cut.stderr)
        if bad_cut.returncode == 0:
            raise RuntimeError("expected mismatched layer cut to be refused")
        guards_passed += 1

        bad_ctx = subprocess.run(
            [exe, "--model", model, "--ctx", str(ctx // 2), "--kv", kv, "--kv-swa", "fp16", "--prefill-chunk", "128", "--cpu-ffn", "78",
             "--remote-stage", f"127.0.0.1:{port}", "--layer-split", str(cut), "--ids", "200000", "--max-tokens", "2"],
            env=m_env, text=True, capture_output=True, check=False,
        )
        (out_dir / "bad_ctx.log").write_text(bad_ctx.stdout + "\n" + bad_ctx.stderr)
        if bad_ctx.returncode == 0:
            raise RuntimeError("expected mismatched ctx to be refused")
        guards_passed += 1

        if other_model:
            bad_pack = subprocess.run(
                [exe, "--model", other_model] + common + link_args + ["--ids", "200000", "--max-tokens", "2"],
                env=m_env, text=True, capture_output=True, check=False,
            )
            (out_dir / "bad_pack.log").write_text(bad_pack.stdout + "\n" + bad_pack.stderr)
            if bad_pack.returncode == 0:
                raise RuntimeError("expected mismatched model pack_hash to be refused")
            guards_passed += 1

        total_toks = len(link_s0) + len(link_s1) + sum(len(s) for s in link_seqs)
        print(f"PASS glimmer_link_parity: cut={cut}/52 ctx={ctx} kv={kv} identical_tokens={total_toks}/{total_toks} "
              f"(cli_s0={len(link_s0)}, cli_s1={len(link_s1)}, serve_2turn={[len(s) for s in link_seqs]}, guards={guards_passed}/{guards_passed})")
        return 0
    finally:
        worker.terminate()
        try:
            worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            worker.kill()
        w_log.close()


if __name__ == "__main__":
    raise SystemExit(main())
