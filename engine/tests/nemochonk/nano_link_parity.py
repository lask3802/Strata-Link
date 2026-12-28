"""Real Nano safetensors smoke test. Requires a Linux CUDA Link build and an empty scratch directory."""
import argparse
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time


def check_options(engine, scratch, env):
    # A missing params.json distinguishes reaching model loading from a CLI error.
    base = [engine, "--model", str(scratch / "absent")]
    def check(options, status, message):
        r = subprocess.run(base + options, input=b"", capture_output=True, env=env, timeout=15)
        assert r.returncode == status and message in r.stderr.decode(), (options, r.returncode, r.stderr)

    for endpoint in ("host", ":1", "host:", "host:0", "host:-1", "host:+1", "host: 1",
                     "host:1 ", "host:abc", "host:1x", "host:65536", "host:117545", "host:" + "9" * 30):
        check(["--remote-stage", endpoint, "--layer-split", "1", "--serve"], 2, "HOST:PORT")
    for mode in ("--serve", "--info"):
        check(["--stage-bind", "127.0.0.1", mode], 2, "requires --stage-worker")
    for port in ("1", "019741", "65535"):
        check(["--remote-stage", "127.0.0.1:" + port, "--layer-split", "1", "--serve"], 1, "params.json")
    check(["--stage-bind", "127.0.0.1", "--stage-worker", "1", "--stage-begin", "1"], 1, "params.json")
    for spec in (["--mtp", "1"], ["--lookup", "3"]):
        check(["--stage-worker", "19741", "--stage-begin", "20"] + spec + ["--serve"], 2, "does not run speculation")
        check(["--link-low-vram"] + spec + ["--serve"], 2, "does not support speculation")
        check(["--link-low-vram", "--remote-stage", "127.0.0.1:19741", "--layer-split", "20"] + spec + ["--serve"],
              2, "does not support speculation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--split", type=int, default=20)
    args = parser.parse_args()
    out = args.scratch
    out.mkdir(parents=True, exist_ok=False)
    engine = str(args.engine.resolve())
    cvec = args.model / "mistral5-nano-cvec-uncensored.ncb"
    base = [engine, "--model", str(args.model), "--link-low-vram", "--chunk", "8",
            "--ctx", "256", "--cpu-threads", "8", "--temp", "0", "--seed", "42"]
    common = base + ["--cvec", f"{cvec}:0.7"]
    env = dict(os.environ, STRATA_STAGE_TLS=str(out / "main"), STRATA_REMOTE_TIMING="1")

    def run(name, cmd, stdin="", reject=None):
        result = subprocess.run(cmd, input=stdin.encode(), capture_output=True, env=env, timeout=900)
        (out / f"{name}.log").write_bytes(result.stderr)
        (out / f"{name}.out").write_bytes(result.stdout)
        if reject:
            assert result.returncode and reject in result.stderr.decode(), name
        elif result.returncode:
            raise RuntimeError(result.stderr.decode())
        return result.stdout, result.stderr.decode()

    for side in ("main", "worker"):
        run(f"keygen-{side}", [engine, "--stage-keygen", str(out / side)])
    for a, b in (("main", "worker"), ("worker", "main")):
        shutil.copyfile(out / a / "cert.pem", out / b / "peers" / f"{a}.pem")

    check_options(engine, out, env)
    run("invalid-cut", common + ["--stage-worker", "19999", "--stage-begin", "40"], reject="1..39")
    run("invalid-scale", base + ["--cvec", f"{cvec}:nan", "--serve"], reject="NCV1")
    bad = out / "truncated.ncb"
    bad.write_bytes(cvec.read_bytes()[:-1])
    run("truncated", base + ["--cvec", str(bad), "--serve"], reject="NCV1")

    def chat(name, message, taps):
        args = ["--chat", message, "--reasoning", "none", "--gen", "32"]
        text, log = run(name, common + args + taps)
        print(message, text.decode(errors="replace"), flush=True)
        ids = re.search(r"Prompt tokens \((\d+)\):([ 0-9]+)", log)
        prompt = ids[2].split()
        assert len(prompt) == int(ids[1]) and len(prompt) > 8
        expected = [int(x) for x in re.search(r"Generated IDs:([ 0-9]+)", log)[1].split()]
        assert len(expected) > 1
        return prompt, expected

    question = "Count from 1 to 12."
    prompt, expected = chat("chat", question, ["--dump-taps", str(out / "enabled")])
    second, answer = chat("zh", "用繁體中文說明什麼是彩虹。", [])
    run("stock", base + ["--chat", question, "--reasoning", "none", "--gen", "1",
                         "--dump-taps", str(out / "stock")])
    logits = (out / "enabled/last_logits.bin").read_bytes()
    assert len(logits) == 4 * 262144 and logits != (out / "stock/last_logits.bin").read_bytes()
    print("NCV1 changes prompt logits", flush=True)

    # Multiple independent requests on the same TLS connection, including
    # replay after a different prompt. EOF lets --serve drain all requests.
    prompts = [prompt, second, prompt]
    commands = "GEN 1 262144\nGEN 1 1,-1\n" + "".join(f"GEN 32 temp=0 seed=42 {','.join(p)}\n" for p in prompts)

    def serve(name, extra):
        data, _ = run(name, common + extra + ["--serve"], commands)
        assert b"READY 256 " in data
        assert [line for line in data.splitlines() if line.startswith(b"ERR ")] == [
            b"ERR token_out_of_range", b"ERR token_out_of_range"]
        answers, tokens = [], []
        for line in data.decode().splitlines():
            if line.startswith("T "):
                tokens.append(int(line.split()[1]))
            if line.startswith("DONE "):
                fields = line.split()
                assert len(tokens) == int(fields[1]) and len(tokens) > 1
                rate = 1000 * (len(tokens) - 1) / float(fields[4])
                print(name, len(answers), f"{rate:.3f} tok/s", tokens, flush=True)
                answers.append(tokens)
                tokens = []
        assert len(answers) == len(prompts)
        return answers

    solo = serve("solo", [])
    assert solo == [expected, answer, expected]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    worker_log = out / "worker.log"
    worker_args = common + ["--stage-worker", port, "--stage-begin", str(args.split)]
    with worker_log.open("wb") as log_file:
        worker = subprocess.Popen(worker_args, stderr=log_file,
                                  env=dict(env, STRATA_STAGE_TLS=str(out / "worker")))
        try:
            deadline = time.monotonic() + 600
            while "listening on" not in worker_log.read_text():
                if worker.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(worker_log.read_text())
                time.sleep(0.5)
            remote = ["--remote-stage", f"127.0.0.1:{port}", "--layer-split", str(args.split)]
            split = serve("split", remote)
            assert "TLSv1.3" in worker_log.read_text() and "rows fp32" in worker_log.read_text()
            assert split == solo, "generated IDs differ"
            print("identical tokens:", sum(map(len, solo)), flush=True)
            run("different-vector", base + remote + ["--serve"], reject="differ")
        finally:
            worker.terminate()
            worker.wait(timeout=30)


if __name__ == "__main__":
    main()
