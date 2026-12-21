"""Nemotron Cascade 3 (nemotron_h_moe) engine adapter for Strata serve (`strata-nemotron3 --serve`).

The standalone `strata-nemotron3` binary speaks Strata's standard line protocol (token IDs in, token IDs out):
    INFO engine=strata-nemotron3-serve-0 arch=nemotron3 backend=cpu|cuda model=... layers=52 vocab=131072 threads=N session_reuse=1 images=0
    READY <max_ctx> stop
    GEN <max_new> [temperature=F top_p=F min_p=F top_k=N seed=N] <ids>
    [RESUME n]  PP <done> <total> <ms> <tok/s>  T <id> ...  STAT decode_tps=X prefill_tps=Y  DONE ...

All Nemotron Cascade 3 hooks are strictly opt-in behind `is_nemotron3(cfg)` / `is_nemotron3_exe(exe)`,
leaving default Flash-Next / Qwen4 / Inkling / Ling / NemoChonk paths completely unchanged.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ARCH = "nemotron3"
EXE_PREFIX = "strata-nemotron3"
REFERENCE = "component:strata-nemotron3"

# <|im_end|> (token id 11 in official Tekken/GPT2 GGUF)
END_TEXTS = ("<|im_end|>",)

DEFAULT_THINKING = "on"
READY_WINDOW_S = 300.0
NO_IMAGES_REPLY = "Nemotron Cascade 3 is text-only and does not accept images."

REFUSED = {
    "logprobs": "logprobs: not supported by the Nemotron Cascade 3 engine",
    "logit_bias": "logit_bias: not supported by the Nemotron Cascade 3 engine",
    "repetition_penalty": "repetition_penalty: not supported by the Nemotron Cascade 3 engine",
    "frequency_penalty": "frequency_penalty: not supported by the Nemotron Cascade 3 engine",
    "presence_penalty": "presence_penalty: not supported by the Nemotron Cascade 3 engine",
}

STAT_KEYS = ("decode_tps", "prefill_tps")
_PROBES: dict = {}


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_nemotron3(cfg: dict | None) -> bool:
    """True when a run config targets the Nemotron Cascade 3 engine."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") in (ARCH, "nemotron_h_moe", "nemotron_h"):
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_nemotron3_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


def is_nemotron3_model_path(path) -> bool:
    """True when a model path names a Nemotron Cascade 3 GGUF file."""
    name = _base(path)
    if not name.endswith(".gguf"):
        return False
    return "nemotron" in name and ("cascade-3" in name or "cascade_3" in name or "nemotron-3" in name or "nemotron_3" in name)


def thinking_default(cfg: dict | None) -> str:
    word = str((cfg or {}).get("thinking") or DEFAULT_THINKING).strip().lower()
    return "on" if word in ("on", "true", "1", "yes", "high") else "off"


def config_effort(cfg: dict | None) -> str | None:
    if isinstance(cfg, dict) and cfg.get("reasoning_effort") is not None:
        return None
    return "high" if thinking_default(cfg) == "on" else "none"


def parse_info(text: str) -> dict:
    """Parse `strata-nemotron3 --info FILE --kv` single-line output."""
    for line in str(text or "").splitlines():
        if line.startswith("arch="):
            return dict(p.split("=", 1) for p in line.split() if "=" in p)
    return {}


def probe(exe: str | None, args: list, cfg: dict | None = None, timeout: float = 30.0) -> dict | None:
    model = next((args[i + 1] for i, a in enumerate(args) if a in ("--model", "-m") and i + 1 < len(args)), None)
    if not exe or not model or not Path(str(exe)).is_file():
        return None
    try:
        st = Path(str(exe)).stat()
        key = (str(exe), st.st_mtime_ns, st.st_size, str(model))
    except OSError:
        return None
    if key in _PROBES:
        return _PROBES[key]
    from strata_control.childenv import quiet_crash_env
    env = quiet_crash_env(dict(os.environ))
    dirs = [d for d in ((cfg or {}).get("lib_dirs") or []) if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    try:
        done = subprocess.run(
            [str(exe), "--info", str(model), "--kv"],
            capture_output=True, text=True, errors="replace", timeout=timeout, env=env,
        )
        info = parse_info(done.stdout) if done.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        info = None
    _PROBES[key] = info or None
    return _PROBES[key]


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """Return engine CLI args for `strata-nemotron3 --serve`, preserving user_args and translating --pool-workers."""
    del exe, announce
    from strata_control import user_args
    args = [str(a) for a in cfg["args"] if str(a) != "--serve"]
    mine = user_args.capture(cfg)
    if mine:
        args = [str(a) for a in user_args.merge(args, mine) if str(a) != "--serve"]
    args = ["--model" if arg == "--native" else arg for arg in args]
    if "--pool-workers" in args:
        pw_val = None
        out_args: list[str] = []
        i = 0
        while i < len(args):
            if args[i] == "--pool-workers":
                if i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
                    pw_val = str(args[i + 1])
                    i += 2
                else:
                    i += 1
            else:
                out_args.append(args[i])
                i += 1
        args = out_args
        if pw_val and pw_val.isdigit() and int(pw_val) > 0 and "--threads" not in args:
            args += ["--threads", pw_val]
    return args


def ready_window(cfg: dict | None) -> float | None:
    return None if isinstance(cfg, dict) and cfg.get("engine_ready_s") is not None else READY_WINDOW_S


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--model", "-m", "--native"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def parse_stat(line: str) -> dict:
    out: dict = {}
    for tok in str(line).split()[1:]:
        key, eq, value = tok.partition("=")
        if eq and key in STAT_KEYS:
            try:
                out[key] = float(value)
            except ValueError:
                pass
    return out


def refuse(engine, req: dict) -> None:
    if getattr(engine, "nemotron3_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if not isinstance(req, dict):
        return
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])
    v = req.get("repetition_penalty")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != 1.0:
        raise ValueError(REFUSED["repetition_penalty"])
    for key in ("frequency_penalty", "presence_penalty"):
        v = req.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != 0.0:
            raise ValueError(REFUSED[key])


def end_ids(tokenizer) -> set[int]:
    ids = set()
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


def stats_view(info: dict | None, last: dict | None, stat: dict | None) -> dict:
    info, last, stat = info or {}, last or {}, stat or {}
    return {
        "backend": info.get("backend"),
        "layers": info.get("layers"),
        "vocab": info.get("vocab"),
        "threads": info.get("threads"),
        "images": False,
        "last_request": {
            "decode_tok_s": stat.get("decode_tps"),
            "prefill_tok_s": stat.get("prefill_tps"),
            "reused": last.get("reused"),
        },
    }
