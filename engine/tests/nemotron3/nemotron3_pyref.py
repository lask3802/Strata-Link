#!/usr/bin/env python3
"""Exact NumPy reference & end-to-end parity test for strata-nemotron3 (nemotron_h_moe).

Verifies:
  1. F32 miniature Nemotron-H MoE ("ME*ME": 2 Mamba-2 + 2 ReLU^2 MoE + 1 NoPE GQA)
     exact logit parity (< 1e-4 max abs diff) & 16-token greedy generation parity
     against modeling_nemotron_h.py math, across both single-token (--batch 1) and
     batched prefill (--batch 4).
  2. Q4_0 / Q8_0 quantized GGUF loading & parity (matching real QK=32 GGUF layout).
  3. --serve protocol: INFO/READY, GEN, multi-turn RESUME prefix-cache parity vs cold run,
     rewind/reset on divergent prompt, ERR handling, and QUIT.
"""
from __future__ import annotations

import argparse
import math
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# GGUF constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

T_UINT32 = 4
T_FLOAT32 = 6
T_BOOL = 7
T_STRING = 8
T_ARRAY = 9

GGML_F32 = 0
GGML_Q4_0 = 2
GGML_Q8_0 = 8


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(k: str, vtype: int, val) -> bytes:
    out = _pack_str(k) + struct.pack("<I", vtype)
    if vtype == T_UINT32:
        out += struct.pack("<I", int(val))
    elif vtype == T_FLOAT32:
        out += struct.pack("<f", float(val))
    elif vtype == T_BOOL:
        out += struct.pack("<B", 1 if val else 0)
    elif vtype == T_STRING:
        out += _pack_str(str(val))
    elif vtype == T_ARRAY:
        elem_type, items = val
        out += struct.pack("<IQ", elem_type, len(items))
        for it in items:
            if elem_type == T_UINT32:
                out += struct.pack("<I", int(it))
            elif elem_type == T_STRING:
                out += _pack_str(str(it))
            else:
                raise ValueError(f"unsupported array elem type {elem_type}")
    else:
        raise ValueError(f"unsupported kv type {vtype}")
    return out


def quantize_q4_0(arr: np.ndarray) -> Tuple[bytes, np.ndarray]:
    """Quantize float32 array (last dim divisible by 32) to GGML Q4_0 and return (raw_bytes, dequant_f32)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    nb = flat.shape[0]
    out = bytearray(nb * 18)
    deq = np.empty_like(flat)
    for i in range(nb):
        blk = flat[i]
        idx = int(np.argmax(np.abs(blk)))
        maxv = float(blk[idx])
        d = maxv / -8.0
        id_ = (1.0 / d) if d != 0.0 else 0.0
        d16 = np.float16(d)
        d_f32 = float(d16)
        struct.pack_into("<H", out, i * 18, int(d16.view(np.uint16)))
        for j in range(16):
            x0 = float(blk[j]) * id_
            x1 = float(blk[j + 16]) * id_
            q0 = min(15, max(0, int(x0 + 8.5)))
            q1 = min(15, max(0, int(x1 + 8.5)))
            out[i * 18 + 2 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
            deq[i, j] = (q0 - 8) * d_f32
            deq[i, j + 16] = (q1 - 8) * d_f32
    return bytes(out), deq.reshape(arr.shape)


def quantize_q8_0(arr: np.ndarray) -> Tuple[bytes, np.ndarray]:
    """Quantize float32 array (last dim divisible by 32) to GGML Q8_0 and return (raw_bytes, dequant_f32)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    nb = flat.shape[0]
    out = bytearray(nb * 34)
    deq = np.empty_like(flat)
    for i in range(nb):
        blk = flat[i]
        amax = float(np.max(np.abs(blk)))
        d = amax / 127.0
        id_ = (1.0 / d) if d != 0.0 else 0.0
        d16 = np.float16(d)
        d_f32 = float(d16)
        struct.pack_into("<H", out, i * 34, int(d16.view(np.uint16)))
        qs = np.clip(np.rint(blk * id_), -127, 127).astype(np.int8)
        out[i * 34 + 2 : i * 34 + 34] = qs.tobytes()
        deq[i] = qs.astype(np.float32) * d_f32
    return bytes(out), deq.reshape(arr.shape)


def write_gguf(path: Path, kvs: List[Tuple[str, int, object]], tensors: List[Tuple[str, Tuple[int, ...], int, bytes]]):
    """Write a GGUF v3 file. Tensor shapes are given in GGUF ne0, ne1, ... (innermost-first) order."""
    hdr = bytearray()
    hdr += GGUF_MAGIC
    hdr += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
    for k, vt, v in kvs:
        hdr += _pack_kv(k, vt, v)

    offsets: List[int] = []
    cur = 0
    for _, _, _, raw in tensors:
        offsets.append(cur)
        cur += len(raw)
        rem = cur % GGUF_ALIGN
        if rem:
            cur += GGUF_ALIGN - rem

    for (name, ne_shape, gtype, _), off in zip(tensors, offsets):
        hdr += _pack_str(name)
        hdr += struct.pack("<I", len(ne_shape))
        for dim in ne_shape:
            hdr += struct.pack("<Q", int(dim))
        hdr += struct.pack("<IQ", int(gtype), int(off))

    rem = len(hdr) % GGUF_ALIGN
    if rem:
        hdr += b"\x00" * (GGUF_ALIGN - rem)

    with open(path, "wb") as f:
        f.write(hdr)
        for _, _, _, raw in tensors:
            f.write(raw)
            r = len(raw) % GGUF_ALIGN
            if r:
                f.write(b"\x00" * (GGUF_ALIGN - r))


class MiniNemotron3:
    """Miniature Nemotron Cascade 3 fixture (pattern ME*ME) + exact NumPy forward pass."""

    def __init__(self, seed: int = 1234, quantize: bool = False):
        self.rng = np.random.default_rng(seed)
        self.quantize = quantize
        self.pattern = "ME*ME"
        self.n_layers = len(self.pattern)
        self.D = 64
        self.V = 128
        self.max_ctx = 256
        self.rms_eps = 1e-5

        # Mamba-2
        self.conv_k = 4
        self.ssm_state = 16
        self.ssm_groups = 2
        self.ssm_heads = 8
        self.ssm_head_dim = 8
        self.ssm_inner = self.ssm_heads * self.ssm_head_dim  # 64
        self.ssm_conv_dim = self.ssm_inner + 2 * self.ssm_groups * self.ssm_state  # 128
        self.ssm_in_dim = self.ssm_inner + self.ssm_conv_dim + self.ssm_heads  # 200

        # MoE
        self.n_expert = 8
        self.n_expert_used = 3
        self.n_expert_shared = 1
        self.expert_ff = 64
        self.shared_ff = 96
        self.routed_scale = 2.5

        # Attention (NoPE GQA)
        self.n_head = 4
        self.n_head_kv = 2
        self.head_dim = 16

        self.weights: Dict[str, np.ndarray] = {}
        self.gguf_tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = []
        self._build()

    def _randn(self, shape, scale=0.08) -> np.ndarray:
        return (self.rng.standard_normal(shape) * scale).astype(np.float32)

    def _add_tensor(self, name: str, arr: np.ndarray, qtype: int = GGML_F32):
        # arr is numpy row-major (outer..., inner). GGUF shape is reversed: (ne0=inner, ne1, ...)
        ne = tuple(reversed(arr.shape))
        if qtype == GGML_Q4_0:
            raw, deq = quantize_q4_0(arr)
            self.weights[name] = deq
            self.gguf_tensors.append((name, ne, GGML_Q4_0, raw))
        elif qtype == GGML_Q8_0:
            raw, deq = quantize_q8_0(arr)
            self.weights[name] = deq
            self.gguf_tensors.append((name, ne, GGML_Q8_0, raw))
        else:
            f32 = np.ascontiguousarray(arr, dtype=np.float32)
            self.weights[name] = f32
            self.gguf_tensors.append((name, ne, GGML_F32, f32.tobytes()))

    def _build(self):
        q_lin = GGML_Q4_0 if self.quantize else GGML_F32
        q_emb = GGML_Q8_0 if self.quantize else GGML_F32

        self._add_tensor("token_embd.weight", self._randn((self.V, self.D), 0.25), q_emb)
        self._add_tensor("output_norm.weight", (1.0 + self._randn((self.D,), 0.05)), GGML_F32)
        self._add_tensor("output.weight", self._randn((self.V, self.D), 0.15), q_emb)

        for l, ch in enumerate(self.pattern):
            lp = f"blk.{l}."
            self._add_tensor(lp + "attn_norm.weight", (1.0 + self._randn((self.D,), 0.05)), GGML_F32)
            if ch == "M":
                self._add_tensor(lp + "ssm_in.weight", self._randn((self.ssm_in_dim, self.D), 0.12), q_lin)
                self._add_tensor(lp + "ssm_conv1d.weight", self._randn((self.ssm_conv_dim, self.conv_k), 0.2), GGML_F32)
                self._add_tensor(lp + "ssm_conv1d.bias", self._randn((self.ssm_conv_dim,), 0.05), GGML_F32)
                self._add_tensor(lp + "ssm_dt.bias", self._randn((self.ssm_heads,), 0.3) - 1.0, GGML_F32)
                # GGUF stores ssm_a = -exp(A_log) (negative) with shape [n_heads, 1] -> GGUF [1, n_heads]
                a_neg = -np.exp(self._randn((self.ssm_heads, 1), 0.2))
                self._add_tensor(lp + "ssm_a", a_neg, GGML_F32)
                self._add_tensor(lp + "ssm_d", (1.0 + self._randn((self.ssm_heads, 1), 0.1)), GGML_F32)
                self._add_tensor(lp + "ssm_norm.weight", (1.0 + self._randn((self.ssm_groups, self.ssm_inner // self.ssm_groups), 0.05)), GGML_F32)
                self._add_tensor(lp + "ssm_out.weight", self._randn((self.D, self.ssm_inner), 0.12), q_lin)
            elif ch == "E":
                self._add_tensor(lp + "ffn_gate_inp.weight", self._randn((self.n_expert, self.D), 0.2), GGML_F32)
                self._add_tensor(lp + "exp_probs_b.bias", self._randn((self.n_expert,), 0.05), GGML_F32)
                self._add_tensor(lp + "ffn_up_exps.weight", self._randn((self.n_expert, self.expert_ff, self.D), 0.12), q_lin)
                self._add_tensor(lp + "ffn_down_exps.weight", self._randn((self.n_expert, self.D, self.expert_ff), 0.12), q_lin)
                self._add_tensor(lp + "ffn_up_shexp.weight", self._randn((self.shared_ff, self.D), 0.12), q_lin)
                self._add_tensor(lp + "ffn_down_shexp.weight", self._randn((self.D, self.shared_ff), 0.12), q_lin)
            elif ch == "*":
                self._add_tensor(lp + "attn_q.weight", self._randn((self.n_head * self.head_dim, self.D), 0.12), q_lin)
                self._add_tensor(lp + "attn_k.weight", self._randn((self.n_head_kv * self.head_dim, self.D), 0.12), q_lin)
                self._add_tensor(lp + "attn_v.weight", self._randn((self.n_head_kv * self.head_dim, self.D), 0.12), q_lin)
                self._add_tensor(lp + "attn_output.weight", self._randn((self.D, self.n_head * self.head_dim), 0.12), q_lin)

    def save_gguf(self, path: Path):
        p = "nemotron_h_moe."
        ff_arr = [0 for _ in self.pattern]
        kv_arr = [self.n_head_kv if ch == "*" else 0 for ch in self.pattern]
        kvs = [
            ("general.architecture", T_STRING, "nemotron_h_moe"),
            ("general.name", T_STRING, "Mini-Nemotron-Cascade-3-Test"),
            (p + "block_count", T_UINT32, self.n_layers),
            (p + "embedding_length", T_UINT32, self.D),
            (p + "context_length", T_UINT32, self.max_ctx),
            (p + "vocab_size", T_UINT32, self.V),
            (p + "attention.layer_norm_rms_epsilon", T_FLOAT32, self.rms_eps),
            (p + "attention.head_count", T_UINT32, self.n_head),
            (p + "attention.head_count_kv", T_ARRAY, (T_UINT32, kv_arr)),
            (p + "attention.key_length", T_UINT32, self.head_dim),
            (p + "attention.value_length", T_UINT32, self.head_dim),
            (p + "rope.scaling.finetuned", T_BOOL, False),
            (p + "ssm.conv_kernel", T_UINT32, self.conv_k),
            (p + "ssm.state_size", T_UINT32, self.ssm_state),
            (p + "ssm.group_count", T_UINT32, self.ssm_groups),
            (p + "ssm.inner_size", T_UINT32, self.ssm_inner),
            (p + "ssm.time_step_rank", T_UINT32, self.ssm_heads),
            (p + "feed_forward_length", T_ARRAY, (T_UINT32, ff_arr)),
            (p + "expert_count", T_UINT32, self.n_expert),
            (p + "expert_used_count", T_UINT32, self.n_expert_used),
            (p + "expert_shared_count", T_UINT32, self.n_expert_shared),
            (p + "expert_group_count", T_UINT32, 1),
            (p + "expert_group_used_count", T_UINT32, 1),
            (p + "expert_feed_forward_length", T_UINT32, self.expert_ff),
            (p + "expert_shared_feed_forward_length", T_UINT32, self.shared_ff),
            (p + "expert_weights_norm", T_BOOL, True),
            (p + "expert_weights_scale", T_FLOAT32, self.routed_scale),
            ("tokenizer.ggml.bos_token_id", T_UINT32, 1),
            ("tokenizer.ggml.eos_token_id", T_UINT32, 11),
            ("tokenizer.ggml.padding_token_id", T_UINT32, 11),
            ("tokenizer.ggml.add_bos_token", T_BOOL, True),
        ]
        write_gguf(path, kvs, self.gguf_tensors)

    @staticmethod
    def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
        ms = np.mean(x.astype(np.float64) ** 2)
        return (x / math.sqrt(ms + eps)).astype(np.float32) * w

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        return (x / (1.0 + np.exp(-x))).astype(np.float32)

    @staticmethod
    def _softplus(x: np.ndarray) -> np.ndarray:
        return np.where(x > 20.0, x, np.log1p(np.exp(x))).astype(np.float32)

    @staticmethod
    def _relu2(x: np.ndarray) -> np.ndarray:
        r = np.maximum(x, 0.0)
        return (r * r).astype(np.float32)

    def forward_sequence(self, ids: List[int]) -> Tuple[np.ndarray, List[int]]:
        """Run exact sequential NemotronHForCausalLM reference and return final logits."""
        conv_state = {l: np.zeros((self.ssm_conv_dim, self.conv_k - 1), dtype=np.float32)
                      for l, ch in enumerate(self.pattern) if ch == "M"}
        ssm_state = {l: np.zeros((self.ssm_heads, self.ssm_head_dim, self.ssm_state), dtype=np.float32)
                     for l, ch in enumerate(self.pattern) if ch == "M"}
        k_cache = {l: [] for l, ch in enumerate(self.pattern) if ch == "*"}
        v_cache = {l: [] for l, ch in enumerate(self.pattern) if ch == "*"}

        def step(tok: int) -> np.ndarray:
            x = self.weights["token_embd.weight"][tok].copy()
            for l, ch in enumerate(self.pattern):
                lp = f"blk.{l}."
                xn = self._rmsnorm(x, self.weights[lp + "attn_norm.weight"], self.rms_eps)
                if ch == "M":
                    proj = self.weights[lp + "ssm_in.weight"] @ xn
                    z = proj[: self.ssm_inner]
                    xbc = proj[self.ssm_inner : self.ssm_inner + self.ssm_conv_dim]
                    dt_in = proj[self.ssm_inner + self.ssm_conv_dim :]

                    st = conv_state[l]
                    win = np.concatenate([st, xbc[:, None]], axis=1)  # [conv_dim, K]
                    conv_out = np.sum(win * self.weights[lp + "ssm_conv1d.weight"], axis=1) + self.weights[lp + "ssm_conv1d.bias"]
                    conv_state[l] = win[:, 1:].copy()
                    xbc_act = self._silu(conv_out)

                    x_h = xbc_act[: self.ssm_inner].reshape(self.ssm_heads, self.ssm_head_dim)
                    B_g = xbc_act[self.ssm_inner : self.ssm_inner + self.ssm_groups * self.ssm_state].reshape(self.ssm_groups, self.ssm_state)
                    C_g = xbc_act[self.ssm_inner + self.ssm_groups * self.ssm_state :].reshape(self.ssm_groups, self.ssm_state)

                    dt = self._softplus(dt_in + self.weights[lp + "ssm_dt.bias"])
                    A = self.weights[lp + "ssm_a"].reshape(-1)
                    D_skip = self.weights[lp + "ssm_d"].reshape(-1)
                    dA = np.exp(dt * A)

                    rep = self.ssm_heads // self.ssm_groups
                    B = np.repeat(B_g, rep, axis=0)
                    C = np.repeat(C_g, rep, axis=0)
                    ssm_state[l] = ssm_state[l] * dA[:, None, None] + (dt[:, None] * x_h)[:, :, None] * B[:, None, :]
                    y = np.einsum("hdn,hn->hd", ssm_state[l], C) + D_skip[:, None] * x_h
                    y = y.reshape(-1)

                    # MambaRMSNormGated(norm_before_gate=False): gate first, then group RMSNorm * w
                    yg = y * self._silu(z)
                    gs = self.ssm_inner // self.ssm_groups
                    nw = self.weights[lp + "ssm_norm.weight"].reshape(-1)
                    yn = np.empty_like(yg)
                    for g in range(self.ssm_groups):
                        sl = slice(g * gs, (g + 1) * gs)
                        yn[sl] = self._rmsnorm(yg[sl], nw[sl], self.rms_eps)
                    x = x + (self.weights[lp + "ssm_out.weight"] @ yn)

                elif ch == "E":
                    r_logits = self.weights[lp + "ffn_gate_inp.weight"] @ xn
                    scores = 1.0 / (1.0 + np.exp(-r_logits))
                    choice = scores + self.weights[lp + "exp_probs_b.bias"]
                    top_idx = np.argsort(-choice, kind="stable")[: self.n_expert_used]
                    top_w = scores[top_idx]
                    top_w = (top_w / (np.sum(top_w) + 1e-20)) * self.routed_scale

                    acc = np.zeros_like(x)
                    for e, w in zip(top_idx, top_w):
                        h_up = self._relu2(self.weights[lp + "ffn_up_exps.weight"][e] @ xn)
                        acc += float(w) * (self.weights[lp + "ffn_down_exps.weight"][e] @ h_up)
                    sh_up = self._relu2(self.weights[lp + "ffn_up_shexp.weight"] @ xn)
                    acc += self.weights[lp + "ffn_down_shexp.weight"] @ sh_up
                    x = x + acc

                elif ch == "*":
                    q = (self.weights[lp + "attn_q.weight"] @ xn).reshape(self.n_head, self.head_dim)
                    k = (self.weights[lp + "attn_k.weight"] @ xn).reshape(self.n_head_kv, self.head_dim)
                    v = (self.weights[lp + "attn_v.weight"] @ xn).reshape(self.n_head_kv, self.head_dim)
                    k_cache[l].append(k)
                    v_cache[l].append(v)
                    K_mat = np.stack(k_cache[l], axis=0)  # [T, Hkv, hd]
                    V_mat = np.stack(v_cache[l], axis=0)
                    gqa = self.n_head // self.n_head_kv
                    scale = 1.0 / math.sqrt(self.head_dim)
                    ctx = np.empty_like(q)
                    for h in range(self.n_head):
                        hkv = h // gqa
                        sc = (K_mat[:, hkv, :] @ q[h]) * scale
                        sc = sc - np.max(sc)
                        pr = np.exp(sc)
                        pr /= np.sum(pr)
                        ctx[h] = pr @ V_mat[:, hkv, :]
                    x = x + (self.weights[lp + "attn_output.weight"] @ ctx.reshape(-1))

            xf = self._rmsnorm(x, self.weights["output_norm.weight"], self.rms_eps)
            return (self.weights["output.weight"] @ xf).astype(np.float32)

        logits = None
        for t in ids:
            logits = step(t)
        assert logits is not None
        return logits, [int(np.argmax(logits))]

    def greedy_generate(self, prompt: List[int], n_gen: int) -> List[int]:
        ids = list(prompt)
        out = []
        for _ in range(n_gen):
            logits, _ = self.forward_sequence(ids)
            nxt = int(np.argmax(logits))
            out.append(nxt)
            if nxt == 11:
                break
            ids.append(nxt)
        return out


def run_cli(exe: str, model: Path, ids: List[int], gen: int, batch: int, dump_logits: Path | None = None) -> List[int]:
    cmd = [
        exe,
        "--model", str(model),
        "--ids", ",".join(str(i) for i in ids),
        "--gen", str(gen),
        "--batch", str(batch),
        "--kv", "fp32",
        "--threads", "2",
        "--temp", "0",
    ]
    if dump_logits is not None:
        cmd += ["--dump-logits", str(dump_logits)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    line = res.stdout.strip()
    if not line:
        return []
    return [int(x) for x in line.split(",") if x.strip()]


def test_serve_protocol(exe: str, model: Path, prompt1: List[int], prompt2: List[int], prompt3: List[int]):
    # Cold reference for prompt2 and prompt3
    cold2 = run_cli(exe, model, prompt2, gen=8, batch=4)
    cold3 = run_cli(exe, model, prompt3, gen=8, batch=4)

    proc = subprocess.Popen(
        [exe, "--model", str(model), "--serve", "--ctx", "128", "--threads", "2", "--batch", "4", "--kv", "fp32"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin and proc.stdout
    info_line = proc.stdout.readline().strip()
    ready_line = proc.stdout.readline().strip()
    assert info_line.startswith("INFO ") and "arch=nemotron3" in info_line, f"bad INFO: {info_line}"
    assert ready_line.startswith("READY 128 stop"), f"bad READY: {ready_line}"

    def send_gen(ids: List[int], max_new: int):
        proc.stdin.write(f"GEN {max_new} temperature=0 {','.join(map(str, ids))}\n")
        proc.stdin.flush()
        toks = []
        resumed = 0
        done = None
        while True:
            ln = proc.stdout.readline().strip()
            if ln.startswith("RESUME "):
                resumed = int(ln.split()[1])
            elif ln.startswith("T "):
                toks.append(int(ln.split()[1]))
            elif ln.startswith("DONE "):
                done = ln
                break
            elif ln.startswith("ERR "):
                raise AssertionError(f"unexpected ERR: {ln}")
        return toks, resumed, done

    # Turn 1
    t1, r1, _ = send_gen(prompt1, 4)
    assert r1 == 0 and len(t1) == 4
    # Turn 2 extends Turn 1 + its generated tokens? No, prompt2 = prompt1 + t1 + [7, 8] -> MUST RESUME!
    ext_prompt2 = prompt1 + t1 + [7, 8]
    cold_ext2 = run_cli(exe, model, ext_prompt2, gen=8, batch=4)
    t2, r2, _ = send_gen(ext_prompt2, 8)
    assert r2 > 0, f"expected RESUME > 0 on extending prompt, got {r2}"
    assert t2 == cold_ext2, f"RESUME parity mismatch: serve={t2} vs cold={cold_ext2}"

    # Turn 3 completely different prompt -> clean reset, must match cold3
    t3, r3, _ = send_gen(prompt3, 8)
    assert r3 == 0, f"expected RESUME == 0 on unrelated prompt, got {r3}"
    assert t3 == cold3, f"reset parity mismatch: serve={t3} vs cold={cold3}"

    # Error handling check
    proc.stdin.write("GEN 4 bogus_key=1 1,2,3\n")
    proc.stdin.flush()
    err_ln = proc.stdout.readline().strip()
    assert err_ln.startswith("ERR unsupported key bogus_key"), f"bad ERR: {err_ln}"

    # Immediate STOP queued right after GEN must cancel cleanly without leaking into the next request
    proc.stdin.write("GEN 5 temperature=0 1,5,19,42,7\nSTOP\n")
    proc.stdin.flush()
    cancel_toks = []
    cancel_done = None
    while True:
        ln = proc.stdout.readline().strip()
        if ln.startswith("T "):
            cancel_toks.append(int(ln.split()[1]))
        elif ln.startswith("DONE "):
            cancel_done = ln
            break
    assert cancel_done is not None and " cancel " in cancel_done, f"expected cancel DONE, got {cancel_done}"
    assert len(cancel_toks) < 5, f"STOP did not cancel generation: got {cancel_toks}"

    # Follow-up request after cancel must complete normally
    t_after, _, done_after = send_gen(prompt1, 5)
    assert len(t_after) == 5 and " length " in done_after, f"post-cancel request failed: {t_after} {done_after}"

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    rc = proc.wait(timeout=10)
    assert rc == 0, f"serve exited with {rc}"


def test_remote_stage_zero_loss(exe: str, model: Path, work: Path, prompt: List[int]):
    """Loopback two-process remote stage (--layer-split 3): bit-exact FP32 parity (0.0 diff) & remote RESTORE_CKPT."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    worker = subprocess.Popen(
        [
            exe, "--model", str(model), "--ctx", "128", "--threads", "2", "--batch", "4", "--kv", "fp32",
            "--stage-worker", str(port), "--stage-bind", "127.0.0.1", "--stage-begin", "3", "--stage-plain-tcp",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait until worker binds the TCP port
        deadline = time.time() + 10.0
        while time.time() < deadline:
            if worker.poll() is not None:
                raise AssertionError(f"stage worker exited early: {worker.stderr.read()}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    pass
                break
            except OSError:
                time.sleep(0.05)

        for batch in (1, 4):
            single_dump = work / f"remote_single_b{batch}.bin"
            remote_dump = work / f"remote_dual_b{batch}.bin"
            single_gen = run_cli(exe, model, prompt, gen=12, batch=batch, dump_logits=single_dump)
            res = subprocess.run(
                [
                    exe, "--model", str(model), "--ids", ",".join(map(str, prompt)),
                    "--gen", "12", "--temp", "0", "--ctx", "128", "--threads", "2",
                    "--batch", str(batch), "--kv", "fp32", "--dump-logits", str(remote_dump),
                    "--layer-split", "3", "--remote-stage", f"127.0.0.1:{port}", "--stage-plain-tcp",
                ],
                capture_output=True, text=True, check=True,
            )
            remote_gen = [int(x) for x in res.stdout.strip().split(",") if x.strip()]
            ls = np.fromfile(single_dump, dtype=np.float32)
            lr = np.fromfile(remote_dump, dtype=np.float32)
            max_diff = float(np.max(np.abs(ls - lr)))
            print(f"[Remote-Stage K=3 batch={batch}] max_abs_diff={max_diff:.3e} gen_match={remote_gen == single_gen}")
            assert max_diff == 0.0, f"remote-stage drift (batch={batch}): max_abs_diff={max_diff}"
            assert remote_gen == single_gen, f"remote-stage tokens mismatch: {remote_gen} vs {single_gen}"

        # Remote SAVE_CKPT / RESTORE_CKPT via --serve: Turn 1 len 10 -> ckpt@8; Turn 2 diverge@9 len 10 -> RESUME 8
        p1 = [1, 5, 19, 42, 7, 3, 100, 12, 64, 9]
        p2 = [1, 5, 19, 42, 7, 3, 100, 12, 64, 21]
        cold2 = run_cli(exe, model, p2, gen=8, batch=4)
        srv = subprocess.Popen(
            [
                exe, "--model", str(model), "--serve", "--ctx", "128", "--threads", "2", "--batch", "4", "--kv", "fp32",
                "--layer-split", "3", "--remote-stage", f"127.0.0.1:{port}", "--stage-plain-tcp",
            ],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            assert srv.stdout.readline().startswith("INFO ")
            assert srv.stdout.readline().startswith("READY ")

            def sreq(ids):
                srv.stdin.write(f"GEN 8 temperature=0 {','.join(map(str, ids))}\n")
                srv.stdin.flush()
                resumed, toks = 0, []
                while True:
                    ln = srv.stdout.readline().strip()
                    if ln.startswith("RESUME "):
                        resumed = int(ln.split()[1])
                    elif ln.startswith("T "):
                        toks.append(int(ln.split()[1]))
                    elif ln.startswith("DONE "):
                        break
                    elif ln.startswith("ERR "):
                        raise AssertionError(ln)
                return resumed, toks

            r1, _ = sreq(p1)
            r2, t2 = sreq(p2)
            assert r1 == 0 and r2 == 8, f"expected remote RESTORE_CKPT RESUME 8, got r1={r1} r2={r2}"
            assert t2 == cold2, f"remote RESTORE_CKPT parity mismatch: {t2} vs {cold2}"

            # Repeated SAVE_CKPT/RESTORE_CKPT must evict prior worker checkpoints (bounded RSS).
            def worker_rss_kib() -> int:
                p = Path(f"/proc/{worker.pid}/status")
                if not p.is_file():
                    return 0
                for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1])
                return 0

            rss_before = worker_rss_kib()
            for it in range(60):
                p_iter = [1, 5, 19, 42, 7, 3, 100, 12, 64, 21 + (it % 2)]
                ri, _ = sreq(p_iter)
                assert ri == 8, f"iter {it}: expected RESUME 8, got {ri}"
            rss_after = worker_rss_kib()
            if rss_before > 0 and rss_after > 0:
                delta = rss_after - rss_before
                assert delta < 512, f"worker checkpoint RSS leak: before={rss_before} KiB after={rss_after} KiB delta={delta} KiB"
                print(f"[Remote-Stage RESTORE_CKPT] RESUME 8 matched cold 8/8; 60x RESUME RSS delta={delta} KiB.")
            else:
                print("[Remote-Stage RESTORE_CKPT] RESUME 8 matched cold single-node 8/8 tokens.")

            srv.stdin.write("QUIT\n")
            srv.stdin.flush()
            assert srv.wait(timeout=10) == 0
        finally:
            if srv.poll() is None:
                srv.kill()
                srv.wait(timeout=5)

        # HELLO mismatch rejections: (a) same-shape different weights, (b) KV fp16 vs fp32, (c) main ctx > worker ctx.
        other_model = work / "mini_f32_other_seed.gguf"
        MiniNemotron3(seed=2028, quantize=False).save_gguf(other_model)
        bad_cases = [
            ("weight_mismatch", [exe, "--model", str(other_model), "--ctx", "128", "--kv", "fp32", "--ids", "1,5", "--gen", "1",
                                 "--layer-split", "3", "--remote-stage", f"127.0.0.1:{port}", "--stage-plain-tcp"]),
            ("kv_mismatch",     [exe, "--model", str(model), "--ctx", "128", "--kv", "fp16", "--ids", "1,5", "--gen", "1",
                                 "--layer-split", "3", "--remote-stage", f"127.0.0.1:{port}", "--stage-plain-tcp"]),
            ("ctx_mismatch",    [exe, "--model", str(model), "--ctx", "256", "--kv", "fp32", "--ids", "1,5", "--gen", "1",
                                 "--layer-split", "3", "--remote-stage", f"127.0.0.1:{port}", "--stage-plain-tcp"]),
        ]
        for label, cmd in bad_cases:
            r = subprocess.run(cmd, capture_output=True, text=True)
            assert r.returncode != 0, f"HELLO should reject {label}, but succeeded"
            assert "mismatch" in r.stderr.lower(), f"HELLO {label} missing mismatch error: {r.stderr}"
        print("[Remote-Stage HELLO] rejected weight_mismatch, kv_mismatch, and ctx_mismatch.")
    finally:
        worker.terminate()
        try:
            worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait(timeout=5)


def test_remote_stage_idle_timeout(exe: str, model: Path, work: Path):
    """Worker waiting between --serve requests must survive idle gaps > STRATA_REMOTE_TIMEOUT_MS."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    env = os.environ.copy()
    env["STRATA_REMOTE_TIMEOUT_MS"] = "220"
    worker = subprocess.Popen(
        [
            exe, "--model", str(model), "--ctx", "128", "--threads", "2", "--batch", "4", "--kv", "fp32",
            "--stage-worker", str(port), "--stage-bind", "127.0.0.1", "--stage-begin", "3", "--stage-plain-tcp",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    try:
        deadline = time.time() + 10.0
        while time.time() < deadline:
            if worker.poll() is not None:
                raise AssertionError(f"idle-test worker exited early: {worker.stderr.read()}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    pass
                break
            except OSError:
                time.sleep(0.05)

        p1 = [1, 5, 19, 42, 7, 3, 100, 12, 64, 9]
        p2 = [1, 5, 19, 42, 7, 3, 100, 12, 64, 21]
        cold2 = run_cli(exe, model, p2, gen=6, batch=4)
        srv = subprocess.Popen(
            [
                exe, "--model", str(model), "--serve", "--ctx", "128", "--threads", "2", "--batch", "4", "--kv", "fp32",
                "--layer-split", "3", "--remote-stage", f"127.0.0.1:{port}", "--stage-plain-tcp",
            ],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
        )
        try:
            assert srv.stdout.readline().startswith("INFO ")
            assert srv.stdout.readline().startswith("READY ")

            def sreq(ids):
                srv.stdin.write(f"GEN 6 temperature=0 {','.join(map(str, ids))}\n")
                srv.stdin.flush()
                resumed, toks = 0, []
                while True:
                    ln = srv.stdout.readline().strip()
                    if ln.startswith("RESUME "):
                        resumed = int(ln.split()[1])
                    elif ln.startswith("T "):
                        toks.append(int(ln.split()[1]))
                    elif ln.startswith("DONE "):
                        break
                    elif ln.startswith("ERR "):
                        raise AssertionError(f"serve failed after idle: {ln}")
                return resumed, toks

            r1, _ = sreq(p1)
            assert r1 == 0
            time.sleep(0.65)  # ~3x STRATA_REMOTE_TIMEOUT_MS=220ms
            r2, t2 = sreq(p2)
            assert r2 == 8 and t2 == cold2, f"post-idle mismatch: r2={r2} t2={t2} cold2={cold2}"
            print("[Remote-Stage Idle] survived 650ms idle with STRATA_REMOTE_TIMEOUT_MS=220ms; RESUME 8 matched 6/6.")

            srv.stdin.write("QUIT\n")
            srv.stdin.flush()
            assert srv.wait(timeout=10) == 0
        finally:
            if srv.poll() is None:
                srv.kill()
                srv.wait(timeout=5)
    finally:
        worker.terminate()
        try:
            worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait(timeout=5)


def test_loader_validation(exe: str, work: Path):
    """Invalid metadata / non-F32 state tensors / RoPE must be rejected at load time."""
    # 1. expert_used_count > expert_count
    bad_topk = work / "bad_topk.gguf"
    m1 = MiniNemotron3(seed=2030, quantize=False)
    m1.n_expert_used = m1.n_expert + 1
    m1.save_gguf(bad_topk)
    r1 = subprocess.run([exe, "--info", str(bad_topk)], capture_output=True, text=True)
    assert r1.returncode != 0 and "invalid MoE" in r1.stderr, f"bad_topk not rejected: rc={r1.returncode} err={r1.stderr}"

    # 2. non-F32 ssm_a (stored as F16, type=1)
    bad_f16 = work / "bad_ssm_f16.gguf"
    m2 = MiniNemotron3(seed=2031, quantize=False)
    m2.gguf_tensors = [
        (name, ne, 1 if name.endswith("ssm_a") else gt,
         np.frombuffer(raw, dtype=np.float32).astype(np.float16).tobytes() if name.endswith("ssm_a") else raw)
        for (name, ne, gt, raw) in m2.gguf_tensors
    ]
    m2.save_gguf(bad_f16)
    r2 = subprocess.run([exe, "--info", str(bad_f16)], capture_output=True, text=True)
    assert r2.returncode != 0 and "expected F32" in r2.stderr, f"bad_ssm_f16 not rejected: rc={r2.returncode} err={r2.stderr}"

    # 3. RoPE enabled rejected
    bad_rope = work / "bad_rope.gguf"
    m3 = MiniNemotron3(seed=2032, quantize=False)
    p = "nemotron_h_moe."
    kvs = [
        ("general.architecture", T_STRING, "nemotron_h_moe"),
        (p + "block_count", T_UINT32, m3.n_layers),
        (p + "embedding_length", T_UINT32, m3.D),
        (p + "context_length", T_UINT32, m3.max_ctx),
        (p + "vocab_size", T_UINT32, m3.V),
        (p + "rope.scaling.finetuned", T_BOOL, True),
    ]
    write_gguf(bad_rope, kvs, m3.gguf_tensors)
    r3 = subprocess.run([exe, "--info", str(bad_rope)], capture_output=True, text=True)
    assert r3.returncode != 0 and "RoPE" in r3.stderr, f"bad_rope not rejected: rc={r3.returncode} err={r3.stderr}"

    # 4. Per-layer feed_forward_length without global expert_feed_forward_length or shared expert must work safely
    pl_model = work / "mini_per_layer_ff.gguf"
    m4 = MiniNemotron3(seed=2033, quantize=False)
    # Remove shared expert tensors & set global expert_ff=0, shared=0, per-layer ff=64
    pl_tensors = [t for t in m4.gguf_tensors if "_shexp." not in t[0]]
    ff_arr = [m4.expert_ff if ch == "E" else 0 for ch in m4.pattern]
    kv_arr = [m4.n_head_kv if ch == "*" else 0 for ch in m4.pattern]
    pl_kvs = [
        ("general.architecture", T_STRING, "nemotron_h_moe"),
        ("general.name", T_STRING, "Mini-PerLayer-FF"),
        (p + "block_count", T_UINT32, m4.n_layers),
        (p + "embedding_length", T_UINT32, m4.D),
        (p + "context_length", T_UINT32, m4.max_ctx),
        (p + "vocab_size", T_UINT32, m4.V),
        (p + "attention.layer_norm_rms_epsilon", T_FLOAT32, m4.rms_eps),
        (p + "attention.head_count", T_UINT32, m4.n_head),
        (p + "attention.head_count_kv", T_ARRAY, (T_UINT32, kv_arr)),
        (p + "attention.key_length", T_UINT32, m4.head_dim),
        (p + "attention.value_length", T_UINT32, m4.head_dim),
        (p + "rope.scaling.finetuned", T_BOOL, False),
        (p + "ssm.conv_kernel", T_UINT32, m4.conv_k),
        (p + "ssm.state_size", T_UINT32, m4.ssm_state),
        (p + "ssm.group_count", T_UINT32, m4.ssm_groups),
        (p + "ssm.inner_size", T_UINT32, m4.ssm_inner),
        (p + "ssm.time_step_rank", T_UINT32, m4.ssm_heads),
        (p + "feed_forward_length", T_ARRAY, (T_UINT32, ff_arr)),
        (p + "expert_count", T_UINT32, m4.n_expert),
        (p + "expert_used_count", T_UINT32, m4.n_expert_used),
        (p + "expert_shared_count", T_UINT32, 0),
        (p + "expert_group_count", T_UINT32, 1),
        (p + "expert_group_used_count", T_UINT32, 1),
        (p + "expert_feed_forward_length", T_UINT32, 0),
        (p + "expert_shared_feed_forward_length", T_UINT32, 0),
        (p + "expert_weights_norm", T_BOOL, True),
        (p + "expert_weights_scale", T_FLOAT32, m4.routed_scale),
    ]
    write_gguf(pl_model, pl_kvs, pl_tensors)
    g1 = run_cli(exe, pl_model, [1, 5, 19, 42, 7], gen=6, batch=1)
    g4 = run_cli(exe, pl_model, [1, 5, 19, 42, 7], gen=6, batch=4)
    assert len(g1) == 6 and g1 == g4, f"per-layer FF mismatch: b1={g1} b4={g4}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--workdir", required=True)
    args = ap.parse_args()

    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    prompt = [1, 5, 19, 42, 7, 3, 100, 12, 64]

    # 1. Exact F32 parity (batch=1 and batch=4)
    f32_model = work / "mini_f32.gguf"
    ref_f32 = MiniNemotron3(seed=2026, quantize=False)
    ref_f32.save_gguf(f32_model)

    # Check --info --kv
    info_kv = subprocess.run([args.exe, "--info", str(f32_model), "--kv"], capture_output=True, text=True, check=True).stdout.strip()
    assert "arch=nemotron3" in info_kv and "mamba=2" in info_kv and "moe=2" in info_kv and "attn=1" in info_kv, info_kv

    ref_logits, _ = ref_f32.forward_sequence(prompt)
    ref_gen = ref_f32.greedy_generate(prompt, 12)

    for batch in (1, 4):
        dump = work / f"logits_f32_b{batch}.bin"
        got_gen = run_cli(args.exe, f32_model, prompt, gen=12, batch=batch, dump_logits=dump)
        got_logits = np.fromfile(dump, dtype=np.float32)
        assert got_logits.shape == ref_logits.shape
        max_diff = float(np.max(np.abs(got_logits - ref_logits)))
        cos = float(np.dot(got_logits, ref_logits) / (np.linalg.norm(got_logits) * np.linalg.norm(ref_logits)))
        print(f"[F32 batch={batch}] max_abs_diff={max_diff:.3e} cos={cos:.8f} gen_match={got_gen == ref_gen}")
        assert max_diff < 1e-4, f"F32 logit mismatch (batch={batch}): max_abs_diff={max_diff}"
        assert got_gen == ref_gen, f"F32 greedy mismatch (batch={batch}): got={got_gen} ref={ref_gen}"

    # 2. Q4_0 / Q8_0 quantized parity
    q4_model = work / "mini_q4_0.gguf"
    ref_q4 = MiniNemotron3(seed=2027, quantize=True)
    ref_q4.save_gguf(q4_model)
    ref_q4_logits, _ = ref_q4.forward_sequence(prompt)
    dump_q4 = work / "logits_q4.bin"
    got_q4_gen1 = run_cli(args.exe, q4_model, prompt, gen=10, batch=1, dump_logits=dump_q4)
    got_q4_gen4 = run_cli(args.exe, q4_model, prompt, gen=10, batch=4)
    got_q4_logits = np.fromfile(dump_q4, dtype=np.float32)
    q4_cos = float(np.dot(got_q4_logits, ref_q4_logits) / (np.linalg.norm(got_q4_logits) * np.linalg.norm(ref_q4_logits)))
    q4_top1_match = int(np.argmax(got_q4_logits)) == int(np.argmax(ref_q4_logits))
    print(f"[Q4_0/Q8_0] cos={q4_cos:.6f} top1_match={q4_top1_match} batch_invariance={got_q4_gen1 == got_q4_gen4}")
    assert q4_cos > 0.999, f"Q4_0 cosine too low: {q4_cos}"
    assert q4_top1_match, "Q4_0 top-1 logit mismatch vs dequantized reference"
    assert got_q4_gen1 == got_q4_gen4, f"Q4_0 batch=1 vs batch=4 mismatch: {got_q4_gen1} vs {got_q4_gen4}"

    # 3. --serve protocol & RESUME parity & immediate STOP cancel
    test_serve_protocol(args.exe, f32_model, [1, 5, 19, 42, 7], [1, 5, 19, 42, 7, 9, 10], [1, 99, 88, 77, 66])
    # 4. Loopback remote-stage bit-exact 0-loss parity & remote RESTORE_CKPT
    test_remote_stage_zero_loss(args.exe, f32_model, work, prompt)
    # 5. Remote-stage worker idle timeout regression (> STRATA_REMOTE_TIMEOUT_MS between turns)
    test_remote_stage_idle_timeout(args.exe, f32_model, work)
    # 6. Loader validation edge cases
    test_loader_validation(args.exe, work)
    print("[PASS] All Nemotron Cascade 3 parity, serve protocol, remote-stage, and loader validation checks passed.")


if __name__ == "__main__":
    main()
