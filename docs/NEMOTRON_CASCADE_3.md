# Nemotron Cascade 3 (`nemotron_h_moe`) Support

`strata-nemotron3` is an opt-in standalone engine (`engine/src/nemotron3/`) and Strata serve integration (`terminal/serve/nemotron3_kind.py`, `terminal/serve/nemotron3_dialect.py`, `terminal/tools/strata_tokenizer.py` Tekken support) for NVIDIA's **Nemotron-Labs-Cascade-3-30B-A3B** hybrid Mamba-2 + ReLU² MoE + NoPE GQA architecture (`general.architecture = nemotron_h_moe`).

All hooks are opt-in and leave default Flash-Next / Qwen4 / Inkling-2-Mini / Ling-3.2-Air / NemoChonk paths unchanged.

## Architecture Comparison

| Property | `qwen4exp` (Flash-Next) | `qwen35moe` (Qwen3.6) | `nemotron_h_moe` (Nemotron Cascade 3 30B-A3B) |
|---|---|---|---|
| Layers | 48 (+MTP) interleaved GDN+Attn | 40 (+MTP) interleaved GDN+Attn | **52 single-op layers**: `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` (23 Mamba-2, 23 MoE, 6 Attention) |
| Recurrent mixer | Gated DeltaNet | Gated DeltaNet | **Mamba-2 SSD** (conv1d `k=4` + SiLU, 64 heads × 64 dim × 128 state, 8 groups, `MambaRMSNormGated(group_size=512, norm_before_gate=False)`) |
| Attention | GQA + RoPE + QK-norm + Indexer | GQA + RoPE + QK-norm | **NoPE GQA** (32 Q / 2 KV × 128, no RoPE, no QK-norm, no bias — 6 KB/tok FP16 KV across all 6 layers) |
| MoE FFN | SwiGLU (gate+up+down), softmax router | SwiGLU, softmax router | **ReLU²** (`max(x,0)²`, 2 matrices/expert: `up`+`down`), 128 experts top-6 + 1 shared expert, FP32 **sigmoid** router + `e_score_correction_bias`, L1 norm × `2.5` |
| Dimensions | `hidden=2048` (÷256) | `hidden=2048` (÷256) | `hidden=2688`, `expert_ff=1856`, `shared_ff=3712` (**divisible by 32, NOT 256** → QK=32 quants like `Q4_0`/`IQ4_NL`/`Q5_0`/`Q8_0`) |
| Tokenizer / Template | Qwen BPE, `<\|im_start\|>` | Qwen BPE, `<\|im_start\|>` | Tekken byte-level BPE (`pre="tekken"`, `\p{N}` single-digit split, `add_bos_token=true`, `bos=1`, `eos=11`, `vocab=131072`), `<\|im_start\|>`/`<\|im_end\|>`, `<think>...</think>`, `<tool_call><function=...>` (matches Strata's native `OutputParser`) |

## Build & Test

`strata-nemotron3` reuses Strata's header-only GGUF reader (`include/strata/artifact/gguf_reader.hpp`), Strata's SIMD quantization layer (`strata_quant`: AVX2/FMA/F16C, AVX-512 VNNI, ARM NEON; zero `ggml` dependency), and Strata's mTLS 1.3 transport (`engine/src/net/stage_tls.cpp`) for two-machine layer splitting.

```bash
cmake -S engine/src/nemotron3 -B build-nemotron3 -DCMAKE_BUILD_TYPE=Release
cmake --build build-nemotron3 -j4
ctest --test-dir build-nemotron3 --output-on-failure
```

Optional CUDA backend (default `--cuda` preserves exact FP32-dequant single-GPU parity with prior releases; opt-in `--cuda-fast` / `STRATA_NEMOTRON3_CUDA_FAST=1` enables warp-per-row `__dp4a` `Q4_0/Q8_0 × Q8_0S` GEMV/GEMM, device-side Top-K MoE router, coalesced transposed Mamba-2 SSM, register-resident NoPE attention, and GPU greedy argmax; pass multiple SMs for heterogeneous clusters):

```bash
cmake -S engine/src/nemotron3 -B build-nemotron3-cuda \
  -DNEMOTRON3_CUDA=ON -DNEMOTRON3_CUDA_ARCH="75;86" -DCMAKE_BUILD_TYPE=Release
cmake --build build-nemotron3-cuda -j4
```

## Usage (CLI, Two-Machine Layer Split & HTTP Serve)

```bash
# Inspect GGUF metadata & layer pattern
./build-nemotron3/strata-nemotron3 --info nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf --kv

# Single-machine CLI inference & benchmark
./build-nemotron3/strata-nemotron3 --model nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf \
  --ids 1,10,3263,... --gen 64 --temp 0 --threads 12 --batch 32 --kv fp16

# Two-machine lossless FP32 layer-split (mTLS 1.3 via STRATA_STAGE_TLS; HELLO checks full content hash, KV dtype, CUDA mode, and max_ctx)
# Worker (owns layers 30..51, ~7.04 GiB Q4_0 weights, no output head; use --cuda-fast for accelerated kernels):
STRATA_STAGE_TLS=/path/to/stage-tls \
  ./build-nemotron3-cuda/strata-nemotron3 --model nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf \
  --cuda-fast --kv fp32 --ctx 2048 --batch 32 --stage-worker 17843 --stage-bind 10.10.10.2 --stage-begin 30

# Main (owns layers 0..29 + output head, ~9.51 GiB Q4_0 weights):
STRATA_STAGE_TLS=/path/to/stage-tls \
  ./build-nemotron3-cuda/strata-nemotron3 --model nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf \
  --cuda-fast --kv fp32 --ctx 2048 --batch 32 --layer-split 30 --remote-stage 10.10.10.2:17843 \
  --bench --pp 64 --tg 64

# Start OpenAI / Anthropic HTTP server directly from a Nemotron Cascade 3 GGUF
python3 terminal/serve/server.py --engine strata --config strata-nemotron3.json --port 8080
```

## Verification & Measured Benchmarks

### 1. Exact Reference Parity & Remote-Stage Contract Tests (Synthetic Miniature `ME*ME` Fixture)
- **CPU F32 (`batch=1` and `batch=4`) vs `modeling_nemotron_h.py` NumPy reference**: `max_abs_diff = 2.384e-06`, `cosine = 0.99999994`, 12/12 greedy tokens identical.
- **CPU Q4_0 / Q8_0 mixed quant**: `cosine = 0.999874`, top-1 match = `True`, `batch=1` vs `batch=4` identical.
- **CUDA default (`--cuda`) vs prior release (`ca73202c8`) on RTX 2080 Ti (`sm_75`, CUDA 13.0.88)**:
  - `mini_f32` and `mini_q4_0`: **`max_abs = 0.000e+00`**, 16/16 tokens identical (zero single-GPU default regression).
- **Opt-in CUDA Fast (`--cuda-fast` / `STRATA_NEMOTRON3_CUDA_FAST=1`) vs CPU on RTX 2080 Ti (`sm_75`, CUDA 13.0.88)**:
  - `mini_f32`: `cuda_fast_b1 vs cpu_b1` `max_abs = 2.861e-06`, `cos = 1.00000000`, 16/16 tokens identical; `b4` and `b8` vs `b1`: **`max_abs = 0.000e+00`**; single-GPU `--serve --cuda-fast` checkpoint `restore()` (`RESUME 8`) matched cold run 12/12 tokens.
  - `mini_q4_0`: `cuda_fast_b1 vs cpu_b1` **`max_abs = 4.768e-07`**, `cos = 1.00000000`, 16/16 tokens identical (integer `__dp4a Q8_0S` activation quantization matches CPU/`llama.cpp` `Q4_0 × Q8_0` semantics while raising 30B Dual-GPU decode speed 5.96×; strictly opt-in via `--cuda-fast`).
- **True two-machine heterogeneous CUDA (`CT580` RTX 2080 Ti `sm_75` ↔ `pve-5900x` RTX 3080 `sm_86`, 10 GbE mTLS 1.3) vs single-GPU CUDA (`CT580` `sm_75`)**:
  - Default `--cuda` (`mini_f32` & `mini_q4_0`): **`max_abs = 0.000e+00`**, 100% exact tokens.
  - Opt-in `--cuda-fast` (`mini_f32` & `mini_q4_0`, `b=1` & `b=4`): **`max_abs = 0.000e+00`**, 100% exact tokens.
- **Remote-stage handshake, idle-safety & memory tests (`nemotron3_pyref.py`)**:
  - Loopback `K=3` (`b=1` & `b=4`): `max_abs_diff = 0.000e+00`, 12/12 tokens identical; remote `SAVE_CKPT`/`RESTORE_CKPT` (`RESUME 8`) matched cold single-node 8/8 tokens with **`0 KiB` worker RSS growth** across 60 repeated `RESUME 8` iterations (worker evicts prior checkpoints on each `SAVE_CKPT`).
  - Worker waits between complete requests with `poll()` / `WSAPoll()` (`timeout = -1`), surviving idle gaps longer than `STRATA_REMOTE_TIMEOUT_MS` (verified with `STRATA_REMOTE_TIMEOUT_MS=220` + 650 ms idle gap → `RESUME 8` + 6/6 exact tokens) while retaining bounded socket timeouts for TLS handshake, `HELLO`, partial frames, and replies.
  - `HELLO` rejects same-shape different-weight files (content `model_hash()`), mismatched `--kv` dtype (`fp16` vs `fp32`), mismatched CUDA mode (`--cuda` vs `--cuda-fast`), and `main.max_ctx > worker.max_ctx`.

### 2. Real 30B Two-Machine 0-Loss Parity (`nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf`, 16.74 GiB)
Measured on **CT580 (`10.10.10.3`)** (Ryzen 9 5900XT + RTX 2080 Ti 11 GB `sm_75`, CUDA 13.0.88, Ubuntu 24.04 glibc 2.39) ↔ **`pve-5900x` (`10.10.10.2`)** (Ryzen 9 5900X + RTX 3080 10 GB `sm_86`) over 10 GbE mTLS 1.3 (`TLSv1.3 TLS_AES_128_GCM_SHA256`), greedy (`--temp 0`, `--kv fp32`), across 3 prompts (`math`, `code`, `tcp`):

| Comparison (30B Q4_0, 16.74 GiB) | `[math]` (4 tok) | `[code]` (48 tok) | `[tcp]` (40–48 tok) | Result |
|---|---|---|---|---|
| **True 2-Machine Dual-CPU (`10.10.10.3` ↔ `10.10.10.2`, `K=30`, mTLS 1.3, identical glibc 2.39 `libm`) vs Single-CPU (`CT580`)** | `max_abs = 0.000e+00`, 4/4 | `max_abs = 0.000e+00`, 48/48 | `max_abs = 0.000e+00`, 40/40 | **92/92 (100%) bit-exact** (131,072 finite logits each) |
| **True 2-Machine Dual-CPU across mismatched `libm` (Ubuntu glibc 2.39 ↔ Debian glibc 2.41)** | `max_abs = 2.248e-01`, 4/4 | `max_abs = 2.142e-01`, 48/48 | `max_abs = 0.000e+00`, 40/40 | 92/92 tokens identical; controlled `libm` swap above confirms 0.22 prefill delta is `glibc` `expf`, not transport |
| **True 2-Machine Dual-GPU CUDA (`K=30`, `batch=16`) vs (`batch=1`)** (`sm_75` ↔ `sm_86`, mTLS 1.3) | `max_abs = 0.000e+00`, 4/4 | `max_abs = 0.000e+00`, 48/48 | `max_abs = 0.000e+00`, 48/48 | **100/100 (100%) bit-exact** |
| **True 2-Machine Dual-GPU CUDA (`K=31`) vs (`K=30`)** (layer 30 moved from `sm_86` → `sm_75`, mTLS 1.3) | `max_abs = 0.000e+00`, 4/4 | `max_abs = 0.000e+00`, 48/48 | `max_abs = 0.000e+00`, 48/48 | **100/100 (100%) bit-exact** |
| **True 2-Machine Dual-GPU Remote `SAVE_CKPT`/`RESTORE_CKPT`** (`--serve --batch 8`, diverge at pos 26) | — | `RESUME 24`, 16/16 vs cold | — | **16/16 exact** |

*(Default single-machine CPU accumulation order in `run_moe_step()` is unchanged from prior releases; worker mirrors single-token vs batched execution via `StepReqMeta.flags` so default single-machine output stays byte-identical.)*

### 3. Real 30B Optimization Progression (Two-Machine CUDA `K=30`, RTX 2080 Ti + RTX 3080, 10 GbE mTLS 1.3)

All speedups below compare **same prompt length** (`pp64` vs `pp64`, `pp256` vs `pp256`, `tg64` vs `tg64`):

| Stage / Setting | Key Optimization | `pp64` (tok/s) | `pp256` (tok/s) | `tg64` (tok/s) | Notes |
|---|---|---:|---:|---:|---|
| Single-CPU ref (CT580 16T AVX2) | Baseline CPU reference | 24.5 | — | 11.1 | Zero-copy load `0.04 s` |
| **Step A — Dual-GPU CUDA Baseline** (`batch=1`) | Scalar CUDA kernels + host Top-K sync + sequential prefill | 23.42 | — | 20.63 | Historical step A baseline |
| **Stage 1 (Opt 1 + Opt 2)** (`batch=16`, warm) | Device Top-K MoE + warp `__dp4a Q8_0S` + transposed Mamba-2 + reg NoPE + direct KV + pinned host | 138.90 (`5.93×` vs Step A) | — | 118.27 (`5.73×` vs Step A) | — |
| **Final Binary (`batch=1` sequential prefill)** | Stage 1 + GPU greedy argmax (4 B D2H vs 524 KiB) | 127.99 (`5.46×` vs Step A) | 134.45 (baseline `1.00×`) | **122.77** (`5.95×` vs Step A) | Split init `~9.0 s` incl. 16.74 GiB content `model_hash()` |
| **Final Binary (`batch=16` tiled prefill)** | + Tiled multi-token GPU prefill (`TN=8`) + single-load coalesced batched Mamba-2 | 250.73 (`1.96×` vs `b=1`; `10.71×` vs Step A) | 303.88 (`2.26×` vs `b=1`) | 122.05 (`5.92×` vs Step A) | Warm-process peak `pp64 = 320.97 tok/s` |
| **Final Binary (`batch=32` tiled prefill)** | + 32-token chunking over 10 GbE mTLS 1.3 | **257.70** (**`2.01×`** vs `b=1`; **`11.00×`** vs Step A) | **309.41** (**`2.30×`** vs `b=1`) | **122.96** (**`5.96×`** vs Step A) | Live HTTP `/v1/chat/completions`: **128.9 tok/s** decode, **246.8 tok/s** prefill (`[code]`) |

### 4. Single-Machine CPU Speed vs `llama.cpp` (`b13563`, `cf11ccf42`)
Measured on **AMD Ryzen 9 5950X (12 threads, Q4_0, warm page cache)**:
- Zero-copy load time: **`strata-nemotron3` 0.04 s** vs `llama.cpp` 0.53 s
- Prefill `pp64`: **`strata-nemotron3` 38.93 tok/s** vs `llama.cpp` 28.15 ± 8.44 tok/s
- Decode `tg64`: `strata-nemotron3` 11.01 tok/s vs `llama.cpp` 11.50 ± 0.30 tok/s

## Current Scope & Limitations
- **CPU & CUDA (single-GPU + two-machine mTLS 1.3 remote-stage) CLI & HTTP serve**: verified end-to-end on miniature fixtures and the real 30B Q4_0 GGUF (`16.74 GiB`).
- Full 30B Q4_0 single-GPU CUDA inference requires ≥18 GiB free VRAM (not yet measured on a ≥20 GiB single card; two-machine split verified on RTX 2080 Ti 11 GB + RTX 3080 10 GB; single-GPU vs two-machine CUDA `0.000e+00` verified on miniature F32/Q4_0 fixtures).
- Content-based `model_hash()` hashes all GGUF shards on split startup (`~7.6 s` for 16.74 GiB on warm page cache); single-machine startup does not call `model_hash()` (`0.04 s` CPU).
- Text-only (`images=0`); no MTP speculative drafter yet.
