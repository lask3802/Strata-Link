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

Optional CUDA backend (compiles `nemotron3_cuda.cu` with warp-per-row `__dp4a` `Q4_0/Q8_0 × Q8_0S` GEMV/GEMM, device-side Top-K MoE router, coalesced transposed Mamba-2 SSM, register-resident NoPE attention, and GPU greedy argmax; pass multiple SMs for heterogeneous clusters):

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

# Two-machine lossless FP32 layer-split (mTLS 1.3 via STRATA_STAGE_TLS)
# Worker (owns layers 30..51, ~7.04 GiB Q4_0 weights, no output head):
STRATA_STAGE_TLS=/path/to/stage-tls \
  ./build-nemotron3-cuda/strata-nemotron3 --model nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf \
  --cuda --kv fp32 --ctx 2048 --batch 32 --stage-worker 17843 --stage-bind 10.10.10.2 --stage-begin 30

# Main (owns layers 0..29 + output head, ~9.51 GiB Q4_0 weights):
STRATA_STAGE_TLS=/path/to/stage-tls \
  ./build-nemotron3-cuda/strata-nemotron3 --model nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf \
  --cuda --kv fp32 --ctx 2048 --batch 16 --layer-split 30 --remote-stage 10.10.10.2:17843 \
  --bench --pp 64 --tg 64

# Start OpenAI / Anthropic HTTP server directly from a Nemotron Cascade 3 GGUF
# (works with both local and --layer-split / --remote-stage configs)
python3 terminal/serve/server.py --engine strata --config strata-nemotron3.json --port 8080
```

## Verification & Measured Benchmarks

### 1. Exact Reference Parity (Synthetic Miniature `ME*ME` Fixture vs `modeling_nemotron_h.py` NumPy Reference)
- **CPU F32 (`batch=1` and `batch=4`)**: `max_abs_diff = 2.384e-06`, `cosine = 0.99999994`, 12/12 greedy tokens identical.
- **CPU Q4_0 / Q8_0 mixed quant**: `cosine = 0.999874`, top-1 match = `True`, `batch=1` vs `batch=4` identical.
- **CUDA vs CPU on RTX 2080 Ti (`sm_75`, CUDA 13.0.88)**:
  - `mini_f32`: `cuda_b1 vs cpu_b1` `max_abs = 2.861e-06`, `cos = 1.00000000`, 16/16 tokens identical; `cuda_b4` and `cuda_b8` vs `cuda_b1`: **`max_abs = 0.000e+00`** (bit-identical); single-GPU `--serve --cuda` checkpoint `restore()` (`RESUME 8`) matched cold run 12/12 tokens.
  - `mini_q4_0`: `cuda_b1 vs cpu_b1` **`max_abs = 4.768e-07`**, `cos = 1.00000000`, 16/16 tokens identical (exact integer `__dp4a Q8_0S` dot product matching CPU); `cuda_b4` and `cuda_b8` vs `cuda_b1`: **`max_abs = 0.000e+00`**; single-GPU CUDA `restore()` (`RESUME 8`) matched cold run 12/12 tokens.
- **Loopback remote-stage (`--layer-split 3`, `--stage-plain-tcp`)**: `max_abs_diff = 0.000e+00` (`batch=1` and `batch=4`) vs single-node, plus `--serve` remote `SAVE_CKPT`/`RESTORE_CKPT` (`RESUME 8`) matching cold single-node 8/8 tokens.

### 2. Real 30B Two-Machine 0-Loss Parity (`nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf`, 16.74 GiB)
Measured on **CT580** (Ryzen 9 5900XT + RTX 2080 Ti 11 GB `sm_75`, CUDA 13.0.88) ↔ **`pve-5900x`** (Ryzen 9 5900X + RTX 3080 10 GB `sm_86`) over 10 GbE mTLS 1.3 (`TLSv1.3 TLS_AES_128_GCM_SHA256`), greedy (`--temp 0`, `--kv fp32`), across 3 prompts (`math`, `code`, `tcp`):

| Comparison (30B Q4_0, 16.74 GiB) | `[math]` (4 tok) | `[code]` (48 tok) | `[tcp]` (46–48 tok) | Result |
|---|---|---|---|---|
| **Dual-CPU (`K=30`) vs Single-CPU** (same host CT580, canonical MoE order) | `max_abs = 0.000e+00`, 4/4 | `max_abs = 0.000e+00`, 48/48 | `max_abs = 0.000e+00`, 46/46 | **98/98 (100%) bit-exact** |
| **Dual-GPU CUDA (`K=30`, `batch=16`) vs (`batch=1`)** (`sm_75` ↔ `sm_86`, mTLS 1.3) | `max_abs = 0.000e+00`, 4/4 | `max_abs = 0.000e+00`, 48/48 | `max_abs = 0.000e+00`, 48/48 | **100/100 (100%) bit-exact** |
| **Dual-GPU CUDA (`K=31`) vs (`K=30`)** (moving layer 30 from `sm_86` → `sm_75`, mTLS 1.3) | `max_abs = 0.000e+00`, 4/4 | `max_abs = 0.000e+00`, 48/48 | `max_abs = 0.000e+00`, 48/48 | **100/100 (100%) bit-exact** |
| **Dual-GPU CUDA Remote `SAVE_CKPT`/`RESTORE_CKPT`** (`--serve --batch 8`, diverge at pos 26) | — | `RESUME 24`, 16/16 vs cold | — | **16/16 exact** |
| **Single-CPU vs `llama.cpp b13563`** (`[code]` 48 tok) | `411` vs `437` (Q4_0 tie) | **48/48 exact text** | 25-word prefix match | Matches CPU quant semantics |

*(Note: cross-host Dual-CPU across Ubuntu glibc 2.39 and Debian glibc 2.41 showed `cos = 0.99994` / 4/4 on `math` and 48/48 on `code` due to 1-ULP `libm` `expf` differences; on identical `libm`, Dual-CPU vs Single-CPU is `0.000e+00` across all 131,072 vocab logits.)*

### 3. Real 30B Optimization Progression (Two-Machine CUDA `K=30`, RTX 2080 Ti + RTX 3080, 10 GbE mTLS 1.3)

| Stage | Key Optimization (All 0-Loss) | `pp64` (tok/s) | `pp256` (tok/s) | `tg64` (tok/s) | Real-Prompt Decode |
|---|---|---:|---:|---:|---:|
| **Single-CPU ref** (CT580 16T, AVX2) | Baseline CPU reference | 24.5 | — | 11.1 | 11.1 tok/s |
| **Dual-GPU Baseline (Step A)** | Scalar CUDA kernels + host Top-K MoE sync + sequential prefill | 23.42 | — | 20.63 | ~20.6 tok/s |
| **Stage 1 (Opt 1 + Opt 2)** | Device Top-K MoE router (0 D2H syncs) + warp-per-row `__dp4a Q4_0/Q8_0 × Q8_0S` + coalesced transposed Mamba-2 SSM + register-resident NoPE attn + direct KV write + pinned host staging | **138.90** (`5.93×`) | — | **118.27** (`5.73×`) | 120–124 tok/s |
| **Stage 2 (Opt 3)** | Tiled multi-token GPU prefill GEMM (`TN=8`) + single-load coalesced batched Mamba-2 SSM + GPU greedy argmax (4 B D2H vs 524 KiB) | **320.97** (`13.70×`) | **331.98** (`14.18×`) | **122.88** (`5.96×`) | **126–128 tok/s** |
| **Live HTTP `/v1/chat/completions`** (`server.py` → 2-node CUDA `K=30`, mTLS 1.3) | End-to-end OpenAI API with Tekken tokenizer & chat template | — | — | — | **128.9 tok/s** (`246.8 tok/s` prefill on `[code]`) |

### 4. Single-Machine CPU Speed vs `llama.cpp` (`b13563`, `cf11ccf42`)
Measured on **AMD Ryzen 9 5950X (12 threads, Q4_0, warm page cache)**:
- Zero-copy load time: **`strata-nemotron3` 0.04 s** vs `llama.cpp` 0.53 s
- Prefill `pp64`: **`strata-nemotron3` 38.93 tok/s** vs `llama.cpp` 28.15 ± 8.44 tok/s
- Decode `tg64`: `strata-nemotron3` 11.01 tok/s vs `llama.cpp` 11.50 ± 0.30 tok/s

## Current Scope & Limitations
- **CPU & CUDA (single-GPU + two-machine mTLS 1.3 remote-stage) CLI & HTTP serve**: verified end-to-end on both miniature fixtures and the real 30B Q4_0 GGUF (`16.74 GiB`).
- Single-GPU 30B Q4_0 requires ≥18 GiB free VRAM (or two ≥8–11 GiB GPUs via `--layer-split` + `--remote-stage`, as verified on RTX 2080 Ti 11 GB + RTX 3080 10 GB); VRAM/RAM expert tiering is not implemented yet.
- Text-only (`images=0`); no MTP speculative drafter yet.
