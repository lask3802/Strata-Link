# Nemotron Cascade 3 (`nemotron_h_moe`) Support

`strata-nemotron3` is an opt-in standalone engine (`engine/src/nemotron3/`) and Strata serve integration (`terminal/serve/nemotron3_kind.py`, `terminal/serve/nemotron3_dialect.py`) for NVIDIA's **Nemotron-Labs-Cascade-3-30B-A3B** hybrid Mamba-2 + ReLU² MoE + NoPE GQA architecture (`general.architecture = nemotron_h_moe`).

All hooks are opt-in and leave default Flash-Next / Qwen4 / Inkling-2-Mini / Ling-3.2-Air / NemoChonk paths unchanged.

## Architecture Comparison

| Property | `qwen4exp` (Flash-Next) | `qwen35moe` (Qwen3.6) | `nemotron_h_moe` (Nemotron Cascade 3 30B-A3B) |
|---|---|---|---|
| Layers | 48 (+MTP) interleaved GDN+Attn | 40 (+MTP) interleaved GDN+Attn | **52 single-op layers**: `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` (23 Mamba-2, 23 MoE, 6 Attention) |
| Recurrent mixer | Gated DeltaNet | Gated DeltaNet | **Mamba-2 SSD** (conv1d `k=4` + SiLU, 64 heads × 64 dim × 128 state, 8 groups, `MambaRMSNormGated(group_size=512, norm_before_gate=False)`) |
| Attention | GQA + RoPE + QK-norm + Indexer | GQA + RoPE + QK-norm | **NoPE GQA** (32 Q / 2 KV × 128, no RoPE, no QK-norm, no bias — 6 KB/tok FP16 KV across all 6 layers) |
| MoE FFN | SwiGLU (gate+up+down), softmax router | SwiGLU, softmax router | **ReLU²** (`max(x,0)²`, 2 matrices/expert: `up`+`down`), 128 experts top-6 + 1 shared expert, FP32 **sigmoid** router + `e_score_correction_bias`, L1 norm × `2.5` |
| Dimensions | `hidden=2048` (÷256) | `hidden=2048` (÷256) | `hidden=2688`, `expert_ff=1856`, `shared_ff=3712` (**divisible by 32, NOT 256** → QK=32 quants like `Q4_0`/`IQ4_NL`/`Q5_0`/`Q8_0`) |
| Tokenizer / Template | Qwen BPE, `<\|im_start\|>` | Qwen BPE, `<\|im_start\|>` | GPT-2 / Tekken (`vocab=131072`, `bos=1`, `eos=11`), `<\|im_start\|>`/`<\|im_end\|>`, `<think>...</think>`, `<tool_call><function=...>` (matches Strata's native `OutputParser`) |

## Build & Test

`strata-nemotron3` reuses Strata's header-only GGUF reader (`include/strata/artifact/gguf_reader.hpp`) and Strata's own SIMD quantization layer (`strata_quant`: AVX2/FMA/F16C, AVX-512 VNNI, ARM NEON; zero `ggml` dependency).

```bash
cmake -S engine/src/nemotron3 -B build-nemotron3 -DCMAKE_BUILD_TYPE=Release
cmake --build build-nemotron3 -j4
ctest --test-dir build-nemotron3 --output-on-failure
```

Optional CUDA backend (compiles `nemotron3_cuda.cu` for F32/Q4_0/Q8_0 resident execution):

```bash
cmake -S engine/src/nemotron3 -B build-nemotron3-cuda -DNEMOTRON3_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-nemotron3-cuda -j4
```

## Usage

```bash
# Inspect GGUF metadata & layer pattern
./build-nemotron3/strata-nemotron3 --info nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf
./build-nemotron3/strata-nemotron3 --info nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf --kv

# Run token-ID inference
./build-nemotron3/strata-nemotron3 --model nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf \
  --ids 1,10,3263,... --gen 64 --temp 0 --threads 12 --batch 32 --kv fp16

# Benchmark prefill & decode
./build-nemotron3/strata-nemotron3 --model nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf \
  --bench --pp 64 --tg 64 --threads 12 --batch 32 --kv fp16

# Strata serve line protocol (stdin/stdout)
./build-nemotron3/strata-nemotron3 --model nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf --serve --ctx 16384 --threads 12
```

## Verification & Measured Benchmarks

### 1. Exact Reference Parity (Synthetic Miniature `ME*ME` Fixture vs `modeling_nemotron_h.py` NumPy Reference)
- **F32 (`batch=1` and `batch=4`)**: `max_abs_diff = 2.384e-06`, `cosine = 0.99999994`, 12/12 greedy tokens identical.
- **Q4_0 / Q8_0 mixed quant**: `cosine = 0.999874`, top-1 match = `True`, `batch=1` vs `batch=4` identical.
- **`--serve` line protocol**: verified `INFO`/`READY`, multi-turn `RESUME` prefix cache parity vs cold runs, divergent prompt clean reset, and `ERR` handling.

### 2. Real 30B Parity & CPU Speed vs `llama.cpp` (`b13563`)
Measured on **AMD Ryzen 9 5950X (12 threads)** with **`prithivMLmods/NVIDIA-Nemotron-Labs-Cascade-3-30B-A3B-GGUF`** (`nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf`, 16.74 GiB, 401 tensors):

- **Prompt 1** (`What is 17 * 23? Answer with just the number.`, thinking off): **4/4 tokens exact match** (`277<|im_end|>`) against `llama-completion -ngl 0 --temp 0`.
- **Prompt 2** (`Write a one-line Python function to check if a number is prime.`, thinking off): **first 26 consecutive tokens identical**; diverges on token 27 (`\n` vs ` return` single-line formatting tie in Q4_0), both producing valid Python `is_prime` one-liners.
- **Prompt 3** (`What is 17 * 23?`, thinking on): **first 22 consecutive tokens identical**, both producing step-by-step multiplication reasoning.

| Metric (Ryzen 9 5950X, 12T, Q4_0, warm page cache) | `strata-nemotron3` | `llama.cpp b13563` (`llama-bench`) |
|---|---:|---:|
| Zero-copy load time | **0.04 s** | 0.53 s |
| Prefill `pp64` | **38.93 tok/s** (cold 10.89 tok/s) | 28.15 ± 8.44 tok/s |
| Decode `tg64` | **11.01 tok/s** (cold 10.38 tok/s) | 11.50 ± 0.30 tok/s |

## Current Scope & Limitations
- CPU execution is fully verified end-to-end on the real 30B Q4_0 GGUF; the opt-in CUDA backend (`nemotron3_cuda.cu`) has not yet been benchmarked on a GPU with ≥20 GB VRAM (no local `nvcc` on the development host; 16.74 GiB weights exceed an 8 GB RTX 3070 without expert tiering).
- Text-only (`images=0`); no MTP speculative drafter yet.
