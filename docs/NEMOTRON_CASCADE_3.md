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

`strata-nemotron3` reuses Strata's header-only GGUF reader (`include/strata/artifact/gguf_reader.hpp`) and Strata's own SIMD quantization layer (`strata_quant`: AVX2/FMA/F16C, AVX-512 VNNI, ARM NEON; zero `ggml` dependency).

```bash
cmake -S engine/src/nemotron3 -B build-nemotron3 -DCMAKE_BUILD_TYPE=Release
cmake --build build-nemotron3 -j4
ctest --test-dir build-nemotron3 --output-on-failure
```

Optional CUDA backend (compiles `nemotron3_cuda.cu` for F32/Q4_0/Q8_0 resident execution; requires `nvcc` and ≥20 GB VRAM for the 16.74 GiB Q4_0 weights):

```bash
cmake -S engine/src/nemotron3 -B build-nemotron3-cuda -DNEMOTRON3_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-nemotron3-cuda -j4
```

## Usage (CLI & HTTP Serve)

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

# Start OpenAI / Anthropic HTTP server directly from a Nemotron Cascade 3 GGUF
# (tokenizer + Tekken rules + chat_template.jinja are auto-extracted locally from the GGUF)
python3 terminal/serve/server.py --engine strata --config strata-nemotron3.json --port 8080
```

## Verification & Measured Benchmarks

### 1. Exact Reference Parity (Synthetic Miniature `ME*ME` Fixture vs `modeling_nemotron_h.py` NumPy Reference)
- **F32 (`batch=1` and `batch=4`)**: `max_abs_diff = 2.384e-06`, `cosine = 0.99999994`, 12/12 greedy tokens identical.
- **Q4_0 / Q8_0 mixed quant**: `cosine = 0.999874`, top-1 match = `True`, `batch=1` vs `batch=4` identical.
- **`--serve` line protocol & loader validation**: verified `INFO`/`READY`, multi-turn `RESUME` prefix cache parity vs cold runs, immediate `GEN`+`STOP` cancellation (`DONE 0 ... cancel`), divergent prompt reset, and rejection of invalid `expert_used_count > expert_count`, non-F32 `ssm_*` tensors, and `use_rope=true`.

### 2. Real 30B Parity & CPU Speed vs `llama.cpp` (`b13563`, `cf11ccf42`)
Measured on **AMD Ryzen 9 5950X (12 threads)** with **`prithivMLmods/NVIDIA-Nemotron-Labs-Cascade-3-30B-A3B-GGUF`** (`nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf`, 16.74 GiB / 17,977,125,888 bytes, 401 tensors), greedy (`--temp 0`), comparing `strata-nemotron3 --batch 32 --kv fp16` against `llama-completion -ngl 0 -nr -no-cnv --temp 0`:

| Prompt (exact template / token count) | `llama.cpp b13563` | `strata-nemotron3` | Observation |
|---|---|---|---|
| Full `chat_template.jinja` (with empty system block, 33 tok, thinking off): `What is 17 * 23? Answer with just the number.` | `437` (`1052,1051,1055,11`) | `437` (`1052,1051,1055,11`) | **4/4 tokens identical** (both models miss mental arithmetic with thinking disabled; correct answer is 391) |
| Direct chat framing without system block (29 tok, thinking off, with `\n` between `<think>` and `</think>`): `1,10,3263,1010,7493,1395,1032,1049,1055,1364,1032,1050,1051,1063,3450,1454,2586,1278,2782,1046,11,1010,10,1503,19464,1010,12,1010,13` | `277` (`1050,1055,1055,11`) | `277` (`1050,1055,1055,11`) | **4/4 tokens identical** (`<think>\n</think>`) |
| Same prompt without `\n` (`<think></think>`, 28 tok) | `277` (`1050,...`) | `437` (`1052,...`) | Q4_0 tie margin between `1050` and `1052` (consistent across `--batch 1/32` and `--kv fp16/fp32`) |
| Write a one-line Python function to check if a number is prime. (27 tok, thinking off, `<think>\n</think>`) | `Here is a concise one-liner...def is_prime(n):\n    return...` | `Here is a concise one-liner...def is_prime(n): return...` | **First 24 consecutive tokens identical**; token 25 differs (`3640` `):\n` vs `4244` `):`) |
| `What is 17 * 23?` (21 tok, thinking on, `<think>`) | `The user is asking for the product of 17 and 23.\n\n    *   Multiplication: $17...` | `The user is asking for the product of 17 and 23.\n\n    *   Multiplication: 17 * 23...` | **First 22 consecutive tokens identical** |

| Metric (Ryzen 9 5950X, 12T, Q4_0, warm page cache) | `strata-nemotron3` | `llama.cpp b13563` (`llama-bench`) |
|---|---:|---:|
| Zero-copy load time | **0.04 s** | 0.53 s |
| Prefill `pp64` | **38.93 tok/s** (cold 10.89 tok/s) | 28.15 ± 8.44 tok/s |
| Decode `tg64` | **11.01 tok/s** (cold 10.38 tok/s) | 11.50 ± 0.30 tok/s |

## Current Scope & Limitations
- **CPU CLI & HTTP serve**: verified end-to-end on the real 30B Q4_0 GGUF (including automatic Tekken tokenizer extraction, single-BOS encoding matching `llama-tokenize`, and `/v1/chat/completions`).
- **CUDA backend (`nemotron3_cuda.cu`)**: compiled cleanly with `nvcc 12.9.86` (`-DNEMOTRON3_CUDA=ON -DNEMOTRON3_CUDA_ARCH=86`, GCC 14.3.1 host compiler) and executed on an NVIDIA RTX 3070 (8 GB, `sm_86`) against miniature synthetic GGUF fixtures (`mini_f32`: `max_abs=1.92e-4`, `cos=1.00000000`, 4/4 identical greedy tokens; `mini_per_layer_ff` with per-layer `feed_forward_length=64`: `max_abs=2.35e-4`, `cos=1.00000000`, 4/4 identical tokens; `mini_q4_0`: `cos=0.99975`, 4/4 identical tokens; `--serve --cuda` multi-turn extend & prefix-diverge `restore()` cold-fallback verified identical to CPU). **Known limitation**: full-size 30B Q4_0 GPU inference (`16.74 GiB`) has **not** been executed or benchmarked on hardware because it exceeds an 8 GB RTX 3070 and VRAM/RAM expert tiering is not implemented yet.
- Text-only (`images=0`); no MTP speculative drafter yet.
