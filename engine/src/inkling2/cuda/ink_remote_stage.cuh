// engine/src/inkling2/cuda/ink_remote_stage.cuh - Multi-node remote-stage helpers for InkCudaModel / InkCudaRunner.
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include "strata/net/ink_stage_link.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::ink {

enum class InkRemoteRole : int {
    None = 0,
    Main = 1,
    Worker = 2,
};

// Decide whether a Section-1 trunk tensor belongs to this remote-stage node.
// Dormant DSpark tensors are excluded when `keep_dspark` is false, reclaiming ~357 MiB on SQ-20.
inline bool ink_remote_owns_trunk_tensor(
    const std::string& nm,
    const bool own_layer[24],
    bool own_embed_head,
    int n_phys,
    int core_start,
    bool keep_dspark) {
    if (nm.rfind("dspark.", 0) == 0) return keep_dspark;
    for (int il = 0; il < n_phys; ++il) {
        const std::string lp = "model.llm.layers." + std::to_string(il) + ".";
        if (nm.rfind(lp, 0) == 0 ||
            nm == ("model.llm.attn_res.mlp_queries." + std::to_string(il)) ||
            (il > 0 && nm == ("model.llm.attn_res.attn_queries." + std::to_string(il - 1)))) {
            return own_layer[il];
        }
    }
    if (nm == "model.llm.middle_cycle_cross_pass_queries" ||
        nm == "model.llm.middle_cycle_cross_pass_kv_queries") {
        return own_layer[core_start];
    }
    return own_embed_head;
}

// Pack ONLY this remote-stage node's trunk tensors into a compact GPU allocation and rewrite `man.trunk[nm].off`.
// Optionally keeps `model.llm.embed.weight` in zero-copy mapped host RAM when STRATA_INK_EMBED_HOST=1 on Main.
template <typename ModelT>
inline void ink_remote_pack_trunk(
    ModelT& model,
    const std::vector<uint8_t>& sec1,
    bool keep_dspark,
    std::unordered_set<std::string>& owned_names_out) {
    owned_names_out.clear();
    const bool embed_host_env = [] {
        const char* e = std::getenv("STRATA_INK_EMBED_HOST");
        return e != nullptr && e[0] == '1';
    }();
    const bool embed_on_host = model.own_embed_head && embed_host_env;
    // Opt-in (default OFF): quantize Worker's 144 F32 loop controllers to Q8_ROW (-80 MiB VRAM).
    const bool ctrl_q8_on = (model.remote_role == InkRemoteRole::Worker) && (model.sm_cc >= 75) && [] {
        const char* ex = std::getenv("STRATA_INK_EXACT");
        if (ex && ex[0] != '\0' && ex[0] != '0') return false;
        const char* e = std::getenv("STRATA_INK_REMOTE_CTRL_Q8");
        return e && e[0] == '1';
    }();
    auto is_ctrl_q8_cand = [&](const std::string& nm, const TensorInfo& ti) -> bool {
        if (!ctrl_q8_on || ti.fmt != FMT_F32) return false;
        if (nm.find(".controllers.") == std::string::npos) return false;
        auto ends_with = [&](const char* suf) {
            const size_t sl = std::strlen(suf);
            return nm.size() >= sl && nm.compare(nm.size() - sl, sl, suf) == 0;
        };
        if (!ends_with(".down_weight") && !ends_with(".gain_weight") && !ends_with(".forget_weight")) return false;
        const int64_t r = ti.rows(), c = ti.cols();
        return r > 0 && c > 0 && (r % 4) == 0 && (c % 64) == 0 && ti.bytes == (uint64_t) r * (uint64_t) c * 4ull;
    };

    std::vector<std::string> names;
    names.reserve(model.man.trunk.size());
    for (const auto& kv : model.man.trunk) names.push_back(kv.first);
    std::sort(names.begin(), names.end());

    struct PackItem {
        std::string name;
        size_t dst_off = 0;
        bool q8_ctrl = false;
    };
    size_t pack_bytes = 0;
    size_t ctrl_q8_count = 0;
    size_t ctrl_q8_saved = 0;
    std::vector<PackItem> packed;
    packed.reserve(names.size());
    for (const auto& nm : names) {
        const auto& ti = model.man.trunk.at(nm);
        if (!ink_remote_owns_trunk_tensor(nm, model.own_layer, model.own_embed_head,
                                          model.man.c.n_phys, model.man.c.core_start, keep_dspark)) {
            continue;
        }
        if (embed_on_host && nm == "model.llm.embed.weight") {
            INK_CK(cudaHostAlloc(&model.h_embed_raw, (size_t) ti.bytes, cudaHostAllocMapped));
            std::memcpy(model.h_embed_raw, sec1.data() + ti.off, (size_t) ti.bytes);
            void* dp = nullptr;
            INK_CK(cudaHostGetDevicePointer(&dp, model.h_embed_raw, 0));
            model.d_embed_mapped = static_cast<uint8_t*>(dp);
            std::fprintf(stderr, "[InkCUDA] STRATA_INK_EMBED_HOST=1: model.llm.embed.weight (%.1f MiB) in mapped host RAM\n",
                         (double) ti.bytes / 1048576.0);
            continue;
        }
        pack_bytes = (pack_bytes + 255ull) & ~255ull;
        const bool do_q8 = is_ctrl_q8_cand(nm, ti);
        const size_t dst_sz = do_q8
            ? ((size_t) ti.rows() * 4u + (size_t) ti.rows() * (size_t) ti.cols())
            : (size_t) ti.bytes;
        if (do_q8) {
            ++ctrl_q8_count;
            ctrl_q8_saved += (size_t) ti.bytes - dst_sz;
        }
        packed.push_back({nm, pack_bytes, do_q8});
        pack_bytes += dst_sz;
        owned_names_out.insert(nm);
    }

    std::vector<uint8_t> hpack(std::max<size_t>(256, pack_bytes), 0);
    for (const auto& item : packed) {
        auto& ti = model.man.trunk.at(item.name);
        if (item.q8_ctrl) {
            const int64_t R = ti.rows();
            const int64_t C = ti.cols();
            const float* src = reinterpret_cast<const float*>(sec1.data() + ti.off);
            float*  dst_sc   = reinterpret_cast<float*>(hpack.data() + item.dst_off);
            int8_t* dst_q    = reinterpret_cast<int8_t*>(hpack.data() + item.dst_off + (size_t) R * 4u);
            for (int64_t r = 0; r < R; ++r) {
                const float* row = src + (size_t) r * (size_t) C;
                float am = 0.0f;
                for (int64_t c = 0; c < C; ++c) {
                    const float a = std::fabs(row[c]);
                    if (a > am) am = a;
                }
                const float sc  = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                dst_sc[r] = sc;
                int8_t* qr = dst_q + (size_t) r * (size_t) C;
                for (int64_t c = 0; c < C; ++c) {
                    int q = (int) std::lrintf(row[c] * inv);
                    if (q > 127) q = 127;
                    else if (q < -127) q = -127;
                    qr[c] = (int8_t) q;
                }
            }
            ti.fmt   = FMT_Q8ROW;
            ti.bytes = (uint64_t) R * 4ull + (uint64_t) R * (uint64_t) C;
        } else if (ti.off + ti.bytes <= sec1.size()) {
            std::memcpy(hpack.data() + item.dst_off, sec1.data() + ti.off, (size_t) ti.bytes);
        }
        ti.off = (uint64_t) item.dst_off;
    }
    if (ctrl_q8_count > 0) {
        std::fprintf(stderr, "[InkCUDA] remote-worker trunk pack (opt-in STRATA_INK_REMOTE_CTRL_Q8=1): %zu Q8_ROW controllers (-%.1f MiB)\n",
                     ctrl_q8_count, (double) ctrl_q8_saved / 1048576.0);
    }

    model.trunk_bytes = hpack.size();
    INK_CK(cudaMalloc(&model.d_trunk, model.trunk_bytes));
    INK_CK(cudaMemcpy(model.d_trunk, hpack.data(), model.trunk_bytes, cudaMemcpyHostToDevice));
}

// ---- Split Forward Emitters (Prelude on Main, [B, E) on Worker, Coda+Output on Main) ----

template <typename RunnerT>
inline void ink_remote_emit_prelude(RunnerT& r, int M, int mode, int slot0, int tree_p0, bool want_taps) {
    const size_t n_hid = (size_t) M * kInkHidden;
    const auto& ei = r.m.tinfo("model.llm.embed.weight");
    k_ink_embed_norm<<<M, 256, 0, r.st>>>(
        r.m.embed_ptr(), ei.fmt,
        (const float*) r.m.trunk_ptr("model.llm.embed_norm.weight"),
        r.d_tok_ids, r.has_img_step ? r.d_is_img : nullptr, r.has_img_step ? r.d_img_emb : nullptr,
        r.d_cur, M, kInkHidden);

    const float* block_ptrs[8] = {};
    int n_blocks = 0;
    const int B = r.m.remote_begin;
    for (int ip = 0; ip < B; ++ip) {
        if (want_taps && ip == 5) {
            INK_CK(cudaMemcpyAsync(r.d_taps[0], r.d_cur, n_hid * 4, cudaMemcpyDeviceToDevice, r.st));
        }
        r.run_visit(ip, ip, nullptr, M, mode, slot0, tree_p0, n_blocks, block_ptrs, false);
    }
    // When B == core_start (6), Main keeps d_prelude locally in d_blocks[n_blocks] (== d_blocks[1])
    // so Worker does not need to send d_blocks[1] back after the 3 core passes.
    if (B == r.m.man.c.core_start && (B % r.m.man.c.block_size == 0)) {
        INK_CK(cudaMemcpyAsync(r.d_blocks[n_blocks], r.d_cur, n_hid * 4, cudaMemcpyDeviceToDevice, r.st));
    }
}

template <typename RunnerT>
inline void ink_remote_emit_worker(RunnerT& r, int M, int mode, int slot0, int tree_p0, bool want_taps) {
    const size_t n_hid = (size_t) M * kInkHidden;
    const int B = r.m.remote_begin;
    const int E = r.m.remote_end;
    const int cs = r.m.man.c.core_start;
    const int ce = r.m.man.c.core_end;
    const int bs = r.m.man.c.block_size;

    const float* block_ptrs[8] = {};
    int n_blocks = strata::net::ink_stage_in_blocks(B, bs);
    for (int b = 0; b < n_blocks; ++b) block_ptrs[b] = r.d_blocks[b];

    auto maybe_tap = [&](int v, const float* src) {
        if (!want_taps) return;
        float* dst = nullptr;
        if (v == 5) dst = r.d_taps[0];
        else if (v == 23) dst = r.d_taps[1];
        else if (v == 41) dst = r.d_taps[2];
        if (dst) INK_CK(cudaMemcpyAsync(dst, src, n_hid * 4, cudaMemcpyDeviceToDevice, r.st));
    };

    // 1. Remaining prelude [B, core_start)
    for (int ip = B; ip < cs; ++ip) {
        maybe_tap(ip, r.d_cur);
        r.run_visit(ip, ip, nullptr, M, mode, slot0, tree_p0, n_blocks, block_ptrs, false);
    }

    // Save prelude state & prelude blocks locally on Worker for passes 1 and 2
    INK_CK(cudaMemcpyAsync(r.d_prelude, r.d_cur, n_hid * 4, cudaMemcpyDeviceToDevice, r.st));
    const int n_pre_blk = n_blocks;
    for (int b = 0; b < n_pre_blk; ++b) {
        INK_CK(cudaMemcpyAsync(r.d_prelude_blocks[b], block_ptrs[b], n_hid * 4, cudaMemcpyDeviceToDevice, r.st));
    }

    // 2. All 3 passes of looped core [core_start, core_end), visits 6..41
    const int n_passes = (r.max_passes_override > 0 && r.max_passes_override < r.m.man.c.num_passes)
                             ? r.max_passes_override
                             : r.m.man.c.num_passes;
    int visit = cs;
    int n_bank = 0;
    for (int pass = 0; pass < n_passes; ++pass) {
        if (pass > 0) {
            n_bank = n_blocks - (n_pre_blk + 1);
            for (int b = 0; b < n_bank; ++b) {
                INK_CK(cudaMemcpyAsync(r.d_bank[b], block_ptrs[n_pre_blk + 1 + b], n_hid * 4, cudaMemcpyDeviceToDevice, r.st));
            }
            INK_CK(cudaMemcpyAsync(r.d_bank_out, r.d_cur, n_hid * 4, cudaMemcpyDeviceToDevice, r.st));
            INK_CK(cudaMemcpyAsync(r.d_cur, r.d_prelude, n_hid * 4, cudaMemcpyDeviceToDevice, r.st));
            n_blocks = n_pre_blk;
            for (int b = 0; b < n_pre_blk; ++b) {
                INK_CK(cudaMemcpyAsync(r.d_blocks[b], r.d_prelude_blocks[b], n_hid * 4, cudaMemcpyDeviceToDevice, r.st));
                block_ptrs[b] = r.d_blocks[b];
            }
        }
        DepthStatePtrs bst{};
        if (pass > 0) {
            for (int b = 0; b < n_bank; ++b) bst.p[b] = r.d_bank[b];
            bst.p[n_bank] = r.d_bank_out;
            bst.count = n_bank + 1;
        }
        for (int ip = cs; ip < ce; ++ip) {
            maybe_tap(visit, r.d_cur);
            r.run_visit(visit, ip, (pass > 0) ? &bst : nullptr, M, mode, slot0, tree_p0, n_blocks, block_ptrs, false);
            ++visit;
        }
    }

    // 3. Coda prefix [core_end, E)
    visit = 42;
    for (int ip = ce; ip < E; ++ip) {
        r.run_visit(visit, ip, nullptr, M, mode, slot0, tree_p0, n_blocks, block_ptrs, false);
        ++visit;
    }
}

template <typename RunnerT>
inline void ink_remote_emit_coda(RunnerT& r, int M, int mode, int slot0, int tree_p0, bool want_taps) {
    const size_t n_hid = (size_t) M * kInkHidden;
    const int E = r.m.remote_end;
    const int ce = r.m.man.c.core_end;
    const int bs = r.m.man.c.block_size;

    const float* block_ptrs[8] = {};
    int n_blocks = strata::net::ink_stage_out_total_blocks(E, bs);
    for (int b = 0; b < n_blocks; ++b) block_ptrs[b] = r.d_blocks[b];

    int visit = 42 + (E - ce);
    for (int ip = E; ip < r.m.man.c.n_phys; ++ip) {
        r.run_visit(visit, ip, nullptr, M, mode, slot0, tree_p0, n_blocks, block_ptrs, false);
        ++visit;
    }

    // Output Depth Mix + Output RMSNorm -> d_h_norm (and tap 3 if requested)
    DepthStatePtrs stp{};
    for (int b = 0; b < n_blocks; ++b) stp.p[b] = block_ptrs[b];
    stp.p[n_blocks] = r.d_cur;
    stp.count = n_blocks + 1;
    k_ink_attn_res_mix<<<M, 256, 0, r.st>>>(
        stp, (const float*) r.m.trunk_ptr("model.llm.attn_res.output_query"), r.d_moe_in, 1, M, kInkHidden);
    k_ink_rms_norm<<<M, 256, 0, r.st>>>(
        r.d_moe_in, (const float*) r.m.trunk_ptr("model.llm.norm.weight"), r.d_h_norm, nullptr, M, kInkHidden);
    if (want_taps) {
        INK_CK(cudaMemcpyAsync(r.d_taps[3], r.d_h_norm, n_hid * 4, cudaMemcpyDeviceToDevice, r.st));
    }
}

// ---- Pinned Host <-> GPU Transfer Helpers ----

template <typename RunnerT>
inline void ink_remote_pack_in_d2h(RunnerT& r, int M, float* h_tx) {
    const int in_b = strata::net::ink_stage_in_blocks(r.m.remote_begin, r.m.man.c.block_size);
    const size_t n_hid = (size_t) M * kInkHidden;
    INK_CK(cudaMemcpyAsync(h_tx, r.d_cur, n_hid * sizeof(float), cudaMemcpyDeviceToHost, r.st));
    for (int b = 0; b < in_b; ++b) {
        INK_CK(cudaMemcpyAsync(h_tx + (size_t) (1 + b) * n_hid, r.d_blocks[b],
                               n_hid * sizeof(float), cudaMemcpyDeviceToHost, r.st));
    }
    INK_CK(cudaStreamSynchronize(r.st));
}

template <typename RunnerT>
inline void ink_remote_unpack_in_h2d(RunnerT& r, int M, const float* h_in) {
    const int in_b = strata::net::ink_stage_in_blocks(r.m.remote_begin, r.m.man.c.block_size);
    const size_t n_hid = (size_t) M * kInkHidden;
    INK_CK(cudaMemcpyAsync(r.d_cur, h_in, n_hid * sizeof(float), cudaMemcpyHostToDevice, r.st));
    for (int b = 0; b < in_b; ++b) {
        INK_CK(cudaMemcpyAsync(r.d_blocks[b], h_in + (size_t) (1 + b) * n_hid,
                               n_hid * sizeof(float), cudaMemcpyHostToDevice, r.st));
    }
}

template <typename RunnerT>
inline void ink_remote_pack_out_d2h(RunnerT& r, int M, bool want_taps, float* h_out) {
    const int B = r.m.remote_begin, E = r.m.remote_end;
    const int cs = r.m.man.c.core_start, ce = r.m.man.c.core_end, bs = r.m.man.c.block_size;
    const int skip = strata::net::ink_stage_skip_blocks(B, cs, bs);
    const int tot_b = strata::net::ink_stage_out_total_blocks(E, bs);
    const size_t n_hid = (size_t) M * kInkHidden;
    size_t v = 0;
    INK_CK(cudaMemcpyAsync(h_out + (v++) * n_hid, r.d_cur, n_hid * sizeof(float), cudaMemcpyDeviceToHost, r.st));
    for (int b = skip; b < tot_b; ++b) {
        INK_CK(cudaMemcpyAsync(h_out + (v++) * n_hid, r.d_blocks[b], n_hid * sizeof(float), cudaMemcpyDeviceToHost, r.st));
    }
    if (want_taps) {
        const uint32_t mask = strata::net::ink_stage_worker_tap_mask(B, E, cs, ce);
        for (int t = 0; t < 3; ++t) {
            if ((mask & (1u << t)) != 0) {
                INK_CK(cudaMemcpyAsync(h_out + (v++) * n_hid, r.d_taps[t], n_hid * sizeof(float), cudaMemcpyDeviceToHost, r.st));
            }
        }
    }
    INK_CK(cudaStreamSynchronize(r.st));
}

template <typename RunnerT>
inline void ink_remote_unpack_out_h2d(RunnerT& r, int M, bool want_taps, const float* h_rx,
                                      const float* h_saved_tx = nullptr) {
    const int B = r.m.remote_begin, E = r.m.remote_end;
    const int cs = r.m.man.c.core_start, ce = r.m.man.c.core_end, bs = r.m.man.c.block_size;
    const int in_b = strata::net::ink_stage_in_blocks(B, bs);
    const int skip = strata::net::ink_stage_skip_blocks(B, cs, bs);
    const int tot_b = strata::net::ink_stage_out_total_blocks(E, bs);
    const size_t n_hid = (size_t) M * kInkHidden;

    // For pipelined multi-chunk prefill, restore Main's saved leading blocks from the chunk's own tx buffer.
    if (h_saved_tx != nullptr) {
        for (int b = 0; b < in_b; ++b) {
            INK_CK(cudaMemcpyAsync(r.d_blocks[b], h_saved_tx + (size_t) (1 + b) * n_hid,
                                   n_hid * sizeof(float), cudaMemcpyHostToDevice, r.st));
        }
        if (skip == in_b + 1) {
            INK_CK(cudaMemcpyAsync(r.d_blocks[in_b], h_saved_tx,
                                   n_hid * sizeof(float), cudaMemcpyHostToDevice, r.st));
        }
    }

    size_t v = 0;
    INK_CK(cudaMemcpyAsync(r.d_cur, h_rx + (v++) * n_hid, n_hid * sizeof(float), cudaMemcpyHostToDevice, r.st));
    for (int b = skip; b < tot_b; ++b) {
        INK_CK(cudaMemcpyAsync(r.d_blocks[b], h_rx + (v++) * n_hid, n_hid * sizeof(float), cudaMemcpyHostToDevice, r.st));
    }
    if (want_taps) {
        const uint32_t mask = strata::net::ink_stage_worker_tap_mask(B, E, cs, ce);
        for (int t = 0; t < 3; ++t) {
            if ((mask & (1u << t)) != 0) {
                INK_CK(cudaMemcpyAsync(r.d_taps[t], h_rx + (v++) * n_hid, n_hid * sizeof(float), cudaMemcpyHostToDevice, r.st));
            }
        }
    }
}

// ---- CUDA-Graph-Enabled Launchers for Remote Stages ----

template <typename RunnerT, typename EmitFn>
inline void ink_remote_launch_or_graph(RunnerT& r, int M, int tag, bool want_taps, bool allow_graph, EmitFn&& emit_fn) {
    if (allow_graph && r.use_cuda_graph && !r.swa_in_host && r.max_passes_override == 0 &&
        !r.elastic_kv.needs_eager_for_pos(r.cur_max_pos)) {
        typename RunnerT::GraphKey key{M, tag, want_taps ? 1 : 0, (int) r.kv_dtype};
        cudaGraphExec_t exec = nullptr;
        for (const auto& e : r.graph_cache) {
            if (e.key == key) { exec = e.exec; break; }
        }
        if (!exec) {
            cudaGraph_t gr = nullptr;
            cudaError_t ge = cudaStreamBeginCapture(r.st, cudaStreamCaptureModeThreadLocal);
            if (ge == cudaSuccess) {
                emit_fn();
                ge = cudaStreamEndCapture(r.st, &gr);
                if (ge == cudaSuccess && gr) {
                    ge = pdl::instantiate(&exec, gr, "remote");
                    cudaGraphDestroy(gr);
                    gr = nullptr;
                }
            }
            if (ge != cudaSuccess || !exec) {
                (void) cudaGetLastError();
                if (gr) cudaGraphDestroy(gr);
                (void) cudaGetLastError();
                r.use_cuda_graph = false;
                std::fprintf(stderr, "[InkCUDA] Remote CUDA Graph capture unavailable (tag=%d err=%d): eager fallback\n",
                             tag, (int) ge);
                emit_fn();
                return;
            }
            r.graph_cache.push_back({key, exec});
        }
        cudaError_t le = cudaGraphLaunch(exec, r.st);
        if (le != cudaSuccess) {
            (void) cudaGetLastError();
            r.drop_all_graphs();
            r.use_cuda_graph = false;
            emit_fn();
        }
        return;
    }
    emit_fn();
}

template <typename RunnerT>
inline void ink_remote_run_prelude_seq(RunnerT& r, const int32_t* tok_ids, int p0, int M, int slot0, bool want_taps) {
    r.cur_max_pos = p0 + M - 1;
    int32_t* slot_buf = r.h_meta_pin + (r.meta_ring_idx++ & 63ull) * r.meta_ring_stride;
    std::memcpy(slot_buf, tok_ids, (size_t) M * 4);
    int32_t* h_pos = slot_buf + M;
    for (int i = 0; i < M; ++i) h_pos[i] = p0 + i;
    INK_CK(cudaMemcpyAsync(r.d_tok_ids, slot_buf, (size_t) M * 4, cudaMemcpyHostToDevice, r.st));
    INK_CK(cudaMemcpyAsync(r.d_pos, h_pos, (size_t) M * 4, cudaMemcpyHostToDevice, r.st));

    const bool can_graph = (M == 1 && slot0 == 0 && !r.has_img_step && !r.m.hybrid.needs_eager());
    ink_remote_launch_or_graph(r, M, 30, want_taps, can_graph, [&]() {
        ink_remote_emit_prelude(r, M, 0, slot0, p0, want_taps);
    });
}

template <typename RunnerT>
inline void ink_remote_run_prelude_batched(RunnerT& r, const int32_t* tok_ids, const int32_t* slot_ids,
                                           const int32_t* pos_arr, int B, bool want_taps) {
    int mp = 0;
    for (int i = 0; i < B; ++i) mp = std::max(mp, pos_arr[i]);
    r.cur_max_pos = mp;
    int32_t* slot_buf = r.h_meta_pin + (r.meta_ring_idx++ & 63ull) * r.meta_ring_stride;
    std::memcpy(slot_buf, tok_ids, (size_t) B * 4);
    std::memcpy(slot_buf + B, slot_ids, (size_t) B * 4);
    std::memcpy(slot_buf + 2 * B, pos_arr, (size_t) B * 4);
    INK_CK(cudaMemcpyAsync(r.d_tok_ids, slot_buf, (size_t) B * 4, cudaMemcpyHostToDevice, r.st));
    INK_CK(cudaMemcpyAsync(r.d_slots, slot_buf + B, (size_t) B * 4, cudaMemcpyHostToDevice, r.st));
    INK_CK(cudaMemcpyAsync(r.d_pos, slot_buf + 2 * B, (size_t) B * 4, cudaMemcpyHostToDevice, r.st));

    const bool can_graph = (B <= 64 && (r.m.n_host_experts == 0 || (B == 1 && !r.m.hybrid.needs_eager())));
    ink_remote_launch_or_graph(r, B, 40, want_taps, can_graph, [&]() {
        ink_remote_emit_prelude(r, B, 1, 0, 0, want_taps);
    });
}

template <typename RunnerT>
inline void ink_remote_run_coda_seq(RunnerT& r, int p0, int M, int slot0, bool want_taps, bool reload_pos) {
    r.cur_max_pos = p0 + M - 1;
    if (reload_pos) {
        int32_t* slot_buf = r.h_meta_pin + (r.meta_ring_idx++ & 63ull) * r.meta_ring_stride;
        for (int i = 0; i < M; ++i) slot_buf[i] = p0 + i;
        INK_CK(cudaMemcpyAsync(r.d_pos, slot_buf, (size_t) M * 4, cudaMemcpyHostToDevice, r.st));
    }
    const bool can_graph = (M == 1 && slot0 == 0 && !reload_pos && !r.m.hybrid.needs_eager());
    ink_remote_launch_or_graph(r, M, 31, want_taps, can_graph, [&]() {
        ink_remote_emit_coda(r, M, 0, slot0, p0, want_taps);
    });
    if (r.m.hybrid.active && r.m.n_host_experts > 0) {
        r.m.hybrid.step_after(M <= 16 ? M : 0, r.m.d_sec4, r.m.d_experts, r.st);
    }
    if (r.prof_enabled) {
        r.prof_flush();
        if (M != 1) {
            if (r.prof_prefill && M >= 64) {
                char tag[32];
                std::snprintf(tag, sizeof(tag), "MAIN-PF-M%d", M);
                r.prof_print(tag, 1);
            }
            r.prof_reset();
        } else if (++r.prof_steps % 100 == 0) {
            r.prof_print("MAIN-DEC-M1", (int) r.prof_steps);
            r.prof_steps = 0;
            r.prof_reset();
        }
    }
}

template <typename RunnerT>
inline void ink_remote_run_coda_batched(RunnerT& r, int B, bool want_taps) {
    const bool can_graph = (B <= 64 && (r.m.n_host_experts == 0 || (B == 1 && !r.m.hybrid.needs_eager())));
    ink_remote_launch_or_graph(r, B, 41, want_taps, can_graph, [&]() {
        ink_remote_emit_coda(r, B, 1, 0, 0, want_taps);
    });
    if (r.m.hybrid.active && r.m.n_host_experts > 0) {
        r.m.hybrid.step_after(B, r.m.d_sec4, r.m.d_experts, r.st);
    }
    if (r.prof_enabled) {
        r.prof_flush();
        if (++r.prof_steps % 50 == 0) {
            char tag[32];
            std::snprintf(tag, sizeof(tag), "MAIN-DEC-B%d", B);
            r.prof_print(tag, (int) r.prof_steps);
            r.prof_steps = 0;
            r.prof_reset();
        }
    }
}

template <typename RunnerT>
inline void ink_remote_run_worker(RunnerT& r, int M, int mode, int slot0, int p0, bool want_taps,
                                  const int32_t* slots_arr, const int32_t* pos_arr,
                                  const float* h_in, float* h_out) {
    int32_t* slot_buf = r.h_meta_pin + (r.meta_ring_idx++ & 63ull) * r.meta_ring_stride;
    if (mode == 1) {
        int mp = 0;
        for (int i = 0; i < M; ++i) mp = std::max(mp, pos_arr[i]);
        r.cur_max_pos = mp;
        std::memcpy(slot_buf, slots_arr, (size_t) M * 4);
        std::memcpy(slot_buf + M, pos_arr, (size_t) M * 4);
        INK_CK(cudaMemcpyAsync(r.d_slots, slot_buf, (size_t) M * 4, cudaMemcpyHostToDevice, r.st));
        INK_CK(cudaMemcpyAsync(r.d_pos, slot_buf + M, (size_t) M * 4, cudaMemcpyHostToDevice, r.st));
    } else {
        r.cur_max_pos = p0 + M - 1;
        for (int i = 0; i < M; ++i) slot_buf[i] = p0 + i;
        INK_CK(cudaMemcpyAsync(r.d_pos, slot_buf, (size_t) M * 4, cudaMemcpyHostToDevice, r.st));
    }

    ink_remote_unpack_in_h2d(r, M, h_in);

    const bool can_graph = (mode == 0)
        ? (M == 1 && slot0 == 0 && !r.m.hybrid.needs_eager())
        : (M <= 64 && (r.m.n_host_experts == 0 || (M == 1 && !r.m.hybrid.needs_eager())));
    const int tag = (mode == 0) ? 32 : 42;
    ink_remote_launch_or_graph(r, M, tag, want_taps, can_graph, [&]() {
        ink_remote_emit_worker(r, M, mode, slot0, p0, want_taps);
    });

    if (r.m.hybrid.active && r.m.n_host_experts > 0) {
        r.m.hybrid.step_after(M <= 16 ? M : 0, r.m.d_sec4, r.m.d_experts, r.st);
    }
    ink_remote_pack_out_d2h(r, M, want_taps, h_out);

    if (r.prof_enabled) {
        r.prof_flush();
        if (mode == 0 && M != 1) {
            if (r.prof_prefill && M >= 64) {
                char ptag[32];
                std::snprintf(ptag, sizeof(ptag), "WK-PF-M%d", M);
                r.prof_print(ptag, 1);
            }
            r.prof_reset();
        } else if (++r.prof_steps % (mode == 0 ? 100 : 50) == 0) {
            char ptag[32];
            std::snprintf(ptag, sizeof(ptag), mode == 0 ? "WK-DEC-M1" : "WK-DEC-B%d", M);
            r.prof_print(ptag, (int) r.prof_steps);
            r.prof_steps = 0;
            r.prof_reset();
        }
    }
}

}  // namespace strata::ink
