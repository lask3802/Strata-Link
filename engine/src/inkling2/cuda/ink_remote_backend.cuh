// engine/src/inkling2/cuda/ink_remote_backend.cuh - Remote Main & Worker controller for InkCudaBackend.
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include "ink_remote_stage.cuh"
#include "strata/net/ink_remote_state.hpp"
#include "strata/net/ink_stage_link.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::ink {

struct InkRemoteChunk {
    int slot = 0;
    int p0 = 0;
    int max_pos_hint = 0;
    bool want_taps = false;
    bool any_img = false;
    std::vector<int32_t> toks;
    std::vector<uint8_t> is_img;
    std::vector<float> img_flat;
    std::vector<int> orig_idxs;
    std::vector<int> loc_idx;
    std::vector<int> dst_rows;
};

struct InkRemoteController {
    InkRemoteRole role = InkRemoteRole::None;
    int stage_begin = 6;
    int stage_end = 18;
    std::string remote_addr;
    int worker_port = 0;
    std::string stage_bind;
    std::string tls_dir;
    uint64_t pack_hash = 0;
    int micro_chunk = 512;

    strata::net::InkStageClient client;
    strata::net::InkRemoteMainSession session;
    strata::net::InkStageStats worker_stats{};

    static constexpr int kPfRing = 3;
    int buf_cap_m = 0;
    int in_vecs = 2;
    int out_vecs = 2;
    int tap_vecs = 2;

    float* h_step_tx = nullptr;
    float* h_step_rx = nullptr;
    float* h_pf_tx[kPfRing] = {};
    float* h_pf_rx[kPfRing] = {};

    float* h_wk_step_in = nullptr;
    float* h_wk_step_out = nullptr;
    float* h_wk_pf_in[2] = {};
    float* h_wk_pf_out[2] = {};
    size_t wk_in_floats = 0;
    size_t wk_out_floats = 0;

    ~InkRemoteController() { free_all(); }

    void free_all() {
        client.close();
        auto fr = [](float*& p) {
            if (p) {
                cudaFreeHost(p);
                p = nullptr;
            }
        };
        fr(h_step_tx);
        fr(h_step_rx);
        for (int i = 0; i < kPfRing; ++i) {
            fr(h_pf_tx[i]);
            fr(h_pf_rx[i]);
        }
        fr(h_wk_step_in);
        fr(h_wk_step_out);
        for (int i = 0; i < 2; ++i) {
            fr(h_wk_pf_in[i]);
            fr(h_wk_pf_out[i]);
        }
        buf_cap_m = 0;
    }

    std::string resolve_tls_dir() const {
        if (!tls_dir.empty()) return tls_dir;
        return strata::net::stage_tls_dir();
    }

    static uint32_t main_row_formats() {
        uint32_t mask = 1u << (uint32_t) strata::net::StageRows::F32;
        if (const char* e = std::getenv("STRATA_REMOTE_ROWS"); e && *e) {
            strata::net::StageRows f = strata::net::StageRows::F32;
            if (strata::net::stage_rows_parse(e, f)) {
                mask |= (1u << (uint32_t) f);
            } else {
                std::fprintf(stderr, "[InkRemote] unknown STRATA_REMOTE_ROWS='%s' (expected fp32 or bf16); using fp32\n", e);
            }
        }
        return mask;
    }

    bool alloc_main_buffers(int max_m, int n_in_v, int n_out_v, int n_tap_v, std::string& err) {
        if (buf_cap_m >= max_m && h_step_tx && h_step_rx) return true;
        auto fr = [](float*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        fr(h_step_tx);
        fr(h_step_rx);
        for (int i = 0; i < kPfRing; ++i) { fr(h_pf_tx[i]); fr(h_pf_rx[i]); }
        in_vecs = n_in_v;
        out_vecs = n_out_v;
        tap_vecs = n_tap_v;
        const size_t in_bytes = (size_t) in_vecs * (size_t) max_m * kInkHidden * sizeof(float);
        const size_t out_bytes = (size_t) (out_vecs + tap_vecs) * (size_t) max_m * kInkHidden * sizeof(float);
        auto alloc_pin = [&](float*& p, size_t b) -> bool {
            if (cudaHostAlloc(&p, std::max<size_t>(256, b), cudaHostAllocDefault) != cudaSuccess) {
                (void) cudaGetLastError();
                p = nullptr;
                return false;
            }
            return true;
        };
        if (!alloc_pin(h_step_tx, in_bytes) || !alloc_pin(h_step_rx, out_bytes)) {
            err = "failed to allocate pinned remote decode buffers";
            return false;
        }
        for (int i = 0; i < kPfRing; ++i) {
            if (!alloc_pin(h_pf_tx[i], in_bytes) || !alloc_pin(h_pf_rx[i], out_bytes)) {
                err = "failed to allocate pinned remote prefill ring buffers";
                return false;
            }
        }
        buf_cap_m = max_m;
        return true;
    }

    template <typename ModelT, typename RunnerT>
    bool connect_main(const ModelT& model, const RunnerT& runner,
                      int max_slots, int& eff_max_ctx, int kv_dtype_id,
                      std::string& err) {
        const std::string tdir = resolve_tls_dir();
        auto cred = strata::net::TlsCredentials::load(tdir, err);
        if (!cred) return false;
        client.set_credentials(cred);

        strata::net::InkStageHello mine{};
        mine.n_phys = model.man.c.n_phys;
        mine.n_visits = model.man.c.n_visits;
        mine.hidden = model.man.c.hidden;
        mine.core_start = model.man.c.core_start;
        mine.core_end = model.man.c.core_end;
        mine.num_passes = model.man.c.num_passes;
        mine.block_size = model.man.c.block_size;
        mine.stage_begin = stage_begin;
        mine.stage_end = stage_end;
        mine.max_slots = max_slots;
        mine.max_ctx = eff_max_ctx;
        mine.chunk = runner.max_batch;
        mine.kv_dtype = kv_dtype_id;
        mine.row_formats = main_row_formats();
        mine.pack_hash = pack_hash;
        std::snprintf(mine.build, sizeof(mine.build), "%.47s", model.man.build.c_str());

        strata::net::InkStageHello peer_h{};
        if (!client.connect(remote_addr, mine, peer_h, err, 30)) return false;

        int env_mc = 0;
        if (const char* mc = std::getenv("STRATA_INK_MICRO_CHUNK"); mc && *mc) {
            const int mv = std::atoi(mc);
            if (mv > 0) env_mc = mv;
        }
        session.configure_initial(mine, peer_h, runner.max_batch, eff_max_ctx, env_mc, 0);

        const int iv = strata::net::ink_stage_in_vecs(stage_begin, model.man.c.block_size);
        const int ov = strata::net::ink_stage_out_vecs(stage_begin, stage_end, model.man.c.core_start, model.man.c.block_size);
        const int tv = strata::net::ink_stage_worker_tap_count(stage_begin, stage_end, model.man.c.core_start, model.man.c.core_end);
        const int pin_cap_m = std::max(session.micro_chunk, std::max(1, max_slots));
        if (!alloc_main_buffers(pin_cap_m, iv, ov, tv, err)) return false;
        session.buf_cap_m = buf_cap_m;
        session.apply_peer_limits();
        micro_chunk = session.micro_chunk;
        eff_max_ctx = session.eff_max_ctx;

        std::fprintf(stderr, "[InkRemote] main connected to %s (%s): worker layers [%d,%d), rows=%s, micro_chunk=%d, buf_cap_m=%d, eff_max_ctx=%d, in_vecs=%d, out_vecs=%d\n",
                     remote_addr.c_str(), client.tls_peer().c_str(), stage_begin, stage_end,
                     strata::net::stage_rows_name(client.rows()), micro_chunk, buf_cap_m, eff_max_ctx, iv, ov);
        return true;
    }

    template <typename ResetLocalAllFn>
    bool reconnect_if_needed(ResetLocalAllFn&& reset_all_local, int& eff_max_ctx_io, bool& reconnected_out,
                             std::string& err, int timeout_s = 15) {
        if (!session.ensure_connected(client, remote_addr, std::forward<ResetLocalAllFn>(reset_all_local),
                                      reconnected_out, err, timeout_s)) {
            return false;
        }
        if (reconnected_out) {
            micro_chunk = session.micro_chunk;
            eff_max_ctx_io = session.eff_max_ctx;
        }
        return true;
    }

    template <typename ResetLocalAllFn>
    bool begin_batch_preflight(bool batch_needs_prior_state, int need_kv_tokens,
                               ResetLocalAllFn&& reset_all_local, int& eff_max_ctx_io, std::string& err) {
        const bool ok = session.begin_batch_preflight(
            client, remote_addr, batch_needs_prior_state, need_kv_tokens,
            std::forward<ResetLocalAllFn>(reset_all_local), err, 15);
        micro_chunk = session.micro_chunk;
        if (session.eff_max_ctx > 0) eff_max_ctx_io = session.eff_max_ctx;
        return ok;
    }

    template <typename RunnerT>
    bool run_sync_seq(RunnerT& runner, const int32_t* toks, int p0, int M, int slot0, bool want_taps, std::string& err) {
        if (M <= 0 || M > buf_cap_m) {
            err = "ink remote stage: seq M=" + std::to_string(M) + " exceeds pinned buffer capacity " + std::to_string(buf_cap_m);
            return false;
        }
        ink_remote_run_prelude_seq(runner, toks, p0, M, slot0, want_taps);
        ink_remote_pack_in_d2h(runner, M, h_step_tx);
        const int expect_out = out_vecs + (want_taps ? tap_vecs : 0);
        if (!client.step(M, 0, slot0, p0, want_taps, nullptr, nullptr, h_step_tx, in_vecs, h_step_rx, expect_out, err)) {
            return false;
        }
        ink_remote_unpack_out_h2d(runner, M, want_taps, h_step_rx, nullptr);
        ink_remote_run_coda_seq(runner, p0, M, slot0, want_taps, false);
        return true;
    }

    template <typename RunnerT>
    bool run_sync_batched(RunnerT& runner, const int32_t* toks, const int32_t* slots, const int32_t* pos,
                          int B, bool want_taps, std::string& err) {
        if (B <= 0 || B > buf_cap_m) {
            err = "ink remote stage: batched B=" + std::to_string(B) + " exceeds pinned buffer capacity " + std::to_string(buf_cap_m);
            return false;
        }
        ink_remote_run_prelude_batched(runner, toks, slots, pos, B, want_taps);
        ink_remote_pack_in_d2h(runner, B, h_step_tx);
        const int expect_out = out_vecs + (want_taps ? tap_vecs : 0);
        if (!client.step(B, 1, 0, 0, want_taps, slots, pos, h_step_tx, in_vecs, h_step_rx, expect_out, err)) {
            return false;
        }
        ink_remote_unpack_out_h2d(runner, B, want_taps, h_step_rx, nullptr);
        ink_remote_run_coda_batched(runner, B, want_taps);
        return true;
    }

    // Exact 2-way pipelined micro-batched decode for B >= 12 (splits B into B0 = B/2 and B1 = B - B0):
    // Overlaps Main Prelude(B1) with Worker Core(B0) and Main Coda+Unembed(B0) with Worker Core(B1).
    // Uses existing InkStageMsg::Step framing (zero protocol change) and reloads per-half slots/pos/blocks
    // before each Coda so every slot produces bit-identical results.
    template <typename RunnerT, typename FinishHalfFn>
    bool run_pipelined_batched(RunnerT& runner, const int32_t* toks, const int32_t* slots, const int32_t* pos,
                               int B, bool want_taps, FinishHalfFn&& finish_half, std::string& err) {
        if (B <= 0 || B > buf_cap_m) {
            err = "ink remote stage: pipelined batched B=" + std::to_string(B) + " exceeds pinned buffer capacity " + std::to_string(buf_cap_m);
            return false;
        }
        const int B0 = B / 2;
        const int B1 = B - B0;
        const int expect_out = out_vecs + (want_taps ? tap_vecs : 0);

        auto reload_batched_meta = [&](const int32_t* sl, const int32_t* ps, int cnt) {
            int mp = 0;
            for (int i = 0; i < cnt; ++i) mp = std::max(mp, ps[i]);
            runner.cur_max_pos = mp;
            int32_t* sbuf = runner.h_meta_pin + (runner.meta_ring_idx++ & 63ull) * runner.meta_ring_stride;
            std::memcpy(sbuf, sl, (size_t) cnt * 4);
            std::memcpy(sbuf + cnt, ps, (size_t) cnt * 4);
            INK_CK(cudaMemcpyAsync(runner.d_slots, sbuf, (size_t) cnt * 4, cudaMemcpyHostToDevice, runner.st));
            INK_CK(cudaMemcpyAsync(runner.d_pos, sbuf + cnt, (size_t) cnt * 4, cudaMemcpyHostToDevice, runner.st));
        };

        // 1. Main Prelude(B0) -> send Step(B0)
        ink_remote_run_prelude_batched(runner, toks, slots, pos, B0, want_taps);
        ink_remote_pack_in_d2h(runner, B0, h_pf_tx[0]);
        if (!client.step_send(B0, 1, 0, 0, want_taps, slots, pos, h_pf_tx[0], in_vecs, err)) return false;

        // 2. Main Prelude(B1) overlapped with Worker Core(B0) -> send Step(B1)
        ink_remote_run_prelude_batched(runner, toks + B0, slots + B0, pos + B0, B1, want_taps);
        ink_remote_pack_in_d2h(runner, B1, h_pf_tx[1]);
        if (!client.step_send(B1, 1, 0, 0, want_taps, slots + B0, pos + B0, h_pf_tx[1], in_vecs, err)) return false;

        // 3. Receive StepOk(B0); if recoverable error, drain StepOk(B1) so TLS stream stays synchronized
        if (!client.step_recv(B0, 1, h_pf_rx[0], expect_out, err)) {
            if (client.connected()) {
                std::string drain_err;
                (void) client.step_recv(B1, 1, h_pf_rx[1], expect_out, drain_err);
            }
            return false;
        }
        // 4. Main Coda(B0) + Unembed(B0) overlapped with Worker Core(B1)!
        reload_batched_meta(slots, pos, B0);
        ink_remote_unpack_out_h2d(runner, B0, want_taps, h_pf_rx[0], h_pf_tx[0]);
        ink_remote_run_coda_batched(runner, B0, want_taps);
        finish_half(0, B0);

        // 5. Receive StepOk(B1) -> Main Coda(B1) + Unembed(B1)
        if (!client.step_recv(B1, 1, h_pf_rx[1], expect_out, err)) return false;
        reload_batched_meta(slots + B0, pos + B0, B1);
        ink_remote_unpack_out_h2d(runner, B1, want_taps, h_pf_rx[1], h_pf_tx[1]);
        ink_remote_run_coda_batched(runner, B1, want_taps);
        finish_half(B0, B);
        return true;
    }

    template <typename RunnerT, typename EmitLogitsFn, typename CopyTapsFn>
    bool run_pipelined_chunks(RunnerT& runner, const std::vector<InkRemoteChunk>& chunks,
                              EmitLogitsFn&& emit_logits, CopyTapsFn&& copy_taps, std::string& err) {
        if (chunks.empty()) return true;
        auto upload_img = [&](const InkRemoteChunk& ch) {
            if (ch.any_img) {
                INK_CK(cudaMemcpyAsync(runner.d_is_img, ch.is_img.data(), ch.toks.size(), cudaMemcpyHostToDevice, runner.st));
                INK_CK(cudaMemcpyAsync(runner.d_img_emb, ch.img_flat.data(), ch.img_flat.size() * 4, cudaMemcpyHostToDevice, runner.st));
                runner.has_img_step = true;
            } else {
                runner.has_img_step = false;
            }
        };

        // Single chunk fast path: no pipeline thread overhead.
        if (chunks.size() == 1) {
            const auto& ch = chunks[0];
            upload_img(ch);
            const bool ok = run_sync_seq(runner, ch.toks.data(), ch.p0, (int) ch.toks.size(), ch.slot, ch.want_taps, err);
            runner.has_img_step = false;
            if (!ok) return false;
            copy_taps(ch.orig_idxs);
            emit_logits(ch.loc_idx, ch.dst_rows);
            return true;
        }

        // Multi-chunk 3-stage pipeline across Main Prelude -> Network -> Worker Core -> Network -> Main Coda.
        struct PipeItem {
            size_t chunk_idx = 0;
            int ring_slot = 0;
        };
        std::mutex mu;
        std::condition_variable cv;
        std::deque<PipeItem> send_q;
        std::deque<PipeItem> recv_q;
        std::deque<PipeItem> done_q;
        bool ring_busy[kPfRing] = {};
        bool send_stop = false;
        bool recv_stop = false;
        bool failed = false;
        std::string pipe_err;

        auto fail_pipe = [&](const std::string& msg) {
            std::lock_guard<std::mutex> lk(mu);
            if (!failed) {
                failed = true;
                pipe_err = msg;
            }
            send_stop = true;
            cv.notify_all();
        };

        std::thread send_thr([&]() {
            for (;;) {
                PipeItem it{};
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return !send_q.empty() || send_stop || failed; });
                    if (failed || (send_q.empty() && send_stop)) break;
                    it = send_q.front();
                    send_q.pop_front();
                }
                const auto& ch = chunks[it.chunk_idx];
                std::string serr;
                if (!client.prefill_send((int) ch.toks.size(), ch.slot, ch.p0, ch.max_pos_hint,
                                         ch.want_taps, h_pf_tx[it.ring_slot], in_vecs, serr)) {
                    fail_pipe(serr);
                    break;
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    recv_q.push_back(it);
                }
                cv.notify_all();
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                recv_stop = true;
            }
            cv.notify_all();
        });

        std::thread recv_thr([&]() {
            for (;;) {
                PipeItem it{};
                bool draining_failed = false;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return !recv_q.empty() || recv_stop || (failed && !client.connected()); });
                    if (recv_q.empty() && (recv_stop || (failed && !client.connected()))) break;
                    if (recv_q.empty()) continue;
                    it = recv_q.front();
                    recv_q.pop_front();
                    draining_failed = failed;
                }
                const auto& ch = chunks[it.chunk_idx];
                const int expect_out = out_vecs + (ch.want_taps ? tap_vecs : 0);
                std::string rerr;
                if (!client.prefill_recv((int) ch.toks.size(), h_pf_rx[it.ring_slot], expect_out, rerr)) {
                    if (!draining_failed) fail_pipe(rerr);
                    if (!client.connected()) break;
                    // Recoverable worker error (e.g. KV_CAP_EXCEEDED): keep draining any already-sent chunks so TLS framing stays clean.
                    continue;
                }
                if (!draining_failed) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        done_q.push_back(it);
                    }
                    cv.notify_all();
                }
            }
        });

        const size_t n_chunks = chunks.size();
        size_t next_pre = 0;
        size_t next_coda = 0;
        int next_ring = 0;
        constexpr int kMaxInflight = 2;

        while (next_coda < n_chunks) {
            bool did_work = false;
            // Priority 1: if a worker reply is already ready (or we already have kMaxInflight chunks in flight / all preludes sent), run Coda!
            PipeItem ready_item{};
            bool have_ready = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                const bool must_wait_coda = (next_pre >= n_chunks) || ((int) (next_pre - next_coda) >= kMaxInflight);
                if (must_wait_coda) {
                    cv.wait(lk, [&] { return !done_q.empty() || failed; });
                }
                if (failed) break;
                if (!done_q.empty()) {
                    ready_item = done_q.front();
                    done_q.pop_front();
                    have_ready = true;
                }
            }
            if (have_ready) {
                const auto& ch = chunks[ready_item.chunk_idx];
                const int M = (int) ch.toks.size();
                ink_remote_unpack_out_h2d(runner, M, ch.want_taps, h_pf_rx[ready_item.ring_slot], h_pf_tx[ready_item.ring_slot]);
                ink_remote_run_coda_seq(runner, ch.p0, M, ch.slot, ch.want_taps, /*reload_pos=*/true);
                if (!ch.orig_idxs.empty()) copy_taps(ch.orig_idxs);
                if (!ch.loc_idx.empty()) emit_logits(ch.loc_idx, ch.dst_rows);
                // Ensure H2D from h_pf_tx/rx finished before releasing the ring slot
                INK_CK(cudaStreamSynchronize(runner.st));
                {
                    std::lock_guard<std::mutex> lk(mu);
                    ring_busy[ready_item.ring_slot] = false;
                }
                cv.notify_all();
                ++next_coda;
                did_work = true;
            }

            // Priority 2: feed next Prelude chunk to keep Worker saturated
            if (next_pre < n_chunks && (int) (next_pre - next_coda) < kMaxInflight) {
                int slot = -1;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return !ring_busy[next_ring] || failed; });
                    if (failed) break;
                    slot = next_ring;
                    ring_busy[slot] = true;
                    next_ring = (next_ring + 1) % kPfRing;
                }
                const auto& ch = chunks[next_pre];
                const int M = (int) ch.toks.size();
                upload_img(ch);
                ink_remote_run_prelude_seq(runner, ch.toks.data(), ch.p0, M, ch.slot, ch.want_taps);
                runner.has_img_step = false;
                ink_remote_pack_in_d2h(runner, M, h_pf_tx[slot]);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    send_q.push_back(PipeItem{next_pre, slot});
                }
                cv.notify_all();
                ++next_pre;
                did_work = true;
            }

            if (!did_work) {
                std::unique_lock<std::mutex> lk(mu);
                if (failed) break;
            }
        }

        {
            std::lock_guard<std::mutex> lk(mu);
            send_stop = true;
        }
        cv.notify_all();
        if (send_thr.joinable()) send_thr.join();
        if (recv_thr.joinable()) recv_thr.join();
        runner.has_img_step = false;

        if (failed) {
            err = pipe_err;
            return false;
        }
        return true;
    }

    template <typename ModelT, typename RunnerT, typename ResetFn, typename SaveCkptFn, typename RestoreCkptFn>
    int serve_worker(const ModelT& model, RunnerT& runner,
                     int max_slots, int eff_max_ctx, int kv_dtype_id,
                     ResetFn&& on_reset_slot, SaveCkptFn&& on_save_ckpt, RestoreCkptFn&& on_restore_ckpt,
                     std::string& err) {
        const std::string tdir = resolve_tls_dir();
        auto cred = strata::net::TlsCredentials::load(tdir, err);
        if (!cred) {
            std::fprintf(stderr, "[InkRemote] worker TLS load failed: %s\n", err.c_str());
            return 1;
        }
        in_vecs = strata::net::ink_stage_in_vecs(stage_begin, model.man.c.block_size);
        out_vecs = strata::net::ink_stage_out_vecs(stage_begin, stage_end, model.man.c.core_start, model.man.c.block_size);
        tap_vecs = strata::net::ink_stage_worker_tap_count(stage_begin, stage_end, model.man.c.core_start, model.man.c.core_end);

        const int max_m = runner.max_batch;
        wk_in_floats = (size_t) in_vecs * (size_t) max_m * kInkHidden;
        wk_out_floats = (size_t) (out_vecs + tap_vecs) * (size_t) max_m * kInkHidden;
        auto alloc_pin = [&](float*& p, size_t n_floats) -> bool {
            if (cudaHostAlloc(&p, std::max<size_t>(256, n_floats * sizeof(float)), cudaHostAllocDefault) != cudaSuccess) {
                (void) cudaGetLastError();
                p = nullptr;
                return false;
            }
            return true;
        };
        if (!alloc_pin(h_wk_step_in, wk_in_floats) || !alloc_pin(h_wk_step_out, wk_out_floats) ||
            !alloc_pin(h_wk_pf_in[0], wk_in_floats) || !alloc_pin(h_wk_pf_in[1], wk_in_floats) ||
            !alloc_pin(h_wk_pf_out[0], wk_out_floats) || !alloc_pin(h_wk_pf_out[1], wk_out_floats)) {
            err = "failed to allocate worker pinned staging buffers";
            return 1;
        }

        strata::net::InkStageBuffers bufs{};
        bufs.step_in = h_wk_step_in;
        bufs.step_out = h_wk_step_out;
        bufs.step_in_floats = wk_in_floats;
        bufs.step_out_floats = wk_out_floats;
        bufs.pf_in[0] = h_wk_pf_in[0];
        bufs.pf_in[1] = h_wk_pf_in[1];
        bufs.pf_out[0] = h_wk_pf_out[0];
        bufs.pf_out[1] = h_wk_pf_out[1];
        bufs.pf_in_floats = wk_in_floats;
        bufs.pf_out_floats = wk_out_floats;
        bufs.hidden = model.man.c.hidden;
        bufs.max_batch = max_m;

        strata::net::InkRemoteSlotGuard slot_guard;
        slot_guard.init(max_slots);

        strata::net::InkStageHandlers h{};
        h.hello = [&](const strata::net::InkStageHello&, strata::net::InkStageHello& mine, std::string&) {
            mine = {};
            mine.n_phys = model.man.c.n_phys;
            mine.n_visits = model.man.c.n_visits;
            mine.hidden = model.man.c.hidden;
            mine.core_start = model.man.c.core_start;
            mine.core_end = model.man.c.core_end;
            mine.num_passes = model.man.c.num_passes;
            mine.block_size = model.man.c.block_size;
            mine.stage_begin = stage_begin;
            mine.stage_end = stage_end;
            mine.max_slots = max_slots;
            mine.max_ctx = eff_max_ctx;
            mine.chunk = max_m;
            mine.kv_dtype = kv_dtype_id;
            mine.row_formats = strata::net::kStageRowsAll;
            mine.pack_hash = pack_hash;
            std::snprintf(mine.build, sizeof(mine.build), "%.47s", model.man.build.c_str());
            return true;
        };

        h.ensure_kv_cap = [&](int need_tokens, bool& ok_out, int& cap_out, std::string&) {
            ok_out = runner.ensure_global_kv_cap(need_tokens);
            cap_out = runner.kv_alloc_ctx;
            return true;
        };

        h.step = [&](int M, int mode, int slot0, int p0, bool want_taps,
                     const int32_t* slots_arr, const int32_t* pos_arr,
                     const float* rows_in, int got_in_vecs,
                     float* rows_out, int& out_v, int& tap_v, std::string& serr) {
            if (got_in_vecs != in_vecs) {
                serr = "in_vecs mismatch";
                return false;
            }
            if (!slot_guard.validate_step(M, mode, slot0, p0, slots_arr, pos_arr, serr)) {
                return false;
            }
            int max_p = (mode == 0) ? (p0 + M - 1) : 0;
            if (mode == 1) {
                for (int i = 0; i < M; ++i) max_p = std::max(max_p, pos_arr[i]);
            }
            if (!runner.ensure_global_kv_cap(max_p + 1)) {
                serr = "KV_CAP_EXCEEDED:" + std::to_string(runner.kv_alloc_ctx) +
                       ": worker VRAM exhausted growing global KV to " + std::to_string(max_p + 1);
                return false;
            }
            ink_remote_run_worker(runner, M, mode, slot0, p0, want_taps, slots_arr, pos_arr, rows_in, rows_out);
            slot_guard.commit_step(M, mode, slot0, p0, slots_arr, pos_arr);
            out_v = out_vecs;
            tap_v = want_taps ? tap_vecs : 0;
            return true;
        };

        h.prefill = [&](int M, int slot0, int p0, int max_pos_hint, bool want_taps,
                        const float* rows_in, int got_in_vecs,
                        float* rows_out, int& out_v, int& tap_v, std::string& serr) {
            if (got_in_vecs != in_vecs) {
                serr = "prefill in_vecs mismatch";
                return false;
            }
            if (!slot_guard.validate_prefill(M, slot0, p0, serr)) {
                return false;
            }
            const int need_pos = std::max(p0 + M, max_pos_hint);
            if (!runner.ensure_global_kv_cap(need_pos)) {
                serr = "KV_CAP_EXCEEDED:" + std::to_string(runner.kv_alloc_ctx) +
                       ": worker VRAM exhausted growing global KV to " + std::to_string(need_pos);
                return false;
            }
            ink_remote_run_worker(runner, M, 0, slot0, p0, want_taps, nullptr, nullptr, rows_in, rows_out);
            slot_guard.commit_prefill(M, slot0, p0);
            out_v = out_vecs;
            tap_v = want_taps ? tap_vecs : 0;
            return true;
        };

        h.reset_slot = [&](int slot, std::string&) {
            on_reset_slot(slot);
            slot_guard.reset_slot(slot);
            return true;
        };
        h.save_ckpt = [&](int slot, int seq_len, bool shared, bool& ok, std::string&) {
            ok = on_save_ckpt(slot, seq_len, shared);
            return true;
        };
        h.restore_ckpt = [&](int slot, int seq_len, bool shared, bool& ok, std::string&) {
            ok = on_restore_ckpt(slot, seq_len, shared);
            if (ok) slot_guard.on_restore_ckpt(slot, seq_len);
            return true;
        };
        h.disconnected = [&]() {
            for (int s = 0; s < max_slots; ++s) on_reset_slot(s);
            slot_guard.reset_all();
        };

        return strata::net::serve_ink_stage(stage_bind, worker_port, cred, h, bufs, worker_stats, nullptr);
    }
};

}  // namespace strata::ink
