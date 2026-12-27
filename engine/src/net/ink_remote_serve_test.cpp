// src/net/ink_remote_serve_test.cpp - GPU-free end-to-end tests of ink_serve.h + InkRemoteMainSession +
// InkRemoteSlotGuard + TLS 1.3 loopback (InkStageClient <-> serve_ink_stage).
// Covers:
//   1. Active decode + worker drop/reconnect on another slot -> fatal epoch abort (no silent corruption)
//   2. Idle worker disconnect/reconnect + multi-turn follow-up on cached prefix -> prefix wiped, exact output
//   3. Single-slot narrow window (worker drop right before save_prompt_checkpoint) -> fatal epoch abort
//   4. Atomic EnsureKvCap pre-check on concurrent decode + overlong prefill -> decode slot 100% bit-identical
//   5. Reconnect re-negotiates smaller worker chunk & max_ctx cleanly
//   6. Worker InkRemoteSlotGuard rejects out-of-sync positions over TLS 1.3 (second line of defense)
//   7. Checkpoint restore follow-up with InkRemoteSlotGuard ON (RESUME via restore_prompt_checkpoint)
//   8. Normal 3-turn full_match follow-up without disconnect (RESUME with InkRemoteSlotGuard ON)
//   9. Silent idle worker restart + immediate full_match follow-up (liveness Ping wipes prefix cleanly)
#define STB_IMAGE_IMPLEMENTATION
#include "ink_serve.h"
#include "strata/net/ink_remote_state.hpp"
#include "strata/net/ink_stage_link.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace strata::net;

namespace {

constexpr int kH = 64;
constexpr int kV = 256;
constexpr int kMaxSlots = 8;
constexpr int kB = 6;
constexpr int kE = 18;
constexpr int kInV = ink_stage_in_vecs(kB);
constexpr int kOutV = ink_stage_out_vecs(kB, kE);

int g_fail = 0;

#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));              \
            ++g_fail;                                                                           \
            return;                                                                             \
        }                                                                                       \
    } while (0)

inline float tok_val(int32_t tok, int pos) {
    return (float)(((tok * 17 + pos * 31 + 7) % 97) - 48) * 0.125f;
}

inline int32_t logits_to_tok(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u ^= (u >> 16);
    u *= 0x7feb352du;
    u ^= (u >> 15);
    return 10 + (int32_t)(u % 200u);
}

struct StatefulSlot {
    float sconv[3] = {0.f, 0.f, 0.f};
    std::vector<float> kv;
    void reset() {
        sconv[0] = sconv[1] = sconv[2] = 0.f;
        kv.clear();
    }
    float step_in_place(int pos, float v) {
        sconv[0] = sconv[1];
        sconv[1] = sconv[2];
        sconv[2] = v;
        if ((int)kv.size() <= pos) kv.resize((size_t)pos + 1, 0.f);
        kv[(size_t)pos] = v;
        float acc = 0.f;
        for (int i = 0; i <= pos; ++i) acc += kv[(size_t)i] * (float)(i + 1) * 0.03125f;
        return 0.5f * sconv[0] - 0.75f * sconv[1] + 1.25f * sconv[2] + acc;
    }
};

std::vector<int32_t> ground_truth(const std::vector<int32_t>& prompt, int n_gen) {
    StatefulSlot m, w;
    float last = 0.f;
    for (int i = 0; i < (int)prompt.size(); ++i) {
        float pre = m.step_in_place(i, tok_val(prompt[i], i));
        last = w.step_in_place(i, pre);
    }
    std::vector<int32_t> out;
    int32_t tok = logits_to_tok(last);
    out.push_back(tok);
    for (int g = 1; g < n_gen; ++g) {
        int pos = (int)prompt.size() + g - 1;
        float pre = m.step_in_place(pos, tok_val(tok, pos));
        last = w.step_in_place(pos, pre);
        tok = logits_to_tok(last);
        out.push_back(tok);
    }
    return out;
}

std::string join_ids(const std::vector<int32_t>& v) {
    std::ostringstream oss;
    for (size_t i = 0; i < v.size(); ++i) { if (i) oss << ','; oss << v[i]; }
    return oss.str();
}

void copy_file_simple(const std::filesystem::path& a, const std::filesystem::path& b) {
    std::ifstream in(a, std::ios::binary);
    std::ofstream out(b, std::ios::binary);
    out << in.rdbuf();
}

// S1 only. getline flushes the tied stream before each read. The third
// read starts after ServeInput has queued both BGEN lines.
struct InputBarrier : std::streambuf {
    std::atomic<int> reads{0};
    int sync() override { ++reads; return 0; }
};
InputBarrier input_barrier;

// CPU Main remote backend exercising the EXACT shared InkRemoteMainSession used by InkCudaBackend.
class CpuRemoteMainBackend : public ink2::InkBackend {
public:
    CpuRemoteMainBackend(std::string hp, std::string tls_dir, int max_slots, int max_ctx, int chunk)
        : hp_(std::move(hp)), tls_dir_(std::move(tls_dir)), max_slots_(max_slots),
          local_max_ctx_(max_ctx), local_max_batch_(chunk) {}

    bool gate_second_command = false;
    const char* backend_name() const noexcept override { return "cpu-remote-test"; }
    std::string device_info() const override { return "cpu-remote-test"; }
    ink2::BackendStats stats() const override {
        ink2::BackendStats st{};
        st.max_slots = max_slots_;
        return st;
    }
    int effective_max_ctx() const override { return session_.eff_max_ctx; }
    int effective_chunk() const override { return session_.micro_chunk; }
    bool last_failure_is_kv_growth() const override { return session_.kv_grow_failed; }
    int kv_capacity_tokens() const override {
        return session_.remote_kv_cap > 0 ? session_.remote_kv_cap : session_.eff_max_ctx;
    }
    uint64_t state_epoch() const override { return session_.state_epoch; }
    bool selfcheck(std::string&) override { return true; }

    bool init(const ink2::InkModelFile&, const ink2::BackendOpts&, std::string& err) override {
        auto cred = TlsCredentials::load(tls_dir_, err);
        if (!cred) return false;
        cli_.set_credentials(cred);
        InkStageHello mine{}, peer{};
        mine.hidden = kH;
        mine.stage_begin = kB;
        mine.stage_end = kE;
        mine.max_slots = max_slots_;
        mine.max_ctx = local_max_ctx_;
        mine.chunk = local_max_batch_;
        mine.kv_dtype = 1;
        mine.pack_hash = 0x1122334455667788ull;
        mine.row_formats = 1u << (uint32_t)StageRows::F32;
        if (!cli_.connect(hp_, mine, peer, err, 5)) return false;
        session_.configure_initial(mine, peer, local_max_batch_, local_max_ctx_, 0,
                                   std::max(local_max_batch_, max_slots_));
        slots_.assign(max_slots_, StatefulSlot{});
        ckpt_slots_.assign(max_slots_, StatefulSlot{});
        ckpt_len_.assign(max_slots_, 0);
        ckpt_valid_.assign(max_slots_, false);
        return true;
    }

    bool alloc_slot(int slot, int, ink2::KvDtype, std::string&) override {
        reset_slot(slot);
        return true;
    }
    void free_slot(int slot) override {
        if (slot >= 0 && slot < max_slots_) { slots_[slot].reset(); ckpt_valid_[slot] = false; ckpt_len_[slot] = 0; }
    }

    void reset_all_local_() {
        for (int s = 0; s < max_slots_; ++s) {
            slots_[s].reset();
            ckpt_valid_[s] = false;
            ckpt_len_[s] = 0;
        }
    }

    bool check_connection_alive() override {
        if (!cli_.connected()) { session_.note_state_lost([&] { reset_all_local_(); }); return false; }
        std::string rerr;
        if (!cli_.ping(rerr)) {
            if (!cli_.connected()) session_.note_state_lost([&] { reset_all_local_(); });
            return false;
        }
        return true;
    }

    void reset_slot(int slot) override {
        if (slot < 0 || slot >= max_slots_) return;
        slots_[slot].reset();
        ckpt_valid_[slot] = false;
        ckpt_len_[slot] = 0;
        std::string rerr;
        bool reconnected = false;
        if (session_.ensure_connected(cli_, hp_, [&] { reset_all_local_(); }, reconnected, rerr, 5)) {
            if (!reconnected) {
                if (!cli_.reset_slot(slot, rerr)) {
                    if (!cli_.connected()) {
                        session_.note_state_lost([&] { reset_all_local_(); });
                        bool re2 = false;
                        std::string rerr2;
                        (void)session_.ensure_connected(cli_, hp_, [&] { reset_all_local_(); }, re2, rerr2, 2);
                    }
                }
            }
        }
    }
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}

    bool save_prompt_checkpoint(int slot, int seq_len) override {
        if (slot < 0 || slot >= max_slots_ || seq_len <= 0) return false;
        if (!cli_.connected()) { session_.note_state_lost([&] { reset_all_local_(); }); return false; }
        bool ok = false;
        std::string rerr;
        if (!cli_.save_ckpt(slot, seq_len, false, ok, rerr) || !ok) {
            if (!cli_.connected()) session_.note_state_lost([&] { reset_all_local_(); });
            return false;
        }
        ckpt_slots_[slot] = slots_[slot];
        ckpt_len_[slot] = seq_len;
        ckpt_valid_[slot] = true;
        return true;
    }
    bool restore_prompt_checkpoint(int slot, int seq_len) override {
        if (slot < 0 || slot >= max_slots_) return false;
        if (!cli_.connected()) { session_.note_state_lost([&] { reset_all_local_(); }); return false; }
        if (!ckpt_valid_[slot] || ckpt_len_[slot] != seq_len) return false;
        bool ok = false;
        std::string rerr;
        if (!cli_.restore_ckpt(slot, seq_len, false, ok, rerr) || !ok) {
            if (!cli_.connected()) session_.note_state_lost([&] { reset_all_local_(); });
            return false;
        }
        slots_[slot] = ckpt_slots_[slot];
        return true;
    }

    bool forward_batch(const ink2::StepBatch& batch, float* logits_out, ink2::TapCapture*, std::string& err) override {
        const int N = batch.n_tokens;
        int n_want = 0;
        std::vector<int> out_row(N, -1);
        int max_pos_req = 0;
        for (int i = 0; i < N; ++i) {
            if (batch.want_logits[i]) out_row[i] = n_want++;
            if (batch.pos[i] > max_pos_req) max_pos_req = batch.pos[i];
        }
        const bool needs_prior = batch_requires_prior_slot_state(N, batch.slot_ids.data(), batch.pos.data());
        if (!session_.begin_batch_preflight(cli_, hp_, needs_prior, max_pos_req + 1,
                                            [&] { reset_all_local_(); }, err, 5)) {
            return false;
        }
        if (max_pos_req >= session_.eff_max_ctx) {
            err = "KV position out of bounds";
            return false;
        }
        auto on_mid_fail = [&]() {
            session_.kv_grow_failed = false;
            if (!cli_.connected()) session_.note_state_lost([&] { reset_all_local_(); });
        };

        std::unordered_map<int, std::vector<int>> by_slot;
        std::vector<int> slot_order;
        for (int i = 0; i < N; ++i) {
            int s = batch.slot_ids[i];
            if (by_slot.find(s) == by_slot.end()) slot_order.push_back(s);
            by_slot[s].push_back(i);
        }

        auto emit_row = [&](int dst_row, float coda_val) {
            if (!logits_out || dst_row < 0) return;
            float* lg = logits_out + (size_t)dst_row * kV;
            std::fill(lg, lg + kV, 0.f);
            lg[logits_to_tok(coda_val)] = 20.f;
        };

        std::vector<int> dec_orig;
        std::vector<int32_t> dec_slots, dec_pos, dec_toks;
        std::vector<int> multi_slots;
        if (slot_order.size() == 1) {
            multi_slots.push_back(slot_order[0]);
        } else {
            for (int s : slot_order) {
                if (by_slot[s].size() == 1) {
                    int oi = by_slot[s][0];
                    dec_orig.push_back(oi);
                    dec_slots.push_back(s);
                    dec_pos.push_back(batch.pos[oi]);
                    dec_toks.push_back(batch.token_ids[oi]);
                } else {
                    multi_slots.push_back(s);
                }
            }
        }

        // Slot 0 has already emitted two tokens. Hold its next decode
        // until the reader has queued the command that resets slot 1.
        if (gate_second_command && N == 1 && batch.slot_ids[0] == 0 && batch.pos[0] == 5) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (input_barrier.reads.load() < 3) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    err = "timed out waiting for S1 second command";
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        if (!dec_orig.empty()) {
            const int B = (int)dec_orig.size();
            std::vector<float> tx((size_t)kInV * B * kH, 0.f), rx((size_t)kOutV * B * kH, 0.f);
            for (int r = 0; r < B; ++r) {
                tx[(size_t)r * kH] = slots_[dec_slots[r]].step_in_place(dec_pos[r], tok_val(dec_toks[r], dec_pos[r]));
            }
            if (!cli_.step(B, 1, 0, 0, false, dec_slots.data(), dec_pos.data(), tx.data(), kInV, rx.data(), kOutV, err)) {
                on_mid_fail();
                return false;
            }
            for (int r = 0; r < B; ++r) emit_row(out_row[dec_orig[r]], rx[(size_t)r * kH]);
        }

        for (int s : multi_slots) {
            const auto& idxs = by_slot[s];
            int off = 0;
            while (off < (int)idxs.size()) {
                const int M = std::min((int)idxs.size() - off, session_.micro_chunk);
                const int p0 = batch.pos[idxs[off]];
                std::vector<float> tx((size_t)kInV * M * kH, 0.f), rx((size_t)kOutV * M * kH, 0.f);
                for (int k = 0; k < M; ++k) {
                    int oi = idxs[off + k];
                    tx[(size_t)k * kH] = slots_[s].step_in_place(batch.pos[oi], tok_val(batch.token_ids[oi], batch.pos[oi]));
                }
                if (!cli_.prefill_send(M, s, p0, max_pos_req + 1, false, tx.data(), kInV, err) ||
                    !cli_.prefill_recv(M, rx.data(), kOutV, err)) {
                    on_mid_fail();
                    return false;
                }
                for (int k = 0; k < M; ++k) emit_row(out_row[idxs[off + k]], rx[(size_t)k * kH]);
                off += M;
            }
        }
        return true;
    }

private:
    std::string hp_, tls_dir_;
    int max_slots_, local_max_ctx_, local_max_batch_;
    InkStageClient cli_;
    InkRemoteMainSession session_;
    std::vector<StatefulSlot> slots_;
    std::vector<StatefulSlot> ckpt_slots_;
    std::vector<int> ckpt_len_;
    std::vector<bool> ckpt_valid_;
};

struct StatefulWorker {
    std::shared_ptr<TlsCredentials> cred;
    std::atomic<int> max_ctx{64};
    std::atomic<int> chunk{32};
    std::atomic<int> kv_limit{0};
    std::atomic<int> drop_on_save_ckpt{0};
    std::atomic<int> drop_on_reset_slot{-1};
    std::atomic<int> shrink_on_next_hello_chunk{0};
    std::atomic<int> shrink_on_next_hello_ctx{0};
    std::atomic<int> max_seen_chunk{0};
    std::atomic<int> restore_ckpt_hits{0};
    std::atomic<bool> stop{false};
    std::atomic<int> bound_port{0};
    std::vector<StatefulSlot> slots;
    std::vector<StatefulSlot> ckpt_slots;
    std::vector<int> ckpt_len;
    std::vector<bool> ckpt_valid;
    InkRemoteSlotGuard guard;
    std::vector<float> step_in, step_out, pf_in0, pf_in1, pf_out0, pf_out1;
    InkStageStats stats{};
    std::thread thr;

    void start(int requested_port = 0) {
        stop.store(false);
        bound_port.store(0);
        slots.assign(kMaxSlots, StatefulSlot{});
        ckpt_slots.assign(kMaxSlots, StatefulSlot{});
        ckpt_len.assign(kMaxSlots, 0);
        ckpt_valid.assign(kMaxSlots, false);
        guard.init(kMaxSlots);
        const int max_b = 64;
        step_in.assign((size_t)kInV * max_b * kH, 0.f);
        step_out.assign((size_t)kOutV * max_b * kH, 0.f);
        pf_in0.assign((size_t)kInV * max_b * kH, 0.f);
        pf_in1.assign((size_t)kInV * max_b * kH, 0.f);
        pf_out0.assign((size_t)kOutV * max_b * kH, 0.f);
        pf_out1.assign((size_t)kOutV * max_b * kH, 0.f);
        thr = std::thread([this, max_b, requested_port]() {
            InkStageBuffers buf{};
            buf.step_in = step_in.data(); buf.step_out = step_out.data();
            buf.step_in_floats = step_in.size(); buf.step_out_floats = step_out.size();
            buf.pf_in[0] = pf_in0.data(); buf.pf_in[1] = pf_in1.data();
            buf.pf_out[0] = pf_out0.data(); buf.pf_out[1] = pf_out1.data();
            buf.pf_in_floats = pf_in0.size(); buf.pf_out_floats = pf_out0.size();
            buf.hidden = kH; buf.max_batch = max_b;

            InkStageHandlers h{};
            h.hello = [&](const InkStageHello&, InkStageHello& mine, std::string&) {
                int sc = shrink_on_next_hello_chunk.exchange(0);
                int sx = shrink_on_next_hello_ctx.exchange(0);
                if (sc > 0) chunk.store(sc);
                if (sx > 0) max_ctx.store(sx);
                mine.hidden = kH; mine.stage_begin = kB; mine.stage_end = kE;
                mine.max_slots = kMaxSlots; mine.max_ctx = max_ctx.load(); mine.chunk = chunk.load();
                mine.kv_dtype = 1; mine.pack_hash = 0x1122334455667788ull;
                mine.row_formats = kStageRowsAll;
                return true;
            };
            h.ensure_kv_cap = [&](int need_tokens, bool& ok_out, int& cap_out, std::string&) {
                int lim = kv_limit.load();
                if (lim > 0 && need_tokens > lim) {
                    ok_out = false;
                    cap_out = lim;
                } else {
                    ok_out = true;
                    cap_out = (lim > 0) ? lim : std::max(need_tokens, max_ctx.load());
                }
                return true;
            };
            h.step = [&](int M, int mode, int slot0, int p0, bool, const int32_t* sl, const int32_t* ps,
                         const float* in, int, float* out, int& ov, int& tv, std::string& serr) {
                if (!guard.validate_step(M, mode, slot0, p0, sl, ps, serr)) return false;
                int mp = (mode == 0) ? (p0 + M - 1) : 0;
                if (mode == 1) for (int r = 0; r < M; ++r) mp = std::max(mp, ps[r]);
                int lim = kv_limit.load();
                if (lim > 0 && mp + 1 > lim) {
                    serr = "KV_CAP_EXCEEDED:" + std::to_string(lim) + ": mock worker cap";
                    return false;
                }
                if (M > 0) std::fill(out, out + (size_t)kOutV * (size_t)M * kH, 0.f);
                for (int r = 0; r < M; ++r) {
                    int s = (mode == 1) ? sl[r] : slot0;
                    int p = (mode == 1) ? ps[r] : (p0 + r);
                    out[(size_t)r * kH] = slots[s].step_in_place(p, in[(size_t)r * kH]);
                }
                guard.commit_step(M, mode, slot0, p0, sl, ps);
                ov = kOutV; tv = 0;
                return true;
            };
            h.prefill = [&](int M, int slot0, int p0, int max_pos_hint, bool,
                            const float* in, int, float* out, int& ov, int& tv, std::string& serr) {
                if (M > max_seen_chunk.load()) max_seen_chunk.store(M);
                if (!guard.validate_prefill(M, slot0, p0, serr)) return false;
                int lim = kv_limit.load();
                if (lim > 0 && std::max(p0 + M, max_pos_hint) > lim) {
                    serr = "KV_CAP_EXCEEDED:" + std::to_string(lim) + ": mock worker cap";
                    return false;
                }
                if (M > 0) std::fill(out, out + (size_t)kOutV * (size_t)M * kH, 0.f);
                for (int r = 0; r < M; ++r) {
                    out[(size_t)r * kH] = slots[slot0].step_in_place(p0 + r, in[(size_t)r * kH]);
                }
                guard.commit_prefill(M, slot0, p0);
                ov = kOutV; tv = 0;
                return true;
            };
            h.reset_slot = [&](int s, std::string& serr) {
                int target = drop_on_reset_slot.load();
                if (target >= 0 && s == target) {
                    drop_on_reset_slot.store(-1);
                    serr = "simulated worker drop on reset_slot";
                    return false;
                }
                if (s >= 0 && s < kMaxSlots) {
                    slots[s].reset();
                    ckpt_valid[s] = false;
                    ckpt_len[s] = 0;
                }
                guard.reset_slot(s);
                return true;
            };
            h.save_ckpt = [&](int s, int seq_len, bool, bool& ok, std::string& serr) {
                if (drop_on_save_ckpt.load() > 0) {
                    drop_on_save_ckpt.fetch_sub(1);
                    serr = "simulated worker drop on save_ckpt";
                    return false;
                }
                if (s >= 0 && s < kMaxSlots && seq_len > 0) {
                    ckpt_slots[s] = slots[s];
                    ckpt_len[s] = seq_len;
                    ckpt_valid[s] = true;
                    ok = true;
                } else {
                    ok = false;
                }
                return true;
            };
            h.restore_ckpt = [&](int s, int seq_len, bool, bool& ok, std::string&) {
                if (s >= 0 && s < kMaxSlots && ckpt_valid[s] && ckpt_len[s] == seq_len) {
                    slots[s] = ckpt_slots[s];
                    guard.on_restore_ckpt(s, seq_len);
                    restore_ckpt_hits.fetch_add(1);
                    ok = true;
                } else {
                    ok = false;
                }
                return true;
            };
            h.disconnected = [&]() {
                for (int s = 0; s < kMaxSlots; ++s) {
                    slots[s].reset();
                    ckpt_valid[s] = false;
                    ckpt_len[s] = 0;
                }
                guard.reset_all();
            };
            int rc = serve_ink_stage("127.0.0.1", requested_port, cred, h, buf, stats, &stop, &bound_port);
            if (bound_port.load() == 0) bound_port.store(rc == 0 ? -2 : -1);
        });
        while (bound_port.load() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    ~StatefulWorker() { shutdown(); }
    void shutdown() {
        stop.store(true);
        if (thr.joinable()) thr.join();
    }
};

#ifndef _WIN32
struct ServeChild {
    pid_t pid = -1;
    FILE* to_child = nullptr;
    FILE* from_child = nullptr;
    ServeChild() = default;
    ServeChild(const ServeChild&) = delete;
    ServeChild& operator=(const ServeChild&) = delete;
    ServeChild(ServeChild&& o) noexcept : pid(o.pid), to_child(o.to_child), from_child(o.from_child) {
        o.pid = -1; o.to_child = nullptr; o.from_child = nullptr;
    }
    ~ServeChild() { finish(); }

    void send(const std::string& line) {
        std::fprintf(to_child, "%s\n", line.c_str());
        std::fflush(to_child);
    }
    bool readline(std::string& out) {
        char buf[4096];
        if (!std::fgets(buf, sizeof buf, from_child)) return false;
        out = buf;
        while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
        return true;
    }
    int finish() {
        if (to_child) { std::fclose(to_child); to_child = nullptr; }
        if (from_child) { std::fclose(from_child); from_child = nullptr; }
        int st = 0;
        if (pid > 0) { waitpid(pid, &st, 0); pid = -1; }
        return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    }
};

ServeChild spawn_child(const char* exe, const std::string& hp, const std::string& tls_dir, int parallel, int max_ctx, bool gate = false) {
    int p_in[2], p_out[2];
    if (pipe(p_in) != 0 || pipe(p_out) != 0) std::abort();
    pid_t pid = fork();
    if (pid == 0) {
        dup2(p_in[0], STDIN_FILENO);
        dup2(p_out[1], STDOUT_FILENO);
        for (int fd = 3; fd < 1024; ++fd) close(fd);
        std::string par_s = std::to_string(parallel);
        std::string ctx_s = std::to_string(max_ctx);
        char* argv_c[] = {
            const_cast<char*>(exe), const_cast<char*>("--serve-child"),
            const_cast<char*>(hp.c_str()), const_cast<char*>(tls_dir.c_str()),
            const_cast<char*>(par_s.c_str()), const_cast<char*>(ctx_s.c_str()), gate ? const_cast<char*>("--gate-second") : nullptr, nullptr
        };
        execv(exe, argv_c);
        _exit(127);
    }
    close(p_in[0]); close(p_out[1]);
    ServeChild sc;
    sc.pid = pid;
    sc.to_child = fdopen(p_in[1], "w");
    sc.from_child = fdopen(p_out[0], "r");
    return sc;
}

bool wait_ready(ServeChild& sc) {
    std::string line;
    while (sc.readline(line)) {
        if (line.rfind("READY ", 0) == 0) return true;
    }
    return false;
}

void run_scenario_1_active_decode_reconnect(const char* exe, const std::string& dm,
                                            std::shared_ptr<TlsCredentials> cred_w) {
    StatefulWorker wk; wk.cred = cred_w; wk.start();
    CHECK(wk.bound_port.load() > 0, "S1 worker bound");
    const std::string hp = "127.0.0.1:" + std::to_string(wk.bound_port.load());
    auto sc = spawn_child(exe, hp, dm, 4, 64, true);
    CHECK(wait_ready(sc), "S1 child emitted READY");
    std::string line;

    std::vector<int32_t> p0 = {1, 2, 3, 4};
    auto gt0 = ground_truth(p0, 10);
    sc.send("BGEN 0 10 temperature=0 slot_read=1 1,2,3,4");
    std::vector<int32_t> got0;
    bool saw_fatal = false;
    while (sc.readline(line)) {
        if (line.rfind("BT 0 ", 0) == 0) {
            got0.push_back(std::atoi(line.c_str() + 5));
            if (got0.size() == 2) {
                wk.drop_on_reset_slot.store(1);
                sc.send("BGEN 1 2 temperature=0 slot_read=1 40,41,42,43");
            }
        }
        if (line.rfind("ERR fatal remote stage state reset", 0) == 0) { saw_fatal = true; break; }
        if (line.rfind("BDONE 0 ", 0) == 0) break;
    }
    int rc = sc.finish();
    wk.shutdown();

    CHECK(saw_fatal, "S1: active decode interrupted by worker disconnect/reconnect must emit ERR fatal remote stage state reset");
    CHECK(rc == 1, "S1: serve process exits 1 on fatal epoch abort");
    // Every token emitted BEFORE disconnect must exactly match ground truth (zero corrupted tokens!)
    CHECK(got0.size() >= 2 && got0.size() < gt0.size(), "S1: aborted mid-stream before emitting corrupted tail");
    for (size_t i = 0; i < got0.size(); ++i) {
        CHECK(got0[i] == gt0[i], "S1: zero corrupted tokens emitted before fatal abort");
    }
}

void run_scenario_2_idle_reconnect_followup(const char* exe, const std::string& dm,
                                            std::shared_ptr<TlsCredentials> cred_w) {
    StatefulWorker wk; wk.cred = cred_w; wk.start();
    CHECK(wk.bound_port.load() > 0, "S2 worker bound");
    const std::string hp = "127.0.0.1:" + std::to_string(wk.bound_port.load());
    auto sc = spawn_child(exe, hp, dm, 4, 64);
    CHECK(wait_ready(sc), "S2 child emitted READY");
    std::string line;

    // Turn 1 on slot 2 populates cached_prefix = [1,2,3,4,T0]
    std::vector<int32_t> p1 = {1, 2, 3, 4};
    auto gt1 = ground_truth(p1, 2);
    sc.send("BGEN 2 2 temperature=0 slot_read=1 1,2,3,4");
    std::vector<int32_t> got1;
    while (sc.readline(line)) {
        if (line.rfind("BT 2 ", 0) == 0) got1.push_back(std::atoi(line.c_str() + 5));
        if (line.rfind("BDONE 2 ", 0) == 0) break;
    }
    CHECK(got1 == gt1, "S2: Turn 1 matches ground truth");

    // While idle, slot 1 triggers disconnect + reconnect -> all worker & main slots wiped, serve stays alive!
    wk.drop_on_reset_slot.store(1);
    sc.send("BGEN 1 2 temperature=0 slot_read=1 50,51,52,53");
    auto gt_s1 = ground_truth({50, 51, 52, 53}, 2);
    std::vector<int32_t> got_s1;
    while (sc.readline(line)) {
        if (line.rfind("BT 1 ", 0) == 0) got_s1.push_back(std::atoi(line.c_str() + 5));
        if (line.rfind("BDONE 1 ", 0) == 0) break;
    }
    CHECK(got_s1 == gt_s1, "S2: fresh slot 1 after idle reconnect matches ground truth");

    // Follow-up Turn 2 on slot 2 MUST NOT resume stale cached_prefix and MUST match ground truth!
    std::vector<int32_t> p2 = {1, 2, 3, 4, gt1[0], 7, 8};
    auto gt2 = ground_truth(p2, 4);
    sc.send("BGEN 2 4 temperature=0 slot_read=1 " + join_ids(p2));
    bool saw_resume = false;
    std::vector<int32_t> got2;
    while (sc.readline(line)) {
        if (line.rfind("RESUME ", 0) == 0) saw_resume = true;
        if (line.rfind("BT 2 ", 0) == 0) got2.push_back(std::atoi(line.c_str() + 5));
        if (line.rfind("BDONE 2 ", 0) == 0) break;
    }
    sc.send("QUIT");
    int rc = sc.finish();
    wk.shutdown();

    CHECK(rc == 0, "S2: clean QUIT exit 0");
    CHECK(!saw_resume, "S2: stale cached_prefix invalidated (no RESUME)");
    CHECK(got2 == gt2, "S2: Turn 2 after idle reconnect matches ground truth 100%");
}

void run_scenario_3_narrow_window_save_ckpt(const char* exe, const std::string& dm,
                                            std::shared_ptr<TlsCredentials> cred_w) {
    StatefulWorker wk; wk.cred = cred_w; wk.drop_on_save_ckpt.store(1); wk.start();
    CHECK(wk.bound_port.load() > 0, "S3 worker bound");
    const std::string hp = "127.0.0.1:" + std::to_string(wk.bound_port.load());
    auto sc = spawn_child(exe, hp, dm, 2, 64);
    CHECK(wait_ready(sc), "S3 child emitted READY");
    std::string line;

    std::vector<int32_t> p(20);
    for (int i = 0; i < 20; ++i) p[i] = 20 + i;
    sc.send("GEN 4 temperature=0 " + join_ids(p));
    std::vector<int32_t> got;
    bool saw_fatal = false;
    while (sc.readline(line)) {
        if (line.rfind("T ", 0) == 0) got.push_back(std::atoi(line.c_str() + 2));
        if (line.rfind("ERR fatal remote stage state reset", 0) == 0) { saw_fatal = true; break; }
        if (line.rfind("DONE ", 0) == 0) break;
    }
    int rc = sc.finish();
    wk.shutdown();

    CHECK(saw_fatal, "S3: disconnect on save_prompt_checkpoint must emit ERR fatal remote stage state reset before decode");
    CHECK(rc == 1, "S3: serve exits 1");
    CHECK(got.empty(), "S3: zero corrupted decode tokens emitted");
}

void run_scenario_4_atomic_kv_cap(const char* exe, const std::string& dm,
                                  std::shared_ptr<TlsCredentials> cred_w) {
    StatefulWorker wk; wk.cred = cred_w; wk.max_ctx.store(64); wk.kv_limit.store(16); wk.start();
    CHECK(wk.bound_port.load() > 0, "S4 worker bound");
    const std::string hp = "127.0.0.1:" + std::to_string(wk.bound_port.load());
    auto sc = spawn_child(exe, hp, dm, 4, 64);
    CHECK(wait_ready(sc), "S4 child emitted READY");
    std::string line;

    std::vector<int32_t> p0 = {5, 6, 7, 8};
    auto gt0 = ground_truth(p0, 8);
    std::vector<int32_t> p1(20);
    for (int i = 0; i < 20; ++i) p1[i] = 100 + i;

    // Step 1 prefills slot 0 [0..3] (finishes prefill!) and slot 1 [0..15] (within kv_limit=16).
    // Step 2 schedules slot 0 decode at pos=4 AND slot 1 prefill [16..19] (exceeds kv_limit=16)!
    sc.send("BGEN 0 8 temperature=0 slot_read=1 " + join_ids(p0));
    sc.send("BGEN 1 2 temperature=0 slot_read=1 " + join_ids(p1));
    std::vector<int32_t> got0;
    bool slot1_ended_len = false;
    while (sc.readline(line)) {
        if (line.rfind("BT 0 ", 0) == 0) got0.push_back(std::atoi(line.c_str() + 5));
        if (line.rfind("BDONE 1 ", 0) == 0 && line.find(" length ") != std::string::npos) slot1_ended_len = true;
        if (line.rfind("BDONE 0 ", 0) == 0) break;
    }
    // Verify slot 1 was cleanly reset and can now serve a short prompt!
    std::vector<int32_t> p1_short = {30, 31, 32};
    auto gt1_short = ground_truth(p1_short, 3);
    sc.send("BGEN 1 3 temperature=0 slot_read=1 " + join_ids(p1_short));
    std::vector<int32_t> got1_short;
    while (sc.readline(line)) {
        if (line.rfind("BT 1 ", 0) == 0) got1_short.push_back(std::atoi(line.c_str() + 5));
        if (line.rfind("BDONE 1 ", 0) == 0) break;
    }
    sc.send("QUIT");
    int rc = sc.finish();
    wk.shutdown();

    CHECK(rc == 0, "S4: serve stays alive and exits 0 on QUIT");
    CHECK(slot1_ended_len, "S4: overlong slot 1 ended cleanly with reason length");
    CHECK(got0 == gt0, "S4: concurrent decoding slot 0 is 100% bit-identical to solo ground truth (no ShortConv double-roll)");
    CHECK(got1_short == gt1_short, "S4: slot 1 cleanly serves subsequent short request after reset");
}

void run_scenario_5_reconnect_renegotiate_limits(const char* exe, const std::string& dm,
                                                 std::shared_ptr<TlsCredentials> cred_w) {
    StatefulWorker wk; wk.cred = cred_w; wk.max_ctx.store(64); wk.chunk.store(32); wk.start();
    CHECK(wk.bound_port.load() > 0, "S5 worker bound");
    const std::string hp = "127.0.0.1:" + std::to_string(wk.bound_port.load());
    auto sc = spawn_child(exe, hp, dm, 4, 64);
    CHECK(wait_ready(sc), "S5 child emitted READY");
    std::string line;

    // Idle disconnect where restarted worker advertises smaller chunk=4 and max_ctx=12
    wk.shrink_on_next_hello_chunk.store(4);
    wk.shrink_on_next_hello_ctx.store(12);
    wk.drop_on_reset_slot.store(0);
    // 14-token prompt exceeds restarted worker's new max_ctx=12 -> must be rejected cleanly on admission!
    std::vector<int32_t> p_big(14);
    for (int i = 0; i < 14; ++i) p_big[i] = 10 + i;
    sc.send("GEN 2 temperature=0 " + join_ids(p_big));
    bool saw_range_err = false;
    while (sc.readline(line)) {
        if (line.rfind("ERR prompt length out of range (1..11)", 0) == 0) { saw_range_err = true; break; }
        if (line.rfind("DONE ", 0) == 0 || line.rfind("ERR ", 0) == 0) break;
    }
    CHECK(saw_range_err, "S5: overlong prompt rejected against re-negotiated eff_max_ctx=12");

    // 8-token prompt fits max_ctx=12 and must stream in chunks <= re-negotiated micro_chunk=4!
    wk.max_seen_chunk.store(0);
    std::vector<int32_t> p_ok = {1, 2, 3, 4, 5, 6, 7, 8};
    auto gt_ok = ground_truth(p_ok, 3);
    sc.send("GEN 3 temperature=0 " + join_ids(p_ok));
    std::vector<int32_t> got_ok;
    while (sc.readline(line)) {
        if (line.rfind("T ", 0) == 0) got_ok.push_back(std::atoi(line.c_str() + 2));
        if (line.rfind("DONE ", 0) == 0) break;
    }
    sc.send("QUIT");
    int rc = sc.finish();
    wk.shutdown();

    CHECK(rc == 0, "S5: clean QUIT exit 0");
    CHECK(wk.max_seen_chunk.load() > 0 && wk.max_seen_chunk.load() <= 4,
          "S5: prefill respected re-negotiated micro_chunk=4");
    CHECK(got_ok == gt_ok, "S5: 8-token prompt matches ground truth after limit re-negotiation");
}

void run_scenario_7_checkpoint_restore_followup(const char* exe, const std::string& dm,
                                                std::shared_ptr<TlsCredentials> cred_w) {
    StatefulWorker wk; wk.cred = cred_w; wk.start();
    CHECK(wk.bound_port.load() > 0, "S7 worker bound");
    const std::string hp = "127.0.0.1:" + std::to_string(wk.bound_port.load());
    auto sc = spawn_child(exe, hp, dm, 2, 64);
    CHECK(wait_ready(sc), "S7 child emitted READY");
    std::string line;

    // Turn 1: prompt len=20 (>=16) triggers save_prompt_checkpoint at ckpt_at=19, then generates 4 tokens.
    std::vector<int32_t> p1(20);
    for (int i = 0; i < 20; ++i) p1[i] = 20 + i;
    auto gt1 = ground_truth(p1, 4);
    sc.send("GEN 4 temperature=0 " + join_ids(p1));
    std::vector<int32_t> got1;
    while (sc.readline(line)) {
        if (line.rfind("T ", 0) == 0) got1.push_back(std::atoi(line.c_str() + 2));
        if (line.rfind("DONE ", 0) == 0) break;
    }
    CHECK(got1 == gt1, "S7: Turn 1 matches ground truth");

    // Turn 2: same 19-token prefix, DIFFERENT token at index 19 (simulating stripped thinking / branch edit).
    // full_match == 0 (cached_prefix has len 23 with p1[19]), ckpt_match == 19 -> MUST restore_prompt_checkpoint
    // and rewind Worker InkRemoteSlotGuard to 19 without SLOT_POS_MISMATCH!
    std::vector<int32_t> p2(p1.begin(), p1.begin() + 19);
    p2.push_back(99); p2.push_back(101); p2.push_back(102);
    auto gt2 = ground_truth(p2, 5);
    sc.send("GEN 5 temperature=0 " + join_ids(p2));
    int resume_n = -1;
    std::vector<int32_t> got2;
    while (sc.readline(line)) {
        if (line.rfind("RESUME ", 0) == 0) resume_n = std::atoi(line.c_str() + 7);
        if (line.rfind("T ", 0) == 0) got2.push_back(std::atoi(line.c_str() + 2));
        if (line.rfind("DONE ", 0) == 0) break;
    }
    sc.send("QUIT");
    int rc = sc.finish();
    const int ckpt_hits = wk.restore_ckpt_hits.load();
    wk.shutdown();

    CHECK(rc == 0, "S7: clean QUIT exit 0");
    CHECK(resume_n == 19, "S7: Turn 2 resumed exact 19-token prompt checkpoint");
    CHECK(ckpt_hits == 1, "S7: Worker restore_ckpt handler executed with InkRemoteSlotGuard ON");
    CHECK(got2 == gt2, "S7: Turn 2 after checkpoint restore matches solo ground truth 100%");
}

void run_scenario_8_normal_multiturn_full_match(const char* exe, const std::string& dm,
                                                std::shared_ptr<TlsCredentials> cred_w) {
    StatefulWorker wk; wk.cred = cred_w; wk.start();
    CHECK(wk.bound_port.load() > 0, "S8 worker bound");
    const std::string hp = "127.0.0.1:" + std::to_string(wk.bound_port.load());
    auto sc = spawn_child(exe, hp, dm, 2, 64);
    CHECK(wait_ready(sc), "S8 child emitted READY");
    std::string line;

    // 3-turn normal follow-up on slot 0 using full_match RESUME with InkRemoteSlotGuard enabled.
    std::vector<int32_t> p1 = {5, 6, 7, 8, 9};
    auto gt1 = ground_truth(p1, 3);
    sc.send("GEN 3 temperature=0 " + join_ids(p1));
    std::vector<int32_t> got1;
    while (sc.readline(line)) {
        if (line.rfind("T ", 0) == 0) got1.push_back(std::atoi(line.c_str() + 2));
        if (line.rfind("DONE ", 0) == 0) break;
    }
    CHECK(got1 == gt1, "S8: Turn 1 matches ground truth");

    // Note: cached_prefix after Turn 1 is p1 + gt1[0..1] (len 7; final emitted token gt1[2] was not fed back yet).
    std::vector<int32_t> p2 = p1;
    p2.insert(p2.end(), gt1.begin(), gt1.end());
    p2.push_back(70); p2.push_back(71);
    auto gt2 = ground_truth(p2, 3);
    sc.send("GEN 3 temperature=0 " + join_ids(p2));
    int res2 = -1;
    std::vector<int32_t> got2;
    while (sc.readline(line)) {
        if (line.rfind("RESUME ", 0) == 0) res2 = std::atoi(line.c_str() + 7);
        if (line.rfind("T ", 0) == 0) got2.push_back(std::atoi(line.c_str() + 2));
        if (line.rfind("DONE ", 0) == 0) break;
    }
    CHECK(res2 == 7, "S8: Turn 2 full_match RESUME 7 with SlotGuard ON");
    CHECK(got2 == gt2, "S8: Turn 2 matches ground truth");

    std::vector<int32_t> p3 = p2;
    p3.insert(p3.end(), gt2.begin(), gt2.end());
    p3.push_back(80);
    auto gt3 = ground_truth(p3, 4);
    sc.send("GEN 4 temperature=0 " + join_ids(p3));
    int res3 = -1;
    std::vector<int32_t> got3;
    while (sc.readline(line)) {
        if (line.rfind("RESUME ", 0) == 0) res3 = std::atoi(line.c_str() + 7);
        if (line.rfind("T ", 0) == 0) got3.push_back(std::atoi(line.c_str() + 2));
        if (line.rfind("DONE ", 0) == 0) break;
    }
    sc.send("QUIT");
    int rc = sc.finish();
    wk.shutdown();

    CHECK(rc == 0, "S8: clean QUIT exit 0");
    CHECK(res3 == 12, "S8: Turn 3 full_match RESUME 12 with SlotGuard ON");
    CHECK(got3 == gt3, "S8: Turn 3 matches ground truth");
}

void run_scenario_9_idle_silent_restart_full_match(const char* exe, const std::string& dm,
                                                   std::shared_ptr<TlsCredentials> cred_w) {
    StatefulWorker wk; wk.cred = cred_w; wk.start();
    const int port = wk.bound_port.load();
    CHECK(port > 0, "S9 worker bound");
    const std::string hp = "127.0.0.1:" + std::to_string(port);
    auto sc = spawn_child(exe, hp, dm, 4, 64);
    CHECK(wait_ready(sc), "S9 child emitted READY");
    std::string line;

    // Turn 1 on slot 2 populates cached_prefix = [1,2,3,4,T0]
    std::vector<int32_t> p1 = {1, 2, 3, 4};
    auto gt1 = ground_truth(p1, 2);
    sc.send("BGEN 2 2 temperature=0 slot_read=1 1,2,3,4");
    std::vector<int32_t> got1;
    while (sc.readline(line)) {
        if (line.rfind("BT 2 ", 0) == 0) got1.push_back(std::atoi(line.c_str() + 5));
        if (line.rfind("BDONE 2 ", 0) == 0) break;
    }
    CHECK(got1 == gt1, "S9: Turn 1 matches ground truth");

    // Silently shut down and restart worker on the SAME port while Main is completely idle!
    wk.shutdown();
    wk.start(port);
    CHECK(wk.bound_port.load() == port, "S9 worker rebound same port");

    // Immediately send a full_match follow-up on slot 2 (NO preceding reset_slot on any other slot!).
    // check_connection_alive() Ping detects the dead socket inside prepare_req, wipes prefix, reconnects,
    // and serves Turn 2 accurately while keeping Main alive!
    std::vector<int32_t> p2 = {1, 2, 3, 4, gt1[0], 7, 8};
    auto gt2 = ground_truth(p2, 4);
    sc.send("BGEN 2 4 temperature=0 slot_read=1 " + join_ids(p2));
    bool saw_resume = false;
    std::vector<int32_t> got2;
    while (sc.readline(line)) {
        if (line.rfind("RESUME ", 0) == 0) saw_resume = true;
        if (line.rfind("BT 2 ", 0) == 0) got2.push_back(std::atoi(line.c_str() + 5));
        if (line.rfind("BDONE 2 ", 0) == 0) break;
    }
    sc.send("QUIT");
    int rc = sc.finish();
    wk.shutdown();

    CHECK(rc == 0, "S9: Main stayed alive and exited 0 on QUIT after silent idle worker restart");
    CHECK(!saw_resume, "S9: liveness Ping invalidated stale cached_prefix (no RESUME)");
    CHECK(got2 == gt2, "S9: direct full_match follow-up after silent idle restart matches ground truth 100%");
}
#endif

void run_scenario_6_worker_slot_guard_over_tls(const std::string& dm, std::shared_ptr<TlsCredentials> cred_w) {
    StatefulWorker wk; wk.cred = cred_w; wk.start();
    CHECK(wk.bound_port.load() > 0, "S6 worker bound");
    const std::string hp = "127.0.0.1:" + std::to_string(wk.bound_port.load());
    std::string err;
    auto cred_m = TlsCredentials::load(dm, err);
    CHECK(cred_m != nullptr, err.c_str());

    InkStageHello mine{}, peer{};
    mine.hidden = kH; mine.stage_begin = kB; mine.stage_end = kE;
    mine.max_slots = kMaxSlots; mine.max_ctx = 64; mine.chunk = 32;
    mine.kv_dtype = 1; mine.pack_hash = 0x1122334455667788ull;
    mine.row_formats = 1u << (uint32_t)StageRows::F32;

    std::vector<float> tx((size_t)kInV * 4 * kH, 0.25f), rx((size_t)kOutV * 4 * kH, 0.f);

    // 6a: Fresh worker (slot_len[0] == 0) must reject pos=5 with SLOT_POS_MISMATCH and drop connection!
    {
        InkStageClient cli;
        cli.set_credentials(cred_m);
        CHECK(cli.connect(hp, mine, peer, err, 5), err.c_str());
        std::string serr;
        CHECK(!cli.step(1, 0, 0, 5, false, nullptr, nullptr, tx.data(), kInV, rx.data(), kOutV, serr),
              "S6a: skipping pos=5 on wiped slot 0 must fail");
        CHECK(serr.find("SLOT_POS_MISMATCH") != std::string::npos, "S6a: worker reports SLOT_POS_MISMATCH");
        CHECK(!cli.connected(), "S6a: non-recoverable SLOT_POS_MISMATCH aborts connection");
    }

    // 6b: Advance slot 0 to len=4, then retry stale pos=3 -> must reject double-step with SLOT_POS_MISMATCH!
    {
        InkStageClient cli;
        cli.set_credentials(cred_m);
        CHECK(cli.connect(hp, mine, peer, err, 5), err.c_str());
        CHECK(cli.step(4, 0, 0, 0, false, nullptr, nullptr, tx.data(), kInV, rx.data(), kOutV, err), err.c_str());
        std::string serr;
        CHECK(!cli.step(1, 0, 0, 3, false, nullptr, nullptr, tx.data(), kInV, rx.data(), kOutV, serr),
              "S6b: stale double-step pos=3 must fail");
        CHECK(serr.find("SLOT_POS_MISMATCH") != std::string::npos, "S6b: worker reports SLOT_POS_MISMATCH on retry");
        CHECK(!cli.connected(), "S6b: non-recoverable SLOT_POS_MISMATCH aborts connection");
    }
    wk.shutdown();
}

}  // namespace

int main(int argc, char** argv) {
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
    if (argc >= 6 && std::string(argv[1]) == "--serve-child") {
        std::string hp = argv[2], tls_dir = argv[3];
        int par = std::atoi(argv[4]), ctx = std::atoi(argv[5]);
        ink2::InkModelFile mf;
        mf.m.c.n_phys = 24; mf.m.c.n_visits = 48; mf.m.c.hidden = kH;
        mf.m.c.vocab_unpadded = kV; mf.m.c.eos_token_id = 254; mf.m.c.eot_token_id = 255;
        ink2::ServeConfig cfg;
        cfg.model_path = "mock.strata";
        cfg.bopts.parallel = par;
        cfg.bopts.max_ctx = ctx;
        cfg.bopts.chunk = 32;
        cfg.draft_mode = "off";
        cfg.anti_loop = false;
        CpuRemoteMainBackend be(hp, tls_dir, par, ctx, 32);
        std::string err;
        if (!be.init(mf, cfg.bopts, err)) {
            std::fprintf(stderr, "child init err: %s\n", err.c_str());
            return 2;
        }
        static std::ostream barrier_stream(&input_barrier);
        if (argc >= 7 && std::string(argv[6]) == "--gate-second") {
            be.gate_second_command = true;
            std::cin.tie(&barrier_stream);
        }
        int rc = ink2::run_serve_loop(cfg, mf, be);
        ink2::leave_after_quit(rc);
    }
#endif
    if (!stage_tls_available()) {
        std::printf("ink_remote_serve_test: SKIP (TLS not built)\n");
        return 0;
    }

    namespace fs = std::filesystem;
    const auto uniq = std::chrono::steady_clock::now().time_since_epoch().count();
#ifndef _WIN32
    const long pid_tag = (long) getpid();
#else
    const long pid_tag = 0;
#endif
    const fs::path tmp = fs::temp_directory_path() /
                         ("ink_remote_serve_test_" + std::to_string(pid_tag) + "_" + std::to_string(uniq));
    fs::remove_all(tmp);
    const fs::path dm = tmp / "main", dw = tmp / "wk";
    std::string fpm, fpw, err;
    if (!stage_keygen(dm.string(), "main-srv", fpm, err) || !stage_keygen(dw.string(), "wk-srv", fpw, err)) {
        std::fprintf(stderr, "keygen failed: %s\n", err.c_str());
        return 1;
    }
    copy_file_simple(dw / "cert.pem", dm / "peers" / "wk.pem");
    copy_file_simple(dm / "cert.pem", dw / "peers" / "main.pem");
    auto cred_w = TlsCredentials::load(dw.string(), err);
    if (!cred_w) {
        std::fprintf(stderr, "worker cred load failed: %s\n", err.c_str());
        return 1;
    }

#ifndef _WIN32
    run_scenario_1_active_decode_reconnect(argv[0], dm.string(), cred_w);
    run_scenario_2_idle_reconnect_followup(argv[0], dm.string(), cred_w);
    run_scenario_3_narrow_window_save_ckpt(argv[0], dm.string(), cred_w);
    run_scenario_4_atomic_kv_cap(argv[0], dm.string(), cred_w);
    run_scenario_5_reconnect_renegotiate_limits(argv[0], dm.string(), cred_w);
    run_scenario_7_checkpoint_restore_followup(argv[0], dm.string(), cred_w);
    run_scenario_8_normal_multiturn_full_match(argv[0], dm.string(), cred_w);
    run_scenario_9_idle_silent_restart_full_match(argv[0], dm.string(), cred_w);
#endif
    run_scenario_6_worker_slot_guard_over_tls(dm.string(), cred_w);

    fs::remove_all(tmp);
    if (g_fail != 0) {
        std::fprintf(stderr, "ink_remote_serve_test: %d FAILED\n", g_fail);
        return 1;
    }
#ifndef _WIN32
    std::printf("ink_remote_serve_test: PASS (9/9: active-decode epoch abort, idle-reconnect prefix wipe, save_ckpt narrow window, atomic EnsureKvCap, limit re-negotiation, worker SLOT_POS_MISMATCH guard, checkpoint restore follow-up, normal 3-turn full_match, silent idle restart full_match)\n");
#else
    std::printf("ink_remote_serve_test: PASS (1/1: worker SLOT_POS_MISMATCH guard; POSIX fork scenarios skipped on Windows)\n");
#endif
    return 0;
}
