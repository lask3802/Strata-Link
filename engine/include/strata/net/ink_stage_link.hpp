// include/strata/net/ink_stage_link.hpp - Remote-stage transport for Inkling-2-Mini (Strata Link over TLS 1.3).
//
// Cuts the 24-physical-layer / 48-visit Inkling-2-Mini looped transformer around the looped core [6, 18):
//   - Main owns physical layers [0, B) (prelude prefix), [E, 24) (coda suffix), embedding, output depth-mix/norm,
//     unembed head, sampling and the API / CLI loop, with 0 <= B <= 6 and 18 <= E <= 24.
//   - Worker owns physical layers [B, E), enclosing all 3 passes of the core [6, 18) locally (visits 6..41), so
//     every forward pass crosses the network exactly twice (Main -> Worker at B, Worker -> Main at E) instead of 6.
//
// Wire payloads are minimal:
//   - Main -> Worker sends d_cur plus d_blocks[0 .. in_blocks(B)-1] (for B=6: 2 vectors = 18.4 KB/tok fp32, 9.2 KB bf16).
//   - Worker -> Main sends d_cur plus only the new blocks d_blocks[skip_blocks(B) .. out_total_blocks(E)-1] (for B=6,E=18:
//     2 vectors, since Main already kept d_blocks[0] and d_blocks[1] == d_prelude), plus optional drafter taps.
//
// Transport reuses Strata Link's TLS 1.3 mutual cert-pinning (stage_tls.hpp) and row formats (StageRows fp32/bf16).
// Prefill chunks pipeline across both machines (concurrent send/recv on Main, dedicated recv + serve + reply threads on
// Worker); single-token and batched decode steps run synchronously with TCP_NODELAY and worker timing in the header.
#pragma once

#include "strata/net/stage_link.hpp"
#include "strata/net/stage_tls.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace strata::net {

inline constexpr uint32_t kInkStageMagic = 0x4b4e4953u;   // "SINK"
inline constexpr uint32_t kInkStageProtocol = 2;

// ---- Pure cut-range geometry helpers (header-only, GPU-free) ----

inline constexpr bool ink_stage_range_valid(int stage_begin, int stage_end,
                                            int core_start = 6, int core_end = 18,
                                            int n_phys = 24) noexcept {
    return stage_begin >= 0 && stage_begin <= core_start &&
           stage_end >= core_end && stage_end <= n_phys &&
           stage_begin < stage_end;
}

inline constexpr int ink_stage_visit_phys(int visit, int core_start = 6, int core_end = 18,
                                          int num_passes = 3) noexcept {
    const int core_len = core_end - core_start;
    if (visit < core_start) return visit;
    if (visit < core_start + num_passes * core_len) {
        return core_start + ((visit - core_start) % core_len);
    }
    return core_end + (visit - core_start - num_passes * core_len);
}

inline constexpr bool ink_stage_worker_owns_layer(int ip, int stage_begin, int stage_end) noexcept {
    return ip >= stage_begin && ip < stage_end;
}

inline constexpr bool ink_stage_main_owns_layer(int ip, int stage_begin, int stage_end, int n_phys = 24) noexcept {
    return ip >= 0 && ip < n_phys && !ink_stage_worker_owns_layer(ip, stage_begin, stage_end);
}

inline constexpr bool ink_stage_worker_owns_visit(int visit, int stage_begin, int stage_end,
                                                  int core_start = 6, int core_end = 18,
                                                  int num_passes = 3) noexcept {
    return ink_stage_worker_owns_layer(ink_stage_visit_phys(visit, core_start, core_end, num_passes),
                                       stage_begin, stage_end);
}

// Attn-res block count already populated before physical layer `ip` runs (block boundary at ip % block_size == 0).
inline constexpr int ink_stage_blocks_before(int ip, int block_size = 6) noexcept {
    return (ip <= 0) ? 0 : ((ip - 1) / block_size + 1);
}

// Vectors sent Main -> Worker at `stage_begin`: d_cur + d_blocks[0 .. in_blocks-1].
inline constexpr int ink_stage_in_blocks(int stage_begin, int block_size = 6) noexcept {
    return ink_stage_blocks_before(stage_begin, block_size);
}
inline constexpr int ink_stage_in_vecs(int stage_begin, int block_size = 6) noexcept {
    return 1 + ink_stage_in_blocks(stage_begin, block_size);
}

// Total attn-res blocks that exist when Worker exits after layer `stage_end - 1`.
inline constexpr int ink_stage_out_total_blocks(int stage_end, int block_size = 6) noexcept {
    return ink_stage_blocks_before(stage_end, block_size);
}

// Leading blocks Main already kept locally (d_blocks[0..in_blocks-1], plus d_blocks[in_blocks] == d_prelude when B == core_start).
inline constexpr int ink_stage_skip_blocks(int stage_begin, int core_start = 6, int block_size = 6) noexcept {
    const int in_b = ink_stage_in_blocks(stage_begin, block_size);
    return (stage_begin == core_start && (core_start % block_size == 0)) ? (in_b + 1) : in_b;
}

// Vectors sent Worker -> Main at `stage_end`: d_cur + d_blocks[skip_blocks .. out_total_blocks-1].
inline constexpr int ink_stage_out_vecs(int stage_begin, int stage_end,
                                        int core_start = 6, int block_size = 6) noexcept {
    const int tot = ink_stage_out_total_blocks(stage_end, block_size);
    const int skip = ink_stage_skip_blocks(stage_begin, core_start, block_size);
    return 1 + (tot > skip ? (tot - skip) : 0);
}

// Bitmask of DSpark/DFlash taps [0..2] (visits 5, 23, 41) owned by Worker. Tap 3 (visit 48) is always on Main.
inline constexpr uint32_t ink_stage_worker_tap_mask(int stage_begin, int stage_end,
                                                    int core_start = 6, int core_end = 18) noexcept {
    uint32_t mask = 0;
    if (stage_begin <= core_start - 1 && stage_end > core_start - 1) mask |= (1u << 0);  // visit 5 (ip=5)
    if (stage_begin <= core_start && stage_end >= core_end) {
        mask |= (1u << 1);  // visit 23 (ip=11 pass 1)
        mask |= (1u << 2);  // visit 41 (ip=17 pass 2)
    }
    return mask;
}

inline constexpr int ink_stage_worker_tap_count(int stage_begin, int stage_end,
                                                int core_start = 6, int core_end = 18) noexcept {
    const uint32_t m = ink_stage_worker_tap_mask(stage_begin, stage_end, core_start, core_end);
    return (int)((m & 1u) + ((m >> 1) & 1u) + ((m >> 2) & 1u));
}

// ---- Wire messages ----

enum class InkStageMsg : uint32_t {
    Hello = 1,
    HelloOk = 2,
    Step = 3,          // Synchronous decode / batched decode / small step.
                       // a = M; b = (mode & 0xff) | ((slot0 & 0xff) << 8) | ((want_taps ? 1 : 0) << 16) | ((in_vecs & 0xff) << 24);
                       // c = p0 (mode==0) or max_pos_hint (mode==1).
                       // payload: [mode==1: int32 slots[M], int32 pos[M]] + encoded rows[in_vecs * M * hidden]
    StepOk = 4,        // a = worker_us; b = (out_vecs & 0xff) | ((n_taps & 0xff) << 8);
                       // payload: encoded rows[(out_vecs + n_taps) * M * hidden]
    Prefill = 5,       // Pipelined prefill chunk (mode==0). Same header & payload layout as Step(mode=0),
                       // plus c = p0 | ((int64_t)max_pos_hint << 32) so Worker can pre-grow global KV once.
    PrefillOk = 6,     // a = worker_us; b = (out_vecs & 0xff) | ((n_taps & 0xff) << 8);
                       // payload: encoded rows[(out_vecs + n_taps) * M * hidden]
    ResetSlot = 7,     // a = slot
    ResetSlotOk = 8,
    SaveCkpt = 9,      // a = slot, b = seq_len, c = shared ? 1 : 0
    SaveCkptOk = 10,   // a = 1 if saved else 0
    RestoreCkpt = 11,  // a = slot, b = seq_len, c = shared ? 1 : 0
    RestoreCkptOk = 12,// a = 1 if restored else 0
    Error = 13,        // payload: UTF-8 error message
    Ping = 14,
    PingOk = 15,
    EnsureKvCap = 16,  // a = need_tokens (pre-grow worker global KV atomically before any Main/Worker compute)
    EnsureKvCapOk = 17,// a = 1 if capacity >= need_tokens else 0; b = current worker kv_alloc_ctx
};

#pragma pack(push, 1)
struct InkStageHeader {
    uint32_t magic = kInkStageMagic;
    uint32_t type = 0;
    int64_t a = 0, b = 0, c = 0;
    uint64_t bytes = 0;
};

struct InkStageHello {
    uint32_t protocol = kInkStageProtocol;
    int32_t n_phys = 24;
    int32_t n_visits = 48;
    int32_t hidden = 2304;
    int32_t core_start = 6;
    int32_t core_end = 18;
    int32_t num_passes = 3;
    int32_t block_size = 6;
    int32_t stage_begin = 6;
    int32_t stage_end = 18;
    int32_t max_slots = 1;
    int32_t max_ctx = 32768;
    int32_t chunk = 512;
    int32_t kv_dtype = 0;         // KvDtype enum value (0=FP16, 1=FP8, 2=K8V8, 3=K8V4)
    uint32_t row_formats = 1u << 0;
    uint32_t flags = 0;
    uint64_t pack_hash = 0;
    char build[48] = {};
    char reserved[72] = {};
};
#pragma pack(pop)
static_assert(sizeof(InkStageHeader) == 40, "InkStageHeader must be 40 bytes");
static_assert(sizeof(InkStageHello) == 192, "InkStageHello must be 192 bytes");

bool ink_hello_matches(const InkStageHello& main_h, const InkStageHello& worker_h, std::string& err);

struct InkStageStats {
    uint64_t steps = 0;
    uint64_t prefills = 0;
    uint64_t resets = 0;
    uint64_t ckpts = 0;
    uint64_t bytes_out = 0;
    uint64_t bytes_in = 0;
    double ms_step = 0.0;
    double ms_step_worker = 0.0;
    double ms_prefill = 0.0;
    double ms_prefill_worker = 0.0;
    double ms_encode = 0.0;
    double ms_decode = 0.0;
};

// ---- Main-side client ----

class InkStageClient {
public:
    InkStageClient() = default;
    ~InkStageClient();
    InkStageClient(const InkStageClient&) = delete;
    InkStageClient& operator=(const InkStageClient&) = delete;

    void set_credentials(std::shared_ptr<TlsCredentials> cred) { cred_ = std::move(cred); }

    bool connect(const std::string& host_port, const InkStageHello& mine, InkStageHello& peer,
                 std::string& err, int timeout_s = 0, const std::atomic<bool>* stop = nullptr);
    bool connected() const { return fd_ >= 0 && !broken_; }
    void close();
    void abort();

    // Synchronous step (decode M=1, batched decode mode=1, or single-chunk seq):
    // rows_in: [in_vecs * M * hidden] floats; rows_out: [(out_vecs + n_taps) * M * hidden] floats.
    // For mode==0: slots_arr and pos_arr may be nullptr (p0 is passed directly).
    // For mode==1: slots_arr[M] and pos_arr[M] are required.
    bool step(int M, int mode, int slot0, int p0, bool want_taps,
              const int32_t* slots_arr, const int32_t* pos_arr,
              const float* rows_in, int in_vecs,
              float* rows_out, int expected_out_vecs,
              std::string& err);

    // Split send/recv of Step for 2-way micro-batched decode pipelining (same wire format, zero protocol change).
    bool step_send(int M, int mode, int slot0, int p0, bool want_taps,
                   const int32_t* slots_arr, const int32_t* pos_arr,
                   const float* rows_in, int in_vecs, std::string& err);
    bool step_recv(int M, int mode, float* rows_out, int expected_out_vecs, std::string& err);

    // Pipelined prefill chunk (mode==0): prefill_send acquires send_mu_, prefill_recv acquires recv_mu_ concurrently.
    bool prefill_send(int M, int slot0, int p0, int max_pos_hint, bool want_taps,
                      const float* rows_in, int in_vecs, std::string& err);
    bool prefill_recv(int M, float* rows_out, int expected_out_vecs, std::string& err);

    bool reset_slot(int slot, std::string& err);
    bool save_ckpt(int slot, int seq_len, bool shared, bool& ok, std::string& err);
    bool restore_ckpt(int slot, int seq_len, bool shared, bool& ok, std::string& err);
    bool ensure_kv_cap(int need_tokens, bool& ok_out, int& cap_out, std::string& err);
    bool ping(std::string& err);

    const InkStageStats& stats() const { return stats_; }
    StageRows rows() const { return rows_; }
    int hidden() const { return hidden_; }
    std::string peer_name() const { return peer_; }
    std::string tls_peer() const { return tls_ != nullptr ? tls_->peer() : std::string(); }

private:
    void break_();
    std::intptr_t fd_ = -1;
    std::atomic<bool> broken_{false};
    std::string peer_;
    int hidden_ = 2304;
    StageRows rows_ = StageRows::F32;
    std::shared_ptr<TlsCredentials> cred_;
    std::unique_ptr<TlsSession> tls_;
    std::vector<char> tls_tx_, tls_rx_;
    std::mutex send_mu_, recv_mu_, q_mu_;
    struct SentChunk {
        std::chrono::steady_clock::time_point at;
        int M = 0;
        double encode_ms = 0.0;
    };
    struct SentStep {
        std::chrono::steady_clock::time_point at;
        int M = 0;
        int mode = 0;
    };
    std::deque<SentChunk> sent_pf_;
    std::deque<SentStep> sent_step_;
    std::vector<unsigned char> tx_enc_, rx_dec_;
    InkStageStats stats_;
};

// ---- Worker-side server ----

struct InkStageBuffers {
    float* step_in = nullptr;     // capacity >= max_in_vecs * max_batch * hidden
    float* step_out = nullptr;    // capacity >= max_out_vecs * max_batch * hidden
    size_t step_in_floats = 0;
    size_t step_out_floats = 0;

    float* pf_in[2] = {};         // ping-pong prefill receive buffers (recv thread -> serve thread)
    float* pf_out[2] = {};        // ping-pong prefill reply buffers (serve thread -> reply thread)
    size_t pf_in_floats = 0;
    size_t pf_out_floats = 0;

    int hidden = 2304;
    int max_batch = 512;
};

struct InkStageHandlers {
    std::function<bool(const InkStageHello& main_h, InkStageHello& mine, std::string& err)> hello;
    // Execute worker layers for a synchronous Step. Input in buf.step_in, output written to buf.step_out.
    // Returns out_vecs_total (out_vecs + n_taps) in `out_vecs_out`.
    std::function<bool(int M, int mode, int slot0, int p0, bool want_taps,
                       const int32_t* slots_arr, const int32_t* pos_arr,
                       const float* rows_in, int in_vecs,
                       float* rows_out, int& out_vecs_out, int& n_taps_out,
                       std::string& err)> step;
    // Execute worker layers for a pipelined Prefill chunk (mode==0). Input in rows_in (pf_in[i]), output in rows_out (pf_out[j]).
    std::function<bool(int M, int slot0, int p0, int max_pos_hint, bool want_taps,
                       const float* rows_in, int in_vecs,
                       float* rows_out, int& out_vecs_out, int& n_taps_out,
                       std::string& err)> prefill;
    std::function<bool(int slot, std::string& err)> reset_slot;
    std::function<bool(int slot, int seq_len, bool shared, bool& ok, std::string& err)> save_ckpt;
    std::function<bool(int slot, int seq_len, bool shared, bool& ok, std::string& err)> restore_ckpt;
    std::function<bool(int need_tokens, bool& ok_out, int& cap_out, std::string& err)> ensure_kv_cap;
    std::function<void()> disconnected;
};

// Listen on bind_addr:port and serve Inkling Main connections one at a time over TLS 1.3.
// If bound_port_out != nullptr and port == 0, stores the OS-assigned ephemeral port before accepting.
int serve_ink_stage(const std::string& bind_addr, int port,
                    std::shared_ptr<TlsCredentials> cred,
                    const InkStageHandlers& h, const InkStageBuffers& buf,
                    InkStageStats& stats, const std::atomic<bool>* stop,
                    std::atomic<int>* bound_port_out = nullptr);

}  // namespace strata::net
