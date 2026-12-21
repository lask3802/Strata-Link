// engine/src/nemotron3/nemotron3_remote.hpp - Lossless FP32 two-machine remote-stage transport for strata-nemotron3.
//
// Transmits exact IEEE-754 FP32 hidden states h[T * n_embd] across stage boundaries (zero quantization, 0-loss).
// Uses Strata's mutual TLS 1.3 (STRATA_STAGE_TLS via engine/src/net/stage_tls.cpp) when configured, or explicit
// --stage-plain-tcp for isolated loopback/LAN testing.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::nemotron3 {

struct RemoteStageHello {
    int32_t n_layers = 0;
    int32_t n_embd = 0;
    int32_t n_vocab = 0;
    int32_t layer_begin = 0;
    int32_t layer_end = 0;
    int64_t max_ctx = 0;
    uint64_t model_hash = 0;
};

struct RemoteStageStats {
    uint64_t steps = 0;
    uint64_t tokens = 0;
    double wire_ms = 0.0;
};

class RemoteStageClient {
public:
    RemoteStageClient();
    ~RemoteStageClient();
    RemoteStageClient(const RemoteStageClient&) = delete;
    RemoteStageClient& operator=(const RemoteStageClient&) = delete;

    bool connect(const std::string& host_port, const RemoteStageHello& local_hello,
                 bool allow_plain_tcp, std::string& err);
    void close();
    bool connected() const;

    /// Send exact FP32 h[count * n_embd] to worker and receive worker's output back into h in place.
    /// single_step=true mirrors forward_token() single-token execution order; false mirrors forward_batch().
    bool step(int64_t pos0, int64_t count, float* h_inout, std::string& err, bool single_step = false);
    bool reset(std::string& err);
    bool save_ckpt(uint64_t ckpt_id, std::string& err);
    bool restore_ckpt(uint64_t ckpt_id, std::string& err);

    const RemoteStageHello& peer_hello() const { return peer_; }
    const RemoteStageStats& stats() const { return stats_; }
    std::string peer_desc() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    RemoteStageHello local_{};
    RemoteStageHello peer_{};
    RemoteStageStats stats_{};
};

struct RemoteWorkerCallbacks {
    std::function<bool(int64_t pos0, int64_t count, float* h_inout, bool single_step, std::string& err)> on_step;
    std::function<void()> on_reset;
    std::function<bool(uint64_t ckpt_id)> on_save_ckpt;
    std::function<bool(uint64_t ckpt_id)> on_restore_ckpt;
};

/// Listen on bind_addr:port and serve remote-stage requests until interrupted or fatal error.
int run_remote_stage_worker(const std::string& bind_addr, int port,
                            const RemoteStageHello& local_hello,
                            bool allow_plain_tcp,
                            const RemoteWorkerCallbacks& cbs,
                            std::string& err);

}  // namespace strata::nemotron3
