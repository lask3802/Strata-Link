// engine/src/glimmer/glimmer_link.hpp - Opt-in Linux CUDA Strata-Link layer-split for Muse-Glimmer 1.5
#pragma once

#include "glimmer_model.hpp"
#include "strata/net/stage_link.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::glimmer {

class GlimmerEngine;
struct GlimmerEngineOptions;
enum class KvMode;

struct GlimmerLink {
    std::string remote;
    std::string bind = "127.0.0.1";
    int port = 0;
    int begin = 0;
    int split = 0;

    bool worker() const noexcept { return port != 0; }
    bool main_stage() const noexcept { return !remote.empty(); }
    bool staged() const noexcept { return worker() || main_stage(); }

    bool configure(GlimmerEngineOptions& opts, std::string& err);
    bool open(const std::string& gguf_path, const GlimmerConfig& cfg,
              KvMode global_kv, KvMode swa_kv, int max_ctx, int max_chunk, int max_t,
              std::string& err);
    bool connect(int& out_peer_chunk, std::string& err);
    bool reset(std::string& err);
    bool exchange(const int32_t* ids, int count, int pos0, int skip, std::string& err);
    int serve(GlimmerEngine& engine, const std::atomic<bool>* stop = nullptr);

    float* rows_ptr() noexcept { return pinned_rows ? pinned_rows.get() : rows.data(); }
    size_t rows_capacity_floats() const noexcept { return rows_cap_floats; }
    std::string wire_format_name() const { return net::stage_rows_name(client.rows()); }
    std::string tls_peer() const { return client.tls_peer(); }

private:
    net::StageHello hello;
    net::StageClient client;
    std::shared_ptr<net::TlsCredentials> credentials;
    std::shared_ptr<float> pinned_rows;
    std::vector<float> rows;
    size_t rows_cap_floats = 0;
};

} // namespace strata::glimmer
