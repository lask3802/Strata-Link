// Opt-in Linux CUDA text path for the original Nano safetensors pack.
#pragma once

#include "nc_safetensors.hpp"
#include "strata/net/stage_link.hpp"

namespace strata::nemochonk {

class NcEngine;
struct NcConfig;
struct NcEngineOpts;

struct NanoLink {
    std::string remote, bind = "127.0.0.1", cvec;
    int port = 0, begin = 0, split = 0;
    bool low_vram = false;
    bool worker() const { return port != 0; }
    bool staged() const { return worker() || !remote.empty(); }
    bool spec_capable() const { return !low_vram; }

    bool configure(NcEngineOpts& opts, std::string& err);
    bool open(const SafetensorsDir& st, const NcConfig& cfg, std::string& err);
    bool connect(std::string& err);
    int serve(NcEngine& engine, const std::atomic<bool>* stop = nullptr);
    bool exchange(const int* ids, int count, int pos, std::string& err);
    bool verify(const int* ids, int count, int pos, std::string& err);
    bool commit(int n_keep, std::string& err);

    // CPU experts use four independent, read-only mmap views (0 extra host RAM).
    const uint8_t* view(const SafetensorsDir& st, const std::string& name, size_t size,
                        std::string& err) const;
    std::vector<std::shared_ptr<uint8_t>> maps;
    // One record per active block: three strengths then three row-major directions.
    std::vector<std::vector<float>> projection;
    std::shared_ptr<float> pinned_rows;
    std::vector<float> rows;
    float* rows_ptr() { return pinned_rows ? pinned_rows.get() : rows.data(); }
    const float* input = nullptr;
    float* output = nullptr;

private:
    net::StageHello hello;
    net::StageClient client;
    std::shared_ptr<net::TlsCredentials> credentials;
};

} // namespace strata::nemochonk
