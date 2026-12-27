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

    bool configure(NcEngineOpts& opts, std::string& err);
    bool open(const SafetensorsDir& st, const NcConfig& cfg, std::string& err);
    bool connect(std::string& err);
    int serve(NcEngine& engine);
    bool exchange(const int* ids, int count, int pos, std::string& err);

    // CPU experts use four independent, read-only views. No contiguous arena or LRU.
    const uint8_t* view(const SafetensorsDir& st, const std::string& name, size_t size,
                        std::string& err) const;
    std::vector<std::shared_ptr<uint8_t>> maps;
    // One record per active block: three strengths then three row-major directions.
    std::vector<std::vector<float>> projection;
    std::vector<float> rows;
    const float* input = nullptr;
    float* output = nullptr;

private:
    net::StageHello hello;
    net::StageClient client;
    std::shared_ptr<net::TlsCredentials> credentials;
};

} // namespace strata::nemochonk
