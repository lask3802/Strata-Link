#include "nc_link.hpp"
#include "nc_engine.hpp"

#include <openssl/evp.h>
#include <sys/mman.h>
#include <fstream>
#include <cstring>
#include <cmath>

namespace strata::nemochonk {
namespace {

bool read_projection(const std::string& spec, std::vector<std::vector<float>>& blocks) {
    const auto colon = spec.rfind(':');
    float scale = 0.7f;
    if (colon != std::string::npos) {
        char* end = nullptr;
        const char* start = spec.c_str() + colon + 1;
        scale = std::strtof(start, &end);
        if (end == start || *end || !std::isfinite(scale) || scale < 0) return false;
    }
    std::ifstream f(spec.substr(0, colon), std::ios::binary);
    uint32_t header[4];
    if (!f.read(reinterpret_cast<char*>(header), sizeof header) ||
        std::memcmp(header, "NCV1", 4) || header[1] != 40 || header[2] != 3072 || header[3] != 3)
        return false;
    for (auto& b : blocks) {
        uint32_t rank;
        if (!f.read(reinterpret_cast<char*>(&rank), sizeof rank)) return false;
        if (rank == 0) continue;
        if (rank != 3) return false;
        b.resize(3 + 3 * 3072);
        if (!f.read(reinterpret_cast<char*>(b.data()), b.size() * sizeof(float))) return false;
        for (int k = 0; k < 3; ++k) b[k] *= scale;
        for (float v : b) if (!std::isfinite(v)) return false;
    }
    return f.peek() == EOF && !f.bad();
}

// Hash actual bytes, including the effective projection and its block locations.
// A copied manifest alone must never make two different checkpoints agree.
bool fingerprint(const SafetensorsDir& st, const std::vector<std::vector<float>>& blocks,
                 uint64_t& result) {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!ctx || !EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr)) return false;
    auto add = [&](const void* p, size_t n) { return EVP_DigestUpdate(ctx.get(), p, n) == 1; };
    if (!add("nano-link-v1", 12)) return false;
    for (const auto& block : blocks) {
        const uint64_t n = block.size();
        if (!add(&n, sizeof n) || (n && !add(block.data(), n * sizeof(float)))) return false;
    }
    auto paths = st.shard_paths;
    paths.push_back(st.dir + "/params.json");
    paths.push_back(st.dir + "/tekken.json");
    std::vector<char> buf(4 << 20);
    for (const auto& path : paths) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint64_t bytes = 0;
        while (f.read(buf.data(), buf.size()) || f.gcount()) {
            if (!add(buf.data(), f.gcount())) return false;
            bytes += f.gcount();
        }
        if (!f.eof() || f.bad() || !bytes || !add(&bytes, sizeof bytes)) return false;
    }
    unsigned char digest[EVP_MAX_MD_SIZE];
    if (!EVP_DigestFinal_ex(ctx.get(), digest, nullptr)) return false;
    std::memcpy(&result, digest, sizeof result);
    return true;
}

} // namespace

bool NanoLink::configure(NcEngineOpts& opts, std::string& err) {
    if (worker() != (begin != 0) || (!remote.empty()) != (split != 0) ||
        (worker() && !remote.empty()) || port < 0 || port > 65535 ||
        begin < 0 || begin >= 40 || split < 0 || split >= 40) {
        err = "use --stage-worker PORT --stage-begin K OR --remote-stage HOST:PORT --layer-split K (1..39)";
        return false;
    }
    if (opts.gpu_ids.size() != 1 || opts.peer_device >= 0 || opts.split_block >= 0 ||
        opts.load_mtp || opts.lookup_min_match || opts.elastic || !opts.mmproj_path.empty() ||
        opts.max_ctx < 1 || opts.max_ctx > 1048576 || opts.max_chunk > 4096 ||
        (worker() && !opts.dump_taps_dir.empty())) {
        err = "Nano Link requires one GPU per process, text, no speculation/elastic, ctx 1..1048576, chunk <=4096";
        return false;
    }
    if (!opts.max_chunk) opts.max_chunk = 64;
    opts.vram_experts_cap_gib = 0;
    opts.promote_thresh = 0;
    opts.expert_profile = "off";
    opts.cuda_graph = 0;
    hello.max_context = opts.max_ctx;
    hello.chunk = opts.max_chunk;
    hello.kv_type = static_cast<int>(opts.kv_type);
    if (staged()) {
        credentials = net::TlsCredentials::load(net::stage_tls_dir(), err);
        if (!credentials) return false;
    }
    return true;
}

bool NanoLink::open(const SafetensorsDir& st, const NcConfig& cfg, std::string& err) {
    if (cfg.is_gguf || cfg.num_blocks() != 40 || cfg.dim != 3072 || cfg.num_residuals != 3 ||
        cfg.num_experts != 512 || cfg.num_experts_per_tok != 10 || cfg.vocab_size != 262144 ||
        cfg.num_gdp_layers != 32 || cfg.num_dsa_layers != 8 || cfg.num_moe_layers != 28 ||
        cfg.expert_hidden_dim != 4096 || cfg.expert_latent_dim != 768) {
        err = "Nano Link needs Mistral 5 Nano 95B-A7B native MXFP4 safetensors";
        return false;
    }
    projection.assign(cfg.num_blocks(), {});
    if (!cvec.empty() && !read_projection(cvec, projection)) {
        err = "invalid NCV1 file or scale (expected 40 blocks, dim 3072, rank 3)";
        return false;
    }
    maps.clear();
    for (size_t i = 0; i < st.shard_fds.size(); ++i) {
        const size_t n = st.shard_sizes[i];
        auto* p = static_cast<uint8_t*>(mmap(nullptr, n, PROT_READ, MAP_PRIVATE, st.shard_fds[i], 0));
        if (p == MAP_FAILED) { err = "cannot map " + st.shard_paths[i]; return false; }
        maps.emplace_back(p, [n](uint8_t* addr) { munmap(addr, n); });
    }
    std::fprintf(stderr, "[nc] Nano Link: mapped CPU experts, NCV1=%s, low-vram=%d\n",
                 cvec.empty() ? "off" : cvec.c_str(), int(low_vram));
    if (!staged()) return true;
    hello.n_embd = cfg.dim;
    hello.hc = cfg.num_residuals;
    hello.n_layers = cfg.num_blocks();
    hello.n_expert = cfg.num_experts;
    hello.layer_begin = worker() ? begin : split;
    hello.handoff_floats = hello.n_embd * hello.hc;
    hello.max_t = 1;
    uint64_t hash;
    if (!fingerprint(st, projection, hash)) { err = "cannot fingerprint Nano pack"; return false; }
    hello.pack_hash = hash;
    return true;
}

const uint8_t* NanoLink::view(const SafetensorsDir& st, const std::string& name, size_t size,
                              std::string& err) const {
    const auto* t = st.find(name);
    if (!t || t->dtype != "U8" || t->nbytes != size || size_t(t->shard_idx) >= maps.size()) {
        err = "missing or invalid MXFP4 tensor: " + name;
        return nullptr;
    }
    // SafetensorsDir::open already bounds checked abs_offset and nbytes.
    return maps[t->shard_idx].get() + t->abs_offset;
}

bool NanoLink::connect(std::string& err) {
    client.set_credentials(credentials);
    net::StageHello peer;
    if (!client.connect(remote, hello, peer, err)) return false;
    if (peer.chunk != hello.chunk || peer.max_context != hello.max_context) {
        err = "Nano Link context or chunk mismatch";
        return false;
    }
    rows.resize(hello.chunk * hello.handoff_floats);
    return true;
}

bool NanoLink::exchange(const int* ids, int count, int pos, std::string& err) {
    // Both prompt and decode are committed immediately (no speculative windows).
    if (!pos && !client.reset({}, err)) return false;
    const size_t width = hello.handoff_floats;
    std::vector<int64_t> tokens(ids, ids + count);
    return client.prefill_send(tokens.data(), count, pos, 0, rows.data(), width, 0, err) &&
           client.prefill_recv(rows.data(), width, count, 0, err);
}

int NanoLink::serve(NcEngine& engine) {
    net::StageBuffers buf;
    buf.handoff_floats = buf.pf_row_floats = hello.handoff_floats;
    buf.pf_floats = hello.chunk * hello.handoff_floats;
    std::vector<float> in[2], out[2];
    for (int i = 0; i < 2; ++i) {
        in[i].resize(buf.pf_floats);
        out[i].resize(buf.pf_floats);
        buf.pf_in[i] = in[i].data();
        buf.pf_out[i] = out[i].data();
    }
    net::StageHandlers h;
    h.hello = [&](const net::StageHello& main, net::StageHello& mine, std::string& err) {
        if (main.row_formats != 1 || main.chunk != hello.chunk || main.max_context != hello.max_context) {
            err = "Nano Link requires fp32 and matching --ctx and --chunk";
            return false;
        }
        mine = hello;
        return true;
    };
    h.commit = [](int, std::string& e) { e = "no speculative windows"; return false; };
    bool ready = false;
    h.disconnected = [&] { ready = false; };
    h.reset = [&](const auto&, std::string&) { engine.reset_state(); ready = true; return true; };
    h.prefill = [&](const int64_t* ids, int64_t n, int64_t pos, int64_t, int64_t skip,
                    const float* src, float* dst, std::string& err) {
        if (!ready || skip || pos != engine.cur_pos() || n > engine.max_ctx() - pos) {
            err = "Nano Link needs reset or contiguous rows within context";
            return false;
        }
        std::vector<int> tokens;
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= engine.config().vocab_size) { err = "invalid token"; return false; }
            tokens.push_back(int(ids[i]));
        }
        input = src;
        output = dst;
        ready = engine.forward_tokens(tokens.data(), int(n), false, nullptr, nullptr, err);
        input = nullptr;
        output = nullptr;
        return ready;
    };
    net::StageStats stats;
    return net::serve_stage(bind, port, credentials, h, buf, stats, nullptr);
}

} // namespace strata::nemochonk
