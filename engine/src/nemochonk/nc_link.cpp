#include "nc_link.hpp"
#include "nc_engine.hpp"

#include <cuda_runtime.h>
#include <openssl/evp.h>
#include <sys/mman.h>
#include <fstream>
#include <cstring>
#include <cmath>

namespace strata::nemochonk {
namespace {

std::shared_ptr<float> alloc_pinned_floats(size_t n) {
    if (n == 0) return {};
    void* p = nullptr;
    if (cudaMallocHost(&p, n * sizeof(float)) == cudaSuccess && p != nullptr) {
        return std::shared_ptr<float>(static_cast<float*>(p), [](float* ptr) { cudaFreeHost(ptr); });
    }
    cudaGetLastError();
    return {};
}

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
        opts.elastic || !opts.mmproj_path.empty() ||
        opts.max_ctx < 1 || opts.max_ctx > 1048576 || opts.max_chunk > 4096 ||
        (worker() && !opts.dump_taps_dir.empty())) {
        err = "Nano Link requires one GPU per process, text, no elastic, ctx 1..1048576, chunk <=4096";
        return false;
    }
    if (worker() && (opts.load_mtp || opts.lookup_min_match)) {
        err = "Nano Link worker does not run speculation (pass --mtp/--lookup on main only)";
        return false;
    }
    if (low_vram && (opts.load_mtp || opts.lookup_min_match)) {
        err = "Nano Link --link-low-vram does not support speculation";
        return false;
    }
    // Rejected drafts must not change which experts run on the GPU.
    // Workers cannot tell at load time whether their main will speculate.
    opts.promote_thresh = 0;
    if (low_vram) {
        if (!opts.max_chunk) opts.max_chunk = 64;
        opts.vram_experts_cap_gib = 0;
        opts.expert_profile = "off";
        opts.cuda_graph = 0;
    } else {
        if (!opts.max_chunk) opts.max_chunk = 512;
    }
    hello.max_context = opts.max_ctx;
    hello.chunk = opts.max_chunk;
    hello.kv_type = static_cast<int>(opts.kv_type);
    hello.max_t = (spec_capable() && (worker() || opts.load_mtp || opts.lookup_min_match > 0)) ? 6 : 1;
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
    std::fprintf(stderr, "[nc] Nano Link: mapped CPU experts, NCV1=%s, low-vram=%d, spec-max-t=%d\n",
                 cvec.empty() ? "off" : cvec.c_str(), int(low_vram), int(hello.max_t));
    if (!staged()) return true;
    hello.n_embd = cfg.dim;
    hello.hc = cfg.num_residuals;
    hello.n_layers = cfg.num_blocks();
    hello.n_expert = cfg.num_experts;
    hello.layer_begin = worker() ? begin : split;
    hello.handoff_floats = hello.n_embd * hello.hc;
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
    if (peer.chunk != hello.chunk || peer.max_context != hello.max_context || hello.max_t > peer.max_t) {
        err = "Nano Link context, chunk, or speculation mismatch";
        return false;
    }
    const size_t n = size_t(std::max<int64_t>(hello.chunk, hello.max_t)) * size_t(hello.handoff_floats);
    pinned_rows = alloc_pinned_floats(n);
    if (!pinned_rows) rows.resize(n);
    return true;
}

bool NanoLink::exchange(const int* ids, int count, int pos, std::string& err) {
    if (!pos && !client.reset({}, err)) return false;
    const size_t width = hello.handoff_floats;
    std::vector<int64_t> tokens(ids, ids + count);
    float* buf = rows_ptr();
    return client.prefill_send(tokens.data(), count, pos, 0, buf, width, 0, err) &&
           client.prefill_recv(buf, width, count, 0, err);
}

bool NanoLink::verify(const int* ids, int count, int pos, std::string& err) {
    if (count < 1 || count > hello.max_t) {
        err = "Nano Link verify window exceeds max_t";
        return false;
    }
    const size_t width = hello.handoff_floats;
    int32_t tok32[8] = {};
    for (int i = 0; i < count; ++i) tok32[i] = int32_t(ids[i]);
    float* buf = rows_ptr();
    return client.run(count, tok32, pos, buf, size_t(count) * width, buf, size_t(count) * width, err);
}

bool NanoLink::commit(int n_keep, std::string& err) {
    return client.commit(n_keep, err);
}

int NanoLink::serve(NcEngine& engine, const std::atomic<bool>* stop) {
    net::StageBuffers buf;
    buf.handoff_floats = buf.pf_row_floats = hello.handoff_floats;
    buf.pf_floats = size_t(hello.chunk) * size_t(hello.handoff_floats);
    buf.run_floats = size_t(hello.max_t) * size_t(hello.handoff_floats);
    std::shared_ptr<float> p_in[2], p_out[2], p_run_in, p_run_out;
    std::vector<float> v_in[2], v_out[2], v_run_in, v_run_out;
    for (int i = 0; i < 2; ++i) {
        p_in[i] = alloc_pinned_floats(buf.pf_floats);
        p_out[i] = alloc_pinned_floats(buf.pf_floats);
        if (p_in[i]) buf.pf_in[i] = p_in[i].get();
        else { v_in[i].resize(buf.pf_floats); buf.pf_in[i] = v_in[i].data(); }
        if (p_out[i]) buf.pf_out[i] = p_out[i].get();
        else { v_out[i].resize(buf.pf_floats); buf.pf_out[i] = v_out[i].data(); }
    }
    p_run_in = alloc_pinned_floats(buf.run_floats);
    p_run_out = alloc_pinned_floats(buf.run_floats);
    if (p_run_in) buf.run_in = p_run_in.get();
    else { v_run_in.resize(buf.run_floats); buf.run_in = v_run_in.data(); }
    if (p_run_out) buf.run_out = p_run_out.get();
    else { v_run_out.resize(buf.run_floats); buf.run_out = v_run_out.data(); }

    net::StageHandlers h;
    h.hello = [&](const net::StageHello& main, net::StageHello& mine, std::string& err) {
        if (main.row_formats != 1 || main.chunk != hello.chunk || main.max_context != hello.max_context ||
            main.max_t > hello.max_t) {
            err = "Nano Link requires fp32, matching --ctx/--chunk, and compatible speculation";
            return false;
        }
        mine = hello;
        return true;
    };
    bool ready = false;
    bool in_verify = false;
    int verify_saved_pos = 0;
    int verify_T = 0;
    h.disconnected = [&] { ready = false; in_verify = false; };
    h.reset = [&](const auto&, std::string&) { engine.reset_state(); ready = true; in_verify = false; return true; };
    h.run = [&](int T, const int32_t* ids, int64_t pos, std::string& err) {
        if (!ready || in_verify || T < 1 || T > hello.max_t || pos != engine.cur_pos() ||
            T > engine.max_ctx() - pos) {
            err = "Nano Link verify window out of sequence or bounds";
            return false;
        }
        std::vector<int> tokens((size_t)T);
        for (int i = 0; i < T; ++i) {
            if (ids[i] < 0 || ids[i] >= engine.config().vocab_size) { err = "invalid token"; return false; }
            tokens[(size_t)i] = int(ids[i]);
        }
        verify_saved_pos = engine.cur_pos();
        verify_T = T;
        input = buf.run_in;
        output = buf.run_out;
        const bool ok = engine.forward_tokens_verify_worker(tokens.data(), T, err);
        input = nullptr;
        output = nullptr;
        if (!ok) { ready = false; return false; }
        in_verify = true;
        return true;
    };
    h.commit = [&](int n_keep, std::string& err) {
        if (!ready || !in_verify || n_keep < 1 || n_keep > verify_T) {
            ready = false;
            in_verify = false;
            err = "Nano Link commit out of bounds";
            return false;
        }
        in_verify = false;
        if (n_keep < verify_T) {
            if (!engine.rollback_gdp_state(n_keep - 1, verify_saved_pos + n_keep, err)) {
                ready = false;
                return false;
            }
        }
        return true;
    };
    h.prefill = [&](const int64_t* ids, int64_t n, int64_t pos, int64_t, int64_t skip,
                    const float* src, float* dst, std::string& err) {
        if (!ready || in_verify || skip || pos != engine.cur_pos() || n > engine.max_ctx() - pos) {
            err = "Nano Link needs reset or contiguous rows within context";
            return false;
        }
        std::vector<int> tokens;
        tokens.reserve((size_t)n);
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
    return net::serve_stage(bind, port, credentials, h, buf, stats, stop);
}

} // namespace strata::nemochonk
