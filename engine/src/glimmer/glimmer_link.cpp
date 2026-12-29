// engine/src/glimmer/glimmer_link.cpp - Opt-in Linux CUDA mTLS 1.3 layer-split transport for Muse-Glimmer 1.5
#include "glimmer_link.hpp"
#include "glimmer_engine.hpp"
#include "glimmer_gguf.hpp"

#include <cuda_runtime.h>
#include <openssl/evp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace strata::glimmer {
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

// Fast tamper-evident GGUF fingerprint: hashes architecture, tensor directory (names, dims, qtypes,
// payload sizes), and head/mid/tail 4 KiB slices of every tensor so any single modified weight tensor
// (e.g., CHiPS V2 vs base Unsloth or differing quantization) produces a distinct hash in <100 ms.
bool fingerprint_gguf(const std::string& gguf_path, const GlimmerConfig& cfg, uint64_t& out_hash,
                      std::string& err) {
    try {
        GgufReader gm = GgufReader::open(gguf_path, /*use_mmap=*/false);
        std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
        if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) {
            err = "glimmer link: OpenSSL SHA-256 init failed";
            return false;
        }
        auto add = [&](const void* p, size_t n) -> bool {
            return n == 0 || EVP_DigestUpdate(ctx.get(), p, n) == 1;
        };
        const char tag[] = "glimmer-link-v1";
        if (!add(tag, sizeof(tag) - 1) ||
            !add(&cfg.n_layers, sizeof(cfg.n_layers)) ||
            !add(&cfg.n_embd, sizeof(cfg.n_embd)) ||
            !add(&cfg.n_ff, sizeof(cfg.n_ff)) ||
            !add(&cfg.n_head, sizeof(cfg.n_head)) ||
            !add(&cfg.n_kv, sizeof(cfg.n_kv)) ||
            !add(&cfg.head_dim, sizeof(cfg.head_dim)) ||
            !add(&cfg.vocab_size, sizeof(cfg.vocab_size))) {
            err = "glimmer link: SHA-256 update failed";
            return false;
        }

        constexpr size_t kSlice = 4096;
        std::vector<uint8_t> buf(kSlice);
        const size_t n_shards = gm.shard_count();
        if (!add(&n_shards, sizeof(n_shards))) {
            err = "glimmer link: SHA-256 update failed";
            return false;
        }
        for (size_t s = 0; s < n_shards; ++s) {
            const auto& tensors = gm.shard(s).tensors();
            const uint64_t tcount = tensors.size();
            if (!add(&tcount, sizeof(tcount))) {
                err = "glimmer link: SHA-256 update failed";
                return false;
            }
            for (const auto& t : tensors) {
                const uint64_t nlen = t.name.size();
                const uint64_t ndims = t.dims.size();
                const uint64_t pbytes = tensor_payload_bytes(t.qtype, t.dims);
                if (!add(&nlen, sizeof(nlen)) || !add(t.name.data(), t.name.size()) ||
                    !add(&t.qtype, sizeof(t.qtype)) || !add(&ndims, sizeof(ndims)) ||
                    (ndims > 0 && !add(t.dims.data(), t.dims.size() * sizeof(uint64_t))) ||
                    !add(&pbytes, sizeof(pbytes))) {
                    err = "glimmer link: SHA-256 tensor header update failed";
                    return false;
                }
                if (pbytes == 0) continue;
                uint64_t offsets[3] = {
                    0,
                    (pbytes > kSlice) ? ((pbytes - kSlice) / 2) : 0,
                    (pbytes > kSlice) ? (pbytes - kSlice) : 0
                };
                int n_off = (pbytes <= kSlice) ? 1 : (pbytes <= 2 * kSlice ? 2 : 3);
                if (n_off == 2) offsets[1] = pbytes - kSlice;
                for (int k = 0; k < n_off; ++k) {
                    const size_t len = static_cast<size_t>(std::min<uint64_t>(kSlice, pbytes - offsets[k]));
                    gm.read_tensor_slice(s, t, offsets[k], buf.data(), len);
                    if (!add(buf.data(), len)) {
                        err = "glimmer link: SHA-256 tensor payload update failed";
                        return false;
                    }
                }
            }
        }
        unsigned char digest[EVP_MAX_MD_SIZE];
        unsigned int dlen = 0;
        if (EVP_DigestFinal_ex(ctx.get(), digest, &dlen) != 1 || dlen < sizeof(out_hash)) {
            err = "glimmer link: SHA-256 finalize failed";
            return false;
        }
        std::memcpy(&out_hash, digest, sizeof(out_hash));
        return true;
    } catch (const std::exception& e) {
        err = std::string("glimmer link: fingerprint failed: ") + e.what();
        return false;
    }
}

uint32_t main_row_format_mask(std::string& err) {
    uint32_t mask = 1u << static_cast<uint32_t>(net::StageRows::F32);
    const char* env = std::getenv("STRATA_REMOTE_ROWS");
    if (env && *env) {
        net::StageRows want = net::StageRows::F32;
        if (!net::stage_rows_parse(env, want)) {
            err = std::string("STRATA_REMOTE_ROWS: unknown row format '") + env + "' (expected fp32 or bf16)";
            return 0;
        }
        mask |= (1u << static_cast<uint32_t>(want));
    }
    return mask;
}

} // namespace

bool GlimmerLink::configure(GlimmerEngineOptions& opts, std::string& err) {
    if (worker() != (begin != 0) || main_stage() != (split != 0) ||
        (worker() && main_stage()) || port < 0 || port > 65535 ||
        begin < 0 || begin >= 52 || split < 0 || split >= 52) {
        err = "use --stage-worker PORT --stage-begin K OR --remote-stage HOST:PORT --layer-split K (1..51)";
        return false;
    }
    if (!staged()) return true;

    if (opts.gpus != 1 || opts.parallel_slots > 1 || opts.split_layer > 0) {
        err = "Glimmer Link requires --gpus 1, --parallel 1, and no local --split-layer";
        return false;
    }
    if (!opts.draft_gguf.empty()) {
        err = "Glimmer Link does not yet support --draft (DFlash-2 cross-node taps); omit --draft (standalone --suffix works)";
        return false;
    }
    if (worker() && !opts.mmproj_path.empty()) {
        err = "Glimmer Link worker does not use --mmproj (pass --mmproj on main only)";
        return false;
    }
    if (opts.max_context < 64 || opts.max_context > 1048576) {
        err = "Glimmer Link requires --ctx in 64..1048576";
        return false;
    }

    credentials = net::TlsCredentials::load(net::stage_tls_dir(), err);
    if (!credentials) return false;
    return true;
}

bool GlimmerLink::open(const std::string& gguf_path, const GlimmerConfig& cfg,
                       KvMode global_kv, KvMode swa_kv, int max_ctx, int max_chunk, int max_t,
                       std::string& err) {
    if (!staged()) return true;
    const int cut = worker() ? begin : split;
    if (cut < 1 || cut >= cfg.n_layers) {
        err = "Glimmer Link cut " + std::to_string(cut) + " out of range 1.." +
              std::to_string(cfg.n_layers - 1);
        return false;
    }
    hello = net::StageHello{};
    hello.n_embd = cfg.n_embd;
    hello.hc = 1;
    hello.n_layers = cfg.n_layers;
    hello.n_expert = 0;
    hello.layer_begin = cut;
    hello.max_t = max_t;
    hello.kv_type = (static_cast<int>(global_kv) << 4) | (static_cast<int>(swa_kv) & 0xF);
    hello.max_context = max_ctx;
    hello.chunk = max_chunk;
    hello.handoff_floats = cfg.n_embd;
    if (worker()) {
        hello.row_formats = net::kStageRowsAll;
    } else {
        const uint32_t mask = main_row_format_mask(err);
        if (mask == 0) return false;
        hello.row_formats = mask;
    }
    std::snprintf(hello.build, sizeof(hello.build), "glimmer-link-%s",
#ifdef GLIMMER_VERSION
                  GLIMMER_VERSION
#else
                  "0.1.96"
#endif
    );

    uint64_t hash = 0;
    if (!fingerprint_gguf(gguf_path, cfg, hash, err)) return false;
    hello.pack_hash = hash;
    return true;
}

bool GlimmerLink::connect(int& out_peer_chunk, std::string& err) {
    client.set_credentials(credentials);
    net::StageHello peer{};
    if (!client.connect(remote, hello, peer, err)) return false;
    if (peer.max_context != hello.max_context) {
        err = "Glimmer Link max_context mismatch (main " + std::to_string(hello.max_context) +
              " vs worker " + std::to_string(peer.max_context) + ")";
        client.close();
        return false;
    }
    if (hello.max_t > peer.max_t) {
        err = "Glimmer Link verify width mismatch (main " + std::to_string(hello.max_t) +
              " vs worker " + std::to_string(peer.max_t) + ")";
        client.close();
        return false;
    }
    out_peer_chunk = static_cast<int>(peer.chunk);
    const int eff_chunk = std::min<int>(static_cast<int>(hello.chunk), out_peer_chunk);
    const size_t n = static_cast<size_t>(std::max<int>(eff_chunk, hello.max_t)) *
                     static_cast<size_t>(hello.handoff_floats);
    pinned_rows = alloc_pinned_floats(n);
    if (!pinned_rows) rows.resize(n);
    rows_cap_floats = n;
    std::fprintf(stderr,
                 "[glimmer] remote stage %s: layers %d..%d there (ctx=%lld, chunk=%d, rows=%s, %s)\n",
                 remote.c_str(), hello.layer_begin, hello.n_layers - 1,
                 static_cast<long long>(hello.max_context), eff_chunk,
                 net::stage_rows_name(client.rows()), client.tls_peer().c_str());
    return true;
}

bool GlimmerLink::reset(std::string& err) {
    return client.reset({}, err);
}

bool GlimmerLink::exchange(const int32_t* ids, int count, int pos0, int skip, std::string& err) {
    if (count < 1) return true;
    const size_t width = static_cast<size_t>(hello.handoff_floats);
    if (static_cast<size_t>(count) * width > rows_cap_floats) {
        err = "Glimmer Link buffer overflow (count=" + std::to_string(count) + ")";
        return false;
    }
    float* buf = rows_ptr();
    if (skip == 0 && count <= hello.max_t) {
        std::vector<int32_t> tok32(static_cast<size_t>(count), 0);
        if (ids != nullptr) std::memcpy(tok32.data(), ids, static_cast<size_t>(count) * sizeof(int32_t));
        const size_t n = static_cast<size_t>(count) * width;
        return client.run(count, tok32.data(), pos0, buf, n, buf, n, err);
    }
    std::vector<int64_t> tok64(static_cast<size_t>(count), 0);
    if (ids != nullptr) {
        for (int i = 0; i < count; ++i) tok64[static_cast<size_t>(i)] = static_cast<int64_t>(ids[i]);
    }
    return client.prefill_send(tok64.data(), count, pos0, 0, buf, width, skip, err) &&
           client.prefill_recv(buf, width, count, skip, err);
}

int GlimmerLink::serve(GlimmerEngine& engine, const std::atomic<bool>* stop) {
    net::StageBuffers buf;
    buf.handoff_floats = hello.handoff_floats;
    buf.pf_row_floats = hello.handoff_floats;
    buf.pf_floats = static_cast<size_t>(hello.chunk) * static_cast<size_t>(hello.handoff_floats);
    buf.run_floats = static_cast<size_t>(hello.max_t) * static_cast<size_t>(hello.handoff_floats);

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
    h.hello = [&](const net::StageHello& main_h, net::StageHello& mine, std::string& err) {
        if (main_h.max_context != hello.max_context) {
            err = "Glimmer Link worker max_context mismatch (main " +
                  std::to_string(main_h.max_context) + " vs worker " +
                  std::to_string(hello.max_context) + ")";
            return false;
        }
        if (main_h.max_t > hello.max_t) {
            err = "Glimmer Link worker max_t too small";
            return false;
        }
        mine = hello;
        return true;
    };

    bool ready = false;
    h.disconnected = [&] {
        ready = false;
        engine.reset_worker_state();
    };
    h.reset = [&](const std::vector<int64_t>&, std::string&) {
        engine.reset_worker_state();
        ready = true;
        return true;
    };
    h.run = [&](int T, const int32_t*, int64_t pos0, std::string& err) {
        if (!ready || T < 1 || T > hello.max_t || pos0 < 0 || pos0 + T > hello.max_context) {
            err = "Glimmer Link worker run out of bounds or not reset";
            return false;
        }
        if (!engine.forward_worker_stage(buf.run_in, buf.run_out, T, static_cast<int>(pos0), 0, err)) {
            ready = false;
            return false;
        }
        return true;
    };
    h.commit = [&](int n_keep, std::string& err) {
        if (!ready || n_keep < 1) {
            err = "Glimmer Link worker invalid commit";
            return false;
        }
        return true;
    };
    h.prefill = [&](const int64_t*, int64_t n, int64_t pos0, int64_t, int64_t skip,
                    const float* src, float* dst, std::string& err) {
        if (!ready || n < 1 || n > hello.chunk || pos0 < 0 || pos0 + n > hello.max_context ||
            skip < 0 || skip > n) {
            err = "Glimmer Link worker prefill out of bounds or not reset";
            return false;
        }
        if (!engine.forward_worker_stage(src, dst, static_cast<int>(n),
                                         static_cast<int>(pos0), static_cast<int>(skip), err)) {
            ready = false;
            return false;
        }
        return true;
    };

    net::StageStats stats;
    std::fprintf(stderr, "[glimmer] stage worker listening on %s:%d (layers %d..%d, ctx=%lld, chunk=%lld)\n",
                 bind.empty() ? "0.0.0.0" : bind.c_str(), port,
                 hello.layer_begin, hello.n_layers - 1,
                 static_cast<long long>(hello.max_context),
                 static_cast<long long>(hello.chunk));
    std::fflush(stderr);
    return net::serve_stage(bind, port, credentials, h, buf, stats, stop);
}

} // namespace strata::glimmer
