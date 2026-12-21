// engine/src/nemotron3/nemotron3_main.cpp - CLI & serve runner for Nemotron Cascade 3 (nemotron_h_moe).
#include "nemotron3_engine.hpp"
#include "nemotron3_model.hpp"
#include "nemotron3_serve.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#ifndef NEMOTRON3_VERSION
#define NEMOTRON3_VERSION "0.1.88"
#endif

using namespace strata::nemotron3;

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<int32_t> parse_id_list(const std::string& s) {
    std::vector<int32_t> out;
    std::string tok;
    for (char ch : s + ",") {
        if ((ch >= '0' && ch <= '9') || ch == '-') {
            tok.push_back(ch);
        } else if (!tok.empty()) {
            out.push_back((int32_t) std::strtol(tok.c_str(), nullptr, 10));
            tok.clear();
        }
    }
    return out;
}

void print_usage() {
    std::fprintf(stderr,
        "strata-nemotron3 %s - Nemotron Cascade 3 (nemotron_h_moe) engine\n"
        "Usage:\n"
        "  strata-nemotron3 --info FILE.gguf [--kv]\n"
        "  strata-nemotron3 --model FILE.gguf (--ids 1,2,3 | --tokens FILE) [--gen N] [options]\n"
        "  strata-nemotron3 --model FILE.gguf --serve [options]\n"
        "  strata-nemotron3 --model FILE.gguf --bench [--pp N] [--tg N] [options]\n"
        "Options:\n"
        "  --ctx N           Max context length (default 16384)\n"
        "  --threads N       CPU threads (default auto)\n"
        "  --batch N         Prefill micro-batch size (default 16)\n"
        "  --kv fp16|fp32    Attention KV cache dtype (default fp16)\n"
        "  --cuda            Use CUDA backend (requires NEMOTRON3_CUDA=ON build)\n"
        "  --device N        CUDA device index (default 0)\n"
        "  --temp F          Sampling temperature (default 0 = greedy)\n"
        "  --top-p F         Top-p nucleus sampling (default 1.0)\n"
        "  --min-p F         Min-p sampling (default 0.0)\n"
        "  --top-k N         Top-k sampling (default 0)\n"
        "  --seed N          PRNG seed (default 42)\n"
        "  --stop ID         Additional stop token ID (repeatable)\n"
        "  --dump-logits F   Write final FP32 logits after prefill to binary file F\n"
        "  --version         Print version\n",
        NEMOTRON3_VERSION);
}

int cmd_info(const std::string& file, bool kv) {
    Nemotron3Model model;
    std::string err;
    if (!model.load(file, err)) {
        std::fprintf(stderr, "strata-nemotron3: %s\n", err.c_str());
        return 1;
    }
    if (kv) {
        std::printf("%s\n", model.info_kv().c_str());
        return 0;
    }
    const auto& c = model.config();
    std::printf("Nemotron Cascade 3 (%s)  %s\n", c.arch.c_str(), file.c_str());
    std::printf("  name:    %s\n", c.model_name.c_str());
    std::printf("  layers:  %lld (%lld Mamba-2, %lld MoE, %lld Attention, %lld DenseMLP)\n",
                (long long) c.n_layers, (long long) c.n_mamba, (long long) c.n_moe,
                (long long) c.n_attn, (long long) c.n_mlp);
    std::printf("  pattern: %s\n", c.pattern_string().c_str());
    std::printf("  dims:    hidden=%lld vocab=%lld max_ctx=%lld rms_eps=%.1e\n",
                (long long) c.n_embd, (long long) c.n_vocab, (long long) c.max_context, c.rms_eps);
    std::printf("  mamba2:  inner=%lld heads=%lld head_dim=%lld state=%lld groups=%lld conv_k=%lld\n",
                (long long) c.ssm_inner_size, (long long) c.ssm_num_heads, (long long) c.ssm_head_dim,
                (long long) c.ssm_state_size, (long long) c.ssm_group_count, (long long) c.ssm_conv_kernel);
    std::printf("  moe:     experts=%lld used=%lld shared=%lld eff=%lld sff=%lld scale=%.2f norm=%d\n",
                (long long) c.n_expert, (long long) c.n_expert_used, (long long) c.n_expert_shared,
                (long long) c.expert_ff, (long long) c.shared_ff, c.expert_weights_scale,
                c.expert_weights_norm ? 1 : 0);
    std::printf("  attn:    heads=%lld kv_heads=%lld head_dim=%lld rope=%d\n",
                (long long) c.n_head, (long long) c.n_head_kv, (long long) c.head_dim, c.use_rope ? 1 : 0);
    std::printf("  tokens:  bos=%d eos=%d pad=%d add_bos=%d\n",
                (int) c.bos_token_id, (int) c.eos_token_id, (int) c.pad_token_id, c.add_bos_token ? 1 : 0);
    std::printf("  weights: %.2f GiB (%llu bytes)\n",
                (double) model.total_weight_bytes() / 1073741824.0,
                (unsigned long long) model.total_weight_bytes());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string info_file, model_file, ids_csv, tokens_file, dump_logits;
    bool info_kv = false, serve = false, bench = false;
    int gen = 0, pp_bench = 32, tg_bench = 32;
    EngineOptions eopt;
    SampleParams sp;
    std::vector<int32_t> stop_ids;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_arg = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-nemotron3: %s requires an argument\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--version") {
            std::printf("%s\n", NEMOTRON3_VERSION);
            return 0;
        } else if (a == "--help" || a == "-h") {
            print_usage();
            return 0;
        } else if (a == "--info") {
            info_file = next_arg("--info");
        } else if (a == "--kv" && !info_file.empty() && (i + 1 >= argc || argv[i + 1][0] == '-')) {
            info_kv = true;
        } else if (a == "--kv") {
            std::string v = next_arg("--kv");
            if (v == "fp32" || v == "f32") eopt.kv_dtype = KvDtype::FP32;
            else if (v == "fp16" || v == "f16") eopt.kv_dtype = KvDtype::FP16;
            else {
                std::fprintf(stderr, "strata-nemotron3: invalid --kv '%s' (expected fp16 or fp32)\n", v.c_str());
                return 2;
            }
        } else if (a == "--model" || a == "-m") {
            model_file = next_arg("--model");
        } else if (a == "--ids") {
            ids_csv = next_arg("--ids");
        } else if (a == "--tokens") {
            tokens_file = next_arg("--tokens");
        } else if (a == "--gen" || a == "-n") {
            gen = std::atoi(next_arg("--gen"));
        } else if (a == "--ctx" || a == "-c") {
            eopt.max_context = std::atoll(next_arg("--ctx"));
        } else if (a == "--threads" || a == "-t") {
            eopt.threads = std::atoi(next_arg("--threads"));
        } else if (a == "--batch" || a == "-b") {
            eopt.prefill_batch = std::atoi(next_arg("--batch"));
        } else if (a == "--cuda") {
            eopt.use_cuda = true;
        } else if (a == "--device") {
            eopt.cuda_device = std::atoi(next_arg("--device"));
        } else if (a == "--temp") {
            sp.temperature = (float) std::atof(next_arg("--temp"));
        } else if (a == "--top-p") {
            sp.top_p = (float) std::atof(next_arg("--top-p"));
        } else if (a == "--min-p") {
            sp.min_p = (float) std::atof(next_arg("--min-p"));
        } else if (a == "--top-k") {
            sp.top_k = std::atoi(next_arg("--top-k"));
        } else if (a == "--seed") {
            sp.seed = (uint64_t) std::strtoull(next_arg("--seed"), nullptr, 10);
        } else if (a == "--stop") {
            stop_ids.push_back((int32_t) std::atoi(next_arg("--stop")));
        } else if (a == "--dump-logits") {
            dump_logits = next_arg("--dump-logits");
        } else if (a == "--serve") {
            serve = true;
        } else if (a == "--bench") {
            bench = true;
        } else if (a == "--pp") {
            pp_bench = std::atoi(next_arg("--pp"));
        } else if (a == "--tg") {
            tg_bench = std::atoi(next_arg("--tg"));
        } else {
            std::fprintf(stderr, "strata-nemotron3: unknown option '%s'\n", a.c_str());
            return 2;
        }
    }

    if (!info_file.empty()) {
        return cmd_info(info_file, info_kv);
    }
    if (model_file.empty()) {
        print_usage();
        return 2;
    }

    const double t_load0 = now_s();
    Nemotron3Model model;
    std::string err;
    if (!model.load(model_file, err)) {
        std::fprintf(stderr, "strata-nemotron3: %s\n", err.c_str());
        return 1;
    }
    Nemotron3Engine engine;
    if (!engine.init(&model, eopt, err)) {
        std::fprintf(stderr, "strata-nemotron3: %s\n", err.c_str());
        return 1;
    }
    const double load_s = now_s() - t_load0;
    std::fprintf(stderr, "[nemotron3] loaded %s in %.2f s (%s, threads=%d, ctx=%lld, kv=%s, batch=%d)\n",
                 model.config().model_name.c_str(), load_s, engine.backend_name(), engine.threads(),
                 (long long) engine.max_context(), eopt.kv_dtype == KvDtype::FP16 ? "fp16" : "fp32",
                 eopt.prefill_batch);

    if (serve) {
#if !defined(_WIN32)
        int proto_fd = dup(STDOUT_FILENO);
        if (proto_fd >= 0) {
            serve_detail::g_proto_out = fdopen(proto_fd, "w");
            dup2(STDERR_FILENO, STDOUT_FILENO);
        }
#endif
        ServeOptions sopts;
        sopts.model_label = std::filesystem::path(model_file).filename().string();
        sopts.prefill_chunk = std::max(1, eopt.prefill_batch);
        sopts.stop_ids = stop_ids;
        return run_serve_loop(engine, sopts);
    }

    if (bench) {
        std::vector<int32_t> prompt((size_t) std::max(1, pp_bench), model.config().bos_token_id);
        for (size_t i = 1; i < prompt.size(); ++i) prompt[i] = (int32_t) (100 + (i % 900));
        const double t0 = now_s();
        if (!engine.forward_batch(prompt.data(), (int64_t) prompt.size(), true, err)) {
            std::fprintf(stderr, "strata-nemotron3: bench prefill failed: %s\n", err.c_str());
            return 1;
        }
        const double t_pp = now_s() - t0;

        uint64_t rng = sp.seed;
        const double t1 = now_s();
        int32_t tok = engine.sample_next(sp, rng);
        for (int g = 1; g < tg_bench; ++g) {
            if (!engine.forward_token(tok, true, err)) {
                std::fprintf(stderr, "strata-nemotron3: bench decode failed: %s\n", err.c_str());
                return 1;
            }
            tok = engine.sample_next(sp, rng);
        }
        const double t_tg = now_s() - t1;
        std::printf("bench: pp=%d %.2f tok/s (%.2f s) | tg=%d %.2f tok/s (%.2f s) | load=%.2f s\n",
                    pp_bench, (double) pp_bench / std::max(1e-9, t_pp), t_pp,
                    tg_bench, tg_bench > 1 ? (double) (tg_bench - 1) / std::max(1e-9, t_tg) : 0.0, t_tg,
                    load_s);
        return 0;
    }

    std::vector<int32_t> prompt;
    if (!ids_csv.empty()) {
        prompt = parse_id_list(ids_csv);
    } else if (!tokens_file.empty()) {
        std::ifstream ifs(tokens_file);
        if (!ifs) {
            std::fprintf(stderr, "strata-nemotron3: cannot open %s\n", tokens_file.c_str());
            return 1;
        }
        std::stringstream ss;
        ss << ifs.rdbuf();
        prompt = parse_id_list(ss.str());
    }
    if (prompt.empty()) {
        std::fprintf(stderr, "strata-nemotron3: specify --ids, --tokens, --bench, or --serve\n");
        return 2;
    }

    const double t0 = now_s();
    if (!engine.forward_batch(prompt.data(), (int64_t) prompt.size(), true, err)) {
        std::fprintf(stderr, "strata-nemotron3: prefill failed: %s\n", err.c_str());
        return 1;
    }
    const double t_pp = now_s() - t0;

    if (!dump_logits.empty()) {
        std::ofstream ofs(dump_logits, std::ios::binary);
        if (!ofs) {
            std::fprintf(stderr, "strata-nemotron3: cannot write %s\n", dump_logits.c_str());
            return 1;
        }
        ofs.write(reinterpret_cast<const char*>(engine.logits().data()),
                  (std::streamsize) (engine.logits().size() * sizeof(float)));
    }

    if (stop_ids.empty()) stop_ids.push_back(model.config().eos_token_id);
    auto is_stop = [&](int32_t id) {
        for (int32_t s : stop_ids) if (s == id) return true;
        return false;
    };

    uint64_t rng = sp.seed;
    std::vector<int32_t> generated;
    const double t1 = now_s();
    for (int g = 0; g < gen; ++g) {
        const int32_t next = engine.sample_next(sp, rng);
        generated.push_back(next);
        if (is_stop(next)) break;
        if (g + 1 < gen) {
            if (!engine.forward_token(next, true, err)) {
                std::fprintf(stderr, "strata-nemotron3: decode failed: %s\n", err.c_str());
                return 1;
            }
        }
    }
    const double t_tg = now_s() - t1;

    for (size_t i = 0; i < generated.size(); ++i) {
        std::printf("%s%d", i ? "," : "", (int) generated[i]);
    }
    std::printf("\n");
    std::fprintf(stderr, "[nemotron3] pp=%zu (%.2f tok/s, %.2f s) tg=%zu (%.2f tok/s, %.2f s)\n",
                 prompt.size(), (double) prompt.size() / std::max(1e-9, t_pp), t_pp,
                 generated.size(), generated.size() > 1 ? (double) (generated.size() - 1) / std::max(1e-9, t_tg) : 0.0, t_tg);
    return 0;
}
