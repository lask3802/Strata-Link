// engine/src/nemotron3/nemotron3_serve.hpp - Strata engine line protocol for strata-nemotron3 --serve.
//
// Compatible with terminal/serve/server.py (StrataEngine):
//   stdout at start:   INFO engine=strata-nemotron3-serve-0 arch=nemotron3 backend=cpu|cuda ...
//                      READY <max_ctx> stop
//   stdin per req:     GEN <max_new> [temperature=F top_p=F top_k=N min_p=F seed=N ...] id,id,...
//   stdout per req:    [RESUME n]
//                      PP <done> <total> <ms> <tok/s>
//                      T <id>
//                      STAT decode_tps=<x> prefill_tps=<x>
//                      DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel|nonfinite> 0 0 <reused> 0 0
//   stdin any time:    STOP | QUIT
#pragma once

#include "nemotron3_engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::nemotron3 {

namespace serve_detail {

inline FILE* g_proto_out = nullptr;

inline void proto(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    FILE* o = g_proto_out ? g_proto_out : stdout;
    std::fputs(buf, o);
    std::fputc('\n', o);
    std::fflush(o);
}

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class LineInput {
    struct State {
        std::atomic<uint64_t> stopped{0};
        uint64_t queued = 0;
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> lines;
        bool eof = false;
    };
    std::shared_ptr<State> st_ = std::make_shared<State>();

public:
    uint64_t current = 0;
    bool stopped() const { return st_->stopped.load(std::memory_order_acquire) >= current; }

    void start() {
        std::thread([st = st_]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") {
                    std::lock_guard<std::mutex> lk(st->mu);
                    st->stopped.store(st->queued, std::memory_order_release);
                    continue;
                }
                const bool quit = (line == "QUIT");
                {
                    std::lock_guard<std::mutex> lk(st->mu);
                    ++st->queued;
                    st->lines.push_back(std::move(line));
                }
                st->cv.notify_one();
                if (quit) break;
            }
            {
                std::lock_guard<std::mutex> lk(st->mu);
                st->eof = true;
            }
            st->cv.notify_all();
        }).detach();
    }

    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(st_->mu);
        st_->cv.wait(lk, [&]() { return !st_->lines.empty() || st_->eof; });
        if (st_->lines.empty()) return false;
        ++current;
        out = std::move(st_->lines.front());
        st_->lines.pop_front();
        return true;
    }
};

struct GenReq {
    int max_new = 0;
    SampleParams sp;
    std::vector<int32_t> ids;
};

inline bool parse_gen_line(const std::string& line, GenReq& req, std::string& err) {
    std::vector<std::string> toks;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) toks.push_back(line.substr(i, j - i));
        i = j;
    }
    if (toks.size() < 3 || toks[0] != "GEN") {
        err = "expected: GEN <max_new> [key=value ...] <ids>";
        return false;
    }
    char* endp = nullptr;
    const long mn = std::strtol(toks[1].c_str(), &endp, 10);
    if (*endp || mn < 0) {
        err = "bad max_new";
        return false;
    }
    req.max_new = (int) mn;
    for (size_t k = 2; k + 1 < toks.size(); ++k) {
        const size_t eq = toks[k].find('=');
        if (eq == std::string::npos) {
            err = "bad key " + toks[k];
            return false;
        }
        const std::string key = toks[k].substr(0, eq);
        const std::string val = toks[k].substr(eq + 1);
        if (key == "temperature") req.sp.temperature = (float) std::atof(val.c_str());
        else if (key == "top_p") req.sp.top_p = (float) std::atof(val.c_str());
        else if (key == "min_p") req.sp.min_p = (float) std::atof(val.c_str());
        else if (key == "top_k") req.sp.top_k = std::atoi(val.c_str());
        else if (key == "seed") req.sp.seed = (uint64_t) std::strtoull(val.c_str(), nullptr, 10);
        else if (key == "thinking" || key == "pcie_frac" || key == "spec_min_p" || key == "prefill_pipe") continue;
        else if (key == "image") {
            err = "image: Nemotron Cascade 3 is text-only";
            return false;
        } else {
            err = "unsupported key " + key;
            return false;
        }
    }
    const std::string& id_str = toks.back();
    size_t p = 0;
    while (p < id_str.size()) {
        char* ee = nullptr;
        const long v = std::strtol(id_str.c_str() + p, &ee, 10);
        if (ee == id_str.c_str() + p) {
            err = "bad token id list";
            return false;
        }
        req.ids.push_back((int32_t) v);
        p = (size_t) (ee - id_str.c_str());
        if (p < id_str.size() && id_str[p] == ',') ++p;
    }
    return true;
}

inline bool logits_finite(const std::vector<float>& lg) {
    for (size_t i = 0; i < lg.size(); i += 67) {
        if (!std::isfinite(lg[i])) return false;
    }
    return !lg.empty() && std::isfinite(lg.back());
}

}  // namespace serve_detail

struct ServeOptions {
    std::string model_label;
    int prefill_chunk = 32;
    std::vector<int32_t> stop_ids;
};

inline int run_serve_loop(Nemotron3Engine& engine, const ServeOptions& opts) {
    using namespace serve_detail;
    const auto& cfg = engine.config();
    const int64_t max_ctx = engine.max_context();
    std::vector<int32_t> stops = opts.stop_ids;
    if (stops.empty()) stops.push_back(cfg.eos_token_id);

    auto is_stop = [&](int32_t id) {
        return std::find(stops.begin(), stops.end(), id) != stops.end();
    };

    proto("INFO engine=strata-nemotron3-serve-0 arch=nemotron3 backend=%s model=%s layers=%lld vocab=%lld "
          "threads=%d session_reuse=1 images=0",
          engine.backend_name(), opts.model_label.c_str(), (long long) cfg.n_layers, (long long) cfg.n_vocab,
          engine.threads());
    proto("READY %lld stop", (long long) max_ctx);

    LineInput in;
    in.start();

    SessionSnapshot checkpoint;
    bool has_checkpoint = false;

    std::string line;
    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.empty()) continue;

        GenReq req;
        std::string perr;
        if (!parse_gen_line(line, req, perr)) {
            proto("ERR %s", perr.c_str());
            continue;
        }

        const int64_t T0 = (int64_t) req.ids.size();
        if (T0 == 0) {
            proto("ERR empty prompt");
            continue;
        }
        if (T0 >= max_ctx) {
            proto("ERR prompt exceeds context (%lld of %lld)", (long long) T0, (long long) max_ctx);
            continue;
        }

        // Prefix reuse: check exact match against resident history or last prefill checkpoint.
        int64_t start = 0;
        const auto& hist = engine.history();
        if (!hist.empty() && (int64_t) hist.size() == engine.pos()) {
            int64_t common = 0;
            const int64_t m = std::min<int64_t>((int64_t) hist.size(), T0);
            while (common < m && hist[(size_t) common] == req.ids[(size_t) common]) ++common;
            if (common == (int64_t) hist.size() && common < T0) {
                start = common;
            } else if (has_checkpoint && checkpoint.pos > 0 && checkpoint.pos < T0) {
                int64_t c2 = 0;
                const int64_t m2 = std::min<int64_t>((int64_t) checkpoint.tokens.size(), T0);
                while (c2 < m2 && checkpoint.tokens[(size_t) c2] == req.ids[(size_t) c2]) ++c2;
                if (c2 >= checkpoint.pos && engine.restore(checkpoint)) {
                    start = checkpoint.pos;
                }
            }
        }
        if (start == 0) {
            engine.reset();
            has_checkpoint = false;
        } else {
            proto("RESUME %lld", (long long) start);
        }

        const int chunk = std::max(1, opts.prefill_chunk);
        const double t0 = now_s();
        int64_t done = start;
        bool cancelled = false;
        std::string err;

        while (done < T0) {
            const int64_t n = std::min<int64_t>(chunk, T0 - done);
            const bool last = (done + n >= T0);
            if (last && done > 0) {
                checkpoint = engine.snapshot();
                has_checkpoint = true;
            }
            if (!engine.forward_batch(req.ids.data() + done, n, last, err)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            done += n;
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %lld %lld %.0f %.1f", (long long) done, (long long) T0, ms,
                  (double) (done - start) / std::max(1e-9, ms / 1000.0));
            if (in.stopped()) {
                cancelled = true;
                break;
            }
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        if (cancelled) {
            proto("STAT decode_tps=0 prefill_tps=%.1f", (double) (done - start) / std::max(1e-9, prompt_ms / 1000.0));
            proto("DONE 0 %lld %.1f 0.0 cancel 0 0 %lld 0 0", (long long) T0, prompt_ms, (long long) start);
            continue;
        }

        const int64_t room = std::max<int64_t>(0, max_ctx - T0 - 1);
        const int64_t limit = std::min<int64_t>(req.max_new, room);
        uint64_t rng_state = req.sp.seed ? req.sp.seed : 0x517cc1b727220a95ULL;
        int64_t made = 0;
        const char* finish = "length";
        const double t1 = now_s();

        const bool use_gpu_greedy = (req.sp.temperature <= 0.0f);
        int32_t next = 0;
        bool have_next = false;

        while (made < limit) {
            if (!have_next) {
                if (!logits_finite(engine.logits())) {
                    finish = "nonfinite";
                    break;
                }
                next = engine.sample_next(req.sp, rng_state);
            } else if (next < 0) {
                finish = "nonfinite";
                break;
            }
            have_next = false;
            ++made;
            proto("T %d", (int) next);
            if (is_stop(next)) {
                finish = "stop";
                break;
            }
            if (in.stopped()) {
                finish = "cancel";
                break;
            }
            if (made >= limit) break;
            if (use_gpu_greedy) {
                if (!engine.forward_token_greedy(next, next, err)) {
                    proto("ERR forward: %s", err.c_str());
                    return 1;
                }
                have_next = true;
            } else {
                if (!engine.forward_token(next, true, err)) {
                    proto("ERR forward: %s", err.c_str());
                    return 1;
                }
            }
        }
        const double decode_ms = (now_s() - t1) * 1000.0;
        const double decode_tps = made > 1 ? (double) (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0;
        const double prefill_tps = (T0 - start) > 0 ? (double) (T0 - start) / std::max(1e-9, prompt_ms / 1000.0) : 0.0;
        proto("STAT decode_tps=%.2f prefill_tps=%.1f", decode_tps, prefill_tps);
        proto("DONE %lld %lld %.1f %.1f %s 0 0 %lld 0 0",
              (long long) made, (long long) T0, prompt_ms, decode_ms, finish, (long long) start);
    }
    return 0;
}

}  // namespace strata::nemotron3
