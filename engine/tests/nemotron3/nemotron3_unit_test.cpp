// engine/tests/nemotron3/nemotron3_unit_test.cpp - C++ unit tests for strata-nemotron3 core components.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "nemotron3_engine.hpp"
#include "nemotron3_model.hpp"
#include "nemotron3_serve.hpp"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using namespace strata::nemotron3;

int main() {
    // 1. ThreadPool parallel_for correctness
    {
        ThreadPool pool(4);
        std::atomic<int> sum{0};
        pool.parallel_for([&](int tid, int nt) {
            assert(nt == 4);
            sum.fetch_add(tid + 1, std::memory_order_relaxed);
        });
        assert(sum.load() == 10);
    }

    // 2. Nemotron3Config::pattern_string
    {
        Nemotron3Config cfg;
        cfg.layer_kind = {LayerKind::Mamba, LayerKind::Moe, LayerKind::Attention, LayerKind::DenseMlp};
        assert(cfg.pattern_string() == "ME*-");
    }

    // 3. Model error handling on missing file
    {
        Nemotron3Model m;
        std::string err;
        assert(!m.load("/nonexistent/nemotron_cascade_3.gguf", err));
        assert(!err.empty());
    }

    // 4. Serve line parser
    {
        serve_detail::GenReq req;
        std::string err;
        assert(serve_detail::parse_gen_line("GEN 64 temperature=0.6 top_p=0.95 top_k=40 min_p=0.05 seed=7 thinking=1 1,2,3,4", req, err));
        assert(req.max_new == 64);
        assert(req.sp.top_k == 40);
        assert(req.sp.seed == 7);
        assert(req.ids.size() == 4 && req.ids[0] == 1 && req.ids[3] == 4);

        serve_detail::GenReq bad;
        assert(!serve_detail::parse_gen_line("GEN 16 image=/tmp/a.png 1,2", bad, err));
        assert(err.find("text-only") != std::string::npos);

        assert(!serve_detail::parse_gen_line("GEN 16 unknown_flag=1 1,2", bad, err));
        assert(err.find("unsupported key") != std::string::npos);
    }

    std::printf("nemotron3_unit_test: PASS\n");
    return 0;
}
