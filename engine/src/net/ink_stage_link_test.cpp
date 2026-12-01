// src/net/ink_stage_link_test.cpp - GPU-free unit & TLS 1.3 loopback tests for Inkling remote-stage transport.
#include "strata/net/ink_stage_link.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace strata::net;

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));              \
            ++g_fail;                                                                           \
            return;                                                                             \
        }                                                                                       \
    } while (0)

void test_cut_range_math() {
    // Valid ranges enclosing looped core [6, 18)
    CHECK(ink_stage_range_valid(6, 18), "[6,18) valid");
    CHECK(ink_stage_range_valid(6, 19), "[6,19) valid");
    CHECK(ink_stage_range_valid(6, 20), "[6,20) valid");
    CHECK(ink_stage_range_valid(4, 18), "[4,18) valid");
    CHECK(ink_stage_range_valid(0, 18), "[0,18) valid");
    CHECK(ink_stage_range_valid(0, 24), "[0,24) valid");
    CHECK(ink_stage_range_valid(6, 24), "[6,24) valid");

    // Invalid ranges that would cut inside core [6, 18) or out of bounds
    CHECK(!ink_stage_range_valid(7, 18), "[7,18) cuts core");
    CHECK(!ink_stage_range_valid(6, 17), "[6,17) cuts core");
    CHECK(!ink_stage_range_valid(12, 24), "[12,24) cuts core");
    CHECK(!ink_stage_range_valid(-1, 18), "negative begin");
    CHECK(!ink_stage_range_valid(6, 25), "end > 24");

    // Vector counts: B=6, E=18 -> 2 in (d_cur, b0), 2 out (d_cur, b2); skip=2 (b0 + b1==d_prelude)
    CHECK(ink_stage_in_blocks(6) == 1, "B=6 in_blocks");
    CHECK(ink_stage_in_vecs(6) == 2, "B=6 in_vecs");
    CHECK(ink_stage_skip_blocks(6) == 2, "B=6 skip_blocks");
    CHECK(ink_stage_out_total_blocks(18) == 3, "E=18 total_blocks");
    CHECK(ink_stage_out_vecs(6, 18) == 2, "B=6,E=18 out_vecs");

    // B=6, E=19 -> 2 in, 3 out (d_cur, b2, b3)
    CHECK(ink_stage_out_total_blocks(19) == 4, "E=19 total_blocks");
    CHECK(ink_stage_out_vecs(6, 19) == 3, "B=6,E=19 out_vecs");

    // B=4, E=18 -> 2 in (d_cur, b0), skip=1 (only b0), 3 out (d_cur, b1, b2)
    CHECK(ink_stage_in_blocks(4) == 1, "B=4 in_blocks");
    CHECK(ink_stage_in_vecs(4) == 2, "B=4 in_vecs");
    CHECK(ink_stage_skip_blocks(4) == 1, "B=4 skip_blocks");
    CHECK(ink_stage_out_vecs(4, 18) == 3, "B=4,E=18 out_vecs");

    // B=0, E=18 -> 1 in (d_cur), skip=0, 4 out (d_cur, b0, b1, b2)
    CHECK(ink_stage_in_blocks(0) == 0, "B=0 in_blocks");
    CHECK(ink_stage_in_vecs(0) == 1, "B=0 in_vecs");
    CHECK(ink_stage_skip_blocks(0) == 0, "B=0 skip_blocks");
    CHECK(ink_stage_out_vecs(0, 18) == 4, "B=0,E=18 out_vecs");

    // B=0, E=24 -> 1 in, 5 out (d_cur, b0..b3)
    CHECK(ink_stage_out_vecs(0, 24) == 5, "B=0,E=24 out_vecs");

    // Visit ownership check: for [6, 18), worker owns visits 6..41 (36 visits), main owns 0..5 & 42..47 (12 visits)
    int wk_v = 0, mn_v = 0;
    for (int v = 0; v < 48; ++v) {
        const bool ow = ink_stage_worker_owns_visit(v, 6, 18);
        if (v >= 6 && v <= 41) CHECK(ow, "core visit owned by worker");
        else CHECK(!ow, "prelude/coda visit owned by main");
        if (ow) ++wk_v; else ++mn_v;
    }
    CHECK(wk_v == 36 && mn_v == 12, "36 worker visits, 12 main visits");

    // Tap mask checks
    CHECK(ink_stage_worker_tap_mask(6, 18) == ((1u << 1) | (1u << 2)), "B=6 tap mask");
    CHECK(ink_stage_worker_tap_count(6, 18) == 2, "B=6 tap count");
    CHECK(ink_stage_worker_tap_mask(4, 18) == ((1u << 0) | (1u << 1) | (1u << 2)), "B=4 tap mask");
    CHECK(ink_stage_worker_tap_count(4, 18) == 3, "B=4 tap count");
}

void test_hello_matching() {
    InkStageHello m{}, w{};
    m.pack_hash = 0x123456789abcdef0ull;
    w.pack_hash = 0x123456789abcdef0ull;
    m.kv_dtype = 1;
    w.kv_dtype = 1;
    m.max_slots = 4;
    w.max_slots = 16;
    std::string err;
    CHECK(ink_hello_matches(m, w, err), "compatible hello should match");

    InkStageHello bad = w;
    bad.pack_hash ^= 1ull;
    CHECK(!ink_hello_matches(m, bad, err), "pack_hash mismatch rejected");

    bad = w;
    bad.stage_end = 19;
    CHECK(!ink_hello_matches(m, bad, err), "stage_end mismatch rejected");

    bad = w;
    bad.kv_dtype = 0;
    CHECK(!ink_hello_matches(m, bad, err), "kv_dtype mismatch rejected");

    bad = w;
    bad.max_slots = 2;
    CHECK(!ink_hello_matches(m, bad, err), "worker max_slots < main rejected");

    bad = w;
    bad.max_slots = 257;
    CHECK(!ink_hello_matches(m, bad, err), "max_slots > 256 rejected");
    InkStageHello bad_m = m;
    bad_m.max_slots = 0;
    CHECK(!ink_hello_matches(bad_m, w, err), "max_slots < 1 rejected");
}

void copy_file_simple(const std::filesystem::path& src, const std::filesystem::path& dst) {
    std::ifstream in(src, std::ios::binary);
    std::ofstream out(dst, std::ios::binary);
    out << in.rdbuf();
}

void test_tls_loopback(StageRows want_rows) {
    if (!stage_tls_available()) {
        std::fprintf(stderr, "SKIP: TLS not built in this configuration\n");
        return;
    }

    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() /
                         ("ink_stage_test_" + std::to_string(std::rand()) + "_" +
                          std::to_string((int) want_rows));
    fs::remove_all(tmp);
    const fs::path dir_main = tmp / "main";
    const fs::path dir_wk = tmp / "wk";
    const fs::path dir_rogue = tmp / "rogue";

    std::string fp_m, fp_w, fp_r, err;
    CHECK(stage_keygen(dir_main.string(), "main-test", fp_m, err), err.c_str());
    CHECK(stage_keygen(dir_wk.string(), "wk-test", fp_w, err), err.c_str());
    CHECK(stage_keygen(dir_rogue.string(), "rogue-test", fp_r, err), err.c_str());

    // Mutual pinning between main and worker (rogue is not pinned)
    copy_file_simple(dir_wk / "cert.pem", dir_main / "peers" / "wk.pem");
    copy_file_simple(dir_main / "cert.pem", dir_wk / "peers" / "main.pem");

    auto cred_m = TlsCredentials::load(dir_main.string(), err);
    CHECK(cred_m != nullptr, err.c_str());
    auto cred_w = TlsCredentials::load(dir_wk.string(), err);
    CHECK(cred_w != nullptr, err.c_str());
    auto cred_r = TlsCredentials::load(dir_rogue.string(), err);
    CHECK(cred_r != nullptr, err.c_str());

    constexpr int H = 2304;
    constexpr int MAX_B = 64;
    constexpr int B = 6, E = 19;
    constexpr int IN_V = ink_stage_in_vecs(B);         // 2
    constexpr int OUT_V = ink_stage_out_vecs(B, E);    // 3
    constexpr int TAPS_V = ink_stage_worker_tap_count(B, E);  // 2

    std::vector<float> step_in((size_t) IN_V * MAX_B * H);
    std::vector<float> step_out((size_t) (OUT_V + TAPS_V) * MAX_B * H);
    std::vector<float> pf_in0((size_t) IN_V * MAX_B * H), pf_in1((size_t) IN_V * MAX_B * H);
    std::vector<float> pf_out0((size_t) (OUT_V + TAPS_V) * MAX_B * H), pf_out1((size_t) (OUT_V + TAPS_V) * MAX_B * H);

    InkStageBuffers buf{};
    buf.step_in = step_in.data();
    buf.step_out = step_out.data();
    buf.step_in_floats = step_in.size();
    buf.step_out_floats = step_out.size();
    buf.pf_in[0] = pf_in0.data();
    buf.pf_in[1] = pf_in1.data();
    buf.pf_out[0] = pf_out0.data();
    buf.pf_out[1] = pf_out1.data();
    buf.pf_in_floats = pf_in0.size();
    buf.pf_out_floats = pf_out0.size();
    buf.hidden = H;
    buf.max_batch = MAX_B;

    std::atomic<int> reset_count{0};
    std::atomic<int> ckpt_saved_len{0};
    std::atomic<int> pf_order_ok{1};
    std::atomic<int> disconnect_count{0};
    std::atomic<int> fail_kv_limit{0};
    int expect_pf_p0 = 0;

    InkStageHello wk_hello{};
    wk_hello.stage_begin = B;
    wk_hello.stage_end = E;
    wk_hello.max_slots = 16;
    wk_hello.max_ctx = 32768;
    wk_hello.chunk = MAX_B;
    wk_hello.kv_dtype = 1;
    wk_hello.pack_hash = 0xfeedfacecafebeefull;
    wk_hello.row_formats = kStageRowsAll;

    InkStageHandlers h{};
    h.hello = [&](const InkStageHello&, InkStageHello& mine, std::string&) {
        mine = wk_hello;
        return true;
    };
    h.step = [&](int M, int mode, int slot0, int p0, bool want_taps,
                 const int32_t* slots_arr, const int32_t* pos_arr,
                 const float* in, int in_vecs,
                 float* out, int& out_vecs_out, int& n_taps_out, std::string& serr) {
        const int lim = fail_kv_limit.load();
        if (lim > 0) {
            int mp = (mode == 0) ? (p0 + M - 1) : 0;
            if (mode == 1) for (int r = 0; r < M; ++r) mp = std::max(mp, pos_arr[r]);
            if (mp + 1 > lim) {
                serr = "KV_CAP_EXCEEDED:" + std::to_string(lim) + ": mock worker kv cap";
                return false;
            }
        }
        out_vecs_out = OUT_V;
        n_taps_out = want_taps ? TAPS_V : 0;
        const int total_v = out_vecs_out + n_taps_out;
        for (int v = 0; v < total_v; ++v) {
            for (int r = 0; r < M; ++r) {
                const int pos = (mode == 1) ? pos_arr[r] : (p0 + r);
                const int sl = (mode == 1) ? slots_arr[r] : slot0;
                const float bias = (float) (v * 10 + sl * 3 + (pos & 7));
                const float* src = in + (size_t) (v % in_vecs) * M * H + (size_t) r * H;
                float* dst = out + (size_t) v * M * H + (size_t) r * H;
                for (int d = 0; d < H; ++d) dst[d] = src[d] * 2.0f + bias;
            }
        }
        return true;
    };
    h.prefill = [&](int M, int slot0, int p0, int max_pos_hint, bool want_taps,
                    const float* in, int in_vecs,
                    float* out, int& out_vecs_out, int& n_taps_out, std::string& serr) {
        const int lim = fail_kv_limit.load();
        if (lim > 0 && std::max(p0 + M, max_pos_hint) > lim) {
            serr = "KV_CAP_EXCEEDED:" + std::to_string(lim) + ": mock worker prefill kv cap";
            return false;
        }
        if (p0 != expect_pf_p0) pf_order_ok.store(0);
        expect_pf_p0 += M;
        out_vecs_out = OUT_V;
        n_taps_out = want_taps ? TAPS_V : 0;
        for (int v = 0; v < out_vecs_out; ++v) {
            for (int r = 0; r < M; ++r) {
                const float* src = in + (size_t) (v % in_vecs) * M * H + (size_t) r * H;
                float* dst = out + (size_t) v * M * H + (size_t) r * H;
                const float bias = (float) (slot0 + p0 + r + v);
                for (int d = 0; d < H; ++d) dst[d] = src[d] + bias;
            }
        }
        return true;
    };
    h.reset_slot = [&](int slot, std::string&) {
        reset_count.fetch_add(1 + slot);
        return true;
    };
    h.save_ckpt = [&](int, int seq_len, bool, bool& ok, std::string&) {
        ckpt_saved_len.store(seq_len);
        ok = true;
        return true;
    };
    h.restore_ckpt = [&](int, int seq_len, bool, bool& ok, std::string&) {
        ok = (ckpt_saved_len.load() == seq_len);
        return true;
    };
    h.disconnected = [&]() {
        disconnect_count.fetch_add(1);
    };

    std::atomic<bool> stop{false};
    std::atomic<int> bound_port{0};
    InkStageStats wk_stats{};
    std::thread srv([&]() {
        serve_ink_stage("127.0.0.1", 0, cred_w, h, buf, wk_stats, &stop, &bound_port);
    });
    while (bound_port.load() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const std::string hp = "127.0.0.1:" + std::to_string(bound_port.load());

    // 1. Rogue untrusted cert must be rejected
    {
        InkStageClient rogue;
        rogue.set_credentials(cred_r);
        InkStageHello mh = wk_hello, ph{};
        std::string rerr;
        CHECK(!rogue.connect(hp, mh, ph, rerr, 5), "rogue cert must be refused");
    }

    // 1b. Trusted cert with mismatched Hello (pack_hash, cut range, max_slots) must be rejected cleanly
    {
        InkStageClient bad_cli;
        bad_cli.set_credentials(cred_m);
        InkStageHello mh = wk_hello, ph{};
        std::string rerr;
        mh.pack_hash ^= 1ull;
        CHECK(!bad_cli.connect(hp, mh, ph, rerr, 5), "mismatched pack_hash refused over TLS");
        mh = wk_hello;
        mh.stage_end = E + 1;
        CHECK(!bad_cli.connect(hp, mh, ph, rerr, 5), "mismatched stage_end refused over TLS");
        mh = wk_hello;
        mh.max_slots = 300;
        CHECK(!bad_cli.connect(hp, mh, ph, rerr, 5), "max_slots > 256 refused over TLS");
    }

    // 2. Trusted main connects & runs Step (mode=0), Step (mode=1 batched + taps), ResetSlot, Ckpt, Pipelined Prefill
    InkStageClient cli;
    cli.set_credentials(cred_m);
    InkStageHello mh = wk_hello, ph{};
    mh.row_formats = (1u << (uint32_t) StageRows::F32) | (1u << (uint32_t) want_rows);
    CHECK(cli.connect(hp, mh, ph, err, 5), err.c_str());
    CHECK(cli.rows() == want_rows, "negotiated row format");
    CHECK(cli.ping(err), err.c_str());

    // Synchronous decode M=1 (mode=0)
    {
        std::vector<float> in((size_t) IN_V * H), out((size_t) OUT_V * H, 0.0f);
        for (size_t i = 0; i < in.size(); ++i) in[i] = (float) ((int) (i % 97) - 48) * 0.25f;
        CHECK(cli.step(1, 0, 2, 13, false, nullptr, nullptr, in.data(), IN_V, out.data(), OUT_V, err), err.c_str());
        for (int v = 0; v < OUT_V; ++v) {
            const float bias = (float) (v * 10 + 2 * 3 + (13 & 7));
            for (int d = 0; d < H; ++d) {
                const float want = in[(size_t) (v % IN_V) * H + d] * 2.0f + bias;
                const float got = out[(size_t) v * H + d];
                const float tol = (want_rows == StageRows::F32) ? 0.0f : 0.25f;
                CHECK(std::fabs(got - want) <= tol, "mode=0 step mismatch");
            }
        }
    }

    // Batched decode M=4 (mode=1) with taps, plus 2-way pipelined step_send/step_recv (2 x M=4)
    {
        constexpr int M = 4;
        const int32_t slots[M] = {0, 2, 5, 7};
        const int32_t pos[M] = {10, 21, 32, 43};
        std::vector<float> in((size_t) IN_V * M * H), out((size_t) (OUT_V + TAPS_V) * M * H, 0.0f);
        for (size_t i = 0; i < in.size(); ++i) in[i] = (float) ((int) (i % 31) - 15) * 0.5f;
        CHECK(cli.step(M, 1, 0, 0, true, slots, pos, in.data(), IN_V, out.data(), OUT_V + TAPS_V, err), err.c_str());
        for (int v = 0; v < OUT_V + TAPS_V; ++v) {
            for (int r = 0; r < M; ++r) {
                const float bias = (float) (v * 10 + slots[r] * 3 + (pos[r] & 7));
                for (int d = 0; d < H; ++d) {
                    const float want = in[(size_t) (v % IN_V) * M * H + (size_t) r * H + d] * 2.0f + bias;
                    const float got = out[(size_t) v * M * H + (size_t) r * H + d];
                    const float tol = (want_rows == StageRows::F32) ? 0.0f : 0.5f;
                    CHECK(std::fabs(got - want) <= tol, "mode=1 batched step mismatch");
                }
            }
        }
        // 2-way pipelined step_send(0) + step_send(1) + step_recv(0) + step_recv(1)
        const int32_t slots1[M] = {1, 3, 4, 6};
        const int32_t pos1[M] = {15, 26, 37, 48};
        std::vector<float> out0((size_t) OUT_V * M * H, 0.0f), out1((size_t) OUT_V * M * H, 0.0f);
        CHECK(cli.step_send(M, 1, 0, 0, false, slots, pos, in.data(), IN_V, err), err.c_str());
        CHECK(cli.step_send(M, 1, 0, 0, false, slots1, pos1, in.data(), IN_V, err), err.c_str());
        CHECK(cli.step_recv(M, 1, out0.data(), OUT_V, err), err.c_str());
        CHECK(cli.step_recv(M, 1, out1.data(), OUT_V, err), err.c_str());
        for (int v = 0; v < OUT_V; ++v) {
            for (int r = 0; r < M; ++r) {
                const float b0 = (float) (v * 10 + slots[r] * 3 + (pos[r] & 7));
                const float b1 = (float) (v * 10 + slots1[r] * 3 + (pos1[r] & 7));
                const float tol = (want_rows == StageRows::F32) ? 0.0f : 0.5f;
                for (int d = 0; d < H; ++d) {
                    const float base = in[(size_t) (v % IN_V) * M * H + (size_t) r * H + d] * 2.0f;
                    CHECK(std::fabs(out0[(size_t) v * M * H + (size_t) r * H + d] - (base + b0)) <= tol, "pipelined step0 mismatch");
                    CHECK(std::fabs(out1[(size_t) v * M * H + (size_t) r * H + d] - (base + b1)) <= tol, "pipelined step1 mismatch");
                }
            }
        }
    }

    // ResetSlot + SaveCkpt + RestoreCkpt
    CHECK(cli.reset_slot(3, err), err.c_str());
    CHECK(reset_count.load() == 4, "reset_slot invoked");
    bool ck_ok = false;
    CHECK(cli.save_ckpt(0, 128, false, ck_ok, err) && ck_ok, "save_ckpt");
    CHECK(cli.restore_ckpt(0, 128, false, ck_ok, err) && ck_ok, "restore_ckpt exact");
    CHECK(cli.restore_ckpt(0, 999, false, ck_ok, err) && !ck_ok, "restore_ckpt miss returns false");

    // Pipelined Prefill: 8 chunks of 32 tokens with concurrent send and recv threads
    {
        constexpr int N_CHUNKS = 8;
        constexpr int M = 32;
        std::vector<std::vector<float>> ins(N_CHUNKS), outs(N_CHUNKS);
        for (int c = 0; c < N_CHUNKS; ++c) {
            ins[c].resize((size_t) IN_V * M * H);
            outs[c].resize((size_t) OUT_V * M * H, 0.0f);
            for (size_t i = 0; i < ins[c].size(); ++i) ins[c][i] = (float) ((c + (int) (i % 19)) - 9) * 0.25f;
        }
        std::string serr, rerr;
        bool send_ok = true, recv_ok = true;
        std::thread sender([&]() {
            for (int c = 0; c < N_CHUNKS; ++c) {
                if (!cli.prefill_send(M, 1, c * M, N_CHUNKS * M, false, ins[c].data(), IN_V, serr)) {
                    send_ok = false;
                    break;
                }
            }
        });
        std::thread receiver([&]() {
            for (int c = 0; c < N_CHUNKS; ++c) {
                if (!cli.prefill_recv(M, outs[c].data(), OUT_V, rerr)) {
                    recv_ok = false;
                    break;
                }
            }
        });
        sender.join();
        receiver.join();
        CHECK(send_ok, serr.c_str());
        CHECK(recv_ok, rerr.c_str());
        CHECK(pf_order_ok.load() == 1, "prefill chunk order preserved");
        for (int c = 0; c < N_CHUNKS; ++c) {
            for (int v = 0; v < OUT_V; ++v) {
                for (int r = 0; r < M; ++r) {
                    const float bias = (float) (1 + c * M + r + v);
                    const float tol = (want_rows == StageRows::F32) ? 0.0f : 2.0f;
                    for (int d = 0; d < H; ++d) {
                        const float want = ins[c][(size_t) (v % IN_V) * M * H + (size_t) r * H + d] + bias;
                        const float got = outs[c][(size_t) v * M * H + (size_t) r * H + d];
                        CHECK(std::fabs(got - want) <= tol, "pipelined prefill output mismatch");
                    }
                }
            }
        }
    }

    // 2b. Recoverable KV_CAP_EXCEEDED error on both Step and pipelined Prefill must keep connection alive!
    {
        fail_kv_limit.store(64);
        std::vector<float> in((size_t) IN_V * 32 * H, 1.0f), out((size_t) OUT_V * 32 * H, 0.0f);
        std::string kerr;
        CHECK(!cli.step(1, 0, 0, 64, false, nullptr, nullptr, in.data(), IN_V, out.data(), OUT_V, kerr),
              "Step past KV cap must return false");
        CHECK(kerr.find("KV_CAP_EXCEEDED:64:") != std::string::npos, "Step error reports KV_CAP_EXCEEDED:64");
        CHECK(cli.connected(), "Step KV_CAP_EXCEEDED must keep TLS connection alive");
        CHECK(cli.ping(err), "Ping after Step KV_CAP_EXCEEDED succeeds");

        // Pipelined 2-chunk prefill failing KV cap: both chunks drained cleanly, connection stays alive!
        CHECK(cli.prefill_send(32, 0, 0, 128, false, in.data(), IN_V, err), err.c_str());
        CHECK(cli.prefill_send(32, 0, 32, 128, false, in.data(), IN_V, err), err.c_str());
        std::string perr0, perr1;
        CHECK(!cli.prefill_recv(32, out.data(), OUT_V, perr0), "Prefill chunk 0 past KV cap fails");
        CHECK(perr0.find("KV_CAP_EXCEEDED:64:") != std::string::npos, "Prefill chunk 0 reports KV_CAP_EXCEEDED");
        CHECK(cli.connected(), "Prefill chunk 0 KV_CAP_EXCEEDED keeps connection alive");
        CHECK(!cli.prefill_recv(32, out.data(), OUT_V, perr1), "Prefill chunk 1 past KV cap drains cleanly");
        CHECK(cli.connected(), "Prefill drain keeps connection alive");
        fail_kv_limit.store(0);
        CHECK(cli.ping(err), "Ping after recoverable Prefill KV_CAP_EXCEEDED succeeds");
        CHECK(cli.step(1, 0, 0, 5, false, nullptr, nullptr, in.data(), IN_V, out.data(), OUT_V, err),
              "Subsequent Step after KV_CAP_EXCEEDED succeeds");
    }

    // 3. Disconnect and reconnect to confirm worker fires h.disconnected and cleanly loops for next client
    const int disc_before = disconnect_count.load();
    cli.close();
    InkStageClient cli2;
    cli2.set_credentials(cred_m);
    CHECK(cli2.connect(hp, mh, ph, err, 5), err.c_str());
    CHECK(disconnect_count.load() >= disc_before + 1, "h.disconnected invoked after client close");
    CHECK(cli2.ping(err), err.c_str());
    cli2.close();

    stop.store(true);
    srv.join();
    CHECK(disconnect_count.load() >= disc_before + 2, "h.disconnected invoked after second client close");
    fs::remove_all(tmp);
}

}  // namespace

int main() {
    test_cut_range_math();
    test_hello_matching();
    test_tls_loopback(StageRows::F32);
    test_tls_loopback(StageRows::BF16);
    if (g_fail != 0) {
        std::fprintf(stderr, "ink_stage_link_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("ink_stage_link_test: PASS (cut math, hello check, TLS 1.3 loopback FP32 + BF16 + pipelined prefill + reconnect)\n");
    return 0;
}
