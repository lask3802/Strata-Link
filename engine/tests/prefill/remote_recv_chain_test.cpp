// remote_recv_chain_test.cpp - Unit tests for ordered remote-stage receive chain & recv_err lifecycle (CPU, no GPU).
#include "strata/prefill/remote_recv_chain.hpp"

#include <atomic>
#include <cstdio>
#include <future>
#include <string>
#include <vector>

using strata::prefill::launch_remote_recv_step;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // 1. Normal multi-chunk piece (8 chunks): tails execute in strict order, no drains, empty error.
    {
        std::future<bool> next_run;
        std::string recv_err = "stale_from_earlier";
        std::vector<int> order;
        std::atomic<int> drains{0};

        for (int i = 0; i < 8; ++i) {
            next_run = launch_remote_recv_step(
                next_run, recv_err,
                [&] { drains.fetch_add(1); },
                [&, i](std::string& e) -> bool {
                    CHECK(e.empty());
                    order.push_back(i);
                    return true;
                });
        }
        CHECK(next_run.valid());
        CHECK(next_run.get());
        CHECK(drains.load() == 0);
        CHECK(recv_err.empty());
        CHECK(order.size() == 8);
        for (int i = 0; i < 8; ++i) CHECK(order[(size_t) i] == i);
    }

    // 2. STOP after first chunk's PP while chunks 2 and 3 are already in flight:
    //    - chunk 1 succeeds and signals pp1
    //    - STOP arrives before chunk 2 runs on_chunk -> chunk 2 writes "cancelled" to recv_err
    //    - chunk 3 enters drain branch without clearing or overwriting "cancelled"
    //    - next request on the SAME Prefill state clears stale "cancelled" on receiving thread and succeeds
    //    - a subsequent STOP on the next request still cancels cleanly
    {
        std::future<bool> next_run;
        std::string recv_err;
        std::atomic<bool> stop_req{false};
        std::atomic<int> drained{0};
        std::atomic<int> tail_calls{0};
        std::promise<void> pp1, release_chunk2;
        auto rel2 = release_chunk2.get_future().share();

        auto queue_chunk = [&](int idx, bool wait_rel2) {
            next_run = launch_remote_recv_step(
                next_run, recv_err,
                [&] { drained.fetch_add(1); },
                [&, idx, wait_rel2](std::string& e) -> bool {
                    tail_calls.fetch_add(1);
                    if (wait_rel2) rel2.wait();
                    // Mirrors generate.cpp on_chunk checks: stop check, then !e.empty() guard.
                    if (stop_req.load()) {
                        e = "cancelled";
                        return false;
                    }
                    if (!e.empty()) return false;
                    if (idx == 0) pp1.set_value();
                    return true;
                });
        };

        queue_chunk(0, false);
        queue_chunk(1, true);
        queue_chunk(2, false);

        pp1.get_future().wait();
        stop_req.store(true);
        release_chunk2.set_value();

        CHECK(next_run.valid());
        CHECK(!next_run.get());
        CHECK(recv_err == "cancelled");
        CHECK(tail_calls.load() == 2);
        CHECK(drained.load() == 1);

        // Next request on the same object: STOP cleared, next_run already drained (!valid()).
        stop_req.store(false);
        CHECK(!next_run.valid());
        next_run = launch_remote_recv_step(
            next_run, recv_err,
            [&] { drained.fetch_add(1); },
            [&](std::string& e) -> bool {
                if (stop_req.load()) { e = "cancelled"; return false; }
                return e.empty();
            });
        CHECK(next_run.get());
        CHECK(recv_err.empty());
        CHECK(drained.load() == 1);

        // Cancel still takes effect on a later request.
        stop_req.store(true);
        next_run = launch_remote_recv_step(
            next_run, recv_err,
            [&] { drained.fetch_add(1); },
            [&](std::string& e) -> bool {
                if (stop_req.load()) { e = "cancelled"; return false; }
                return e.empty();
            });
        CHECK(!next_run.get());
        CHECK(recv_err == "cancelled");
    }

    // 3. First chunk fails with a real transport/tail error while chunks 2 & 3 are pipelined:
    //    - chunks 2 & 3 drain their replies off the link and preserve chunk 1's error untouched
    //    - sending thread queuing chunk 2 while chunk 1 is still active never races on recv_err
    //    - the subsequent new request clears the stale error and succeeds
    {
        std::future<bool> next_run;
        std::string recv_err;
        std::promise<void> chunk1_entered, chunk2_queued;
        std::atomic<int> drains{0};
        std::atomic<int> tails{0};

        next_run = launch_remote_recv_step(
            next_run, recv_err,
            [&] { drains.fetch_add(1); },
            [&](std::string& e) -> bool {
                tails.fetch_add(1);
                chunk1_entered.set_value();
                chunk2_queued.get_future().wait();
                e = "remote link reset";
                return false;
            });

        chunk1_entered.get_future().wait();

        // Queue chunks 2 and 3 while chunk 1 is still executing tail (and about to write recv_err).
        for (int k = 0; k < 2; ++k) {
            next_run = launch_remote_recv_step(
                next_run, recv_err,
                [&] { drains.fetch_add(1); },
                [&](std::string&) -> bool {
                    tails.fetch_add(1);
                    return true;
                });
        }
        chunk2_queued.set_value();

        CHECK(!next_run.get());
        CHECK(recv_err == "remote link reset");
        CHECK(tails.load() == 1);
        CHECK(drains.load() == 2);

        // New request after drain_pipeline clears old error and succeeds.
        next_run = launch_remote_recv_step(
            next_run, recv_err,
            [&] { drains.fetch_add(1); },
            [&](std::string& e) -> bool {
                CHECK(e.empty());
                return e.empty();
            });
        CHECK(next_run.get());
        CHECK(recv_err.empty());
        CHECK(drains.load() == 2);
    }

    if (fails == 0) std::printf("remote_recv_chain_test: ok\n");
    return fails == 0 ? 0 : 1;
}
