// include/strata/net/ink_remote_state.hpp - GPU-free remote-stage Main/Worker slot-state & KV-cap alignment.
// Shared directly by InkRemoteController/InkCudaBackend (CUDA) and CPU end-to-end tests (ink_remote_serve_test).
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include "strata/net/ink_stage_link.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::net {

// Worker-side second line of defense: tracks each slot's valid contiguous KV/ShortConv length
// and refuses any Step or Prefill whose incoming position does not match the Worker's state
// (catches both post-reconnect continuation on wiped state and accidental double-step retries).
struct InkRemoteSlotGuard {
    std::vector<int> slot_len;

    void init(int max_slots) {
        slot_len.assign(static_cast<size_t>(std::max(1, max_slots)), 0);
    }

    void reset_all() {
        std::fill(slot_len.begin(), slot_len.end(), 0);
    }

    void reset_slot(int slot) {
        if (slot >= 0 && slot < static_cast<int>(slot_len.size())) {
            slot_len[static_cast<size_t>(slot)] = 0;
        }
    }

    void on_restore_ckpt(int slot, int seq_len) {
        if (slot >= 0 && slot < static_cast<int>(slot_len.size()) && seq_len >= 0) {
            slot_len[static_cast<size_t>(slot)] = seq_len;
        }
    }

    bool validate_step(int M, int mode, int slot0, int p0,
                       const int32_t* slots_arr, const int32_t* pos_arr,
                       std::string& err) const {
        const int max_s = static_cast<int>(slot_len.size());
        if (M <= 0) {
            err = "SLOT_POS_MISMATCH: invalid M=" + std::to_string(M);
            return false;
        }
        if (mode == 0) {
            if (slot0 < 0 || slot0 >= max_s) {
                err = "SLOT_POS_MISMATCH: slot " + std::to_string(slot0) + " out of range [0," + std::to_string(max_s) + ")";
                return false;
            }
            const int cur = slot_len[static_cast<size_t>(slot0)];
            if (p0 != cur) {
                err = "SLOT_POS_MISMATCH: slot " + std::to_string(slot0) + " pos " + std::to_string(p0) +
                      " != worker len " + std::to_string(cur);
                return false;
            }
            return true;
        }
        if (mode == 1) {
            if (!slots_arr || !pos_arr) {
                err = "SLOT_POS_MISMATCH: missing slots/pos arrays for mode=1";
                return false;
            }
            bool seen[256] = {};
            for (int i = 0; i < M; ++i) {
                const int s = slots_arr[i];
                const int p = pos_arr[i];
                if (s < 0 || s >= max_s || s >= 256) {
                    err = "SLOT_POS_MISMATCH: batched slot " + std::to_string(s) + " out of range [0," + std::to_string(max_s) + ")";
                    return false;
                }
                if (seen[s]) {
                    err = "SLOT_POS_MISMATCH: duplicate slot " + std::to_string(s) + " in batched step";
                    return false;
                }
                seen[s] = true;
                const int cur = slot_len[static_cast<size_t>(s)];
                if (p != cur) {
                    err = "SLOT_POS_MISMATCH: slot " + std::to_string(s) + " pos " + std::to_string(p) +
                          " != worker len " + std::to_string(cur);
                    return false;
                }
            }
            return true;
        }
        err = "SLOT_POS_MISMATCH: unknown mode " + std::to_string(mode);
        return false;
    }

    void commit_step(int M, int mode, int slot0, int p0,
                     const int32_t* slots_arr, const int32_t* pos_arr) {
        const int max_s = static_cast<int>(slot_len.size());
        if (mode == 0) {
            if (slot0 >= 0 && slot0 < max_s && M > 0) {
                slot_len[static_cast<size_t>(slot0)] = p0 + M;
            }
        } else if (mode == 1 && slots_arr && pos_arr) {
            for (int i = 0; i < M; ++i) {
                const int s = slots_arr[i];
                if (s >= 0 && s < max_s) {
                    slot_len[static_cast<size_t>(s)] = pos_arr[i] + 1;
                }
            }
        }
    }

    bool validate_prefill(int M, int slot0, int p0, std::string& err) const {
        return validate_step(M, 0, slot0, p0, nullptr, nullptr, err);
    }

    void commit_prefill(int M, int slot0, int p0) {
        commit_step(M, 0, slot0, p0, nullptr, nullptr);
    }
};

// Returns true iff ANY slot appearing in the batch starts at pos > 0 (meaning the batch depends
// on prior Worker KV/ShortConv state from before this call). A fresh prefill [0, 1, ..., M-1]
// for a slot has min_pos == 0 and returns false.
inline bool batch_requires_prior_slot_state(int n_tokens, const int32_t* slot_ids, const int32_t* pos) {
    if (n_tokens <= 0 || !slot_ids || !pos) return false;
    int min_pos[256];
    bool seen[256] = {};
    for (int i = 0; i < n_tokens; ++i) {
        const int s = slot_ids[i];
        if (s < 0 || s >= 256) return true;
        if (!seen[s] || pos[i] < min_pos[s]) {
            min_pos[s] = pos[i];
            seen[s] = true;
        }
    }
    for (int s = 0; s < 256; ++s) {
        if (seen[s] && min_pos[s] > 0) return true;
    }
    return false;
}

// Main-side remote session state machine:
//  - Tracks monotonic `state_epoch` across disconnects and reconnects so the serve layer wipes all
//    cached prefixes and aborts any interrupted in-flight request (zero silent continuation on wiped state).
//  - Re-negotiates `micro_chunk` and `eff_max_ctx` on reconnect.
//  - Runs atomic `EnsureKvCap` preflight BEFORE any Main or Worker kernel executes, with a zero-RTT fast
//    path whenever `need_kv_tokens <= worker_kv_cap_confirmed`.
struct InkRemoteMainSession {
    InkStageHello mine_hello{};
    InkStageHello peer_hello{};
    bool has_hello = false;

    int local_max_batch = 512;
    int local_max_ctx = 32768;
    int env_micro_chunk = 0;
    int buf_cap_m = 0;

    int micro_chunk = 512;
    int eff_max_ctx = 32768;

    int worker_kv_cap_confirmed = 0;
    int remote_kv_cap = 0;
    bool kv_grow_failed = false;

    uint64_t state_epoch = 0;
    bool state_lost_noted = false;

    void apply_peer_limits() {
        eff_max_ctx = (peer_hello.max_ctx > 0)
            ? std::min(local_max_ctx, static_cast<int>(peer_hello.max_ctx))
            : local_max_ctx;
        int mc = std::max(1, std::min(local_max_batch,
            peer_hello.chunk > 0 ? static_cast<int>(peer_hello.chunk) : local_max_batch));
        if (env_micro_chunk > 0) mc = std::min(mc, env_micro_chunk);
        if (buf_cap_m > 0) mc = std::min(mc, buf_cap_m);
        micro_chunk = std::max(1, mc);
    }

    void configure_initial(const InkStageHello& mine, const InkStageHello& peer,
                           int loc_max_batch, int loc_max_ctx, int env_mc, int pin_cap_m) {
        mine_hello = mine;
        peer_hello = peer;
        has_hello = true;
        local_max_batch = std::max(1, loc_max_batch);
        local_max_ctx = std::max(1, loc_max_ctx);
        env_micro_chunk = env_mc;
        buf_cap_m = pin_cap_m;
        apply_peer_limits();
        worker_kv_cap_confirmed = 0;
        remote_kv_cap = 0;
        kv_grow_failed = false;
        state_lost_noted = false;
    }

    template <typename ResetLocalAllFn>
    void note_state_lost(ResetLocalAllFn&& reset_all_local) {
        worker_kv_cap_confirmed = 0;
        remote_kv_cap = 0;
        kv_grow_failed = false;
        if (!state_lost_noted) {
            reset_all_local();
            ++state_epoch;
            state_lost_noted = true;
        }
    }

    template <typename ResetLocalAllFn>
    bool ensure_connected(InkStageClient& cli, const std::string& addr,
                          ResetLocalAllFn&& reset_all_local,
                          bool& reconnected_out, std::string& err, int timeout_s = 15) {
        reconnected_out = false;
        if (cli.connected()) return true;
        note_state_lost(reset_all_local);
        if (!has_hello || addr.empty()) {
            err = "ink remote stage: not connected and no saved connection config";
            return false;
        }
        InkStageHello new_peer{};
        if (!cli.connect(addr, mine_hello, new_peer, err, timeout_s)) {
            return false;
        }
        peer_hello = new_peer;
        apply_peer_limits();
        worker_kv_cap_confirmed = 0;
        remote_kv_cap = 0;
        kv_grow_failed = false;
        reset_all_local();
        ++state_epoch;
        state_lost_noted = false;
        reconnected_out = true;
        std::fprintf(stderr, "[InkRemote] reconnected to %s (%s): micro_chunk=%d, eff_max_ctx=%d, epoch=%llu\n",
                     addr.c_str(), cli.tls_peer().c_str(), micro_chunk, eff_max_ctx,
                     static_cast<unsigned long long>(state_epoch));
        return true;
    }

    template <typename ResetLocalAllFn>
    bool begin_batch_preflight(InkStageClient& cli, const std::string& addr,
                               bool batch_needs_prior_state, int need_kv_tokens,
                               ResetLocalAllFn&& reset_all_local,
                               std::string& err, int timeout_s = 15) {
        kv_grow_failed = false;
        const bool had_state_loss = state_lost_noted;
        bool reconnected = false;
        if (!ensure_connected(cli, addr, reset_all_local, reconnected, err, timeout_s)) {
            return false;
        }
        if ((reconnected || had_state_loss) && batch_needs_prior_state) {
            err = "ink remote stage: worker reconnected; in-flight slot state was reset";
            return false;
        }
        if (need_kv_tokens > worker_kv_cap_confirmed) {
            bool cap_ok = false;
            int cap_now = 0;
            if (!cli.ensure_kv_cap(need_kv_tokens, cap_ok, cap_now, err)) {
                note_state_lost(reset_all_local);
                return false;
            }
            if (!cap_ok) {
                kv_grow_failed = true;
                if (cap_now > 0) remote_kv_cap = cap_now;
                err = "KV_CAP_EXCEEDED:" + std::to_string(cap_now) +
                      ": worker VRAM exhausted growing global KV to " + std::to_string(need_kv_tokens);
                return false;
            }
            worker_kv_cap_confirmed = std::max(worker_kv_cap_confirmed, cap_now);
            remote_kv_cap = 0;
        }
        return true;
    }
};

}  // namespace strata::net
