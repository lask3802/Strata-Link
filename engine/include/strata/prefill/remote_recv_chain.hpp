// include/strata/prefill/remote_recv_chain.hpp - Ordered receive chain for remote-stage prefill replies.
//
// Each pipelined chunk queues its receive asynchronously behind the previous chunk's future (replies arrive in
// order).  When an earlier chunk in the same run fails, every later in-flight chunk still drains its reply off the
// link into a throwaway error string without overwriting the original failure in `recv_err`.  When there is no
// earlier chunk (first chunk of a new request after drain_pipeline) or the earlier chunk succeeded, `recv_err` is
// cleared on the receiving thread right before running the tail, so a cancelled or failed previous request cannot
// poison the next request.  Never clear `recv_err` on the sending thread: the previous chunk's receiving thread
// may still be running concurrently.
#pragma once

#include <future>
#include <memory>
#include <string>
#include <utility>

namespace strata::prefill {

template <typename DrainFn, typename TailFn>
inline std::future<bool> launch_remote_recv_step(std::future<bool>& next_run, std::string& recv_err,
                                                 DrainFn&& drain_reply, TailFn&& run_tail) {
    auto prev = std::make_shared<std::future<bool>>(std::move(next_run));
    return std::async(std::launch::async,
                      [prev = std::move(prev), &recv_err, drain = std::forward<DrainFn>(drain_reply),
                       tail = std::forward<TailFn>(run_tail)]() mutable -> bool {
                          if (prev->valid() && !prev->get()) {
                              // an earlier chunk failed: still take this chunk's reply off the link, so the next
                              // request's reset does not read it
                              drain();
                              return false;
                          }
                          recv_err.clear();
                          return tail(recv_err);
                      });
}

}  // namespace strata::prefill
