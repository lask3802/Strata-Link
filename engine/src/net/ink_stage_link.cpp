// src/net/ink_stage_link.cpp - see include/strata/net/ink_stage_link.hpp.
#include "strata/net/ink_stage_link.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace strata::net {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

bool remote_timing() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_REMOTE_TIMING");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return on;
}

#if defined(_WIN32)
using sock_t = SOCKET;
using sock_len = int;
using poll_fd = WSAPOLLFD;
constexpr sock_t kNoSock = INVALID_SOCKET;
constexpr int kSendFlags = 0;
constexpr int kListenOpt = SO_EXCLUSIVEADDRUSE;
int sock_errno() { return WSAGetLastError(); }
bool sock_eintr(int) { return false; }
bool sock_timedout(int e) { return e == WSAETIMEDOUT; }
int sock_poll(poll_fd* fds, unsigned n, int ms) { return WSAPoll(fds, n, ms); }
void sock_close(sock_t s) { closesocket(s); }
void sock_shutdown_both(sock_t s) { (void) ::shutdown(s, SD_BOTH); }
void sock_shutdown_wr(sock_t s) { (void) ::shutdown(s, SD_SEND); }
std::string sock_errstr(int e) {
    char* m = nullptr;
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                                       FORMAT_MESSAGE_IGNORE_INSERTS,
                                   nullptr, (DWORD) e, 0, (LPSTR) &m, 0, nullptr);
    std::string s = (n > 0 && m != nullptr) ? std::string(m, n) : ("Winsock error " + std::to_string(e));
    if (m != nullptr) LocalFree(m);
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
    return s;
}
void set_timeout(sock_t fd, int opt, int seconds) {
    const DWORD ms = seconds > 0 ? (DWORD) seconds * 1000u : 0u;
    (void) setsockopt(fd, SOL_SOCKET, opt, (const char*) &ms, (int) sizeof ms);
}
bool net_init() {
    static const bool ok = [] {
        WSADATA w{};
        return WSAStartup(MAKEWORD(2, 2), &w) == 0;
    }();
    return ok;
}
const char* gai_err(int rc) { return gai_strerrorA(rc); }
void set_blocking(sock_t s, bool on) {
    u_long mode = on ? 0u : 1u;
    (void) ioctlsocket(s, FIONBIO, &mode);
}
bool sock_inprogress(int e) { return e == WSAEWOULDBLOCK || e == WSAEINPROGRESS; }
#else
using sock_t = int;
using sock_len = socklen_t;
using poll_fd = struct pollfd;
constexpr sock_t kNoSock = -1;
#if defined(MSG_NOSIGNAL)
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif
constexpr int kListenOpt = SO_REUSEADDR;
int sock_errno() { return errno; }
bool sock_eintr(int e) { return e == EINTR; }
bool sock_timedout(int e) { return e == EAGAIN || e == EWOULDBLOCK; }
int sock_poll(poll_fd* fds, unsigned n, int ms) { return ::poll(fds, (nfds_t) n, ms); }
void sock_close(sock_t s) { ::close(s); }
void sock_shutdown_both(sock_t s) { (void) ::shutdown(s, SHUT_RDWR); }
void sock_shutdown_wr(sock_t s) { (void) ::shutdown(s, SHUT_WR); }
std::string sock_errstr(int e) { return std::strerror(e); }
void set_timeout(sock_t fd, int opt, int seconds) {
    struct timeval tv{};
    tv.tv_sec = seconds > 0 ? seconds : 0;
    (void) setsockopt(fd, SOL_SOCKET, opt, &tv, sizeof tv);
}
bool net_init() { return true; }
const char* gai_err(int rc) { return gai_strerror(rc); }
void set_blocking(sock_t s, bool on) {
    const int f = fcntl(s, F_GETFL, 0);
    if (f >= 0) (void) fcntl(s, F_SETFL, on ? (f & ~O_NONBLOCK) : (f | O_NONBLOCK));
}
bool sock_inprogress(int e) { return e == EINPROGRESS; }
#endif

template <class T>
void set_opt(sock_t s, int level, int name, T v) {
    (void) setsockopt(s, level, name, (const char*) &v, (sock_len) sizeof v);
}

sock_t S(std::intptr_t fd) { return (sock_t) fd; }

void tune_socket(sock_t fd) {
    set_opt<int>(fd, IPPROTO_TCP, TCP_NODELAY, 1);
    set_opt<int>(fd, SOL_SOCKET, SO_KEEPALIVE, 1);
#if defined(SO_NOSIGPIPE)
    set_opt<int>(fd, SOL_SOCKET, SO_NOSIGPIPE, 1);
#endif
#if defined(TCP_KEEPIDLE)
    set_opt<int>(fd, IPPROTO_TCP, TCP_KEEPIDLE, 30);
#endif
#if defined(TCP_KEEPINTVL)
    set_opt<int>(fd, IPPROTO_TCP, TCP_KEEPINTVL, 10);
#endif
#if defined(TCP_KEEPCNT)
    set_opt<int>(fd, IPPROTO_TCP, TCP_KEEPCNT, 3);
#endif
    set_opt<int>(fd, SOL_SOCKET, SO_SNDBUF, 8 << 20);
    set_opt<int>(fd, SOL_SOCKET, SO_RCVBUF, 8 << 20);
    set_timeout(fd, SO_RCVTIMEO, io_timeout_s());
    set_timeout(fd, SO_SNDTIMEO, io_timeout_s());
}

bool send_all(sock_t fd, const void* p, size_t n, std::string& err) {
    const char* c = (const char*) p;
    while (n > 0) {
        const int k = (int) std::min<size_t>(n, (size_t) 1 << 30);
        const long long w = ::send(fd, c, k, kSendFlags);
        if (w < 0) {
            const int e = sock_errno();
            if (sock_eintr(e)) continue;
            err = std::string("ink remote stage: send failed: ") + sock_errstr(e);
            return false;
        }
        c += w;
        n -= (size_t) w;
    }
    return true;
}

constexpr size_t kPiece = (size_t) 64 << 10;
constexpr size_t kBigPiece = (size_t) 256 << 10;
constexpr size_t kSmallBytes = (size_t) 512 << 10;
constexpr size_t kRecvBytes = (size_t) 256 << 10;
constexpr size_t kSliceFloats = (size_t) 1 << 18;

bool recv_some(sock_t fd, TlsSession& tls, std::vector<char>& rx, std::string& err) {
    if (rx.size() < kRecvBytes) rx.resize(kRecvBytes);
    for (;;) {
        const long long r = ::recv(fd, rx.data(), (int) rx.size(), 0);
        if (r == 0) {
            err = "ink remote stage: the peer closed the connection";
            return false;
        }
        if (r < 0) {
            const int e = sock_errno();
            if (sock_eintr(e)) continue;
            err = std::string("ink remote stage: receive failed: ") +
                  (sock_timedout(e) ? std::string("timed out") : sock_errstr(e));
            return false;
        }
        tls.feed(rx.data(), (size_t) r);
        return true;
    }
}

bool recv_all(sock_t fd, TlsSession& tls, std::vector<char>& rx, void* p, size_t n, std::string& err,
              const std::function<bool(std::string&)>& more = {}) {
    char* c = (char*) p;
    while (n > 0) {
        const long long got = tls.open(c, n, err);
        if (got > 0) {
            c += got;
            n -= (size_t) got;
            continue;
        }
        if (got == -2) {
            err = "ink remote stage: the peer closed the connection (" + err + ")";
            return false;
        }
        if (got < 0) {
            err = "ink remote stage: receive failed: " + err;
            return false;
        }
        if ((more && !more(err)) || !recv_some(fd, tls, rx, err)) return false;
    }
    return true;
}

class Sealer {
public:
    Sealer(sock_t fd, TlsSession& tls, std::vector<char>& tx) : fd_(fd), tls_(tls), tx_(tx) { tx_.clear(); }
    bool put(const void* p, size_t n, std::string& err) {
        const char* c = (const char*) p;
        while (n > 0) {
            const size_t piece = sealed_ < kSmallBytes ? kPiece : kBigPiece;
            const size_t k = std::min(n, piece);
            if (!tls_.seal(c, k, tx_, err)) {
                err = "ink remote stage: send failed: " + err;
                return false;
            }
            c += k;
            n -= k;
            sealed_ += k;
            if (tx_.size() >= piece) {
                if (!send_all(fd_, tx_.data(), tx_.size(), err)) return false;
                tx_.clear();
            }
        }
        return true;
    }
    bool end(std::string& err) { return tx_.empty() || send_all(fd_, tx_.data(), tx_.size(), err); }

private:
    sock_t fd_;
    TlsSession& tls_;
    std::vector<char>& tx_;
    size_t sealed_ = 0;
};

size_t slice_rows(size_t width) { return std::max<size_t>(1, kSliceFloats / std::max<size_t>(width, 1)); }

bool send_rows(Sealer& out, StageRows f, const float* src, size_t rows, size_t width,
               std::vector<unsigned char>& buf, double& conv_ms, std::string& err) {
    if (rows == 0 || width == 0) return true;
    if (f == StageRows::F32) return out.put(src, rows * width * sizeof(float), err);
    const size_t step = slice_rows(width);
    buf.resize(stage_rows_bytes(f, std::min(rows, step), width));
    for (size_t r = 0; r < rows; r += step) {
        const size_t k = std::min(step, rows - r);
        const Clock::time_point t = Clock::now();
        stage_rows_encode(f, src + r * width, k, width, buf.data());
        conv_ms += ms_since(t);
        if (!out.put(buf.data(), stage_rows_bytes(f, k, width), err)) return false;
    }
    return true;
}

bool recv_rows(sock_t fd, TlsSession& tls, std::vector<char>& rx, StageRows f, float* dst, size_t rows, size_t width,
               std::vector<unsigned char>& buf, double& conv_ms, std::string& err) {
    if (rows == 0 || width == 0) return true;
    if (f == StageRows::F32) return recv_all(fd, tls, rx, dst, rows * width * sizeof(float), err);
    const size_t step = slice_rows(width);
    buf.resize(stage_rows_bytes(f, std::min(rows, step), width));
    for (size_t r = 0; r < rows; r += step) {
        const size_t k = std::min(step, rows - r);
        if (!recv_all(fd, tls, rx, buf.data(), stage_rows_bytes(f, k, width), err)) return false;
        const Clock::time_point t = Clock::now();
        stage_rows_decode(f, buf.data(), k, width, dst + r * width);
        conv_ms += ms_since(t);
    }
    return true;
}

bool recv_header(sock_t fd, TlsSession& tls, std::vector<char>& rx, InkStageHeader& h, std::string& err,
                 const std::function<bool(std::string&)>& more = {}) {
    if (!recv_all(fd, tls, rx, &h, sizeof h, err, more)) return false;
    if (h.magic != kInkStageMagic) {
        err = "ink remote stage: bad message magic (not a Strata Inkling stage peer?)";
        return false;
    }
    return true;
}

bool send_simple(sock_t fd, TlsSession& tls, std::vector<char>& tx, InkStageMsg type,
                 int64_t a, int64_t b, int64_t c, const void* payload, size_t bytes, std::string& err) {
    InkStageHeader h;
    h.type = (uint32_t) type;
    h.a = a;
    h.b = b;
    h.c = c;
    h.bytes = bytes;
    Sealer out(fd, tls, tx);
    return out.put(&h, sizeof h, err) && (bytes == 0 || out.put(payload, bytes, err)) && out.end(err);
}

bool drain_bytes(sock_t fd, TlsSession& tls, std::vector<char>& rx, uint64_t n, std::string& err) {
    char tmp[65536];
    while (n > 0) {
        const size_t k = (size_t) std::min<uint64_t>(n, sizeof tmp);
        if (!recv_all(fd, tls, rx, tmp, k, err)) return false;
        n -= k;
    }
    return true;
}

bool tls_handshake(sock_t fd, TlsSession& tls, std::vector<char>& rx,
                   const std::function<bool(std::string&)>& more, bool& refused, std::string& err) {
    refused = false;
    std::vector<char> out;
    for (;;) {
        out.clear();
        const TlsSession::Step s = tls.handshake(out, err);
        std::string se;
        if (!out.empty() && !send_all(fd, out.data(), out.size(), se) && s != TlsSession::Step::Failed) {
            err = se;
            return false;
        }
        if (s == TlsSession::Step::Done) return true;
        if (s == TlsSession::Step::Failed) {
            refused = true;
            return false;
        }
        if ((more && !more(err)) || !recv_some(fd, tls, rx, err)) {
            if (err == "ink remote stage: the peer closed the connection")
                err += " in the TLS handshake (a peer without TLS or one that refused this PC)";
            return false;
        }
    }
}

void close_after_refusal(sock_t fd, const std::atomic<bool>* drop) {
    sock_shutdown_wr(fd);
    const Clock::time_point t0 = Clock::now();
    char tmp[4096];
    while (ms_since(t0) < 1000.0 && (drop == nullptr || !drop->load())) {
        poll_fd p{};
        p.fd = fd;
        p.events = POLLIN;
        const int r = sock_poll(&p, 1, 50);
        if (r < 0 && !sock_eintr(sock_errno())) break;
        if (r <= 0) continue;
        if (::recv(fd, tmp, (int) sizeof tmp, 0) <= 0) break;
    }
}

bool split_host_port(const std::string& hp, std::string& host, std::string& port) {
    if (hp.empty()) return false;
    if (hp.front() == '[') {
        const size_t rb = hp.find(']');
        if (rb == std::string::npos || rb + 2 > hp.size() || hp[rb + 1] != ':') return false;
        host = hp.substr(1, rb - 1);
        port = hp.substr(rb + 2);
        return !host.empty() && !port.empty();
    }
    const size_t colon = hp.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= hp.size()) return false;
    host = hp.substr(0, colon);
    port = hp.substr(colon + 1);
    return true;
}

int wait_fd(sock_t fd, short ev, Clock::time_point deadline, const std::atomic<bool>* stop, int& err_out) {
    for (;;) {
        if (stop != nullptr && stop->load()) return -2;
        int wait_ms = 200;
        if (deadline != Clock::time_point::max()) {
            const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
            if (rem <= 0) return -1;
            wait_ms = (int) std::min<long long>(wait_ms, rem);
        }
        poll_fd p{};
        p.fd = fd;
        p.events = ev;
        const int r = sock_poll(&p, 1, wait_ms);
        if (r < 0) {
            const int e = sock_errno();
            if (sock_eintr(e)) continue;
            err_out = e;
            return 0;
        }
        if (r > 0) return 1;
    }
}

int connect_within(sock_t fd, const struct sockaddr* addr, sock_len len, Clock::time_point deadline,
                   const std::atomic<bool>* stop, int& err_out) {
    set_blocking(fd, false);
    const int rc = ::connect(fd, addr, len);
    if (rc == 0) {
        set_blocking(fd, true);
        return 1;
    }
    const int e0 = sock_errno();
    if (!sock_inprogress(e0)) {
        err_out = e0;
        return 0;
    }
    const int wr = wait_fd(fd, POLLOUT, deadline, stop, err_out);
    if (wr <= 0) return wr;
    int so_err = 0;
    sock_len sl = sizeof so_err;
    if (getsockopt(fd, SOL_SOCKET, SO_ERROR, (char*) &so_err, &sl) != 0) {
        err_out = sock_errno();
        return 0;
    }
    if (so_err != 0) {
        err_out = so_err;
        return 0;
    }
    set_blocking(fd, true);
    return 1;
}

std::string peer_addr_str(const struct sockaddr_storage& ss) {
    char host[INET6_ADDRSTRLEN] = {};
    uint16_t port = 0;
    if (ss.ss_family == AF_INET) {
        const auto* a = reinterpret_cast<const struct sockaddr_in*>(&ss);
        inet_ntop(AF_INET, &a->sin_addr, host, sizeof host);
        port = ntohs(a->sin_port);
    } else if (ss.ss_family == AF_INET6) {
        const auto* a = reinterpret_cast<const struct sockaddr_in6*>(&ss);
        inet_ntop(AF_INET6, &a->sin6_addr, host, sizeof host);
        port = ntohs(a->sin6_port);
    }
    return std::string(host) + ":" + std::to_string(port);
}

}  // namespace

bool ink_hello_matches(const InkStageHello& m, const InkStageHello& w, std::string& err) {
    if (m.protocol != w.protocol) {
        err = "ink stage protocol mismatch (main " + std::to_string(m.protocol) + " vs worker " +
              std::to_string(w.protocol) + ")";
        return false;
    }
    if (m.n_phys != w.n_phys || m.n_visits != w.n_visits || m.hidden != w.hidden ||
        m.core_start != w.core_start || m.core_end != w.core_end || m.num_passes != w.num_passes ||
        m.block_size != w.block_size) {
        err = "ink stage model geometry differs between main and worker";
        return false;
    }
    if (!ink_stage_range_valid(m.stage_begin, m.stage_end, m.core_start, m.core_end, m.n_phys)) {
        err = "invalid ink stage range [" + std::to_string(m.stage_begin) + ", " +
              std::to_string(m.stage_end) + ")";
        return false;
    }
    if (m.stage_begin != w.stage_begin || m.stage_end != w.stage_end) {
        err = "ink stage range differs: main expects [" + std::to_string(m.stage_begin) + "," +
              std::to_string(m.stage_end) + ") but worker serves [" + std::to_string(w.stage_begin) + "," +
              std::to_string(w.stage_end) + ")";
        return false;
    }
    if (m.kv_dtype != w.kv_dtype) {
        err = "ink stage --kv dtype differs (main " + std::to_string(m.kv_dtype) + " vs worker " +
              std::to_string(w.kv_dtype) + ")";
        return false;
    }
    if (m.pack_hash != 0 && w.pack_hash != 0 && m.pack_hash != w.pack_hash) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "ink stage model pack_hash differs (main %016llx vs worker %016llx)",
                      (unsigned long long) m.pack_hash, (unsigned long long) w.pack_hash);
        err = buf;
        return false;
    }
    if (m.max_slots < 1 || m.max_slots > 256 || w.max_slots < 1 || w.max_slots > 256) {
        err = "ink stage max_slots out of wire range [1, 256] (main " + std::to_string(m.max_slots) +
              ", worker " + std::to_string(w.max_slots) + ")";
        return false;
    }
    if (w.max_slots < m.max_slots) {
        err = "ink stage worker max_slots (" + std::to_string(w.max_slots) +
              ") < main max_slots (" + std::to_string(m.max_slots) + ")";
        return false;
    }
    return true;
}

// ---- InkStageClient ----

InkStageClient::~InkStageClient() { close(); }

void InkStageClient::close() {
    if (fd_ >= 0) {
        sock_close(S(fd_));
        fd_ = -1;
    }
    tls_.reset();
    broken_.store(false);
    sent_pf_.clear();
    sent_step_.clear();
}

void InkStageClient::abort() {
    broken_.store(true);
    if (fd_ >= 0) sock_shutdown_both(S(fd_));
}

void InkStageClient::break_() {
    broken_.store(true);
    if (fd_ >= 0) sock_shutdown_both(S(fd_));
}

bool InkStageClient::connect(const std::string& host_port, const InkStageHello& mine, InkStageHello& peer,
                             std::string& err, int timeout_s, const std::atomic<bool>* stop) {
    close();
    if (!net_init()) {
        err = "ink remote stage: socket initialization failed";
        return false;
    }
    if (cred_ == nullptr) {
        err = "ink remote stage: refused: TLS credentials are required (set STRATA_STAGE_TLS or --stage-tls-dir)";
        return false;
    }
    std::string host, port;
    if (!split_host_port(host_port, host, port)) {
        err = "ink remote stage: bad host:port '" + host_port + "'";
        return false;
    }

    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    const int grc = getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
    if (grc != 0 || res == nullptr) {
        err = "ink remote stage: cannot resolve " + host_port + ": " + gai_err(grc);
        return false;
    }

    const Clock::time_point deadline =
        timeout_s > 0 ? (Clock::now() + std::chrono::seconds(timeout_s)) : Clock::time_point::max();
    sock_t fd = kNoSock;
    int last_err = 0;
    for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        sock_t s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == kNoSock) {
            last_err = sock_errno();
            continue;
        }
        const int cr = connect_within(s, ai->ai_addr, (sock_len) ai->ai_addrlen, deadline, stop, last_err);
        if (cr == 1) {
            fd = s;
            break;
        }
        sock_close(s);
        if (cr == -2) {
            freeaddrinfo(res);
            err = "remote stage: the wait was cancelled";
            return false;
        }
        if (cr == -1) {
            freeaddrinfo(res);
            err = "ink remote stage: connect to " + host_port + " timed out";
            return false;
        }
    }
    freeaddrinfo(res);
    if (fd == kNoSock) {
        err = "ink remote stage: connect to " + host_port + " failed: " + sock_errstr(last_err);
        return false;
    }

    tune_socket(fd);
    fd_ = (std::intptr_t) fd;
    peer_ = host_port;
    tls_ = std::make_unique<TlsSession>(cred_, true);
    tls_tx_.clear();
    tls_rx_.clear();

    auto wait_more = [&](std::string& werr) -> bool {
        if (deadline == Clock::time_point::max() && stop == nullptr) return true;
        int e = 0;
        const int r = wait_fd(fd, POLLIN, deadline, stop, e);
        if (r == 1) return true;
        if (r == -2) werr = "remote stage: the wait was cancelled";
        else if (r == -1) werr = "ink remote stage: handshake timed out";
        else werr = "ink remote stage: poll failed: " + sock_errstr(e);
        return false;
    };

    bool refused = false;
    if (!tls_handshake(fd, *tls_, tls_rx_, wait_more, refused, err)) {
        if (refused) err = "ink remote stage: TLS refused: " + err;
        close();
        return false;
    }

    if (!send_simple(fd, *tls_, tls_tx_, InkStageMsg::Hello, 0, 0, 0, &mine, sizeof mine, err)) {
        close();
        return false;
    }

    InkStageHeader rh;
    if (!recv_header(fd, *tls_, tls_rx_, rh, err, wait_more)) {
        close();
        return false;
    }
    if (rh.type == (uint32_t) InkStageMsg::Error) {
        std::string msg((size_t) std::min<uint64_t>(rh.bytes, 4096), '\0');
        if (!msg.empty()) (void) recv_all(fd, *tls_, tls_rx_, msg.data(), msg.size(), err);
        err = "ink remote stage (worker): " + msg;
        close();
        return false;
    }
    if (rh.type != (uint32_t) InkStageMsg::HelloOk || rh.bytes != sizeof(InkStageHello)) {
        err = "ink remote stage: unexpected reply to Hello (type=" + std::to_string(rh.type) + ")";
        close();
        return false;
    }
    if (!recv_all(fd, *tls_, tls_rx_, &peer, sizeof peer, err, wait_more)) {
        close();
        return false;
    }
    if (!ink_hello_matches(mine, peer, err)) {
        close();
        return false;
    }
    hidden_ = mine.hidden;
    rows_ = stage_rows_agreed(mine.row_formats, peer.row_formats);
    return true;
}

bool InkStageClient::step_send(int M, int mode, int slot0, int p0, bool want_taps,
                               const int32_t* slots_arr, const int32_t* pos_arr,
                               const float* rows_in, int in_vecs, std::string& err) {
    if (!connected()) {
        err = "ink remote stage: not connected";
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    const size_t meta_bytes = (mode == 1) ? ((size_t) M * 2 * sizeof(int32_t)) : 0;
    const size_t n_in_rows = (size_t) in_vecs * (size_t) M;
    const size_t row_bytes = stage_rows_bytes(rows_, n_in_rows, (size_t) hidden_);

    InkStageHeader h;
    h.type = (uint32_t) InkStageMsg::Step;
    h.a = M;
    h.b = (int64_t) (mode & 0xff) | ((int64_t) (slot0 & 0xff) << 8) |
          ((int64_t) (want_taps ? 1 : 0) << 16) | ((int64_t) (in_vecs & 0xff) << 24);
    h.c = p0;
    h.bytes = meta_bytes + row_bytes;

    double enc_ms = 0.0;
    {
        std::lock_guard<std::mutex> lk(send_mu_);
        Sealer out(S(fd_), *tls_, tls_tx_);
        bool ok = out.put(&h, sizeof h, err);
        if (ok && mode == 1) {
            ok = out.put(slots_arr, (size_t) M * sizeof(int32_t), err) &&
                 out.put(pos_arr, (size_t) M * sizeof(int32_t), err);
        }
        if (ok) ok = send_rows(out, rows_, rows_in, n_in_rows, (size_t) hidden_, tx_enc_, enc_ms, err);
        if (ok) ok = out.end(err);
        if (!ok) {
            break_();
            return false;
        }
        stats_.bytes_out += sizeof h + h.bytes;
        stats_.ms_encode += enc_ms;
    }
    {
        std::lock_guard<std::mutex> qlk(q_mu_);
        sent_step_.push_back(SentStep{t0, M, mode});
    }
    return true;
}

bool InkStageClient::step_recv(int M, int mode, float* rows_out, int expected_out_vecs, std::string& err) {
    if (!connected()) {
        err = "ink remote stage: not connected";
        return false;
    }
    double dec_ms = 0.0;
    int64_t worker_us = 0;
    {
        std::lock_guard<std::mutex> lk(recv_mu_);
        InkStageHeader rh;
        if (!recv_header(S(fd_), *tls_, tls_rx_, rh, err)) {
            break_();
            return false;
        }
        if (rh.type == (uint32_t) InkStageMsg::Error) {
            const size_t keep = (size_t) std::min<uint64_t>(rh.bytes, 4096);
            std::string msg(keep, '\0');
            bool r_ok = true;
            if (keep > 0) r_ok = recv_all(S(fd_), *tls_, tls_rx_, msg.data(), keep, err);
            if (r_ok && rh.bytes > keep) r_ok = drain_bytes(S(fd_), *tls_, tls_rx_, rh.bytes - keep, err);
            err = "ink remote stage (worker): " + msg;
            if (!r_ok || rh.a != 1) {
                break_();
            } else {
                std::lock_guard<std::mutex> qlk(q_mu_);
                if (!sent_step_.empty()) sent_step_.pop_front();
            }
            return false;
        }
        if (rh.type != (uint32_t) InkStageMsg::StepOk) {
            err = "ink remote stage: unexpected reply to Step (type=" + std::to_string(rh.type) + ")";
            break_();
            return false;
        }
        worker_us = rh.a;
        const int got_vecs = (int) (rh.b & 0xff) + (int) ((rh.b >> 8) & 0xff);
        const size_t expect_bytes = stage_rows_bytes(rows_, (size_t) expected_out_vecs * (size_t) M, (size_t) hidden_);
        if (got_vecs != expected_out_vecs || rh.bytes != expect_bytes) {
            err = "ink remote stage: StepOk size mismatch (got vecs=" + std::to_string(got_vecs) +
                  " bytes=" + std::to_string(rh.bytes) + ", expected vecs=" + std::to_string(expected_out_vecs) +
                  " bytes=" + std::to_string(expect_bytes) + ")";
            break_();
            return false;
        }
        if (!recv_rows(S(fd_), *tls_, tls_rx_, rows_, rows_out, (size_t) expected_out_vecs * (size_t) M,
                       (size_t) hidden_, rx_dec_, dec_ms, err)) {
            break_();
            return false;
        }
        stats_.bytes_in += sizeof rh + rh.bytes;
        stats_.ms_decode += dec_ms;
    }

    SentStep ss{};
    {
        std::lock_guard<std::mutex> qlk(q_mu_);
        if (!sent_step_.empty()) {
            ss = sent_step_.front();
            sent_step_.pop_front();
        }
    }
    const double tot_ms = (ss.M > 0) ? ms_since(ss.at) : 0.0;
    const double wk_ms = (double) worker_us / 1000.0;
    stats_.steps += 1;
    stats_.ms_step += tot_ms;
    stats_.ms_step_worker += wk_ms;
    if (remote_timing() && (stats_.steps % 64 == 0)) {
        const double mean_tot = stats_.ms_step / (double) stats_.steps;
        const double mean_wk = stats_.ms_step_worker / (double) stats_.steps;
        std::fprintf(stderr,
                     "strata remote: %llu windows: mean %.2f ms a round trip = worker %.2f + link %.2f "
                     "(last: M=%d mode=%d, %.2f = %.2f + %.2f, rows %s)\n",
                     (unsigned long long) stats_.steps, mean_tot, mean_wk, std::max(0.0, mean_tot - mean_wk),
                     M, mode, tot_ms, wk_ms, std::max(0.0, tot_ms - wk_ms), stage_rows_name(rows_));
    }
    return true;
}

bool InkStageClient::step(int M, int mode, int slot0, int p0, bool want_taps,
                          const int32_t* slots_arr, const int32_t* pos_arr,
                          const float* rows_in, int in_vecs,
                          float* rows_out, int expected_out_vecs,
                          std::string& err) {
    return step_send(M, mode, slot0, p0, want_taps, slots_arr, pos_arr, rows_in, in_vecs, err) &&
           step_recv(M, mode, rows_out, expected_out_vecs, err);
}

bool InkStageClient::prefill_send(int M, int slot0, int p0, int max_pos_hint, bool want_taps,
                                  const float* rows_in, int in_vecs, std::string& err) {
    if (!connected()) {
        err = "ink remote stage: not connected";
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    const size_t n_in_rows = (size_t) in_vecs * (size_t) M;
    const size_t row_bytes = stage_rows_bytes(rows_, n_in_rows, (size_t) hidden_);

    InkStageHeader h;
    h.type = (uint32_t) InkStageMsg::Prefill;
    h.a = M;
    h.b = (int64_t) (0) | ((int64_t) (slot0 & 0xff) << 8) |
          ((int64_t) (want_taps ? 1 : 0) << 16) | ((int64_t) (in_vecs & 0xff) << 24);
    h.c = (int64_t) (uint32_t) p0 | ((int64_t) (uint32_t) max_pos_hint << 32);
    h.bytes = row_bytes;

    double enc_ms = 0.0;
    {
        std::lock_guard<std::mutex> lk(send_mu_);
        Sealer out(S(fd_), *tls_, tls_tx_);
        if (!out.put(&h, sizeof h, err) ||
            !send_rows(out, rows_, rows_in, n_in_rows, (size_t) hidden_, tx_enc_, enc_ms, err) ||
            !out.end(err)) {
            break_();
            return false;
        }
        stats_.bytes_out += sizeof h + h.bytes;
        stats_.ms_encode += enc_ms;
    }
    {
        std::lock_guard<std::mutex> qlk(q_mu_);
        sent_pf_.push_back(SentChunk{t0, M, enc_ms});
    }
    return true;
}

bool InkStageClient::prefill_recv(int M, float* rows_out, int expected_out_vecs, std::string& err) {
    if (!connected()) {
        err = "ink remote stage: not connected";
        return false;
    }
    double dec_ms = 0.0;
    int64_t worker_us = 0;
    {
        std::lock_guard<std::mutex> lk(recv_mu_);
        InkStageHeader rh;
        if (!recv_header(S(fd_), *tls_, tls_rx_, rh, err)) {
            break_();
            return false;
        }
        if (rh.type == (uint32_t) InkStageMsg::Error) {
            const size_t keep = (size_t) std::min<uint64_t>(rh.bytes, 4096);
            std::string msg(keep, '\0');
            bool r_ok = true;
            if (keep > 0) r_ok = recv_all(S(fd_), *tls_, tls_rx_, msg.data(), keep, err);
            if (r_ok && rh.bytes > keep) r_ok = drain_bytes(S(fd_), *tls_, tls_rx_, rh.bytes - keep, err);
            err = "ink remote stage (worker): " + msg;
            if (!r_ok || rh.a != 1) {
                break_();
            } else {
                std::lock_guard<std::mutex> qlk(q_mu_);
                if (!sent_pf_.empty()) sent_pf_.pop_front();
            }
            return false;
        }
        if (rh.type != (uint32_t) InkStageMsg::PrefillOk) {
            err = "ink remote stage: unexpected reply to Prefill (type=" + std::to_string(rh.type) + ")";
            break_();
            return false;
        }
        worker_us = rh.a;
        const int got_vecs = (int) (rh.b & 0xff) + (int) ((rh.b >> 8) & 0xff);
        const size_t expect_bytes = stage_rows_bytes(rows_, (size_t) expected_out_vecs * (size_t) M, (size_t) hidden_);
        if (got_vecs != expected_out_vecs || rh.bytes != expect_bytes) {
            err = "ink remote stage: PrefillOk size mismatch";
            break_();
            return false;
        }
        if (!recv_rows(S(fd_), *tls_, tls_rx_, rows_, rows_out, (size_t) expected_out_vecs * (size_t) M,
                       (size_t) hidden_, rx_dec_, dec_ms, err)) {
            break_();
            return false;
        }
        stats_.bytes_in += sizeof rh + rh.bytes;
        stats_.ms_decode += dec_ms;
    }
    SentChunk sc{};
    {
        std::lock_guard<std::mutex> qlk(q_mu_);
        if (!sent_pf_.empty()) {
            sc = sent_pf_.front();
            sent_pf_.pop_front();
        }
    }
    const double tot_ms = (sc.M > 0) ? ms_since(sc.at) : 0.0;
    const double wk_ms = (double) worker_us / 1000.0;
    stats_.prefills += 1;
    stats_.ms_prefill += tot_ms;
    stats_.ms_prefill_worker += wk_ms;
    if (remote_timing()) {
        std::fprintf(stderr,
                     "strata remote: chunk T=%d: %.1f ms from its send to its rows = worker %.1f + link and queue %.1f "
                     "(%d vecs back; rows %s: encode %.1f + decode %.1f ms)\n",
                     M, tot_ms, wk_ms, std::max(0.0, tot_ms - wk_ms), expected_out_vecs,
                     stage_rows_name(rows_), sc.encode_ms, dec_ms);
    }
    return true;
}

bool InkStageClient::reset_slot(int slot, std::string& err) {
    if (!connected()) {
        err = "ink remote stage: not connected";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(send_mu_);
        if (!send_simple(S(fd_), *tls_, tls_tx_, InkStageMsg::ResetSlot, slot, 0, 0, nullptr, 0, err)) {
            break_();
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> lk(recv_mu_);
        InkStageHeader rh;
        if (!recv_header(S(fd_), *tls_, tls_rx_, rh, err)) {
            break_();
            return false;
        }
        if (rh.type == (uint32_t) InkStageMsg::Error) {
            const size_t keep = (size_t) std::min<uint64_t>(rh.bytes, 4096);
            std::string msg(keep, '\0');
            bool r_ok = true;
            if (keep > 0) r_ok = recv_all(S(fd_), *tls_, tls_rx_, msg.data(), keep, err);
            if (r_ok && rh.bytes > keep) r_ok = drain_bytes(S(fd_), *tls_, tls_rx_, rh.bytes - keep, err);
            err = "ink remote stage (worker): " + msg;
            if (!r_ok || rh.a != 1) break_();
            return false;
        }
        if (rh.type != (uint32_t) InkStageMsg::ResetSlotOk || rh.bytes != 0) {
            err = "ink remote stage: unexpected reply to ResetSlot";
            break_();
            return false;
        }
    }
    stats_.resets += 1;
    return true;
}

bool InkStageClient::save_ckpt(int slot, int seq_len, bool shared, bool& ok_out, std::string& err) {
    ok_out = false;
    if (!connected()) {
        err = "ink remote stage: not connected";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(send_mu_);
        if (!send_simple(S(fd_), *tls_, tls_tx_, InkStageMsg::SaveCkpt, slot, seq_len, shared ? 1 : 0, nullptr, 0, err)) {
            break_();
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> lk(recv_mu_);
        InkStageHeader rh;
        if (!recv_header(S(fd_), *tls_, tls_rx_, rh, err)) {
            break_();
            return false;
        }
        if (rh.type == (uint32_t) InkStageMsg::Error) {
            const size_t keep = (size_t) std::min<uint64_t>(rh.bytes, 4096);
            std::string msg(keep, '\0');
            bool r_ok = true;
            if (keep > 0) r_ok = recv_all(S(fd_), *tls_, tls_rx_, msg.data(), keep, err);
            if (r_ok && rh.bytes > keep) r_ok = drain_bytes(S(fd_), *tls_, tls_rx_, rh.bytes - keep, err);
            err = "ink remote stage (worker): " + msg;
            if (!r_ok || rh.a != 1) break_();
            return false;
        }
        if (rh.type != (uint32_t) InkStageMsg::SaveCkptOk || rh.bytes != 0) {
            err = "ink remote stage: unexpected reply to SaveCkpt";
            break_();
            return false;
        }
        ok_out = (rh.a != 0);
    }
    stats_.ckpts += 1;
    return true;
}

bool InkStageClient::restore_ckpt(int slot, int seq_len, bool shared, bool& ok_out, std::string& err) {
    ok_out = false;
    if (!connected()) {
        err = "ink remote stage: not connected";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(send_mu_);
        if (!send_simple(S(fd_), *tls_, tls_tx_, InkStageMsg::RestoreCkpt, slot, seq_len, shared ? 1 : 0, nullptr, 0, err)) {
            break_();
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> lk(recv_mu_);
        InkStageHeader rh;
        if (!recv_header(S(fd_), *tls_, tls_rx_, rh, err)) {
            break_();
            return false;
        }
        if (rh.type == (uint32_t) InkStageMsg::Error) {
            const size_t keep = (size_t) std::min<uint64_t>(rh.bytes, 4096);
            std::string msg(keep, '\0');
            bool r_ok = true;
            if (keep > 0) r_ok = recv_all(S(fd_), *tls_, tls_rx_, msg.data(), keep, err);
            if (r_ok && rh.bytes > keep) r_ok = drain_bytes(S(fd_), *tls_, tls_rx_, rh.bytes - keep, err);
            err = "ink remote stage (worker): " + msg;
            if (!r_ok || rh.a != 1) break_();
            return false;
        }
        if (rh.type != (uint32_t) InkStageMsg::RestoreCkptOk || rh.bytes != 0) {
            err = "ink remote stage: unexpected reply to RestoreCkpt";
            break_();
            return false;
        }
        ok_out = (rh.a != 0);
    }
    stats_.ckpts += 1;
    return true;
}

bool InkStageClient::ensure_kv_cap(int need_tokens, bool& ok_out, int& cap_out, std::string& err) {
    ok_out = false;
    cap_out = 0;
    if (!connected()) {
        err = "ink remote stage: not connected";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(send_mu_);
        if (!send_simple(S(fd_), *tls_, tls_tx_, InkStageMsg::EnsureKvCap, need_tokens, 0, 0, nullptr, 0, err)) {
            break_();
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> lk(recv_mu_);
        InkStageHeader rh;
        if (!recv_header(S(fd_), *tls_, tls_rx_, rh, err)) {
            break_();
            return false;
        }
        if (rh.type == (uint32_t) InkStageMsg::Error) {
            const size_t keep = (size_t) std::min<uint64_t>(rh.bytes, 4096);
            std::string msg(keep, '\0');
            bool r_ok = true;
            if (keep > 0) r_ok = recv_all(S(fd_), *tls_, tls_rx_, msg.data(), keep, err);
            if (r_ok && rh.bytes > keep) r_ok = drain_bytes(S(fd_), *tls_, tls_rx_, rh.bytes - keep, err);
            err = "ink remote stage (worker): " + msg;
            if (!r_ok || rh.a != 1) break_();
            return false;
        }
        if (rh.type != (uint32_t) InkStageMsg::EnsureKvCapOk || rh.bytes != 0) {
            err = "ink remote stage: unexpected reply to EnsureKvCap";
            break_();
            return false;
        }
        ok_out = (rh.a != 0);
        cap_out = (int) rh.b;
    }
    return true;
}

bool InkStageClient::ping(std::string& err) {
    if (!connected()) {
        err = "ink remote stage: not connected";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(send_mu_);
        if (!send_simple(S(fd_), *tls_, tls_tx_, InkStageMsg::Ping, 0, 0, 0, nullptr, 0, err)) {
            break_();
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> lk(recv_mu_);
        InkStageHeader rh;
        if (!recv_header(S(fd_), *tls_, tls_rx_, rh, err)) {
            break_();
            return false;
        }
        if (rh.type != (uint32_t) InkStageMsg::PingOk || rh.bytes != 0) {
            err = "ink remote stage: unexpected reply to Ping";
            break_();
            return false;
        }
    }
    return true;
}

// ---- Worker server (serve_ink_stage) ----

namespace {

struct WorkerInMsg {
    InkStageMsg type = InkStageMsg::Ping;
    int M = 0;
    int mode = 0;
    int slot0 = 0;
    int p0 = 0;
    int max_pos_hint = 0;
    bool want_taps = false;
    int in_vecs = 0;
    int pf_slot = -1;       // 0 or 1 for Prefill
    int64_t a = 0, b = 0, c = 0;
    std::vector<int32_t> slots_arr;
    std::vector<int32_t> pos_arr;
    double decode_ms = 0.0;
};

struct WorkerOutMsg {
    int pf_slot = 0;
    int M = 0;
    int out_vecs = 0;
    int n_taps = 0;
    int64_t worker_us = 0;
};

bool serve_one_connection(sock_t fd, const std::string& peer_str, std::shared_ptr<TlsCredentials> cred,
                          const InkStageHandlers& h, const InkStageBuffers& buf, InkStageStats& stats,
                          const std::atomic<bool>* stop) {
    tune_socket(fd);
    set_timeout(fd, SO_RCVTIMEO, 10);

    TlsSession tls(cred, false);
    std::vector<char> rx, tx;
    std::string err;

    auto wait_stop = [&](std::string& werr) -> bool {
        if (stop != nullptr && stop->load()) {
            werr = "stopped";
            return false;
        }
        return true;
    };

    bool refused = false;
    if (!tls_handshake(fd, tls, rx, wait_stop, refused, err)) {
        std::fprintf(stderr, "strata ink stage worker: %s TLS handshake failed: %s\n", peer_str.c_str(), err.c_str());
        if (refused) close_after_refusal(fd, stop);
        return false;
    }

    InkStageHeader hh;
    if (!recv_header(fd, tls, rx, hh, err, wait_stop)) {
        std::fprintf(stderr, "strata ink stage worker: %s hello read failed: %s\n", peer_str.c_str(), err.c_str());
        return false;
    }
    if (hh.type != (uint32_t) InkStageMsg::Hello || hh.bytes != sizeof(InkStageHello)) {
        std::string em = "expected Hello";
        (void) send_simple(fd, tls, tx, InkStageMsg::Error, 0, 0, 0, em.data(), em.size(), err);
        close_after_refusal(fd, stop);
        return false;
    }
    InkStageHello main_h{}, mine_h{};
    if (!recv_all(fd, tls, rx, &main_h, sizeof main_h, err, wait_stop)) {
        return false;
    }
    std::string herr;
    if (!h.hello || !h.hello(main_h, mine_h, herr) || !ink_hello_matches(main_h, mine_h, herr)) {
        std::fprintf(stderr, "strata ink stage worker: refused %s (%s): %s\n",
                     peer_str.c_str(), tls.peer().c_str(), herr.c_str());
        (void) send_simple(fd, tls, tx, InkStageMsg::Error, 0, 0, 0, herr.data(), herr.size(), err);
        close_after_refusal(fd, stop);
        return false;
    }
    if (!send_simple(fd, tls, tx, InkStageMsg::HelloOk, 0, 0, 0, &mine_h, sizeof mine_h, err)) {
        return false;
    }

    const StageRows rows_fmt = stage_rows_agreed(main_h.row_formats, mine_h.row_formats);
    const int hidden = buf.hidden;
    set_timeout(fd, SO_RCVTIMEO, 0);
    std::fprintf(stderr, "strata ink stage worker: connected %s (%s), layers [%d,%d), rows=%s\n",
                 peer_str.c_str(), tls.peer().c_str(), mine_h.stage_begin, mine_h.stage_end,
                 stage_rows_name(rows_fmt));

    // Shared state for 3-stage pipeline: reader thread -> serve thread (GPU) -> reply thread (PrefillOk)
    std::mutex in_mu, out_mu;
    std::condition_variable in_cv, out_cv;
    std::deque<WorkerInMsg> in_q;
    bool pf_in_busy[2] = {false, false};
    bool step_in_busy = false;
    bool reader_done = false;
    std::string reader_err;

    std::deque<WorkerOutMsg> out_q;
    bool pf_out_busy[2] = {false, false};
    bool reply_stop = false;
    bool reply_failed = false;
    std::string reply_err;

    std::atomic<bool> conn_abort{false};

    // Persistent reply thread: drains PrefillOk replies from pf_out[0..1] concurrently with GPU compute.
    std::vector<char> reply_tx;
    std::vector<unsigned char> reply_enc;
    std::thread reply_thr([&]() {
        for (;;) {
            WorkerOutMsg om{};
            {
                std::unique_lock<std::mutex> lk(out_mu);
                out_cv.wait(lk, [&] { return !out_q.empty() || reply_stop; });
                if (out_q.empty() && reply_stop) break;
                om = out_q.front();
                out_q.pop_front();
            }
            const size_t n_rows = (size_t) (om.out_vecs + om.n_taps) * (size_t) om.M;
            const size_t rbytes = stage_rows_bytes(rows_fmt, n_rows, (size_t) hidden);
            InkStageHeader rh;
            rh.type = (uint32_t) InkStageMsg::PrefillOk;
            rh.a = om.worker_us;
            rh.b = (int64_t) (om.out_vecs & 0xff) | ((int64_t) (om.n_taps & 0xff) << 8);
            rh.c = 0;
            rh.bytes = rbytes;
            double enc_ms = 0.0;
            std::string serr;
            Sealer out(fd, tls, reply_tx);
            const bool ok = out.put(&rh, sizeof rh, serr) &&
                            send_rows(out, rows_fmt, buf.pf_out[om.pf_slot], n_rows, (size_t) hidden, reply_enc, enc_ms, serr) &&
                            out.end(serr);
            {
                std::lock_guard<std::mutex> lk(out_mu);
                pf_out_busy[om.pf_slot] = false;
                if (ok) {
                    stats.bytes_out += sizeof rh + rh.bytes;
                    stats.ms_encode += enc_ms;
                } else {
                    reply_failed = true;
                    reply_err = serr;
                    conn_abort.store(true);
                    sock_shutdown_both(fd);
                }
            }
            out_cv.notify_all();
            if (ok && remote_timing() && rows_fmt != StageRows::F32) {
                std::fprintf(stderr, "strata stage worker: chunk T=%d: its rows to %s in %.1f ms\n",
                             om.M, stage_rows_name(rows_fmt), enc_ms);
            }
            if (!ok) break;
        }
    });

    // Reader thread: reads incoming messages and pre-fills pf_in[0..1] while GPU computes previous chunk.
    std::vector<unsigned char> rx_dec;
    std::thread reader_thr([&]() {
        int next_pf = 0;
        std::string rerr;
        while (!conn_abort.load() && (stop == nullptr || !stop->load())) {
            // Poll briefly so `stop` or `conn_abort` wakes the reader cleanly.
            if (!tls.buffered()) {
                poll_fd p{};
                p.fd = fd;
                p.events = POLLIN;
                const int pr = sock_poll(&p, 1, 200);
                if (pr == 0) continue;
                if (pr < 0) {
                    if (sock_eintr(sock_errno())) continue;
                    rerr = "poll failed: " + sock_errstr(sock_errno());
                    break;
                }
            }
            InkStageHeader mh;
            if (!recv_header(fd, tls, rx, mh, rerr)) break;
            const auto mt = (InkStageMsg) mh.type;
            WorkerInMsg msg;
            msg.type = mt;
            msg.a = mh.a;
            msg.b = mh.b;
            msg.c = mh.c;

            if (mt == InkStageMsg::Step) {
                msg.M = (int) mh.a;
                msg.mode = (int) (mh.b & 0xff);
                msg.slot0 = (int) ((mh.b >> 8) & 0xff);
                msg.want_taps = ((mh.b >> 16) & 1) != 0;
                msg.in_vecs = (int) ((mh.b >> 24) & 0xff);
                msg.p0 = (int) mh.c;
                if (msg.M <= 0 || msg.M > buf.max_batch || msg.in_vecs <= 0 ||
                    (size_t) msg.in_vecs * (size_t) msg.M * (size_t) hidden > buf.step_in_floats) {
                    rerr = "Step exceeds worker buffer capacity (M=" + std::to_string(msg.M) + ")";
                    break;
                }
                const size_t meta_bytes = (msg.mode == 1) ? ((size_t) msg.M * 2 * sizeof(int32_t)) : 0;
                const size_t n_rows = (size_t) msg.in_vecs * (size_t) msg.M;
                const size_t row_bytes = stage_rows_bytes(rows_fmt, n_rows, (size_t) hidden);
                if (mh.bytes != meta_bytes + row_bytes) {
                    rerr = "Step payload size mismatch";
                    break;
                }
                if (msg.mode == 1) {
                    msg.slots_arr.resize((size_t) msg.M);
                    msg.pos_arr.resize((size_t) msg.M);
                    if (!recv_all(fd, tls, rx, msg.slots_arr.data(), (size_t) msg.M * sizeof(int32_t), rerr) ||
                        !recv_all(fd, tls, rx, msg.pos_arr.data(), (size_t) msg.M * sizeof(int32_t), rerr)) {
                        break;
                    }
                }
                {
                    std::unique_lock<std::mutex> lk(in_mu);
                    in_cv.wait(lk, [&] { return !step_in_busy || conn_abort.load(); });
                    if (conn_abort.load()) break;
                    step_in_busy = true;
                }
                if (!recv_rows(fd, tls, rx, rows_fmt, buf.step_in, n_rows, (size_t) hidden, rx_dec, msg.decode_ms, rerr)) {
                    break;
                }
            } else if (mt == InkStageMsg::Prefill) {
                msg.M = (int) mh.a;
                msg.mode = 0;
                msg.slot0 = (int) ((mh.b >> 8) & 0xff);
                msg.want_taps = ((mh.b >> 16) & 1) != 0;
                msg.in_vecs = (int) ((mh.b >> 24) & 0xff);
                msg.p0 = (int) (uint32_t) (mh.c & 0xffffffffull);
                msg.max_pos_hint = (int) (uint32_t) ((uint64_t) mh.c >> 32);
                if (msg.M <= 0 || msg.M > buf.max_batch || msg.in_vecs <= 0 ||
                    (size_t) msg.in_vecs * (size_t) msg.M * (size_t) hidden > buf.pf_in_floats) {
                    rerr = "Prefill exceeds worker buffer capacity (M=" + std::to_string(msg.M) + ")";
                    break;
                }
                const size_t n_rows = (size_t) msg.in_vecs * (size_t) msg.M;
                const size_t row_bytes = stage_rows_bytes(rows_fmt, n_rows, (size_t) hidden);
                if (mh.bytes != row_bytes) {
                    rerr = "Prefill payload size mismatch";
                    break;
                }
                const int s = next_pf;
                next_pf ^= 1;
                {
                    std::unique_lock<std::mutex> lk(in_mu);
                    in_cv.wait(lk, [&] { return !pf_in_busy[s] || conn_abort.load(); });
                    if (conn_abort.load()) break;
                    pf_in_busy[s] = true;
                }
                msg.pf_slot = s;
                if (!recv_rows(fd, tls, rx, rows_fmt, buf.pf_in[s], n_rows, (size_t) hidden, rx_dec, msg.decode_ms, rerr)) {
                    break;
                }
            } else {
                if (mh.bytes > 0) {
                    if (!drain_bytes(fd, tls, rx, mh.bytes, rerr)) break;
                }
            }

            {
                std::lock_guard<std::mutex> lk(in_mu);
                stats.bytes_in += sizeof mh + mh.bytes;
                stats.ms_decode += msg.decode_ms;
                in_q.push_back(std::move(msg));
            }
            in_cv.notify_all();
        }
        {
            std::lock_guard<std::mutex> lk(in_mu);
            reader_done = true;
            reader_err = rerr;
        }
        in_cv.notify_all();
    });

    auto drain_async_replies = [&]() -> bool {
        std::unique_lock<std::mutex> lk(out_mu);
        out_cv.wait(lk, [&] { return reply_failed || (out_q.empty() && !pf_out_busy[0] && !pf_out_busy[1]); });
        return !reply_failed;
    };
    auto is_recoverable_err = [](const std::string& s) -> bool {
        return s.rfind("KV_CAP_EXCEEDED:", 0) == 0;
    };
    auto abort_conn = [&]() {
        {
            std::lock_guard<std::mutex> ilk(in_mu);
            conn_abort.store(true);
        }
        in_cv.notify_all();
    };

    // Serving thread (CUDA context thread)
    int next_pf_out = 0;
    std::vector<unsigned char> direct_enc;
    for (;;) {
        WorkerInMsg msg;
        {
            std::unique_lock<std::mutex> lk(in_mu);
            in_cv.wait(lk, [&] { return !in_q.empty() || reader_done || conn_abort.load(); });
            if (in_q.empty()) break;
            msg = std::move(in_q.front());
            in_q.pop_front();
        }

        if (msg.type == InkStageMsg::Prefill) {
            const int out_s = next_pf_out;
            next_pf_out ^= 1;
            {
                std::unique_lock<std::mutex> lk(out_mu);
                out_cv.wait(lk, [&] { return !pf_out_busy[out_s] || reply_failed; });
                if (reply_failed) {
                    std::lock_guard<std::mutex> ilk(in_mu);
                    pf_in_busy[msg.pf_slot] = false;
                    in_cv.notify_all();
                    break;
                }
                pf_out_busy[out_s] = true;
            }
            const Clock::time_point t0 = Clock::now();
            int out_vecs = 0, n_taps = 0;
            std::string serr;
            const bool ok = h.prefill && h.prefill(msg.M, msg.slot0, msg.p0, msg.max_pos_hint, msg.want_taps,
                                                   buf.pf_in[msg.pf_slot], msg.in_vecs,
                                                   buf.pf_out[out_s], out_vecs, n_taps, serr);
            const double wk_ms = ms_since(t0);
            const int64_t wk_us = (int64_t) (wk_ms * 1000.0 + 0.5);
            {
                std::lock_guard<std::mutex> ilk(in_mu);
                pf_in_busy[msg.pf_slot] = false;
            }
            in_cv.notify_all();

            if (!ok) {
                {
                    std::lock_guard<std::mutex> olk(out_mu);
                    pf_out_busy[out_s] = false;
                }
                out_cv.notify_all();
                const bool drained = drain_async_replies();
                const bool recov = drained && is_recoverable_err(serr);
                std::string te;
                const bool sent_err = send_simple(fd, tls, tx, InkStageMsg::Error, recov ? 1 : 0, 0, 0,
                                                  serr.data(), serr.size(), te);
                if (recov && sent_err) continue;
                abort_conn();
                break;
            }
            stats.prefills += 1;
            stats.ms_prefill_worker += wk_ms;
            if (remote_timing()) {
                std::fprintf(stderr, "strata stage worker: chunk T=%d at %d: read in %.1f ms (decode %.1f ms)\n",
                             msg.M, msg.p0, wk_ms, msg.decode_ms);
            }
            {
                std::lock_guard<std::mutex> olk(out_mu);
                out_q.push_back(WorkerOutMsg{out_s, msg.M, out_vecs, n_taps, wk_us});
            }
            out_cv.notify_all();
            continue;
        }

        // Synchronous messages: ensure any in-flight async prefill replies have finished sending first.
        if (!drain_async_replies()) {
            if (msg.type == InkStageMsg::Step) {
                std::lock_guard<std::mutex> ilk(in_mu);
                step_in_busy = false;
                in_cv.notify_all();
            }
            break;
        }

        if (msg.type == InkStageMsg::Step) {
            const Clock::time_point t0 = Clock::now();
            int out_vecs = 0, n_taps = 0;
            std::string serr;
            const bool ok = h.step && h.step(msg.M, msg.mode, msg.slot0, msg.p0, msg.want_taps,
                                             msg.mode == 1 ? msg.slots_arr.data() : nullptr,
                                             msg.mode == 1 ? msg.pos_arr.data() : nullptr,
                                             buf.step_in, msg.in_vecs,
                                             buf.step_out, out_vecs, n_taps, serr);
            const double wk_ms = ms_since(t0);
            const int64_t wk_us = (int64_t) (wk_ms * 1000.0 + 0.5);
            {
                std::lock_guard<std::mutex> ilk(in_mu);
                step_in_busy = false;
            }
            in_cv.notify_all();

            if (!ok) {
                const bool recov = is_recoverable_err(serr);
                std::string te;
                const bool sent_err = send_simple(fd, tls, tx, InkStageMsg::Error, recov ? 1 : 0, 0, 0,
                                                  serr.data(), serr.size(), te);
                if (recov && sent_err) continue;
                abort_conn();
                break;
            }
            const size_t n_rows = (size_t) (out_vecs + n_taps) * (size_t) msg.M;
            const size_t rbytes = stage_rows_bytes(rows_fmt, n_rows, (size_t) hidden);
            InkStageHeader rh;
            rh.type = (uint32_t) InkStageMsg::StepOk;
            rh.a = wk_us;
            rh.b = (int64_t) (out_vecs & 0xff) | ((int64_t) (n_taps & 0xff) << 8);
            rh.c = 0;
            rh.bytes = rbytes;
            double enc_ms = 0.0;
            std::string te;
            Sealer out(fd, tls, tx);
            if (!out.put(&rh, sizeof rh, te) ||
                !send_rows(out, rows_fmt, buf.step_out, n_rows, (size_t) hidden, direct_enc, enc_ms, te) ||
                !out.end(te)) {
                abort_conn();
                break;
            }
            stats.steps += 1;
            stats.ms_step_worker += wk_ms;
            stats.bytes_out += sizeof rh + rh.bytes;
            stats.ms_encode += enc_ms;
            if (remote_timing() && (stats.steps % 64 == 0)) {
                std::fprintf(stderr, "strata stage worker: windows: own layers %.2f ms (n=%llu)\n",
                             stats.ms_step_worker / (double) stats.steps, (unsigned long long) stats.steps);
            }
        } else if (msg.type == InkStageMsg::ResetSlot) {
            std::string serr, te;
            const bool ok = !h.reset_slot || h.reset_slot((int) msg.a, serr);
            if (!ok) {
                (void) send_simple(fd, tls, tx, InkStageMsg::Error, 0, 0, 0, serr.data(), serr.size(), te);
                abort_conn();
                break;
            }
            if (!send_simple(fd, tls, tx, InkStageMsg::ResetSlotOk, 0, 0, 0, nullptr, 0, te)) {
                abort_conn();
                break;
            }
            stats.resets += 1;
        } else if (msg.type == InkStageMsg::SaveCkpt) {
            bool saved = false;
            std::string serr, te;
            const bool ok = h.save_ckpt ? h.save_ckpt((int) msg.a, (int) msg.b, msg.c != 0, saved, serr) : true;
            if (!ok) {
                (void) send_simple(fd, tls, tx, InkStageMsg::Error, 0, 0, 0, serr.data(), serr.size(), te);
                abort_conn();
                break;
            }
            if (!send_simple(fd, tls, tx, InkStageMsg::SaveCkptOk, saved ? 1 : 0, 0, 0, nullptr, 0, te)) {
                abort_conn();
                break;
            }
            stats.ckpts += 1;
        } else if (msg.type == InkStageMsg::RestoreCkpt) {
            bool restored = false;
            std::string serr, te;
            const bool ok = h.restore_ckpt ? h.restore_ckpt((int) msg.a, (int) msg.b, msg.c != 0, restored, serr) : true;
            if (!ok) {
                (void) send_simple(fd, tls, tx, InkStageMsg::Error, 0, 0, 0, serr.data(), serr.size(), te);
                abort_conn();
                break;
            }
            if (!send_simple(fd, tls, tx, InkStageMsg::RestoreCkptOk, restored ? 1 : 0, 0, 0, nullptr, 0, te)) {
                abort_conn();
                break;
            }
            stats.ckpts += 1;
        } else if (msg.type == InkStageMsg::EnsureKvCap) {
            bool cap_ok = true;
            int cap_now = (int) msg.a;
            std::string serr, te;
            const bool ok = h.ensure_kv_cap ? h.ensure_kv_cap((int) msg.a, cap_ok, cap_now, serr) : true;
            if (!ok) {
                (void) send_simple(fd, tls, tx, InkStageMsg::Error, 0, 0, 0, serr.data(), serr.size(), te);
                abort_conn();
                break;
            }
            if (!send_simple(fd, tls, tx, InkStageMsg::EnsureKvCapOk, cap_ok ? 1 : 0, cap_now, 0, nullptr, 0, te)) {
                abort_conn();
                break;
            }
        } else if (msg.type == InkStageMsg::Ping) {
            std::string te;
            if (!send_simple(fd, tls, tx, InkStageMsg::PingOk, 0, 0, 0, nullptr, 0, te)) {
                abort_conn();
                break;
            }
        } else {
            std::string serr = "unknown InkStageMsg type " + std::to_string((uint32_t) msg.type);
            std::string te;
            (void) send_simple(fd, tls, tx, InkStageMsg::Error, 0, 0, 0, serr.data(), serr.size(), te);
            abort_conn();
            break;
        }
    }

    // Tear down reader and reply threads cleanly
    abort_conn();
    sock_shutdown_both(fd);
    {
        std::lock_guard<std::mutex> olk(out_mu);
        reply_stop = true;
    }
    out_cv.notify_all();
    if (reader_thr.joinable()) reader_thr.join();
    if (reply_thr.joinable()) reply_thr.join();

    std::fprintf(stderr, "strata ink stage worker: disconnected %s%s%s\n",
                 peer_str.c_str(), reader_err.empty() ? "" : " (",
                 reader_err.empty() ? "" : (reader_err + ")").c_str());
    if (h.disconnected) h.disconnected();
    return true;
}

}  // namespace

int serve_ink_stage(const std::string& bind_addr, int port,
                    std::shared_ptr<TlsCredentials> cred,
                    const InkStageHandlers& h, const InkStageBuffers& buf,
                    InkStageStats& stats, const std::atomic<bool>* stop,
                    std::atomic<int>* bound_port_out) {
    if (!net_init()) {
        std::fprintf(stderr, "strata ink stage worker: socket init failed\n");
        return 1;
    }
    if (cred == nullptr) {
        std::fprintf(stderr, "strata ink stage worker: TLS credentials are required (set STRATA_STAGE_TLS or --stage-tls-dir)\n");
        return 1;
    }

    struct addrinfo hints{};
    hints.ai_family = bind_addr.empty() ? AF_INET6 : AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    struct addrinfo* res = nullptr;
    const std::string port_str = std::to_string(port);
    int grc = getaddrinfo(bind_addr.empty() ? nullptr : bind_addr.c_str(), port_str.c_str(), &hints, &res);
    if ((grc != 0 || res == nullptr) && bind_addr.empty()) {
        hints.ai_family = AF_INET;
        grc = getaddrinfo(nullptr, port_str.c_str(), &hints, &res);
    }
    if (grc != 0 || res == nullptr) {
        std::fprintf(stderr, "strata ink stage worker: cannot resolve bind %s:%d: %s\n",
                     bind_addr.c_str(), port, gai_err(grc));
        return 1;
    }

    sock_t lfd = kNoSock;
    int last_err = 0;
    for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        sock_t s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == kNoSock) {
            last_err = sock_errno();
            continue;
        }
        set_opt<int>(s, SOL_SOCKET, kListenOpt, 1);
        if (ai->ai_family == AF_INET6 && bind_addr.empty()) {
            set_opt<int>(s, IPPROTO_IPV6, IPV6_V6ONLY, 0);
        }
        if (::bind(s, ai->ai_addr, (sock_len) ai->ai_addrlen) == 0 && ::listen(s, 4) == 0) {
            lfd = s;
            break;
        }
        last_err = sock_errno();
        sock_close(s);
    }
    freeaddrinfo(res);
    if (lfd == kNoSock) {
        std::fprintf(stderr, "strata ink stage worker: listen on %s:%d failed: %s\n",
                     bind_addr.empty() ? "*" : bind_addr.c_str(), port, sock_errstr(last_err).c_str());
        return 1;
    }

    int bound_port = port;
    {
        struct sockaddr_storage ss{};
        sock_len sl = sizeof ss;
        if (getsockname(lfd, (struct sockaddr*) &ss, &sl) == 0) {
            if (ss.ss_family == AF_INET) bound_port = ntohs(((struct sockaddr_in*) &ss)->sin_port);
            else if (ss.ss_family == AF_INET6) bound_port = ntohs(((struct sockaddr_in6*) &ss)->sin6_port);
        }
    }
    if (bound_port_out != nullptr) bound_port_out->store(bound_port);
    std::fprintf(stderr, "strata ink stage worker: listening on %s:%d (TLS %s, %d pinned cert(s))\n",
                 bind_addr.empty() ? "*" : bind_addr.c_str(), bound_port,
                 stage_tls_short(cred->fingerprint()).c_str(), cred->accepted());
    std::fflush(stderr);

    while (stop == nullptr || !stop->load()) {
        poll_fd p{};
        p.fd = lfd;
        p.events = POLLIN;
        const int pr = sock_poll(&p, 1, 200);
        if (pr == 0) continue;
        if (pr < 0) {
            if (sock_eintr(sock_errno())) continue;
            break;
        }
        struct sockaddr_storage ss{};
        sock_len sl = sizeof ss;
        sock_t cfd = ::accept(lfd, (struct sockaddr*) &ss, &sl);
        if (cfd == kNoSock) {
            if (sock_eintr(sock_errno())) continue;
            continue;
        }
        serve_one_connection(cfd, peer_addr_str(ss), cred, h, buf, stats, stop);
        sock_close(cfd);
    }

    sock_close(lfd);
    return 0;
}

}  // namespace strata::net
