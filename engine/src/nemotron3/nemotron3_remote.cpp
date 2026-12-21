// engine/src/nemotron3/nemotron3_remote.cpp - Lossless FP32 remote-stage client/worker for strata-nemotron3.
#include "nemotron3_remote.hpp"

#ifdef STRATA_HAVE_OPENSSL
#include "strata/net/stage_tls.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
static constexpr sock_t kBadSock = INVALID_SOCKET;
static void close_sock(sock_t s) { if (s != kBadSock) closesocket(s); }
static int last_sock_err() { return WSAGetLastError(); }
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <poll.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
using sock_t = int;
static constexpr sock_t kBadSock = -1;
static void close_sock(sock_t s) { if (s >= 0) ::close(s); }
static int last_sock_err() { return errno; }
#endif

namespace strata::nemotron3 {

namespace {

constexpr uint32_t kMagic = 0x4E335354u;  // "N3ST"
constexpr uint32_t kVersion = 1u;

enum class Op : uint32_t {
    Hello = 1,
    HelloAck = 2,
    Step = 3,
    StepOk = 4,
    Reset = 5,
    SaveCkpt = 6,
    RestoreCkpt = 7,
    Ok = 8,
    Err = 9,
};

struct WireHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t op;
    uint32_t flags;
    uint64_t payload_bytes;
};

struct StepReqMeta {
    int64_t pos0;
    uint32_t count;
    uint32_t flags;
};

struct CkptMeta {
    uint64_t id;
};

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void rearm_quickack(sock_t fd) {
#if defined(__linux__) && defined(TCP_QUICKACK)
    int one = 1;
    (void) setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#else
    (void) fd;
#endif
}

void tune_socket(sock_t fd) {
    int one = 1;
    (void) setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
    (void) setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, reinterpret_cast<const char*>(&one), sizeof(one));
#if defined(SO_NOSIGPIPE)
    (void) setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    int buf = 8 << 20;
    (void) setsockopt(fd, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&buf), sizeof(buf));
    (void) setsockopt(fd, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&buf), sizeof(buf));
    int timeout_ms = 300000;
    if (const char* tv = std::getenv("STRATA_REMOTE_TIMEOUT_MS")) {
        int parsed = std::atoi(tv);
        if (parsed >= 0) timeout_ms = parsed;
    }
    if (timeout_ms > 0) {
#if defined(_WIN32)
        DWORD ms = (DWORD) timeout_ms;
        (void) setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms));
        (void) setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms));
#else
        timeval tv{};
        tv.tv_sec = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;
        (void) setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void) setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
    }
#if defined(__linux__) && defined(SO_BUSY_POLL)
    if (const char* bp = std::getenv("STRATA_REMOTE_BUSY_POLL")) {
        int us = std::atoi(bp);
        if (us > 0) (void) setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &us, sizeof(us));
    }
#endif
    rearm_quickack(fd);
}

bool raw_send_all(sock_t fd, const void* p, size_t n, std::string& err) {
    const char* c = static_cast<const char*>(p);
    while (n > 0) {
#if defined(_WIN32)
        int k = (int) std::min<size_t>(n, 1u << 24);
        int w = ::send(fd, c, k, 0);
#else
#if defined(MSG_NOSIGNAL)
        ssize_t w = ::send(fd, c, n, MSG_NOSIGNAL);
#else
        ssize_t w = ::send(fd, c, n, 0);
#endif
#endif
        if (w < 0) {
#if !defined(_WIN32)
            if (errno == EINTR) continue;
#endif
            err = "nemotron3 remote: send failed (errno=" + std::to_string(last_sock_err()) + ")";
            return false;
        }
        if (w == 0) {
            err = "nemotron3 remote: peer closed during send";
            return false;
        }
        c += w;
        n -= (size_t) w;
    }
    return true;
}

bool raw_recv_all(sock_t fd, void* p, size_t n, std::string& err) {
    char* c = static_cast<char*>(p);
    while (n > 0) {
#if defined(_WIN32)
        int k = (int) std::min<size_t>(n, 1u << 24);
        int r = ::recv(fd, c, k, 0);
#else
        ssize_t r = ::recv(fd, c, n, 0);
#endif
        if (r < 0) {
#if !defined(_WIN32)
            if (errno == EINTR) continue;
#endif
            err = "nemotron3 remote: recv failed (errno=" + std::to_string(last_sock_err()) + ")";
            return false;
        }
        if (r == 0) {
            err = "nemotron3 remote: peer closed connection";
            return false;
        }
        rearm_quickack(fd);
        c += r;
        n -= (size_t) r;
    }
    return true;
}

struct Conn {
    sock_t fd = kBadSock;
    bool use_tls = false;
    std::string peer_info = "plain-tcp";
#ifdef STRATA_HAVE_OPENSSL
    std::unique_ptr<strata::net::TlsSession> tls;
    std::vector<char> tx_buf;
    std::vector<char> rx_buf;
#endif

    void close() {
#ifdef STRATA_HAVE_OPENSSL
        tls.reset();
#endif
        if (fd != kBadSock) {
            close_sock(fd);
            fd = kBadSock;
        }
    }

    bool write_all(const void* p, size_t n, std::string& err) {
        if (!use_tls) return raw_send_all(fd, p, n, err);
#ifdef STRATA_HAVE_OPENSSL
        const char* c = static_cast<const char*>(p);
        constexpr size_t kChunk = 256u << 10;
        while (n > 0) {
            size_t k = std::min(n, kChunk);
            tx_buf.clear();
            if (!tls->seal(c, k, tx_buf, err)) {
                err = "nemotron3 remote tls send: " + err;
                return false;
            }
            if (!raw_send_all(fd, tx_buf.data(), tx_buf.size(), err)) return false;
            c += k;
            n -= k;
        }
        return true;
#else
        err = "nemotron3 remote: TLS requested without OpenSSL";
        return false;
#endif
    }

    bool read_all(void* p, size_t n, std::string& err) {
        if (!use_tls) return raw_recv_all(fd, p, n, err);
#ifdef STRATA_HAVE_OPENSSL
        char* c = static_cast<char*>(p);
        if (rx_buf.size() < (256u << 10)) rx_buf.resize(256u << 10);
        while (n > 0) {
            long long got = tls->open(c, n, err);
            if (got > 0) {
                c += got;
                n -= (size_t) got;
                continue;
            }
            if (got == -2) { err = "nemotron3 remote tls: peer closed"; return false; }
            if (got < 0) { err = "nemotron3 remote tls recv: " + err; return false; }
#if defined(_WIN32)
            int r = ::recv(fd, rx_buf.data(), (int) rx_buf.size(), 0);
#else
            ssize_t r = ::recv(fd, rx_buf.data(), rx_buf.size(), 0);
#endif
            if (r < 0) {
#if !defined(_WIN32)
                if (errno == EINTR) continue;
#endif
                err = "nemotron3 remote tls: socket recv failed (errno=" + std::to_string(last_sock_err()) + ")";
                return false;
            }
            if (r == 0) { err = "nemotron3 remote tls: peer closed connection"; return false; }
            rearm_quickack(fd);
            tls->feed(rx_buf.data(), (size_t) r);
        }
        return true;
#else
        err = "nemotron3 remote: TLS requested without OpenSSL";
        return false;
#endif
    }

    bool send_frame(Op op, const void* p1, size_t n1, const void* p2, size_t n2, std::string& err) {
        WireHeader h{kMagic, kVersion, (uint32_t) op, 0u, (uint64_t) (n1 + n2)};
        // Coalesce small frames (e.g. T=1 decode = 10.5 KB) into a single send/TLS record to avoid extra syscalls.
        const size_t total = sizeof(h) + n1 + n2;
        if (total <= (128u << 10)) {
            thread_local std::vector<char> coal;
            coal.resize(total);
            std::memcpy(coal.data(), &h, sizeof(h));
            if (n1) std::memcpy(coal.data() + sizeof(h), p1, n1);
            if (n2) std::memcpy(coal.data() + sizeof(h) + n1, p2, n2);
            return write_all(coal.data(), total, err);
        }
        if (!write_all(&h, sizeof(h), err)) return false;
        if (n1 && !write_all(p1, n1, err)) return false;
        if (n2 && !write_all(p2, n2, err)) return false;
        return true;
    }

    bool recv_header(WireHeader& h, std::string& err) {
        if (!read_all(&h, sizeof(h), err)) return false;
        if (h.magic != kMagic || h.version != kVersion) {
            err = "nemotron3 remote: invalid wire magic/version";
            return false;
        }
        return true;
    }

    bool handshake_tls(bool server, std::string& err) {
#ifdef STRATA_HAVE_OPENSSL
        const std::string dir = strata::net::stage_tls_dir();
        if (dir.empty()) {
            err = "nemotron3 remote: STRATA_STAGE_TLS is not set";
            return false;
        }
        auto cred = strata::net::TlsCredentials::load(dir, err);
        if (!cred) return false;
        tls = std::make_unique<strata::net::TlsSession>(cred, !server);
        if (rx_buf.size() < (64u << 10)) rx_buf.resize(64u << 10);
        while (true) {
            tx_buf.clear();
            auto st = tls->handshake(tx_buf, err);
            if (!tx_buf.empty() && !raw_send_all(fd, tx_buf.data(), tx_buf.size(), err)) return false;
            if (st == strata::net::TlsSession::Step::Done) {
                use_tls = true;
                peer_info = tls->peer();
                return true;
            }
            if (st == strata::net::TlsSession::Step::Failed) {
                err = "nemotron3 remote: TLS handshake failed: " + err;
                return false;
            }
#if defined(_WIN32)
            int r = ::recv(fd, rx_buf.data(), (int) rx_buf.size(), 0);
#else
            ssize_t r = ::recv(fd, rx_buf.data(), rx_buf.size(), 0);
#endif
            if (r <= 0) {
                err = "nemotron3 remote: peer closed during TLS handshake";
                return false;
            }
            rearm_quickack(fd);
            tls->feed(rx_buf.data(), (size_t) r);
        }
#else
        (void) server;
        err = "nemotron3 remote: built without OpenSSL (TLS unavailable)";
        return false;
#endif
    }
};

bool parse_host_port(const std::string& hp, std::string& host, std::string& port) {
    auto pos = hp.rfind(':');
    if (pos == std::string::npos || pos == 0 || pos + 1 >= hp.size()) return false;
    host = hp.substr(0, pos);
    port = hp.substr(pos + 1);
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
        host = host.substr(1, host.size() - 2);
    }
    return true;
}

bool sockets_ready(std::string& err) {
#if defined(_WIN32)
    static const bool ok = [] { WSADATA data{}; return WSAStartup(MAKEWORD(2, 2), &data) == 0; }();
    if (!ok) { err = "nemotron3 remote: WSAStartup failed"; return false; }
#else
    (void) err;
#endif
    return true;
}

bool tls_configured() {
    const char* e = std::getenv("STRATA_STAGE_TLS");
    return e != nullptr && e[0] != '\0';
}

}  // namespace

struct RemoteStageClient::Impl {
    Conn conn;
};

RemoteStageClient::RemoteStageClient() : impl_(std::make_unique<Impl>()) {}
RemoteStageClient::~RemoteStageClient() { close(); }

bool RemoteStageClient::connected() const { return impl_ && impl_->conn.fd != kBadSock; }
std::string RemoteStageClient::peer_desc() const { return impl_ ? impl_->conn.peer_info : ""; }

void RemoteStageClient::close() {
    if (impl_) impl_->conn.close();
}

bool RemoteStageClient::connect(const std::string& host_port, const RemoteStageHello& local_hello,
                                bool allow_plain_tcp, std::string& err) {
    close();
    const bool want_tls = tls_configured();
    if (!want_tls && !allow_plain_tcp) {
        err = "nemotron3 remote: TLS required (set STRATA_STAGE_TLS, or pass --stage-plain-tcp for isolated LAN/loopback)";
        return false;
    }
    std::string host, port;
    if (!parse_host_port(host_port, host, port)) {
        err = "nemotron3 remote: expected HOST:PORT, got '" + host_port + "'";
        return false;
    }
    if (!sockets_ready(err)) return false;
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    int gai = getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        err = "nemotron3 remote: resolve '" + host_port + "' failed";
        return false;
    }
    sock_t fd = kBadSock;
    for (addrinfo* p = res; p; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd == kBadSock) continue;
        if (::connect(fd, p->ai_addr, (int) p->ai_addrlen) == 0) break;
        close_sock(fd);
        fd = kBadSock;
    }
    freeaddrinfo(res);
    if (fd == kBadSock) {
        err = "nemotron3 remote: failed to connect to " + host_port;
        return false;
    }
    tune_socket(fd);
    impl_->conn.fd = fd;
    impl_->conn.use_tls = false;
    impl_->conn.peer_info = host_port + " (plain-tcp)";
    if (want_tls) {
        if (!impl_->conn.handshake_tls(false, err)) {
            close();
            return false;
        }
    }

    local_ = local_hello;
    if (!impl_->conn.send_frame(Op::Hello, &local_hello, sizeof(local_hello), nullptr, 0, err)) {
        close();
        return false;
    }
    WireHeader h{};
    if (!impl_->conn.recv_header(h, err)) {
        close();
        return false;
    }
    if ((Op) h.op == Op::Err) {
        std::string msg((size_t) std::min<uint64_t>(h.payload_bytes, 4096), '\0');
        if (!msg.empty()) (void) impl_->conn.read_all(msg.data(), msg.size(), err);
        err = "nemotron3 remote worker rejected hello: " + msg;
        close();
        return false;
    }
    if ((Op) h.op != Op::HelloAck || h.payload_bytes != sizeof(RemoteStageHello)) {
        err = "nemotron3 remote: bad HelloAck from worker";
        close();
        return false;
    }
    if (!impl_->conn.read_all(&peer_, sizeof(peer_), err)) {
        close();
        return false;
    }
    if (peer_.max_ctx < local_.max_ctx || !peer_.model_hash ||
        peer_.n_layers != local_.n_layers || peer_.n_embd != local_.n_embd ||
        peer_.n_vocab != local_.n_vocab || peer_.layer_begin != local_.layer_end ||
        peer_.layer_end != local_.n_layers || peer_.model_hash != local_.model_hash) {
        err = "nemotron3 remote: worker context/geometry/model mismatch";
        close();
        return false;
    }
    return true;
}

bool RemoteStageClient::step(int64_t pos0, int64_t count, float* h_inout, std::string& err, bool single_step) {
    if (!connected()) { err = "nemotron3 remote: not connected"; return false; }
    const double t0 = now_ms();
    StepReqMeta meta{pos0, (uint32_t) count, single_step ? 1u : 0u};
    const size_t bytes = (size_t) count * (size_t) local_.n_embd * sizeof(float);
    if (!impl_->conn.send_frame(Op::Step, &meta, sizeof(meta), h_inout, bytes, err)) return false;
    WireHeader h{};
    if (!impl_->conn.recv_header(h, err)) return false;
    if ((Op) h.op == Op::Err) {
        std::string msg((size_t) std::min<uint64_t>(h.payload_bytes, 4096), '\0');
        if (!msg.empty()) (void) impl_->conn.read_all(msg.data(), msg.size(), err);
        err = "nemotron3 remote worker step error: " + msg;
        return false;
    }
    if ((Op) h.op != Op::StepOk || h.payload_bytes != bytes) {
        err = "nemotron3 remote: unexpected StepOk payload size";
        return false;
    }
    if (!impl_->conn.read_all(h_inout, bytes, err)) return false;
    stats_.steps++;
    stats_.tokens += (uint64_t) count;
    stats_.wire_ms += (now_ms() - t0);
    return true;
}

bool RemoteStageClient::reset(std::string& err) {
    if (!connected()) { err = "nemotron3 remote: not connected"; return false; }
    if (!impl_->conn.send_frame(Op::Reset, nullptr, 0, nullptr, 0, err)) return false;
    WireHeader h{};
    if (!impl_->conn.recv_header(h, err)) return false;
    if ((Op) h.op != Op::Ok) { err = "nemotron3 remote: reset failed"; return false; }
    return true;
}

bool RemoteStageClient::save_ckpt(uint64_t ckpt_id, std::string& err) {
    if (!connected()) { err = "nemotron3 remote: not connected"; return false; }
    CkptMeta m{ckpt_id};
    if (!impl_->conn.send_frame(Op::SaveCkpt, &m, sizeof(m), nullptr, 0, err)) return false;
    WireHeader h{};
    if (!impl_->conn.recv_header(h, err)) return false;
    return (Op) h.op == Op::Ok;
}

bool RemoteStageClient::restore_ckpt(uint64_t ckpt_id, std::string& err) {
    if (!connected()) { err = "nemotron3 remote: not connected"; return false; }
    CkptMeta m{ckpt_id};
    if (!impl_->conn.send_frame(Op::RestoreCkpt, &m, sizeof(m), nullptr, 0, err)) return false;
    WireHeader h{};
    if (!impl_->conn.recv_header(h, err)) return false;
    return (Op) h.op == Op::Ok;
}

int run_remote_stage_worker(const std::string& bind_addr, int port,
                            const RemoteStageHello& local_hello,
                            bool allow_plain_tcp,
                            const RemoteWorkerCallbacks& cbs,
                            std::string& err) {
    const bool want_tls = tls_configured();
    if (!want_tls && !allow_plain_tcp) {
        err = "nemotron3 stage worker: TLS required (set STRATA_STAGE_TLS, or pass --stage-plain-tcp for isolated LAN/loopback)";
        return 1;
    }
    if (!sockets_ready(err)) return 1;
    sock_t srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == kBadSock) {
        err = "nemotron3 stage worker: socket() failed";
        return 1;
    }
    int one = 1;
    (void) setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t) port);
    if (bind_addr.empty() || bind_addr == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, bind_addr.c_str(), &addr.sin_addr) != 1) {
        close_sock(srv);
        err = "nemotron3 stage worker: invalid --stage-bind address '" + bind_addr + "'";
        return 1;
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_sock(srv);
        err = "nemotron3 stage worker: bind() failed on " + bind_addr + ":" + std::to_string(port);
        return 1;
    }
    if (::listen(srv, 4) != 0) {
        close_sock(srv);
        err = "nemotron3 stage worker: listen() failed";
        return 1;
    }
    std::fprintf(stderr, "nemotron3 stage worker: listening on %s:%d (layers %d..%d, %s, rows fp32)\n",
                 bind_addr.c_str(), port, local_hello.layer_begin, local_hello.layer_end - 1,
                 want_tls ? "TLS 1.3" : "plain-tcp");
    std::fflush(stderr);

    std::vector<float> hbuf;
    while (true) {
        sockaddr_in cli_addr{};
#if defined(_WIN32)
        int cli_len = sizeof(cli_addr);
#else
        socklen_t cli_len = sizeof(cli_addr);
#endif
        sock_t cfd = ::accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cfd == kBadSock) {
#if !defined(_WIN32)
            if (errno == EINTR) continue;
#endif
            break;
        }
        char ipbuf[64] = {0};
        ::inet_ntop(AF_INET, &cli_addr.sin_addr, ipbuf, sizeof(ipbuf));
        tune_socket(cfd);

        Conn conn;
        conn.fd = cfd;
        std::string cerr;
        if (want_tls) {
            if (!conn.handshake_tls(true, cerr)) {
                std::fprintf(stderr, "nemotron3 stage worker: %s TLS failed: %s\n", ipbuf, cerr.c_str());
                conn.close();
                continue;
            }
        }
        WireHeader h{};
        if (!conn.recv_header(h, cerr) || (Op) h.op != Op::Hello || h.payload_bytes != sizeof(RemoteStageHello)) {
            std::fprintf(stderr, "nemotron3 stage worker: %s bad hello (%s)\n", ipbuf, cerr.c_str());
            conn.close();
            continue;
        }
        RemoteStageHello peer{};
        if (!conn.read_all(&peer, sizeof(peer), cerr)) {
            conn.close();
            continue;
        }
        if (peer.max_ctx > local_hello.max_ctx || !peer.model_hash ||
            peer.n_layers != local_hello.n_layers || peer.n_embd != local_hello.n_embd ||
            peer.n_vocab != local_hello.n_vocab || peer.layer_end != local_hello.layer_begin ||
            peer.model_hash != local_hello.model_hash) {
            const std::string bad = "context/layer/model mismatch";
            (void) conn.send_frame(Op::Err, bad.data(), bad.size(), nullptr, 0, cerr);
            std::fprintf(stderr, "nemotron3 stage worker: rejected %s: %s\n", ipbuf, bad.c_str());
            conn.close();
            continue;
        }
        if (!conn.send_frame(Op::HelloAck, &local_hello, sizeof(local_hello), nullptr, 0, cerr)) {
            conn.close();
            continue;
        }
        std::fprintf(stderr, "nemotron3 stage worker: connected %s (%s): serving layers %d..%d, rows fp32\n",
                     ipbuf, conn.peer_info.c_str(), local_hello.layer_begin, local_hello.layer_end - 1);
        std::fflush(stderr);
        if (cbs.on_reset) cbs.on_reset();

        uint64_t steps = 0, toks = 0;
        // The main waits for user input between requests. This protocol has
        // one request in flight at a time, so each new frame starts on the wire.
        // Keep socket timeouts for TLS, HELLO, partial frames and replies.
        for (;;) {
#if defined(_WIN32)
            WSAPOLLFD next{cfd, POLLRDNORM, 0};
            int ready = WSAPoll(&next, 1, -1);
#else
            pollfd next{cfd, POLLIN, 0};
            int ready;
            do { ready = ::poll(&next, 1, -1); } while (ready < 0 && errno == EINTR);
#endif
            if (ready < 0) { cerr = "worker poll failed"; break; }
            if (!conn.recv_header(h, cerr)) break;
            const Op op = (Op) h.op;
            if (op == Op::Step) {
                StepReqMeta meta{};
                if (h.payload_bytes < sizeof(meta)) { cerr = "short Step"; break; }
                if (!conn.read_all(&meta, sizeof(meta), cerr)) break;
                if (!meta.count || meta.pos0 < 0 || meta.pos0 > local_hello.max_ctx - (int64_t) meta.count) {
                    cerr = "Step outside context";
                    (void) conn.send_frame(Op::Err, cerr.data(), cerr.size(), nullptr, 0, cerr);
                    break;
                }
                const size_t floats = (size_t) meta.count * (size_t) local_hello.n_embd;
                const size_t bytes = floats * sizeof(float);
                if (h.payload_bytes != sizeof(meta) + bytes) { cerr = "bad Step bytes"; break; }
                hbuf.resize(floats);
                if (!conn.read_all(hbuf.data(), bytes, cerr)) break;
                std::string serr;
                const bool single_step = (meta.flags & 1u) != 0;
                if (!cbs.on_step(meta.pos0, (int64_t) meta.count, hbuf.data(), single_step, serr)) {
                    (void) conn.send_frame(Op::Err, serr.data(), serr.size(), nullptr, 0, cerr);
                    break;
                }
                if (!conn.send_frame(Op::StepOk, hbuf.data(), bytes, nullptr, 0, cerr)) break;
                steps++;
                toks += meta.count;
            } else if (op == Op::Reset) {
                if (cbs.on_reset) cbs.on_reset();
                if (!conn.send_frame(Op::Ok, nullptr, 0, nullptr, 0, cerr)) break;
            } else if (op == Op::SaveCkpt) {
                CkptMeta m{};
                if (h.payload_bytes != sizeof(m) || !conn.read_all(&m, sizeof(m), cerr)) break;
                bool ok = cbs.on_save_ckpt ? cbs.on_save_ckpt(m.id) : false;
                if (!conn.send_frame(ok ? Op::Ok : Op::Err, nullptr, 0, nullptr, 0, cerr)) break;
            } else if (op == Op::RestoreCkpt) {
                CkptMeta m{};
                if (h.payload_bytes != sizeof(m) || !conn.read_all(&m, sizeof(m), cerr)) break;
                bool ok = cbs.on_restore_ckpt ? cbs.on_restore_ckpt(m.id) : false;
                if (!conn.send_frame(ok ? Op::Ok : Op::Err, nullptr, 0, nullptr, 0, cerr)) break;
            } else {
                cerr = "unknown op";
                break;
            }
        }
        std::fprintf(stderr, "nemotron3 stage worker: disconnected %s after %llu steps (%llu tokens) (%s)\n",
                     ipbuf, (unsigned long long) steps, (unsigned long long) toks, cerr.c_str());
        std::fflush(stderr);
        conn.close();
    }
    close_sock(srv);
    return 0;
}

}  // namespace strata::nemotron3
