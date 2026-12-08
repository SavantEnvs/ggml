// Fuzz ggml's RPC server (src/ggml-rpc/ggml-rpc.cpp, rpc_serve_client) over its real TCP
// transport. A server started with the public ggml_backend_rpc_start_server() (CPU device)
// runs on a background thread on 127.0.0.1; every input is one client session: connect,
// send the input as the client's byte stream (HELLO, then commands such as ALLOC_BUFFER,
// SET_TENSOR, GRAPH_COMPUTE, GET_TENSOR ...), half-close, and drain replies until the server
// closes the connection. The server builds a fresh rpc_server per connection and frees every
// buffer the session allocated when it ends, so no state carries over between inputs.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

static int g_port = 0;

static void noop_log(enum ggml_log_level, const char *, void *) {}

extern "C" int LLVMFuzzerInitialize(int *, char ***) {
    ggml_log_set(noop_log, nullptr);  // set once; the server logs every connection
    // pick a free loopback port
    int s = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a = {};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(a);
    if (s < 0 || bind(s, (sockaddr *) &a, sizeof(a)) != 0 || getsockname(s, (sockaddr *) &a, &len) != 0) {
        perror("fuzz_rpc_server: port probe");
        abort();
    }
    g_port = ntohs(a.sin_port);
    close(s);

    static ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (dev == nullptr) abort();
    static std::string endpoint = "127.0.0.1:" + std::to_string(g_port);
    std::thread([] { ggml_backend_rpc_start_server(endpoint.c_str(), nullptr, 1, 1, &dev); }).detach();

    // wait until the server accepts connections (startup only, not a per-input limit)
    for (int i = 0;; ++i) {
        int c = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in sa = {};
        sa.sin_family = AF_INET;
        sa.sin_port = htons(g_port);
        sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (connect(c, (sockaddr *) &sa, sizeof(sa)) == 0) {
            close(c);  // empty session: the server sees EOF on the HELLO read and returns
            break;
        }
        close(c);
        if (i > 2000) { fprintf(stderr, "fuzz_rpc_server: server did not start\n"); abort(); }
        usleep(5000);
    }
    return 0;
}

// Framing (rpc_serve_client): every message is cmd:u8, size:u64, payload[size] (SET_TENSOR
// streams its payload the same way). The server sizes its receive buffer from `size`
// (recv_msg -> std::vector::resize) and the CPU backend allocates ALLOC_BUFFER's `size`
// (ggml_backend_buft_alloc_buffer); both report failure to the server, which handles it
// (bad_alloc catch / a null buffer), but under ASan an oversized request aborts instead.
// So inputs declaring a payload longer than the input itself (it could never be received)
// or an ALLOC_BUFFER over 256 MiB are rejected.
static bool sizes_ok(const uint8_t * d, size_t n) {
    size_t off = 0;
    while (off < n) {
        const uint8_t cmd = d[off++];
        if (n - off < 8) return true;
        uint64_t sz;
        memcpy(&sz, d + off, 8);
        off += 8;
        if (sz > n - off) return false;
        if (cmd == 0 /* RPC_CMD_ALLOC_BUFFER */ && sz >= 12) {
            uint64_t req;
            memcpy(&req, d + off + 4, 8);
            if (req > (256u << 20)) return false;
        }
        off += sz;
    }
    return true;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    if (!sizes_ok(data, size)) return -1;
    int c = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in sa = {};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(g_port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(c, (sockaddr *) &sa, sizeof(sa)) != 0) {
        perror("fuzz_rpc_server: connect");
        abort();
    }
    int one = 1;
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    // send and drain concurrently so a large reply can never stall the send
    size_t sent = 0;
    bool wr_open = true;
    char buf[65536];
    for (;;) {
        if (wr_open && sent == size) {
            shutdown(c, SHUT_WR);
            wr_open = false;
        }
        struct pollfd p = { c, (short) (POLLIN | (wr_open ? POLLOUT : 0)), 0 };
        if (poll(&p, 1, -1) < 0) break;
        if (p.revents & (POLLIN | POLLHUP | POLLERR)) {
            const ssize_t r = recv(c, buf, sizeof(buf), 0);
            if (r <= 0) break;  // server closed the session
        }
        if (wr_open && (p.revents & POLLOUT)) {
            const ssize_t w = send(c, data + sent, size - sent, MSG_NOSIGNAL);
            if (w < 0) break;  // server closed early (rejected the stream)
            sent += (size_t) w;
        }
    }
    close(c);
    return 0;
}
