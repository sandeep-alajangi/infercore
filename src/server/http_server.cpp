#include "infercore/http_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "infercore/json_min.hpp"

namespace infercore {

namespace {

bool send_all(int fd, const std::string& data) {
    size_t sent = 0;
#ifdef MSG_NOSIGNAL
    constexpr int kFlags = MSG_NOSIGNAL;
#else
    constexpr int kFlags = 0;
#endif
    while (sent < data.size()) {
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, kFlags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

std::string html_escape(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 16);
    for (char c : input) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

std::string build_http_response(int status,
                                std::string_view status_text,
                                std::string_view content_type,
                                const std::string& body) {
    std::ostringstream out;
    out << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n"
        << "Cache-Control: no-store\r\n"
        << "\r\n"
        << body;
    return out.str();
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

}  // namespace

InferzHttpServer::InferzHttpServer(SnapshotProvider snapshot_provider,
                                   CompletionHandler completion_handler,
                                   PerfettoTracer* tracer,
                                   size_t num_workers)
    : snapshot_provider_(std::move(snapshot_provider)),
      completion_handler_(std::move(completion_handler)),
      tracer_(tracer),
      num_workers_(std::max<size_t>(1, num_workers)) {}

InferzHttpServer::~InferzHttpServer() {
    stop();
}

void InferzHttpServer::start(const std::string& host, uint16_t port) {
    if (running_.load(std::memory_order_acquire)) {
        throw std::logic_error("InferzHttpServer already running");
    }

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        throw std::runtime_error("socket() failed: " + std::string(std::strerror(errno)));
    }

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::invalid_argument("Invalid bind host IPv4 address: " + host);
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        const std::string err = std::strerror(errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("bind() failed on " + host + ":" + std::to_string(port) + ": " + err);
    }

    sockaddr_in bound{};
    socklen_t len = sizeof(bound);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound), &len) == 0) {
        bound_port_.store(ntohs(bound.sin_port), std::memory_order_release);
    }

    if (::listen(listen_fd_, 128) != 0) {
        const std::string err = std::strerror(errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("listen() failed: " + err);
    }

    {
        std::lock_guard<std::mutex> lock(conn_mu_);
        workers_stop_ = false;
        conn_queue_.clear();
    }
    workers_.reserve(num_workers_);
    for (size_t i = 0; i < num_workers_; ++i) {
        workers_.emplace_back([this]() { worker_loop(); });
    }

    stop_requested_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    server_thread_ = std::thread([this]() { serve_loop(); });
}

void InferzHttpServer::stop() {
    stop_requested_.store(true, std::memory_order_release);
    if (server_thread_.joinable()) {
        server_thread_.join();
    }
    {
        std::lock_guard<std::mutex> lock(conn_mu_);
        workers_stop_ = true;
    }
    conn_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
    {
        std::lock_guard<std::mutex> lock(conn_mu_);
        while (!conn_queue_.empty()) {
            ::close(conn_queue_.front());
            conn_queue_.pop_front();
        }
    }
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    running_.store(false, std::memory_order_release);
}

void InferzHttpServer::serve_loop() {
    while (!stop_requested_.load(std::memory_order_acquire)) {
        pollfd pfd{};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        const int rc = ::poll(&pfd, 1, 25);
        if (rc <= 0) continue;
        if ((pfd.revents & POLLIN) == 0) continue;

        sockaddr_in client_addr{};
        socklen_t client_len = sizeof(client_addr);
        const int client_fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&client_addr), &client_len);
        if (client_fd < 0) continue;

        {
            std::lock_guard<std::mutex> lock(conn_mu_);
            conn_queue_.push_back(client_fd);
        }
        conn_cv_.notify_one();
    }
}

void InferzHttpServer::worker_loop() {
    while (true) {
        int client_fd = -1;
        {
            std::unique_lock<std::mutex> lock(conn_mu_);
            conn_cv_.wait(lock, [this]() { return workers_stop_ || !conn_queue_.empty(); });
            if (workers_stop_ && conn_queue_.empty()) return;
            client_fd = conn_queue_.front();
            conn_queue_.pop_front();
        }
        handle_client(client_fd);
        ::close(client_fd);
    }
}

void InferzHttpServer::handle_client(int client_fd) {
    // Apply a 2-second recv timeout and disable SIGPIPE on abrupt peer disconnects.
    timeval tv{};
    tv.tv_sec = 2;
    tv.tv_usec = 0;
    ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#ifdef SO_NOSIGPIPE
    int no_sigpipe = 1;
    ::setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));
#endif

    constexpr size_t kMaxHeaderBytes = 64 * 1024;
    constexpr size_t kMaxBodyBytes = 1024 * 1024;  // 1 MiB cap

    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t header_end = std::string::npos;
    size_t content_length = 0;
    bool bad_content_length = false;
    bool payload_too_large = false;

    while (true) {
        const size_t max_allowed =
            (header_end == std::string::npos) ? kMaxHeaderBytes : (header_end + 4 + content_length);
        if (raw.size() >= max_allowed) break;

        const ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));

        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end == std::string::npos) {
                if (raw.size() > kMaxHeaderBytes) break;
                continue;
            }
            const std::string hdr_lower = to_lower_ascii(std::string_view(raw).substr(0, header_end));
            const size_t cl_pos = hdr_lower.find("content-length:");
            if (cl_pos != std::string::npos) {
                size_t val_start = cl_pos + 15;
                while (val_start < hdr_lower.size() &&
                       (hdr_lower[val_start] == ' ' || hdr_lower[val_start] == '\t')) {
                    ++val_start;
                }
                size_t val_end = hdr_lower.find("\r\n", val_start);
                if (val_end == std::string::npos) val_end = hdr_lower.size();
                while (val_end > val_start &&
                       (hdr_lower[val_end - 1] == ' ' || hdr_lower[val_end - 1] == '\t')) {
                    --val_end;
                }
                if (val_start == val_end) {
                    bad_content_length = true;
                    break;
                }
                uint64_t parsed = 0;
                for (size_t idx = val_start; idx < val_end; ++idx) {
                    const char ch = hdr_lower[idx];
                    if (ch < '0' || ch > '9') {
                        bad_content_length = true;
                        break;
                    }
                    const uint64_t digit = static_cast<uint64_t>(ch - '0');
                    if (parsed > (kMaxBodyBytes - digit) / 10) {
                        payload_too_large = true;
                        break;
                    }
                    parsed = parsed * 10 + digit;
                }
                if (bad_content_length || payload_too_large) break;
                content_length = static_cast<size_t>(parsed);
            }
        }
        // Overflow-safe body completion check using subtraction.
        if (header_end != std::string::npos && (raw.size() - (header_end + 4)) >= content_length) {
            break;
        }
    }

    if (payload_too_large) {
        send_all(client_fd, build_http_response(413, "Payload Too Large", "application/json",
                                                "{\"error\":\"content-length exceeds 1 MiB limit\"}\n"));
        return;
    }
    if (bad_content_length || header_end == std::string::npos) {
        send_all(client_fd, build_http_response(400, "Bad Request", "application/json",
                                                "{\"error\":\"malformed http request\"}\n"));
        return;
    }
    const size_t body_avail = raw.size() - (header_end + 4);
    if (body_avail < content_length) {
        send_all(client_fd, build_http_response(400, "Bad Request", "application/json",
                                                "{\"error\":\"truncated request body\"}\n"));
        return;
    }

    const size_t line_end = raw.find("\r\n");
    const std::string request_line = raw.substr(0, line_end);
    std::istringstream rl(request_line);
    std::string method, path;
    rl >> method >> path;
    const std::string body = raw.substr(header_end + 4, content_length);

    if (method == "GET" && path == "/healthz") {
        send_all(client_fd, build_http_response(200, "OK", "application/json", "{\"status\":\"ok\"}\n"));
        return;
    }

    if (method == "GET" && path == "/inferz.json") {
        const InferzSnapshot snap = snapshot_provider_ ? snapshot_provider_() : InferzSnapshot{};
        send_all(client_fd, build_http_response(200, "OK", "application/json", render_inferz_json(snap)));
        return;
    }

    if (method == "GET" && (path == "/inferz" || path == "/")) {
        const InferzSnapshot snap = snapshot_provider_ ? snapshot_provider_() : InferzSnapshot{};
        send_all(client_fd, build_http_response(200, "OK", "text/html; charset=utf-8", render_inferz_html(snap)));
        return;
    }

    if (method == "GET" && path == "/trace.json") {
        const std::string trace =
            tracer_ ? tracer_->to_chrome_trace_json() : "{\"displayTimeUnit\":\"ms\",\"traceEvents\":[]}\n";
        send_all(client_fd, build_http_response(200, "OK", "application/json", trace));
        return;
    }

    if (method == "POST" && path == "/v1/completions") {
        try {
            const JsonValue req_json = parse_json(body);
            CompletionRequest creq;
            if (req_json.contains("model")) creq.model = req_json.at("model").as_string();
            if (req_json.contains("prompt")) creq.prompt = req_json.at("prompt").as_string();
            if (req_json.contains("prompt_tokens")) {
                for (const auto& tv : req_json.at("prompt_tokens").as_array()) {
                    creq.prompt_tokens.push_back(static_cast<int32_t>(tv.as_int()));
                }
            }
            if (req_json.contains("max_tokens")) {
                creq.max_tokens = static_cast<int32_t>(req_json.at("max_tokens").as_int());
            }
            if (req_json.contains("temperature")) {
                creq.temperature = static_cast<float>(req_json.at("temperature").as_double());
            }

            const CompletionResponse cresp =
                completion_handler_ ? completion_handler_(creq) : CompletionResponse{};

            std::ostringstream resp;
            resp << std::fixed << std::setprecision(3)
                 << "{\"id\":\"" << json_escape(cresp.id) << "\","
                 << "\"object\":\"text_completion\","
                 << "\"model\":\"" << json_escape(cresp.model) << "\","
                 << "\"choices\":[{\"index\":0,\"text\":\"" << json_escape(cresp.text)
                 << "\",\"finish_reason\":\"stop\"}],"
                 << "\"usage\":{\"prompt_tokens\":" << cresp.prompt_tokens
                 << ",\"completion_tokens\":" << cresp.completion_tokens
                 << ",\"total_tokens\":" << (cresp.prompt_tokens + cresp.completion_tokens) << "},"
                 << "\"timing\":{\"ttft_ms\":" << cresp.ttft_ms
                 << ",\"total_ms\":" << cresp.total_ms << "}}\n";
            send_all(client_fd, build_http_response(200, "OK", "application/json", resp.str()));
        } catch (const std::exception& ex) {
            const std::string err = "{\"error\":\"" + json_escape(ex.what()) + "\"}\n";
            send_all(client_fd, build_http_response(400, "Bad Request", "application/json", err));
        }
        return;
    }

    send_all(client_fd, build_http_response(404, "Not Found", "application/json", "{\"error\":\"not found\"}\n"));
}

std::string InferzHttpServer::render_inferz_json(const InferzSnapshot& s) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(4)
        << "{"
        << "\"model\":\"" << json_escape(s.model_name) << "\","
        << "\"backend\":\"" << json_escape(s.backend_name) << "\","
        << "\"kv_cache\":{"
        << "\"total_blocks\":" << s.kv.total_blocks << ","
        << "\"used_blocks\":" << s.kv.used_blocks << ","
        << "\"free_blocks\":" << s.kv.free_blocks << ","
        << "\"utilization\":" << s.kv.pool_utilization << ","
        << "\"internal_fragmentation\":" << s.kv.internal_fragmentation << ","
        << "\"external_fragmentation\":" << s.kv.external_fragmentation << ","
        << "\"cow_copies\":" << s.kv.cow_copies << ","
        << "\"swaps_out\":" << s.kv.swaps_out << ","
        << "\"recompute_preemptions\":" << s.kv.recompute_preemptions
        << "},"
        << "\"radix_cache\":{"
        << "\"cached_blocks\":" << s.radix.cached_blocks << ","
        << "\"num_nodes\":" << s.radix.num_nodes << ","
        << "\"pinned_nodes\":" << s.radix.pinned_nodes << ","
        << "\"token_hit_rate\":" << s.radix.token_hit_rate() << ","
        << "\"saved_prefill_tokens\":" << s.radix.saved_prefill_tokens << ","
        << "\"node_splits\":" << s.radix.node_splits << ","
        << "\"evicted_blocks\":" << s.radix.evicted_blocks
        << "},"
        << "\"scheduler\":{"
        << "\"completed\":" << s.scheduler.total_completed << ","
        << "\"running\":" << s.scheduler.running_count << ","
        << "\"waiting\":" << s.scheduler.waiting_count << ","
        << "\"ttft_p50_ms\":" << s.scheduler.ttft_p50_ms << ","
        << "\"ttft_p99_ms\":" << s.scheduler.ttft_p99_ms << ","
        << "\"tpot_p50_ms\":" << s.scheduler.tpot_p50_ms << ","
        << "\"tpot_p99_ms\":" << s.scheduler.tpot_p99_ms << ","
        << "\"itl_p99_ms\":" << s.scheduler.itl_p99_ms << ","
        << "\"slo_attainment_pct\":" << s.scheduler.slo_attainment_pct << ","
        << "\"goodput_rps\":" << s.scheduler.goodput_rps
        << "},"
        << "\"roofline\":{"
        << "\"bottleneck\":\"" << bottleneck_name(s.roofline.classification) << "\","
        << "\"arithmetic_intensity\":" << s.roofline.arithmetic_intensity << ","
        << "\"ridge_point\":" << s.roofline.ridge_point << ","
        << "\"achieved_tflops\":" << s.roofline.achieved_tflops << ","
        << "\"achieved_gbps\":" << s.roofline.achieved_gbps << ","
        << "\"host_overhead_ratio\":" << s.roofline.host_overhead_ratio << ","
        << "\"recommendation\":\"" << json_escape(s.roofline.recommendation) << "\""
        << "}"
        << "}\n";
    return out.str();
}

std::string InferzHttpServer::render_inferz_html(const InferzSnapshot& s) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2)
        << "<!doctype html><html><head><meta charset='utf-8'>"
        << "<title>infercore /inferz profiler</title>"
        << "<style>body{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#0f172a;color:#e2e8f0;margin:24px;}"
        << "h1{color:#38bdf8;margin-bottom:4px;}.sub{color:#94a3b8;margin-bottom:20px;}"
        << ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px;}"
        << ".card{background:#1e293b;border:1px solid #334155;border-radius:8px;padding:16px;}"
        << ".card h2{margin:0 0 10px 0;font-size:15px;color:#7dd3fc;}"
        << ".badge{display:inline-block;padding:4px 8px;border-radius:4px;background:#0284c7;color:#fff;font-weight:bold;}"
        << "table{width:100%;border-collapse:collapse;}td{padding:4px 0;border-bottom:1px solid #334155;}"
        << "td:last-child{text-align:right;color:#f8fafc;}a{color:#38bdf8;}</style></head><body>"
        << "<h1>infercore /inferz Live Profiler</h1>"
        << "<div class='sub'>Model: <b>" << html_escape(s.model_name) << "</b> | Backend: <b>"
        << html_escape(s.backend_name)
        << "</b> | <a href='/inferz.json'>JSON</a> | <a href='/trace.json'>Perfetto Trace</a></div>"
        << "<div class='grid'>"
        << "<div class='card'><h2>Roofline Bottleneck Diagnosis</h2>"
        << "<div class='badge'>" << html_escape(bottleneck_name(s.roofline.classification)) << "</div>"
        << "<table><tr><td>Arithmetic Intensity</td><td>" << s.roofline.arithmetic_intensity << " FLOP/B</td></tr>"
        << "<tr><td>Hardware Ridge Point</td><td>" << s.roofline.ridge_point << " FLOP/B</td></tr>"
        << "<tr><td>Achieved Throughput</td><td>" << s.roofline.achieved_tflops << " TFLOP/s</td></tr>"
        << "<tr><td>Achieved Bandwidth</td><td>" << s.roofline.achieved_gbps << " GB/s</td></tr>"
        << "<tr><td>Host Sched Overhead</td><td>" << (s.roofline.host_overhead_ratio * 100.0) << "%</td></tr></table>"
        << "<p style='font-size:12px;color:#cbd5e1;'>" << html_escape(s.roofline.recommendation) << "</p></div>"
        << "<div class='card'><h2>Continuous Batching &amp; SLO Goodput</h2><table>"
        << "<tr><td>Completed / Running / Waiting</td><td>" << s.scheduler.total_completed << " / "
        << s.scheduler.running_count << " / " << s.scheduler.waiting_count << "</td></tr>"
        << "<tr><td>TTFT P50 / P99</td><td>" << s.scheduler.ttft_p50_ms << " / " << s.scheduler.ttft_p99_ms << " ms</td></tr>"
        << "<tr><td>TPOT P50 / P99</td><td>" << s.scheduler.tpot_p50_ms << " / " << s.scheduler.tpot_p99_ms << " ms</td></tr>"
        << "<tr><td>ITL P99 (Stall Detector)</td><td>" << s.scheduler.itl_p99_ms << " ms</td></tr>"
        << "<tr><td>Joint SLO Attainment</td><td>" << s.scheduler.slo_attainment_pct << "%</td></tr>"
        << "<tr><td>Goodput</td><td>" << s.scheduler.goodput_rps << " req/s</td></tr></table></div>"
        << "<div class='card'><h2>Paged KV-Cache &amp; Radix Prefix Cache</h2><table>"
        << "<tr><td>KV Blocks Used / Total</td><td>" << s.kv.used_blocks << " / " << s.kv.total_blocks << "</td></tr>"
        << "<tr><td>Internal / External Frag</td><td>" << (s.kv.internal_fragmentation * 100.0) << "% / "
        << (s.kv.external_fragmentation * 100.0) << "%</td></tr>"
        << "<tr><td>CoW Copies / Preemptions</td><td>" << s.kv.cow_copies << " / "
        << (s.kv.swaps_out + s.kv.recompute_preemptions) << "</td></tr>"
        << "<tr><td>Radix Cached Blocks</td><td>" << s.radix.cached_blocks << "</td></tr>"
        << "<tr><td>Prefix Token Hit Rate</td><td>" << (s.radix.token_hit_rate() * 100.0) << "%</td></tr>"
        << "<tr><td>Saved Prefill Tokens</td><td>" << s.radix.saved_prefill_tokens << "</td></tr></table></div>"
        << "</div></body></html>\n";
    return out.str();
}

}  // namespace infercore
