#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "infercore/backend.hpp"
#include "infercore/engine.hpp"
#include "infercore/http_server.hpp"
#include "infercore/kv_cache.hpp"
#include "infercore/radix_cache.hpp"
#include "infercore/scheduler.hpp"
#include "infercore/serving.hpp"
#include "infercore/telemetry.hpp"
#include "infercore/transformer.hpp"

using namespace infercore;

namespace {

std::atomic<bool> g_shutdown{false};
void handle_sigint(int) { g_shutdown.store(true, std::memory_order_release); }

std::vector<int32_t> parse_csv_tokens(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(static_cast<int32_t>(std::stol(item)));
        }
    }
    return out;
}

void print_usage() {
    std::cout
        << "infercore_cli — C++20 LLM inference engine & /inferz server\n"
        << "Usage:\n"
        << "  infercore_cli --model-dir <path> [--backend cpu|metal|metal-sync] [--precision f32|f16|i8|i4]\n"
        << "                --prompt-tokens \"id1,id2,...\" [--max-new-tokens 16]\n"
        << "                [--dump-logits out.bin] [--serve <port>]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path model_dir;
    std::string backend_name = "cpu";
    std::string precision_str = "f32";
    std::string prompt_csv;
    std::filesystem::path dump_logits_path;
    int32_t max_new_tokens = 16;
    int serve_port = -1;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + flag);
            }
            return argv[++i];
        };
        if (arg == "--model-dir") model_dir = need_val(arg);
        else if (arg == "--backend") backend_name = need_val(arg);
        else if (arg == "--precision") precision_str = need_val(arg);
        else if (arg == "--prompt-tokens") prompt_csv = need_val(arg);
        else if (arg == "--max-new-tokens") max_new_tokens = std::stoi(need_val(arg));
        else if (arg == "--dump-logits") dump_logits_path = need_val(arg);
        else if (arg == "--serve") serve_port = std::stoi(need_val(arg));
        else if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        }
    }

    if (model_dir.empty()) {
        print_usage();
        return 1;
    }

    try {
        const auto t_load0 = std::chrono::steady_clock::now();
        TransformerModel model = TransformerModel::load_from_directory(model_dir);
        const auto t_load1 = std::chrono::steady_clock::now();
        const double mmap_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

        const WeightPrecision prec = parse_precision(precision_str);

        // Fast GPU-resident single-command-buffer Metal path (`--backend metal` when not serving HTTP)
        if (backend_name == "metal" && serve_port < 0 && MetalResidentEngine::is_available()) {
            const std::vector<int32_t> prompt = parse_csv_tokens(prompt_csv);
            if (prompt.empty()) {
                throw std::invalid_argument("--prompt-tokens must provide at least one token ID");
            }
            const int64_t cap = std::max<int64_t>(256, static_cast<int64_t>(prompt.size()) + max_new_tokens + 16);
            MetalResidentEngine gpu_eng(model, prec, cap);
            std::cerr << "[infercore] model=" << model_dir.filename().string()
                      << " params=" << model.config().parameter_count()
                      << " mmap_ms=" << std::fixed << std::setprecision(2) << mmap_ms
                      << " backend=" << gpu_eng.device_name() << " (single_cmdbuf)"
                      << " precision=" << precision_name(prec)
                      << " packed_gb=" << std::setprecision(3)
                      << (static_cast<double>(gpu_eng.packed_weight_bytes()) / 1e9)
                      << " pack_ms=" << std::setprecision(1) << gpu_eng.pack_time_ms() << "\n";

            if (!dump_logits_path.empty()) {
                std::vector<float> logits;
                const auto t0 = std::chrono::steady_clock::now();
                gpu_eng.forward_prefill(prompt, 0, logits);
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::ofstream out(dump_logits_path, std::ios::binary | std::ios::trunc);
                out.write(reinterpret_cast<const char*>(logits.data()),
                          static_cast<std::streamsize>(logits.size() * sizeof(float)));
                std::cout << "{\"mode\":\"prefill_logits\",\"backend\":\"metal_single_cmdbuf\",\"prompt_tokens\":"
                          << prompt.size() << ",\"prefill_ms\":" << std::fixed << std::setprecision(3) << ms
                          << ",\"top1_token\":" << Sampler::argmax(logits) << "}\n";
                return 0;
            }

            SamplingParams sp;
            sp.temperature = 0.0f;
            const GenerationResult gen = gpu_eng.generate(prompt, max_new_tokens, sp);
            std::cout << "{\"mode\":\"generate\",\"backend\":\"metal_single_cmdbuf\",\"prompt_tokens\":"
                      << prompt.size() << ",\"generated_tokens\":[";
            for (size_t i = 0; i < gen.tokens.size(); ++i) {
                if (i > 0) std::cout << ",";
                std::cout << gen.tokens[i];
            }
            std::cout << "],\"prefill_ms\":" << std::fixed << std::setprecision(3) << gen.prefill_ms
                      << ",\"decode_ms\":" << gen.decode_ms
                      << ",\"prefill_tok_per_sec\":" << gen.prefill_tok_per_sec
                      << ",\"decode_tok_per_sec\":" << gen.decode_tok_per_sec << "}\n";
            return 0;
        }

        std::unique_ptr<ComputeBackend> backend;
        if (backend_name == "metal" || backend_name == "metal-sync") {
            backend = create_metal_backend();
            if (!backend) {
                std::cerr << "[WARN] Metal GPU unavailable, falling back to CPU Accelerate/NEON.\n";
                backend = create_cpu_backend();
            }
        } else {
            backend = create_cpu_backend();
        }

        AcceleratedEngine engine(model, *backend, prec);

        std::cerr << "[infercore] model=" << model_dir.filename().string()
                  << " params=" << model.config().parameter_count()
                  << " mmap_ms=" << std::fixed << std::setprecision(2) << mmap_ms
                  << " backend=" << backend->capabilities().device_name
                  << " precision=" << precision_name(prec)
                  << " packed_gb=" << std::setprecision(3)
                  << (static_cast<double>(engine.packed_weight_bytes()) / 1e9)
                  << " pack_ms=" << std::setprecision(1) << engine.pack_time_ms() << "\n";

        if (serve_port >= 0) {
            std::signal(SIGINT, handle_sigint);
            PerfettoTracer tracer(1024);
            ServingConfig serve_cfg;
            serve_cfg.model_name = model_dir.filename().string();
            serve_cfg.backend_name = std::string(backend->name());
            serve_cfg.kv_num_blocks = 256;
            serve_cfg.kv_block_size = 16;

            ContinuousServingRuntime runtime(engine, serve_cfg, &tracer);
            runtime.start();

            InferzHttpServer server(
                [&]() { return runtime.snapshot(); },
                [&](const CompletionRequest& req) { return runtime.handle_completion(req); },
                &tracer);
            server.start("127.0.0.1", static_cast<uint16_t>(serve_port));
            std::cerr << "[infercore] Continuous-batching HTTP server listening on http://127.0.0.1:"
                      << server.bound_port() << "/inferz\n";
            while (!g_shutdown.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            server.stop();
            runtime.stop();
            return 0;
        }

        const std::vector<int32_t> prompt = parse_csv_tokens(prompt_csv);
        if (prompt.empty()) {
            throw std::invalid_argument("--prompt-tokens must provide at least one token ID");
        }

        SamplingParams sp;
        sp.temperature = 0.0f;

        if (!dump_logits_path.empty()) {
            // Exact single-prefill logits dump for PyTorch numerical equivalence check.
            ContiguousKVCache kv(model.config(), static_cast<int64_t>(prompt.size()) + 4);
            std::vector<float> logits;
            const auto t0 = std::chrono::steady_clock::now();
            engine.forward_prefill(prompt, 0, kv, logits);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            std::ofstream out(dump_logits_path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(logits.data()),
                      static_cast<std::streamsize>(logits.size() * sizeof(float)));
            std::cout << "{\"mode\":\"prefill_logits\",\"prompt_tokens\":" << prompt.size()
                      << ",\"prefill_ms\":" << std::fixed << std::setprecision(3) << ms
                      << ",\"top1_token\":" << Sampler::argmax(logits) << "}\n";
            return 0;
        }

        const GenerationResult gen = engine.generate(prompt, max_new_tokens, sp);
        std::cout << "{\"mode\":\"generate\",\"prompt_tokens\":" << prompt.size()
                  << ",\"generated_tokens\":[";
        for (size_t i = 0; i < gen.tokens.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << gen.tokens[i];
        }
        std::cout << "],\"prefill_ms\":" << std::fixed << std::setprecision(3) << gen.prefill_ms
                  << ",\"decode_ms\":" << gen.decode_ms
                  << ",\"prefill_tok_per_sec\":" << gen.prefill_tok_per_sec
                  << ",\"decode_tok_per_sec\":" << gen.decode_tok_per_sec << "}\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] " << ex.what() << "\n";
        return 1;
    }
}
