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
            const auto server_epoch = std::chrono::steady_clock::now();
            std::mutex runtime_mu;
            PagedKVCache kv(model.config(), 256, 16);
            RadixPrefixCache radix(kv);
            PerfettoTracer tracer(1024);
            SchedulerConfig scfg;
            ContinuousBatchScheduler sched(kv, &radix, scfg, &tracer);

            StepRooflineSample last_sample;
            last_sample.step_flops = model.config().linear_flops_per_token();
            last_sample.step_bytes = static_cast<double>(engine.packed_weight_bytes());
            last_sample.kernel_time_ms = 25.0;
            last_sample.host_sched_time_ms = 0.5;
            uint64_t next_cmpl_id = 1;

            auto elapsed_ms = [&server_epoch]() -> double {
                return std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - server_epoch)
                    .count();
            };

            InferzHttpServer server(
                [&]() {
                    std::lock_guard<std::mutex> lock(runtime_mu);
                    InferzSnapshot snap;
                    snap.model_name = model_dir.filename().string();
                    snap.backend_name = std::string(backend->name());
                    snap.kv = kv.metrics();
                    snap.radix = radix.metrics();
                    snap.scheduler = sched.metrics();
                    StepRooflineSample s = last_sample;
                    s.kv_pool_utilization = snap.kv.pool_utilization;
                    s.recent_preemptions = snap.scheduler.total_preemptions;
                    snap.roofline = classify_roofline_bottleneck(s);
                    return snap;
                },
                [&](const CompletionRequest& req) {
                    std::lock_guard<std::mutex> lock(runtime_mu);
                    CompletionResponse resp;
                    resp.id = "cmpl-infercore-" + std::to_string(next_cmpl_id++);
                    resp.model = model_dir.filename().string();

                    std::vector<int32_t> toks = {model.config().bos_token_id};
                    for (unsigned char c : req.prompt) {
                        toks.push_back(static_cast<int32_t>(c) % static_cast<int32_t>(model.config().vocab_size));
                    }
                    const int32_t max_new = std::max<int32_t>(1, req.max_tokens);
                    SamplingParams sp;
                    sp.temperature = req.temperature;
                    sp.seed = next_cmpl_id * 1337ULL;

                    const double arrival_ms = elapsed_ms();
                    const SequenceId sid = sched.submit_request(toks, max_new, arrival_ms);

                    ContiguousKVCache req_kv(model.config(), static_cast<int64_t>(toks.size()) + max_new + 2);
                    Sampler sampler(sp.seed);
                    std::vector<float> logits;
                    int32_t last_sampled = model.config().bos_token_id;
                    double ttft_ms = 0.0;
                    const auto t_req0 = std::chrono::steady_clock::now();

                    while (sched.has_pending_work()) {
                        const auto ts0 = std::chrono::steady_clock::now();
                        ScheduledBatch batch = sched.schedule_step(elapsed_ms());
                        const auto ts1 = std::chrono::steady_clock::now();
                        if (batch.empty()) break;

                        std::unordered_map<SequenceId, int32_t> emitted;
                        const auto tk0 = std::chrono::steady_clock::now();
                        {
                            ScopedTraceSpan span(&tracer,
                                                 batch.total_prefill_tokens > 0 ? "prefill" : "decode",
                                                 batch.total_prefill_tokens > 0 ? "chunked_prefill" : "decode_step",
                                                 /*tid=*/2,
                                                 static_cast<uint32_t>(batch.step_id),
                                                 static_cast<uint32_t>(batch.total_prefill_tokens),
                                                 static_cast<uint32_t>(batch.total_decode_tokens));
                            for (const auto& ch : batch.prefill_chunks) {
                                // If RadixPrefixCache matched a prefix in PagedKVCache, ensure local contiguous scratch
                                // also holds [0..start_pos) before running the uncached suffix chunk.
                                const size_t compute_start =
                                    std::min<size_t>(ch.start_pos, static_cast<size_t>(req_kv.current_len()));
                                const size_t compute_len = (ch.start_pos + ch.chunk_len) - compute_start;
                                const auto slice = std::span<const int32_t>(toks).subspan(compute_start, compute_len);
                                engine.forward_prefill(slice, static_cast<int64_t>(compute_start), req_kv, logits);
                                if (ch.is_final_chunk) {
                                    last_sampled = sampler.sample(logits, sp);
                                    emitted[ch.seq_id] = last_sampled;
                                    ttft_ms = std::chrono::duration<double, std::milli>(
                                                  std::chrono::steady_clock::now() - t_req0)
                                                  .count();
                                }
                            }
                            for (const auto& dec : batch.decodes) {
                                engine.forward_token(last_sampled, static_cast<int64_t>(dec.position), req_kv, logits);
                                last_sampled = sampler.sample(logits, sp);
                                emitted[dec.seq_id] = last_sampled;
                            }
                        }
                        const auto tk1 = std::chrono::steady_clock::now();

                        const double sched_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                        const double kernel_ms = std::chrono::duration<double, std::milli>(tk1 - tk0).count();
                        last_sample.step_flops =
                            static_cast<double>(batch.total_batched_tokens) * model.config().linear_flops_per_token();
                        last_sample.step_bytes = static_cast<double>(engine.packed_weight_bytes());
                        last_sample.kernel_time_ms = std::max(1e-3, kernel_ms);
                        last_sample.host_sched_time_ms = sched_ms;

                        sched.complete_step(batch, elapsed_ms(), emitted);
                    }

                    const auto& finished = sched.request(sid);
                    std::ostringstream oss;
                    for (size_t i = 0; i < finished.output_tokens.size(); ++i) {
                        if (i > 0) oss << " ";
                        oss << finished.output_tokens[i];
                    }
                    resp.text = oss.str();
                    resp.prompt_tokens = static_cast<int32_t>(toks.size());
                    resp.completion_tokens = static_cast<int32_t>(finished.output_tokens.size());
                    resp.ttft_ms = ttft_ms;
                    resp.total_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t_req0)
                                        .count();
                    return resp;
                },
                &tracer);
            server.start("127.0.0.1", static_cast<uint16_t>(serve_port));
            std::cerr << "[infercore] HTTP server listening on http://127.0.0.1:"
                      << server.bound_port() << "/inferz\n";
            while (!g_shutdown.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            server.stop();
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
