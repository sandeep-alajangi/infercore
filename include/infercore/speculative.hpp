#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "infercore/engine.hpp"
#include "infercore/transformer.hpp"

namespace infercore {

/// Configuration for exact speculative decoding (Leviathan et al. / Chen et al.).
struct SpeculativeConfig {
    int32_t draft_k = 4;  // Number of candidate tokens proposed by draft model per verification round
};

/// Result and verification telemetry produced by SpeculativeDecoder::generate().
struct SpeculativeResult {
    std::vector<int32_t> tokens;
    std::vector<float> last_logits;

    uint64_t rounds = 0;
    uint64_t total_draft_tokens = 0;
    uint64_t total_accepted_tokens = 0;
    uint64_t target_forward_passes = 0;
    uint64_t draft_forward_passes = 0;

    double acceptance_rate = 0.0;        // total_accepted_tokens / total_draft_tokens
    double mean_tokens_per_target = 0.0; // generated_decode_tokens / target_forward_passes
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double decode_tok_per_sec = 0.0;
};

/// Convert raw logits into a normalized sampling probability distribution matching
/// `SamplingParams` (temperature, top-k, top-p nucleus truncation).
[[nodiscard]] std::vector<float> logits_to_probs(std::span<const float> logits,
                                                 const SamplingParams& params);

/// Mathematically exact Speculative Decoding engine.
///
/// Guarantees:
///   - Greedy (`temperature <= 1e-6`): 100% token-for-token identical output to target-only greedy decode.
///   - Stochastic (`temperature > 1e-6`): exact Leviathan et al. (2023) rejection sampling with
///     acceptance probability `min(1, p(x) / q(x))` and residual resampling `norm(max(0, p - q))`,
///     preserving the target model's exact marginal token distribution at every step.
class SpeculativeDecoder {
public:
    SpeculativeDecoder(const AcceleratedEngine& target,
                       const AcceleratedEngine& draft,
                       SpeculativeConfig config = {});

    [[nodiscard]] SpeculativeResult generate(std::span<const int32_t> prompt_tokens,
                                             int32_t max_new_tokens,
                                             const SamplingParams& params = {}) const;

    [[nodiscard]] const SpeculativeConfig& config() const noexcept { return config_; }

private:
    const AcceleratedEngine& target_;
    const AcceleratedEngine& draft_;
    SpeculativeConfig config_;
};

}  // namespace infercore
