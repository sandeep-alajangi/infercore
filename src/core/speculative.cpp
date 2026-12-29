#include "infercore/speculative.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace infercore {

namespace {

class FastRng {
public:
    explicit FastRng(uint64_t seed) noexcept
        : state_(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    uint64_t next_u64() noexcept {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    float next_unit_float() noexcept {
        return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
    }

    int32_t sample_categorical(std::span<const float> probs) noexcept {
        const float u = next_unit_float();
        float cdf = 0.0f;
        int32_t last_nonzero = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            const float p = probs[i];
            if (p > 0.0f) {
                last_nonzero = static_cast<int32_t>(i);
                cdf += p;
                if (u <= cdf) return static_cast<int32_t>(i);
            }
        }
        return last_nonzero;
    }

private:
    uint64_t state_;
};

}  // namespace

std::vector<float> logits_to_probs(std::span<const float> logits, const SamplingParams& params) {
    if (logits.empty()) {
        throw std::invalid_argument("logits_to_probs requires non-empty logits");
    }
    const size_t n = logits.size();
    std::vector<float> probs(n, 0.0f);

    if (params.temperature <= 1e-6f) {
        probs[static_cast<size_t>(Sampler::argmax(logits))] = 1.0f;
        return probs;
    }

    std::vector<std::pair<float, int32_t>> scored(n);
    const float inv_temp = 1.0f / params.temperature;
    for (size_t i = 0; i < n; ++i) {
        scored[i] = {logits[i] * inv_temp, static_cast<int32_t>(i)};
    }

    if (params.top_k > 0 && static_cast<size_t>(params.top_k) < n) {
        const size_t keep = static_cast<size_t>(params.top_k);
        std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(keep),
                          scored.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        scored.resize(keep);
    } else if (params.top_p > 0.0f && params.top_p < 1.0f) {
        std::sort(scored.begin(), scored.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    float max_l = -std::numeric_limits<float>::infinity();
    for (const auto& [val, _] : scored) {
        if (val > max_l) max_l = val;
    }

    double sum = 0.0;
    for (auto& [val, _] : scored) {
        val = std::exp(val - max_l);
        sum += static_cast<double>(val);
    }
    const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    for (auto& [val, _] : scored) val *= inv_sum;

    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        float cum = 0.0f;
        size_t cutoff = scored.size();
        for (size_t i = 0; i < scored.size(); ++i) {
            cum += scored[i].first;
            if (cum >= params.top_p) {
                cutoff = i + 1;
                break;
            }
        }
        scored.resize(cutoff);
        double renorm = 0.0;
        for (const auto& [p, _] : scored) renorm += static_cast<double>(p);
        const float inv_r = (renorm > 0.0) ? static_cast<float>(1.0 / renorm) : 0.0f;
        for (auto& [p, _] : scored) p *= inv_r;
    }

    for (const auto& [p, idx] : scored) {
        probs[static_cast<size_t>(idx)] = p;
    }
    return probs;
}

SpeculativeDecoder::SpeculativeDecoder(const AcceleratedEngine& target,
                                       const AcceleratedEngine& draft,
                                       SpeculativeConfig config)
    : target_(target), draft_(draft), config_(config) {
    if (config_.draft_k <= 0) {
        config_.draft_k = 1;
    }
    if (target_.config().vocab_size != draft_.config().vocab_size) {
        throw std::invalid_argument("SpeculativeDecoder requires matching target and draft vocab_size");
    }
}

SpeculativeResult SpeculativeDecoder::generate(std::span<const int32_t> prompt_tokens,
                                               int32_t max_new_tokens,
                                               const SamplingParams& params) const {
    SpeculativeResult res;
    if (prompt_tokens.empty() || max_new_tokens <= 0) {
        return res;
    }

    const ModelConfig& tcfg = target_.config();
    const ModelConfig& dcfg = draft_.config();
    const int64_t V = tcfg.vocab_size;
    const bool greedy = (params.temperature <= 1e-6f);
    const int64_t total_cap =
        static_cast<int64_t>(prompt_tokens.size()) + static_cast<int64_t>(max_new_tokens) +
        static_cast<int64_t>(config_.draft_k) + 4;

    ContiguousKVCache target_kv(tcfg, total_cap);
    ContiguousKVCache draft_kv(dcfg, total_cap);
    FastRng rng(params.seed);

    // 1. Prefill both target and draft caches on the prompt.
    const auto tp0 = std::chrono::steady_clock::now();
    std::vector<float> target_logits;
    std::vector<float> draft_logits;
    target_.forward_prefill(prompt_tokens, 0, target_kv, target_logits);
    draft_.forward_prefill(prompt_tokens, 0, draft_kv, draft_logits);
    const auto tp1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    // Emit the very first token directly from the target's exact prefill logits.
    int32_t last_token = 0;
    if (greedy) {
        last_token = Sampler::argmax(target_logits);
    } else {
        const std::vector<float> p0 = logits_to_probs(target_logits, params);
        last_token = rng.sample_categorical(p0);
    }
    res.tokens.push_back(last_token);
    res.last_logits = target_logits;

    if (max_new_tokens == 1 || last_token == tcfg.eos_token_id) {
        return res;
    }

    // 2. Speculative Decode Loop:
    //    Invariant at start of each round:
    //      - `target_kv` and `draft_kv` hold exact KVs for positions [0 .. cur_pos - 1].
    //      - `last_token` is the latest committed token at position `cur_pos` (not yet in KV).
    int64_t cur_pos = static_cast<int64_t>(prompt_tokens.size());
    std::vector<int32_t> draft_toks;
    std::vector<std::vector<float>> draft_probs;
    std::vector<int32_t> verify_batch;
    std::vector<float> target_all_logits;
    std::vector<float> residual_probs(static_cast<size_t>(V));

    const auto td0 = std::chrono::steady_clock::now();

    while (static_cast<int32_t>(res.tokens.size()) < max_new_tokens &&
           last_token != tcfg.eos_token_id) {
        const int32_t remaining = max_new_tokens - static_cast<int32_t>(res.tokens.size());
        const int32_t k = std::min<int32_t>(config_.draft_k, remaining);
        ++res.rounds;

        // 2a. Draft model proposes k candidate tokens auto-regressively.
        draft_toks.resize(static_cast<size_t>(k));
        if (!greedy) draft_probs.resize(static_cast<size_t>(k));
        for (int32_t i = 0; i < k; ++i) {
            const int32_t in_tok = (i == 0) ? last_token : draft_toks[static_cast<size_t>(i - 1)];
            draft_.forward_token(in_tok, cur_pos + i, draft_kv, draft_logits);
            ++res.draft_forward_passes;
            if (greedy) {
                draft_toks[static_cast<size_t>(i)] = Sampler::argmax(draft_logits);
            } else {
                draft_probs[static_cast<size_t>(i)] = logits_to_probs(draft_logits, params);
                draft_toks[static_cast<size_t>(i)] =
                    rng.sample_categorical(draft_probs[static_cast<size_t>(i)]);
            }
        }
        res.total_draft_tokens += static_cast<uint64_t>(k);

        // 2b. Target verifies ALL k draft tokens + bonus slot in ONE single batched pass!
        verify_batch.resize(static_cast<size_t>(k + 1));
        verify_batch[0] = last_token;
        for (int32_t i = 0; i < k; ++i) {
            verify_batch[static_cast<size_t>(i + 1)] = draft_toks[static_cast<size_t>(i)];
        }
        target_.forward_prefill_all_logits(verify_batch, cur_pos, target_kv, target_all_logits);
        ++res.target_forward_passes;

        // 2c. Exact verification (greedy argmax OR Leviathan et al. rejection sampling).
        int32_t accepted = 0;
        bool rejected = false;
        bool stopped_early = false;
        int32_t emitted_last_idx = 0;

        for (int32_t i = 0; i < k; ++i) {
            const std::span<const float> t_row(
                target_all_logits.data() + static_cast<size_t>(i) * static_cast<size_t>(V),
                static_cast<size_t>(V));
            const int32_t d_tok = draft_toks[static_cast<size_t>(i)];

            if (greedy) {
                const int32_t t_tok = Sampler::argmax(t_row);
                emitted_last_idx = i;
                if (d_tok == t_tok) {
                    ++accepted;
                    ++res.total_accepted_tokens;
                    res.tokens.push_back(t_tok);
                    last_token = t_tok;
                    if (t_tok == tcfg.eos_token_id ||
                        static_cast<int32_t>(res.tokens.size()) >= max_new_tokens) {
                        stopped_early = true;
                        break;
                    }
                } else {
                    res.tokens.push_back(t_tok);
                    last_token = t_tok;
                    rejected = true;
                    break;
                }
            } else {
                const std::vector<float> p_probs = logits_to_probs(t_row, params);
                const std::vector<float>& q_probs = draft_probs[static_cast<size_t>(i)];
                const float p_d = p_probs[static_cast<size_t>(d_tok)];
                const float q_d = q_probs[static_cast<size_t>(d_tok)];
                const float accept_prob = (q_d > 0.0f) ? std::min(1.0f, p_d / q_d)
                                                       : ((p_d > 0.0f) ? 1.0f : 0.0f);
                const float u = rng.next_unit_float();
                emitted_last_idx = i;

                if (u <= accept_prob) {
                    ++accepted;
                    ++res.total_accepted_tokens;
                    res.tokens.push_back(d_tok);
                    last_token = d_tok;
                    if (d_tok == tcfg.eos_token_id ||
                        static_cast<int32_t>(res.tokens.size()) >= max_new_tokens) {
                        stopped_early = true;
                        break;
                    }
                } else {
                    // Residual distribution: p'(x) = norm(max(0, p(x) - q(x)))
                    double rsum = 0.0;
                    for (int64_t v = 0; v < V; ++v) {
                        const float diff = std::max(0.0f, p_probs[static_cast<size_t>(v)] -
                                                          q_probs[static_cast<size_t>(v)]);
                        residual_probs[static_cast<size_t>(v)] = diff;
                        rsum += static_cast<double>(diff);
                    }
                    int32_t corrected = 0;
                    if (rsum > 1e-12) {
                        const float inv_r = static_cast<float>(1.0 / rsum);
                        for (int64_t v = 0; v < V; ++v) residual_probs[static_cast<size_t>(v)] *= inv_r;
                        corrected = rng.sample_categorical(residual_probs);
                    } else {
                        corrected = rng.sample_categorical(p_probs);
                    }
                    res.tokens.push_back(corrected);
                    last_token = corrected;
                    rejected = true;
                    break;
                }
            }
        }

        // 2d. If ALL k draft tokens were accepted and budget remains, emit the free bonus token!
        if (!rejected && !stopped_early &&
            static_cast<int32_t>(res.tokens.size()) < max_new_tokens &&
            last_token != tcfg.eos_token_id) {
            const std::span<const float> bonus_row(
                target_all_logits.data() + static_cast<size_t>(k) * static_cast<size_t>(V),
                static_cast<size_t>(V));
            emitted_last_idx = k;
            int32_t bonus_tok = 0;
            if (greedy) {
                bonus_tok = Sampler::argmax(bonus_row);
            } else {
                const std::vector<float> p_bonus = logits_to_probs(bonus_row, params);
                bonus_tok = rng.sample_categorical(p_bonus);
            }
            res.tokens.push_back(bonus_tok);
            last_token = bonus_tok;

            // Advance cur_pos by k + 1; sync draft_kv with the k-th accepted draft token if more rounds remain.
            const int64_t new_pos = cur_pos + k + 1;
            target_kv.advance_to(new_pos);
            if (static_cast<int32_t>(res.tokens.size()) < max_new_tokens &&
                last_token != tcfg.eos_token_id) {
                draft_.forward_token(draft_toks[static_cast<size_t>(k - 1)], cur_pos + k,
                                     draft_kv, draft_logits);
                ++res.draft_forward_passes;
            }
            draft_kv.advance_to(new_pos);
            cur_pos = new_pos;
        } else {
            // Rollback both KV caches cleanly to `cur_pos + accepted + 1`.
            const int64_t new_pos = cur_pos + accepted + 1;
            target_kv.advance_to(new_pos);
            draft_kv.advance_to(new_pos);
            cur_pos = new_pos;
        }

        // Record the logits corresponding to the last emitted token.
        const size_t offset = static_cast<size_t>(emitted_last_idx) * static_cast<size_t>(V);
        res.last_logits.assign(target_all_logits.begin() + static_cast<std::ptrdiff_t>(offset),
                               target_all_logits.begin() + static_cast<std::ptrdiff_t>(offset + static_cast<size_t>(V)));
    }

    const auto td1 = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    const size_t decode_tokens = (res.tokens.size() > 1) ? (res.tokens.size() - 1) : 0;
    res.decode_tok_per_sec =
        (res.decode_ms > 0.0 && decode_tokens > 0)
            ? (static_cast<double>(decode_tokens) * 1000.0 / res.decode_ms)
            : 0.0;
    res.acceptance_rate =
        (res.total_draft_tokens > 0)
            ? static_cast<double>(res.total_accepted_tokens) / static_cast<double>(res.total_draft_tokens)
            : 0.0;
    res.mean_tokens_per_target =
        (res.target_forward_passes > 0)
            ? static_cast<double>(decode_tokens) / static_cast<double>(res.target_forward_passes)
            : 0.0;
    return res;
}

}  // namespace infercore
