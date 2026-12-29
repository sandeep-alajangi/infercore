#include "infercore/kv_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace infercore {

PagedKVCache::PagedKVCache(const ModelConfig& config, size_t num_blocks, int64_t block_size)
    : config_(config),
      num_blocks_(num_blocks),
      block_size_(block_size),
      num_layers_(config.num_hidden_layers),
      kv_dim_(config.kv_dim()),
      block_floats_(static_cast<size_t>(num_layers_ * block_size_ * kv_dim_)),
      k_pool_(num_blocks_ * block_floats_, 0.0f),
      v_pool_(num_blocks_ * block_floats_, 0.0f),
      ref_counts_(num_blocks_, 0) {
    if (block_size_ <= 0) {
        throw std::invalid_argument("PagedKVCache block_size must be > 0");
    }
    free_list_.reserve(num_blocks_);
    // Push in reverse order so low block IDs pop first (deterministic & cache-friendly).
    for (size_t i = num_blocks_; i > 0; --i) {
        free_list_.push_back(static_cast<BlockId>(i - 1));
    }
}

uint32_t PagedKVCache::ref_count(BlockId block_id) const {
    if (block_id < 0 || static_cast<size_t>(block_id) >= num_blocks_) {
        throw std::out_of_range("PagedKVCache::ref_count invalid block_id");
    }
    return ref_counts_[static_cast<size_t>(block_id)];
}

BlockId PagedKVCache::allocate_block() {
    if (free_list_.empty()) {
        return kInvalidBlock;
    }
    const BlockId id = free_list_.back();
    free_list_.pop_back();
    ref_counts_[static_cast<size_t>(id)] = 1;
    return id;
}

void PagedKVCache::retain_block(BlockId block_id) {
    if (block_id < 0 || static_cast<size_t>(block_id) >= num_blocks_) {
        throw std::out_of_range("PagedKVCache::retain_block invalid block_id");
    }
    if (ref_counts_[static_cast<size_t>(block_id)] == 0) {
        throw std::logic_error("PagedKVCache::retain_block on unallocated block");
    }
    ++ref_counts_[static_cast<size_t>(block_id)];
}

void PagedKVCache::release_block(BlockId block_id) {
    if (block_id < 0 || static_cast<size_t>(block_id) >= num_blocks_) {
        throw std::out_of_range("PagedKVCache::release_block invalid block_id");
    }
    uint32_t& rc = ref_counts_[static_cast<size_t>(block_id)];
    if (rc == 0) {
        throw std::logic_error("PagedKVCache::release_block double free");
    }
    --rc;
    if (rc == 0) {
        free_list_.push_back(block_id);
    }
}

void PagedKVCache::copy_physical_block(BlockId src, BlockId dst) noexcept {
    const size_t bytes = block_floats_ * sizeof(float);
    std::memcpy(k_pool_.data() + static_cast<size_t>(dst) * block_floats_,
                k_pool_.data() + static_cast<size_t>(src) * block_floats_,
                bytes);
    std::memcpy(v_pool_.data() + static_cast<size_t>(dst) * block_floats_,
                v_pool_.data() + static_cast<size_t>(src) * block_floats_,
                bytes);
}

void PagedKVCache::create_sequence(SequenceId seq_id) {
    if (sequences_.contains(seq_id)) {
        throw std::invalid_argument("Sequence already exists in PagedKVCache");
    }
    BlockTable bt;
    bt.seq_id = seq_id;
    sequences_.emplace(seq_id, std::move(bt));
}

void PagedKVCache::create_sequence_with_prefix(SequenceId seq_id,
                                               std::span<const BlockId> prefix_blocks,
                                               int64_t prefix_tokens) {
    if (sequences_.contains(seq_id)) {
        throw std::invalid_argument("Sequence already exists in PagedKVCache");
    }
    if (prefix_tokens < 0) {
        throw std::invalid_argument("prefix_tokens must be non-negative");
    }
    const size_t needed_blocks =
        (prefix_tokens > 0) ? static_cast<size_t>((prefix_tokens + block_size_ - 1) / block_size_) : 0;
    if (prefix_blocks.size() < needed_blocks) {
        throw std::invalid_argument("prefix_blocks shorter than required for prefix_tokens");
    }
    BlockTable bt;
    bt.seq_id = seq_id;
    bt.num_tokens = prefix_tokens;
    bt.blocks.assign(prefix_blocks.begin(), prefix_blocks.begin() + static_cast<std::ptrdiff_t>(needed_blocks));
    size_t retained = 0;
    try {
        for (BlockId bid : bt.blocks) {
            retain_block(bid);
            ++retained;
        }
    } catch (...) {
        for (size_t i = 0; i < retained; ++i) {
            release_block(bt.blocks[i]);
        }
        throw;
    }
    sequences_.emplace(seq_id, std::move(bt));
}

void PagedKVCache::fork_sequence(SequenceId src_seq_id, SequenceId dst_seq_id) {
    const auto it = sequences_.find(src_seq_id);
    if (it == sequences_.end()) {
        throw std::out_of_range("fork_sequence: src sequence not found");
    }
    if (it->second.swapped_out) {
        throw std::logic_error("fork_sequence: cannot fork a swapped-out sequence");
    }
    if (sequences_.contains(dst_seq_id)) {
        throw std::invalid_argument("fork_sequence: dst sequence already exists");
    }

    BlockTable child = it->second;
    child.seq_id = dst_seq_id;
    for (BlockId bid : child.blocks) {
        retain_block(bid);
    }
    sequences_.emplace(dst_seq_id, std::move(child));
}

void PagedKVCache::free_sequence(SequenceId seq_id) {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return;
    for (BlockId bid : it->second.blocks) {
        release_block(bid);
    }
    sequences_.erase(it);
    swap_space_.erase(seq_id);
}

size_t PagedKVCache::required_new_blocks_for_append(const BlockTable& bt,
                                                    int64_t num_new_tokens) const noexcept {
    if (num_new_tokens <= 0) return 0;
    const int64_t old_tokens = bt.num_tokens;
    const int64_t new_tokens = old_tokens + num_new_tokens;
    const size_t old_blocks = bt.blocks.size();
    const size_t target_blocks =
        static_cast<size_t>((new_tokens + block_size_ - 1) / block_size_);
    size_t needed = (target_blocks > old_blocks) ? (target_blocks - old_blocks) : 0;

    // If the tail block is partially filled AND shared (ref_count > 1), appending into it
    // will trigger Copy-on-Write materialization requiring 1 extra physical block.
    const bool has_partial_tail = (old_tokens % block_size_) != 0;
    if (has_partial_tail && !bt.blocks.empty()) {
        const BlockId tail = bt.blocks.back();
        if (ref_counts_[static_cast<size_t>(tail)] > 1) {
            needed += 1;
        }
    }
    return needed;
}

size_t PagedKVCache::blocks_needed_for_append(SequenceId seq_id, int64_t num_new_tokens) const {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end() || it->second.swapped_out) {
        throw std::out_of_range("blocks_needed_for_append: sequence missing or swapped out");
    }
    return required_new_blocks_for_append(it->second, num_new_tokens);
}

size_t PagedKVCache::swapped_block_count(SequenceId seq_id) const noexcept {
    const auto it = swap_space_.find(seq_id);
    return (it != swap_space_.end()) ? it->second.num_blocks : 0;
}

bool PagedKVCache::can_append(SequenceId seq_id, int64_t num_new_tokens) const {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end() || it->second.swapped_out) return false;
    return free_list_.size() >= required_new_blocks_for_append(it->second, num_new_tokens);
}

BlockId PagedKVCache::cow_materialize(SequenceId seq_id, size_t logical_block_idx) {
    auto& bt = sequences_.at(seq_id);
    if (logical_block_idx >= bt.blocks.size()) {
        throw std::out_of_range("cow_materialize logical_block_idx out of range");
    }
    const BlockId old_bid = bt.blocks[logical_block_idx];
    if (ref_counts_[static_cast<size_t>(old_bid)] <= 1) {
        return old_bid;
    }
    const BlockId new_bid = allocate_block();
    if (new_bid == kInvalidBlock) {
        return kInvalidBlock;
    }
    copy_physical_block(old_bid, new_bid);
    release_block(old_bid);
    bt.blocks[logical_block_idx] = new_bid;
    ++cow_copies_;
    return new_bid;
}

bool PagedKVCache::append_slots(SequenceId seq_id, int64_t num_new_tokens) {
    if (num_new_tokens <= 0) return true;
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end() || it->second.swapped_out) {
        return false;
    }
    BlockTable& bt = it->second;
    const size_t needed = required_new_blocks_for_append(bt, num_new_tokens);
    if (free_list_.size() < needed) {
        return false;
    }

    // 1. Copy-on-Write materialize tail block if partially filled and shared.
    const bool has_partial_tail = (bt.num_tokens % block_size_) != 0;
    if (has_partial_tail && !bt.blocks.empty()) {
        const BlockId tail = bt.blocks.back();
        if (ref_counts_[static_cast<size_t>(tail)] > 1) {
            if (cow_materialize(seq_id, bt.blocks.size() - 1) == kInvalidBlock) {
                return false;
            }
        }
    }

    // 2. Allocate any new trailing physical blocks.
    const int64_t new_total = bt.num_tokens + num_new_tokens;
    const size_t target_blocks = static_cast<size_t>((new_total + block_size_ - 1) / block_size_);
    while (bt.blocks.size() < target_blocks) {
        const BlockId bid = allocate_block();
        if (bid == kInvalidBlock) {
            return false;
        }
        bt.blocks.push_back(bid);
    }
    bt.num_tokens = new_total;
    return true;
}

size_t PagedKVCache::preempt_sequence(SequenceId seq_id, PreemptionPolicy policy) {
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end() || it->second.swapped_out) {
        return 0;
    }
    BlockTable& bt = it->second;
    const size_t free_before = free_list_.size();

    if (policy == PreemptionPolicy::SwapToHostRam) {
        SwappedSequence sw;
        sw.num_tokens = bt.num_tokens;
        sw.num_blocks = bt.blocks.size();
        sw.k_payload.resize(sw.num_blocks * block_floats_);
        sw.v_payload.resize(sw.num_blocks * block_floats_);
        const size_t bytes_per_block_side = block_floats_ * sizeof(float);
        for (size_t i = 0; i < sw.num_blocks; ++i) {
            const BlockId bid = bt.blocks[i];
            std::memcpy(sw.k_payload.data() + i * block_floats_,
                        k_pool_.data() + static_cast<size_t>(bid) * block_floats_,
                        bytes_per_block_side);
            std::memcpy(sw.v_payload.data() + i * block_floats_,
                        v_pool_.data() + static_cast<size_t>(bid) * block_floats_,
                        bytes_per_block_side);
        }
        bytes_swapped_out_ += sw.num_blocks * bytes_per_block_side * 2;
        ++swaps_out_;
        swap_space_[seq_id] = std::move(sw);

        for (BlockId bid : bt.blocks) {
            release_block(bid);
        }
        bt.blocks.clear();
        bt.swapped_out = true;
    } else {
        // Recompute policy: drop all KV blocks immediately without copying to host RAM.
        for (BlockId bid : bt.blocks) {
            release_block(bid);
        }
        bt.blocks.clear();
        bt.num_tokens = 0;
        bt.swapped_out = false;
        ++recompute_preemptions_;
    }

    return free_list_.size() - free_before;
}

bool PagedKVCache::swap_in_sequence(SequenceId seq_id) {
    auto seq_it = sequences_.find(seq_id);
    auto sw_it = swap_space_.find(seq_id);
    if (seq_it == sequences_.end() || sw_it == swap_space_.end() || !seq_it->second.swapped_out) {
        return false;
    }
    const SwappedSequence& sw = sw_it->second;
    if (free_list_.size() < sw.num_blocks) {
        return false;
    }

    BlockTable& bt = seq_it->second;
    bt.blocks.reserve(sw.num_blocks);
    const size_t bytes_per_block_side = block_floats_ * sizeof(float);
    for (size_t i = 0; i < sw.num_blocks; ++i) {
        const BlockId bid = allocate_block();
        std::memcpy(k_pool_.data() + static_cast<size_t>(bid) * block_floats_,
                    sw.k_payload.data() + i * block_floats_,
                    bytes_per_block_side);
        std::memcpy(v_pool_.data() + static_cast<size_t>(bid) * block_floats_,
                    sw.v_payload.data() + i * block_floats_,
                    bytes_per_block_side);
        bt.blocks.push_back(bid);
    }
    bt.num_tokens = sw.num_tokens;
    bt.swapped_out = false;
    bytes_swapped_in_ += sw.num_blocks * bytes_per_block_side * 2;
    ++swaps_in_;
    swap_space_.erase(sw_it);
    return true;
}

bool PagedKVCache::has_sequence(SequenceId seq_id) const {
    return sequences_.contains(seq_id);
}

const BlockTable& PagedKVCache::block_table(SequenceId seq_id) const {
    return sequences_.at(seq_id);
}

float* PagedKVCache::k_slot_physical(BlockId block_id, int64_t layer, int64_t slot_in_block) noexcept {
    const size_t offset =
        static_cast<size_t>(block_id) * block_floats_ +
        static_cast<size_t>((layer * block_size_ + slot_in_block) * kv_dim_);
    return k_pool_.data() + offset;
}

float* PagedKVCache::v_slot_physical(BlockId block_id, int64_t layer, int64_t slot_in_block) noexcept {
    const size_t offset =
        static_cast<size_t>(block_id) * block_floats_ +
        static_cast<size_t>((layer * block_size_ + slot_in_block) * kv_dim_);
    return v_pool_.data() + offset;
}

const float* PagedKVCache::k_slot_physical(BlockId block_id,
                                           int64_t layer,
                                           int64_t slot_in_block) const noexcept {
    const size_t offset =
        static_cast<size_t>(block_id) * block_floats_ +
        static_cast<size_t>((layer * block_size_ + slot_in_block) * kv_dim_);
    return k_pool_.data() + offset;
}

const float* PagedKVCache::v_slot_physical(BlockId block_id,
                                           int64_t layer,
                                           int64_t slot_in_block) const noexcept {
    const size_t offset =
        static_cast<size_t>(block_id) * block_floats_ +
        static_cast<size_t>((layer * block_size_ + slot_in_block) * kv_dim_);
    return v_pool_.data() + offset;
}

void PagedKVCache::write_kv(SequenceId seq_id,
                            int64_t layer,
                            int64_t token_pos,
                            const float* k_vec,
                            const float* v_vec) {
    auto& bt = sequences_.at(seq_id);
    if (bt.swapped_out) {
        throw std::logic_error("write_kv on swapped-out sequence");
    }
    if (layer < 0 || layer >= num_layers_) {
        throw std::out_of_range("write_kv layer out of range");
    }
    if (token_pos < 0 || token_pos >= bt.num_tokens) {
        throw std::out_of_range("write_kv token_pos out of [0, num_tokens)");
    }
    const size_t logical_blk = static_cast<size_t>(token_pos / block_size_);
    const int64_t slot = token_pos % block_size_;
    // Enforce Copy-on-Write isolation before mutating any shared physical page!
    BlockId phys = bt.blocks[logical_blk];
    if (ref_counts_[static_cast<size_t>(phys)] > 1) {
        phys = cow_materialize(seq_id, logical_blk);
        if (phys == kInvalidBlock) {
            throw std::runtime_error("write_kv OOM during Copy-on-Write materialization");
        }
    }
    std::memcpy(k_slot_physical(phys, layer, slot), k_vec, static_cast<size_t>(kv_dim_) * sizeof(float));
    std::memcpy(v_slot_physical(phys, layer, slot), v_vec, static_cast<size_t>(kv_dim_) * sizeof(float));
}

const float* PagedKVCache::read_k(SequenceId seq_id, int64_t layer, int64_t token_pos) const {
    const auto& bt = sequences_.at(seq_id);
    if (bt.swapped_out) {
        throw std::logic_error("read_k on swapped-out sequence");
    }
    if (layer < 0 || layer >= num_layers_) {
        throw std::out_of_range("read_k layer out of range");
    }
    if (token_pos < 0 || token_pos >= bt.num_tokens) {
        throw std::out_of_range("read_k token_pos out of [0, num_tokens)");
    }
    const size_t logical_blk = static_cast<size_t>(token_pos / block_size_);
    const int64_t slot = token_pos % block_size_;
    return k_slot_physical(bt.blocks.at(logical_blk), layer, slot);
}

const float* PagedKVCache::read_v(SequenceId seq_id, int64_t layer, int64_t token_pos) const {
    const auto& bt = sequences_.at(seq_id);
    if (bt.swapped_out) {
        throw std::logic_error("read_v on swapped-out sequence");
    }
    if (layer < 0 || layer >= num_layers_) {
        throw std::out_of_range("read_v layer out of range");
    }
    if (token_pos < 0 || token_pos >= bt.num_tokens) {
        throw std::out_of_range("read_v token_pos out of [0, num_tokens)");
    }
    const size_t logical_blk = static_cast<size_t>(token_pos / block_size_);
    const int64_t slot = token_pos % block_size_;
    return v_slot_physical(bt.blocks.at(logical_blk), layer, slot);
}

void PagedKVCache::paged_gqa_attention_step(SequenceId seq_id,
                                            int64_t layer,
                                            const float* q,
                                            int64_t attend_len,
                                            float* out) const {
    const auto& bt = sequences_.at(seq_id);
    if (bt.swapped_out) {
        throw std::logic_error("paged_gqa_attention_step called on swapped-out sequence");
    }
    if (layer < 0 || layer >= num_layers_) {
        throw std::out_of_range("paged_gqa_attention_step layer out of range");
    }
    if (attend_len <= 0 || attend_len > bt.num_tokens) {
        throw std::out_of_range("paged_gqa_attention_step invalid attend_len");
    }

    const int64_t num_q_heads = config_.num_attention_heads;
    const int64_t num_kv_heads = config_.num_key_value_heads;
    const int64_t head_dim = config_.head_dim;
    const int64_t group_size = num_q_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    for (int64_t qh = 0; qh < num_q_heads; ++qh) {
        const int64_t kvh = qh / group_size;
        const float* q_head = q + qh * head_dim;
        float* o_head = out + qh * head_dim;
        std::fill(o_head, o_head + head_dim, 0.0f);

        // Online softmax directly over paged virtual blocks (zero gather copy!).
        float m_i = -std::numeric_limits<float>::infinity();
        float l_i = 0.0f;

        const size_t num_used_blocks =
            static_cast<size_t>((attend_len + block_size_ - 1) / block_size_);
        for (size_t lb = 0; lb < num_used_blocks; ++lb) {
            const BlockId phys = bt.blocks[lb];
            const int64_t tokens_in_blk =
                std::min<int64_t>(block_size_, attend_len - static_cast<int64_t>(lb) * block_size_);

            float blk_scores[64];
            float blk_max = -std::numeric_limits<float>::infinity();
            // Handle arbitrary block_size cleanly (fast stack buffer for <= 64).
            std::vector<float> heap_scores;
            float* scores = blk_scores;
            if (tokens_in_blk > 64) {
                heap_scores.resize(static_cast<size_t>(tokens_in_blk));
                scores = heap_scores.data();
            }

            for (int64_t s = 0; s < tokens_in_blk; ++s) {
                const float* k_vec = k_slot_physical(phys, layer, s) + kvh * head_dim;
                float dot = 0.0f;
                for (int64_t d = 0; d < head_dim; ++d) dot += q_head[d] * k_vec[d];
                const float sc = dot * scale;
                scores[s] = sc;
                if (sc > blk_max) blk_max = sc;
            }

            const float m_new = std::max(m_i, blk_max);
            const float alpha = (l_i > 0.0f) ? std::exp(m_i - m_new) : 0.0f;
            if (l_i > 0.0f && alpha != 1.0f) {
                for (int64_t d = 0; d < head_dim; ++d) o_head[d] *= alpha;
            }

            float blk_sum = 0.0f;
            for (int64_t s = 0; s < tokens_in_blk; ++s) {
                const float p = std::exp(scores[s] - m_new);
                blk_sum += p;
                const float* v_vec = v_slot_physical(phys, layer, s) + kvh * head_dim;
                for (int64_t d = 0; d < head_dim; ++d) o_head[d] += p * v_vec[d];
            }
            l_i = alpha * l_i + blk_sum;
            m_i = m_new;
        }

        if (l_i > 0.0f) {
            const float inv_l = 1.0f / l_i;
            for (int64_t d = 0; d < head_dim; ++d) o_head[d] *= inv_l;
        }
    }
}

KVCacheMetrics PagedKVCache::metrics() const {
    KVCacheMetrics m;
    m.total_blocks = num_blocks_;
    m.free_blocks = free_list_.size();
    m.used_blocks = num_blocks_ - free_list_.size();
    m.pool_utilization =
        (num_blocks_ > 0) ? static_cast<double>(m.used_blocks) / static_cast<double>(num_blocks_) : 0.0;

    for (uint32_t rc : ref_counts_) {
        if (rc > 1) {
            ++m.shared_physical_blocks;
            m.cow_saved_block_refs += (rc - 1);
        }
    }

    for (const auto& [_, bt] : sequences_) {
        if (bt.swapped_out) {
            ++m.swapped_sequences;
            continue;
        }
        ++m.active_sequences;
        m.logical_tokens += static_cast<size_t>(bt.num_tokens);
        m.allocated_slots_logical += bt.blocks.size() * static_cast<size_t>(block_size_);
    }

    if (m.allocated_slots_logical > 0) {
        m.internal_fragmentation =
            static_cast<double>(m.allocated_slots_logical - m.logical_tokens) /
            static_cast<double>(m.allocated_slots_logical);
    }
    m.external_fragmentation = 0.0;  // Zero external fragmentation by fixed-size page design.
    m.cow_copies = cow_copies_;
    m.swaps_out = swaps_out_;
    m.swaps_in = swaps_in_;
    m.bytes_swapped_out = bytes_swapped_out_;
    m.bytes_swapped_in = bytes_swapped_in_;
    m.recompute_preemptions = recompute_preemptions_;
    return m;
}

double PagedKVCache::naive_contiguous_waste_ratio(int64_t static_max_seq_len) const {
    size_t active = 0;
    size_t logical = 0;
    for (const auto& [_, bt] : sequences_) {
        if (bt.swapped_out) continue;
        ++active;
        logical += static_cast<size_t>(bt.num_tokens);
    }
    if (active == 0 || static_max_seq_len <= 0) return 0.0;
    const double reserved = static_cast<double>(active) * static_cast<double>(static_max_seq_len);
    return (reserved - static_cast<double>(logical)) / reserved;
}

}  // namespace infercore
