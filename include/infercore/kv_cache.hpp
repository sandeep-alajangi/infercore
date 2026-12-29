#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include "infercore/model_config.hpp"

namespace infercore {

using BlockId = int32_t;
using SequenceId = uint64_t;
inline constexpr BlockId kInvalidBlock = -1;

/// OOM preemption strategy when the physical KV block pool is exhausted.
enum class PreemptionPolicy : uint8_t {
    SwapToHostRam = 0,  // Evict victim's KV blocks to host swap buffer; swap back in later
    Recompute = 1,      // Drop victim's KV blocks immediately; re-prefill prompt+generated tokens later
};

/// Per-sequence virtual-to-physical KV page table.
struct BlockTable {
    SequenceId seq_id = 0;
    std::vector<BlockId> blocks;  // logical_block_idx -> physical BlockId
    int64_t num_tokens = 0;
    bool swapped_out = false;
};

/// Live utilization, fragmentation, CoW, and preemption telemetry for PagedKVCache.
struct KVCacheMetrics {
    size_t total_blocks = 0;
    size_t free_blocks = 0;
    size_t used_blocks = 0;
    size_t shared_physical_blocks = 0;     // Physical blocks with ref_count > 1
    size_t cow_saved_block_refs = 0;       // Sum of (ref_count - 1) for active physical blocks
    size_t active_sequences = 0;
    size_t swapped_sequences = 0;

    size_t logical_tokens = 0;             // Total active logical tokens across sequences
    size_t allocated_slots_logical = 0;    // Sum of (seq.blocks.size() * block_size) across sequences
    double internal_fragmentation = 0.0;   // (allocated_slots - logical_tokens) / allocated_slots
    double external_fragmentation = 0.0;   // Strictly 0.0 for fixed-size paged virtual memory
    double pool_utilization = 0.0;         // used_blocks / total_blocks

    uint64_t cow_copies = 0;
    uint64_t swaps_out = 0;
    uint64_t swaps_in = 0;
    uint64_t bytes_swapped_out = 0;
    uint64_t bytes_swapped_in = 0;
    uint64_t recompute_preemptions = 0;
};

/// Virtual-memory Paged KV-Cache allocator (vLLM PagedAttention style).
///
/// Key properties:
///   - Fixed-size physical pages (`block_size` tokens per block, default 16) eliminate
///     external fragmentation completely (0.0%) and bound internal fragmentation to
///     <= (block_size - 1) tokens per sequence (~2-4% for realistic sequence lengths).
///   - Physical block reference counting enables zero-copy Copy-on-Write (CoW) sequence
///     forking (`fork_sequence`) and prefix-tree sharing (`RadixPrefixCache`).
///   - Supports both SwapToHostRam and Recompute preemption policies under memory pressure.
class PagedKVCache {
public:
    PagedKVCache(const ModelConfig& config, size_t num_blocks, int64_t block_size = 16);

    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
    [[nodiscard]] size_t num_blocks() const noexcept { return num_blocks_; }
    [[nodiscard]] int64_t block_size() const noexcept { return block_size_; }
    [[nodiscard]] int64_t num_layers() const noexcept { return num_layers_; }
    [[nodiscard]] int64_t kv_dim() const noexcept { return kv_dim_; }
    [[nodiscard]] size_t block_floats() const noexcept { return block_floats_; }
    [[nodiscard]] const float* k_pool_data() const noexcept { return k_pool_.data(); }
    [[nodiscard]] const float* v_pool_data() const noexcept { return v_pool_.data(); }
    [[nodiscard]] size_t free_block_count() const noexcept { return free_list_.size(); }
    [[nodiscard]] size_t block_bytes_f32() const noexcept { return block_floats_ * sizeof(float) * 2; }
    [[nodiscard]] uint32_t ref_count(BlockId block_id) const;

    // -------------------------------------------------------------------------
    // Sequence lifecycle & Copy-on-Write operations
    // -------------------------------------------------------------------------

    /// Register a new empty sequence.
    void create_sequence(SequenceId seq_id);

    /// Register a new sequence sharing an initial list of already-populated physical blocks
    /// (e.g., prefix-cache hit). Increments ref_count on every shared block.
    void create_sequence_with_prefix(SequenceId seq_id,
                                     std::span<const BlockId> prefix_blocks,
                                     int64_t prefix_tokens);

    /// Zero-copy Copy-on-Write fork: `dst_seq_id` inherits `src_seq_id`'s entire BlockTable
    /// and increments ref_count on every physical block without copying a single KV float.
    void fork_sequence(SequenceId src_seq_id, SequenceId dst_seq_id);

    /// Free all physical blocks (decrementing ref_counts) and any host swap state for `seq_id`.
    void free_sequence(SequenceId seq_id);

    /// Exact number of free physical blocks needed to append `num_new_tokens` to `seq_id`
    /// (including 1 CoW block if the tail block is partial and shared).
    [[nodiscard]] size_t blocks_needed_for_append(SequenceId seq_id, int64_t num_new_tokens = 1) const;

    /// Number of physical blocks required to swap `seq_id` back into the pool (0 if not swapped).
    [[nodiscard]] size_t swapped_block_count(SequenceId seq_id) const noexcept;

    /// Ensure capacity for `num_new_tokens` to be appended to `seq_id`.
    /// Returns false without modifying state if free blocks are insufficient (triggers preemption).
    [[nodiscard]] bool can_append(SequenceId seq_id, int64_t num_new_tokens = 1) const;

    /// Allocate/materialize physical blocks required to append `num_new_tokens` to `seq_id`.
    /// Automatically performs Copy-on-Write materialization if writing into a shared partial block.
    /// Returns false if OOM (free pool exhausted).
    [[nodiscard]] bool append_slots(SequenceId seq_id, int64_t num_new_tokens = 1);

    /// Explicitly materialize a private copy of `logical_block_idx` for `seq_id` if ref_count > 1.
    /// Returns the (possibly new) physical BlockId, or kInvalidBlock if OOM.
    [[nodiscard]] BlockId cow_materialize(SequenceId seq_id, size_t logical_block_idx);

    // -------------------------------------------------------------------------
    // Direct physical block ref-counting (for RadixPrefixCache integration)
    // -------------------------------------------------------------------------

    /// Allocate a standalone physical block (ref_count = 1). Returns kInvalidBlock if OOM.
    [[nodiscard]] BlockId allocate_block();

    /// Increment ref_count of a live physical block.
    void retain_block(BlockId block_id);

    /// Decrement ref_count; returns block to free_list when ref_count reaches 0.
    void release_block(BlockId block_id);

    // -------------------------------------------------------------------------
    // OOM Preemption (SwapToHostRam vs Recompute)
    // -------------------------------------------------------------------------

    /// Preempt `seq_id` to reclaim its physical KV blocks under memory pressure.
    /// Returns number of physical blocks freed back into the pool.
    size_t preempt_sequence(SequenceId seq_id, PreemptionPolicy policy);

    /// Restore a previously swapped-out sequence back into physical KV blocks.
    /// Returns false if insufficient free blocks exist right now.
    [[nodiscard]] bool swap_in_sequence(SequenceId seq_id);

    // -------------------------------------------------------------------------
    // Physical & logical KV slot accessors
    // -------------------------------------------------------------------------

    [[nodiscard]] bool has_sequence(SequenceId seq_id) const;
    [[nodiscard]] const BlockTable& block_table(SequenceId seq_id) const;

    /// Mutable pointer to K/V vector [kv_dim] at physical `(block_id, layer, slot_in_block)`.
    float* k_slot_physical(BlockId block_id, int64_t layer, int64_t slot_in_block) noexcept;
    float* v_slot_physical(BlockId block_id, int64_t layer, int64_t slot_in_block) noexcept;
    [[nodiscard]] const float* k_slot_physical(BlockId block_id, int64_t layer, int64_t slot_in_block) const noexcept;
    [[nodiscard]] const float* v_slot_physical(BlockId block_id, int64_t layer, int64_t slot_in_block) const noexcept;

    /// Write K and V vectors for `(seq_id, layer, token_pos)` with automatic CoW protection.
    void write_kv(SequenceId seq_id,
                  int64_t layer,
                  int64_t token_pos,
                  const float* k_vec,
                  const float* v_vec);

    /// Read K/V pointer for `(seq_id, layer, token_pos)` (read-only, zero-copy).
    [[nodiscard]] const float* read_k(SequenceId seq_id, int64_t layer, int64_t token_pos) const;
    [[nodiscard]] const float* read_v(SequenceId seq_id, int64_t layer, int64_t token_pos) const;

    /// Execute online-softmax GQA attention directly over a sequence's non-contiguous BlockTable.
    void paged_gqa_attention_step(SequenceId seq_id,
                                  int64_t layer,
                                  const float* q,
                                  int64_t attend_len,
                                  float* out) const;

    // -------------------------------------------------------------------------
    // Telemetry & fragmentation comparison
    // -------------------------------------------------------------------------

    [[nodiscard]] KVCacheMetrics metrics() const;

    /// Compute waste ratio that a naive contiguous static pre-allocator reserving
    /// `max_seq_len` per active sequence would suffer on the exact same active lengths.
    [[nodiscard]] double naive_contiguous_waste_ratio(int64_t static_max_seq_len) const;

private:
    struct SwappedSequence {
        int64_t num_tokens = 0;
        size_t num_blocks = 0;
        std::vector<float> k_payload;  // [num_blocks * block_floats_]
        std::vector<float> v_payload;  // [num_blocks * block_floats_]
    };

    void copy_physical_block(BlockId src, BlockId dst) noexcept;
    [[nodiscard]] size_t required_new_blocks_for_append(const BlockTable& bt,
                                                        int64_t num_new_tokens) const noexcept;

    ModelConfig config_;
    size_t num_blocks_ = 0;
    int64_t block_size_ = 16;
    int64_t num_layers_ = 0;
    int64_t kv_dim_ = 0;
    size_t block_floats_ = 0;  // num_layers * block_size * kv_dim (per K or V)

    // Unified contiguous backing store for physical K and V pools:
    //   offset(block, layer, slot) = ((block * num_layers + layer) * block_size + slot) * kv_dim
    std::vector<float> k_pool_;
    std::vector<float> v_pool_;
    std::vector<BlockId> free_list_;
    std::vector<uint32_t> ref_counts_;

    std::unordered_map<SequenceId, BlockTable> sequences_;
    std::unordered_map<SequenceId, SwappedSequence> swap_space_;

    // Counters
    uint64_t cow_copies_ = 0;
    uint64_t swaps_out_ = 0;
    uint64_t swaps_in_ = 0;
    uint64_t bytes_swapped_out_ = 0;
    uint64_t bytes_swapped_in_ = 0;
    uint64_t recompute_preemptions_ = 0;
};

}  // namespace infercore
