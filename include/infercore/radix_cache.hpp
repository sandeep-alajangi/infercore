#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

#include "infercore/kv_cache.hpp"

namespace infercore {

using RadixNodeHandle = uint64_t;
inline constexpr RadixNodeHandle kInvalidRadixHandle = 0;

/// Fixed-length block of `block_size` token IDs used as an atomic radix-tree key unit.
struct TokenBlockKey {
    std::vector<int32_t> tokens;
    uint64_t hash = 0;

    static TokenBlockKey make(std::span<const int32_t> block_tokens);
    bool operator==(const TokenBlockKey& other) const noexcept {
        return hash == other.hash && tokens == other.tokens;
    }
};

struct TokenBlockKeyHash {
    size_t operator()(const TokenBlockKey& k) const noexcept {
        return static_cast<size_t>(k.hash);
    }
};

/// Result of matching a prompt's token sequence against RadixPrefixCache.
struct PrefixMatchResult {
    std::vector<BlockId> matched_blocks;          // Physical KV blocks to share via CoW
    size_t matched_tokens = 0;                    // matched_blocks.size() * block_size
    RadixNodeHandle pinned_handle = kInvalidRadixHandle;  // Non-zero when pin=true & matched > 0
};

/// Telemetry snapshot for RadixPrefixCache.
struct RadixCacheMetrics {
    size_t cached_blocks = 0;
    size_t num_nodes = 0;
    size_t pinned_nodes = 0;

    uint64_t lookups = 0;
    uint64_t prefix_hits = 0;          // Lookups that matched >= 1 block
    uint64_t query_tokens = 0;
    uint64_t saved_prefill_tokens = 0;
    uint64_t insertions = 0;
    uint64_t node_splits = 0;
    uint64_t evicted_blocks = 0;
    uint64_t evicted_nodes = 0;

    [[nodiscard]] double token_hit_rate() const noexcept {
        return (query_tokens > 0)
                   ? static_cast<double>(saved_prefill_tokens) / static_cast<double>(query_tokens)
                   : 0.0;
    }
    [[nodiscard]] double request_hit_rate() const noexcept {
        return (lookups > 0)
                   ? static_cast<double>(prefix_hits) / static_cast<double>(lookups)
                   : 0.0;
    }
};

/// SGLang-style Compressed Radix-Tree Prefix Cache backed by PagedKVCache physical blocks.
///
/// Key properties:
///   - Stores complete `block_size`-aligned token prefixes mapped directly to reference-counted
///     physical KV blocks in `PagedKVCache`.
///   - Compressed edges split dynamically (`split_node`) whenever a new prefix diverges mid-edge,
///     conserving physical block reference counts with zero KV tensor copying.
///   - Active requests pin their matched prefix path (`pin_count > 0`) so in-flight blocks can
///     never be evicted.
///   - Leaf-first cost-aware LRU eviction (`evict`) reclaims unpinned leaf blocks when KV memory
///     runs low, favoring eviction of stale low-reuse leaves over hot shared system prompts.
class RadixPrefixCache {
public:
    /// `cost_weight == 0.0` yields strict LRU; positive values weight reuse frequency & depth.
    explicit RadixPrefixCache(PagedKVCache& kv_cache, double cost_weight = 4.0);
    ~RadixPrefixCache();

    RadixPrefixCache(const RadixPrefixCache&) = delete;
    RadixPrefixCache& operator=(const RadixPrefixCache&) = delete;

    /// Match the longest cached block-aligned prefix of `tokens`.
    /// - If `leave_one_token_uncached` is true (standard causal LLM serving), ensures at least 1
    ///   token remains to run forward and emit next-token logits.
    /// - If `pin` is true, pins all matched nodes along the path to root (caller must call `unpin`).
    [[nodiscard]] PrefixMatchResult match_prefix(std::span<const int32_t> tokens,
                                                 bool pin = true,
                                                 bool leave_one_token_uncached = true);

    /// Insert a completed sequence's full block-aligned token prefix and its corresponding
    /// physical KV `BlockId`s into the radix tree.
    /// Increments ref_count in `PagedKVCache` for every newly cached physical block.
    /// Returns number of newly cached physical blocks added to the tree.
    size_t insert_prefix(std::span<const int32_t> tokens, std::span<const BlockId> physical_blocks);

    /// Release a pin previously acquired by `match_prefix(..., pin=true)`.
    void unpin(RadixNodeHandle handle);

    /// Evict up to `num_blocks_to_evict` unpinned physical blocks using leaf-first cost-aware LRU.
    /// Returns actual number of physical blocks evicted and released back to `PagedKVCache`.
    size_t evict(size_t num_blocks_to_evict);

    /// Release all cached nodes (must have zero active pins).
    void clear();

    [[nodiscard]] RadixCacheMetrics metrics() const;
    [[nodiscard]] size_t cached_block_count() const noexcept { return cached_blocks_; }
    [[nodiscard]] int64_t block_size() const noexcept { return block_size_; }

private:
    struct RadixNode {
        RadixNodeHandle id = kInvalidRadixHandle;
        RadixNode* parent = nullptr;
        std::vector<TokenBlockKey> key_blocks;  // Edge label (length m >= 1, empty for root)
        std::vector<BlockId> kv_blocks;         // Physical KV BlockIds (length m)
        std::unordered_map<TokenBlockKey, std::unique_ptr<RadixNode>, TokenBlockKeyHash> children;
        uint32_t pin_count = 0;     // Total active pins at this node or in its subtree
        uint32_t direct_pins = 0;   // Pins acquired directly on this exact node handle
        uint64_t last_access_tick = 0;
        uint64_t hit_count = 0;
        size_t depth_blocks = 0;  // Cumulative blocks from root to end of this node
    };

    /// Split `node` at `split_idx` in (0, node->key_blocks.size()):
    /// Creates a new parent node holding [0, split_idx) and shrinks `node` in-place to [split_idx, end),
    /// preserving `node->id` and `pin_count` invariants across all active handles!
    RadixNode* split_node(RadixNode* node, size_t split_idx);

    void pin_to_root(RadixNode* node) noexcept;
    void unpin_to_root(RadixNode* node) noexcept;
    void touch_to_root(RadixNode* node) noexcept;
    void release_subtree_blocks(RadixNode* node);
    [[nodiscard]] double retention_score(const RadixNode* leaf) const noexcept;
    void collect_evictable_leaves(RadixNode* node, std::vector<RadixNode*>& leaves) const;

    PagedKVCache& kv_cache_;
    int64_t block_size_ = 16;
    double cost_weight_ = 4.0;

    std::unique_ptr<RadixNode> root_;
    std::unordered_map<RadixNodeHandle, RadixNode*> id_index_;
    RadixNodeHandle next_id_ = 1;
    uint64_t clock_tick_ = 0;

    size_t cached_blocks_ = 0;
    uint64_t lookups_ = 0;
    uint64_t prefix_hits_ = 0;
    uint64_t query_tokens_ = 0;
    uint64_t saved_prefill_tokens_ = 0;
    uint64_t insertions_ = 0;
    uint64_t node_splits_ = 0;
    uint64_t evicted_blocks_ = 0;
    uint64_t evicted_nodes_ = 0;
};

}  // namespace infercore
