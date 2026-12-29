#include "infercore/radix_cache.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace infercore {

namespace {

// FNV-1a + SplitMix64 mixing for low-collision token-block hashing.
uint64_t hash_token_block(std::span<const int32_t> tokens) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (int32_t t : tokens) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(t));
        h *= 0x100000001B3ULL;
    }
    h ^= (h >> 30);
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= (h >> 27);
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

std::vector<TokenBlockKey> chunk_into_block_keys(std::span<const int32_t> tokens,
                                                 int64_t block_size,
                                                 size_t max_blocks) {
    const size_t bs = static_cast<size_t>(block_size);
    const size_t full = std::min(tokens.size() / bs, max_blocks);
    std::vector<TokenBlockKey> out;
    out.reserve(full);
    for (size_t b = 0; b < full; ++b) {
        out.push_back(TokenBlockKey::make(tokens.subspan(b * bs, bs)));
    }
    return out;
}

}  // namespace

TokenBlockKey TokenBlockKey::make(std::span<const int32_t> block_tokens) {
    TokenBlockKey k;
    k.tokens.assign(block_tokens.begin(), block_tokens.end());
    k.hash = hash_token_block(block_tokens);
    return k;
}

RadixPrefixCache::RadixPrefixCache(PagedKVCache& kv_cache, double cost_weight)
    : kv_cache_(kv_cache), block_size_(kv_cache.block_size()), cost_weight_(cost_weight) {
    root_ = std::make_unique<RadixNode>();
    root_->id = next_id_++;
    id_index_[root_->id] = root_.get();
}

RadixPrefixCache::~RadixPrefixCache() {
    release_subtree_blocks(root_.get());
}

void RadixPrefixCache::release_subtree_blocks(RadixNode* node) {
    if (!node) return;
    for (auto& [_, child] : node->children) {
        release_subtree_blocks(child.get());
    }
    for (BlockId bid : node->kv_blocks) {
        kv_cache_.release_block(bid);
    }
    node->kv_blocks.clear();
    node->key_blocks.clear();
    node->children.clear();
}

void RadixPrefixCache::clear() {
    for (const auto& [_, node] : id_index_) {
        if (node != root_.get() && node->pin_count > 0) {
            throw std::logic_error("RadixPrefixCache::clear called while nodes are still pinned");
        }
    }
    release_subtree_blocks(root_.get());
    id_index_.clear();
    id_index_[root_->id] = root_.get();
    cached_blocks_ = 0;
}

void RadixPrefixCache::pin_to_root(RadixNode* node) noexcept {
    RadixNode* cur = node;
    while (cur != nullptr && cur != root_.get()) {
        ++cur->pin_count;
        cur = cur->parent;
    }
}

void RadixPrefixCache::unpin_to_root(RadixNode* node) noexcept {
    RadixNode* cur = node;
    while (cur != nullptr && cur != root_.get()) {
        if (cur->pin_count > 0) {
            --cur->pin_count;
        }
        cur = cur->parent;
    }
}

void RadixPrefixCache::touch_to_root(RadixNode* node) noexcept {
    const uint64_t tick = ++clock_tick_;
    RadixNode* cur = node;
    while (cur != nullptr && cur != root_.get()) {
        cur->last_access_tick = tick;
        ++cur->hit_count;
        cur = cur->parent;
    }
}

RadixPrefixCache::RadixNode* RadixPrefixCache::split_node(RadixNode* node, size_t split_idx) {
    if (!node || node == root_.get() || split_idx == 0 || split_idx >= node->key_blocks.size()) {
        throw std::invalid_argument("Invalid split_node arguments");
    }

    RadixNode* parent = node->parent;
    const TokenBlockKey orig_first_key = node->key_blocks[0];

    // Detach `node` unique_ptr from its parent cleanly.
    auto parent_it = parent->children.find(orig_first_key);
    if (parent_it == parent->children.end() || parent_it->second.get() != node) {
        throw std::logic_error("RadixPrefixCache corrupted parent->child edge during split");
    }
    std::unique_ptr<RadixNode> lower_owned = std::move(parent_it->second);
    parent->children.erase(parent_it);

    // Create `upper` node holding prefix [0, split_idx).
    auto upper = std::make_unique<RadixNode>();
    upper->id = next_id_++;
    upper->parent = parent;
    upper->key_blocks.assign(node->key_blocks.begin(),
                             node->key_blocks.begin() + static_cast<std::ptrdiff_t>(split_idx));
    upper->kv_blocks.assign(node->kv_blocks.begin(),
                            node->kv_blocks.begin() + static_cast<std::ptrdiff_t>(split_idx));
    upper->pin_count = node->pin_count;  // Every active request pinned at/below `node` passes through `upper`.
    upper->direct_pins = 0;              // Direct pin handles stay attached to `node` (which keeps its ID).
    upper->last_access_tick = node->last_access_tick;
    upper->hit_count = node->hit_count;
    upper->depth_blocks = parent->depth_blocks + split_idx;

    // Shrink `node` in-place to suffix [split_idx, end) — keeps its existing `node->id` valid!
    node->key_blocks.erase(node->key_blocks.begin(),
                           node->key_blocks.begin() + static_cast<std::ptrdiff_t>(split_idx));
    node->kv_blocks.erase(node->kv_blocks.begin(),
                          node->kv_blocks.begin() + static_cast<std::ptrdiff_t>(split_idx));
    node->parent = upper.get();

    const TokenBlockKey lower_first_key = node->key_blocks[0];
    RadixNode* upper_raw = upper.get();
    id_index_[upper_raw->id] = upper_raw;

    upper_raw->children.emplace(lower_first_key, std::move(lower_owned));
    parent->children.emplace(orig_first_key, std::move(upper));
    ++node_splits_;
    return upper_raw;
}

PrefixMatchResult RadixPrefixCache::match_prefix(std::span<const int32_t> tokens,
                                                 bool pin,
                                                 bool leave_one_token_uncached) {
    ++lookups_;
    query_tokens_ += tokens.size();

    PrefixMatchResult result;
    const size_t bs = static_cast<size_t>(block_size_);
    if (tokens.size() < bs) {
        return result;
    }

    size_t max_matchable_blocks = tokens.size() / bs;
    if (leave_one_token_uncached && max_matchable_blocks * bs == tokens.size()) {
        --max_matchable_blocks;
    }
    if (max_matchable_blocks == 0) {
        return result;
    }

    const std::vector<TokenBlockKey> query_keys =
        chunk_into_block_keys(tokens, block_size_, max_matchable_blocks);

    RadixNode* cur = root_.get();
    RadixNode* touch_target = root_.get();
    size_t q_idx = 0;

    while (q_idx < query_keys.size()) {
        auto it = cur->children.find(query_keys[q_idx]);
        if (it == cur->children.end()) {
            break;
        }
        RadixNode* child = it->second.get();
        size_t matched_in_edge = 0;
        while (matched_in_edge < child->key_blocks.size() &&
               (q_idx + matched_in_edge) < query_keys.size() &&
               child->key_blocks[matched_in_edge] == query_keys[q_idx + matched_in_edge]) {
            ++matched_in_edge;
        }

        if (matched_in_edge == child->key_blocks.size()) {
            // Matched entire compressed edge.
            result.matched_blocks.insert(result.matched_blocks.end(),
                                         child->kv_blocks.begin(), child->kv_blocks.end());
            q_idx += matched_in_edge;
            cur = child;
            touch_target = child;
        } else {
            // Partial match inside compressed edge: split if pinning so pin_count stays exact!
            if (pin && matched_in_edge > 0) {
                RadixNode* upper = split_node(child, matched_in_edge);
                result.matched_blocks.insert(result.matched_blocks.end(),
                                             upper->kv_blocks.begin(), upper->kv_blocks.end());
                cur = upper;
                touch_target = upper;
            } else {
                result.matched_blocks.insert(
                    result.matched_blocks.end(), child->kv_blocks.begin(),
                    child->kv_blocks.begin() + static_cast<std::ptrdiff_t>(matched_in_edge));
                if (matched_in_edge > 0) {
                    // Refresh LRU recency on the partially matched child node too.
                    touch_target = child;
                }
            }
            q_idx += matched_in_edge;
            break;
        }
    }

    result.matched_tokens = result.matched_blocks.size() * bs;
    if (!result.matched_blocks.empty()) {
        ++prefix_hits_;
        saved_prefill_tokens_ += result.matched_tokens;
        touch_to_root(touch_target);
        if (pin && cur != root_.get()) {
            ++cur->direct_pins;
            pin_to_root(cur);
            result.pinned_handle = cur->id;
        }
    }
    return result;
}

size_t RadixPrefixCache::insert_prefix(std::span<const int32_t> tokens,
                                       std::span<const BlockId> physical_blocks) {
    ++insertions_;
    const size_t bs = static_cast<size_t>(block_size_);
    const size_t num_full_blocks = std::min(tokens.size() / bs, physical_blocks.size());
    if (num_full_blocks == 0) return 0;

    const std::vector<TokenBlockKey> keys = chunk_into_block_keys(tokens, block_size_, num_full_blocks);

    RadixNode* cur = root_.get();
    size_t idx = 0;
    size_t added_blocks = 0;

    while (idx < keys.size()) {
        auto it = cur->children.find(keys[idx]);
        if (it == cur->children.end()) {
            // Create a single compressed leaf holding all remaining blocks [idx, end).
            auto leaf = std::make_unique<RadixNode>();
            leaf->id = next_id_++;
            leaf->parent = cur;
            const size_t rem = keys.size() - idx;
            leaf->key_blocks.assign(keys.begin() + static_cast<std::ptrdiff_t>(idx), keys.end());
            leaf->kv_blocks.assign(physical_blocks.begin() + static_cast<std::ptrdiff_t>(idx),
                                   physical_blocks.begin() + static_cast<std::ptrdiff_t>(keys.size()));
            size_t retained = 0;
            try {
                for (BlockId bid : leaf->kv_blocks) {
                    kv_cache_.retain_block(bid);
                    ++retained;
                }
            } catch (...) {
                for (size_t ri = 0; ri < retained; ++ri) {
                    kv_cache_.release_block(leaf->kv_blocks[ri]);
                }
                throw;
            }
            leaf->last_access_tick = ++clock_tick_;
            leaf->hit_count = 1;
            leaf->depth_blocks = cur->depth_blocks + rem;

            RadixNode* leaf_raw = leaf.get();
            id_index_[leaf_raw->id] = leaf_raw;
            const TokenBlockKey edge_key = leaf_raw->key_blocks[0];
            cur->children.emplace(edge_key, std::move(leaf));

            cached_blocks_ += rem;
            added_blocks += rem;
            touch_to_root(cur);
            break;
        }

        RadixNode* child = it->second.get();
        size_t matched = 0;
        while (matched < child->key_blocks.size() &&
               (idx + matched) < keys.size() &&
               child->key_blocks[matched] == keys[idx + matched]) {
            ++matched;
        }

        if (matched == child->key_blocks.size()) {
            // Full edge already cached; descend.
            idx += matched;
            cur = child;
            if (idx == keys.size()) {
                touch_to_root(cur);
            }
        } else {
            // Diverged mid-edge: split child at `matched`, then continue inserting suffix from `upper`.
            RadixNode* upper = split_node(child, matched);
            idx += matched;
            cur = upper;
        }
    }

    return added_blocks;
}

void RadixPrefixCache::unpin(RadixNodeHandle handle) {
    if (handle == kInvalidRadixHandle) return;
    auto it = id_index_.find(handle);
    if (it == id_index_.end()) {
        throw std::out_of_range("RadixPrefixCache::unpin unknown node handle");
    }
    RadixNode* node = it->second;
    if (node->direct_pins == 0) {
        throw std::logic_error("RadixPrefixCache::unpin called on handle with zero direct pins (double-unpin)");
    }
    --node->direct_pins;
    unpin_to_root(node);
}

double RadixPrefixCache::retention_score(const RadixNode* leaf) const noexcept {
    // Lower score => evicted FIRST.
    // Combines recency (last_access_tick) with cost-aware reuse bonus (hit_count, edge size, and prefix depth).
    const double recompute_weight =
        static_cast<double>(leaf->key_blocks.size()) + 0.25 * static_cast<double>(leaf->depth_blocks);
    const double reuse_bonus =
        cost_weight_ * std::log2(1.0 + static_cast<double>(leaf->hit_count)) * recompute_weight;
    return static_cast<double>(leaf->last_access_tick) + reuse_bonus;
}

void RadixPrefixCache::collect_evictable_leaves(RadixNode* node,
                                                std::vector<RadixNode*>& leaves) const {
    if (!node) return;
    if (node != root_.get() && node->children.empty()) {
        if (node->pin_count == 0) {
            leaves.push_back(node);
        }
        return;
    }
    for (const auto& [_, child] : node->children) {
        collect_evictable_leaves(child.get(), leaves);
    }
}

size_t RadixPrefixCache::evict(size_t num_blocks_to_evict) {
    size_t evicted = 0;
    while (evicted < num_blocks_to_evict) {
        std::vector<RadixNode*> leaves;
        collect_evictable_leaves(root_.get(), leaves);
        if (leaves.empty()) {
            break;  // All remaining cached blocks are pinned by active requests!
        }

        // Select evictable leaf with minimum retention score.
        auto victim_it = std::min_element(
            leaves.begin(), leaves.end(),
            [this](const RadixNode* a, const RadixNode* b) {
                const double sa = retention_score(a);
                const double sb = retention_score(b);
                if (sa != sb) return sa < sb;
                return a->id < b->id;  // Deterministic tie-break
            });
        RadixNode* victim = *victim_it;
        const size_t remaining = num_blocks_to_evict - evicted;

        if (victim->kv_blocks.size() <= remaining) {
            // Evict entire leaf node and detach from parent.
            const size_t n = victim->kv_blocks.size();
            for (BlockId bid : victim->kv_blocks) {
                kv_cache_.release_block(bid);
            }
            evicted += n;
            cached_blocks_ -= n;
            evicted_blocks_ += n;
            ++evicted_nodes_;

            RadixNode* parent = victim->parent;
            const TokenBlockKey edge_key = victim->key_blocks[0];
            id_index_.erase(victim->id);
            parent->children.erase(edge_key);
        } else {
            // Truncate suffix of leaf edge by exactly `remaining` blocks.
            for (size_t i = 0; i < remaining; ++i) {
                const BlockId bid = victim->kv_blocks.back();
                kv_cache_.release_block(bid);
                victim->kv_blocks.pop_back();
                victim->key_blocks.pop_back();
            }
            victim->depth_blocks -= remaining;
            evicted += remaining;
            cached_blocks_ -= remaining;
            evicted_blocks_ += remaining;
        }
    }
    return evicted;
}

RadixCacheMetrics RadixPrefixCache::metrics() const {
    RadixCacheMetrics m;
    m.cached_blocks = cached_blocks_;
    m.num_nodes = id_index_.size();
    for (const auto& [_, node] : id_index_) {
        if (node != root_.get() && node->pin_count > 0) {
            ++m.pinned_nodes;
        }
    }
    m.lookups = lookups_;
    m.prefix_hits = prefix_hits_;
    m.query_tokens = query_tokens_;
    m.saved_prefill_tokens = saved_prefill_tokens_;
    m.insertions = insertions_;
    m.node_splits = node_splits_;
    m.evicted_blocks = evicted_blocks_;
    m.evicted_nodes = evicted_nodes_;
    return m;
}

}  // namespace infercore
