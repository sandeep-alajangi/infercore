#include "test_harness.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

#include "infercore/kv_cache.hpp"
#include "infercore/radix_cache.hpp"
#include "infercore/transformer.hpp"

using namespace infercore;

namespace {

std::vector<int32_t> make_tokens(int32_t base, size_t count) {
    std::vector<int32_t> v(count);
    for (size_t i = 0; i < count; ++i) {
        v[i] = base + static_cast<int32_t>(i);
    }
    return v;
}

}  // namespace

INFERCORE_TEST(radix_tree_splits_and_multi_turn_prefix_reuse) {
    const ModelConfig cfg = ModelConfig::tiny_test();
    PagedKVCache kv(cfg, /*num_blocks=*/64, /*block_size=*/16);
    RadixPrefixCache radix(kv, /*cost_weight=*/4.0);

    // Turn 1: System prompt (32 tokens = 2 blocks) + User Q1 (32 tokens = 2 blocks) = 64 tokens.
    std::vector<int32_t> sys_prompt = make_tokens(100, 32);
    std::vector<int32_t> turn1 = sys_prompt;
    auto q1 = make_tokens(500, 32);
    turn1.insert(turn1.end(), q1.begin(), q1.end());

    kv.create_sequence(1);
    EXPECT_TRUE(kv.append_slots(1, static_cast<int64_t>(turn1.size())));
    const size_t added1 = radix.insert_prefix(turn1, kv.block_table(1).blocks);
    EXPECT_EQ(added1, 4u);
    EXPECT_EQ(radix.cached_block_count(), 4u);
    kv.free_sequence(1);
    // Physical blocks remain alive in RadixPrefixCache (ref_count == 1)!
    EXPECT_EQ(kv.free_block_count(), 60u);

    // Turn 2: Same system prompt (32 tokens) + DIFFERENT User Q2 (20 tokens) -> triggers exact node split!
    std::vector<int32_t> turn2 = sys_prompt;
    auto q2 = make_tokens(900, 20);
    turn2.insert(turn2.end(), q2.begin(), q2.end());

    const PrefixMatchResult hit2 = radix.match_prefix(turn2, /*pin=*/true);
    EXPECT_EQ(hit2.matched_blocks.size(), 2u);
    EXPECT_EQ(hit2.matched_tokens, 32u);
    EXPECT_TRUE(hit2.pinned_handle != kInvalidRadixHandle);
    EXPECT_EQ(radix.metrics().node_splits, 1u);

    // Attach matched blocks to seq 2 via zero-copy CoW and append only the 20 new tokens!
    kv.create_sequence_with_prefix(2, hit2.matched_blocks, static_cast<int64_t>(hit2.matched_tokens));
    EXPECT_TRUE(kv.append_slots(2, 20));
    // Insert turn2's full 3 blocks (48 tokens -> 2 shared + 1 new block!)
    const size_t added2 = radix.insert_prefix(turn2, kv.block_table(2).blocks);
    EXPECT_EQ(added2, 1u);
    EXPECT_EQ(radix.cached_block_count(), 5u);

    radix.unpin(hit2.pinned_handle);
    kv.free_sequence(2);

    // Turn 3: Follow-up on Turn 1 (64 shared tokens + 12 new tokens) hits ALL 4 blocks!
    std::vector<int32_t> turn3 = turn1;
    auto followup = make_tokens(1500, 12);
    turn3.insert(turn3.end(), followup.begin(), followup.end());
    const PrefixMatchResult hit3 = radix.match_prefix(turn3, /*pin=*/false);
    EXPECT_EQ(hit3.matched_blocks.size(), 4u);
    EXPECT_EQ(hit3.matched_tokens, 64u);

    const auto m = radix.metrics();
    EXPECT_EQ(m.lookups, 2u);
    EXPECT_EQ(m.prefix_hits, 2u);
    EXPECT_EQ(m.saved_prefill_tokens, 96u);
    EXPECT_TRUE(m.token_hit_rate() > 0.70);

    radix.clear();
    EXPECT_EQ(kv.free_block_count(), 64u);
}

INFERCORE_TEST(radix_tree_pin_protection_and_cost_aware_lru_eviction) {
    const ModelConfig cfg = ModelConfig::tiny_test();
    PagedKVCache kv(cfg, /*num_blocks=*/32, /*block_size=*/16);
    RadixPrefixCache radix(kv, /*cost_weight=*/8.0);

    // Insert 3 disjoint prefixes:
    //   A (2 blocks) — hot shared system prompt (accessed 5 times)
    //   B (2 blocks) — cold one-shot prompt (accessed once, unpinned)
    //   C (2 blocks) — actively running request (pinned!)
    auto tok_a = make_tokens(1000, 32);
    auto tok_b = make_tokens(2000, 32);
    auto tok_c = make_tokens(3000, 32);

    auto insert_seq = [&](SequenceId sid, const std::vector<int32_t>& toks) {
        kv.create_sequence(sid);
        EXPECT_TRUE(kv.append_slots(sid, static_cast<int64_t>(toks.size())));
        radix.insert_prefix(toks, kv.block_table(sid).blocks);
        kv.free_sequence(sid);
    };

    insert_seq(1, tok_a);
    insert_seq(2, tok_b);
    insert_seq(3, tok_c);
    EXPECT_EQ(radix.cached_block_count(), 6u);
    EXPECT_EQ(kv.free_block_count(), 26u);

    // Make A hot via repeated lookups (append 1 extra token so leave_one_token_uncached matches full 2 blocks).
    std::vector<int32_t> query_a = tok_a;
    query_a.push_back(7);
    for (int i = 0; i < 5; ++i) {
        auto h = radix.match_prefix(query_a, /*pin=*/false);
        EXPECT_EQ(h.matched_blocks.size(), 2u);
    }

    // Pin C so it cannot be evicted.
    std::vector<int32_t> query_c = tok_c;
    query_c.push_back(9);
    auto pin_c = radix.match_prefix(query_c, /*pin=*/true);
    EXPECT_EQ(pin_c.matched_blocks.size(), 2u);

    // Evict 2 blocks: MUST evict cold leaf B first, preserving both pinned C and hot A!
    const size_t evicted1 = radix.evict(2);
    EXPECT_EQ(evicted1, 2u);
    EXPECT_EQ(radix.cached_block_count(), 4u);

    std::vector<int32_t> query_b = tok_b;
    query_b.push_back(8);
    EXPECT_EQ(radix.match_prefix(query_b, false).matched_blocks.size(), 0u);  // B evicted!
    EXPECT_EQ(radix.match_prefix(query_a, false).matched_blocks.size(), 2u);  // A retained!

    // Request evicting 10 more blocks: A (2 blocks) can be evicted, but pinned C (2 blocks) MUST survive!
    const size_t evicted2 = radix.evict(10);
    EXPECT_EQ(evicted2, 2u);
    EXPECT_EQ(radix.cached_block_count(), 2u);
    EXPECT_EQ(radix.match_prefix(query_c, false).matched_blocks.size(), 2u);  // C protected!

    // Unpin C and evict remaining 2 blocks -> 100% of physical blocks reclaimed!
    radix.unpin(pin_c.pinned_handle);
    EXPECT_EQ(radix.evict(2), 2u);
    EXPECT_EQ(radix.cached_block_count(), 0u);
    EXPECT_EQ(kv.free_block_count(), 32u);
}

INFERCORE_TEST(radix_prefix_cache_exact_paged_attention_equivalence) {
    const ModelConfig cfg = ModelConfig::tiny_test();
    PagedKVCache kv(cfg, /*num_blocks=*/32, /*block_size=*/16);
    RadixPrefixCache radix(kv);

    const int64_t kv_dim = cfg.kv_dim();
    const int64_t q_dim = cfg.q_dim();

    // Populate request 1 with 32-token prefix + 4-token suffix = 36 tokens.
    const std::vector<int32_t> prefix = make_tokens(42, 32);
    std::vector<int32_t> req1_toks = prefix;
    req1_toks.insert(req1_toks.end(), {10, 11, 12, 13});

    auto write_deterministic_kv = [&](SequenceId sid, int64_t start_pos,
                                      const std::vector<int32_t>& toks) {
        std::vector<float> k_v(static_cast<size_t>(kv_dim));
        std::vector<float> v_v(static_cast<size_t>(kv_dim));
        for (int64_t pos = start_pos; pos < static_cast<int64_t>(toks.size()); ++pos) {
            for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
                for (int64_t d = 0; d < kv_dim; ++d) {
                    const float base = static_cast<float>(toks[static_cast<size_t>(pos)] * 7 + pos * 3 + d + l);
                    k_v[static_cast<size_t>(d)] = std::sin(base * 0.11f);
                    v_v[static_cast<size_t>(d)] = std::cos(base * 0.07f);
                }
                kv.write_kv(sid, l, pos, k_v.data(), v_v.data());
            }
        }
    };

    kv.create_sequence(1);
    EXPECT_TRUE(kv.append_slots(1, static_cast<int64_t>(req1_toks.size())));
    write_deterministic_kv(1, 0, req1_toks);
    radix.insert_prefix(req1_toks, kv.block_table(1).blocks);
    kv.free_sequence(1);

    // Request 2 shares the 32-token prefix, adds a new 5-token suffix = 37 tokens.
    // Compare: (a) cold recomputation from scratch vs (b) radix-cached prefix reuse!
    std::vector<int32_t> req2_toks = prefix;
    req2_toks.insert(req2_toks.end(), {99, 98, 97, 96, 95});

    // (a) Cold sequence 20
    kv.create_sequence(20);
    EXPECT_TRUE(kv.append_slots(20, static_cast<int64_t>(req2_toks.size())));
    write_deterministic_kv(20, 0, req2_toks);

    // (b) Radix-cached sequence 21 (ONLY computes suffix positions [32..36]!)
    auto hit = radix.match_prefix(req2_toks, /*pin=*/true);
    EXPECT_EQ(hit.matched_tokens, 32u);
    kv.create_sequence_with_prefix(21, hit.matched_blocks, static_cast<int64_t>(hit.matched_tokens));
    EXPECT_TRUE(kv.append_slots(21, static_cast<int64_t>(req2_toks.size() - hit.matched_tokens)));
    write_deterministic_kv(21, static_cast<int64_t>(hit.matched_tokens), req2_toks);

    // Compare paged attention outputs at final position across all layers -> MUST BE BIT-EXACT!
    std::vector<float> q(static_cast<size_t>(q_dim));
    for (int64_t i = 0; i < q_dim; ++i) q[static_cast<size_t>(i)] = std::cos(static_cast<float>(i) * 0.13f);
    std::vector<float> out_cold(static_cast<size_t>(q_dim)), out_radix(static_cast<size_t>(q_dim));

    for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
        kv.paged_gqa_attention_step(20, l, q.data(), static_cast<int64_t>(req2_toks.size()), out_cold.data());
        kv.paged_gqa_attention_step(21, l, q.data(), static_cast<int64_t>(req2_toks.size()), out_radix.data());
        for (size_t i = 0; i < out_cold.size(); ++i) {
            EXPECT_NEAR(out_cold[i], out_radix[i], 1e-6f);
        }
    }

    radix.unpin(hit.pinned_handle);
    kv.free_sequence(20);
    kv.free_sequence(21);
    radix.clear();
    EXPECT_EQ(kv.free_block_count(), 32u);
}

INFERCORE_TEST(radix_double_unpin_guard_partial_lru_touch_and_rollback_regressions) {
    const ModelConfig cfg = ModelConfig::tiny_test();
    PagedKVCache kv(cfg, /*num_blocks=*/16, /*block_size=*/16);
    RadixPrefixCache radix(kv, /*cost_weight=*/0.0);  // Pure LRU so recency effect is exact

    auto tok_a = make_tokens(100, 48);  // 3 blocks on one compressed edge
    auto tok_b = make_tokens(500, 32);  // 2 blocks on second edge

    kv.create_sequence(1);
    EXPECT_TRUE(kv.append_slots(1, 48));
    radix.insert_prefix(tok_a, kv.block_table(1).blocks);
    kv.free_sequence(1);

    kv.create_sequence(2);
    EXPECT_TRUE(kv.append_slots(2, 32));
    radix.insert_prefix(tok_b, kv.block_table(2).blocks);
    kv.free_sequence(2);

    // 1. Unpinned partial match on edge A (first 2 blocks) must refresh A's LRU tick so B is evicted first!
    std::vector<int32_t> partial_a(tok_a.begin(), tok_a.begin() + 33);
    auto phit = radix.match_prefix(partial_a, /*pin=*/false);
    EXPECT_EQ(phit.matched_blocks.size(), 2u);

    EXPECT_EQ(radix.evict(2), 2u);
    // B must be evicted; A must still be cached!
    std::vector<int32_t> probe_b = tok_b;
    probe_b.push_back(1);
    EXPECT_EQ(radix.match_prefix(probe_b, false).matched_blocks.size(), 0u);
    EXPECT_EQ(radix.match_prefix(partial_a, false).matched_blocks.size(), 2u);

    // 2. Double-unpin throws logic_error and CANNOT steal another request's pin!
    std::vector<int32_t> full_a = tok_a;
    full_a.push_back(7);
    auto p1 = radix.match_prefix(full_a, /*pin=*/true);
    auto p2 = radix.match_prefix(partial_a, /*pin=*/true);  // Splits A into upper(2) -> lower(1)
    EXPECT_TRUE(p1.pinned_handle != p2.pinned_handle);

    radix.unpin(p2.pinned_handle);  // Valid first unpin on upper
    bool threw_double_unpin = false;
    try {
        radix.unpin(p2.pinned_handle);  // Second unpin MUST throw and NOT decrement p1's pin on upper!
    } catch (const std::logic_error&) {
        threw_double_unpin = true;
    }
    EXPECT_TRUE(threw_double_unpin);
    // Because p1 is still pinned at lower, upper MUST still be protected from eviction!
    EXPECT_EQ(radix.evict(3), 0u);

    radix.unpin(p1.pinned_handle);
    EXPECT_EQ(radix.evict(3), 3u);
    EXPECT_EQ(kv.free_block_count(), 16u);

    // 3. Mid-loop invalid BlockId in insert_prefix rolls back already-retained blocks!
    const BlockId valid_b = kv.allocate_block();
    const uint32_t rc_before = kv.ref_count(valid_b);
    const std::vector<BlockId> bad_blks = {valid_b, 9999};
    bool threw_insert = false;
    try {
        radix.insert_prefix(tok_b, bad_blks);
    } catch (const std::exception&) {
        threw_insert = true;
    }
    EXPECT_TRUE(threw_insert);
    EXPECT_EQ(kv.ref_count(valid_b), rc_before);
    kv.release_block(valid_b);
    EXPECT_EQ(kv.free_block_count(), 16u);
}

INFERCORE_TEST_MAIN()
