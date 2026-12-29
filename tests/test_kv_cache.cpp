#include "test_harness.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "infercore/kv_cache.hpp"
#include "infercore/transformer.hpp"

using namespace infercore;

INFERCORE_TEST(paged_kv_fragmentation_vs_naive_contiguous) {
    const ModelConfig cfg = ModelConfig::tiny_test();
    PagedKVCache paged(cfg, /*num_blocks=*/1024, /*block_size=*/16);

    // Realistic serving distribution: 48 concurrent requests with lengths between 40 and 500
    // against a static max_seq_len = 512.
    uint64_t rng = 12345;
    for (SequenceId sid = 1; sid <= 48; ++sid) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const int64_t len = 40 + static_cast<int64_t>((rng >> 33) % 460);
        paged.create_sequence(sid);
        EXPECT_TRUE(paged.append_slots(sid, len));
    }

    const KVCacheMetrics m = paged.metrics();
    const double naive_waste = paged.naive_contiguous_waste_ratio(512);
    std::cout << "  Fragmentation: naive static=" << (naive_waste * 100.0)
              << "%, paged internal=" << (m.internal_fragmentation * 100.0)
              << "%, external=" << (m.external_fragmentation * 100.0) << "%\n";

    // Naive contiguous wastes >35% of KV memory; Paged KV keeps internal fragmentation < 4% and external == 0%!
    EXPECT_TRUE(naive_waste > 0.35);
    EXPECT_TRUE(m.internal_fragmentation < 0.04);
    EXPECT_NEAR(m.external_fragmentation, 0.0, 1e-12);

    // Freeing all sequences must reclaim 100% of blocks with zero leaks.
    for (SequenceId sid = 1; sid <= 48; ++sid) {
        paged.free_sequence(sid);
    }
    EXPECT_EQ(paged.free_block_count(), paged.num_blocks());
}

INFERCORE_TEST(paged_kv_cow_fork_isolation_and_attention_equivalence) {
    const ModelConfig cfg = ModelConfig::tiny_test();
    PagedKVCache paged(cfg, /*num_blocks=*/64, /*block_size=*/16);
    ContiguousKVCache contig(cfg, 64);

    const int64_t kv_dim = cfg.kv_dim();
    const int64_t q_dim = cfg.q_dim();

    // Populate a 20-token shared prefix (spans block 0 [full 16] and block 1 [partial 4]).
    paged.create_sequence(1);
    EXPECT_TRUE(paged.append_slots(1, 20));
    EXPECT_EQ(paged.block_table(1).blocks.size(), 2u);

    std::vector<float> k_vec(static_cast<size_t>(kv_dim));
    std::vector<float> v_vec(static_cast<size_t>(kv_dim));
    for (int64_t pos = 0; pos < 20; ++pos) {
        for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
            for (int64_t d = 0; d < kv_dim; ++d) {
                k_vec[static_cast<size_t>(d)] = std::sin(static_cast<float>((pos + 1) * (d + 1) + l));
                v_vec[static_cast<size_t>(d)] = std::cos(static_cast<float>((pos + 1) * (d + 2) + l));
            }
            paged.write_kv(1, l, pos, k_vec.data(), v_vec.data());
            std::copy(k_vec.begin(), k_vec.end(), contig.k_at(l, pos));
            std::copy(v_vec.begin(), v_vec.end(), contig.v_at(l, pos));
        }
    }
    contig.advance_to(20);

    // Zero-copy CoW fork: seq 2 shares both blocks of seq 1 with ZERO extra blocks allocated!
    const size_t free_before_fork = paged.free_block_count();
    paged.fork_sequence(1, 2);
    EXPECT_EQ(paged.free_block_count(), free_before_fork);
    const BlockId shared_b0 = paged.block_table(1).blocks[0];
    const BlockId shared_b1 = paged.block_table(1).blocks[1];
    EXPECT_EQ(paged.ref_count(shared_b0), 2u);
    EXPECT_EQ(paged.ref_count(shared_b1), 2u);

    // Append 1 token to child seq 2 -> triggers CoW ONLY on partial tail block 1; block 0 stays shared!
    EXPECT_TRUE(paged.append_slots(2, 1));
    EXPECT_EQ(paged.block_table(2).blocks[0], shared_b0);
    EXPECT_EQ(paged.ref_count(shared_b0), 2u);
    EXPECT_TRUE(paged.block_table(2).blocks[1] != shared_b1);
    EXPECT_EQ(paged.ref_count(shared_b1), 1u);
    EXPECT_EQ(paged.metrics().cow_copies, 1u);

    // Write divergent token 20 into seq 2; verify seq 1's prefix tokens [0..19] remain intact!
    std::fill(k_vec.begin(), k_vec.end(), 9.5f);
    std::fill(v_vec.begin(), v_vec.end(), -7.5f);
    paged.write_kv(2, 0, 20, k_vec.data(), v_vec.data());
    EXPECT_NEAR(paged.read_k(2, 0, 20)[0], 9.5f, 1e-6f);
    EXPECT_NEAR(paged.read_k(1, 0, 19)[0], contig.k_at(0, 19)[0], 1e-6f);

    // Verify paged GQA attention on seq 1 matches contiguous GQA attention to < 1e-5!
    std::vector<float> q(static_cast<size_t>(q_dim));
    for (int64_t i = 0; i < q_dim; ++i) q[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.17f);
    std::vector<float> out_paged(static_cast<size_t>(q_dim));
    std::vector<float> out_contig(static_cast<size_t>(q_dim));

    paged.paged_gqa_attention_step(1, 0, q.data(), 20, out_paged.data());
    ops::gqa_attention_single_step(q.data(), contig.k_layer(0), contig.v_layer(0), 20,
                                   cfg.num_attention_heads, cfg.num_key_value_heads,
                                   cfg.head_dim, out_contig.data());
    for (size_t i = 0; i < out_paged.size(); ++i) {
        EXPECT_NEAR(out_paged[i], out_contig[i], 1e-5f);
    }

    // Free seq 1; block 0 stays alive (ref_count=1) for seq 2!
    paged.free_sequence(1);
    EXPECT_EQ(paged.ref_count(shared_b0), 1u);
    paged.free_sequence(2);
    EXPECT_EQ(paged.free_block_count(), paged.num_blocks());
}

INFERCORE_TEST(paged_kv_preemption_swap_and_recompute) {
    const ModelConfig cfg = ModelConfig::tiny_test();
    // Tight physical pool: only 4 blocks (64 tokens total)
    PagedKVCache paged(cfg, /*num_blocks=*/4, /*block_size=*/16);
    const int64_t kv_dim = cfg.kv_dim();

    paged.create_sequence(10);
    paged.create_sequence(20);
    EXPECT_TRUE(paged.append_slots(10, 32));  // 2 blocks
    EXPECT_TRUE(paged.append_slots(20, 32));  // 2 blocks
    EXPECT_EQ(paged.free_block_count(), 0u);

    // Write unique signature values into seq 20
    std::vector<float> kv_sig(static_cast<size_t>(kv_dim), 0.0f);
    for (int64_t p = 0; p < 32; ++p) {
        std::fill(kv_sig.begin(), kv_sig.end(), static_cast<float>(p + 100));
        paged.write_kv(20, 0, p, kv_sig.data(), kv_sig.data());
    }

    // Pool is full: seq 10 cannot append!
    EXPECT_TRUE(!paged.can_append(10, 1));
    EXPECT_TRUE(!paged.append_slots(10, 1));

    // Preempt seq 20 via SwapToHostRam -> frees 2 blocks so seq 10 can finish!
    const size_t freed = paged.preempt_sequence(20, PreemptionPolicy::SwapToHostRam);
    EXPECT_EQ(freed, 2u);
    EXPECT_TRUE(paged.block_table(20).swapped_out);
    EXPECT_TRUE(paged.append_slots(10, 17));  // Consumes 2 more blocks -> total 4 blocks for seq 10
    EXPECT_EQ(paged.free_block_count(), 0u);

    // seq 10 finishes and frees all 4 blocks
    paged.free_sequence(10);
    EXPECT_EQ(paged.free_block_count(), 4u);

    // Swap seq 20 back in and verify EVERY token's KV payload was preserved bit-exact!
    EXPECT_TRUE(paged.swap_in_sequence(20));
    EXPECT_TRUE(!paged.block_table(20).swapped_out);
    EXPECT_EQ(paged.block_table(20).num_tokens, 32);
    for (int64_t p = 0; p < 32; ++p) {
        EXPECT_NEAR(paged.read_k(20, 0, p)[0], static_cast<float>(p + 100), 1e-6f);
        EXPECT_NEAR(paged.read_v(20, 0, p)[kv_dim - 1], static_cast<float>(p + 100), 1e-6f);
    }

    // Now test Recompute preemption: drops blocks immediately and resets token length to 0.
    const size_t freed_recomp = paged.preempt_sequence(20, PreemptionPolicy::Recompute);
    EXPECT_EQ(freed_recomp, 2u);
    EXPECT_EQ(paged.block_table(20).num_tokens, 0);
    EXPECT_EQ(paged.free_block_count(), 4u);

    const auto m = paged.metrics();
    EXPECT_EQ(m.swaps_out, 1u);
    EXPECT_EQ(m.swaps_in, 1u);
    EXPECT_EQ(m.recompute_preemptions, 1u);
    EXPECT_TRUE(m.bytes_swapped_out > 0 && m.bytes_swapped_out == m.bytes_swapped_in);
}

INFERCORE_TEST(paged_kv_bounds_checks_and_prefix_rollback_regressions) {
    const ModelConfig cfg = ModelConfig::tiny_test();
    PagedKVCache paged(cfg, /*num_blocks=*/8, /*block_size=*/16);
    paged.create_sequence(1);
    EXPECT_TRUE(paged.append_slots(1, 10));

    std::vector<float> kv_dummy(static_cast<size_t>(cfg.kv_dim()), 1.0f);
    std::vector<float> q_dummy(static_cast<size_t>(cfg.q_dim()), 1.0f);
    std::vector<float> o_dummy(static_cast<size_t>(cfg.q_dim()), 0.0f);

    auto expect_throws = [](auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::exception&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    };

    // Negative / out-of-range token_pos and layer bounds checks
    expect_throws([&]() { paged.write_kv(1, 0, -1, kv_dummy.data(), kv_dummy.data()); });
    expect_throws([&]() { paged.write_kv(1, 0, 10, kv_dummy.data(), kv_dummy.data()); });
    expect_throws([&]() { paged.write_kv(1, -1, 0, kv_dummy.data(), kv_dummy.data()); });
    expect_throws([&]() { paged.write_kv(1, cfg.num_hidden_layers, 0, kv_dummy.data(), kv_dummy.data()); });
    expect_throws([&]() { (void)paged.read_k(1, 0, -1); });
    expect_throws([&]() { (void)paged.read_v(1, cfg.num_hidden_layers, 0); });
    expect_throws([&]() { paged.paged_gqa_attention_step(1, -1, q_dummy.data(), 5, o_dummy.data()); });
    expect_throws([&]() { paged.paged_gqa_attention_step(1, cfg.num_hidden_layers, q_dummy.data(), 5, o_dummy.data()); });

    // Negative prefix_tokens rejected
    const BlockId valid_blk = paged.block_table(1).blocks[0];
    expect_throws([&]() { paged.create_sequence_with_prefix(2, std::span<const BlockId>(&valid_blk, 1), -5); });

    // Mid-loop invalid BlockId rolls back already-retained ref_count (no refcount leak!)
    const uint32_t rc_before = paged.ref_count(valid_blk);
    const std::vector<BlockId> bad_prefix = {valid_blk, 9999};
    expect_throws([&]() { paged.create_sequence_with_prefix(3, bad_prefix, 32); });
    EXPECT_EQ(paged.ref_count(valid_blk), rc_before);
    EXPECT_TRUE(!paged.has_sequence(3));
}

INFERCORE_TEST_MAIN()
