#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "arena.hpp"
#include "metal_bridge.h"
#include "prefix_cache.hpp"
#include "sampler.hpp"
#include "weights.hpp"

namespace glm53 {

static inline double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct KdaLayerCache {
    Slice conv[2];      // double-buffered [3, 3, 8192] BF16 (144 KB each)
    Slice state[2];     // double-buffered [64, 128, 128] F32 (4 MB each)
    static constexpr uint32_t MAX_CAP = 16u;
    Slice cap_qkv_raw;  // [16, 3, 8192] BF16 (for zero-blit exact conv replay up to 13-tok PLD!)
    Slice cap_q;        // [16, 8192] BF16
    Slice cap_k;        // [16, 8192] BF16
    Slice cap_v;        // [16, 8192] BF16
    Slice cap_a;        // [16, 8192] BF16
    Slice cap_b;        // [16, 64] BF16
    uint32_t cap_rows = MAX_CAP;
    int cur = 0;
};

struct MlaLayerCache {
    Slice kv;        // [max_ctx, 512] BF16
    Slice ring_k;    // [4096, 128] BF16
    Slice ring_g;    // [4096, 128] BF16
    Slice pool_keys; // [max_ctx/4 + 2, 128] BF16
    static constexpr uint32_t RING_CAP = 8192u;
};

struct KVCacheSlot {
    uint32_t max_ctx = 0;
    uint32_t kv_cap = 0; // Currently allocated MLA KV rows (elastically grown up to max_ctx!)
    uint32_t seq_len = 0;
    uint32_t mtp_pos = 0;
    uint32_t pending_kda_replay = 0;
    uint32_t pending_mla_repool_from = 0, pending_mla_repool_to = 0;
    uint32_t pending_mtp_repool_from = 0, pending_mtp_repool_to = 0;
    KdaLayerCache kda[Glm53Config::NUM_LAYERS];
    MlaLayerCache mla[Glm53Config::NUM_LAYERS];
    MlaLayerCache mtp_mla;
    Slice mtp_h_save; // [4096] BF16 per-slot saved target hidden state!

    bool state_dirty = false;
    bool use_big_cap = false;
    PromptLookupDrafter pld;
    SplitMix64 rng;
    SampleParams sp;
    float accept_ema = 0.70f;
    float gamma_ema = 0.88f;
    float verify_base_ms = 17.5f;
    float verify_slope_ms = 2.8f;

    // Fixed-size per-slot state (KDA conv/state/capture + MLA ring_k/ring_g + mtp_h_save).
    // Independent of max_ctx (~345-390 MiB/slot); allocated ONCE per active slot!
    void allocate_fixed(MetalArena& arena, uint32_t max_context, bool with_mtp, uint32_t cap_rows = KdaLayerCache::MAX_CAP) {
        max_ctx = max_context;
        kv_cap = 0;
        seq_len = 0;
        mtp_pos = 0;
        pending_kda_replay = 0;
        use_big_cap = false;
        for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
            if (!Glm53Config::is_mla_layer(l)) {
                auto& k = kda[l];
                k.cap_rows = cap_rows;
                for (int b = 0; b < 2; ++b) {
                    k.conv[b]  = arena.alloc(3ull * 3ull * Glm53Config::KDA_DIM * 2ull);
                    k.state[b] = arena.alloc((size_t)Glm53Config::KDA_HEADS * Glm53Config::KDA_HD * Glm53Config::KDA_HD * sizeof(float));
                }
                k.cap_qkv_raw = arena.alloc((uint64_t)cap_rows * 3ull * Glm53Config::KDA_DIM * 2ull);
                k.cap_q = arena.alloc((uint64_t)cap_rows * Glm53Config::KDA_DIM * 2ull);
                k.cap_k = arena.alloc((uint64_t)cap_rows * Glm53Config::KDA_DIM * 2ull);
                k.cap_v = arena.alloc((uint64_t)cap_rows * Glm53Config::KDA_DIM * 2ull);
                k.cap_a = arena.alloc((uint64_t)cap_rows * Glm53Config::KDA_DIM * 2ull);
                k.cap_b = arena.alloc((uint64_t)cap_rows * Glm53Config::KDA_HEADS * 2ull);
                k.cur = 0;
            } else {
                auto& m = mla[l];
                m.kv        = Slice{};
                m.ring_k    = arena.alloc((size_t)MlaLayerCache::RING_CAP * Glm53Config::IDX_HD * 2ull);
                m.ring_g    = arena.alloc((size_t)MlaLayerCache::RING_CAP * Glm53Config::IDX_HD * 2ull);
                m.pool_keys = Slice{};
            }
        }
        if (with_mtp) {
            mtp_mla.kv        = Slice{};
            mtp_mla.ring_k    = arena.alloc((size_t)MlaLayerCache::RING_CAP * Glm53Config::IDX_HD * 2ull);
            mtp_mla.ring_g    = arena.alloc((size_t)MlaLayerCache::RING_CAP * Glm53Config::IDX_HD * 2ull);
            mtp_mla.pool_keys = Slice{};
        }
        mtp_h_save = arena.alloc((size_t)Glm53Config::H * 2ull);
    }

    // Elastic MLA KV + pool_keys allocation (12.75 KiB / token across 11 MLA + 1 MTP layers).
    void allocate_mla_kv(MetalArena& kv_arena, uint32_t capacity, bool with_mtp) {
        kv_cap = capacity;
        uint32_t max_pools = (capacity / Glm53Config::IDX_KPOOL) + 2u;
        for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
            if (Glm53Config::is_mla_layer(l)) {
                auto& m = mla[l];
                m.kv        = kv_arena.alloc((size_t)capacity * Glm53Config::MLA_KV_LORA * 2ull);
                m.pool_keys = kv_arena.alloc((size_t)max_pools * Glm53Config::IDX_HD * 2ull);
            }
        }
        if (with_mtp) {
            mtp_mla.kv        = kv_arena.alloc((size_t)capacity * Glm53Config::MLA_KV_LORA * 2ull);
            mtp_mla.pool_keys = kv_arena.alloc((size_t)max_pools * Glm53Config::IDX_HD * 2ull);
        }
    }

    void clear_mla_kv_slices() {
        kv_cap = 0;
        for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
            if (Glm53Config::is_mla_layer(l)) {
                mla[l].kv = Slice{};
                mla[l].pool_keys = Slice{};
            }
        }
        mtp_mla.kv = Slice{};
        mtp_mla.pool_keys = Slice{};
    }

    void reset() {
        seq_len = 0;
        mtp_pos = 0;
        pending_kda_replay = 0;
        use_big_cap = false;
        pending_mla_repool_from = pending_mla_repool_to = 0;
        pending_mtp_repool_from = pending_mtp_repool_to = 0;
        accept_ema = 0.70f;
        gamma_ema = 0.88f;
        verify_base_ms = 17.5f;
        verify_slope_ms = 2.8f;
        if (state_dirty) {
            for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
                if (!Glm53Config::is_mla_layer(l)) {
                    auto& k = kda[l];
                    k.cur = 0;
                    std::memset(k.conv[0].cpu_ptr, 0, k.conv[0].size);
                    std::memset(k.state[0].cpu_ptr, 0, k.state[0].size);
                }
            }
            state_dirty = false;
        } else {
            for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
                if (!Glm53Config::is_mla_layer(l)) kda[l].cur = 0;
            }
        }
    }
};

struct MtpStats {
    uint64_t cycles = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t emitted = 0;
    uint64_t pld_hits = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    void reset() { *this = {}; }
    double mean_emit() const { return cycles ? (double)emitted / (double)cycles : 1.0; }
    double accept_pct() const { return proposed ? 100.0 * (double)accepted / (double)proposed : 0.0; }
};

class Glm53Engine {
public:
    static constexpr uint32_t MAX_SLOTS = 64u;
    static constexpr uint32_t MAX_VERIFY = 256u;
    static constexpr uint32_t MAX_CHUNK = 4224u;
    static constexpr uint32_t MAX_VIS_PATCHES = 34000u; // supports up to 8500 merged tokens!

    Glm53Engine() = default;
    ~Glm53Engine() { destroy(); }

    bool init(const std::string& model_dir, const std::string& metallib_path,
              uint32_t max_ctx = 20480u, bool load_mtp = true, bool load_vision = true,
              uint32_t n_slots = MAX_SLOTS) {
        double t0 = now_s();
        max_ctx_ = max_ctx;
        num_slots_ = std::max(1u, std::min(n_slots, MAX_SLOTS));
        mm_set_qos_interactive();

        // 3-Way Parallel Cold Start: overlap Safetensors directory indexing with Metal 4.1 compile & PSO builds!
        ergo::SafetensorsIndex pre_idx;
        bool pre_idx_ok = false;
        std::thread idx_thread([&]() {
            pre_idx_ok = pre_idx.load_directory(model_dir);
        });

        ctx_ = mm_init(metallib_path.c_str());
        if (!ctx_) {
            idx_thread.join();
            fprintf(stderr, "[engine] FATAL: mm_init(%s) failed\n", metallib_path.c_str());
            return false;
        }
        MMDeviceInfo info{};
        mm_get_device_info(ctx_, &info);
        fprintf(stderr, "[engine] Metal 4.1 device: %s (%.1f GiB RAM, metal4=%u, slots=%u [lazy])\n",
                info.device_name, (double)info.memory_size / (1024.0*1024.0*1024.0), info.supports_metal4, num_slots_);

        struct PsoSpec { const char* name; MMPipeline** dst; };
        PsoSpec specs[] = {
            {"first_touch_stripe", &pso_first_touch_},
            {"embed_q8_broadcast_hc4", &pso_embed_},
            {"embed_q8_splice_hc4", &pso_embed_splice_},
            {"rms_norm_bf16", &pso_rms_},
            {"mean_hc4_rms_norm", &pso_mean_rms_},
            {"mtp_concat_norm_eh", &pso_mtp_eh_},
            {"vec_add_bf16", &pso_vec_add_},
            {"mhc_mix_proj_f32", &pso_mhc_mix_},
            {"mhc_pack_mix25_f32", &pso_mhc_pack25_},
            {"mhc_sinkhorn_collapse_norm", &pso_mhc_sink_},
            {"mhc_expand_bf16", &pso_mhc_expand_},
            {"mhc_expand_mix_f32", &pso_mhc_exp_mix_},
            {"gemv_affine_b1", &pso_aff_b1_},
            {"gemv_affine_mb", &pso_aff_mb_},
            {"gemv_q8_gu_swiglu_b1", &pso_q8_gu_b1_},
            {"limited_swiglu_pair_bf16", &pso_swiglu_pair_},
            {"gemv_bf16_b1", &pso_bf16_b1_},
            {"gemv_bf16_mb", &pso_bf16_mb_},
            {"router_topk_glm53", &pso_router_topk_},
            {"moe_q4_gu_swiglu_mb", &pso_moe_gu_},
            {"moe_q4_down_mb", &pso_moe_down_},
            {"moe_combine_add_mb", &pso_moe_comb_},
            {"kda_conv1d_silu_l2norm", &pso_kda_conv_},
            {"kda_conv1d_silu_l2norm_prefill", &pso_kda_conv_pf_},
            {"kda_conv_write_state", &pso_kda_conv_ws_},
            {"kda_precompute_g_f32", &pso_kda_preg_},
            {"kda_gated_delta_step", &pso_kda_delta_},
            {"kda_gated_delta_prefill_4dv", &pso_kda_delta_4dv_},
            {"kda_o_norm_sigmoid_gate", &pso_kda_onorm_},
            {"mla_q_embed_affine", &pso_mla_q_emb_},
            {"mla_unembed_affine", &pso_mla_unemb_},
            {"mla_kv_norm_write", &pso_mla_kv_w_},
            {"mla_indexer_k_write", &pso_mla_idx_kw_},
            {"mla_indexer_compress_pools", &pso_mla_idx_pool_},
            {"mla_indexer_score", &pso_mla_idx_score_},
            {"mla_indexer_topk_select", &pso_mla_idx_topk_},
            {"mla_sdpa_nope", &pso_mla_sdpa_},
            {"argmax_f32_stage1", &pso_argmax1_},
            {"argmax_f32_stage2", &pso_argmax2_},
            {"argmax_conf_stage1", &pso_argmax_c1_},
            {"argmax_conf_stage2", &pso_argmax_c2_},
            {"filter_top_candidates_f32", &pso_cand_filt_},
            {"gemm_affine_nax", &pso_aff_nax_},
            {"gemm_affine_nax_m128", &pso_aff_nax_m128_},
            {"gemm_affine_nax_m64", &pso_aff_nax_m64_},
            {"gemm_affine_nax_m32", &pso_aff_nax_m32_},
            {"gemm_affine_nax_m16_n32", &pso_aff_nax_m16_},
            {"gemm_bf16_nax", &pso_bf16_nax_},
            {"moe_build_buckets_glm53", &pso_moe_bkt_build_},
            {"moe_gather_sorted_x", &pso_moe_gather_},
            {"moe_q4_verify_gu_swiglu", &pso_moe_ver_gu_},
            {"moe_q4_verify_down", &pso_moe_ver_dn_},
            {"moe_q4_bucket_gu_swiglu_nax", &pso_moe_nax_gu_},
            {"moe_q4_bucket_down_nax", &pso_moe_nax_dn_},
            {"mla_indexer_score_nax", &pso_mla_idx_score_nax_},
            {"mla_sdpa_prefill_dense_nax", &pso_mla_sdpa_dense_},
            {"mla_sdpa_prefill_sparse_nax", &pso_mla_sdpa_sparse_},
            {"mla_head_affine_nax", &pso_mla_head_nax_},
            {"moe_pf_up_seg128_r3", &pso_moe_up_seg128_},
            {"moe_pf_dn_seg128_r3", &pso_moe_dn_seg128_},
            {"gemm_affine_nax_seg128_r3", &pso_aff_seg128_},
            {"mla_indexer_topk_r8", &pso_mla_idx_topk_r8_},
            {"mla_sdpa_mpp_pf_r3", &pso_mla_sdpa_mpp_r3_},
            {"mla_sdpa_nope_r3", &pso_mla_sdpa_nope_r3_},
            {"gemm_affine_nax_m16_n32_sk_r3", &pso_aff_nax_m16_sk_r3_},
            {"splitk_reduce_r3", &pso_splitk_red_r3_},
            {"gemv_affine_mb_lo_r3", &pso_aff_mb_lo_r3_},
            {"gemv_affine_mb_hi_r3", &pso_aff_mb_hi_r3_},
            {"router_topk_and_buckets_r3", &pso_rtr_bkt_r3_},
            {"moe_q4_verify_gu_2r_r3", &pso_moe_ver_gu_2r_r3_},
            {"moe_q4_verify_dn_2r_r3", &pso_moe_ver_dn_2r_r3_},
            {"gemm_affine_nax_m16_n32_r3", &pso_aff_nax_m16_r3_},
            {"argmax_conf_top2_stage1_r3", &pso_amx_top2_1_r3_},
            {"argmax_conf_top2_stage2_r3", &pso_amx_top2_2_r3_},
            {"kda_conv1d_silu_l2norm_tree_r3", &pso_kda_conv_tree_r3_},
            {"kda_gated_delta_step_tree_r3", &pso_kda_delta_tree_r3_},
            {"mla_sdpa_nope_tree_r3", &pso_mla_sdpa_tree_r3_},
            {"vision_qkv_norm_rope", &pso_vis_qkv_},
            {"vision_sdpa_nax", &pso_vis_sdpa_},
            {"vision_layernorm_gelu", &pso_vis_ln_gelu_},
            // Move 37 Round 4 Super-Kernels!
            {"mhc_mix_proj_f32_r4", &pso_mhc_mix_r4_},
            {"kda_gated_delta_prefill_r4", &pso_kda_delta_r4_},
            {"mla_indexer_score_r4", &pso_mla_idx_score_r4_},
            {"mla_sdpa_mpp4_r4", &pso_mla_sdpa_mpp4_r4_},
            {"gemm_affine_nax_seg128_r4", &pso_aff_seg128_r4_},
            {"gemm_bf16_seg128_r4", &pso_bf16_seg128_r4_},
            {"mla_head_affine_seg128_r4", &pso_mla_head_seg128_r4_},
            {"moe_pf_up_seg64_r4", &pso_moe_up_seg64_r4_},
            {"moe_pf_dn_seg64_r4", &pso_moe_dn_seg64_r4_},
            {"mhc_expand_bf16_r4", &pso_mhc_expand_r4_},
            {"gemm_affine_nax_m32_r4", &pso_aff_nax_m32_r4_},
            {"kda_chunk32_prep_r4", &pso_kda_chunk_prep_r4_},
            {"kda_chunk32_scan_nax_r4", &pso_kda_chunk_scan_r4_},
            {"kda_conv1d_silu_l2norm_prefill_r4", &pso_kda_conv_pf_r4_},
            {"kda_o_norm_sigmoid_gate_r4", &pso_kda_onorm_r4_},
            // Move 37 Round 5 Super-Kernels (Count-Split Double-Buffered BM=16 oQ4 NAX MoE!)
            {"moe_rtr_bkt_split_r5", &pso_rtr_bkt_split_r5_},
            {"moe_q4_nax16_db_gu", &pso_moe_nax16_db_gu_},
            {"moe_q4_nax16_db_dn", &pso_moe_nax16_db_dn_},
            // Move 37 Round 6 Super-Kernels (Zero-Blit Single-Dispatch 3D Ragged KDA + MLA + Rollback!)
            {"kda_conv1d_batch_ragged_r6", &pso_kda_conv_bat_r6_},
            {"kda_delta_batch_ragged_r6",  &pso_kda_delta_bat_r6_},
            {"kda_rollback_conv_r6",       &pso_kda_rb_conv_r6_},
            {"kda_rollback_delta_r6",      &pso_kda_rb_delta_r6_},
            {"mla_kv_write_batch_r6",      &pso_mla_kvw_bat_r6_},
            {"mla_idx_kw_batch_r6",        &pso_mla_idxkw_bat_r6_},
            {"mla_sdpa_batch_r6",          &pso_mla_sdpa_bat_r6_},
            // Move 37 Round 7 Super-Kernels (8.5K 3-TG Wide-N + 3-Way Wave MoE + 6K Fused NAX mHC + 8-SG 32H MLA!)
            {"gemm_affine_nax_m128_n32_8k_r7", &pso_aff_m128_n32_8k_r7_},
            {"moe_q4_nax64_3tg_gu_r7",     &pso_moe_nax64_3tg_gu_r7_},
            {"moe_q4_nax64_3tg_dn_r7",     &pso_moe_nax64_3tg_dn_r7_},
            {"moe_rtr_bkt_split3_r7",      &pso_rtr_bkt_split3_r7_},
            {"mhc_expand_and_mix_nax_r7",  &pso_mhc_exp_mix_nax_r7_},
            {"mhc_mix_proj_nax_r7",        &pso_mhc_mix_nax_r7_},
            {"mla_sdpa_mpp8_r7",           &pso_mla_sdpa_mpp8_r7_},
        };
        // Move 37 Parallel Startup: compile ONLY first_touch_stripe first, then overlap ALL other PSOs with 173 GiB w_.load()!
        const char* ft_name = specs[0].name;
        MMPipeline* ft_pipe = nullptr;
        int ft_rc = mm_pipelines_create_batch(ctx_, &ft_name, &ft_pipe, 1u);
        pso_first_touch_ = ft_pipe;
        constexpr uint32_t n_rest = (uint32_t)(sizeof(specs) / sizeof(specs[0])) - 1u;
        const char* names[n_rest];
        MMPipeline* pipes[n_rest];
        for (uint32_t i = 0; i < n_rest; ++i) names[i] = specs[i + 1u].name;
        int pso_rc = 0;
        std::thread pso_thread([&]() {
            pso_rc = mm_pipelines_create_batch(ctx_, names, pipes, n_rest);
        });
        idx_thread.join();
        if (ft_rc != 0 || !pre_idx_ok) {
            pso_thread.join();
            fprintf(stderr, "[engine] FATAL: first_touch PSO (%d) or safetensors index (%d) failed\n", ft_rc, (int)pre_idx_ok);
            return false;
        }
        double t_after_pso = now_s();

        at_ = mm_argtable_create(ctx_, 16);
        weight_arena_ = new MetalArena(ctx_, MetalArena::SLAB_SIZE, 173ull << 30, false, false);
        bool w_ok = w_.load(model_dir, *weight_arena_, pso_first_touch_, load_mtp, load_vision, &pre_idx);
        pso_thread.join();
        for (uint32_t i = 0; i < n_rest; ++i) *specs[i + 1u].dst = pipes[i];
        if (!w_ok || pso_rc != 0) {
            fprintf(stderr, "[engine] FATAL: weight load (%d) or Metal pipelines (%d) failed\n", (int)w_ok, pso_rc);
            return false;
        }
        double t_after_w = now_s();

        // Split Lazy kv_arena_: allocate fixed-budget scratch + slot 0 (32K initial elastic KV);
        // slots 1..63 allocate lazily on first use and ANY slot elastically grows up to max_ctx_!
        kv_arena_ = new MetalArena(ctx_, 2ull << 30, 3ull << 30, false, false);
        alloc_scratch(*kv_arena_, max_ctx_, load_vision);
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            slot_arenas_[s] = nullptr;
            slot_kv_arenas_[s] = nullptr;
            slot_allocated_[s] = false;
        }
        total_elastic_kv_bytes_ = 0ull;
        ensure_slot_allocated(0u, false);
        uint32_t pfx_cap = std::min(max_ctx_, 32768u);
        if (const char* pc = std::getenv("GLM53_PREFIX_MAX_CTX")) {
            uint32_t v = (uint32_t)std::max(0, std::atoi(pc));
            if (v > 0u) pfx_cap = std::min(max_ctx_, v);
        }
        prefix_cache_.init_gpu(ctx_, pfx_cap);
        mm_residency_commit(ctx_);

        if (const char* bp = std::getenv("GLM53_BAYES_PRUNE")) bayes_prune_ = (std::atoi(bp) != 0);
        if (const char* rs = std::getenv("GLM53_C4_RSTAR"))    c4_rstar_    = (std::atoi(rs) != 0);
        if (const char* m4 = std::getenv("GLM53_C4_MCAP"))     c4_m_cap_    = (uint32_t)std::max(4, std::min(64, std::atoi(m4)));
        if (const char* m8 = std::getenv("GLM53_C8_MCAP"))     c8_m_cap_    = (uint32_t)std::max(8, std::min(64, std::atoi(m8)));
        if (const char* m16 = std::getenv("GLM53_C16_MCAP"))   c16_m_cap_   = (uint32_t)std::max(16, std::min(96, std::atoi(m16)));
        if (const char* m32 = std::getenv("GLM53_C32_MCAP"))   c32_m_cap_   = (uint32_t)std::max(32, std::min(128, std::atoi(m32)));
        if (const char* m64 = std::getenv("GLM53_C64_MCAP"))   c64_m_cap_   = (uint32_t)std::max(64, std::min(256, std::atoi(m64)));
        if (const char* hk  = std::getenv("GLM53_CHI_MAX_K"))  c_hi_max_k_  = (uint32_t)std::max(1, std::min(3, std::atoi(hk)));
        if (const char* fb  = std::getenv("GLM53_R6_FUSED_BATCH")) use_r6_fused_batch_ = (std::atoi(fb) != 0);
        if (const char* skm = std::getenv("GLM53_SK_MAX_B"))   sk_max_b_    = (uint32_t)std::max(16, std::min(64, std::atoi(skm)));
        if (const char* st = std::getenv("GLM53_MOE_SPLIT_THRESH")) moe_split_thresh_ = std::atoi(st);
        if (const char* tm = std::getenv("GLM53_TREE_MTP"))    tree_mtp_    = (std::atoi(tm) != 0);
        if (const char* mb = std::getenv("GLM53_MOE_BM64_MAX")) moe_bm64_max_ = (uint32_t)std::max(0, std::atoi(mb));
        if (const char* kc = std::getenv("GLM53_KDA_CHUNK"))    use_kda_chunk_ = (std::atoi(kc) != 0);

        double dt = now_s() - t0;
        size_t kv0_b = (slot_arenas_[0] ? slot_arenas_[0]->total_allocated_bytes() : 0ull)
                     + (slot_kv_arenas_[0] ? slot_kv_arenas_[0]->total_allocated_bytes() : 0ull);
        fprintf(stderr, "[engine] Ready in %.2fs (metal+pso+idx=%.2fs, weights=%.2fs, kv=%.2fs | w=%.2f GiB, scratch+slot0=%.2f GiB, lazy_slots=%u, max_ctx=%u [elastic], pfx_cap=%u, mtp=%d, vision=%d)\n",
                dt, t_after_pso - t0, t_after_w - t_after_pso, now_s() - t_after_w,
                (double)weight_arena_->total_allocated_bytes() / (1024.0*1024.0*1024.0),
                (double)(kv_arena_->total_allocated_bytes() + kv0_b) / (1024.0*1024.0*1024.0),
                num_slots_, max_ctx_, prefix_cache_.max_ctx(), (int)w_.mtp.loaded, (int)w_.vision.loaded);
        return true;
    }

    uint32_t init_slot_ctx(uint32_t slot) const {
        if (slot < 4u)  return std::min(max_ctx_, 32768u);
        if (slot < 16u) return std::min(max_ctx_, 8192u);
        return std::min(max_ctx_, 4096u);
    }

    // With elastic per-slot MLA KV growth, EVERY slot can serve up to max_ctx_!
    uint32_t slot_max_ctx(uint32_t /*slot*/) const {
        return max_ctx_;
    }

    uint32_t round_kv_tier(uint32_t needed) const {
        static constexpr uint32_t TIERS[] = {
            4096u, 8192u, 16384u, 32768u, 65536u,
            131072u, 196608u, 262144u, 393216u, 524288u, 786432u, 1048576u
        };
        uint32_t req = std::min(needed, max_ctx_);
        for (uint32_t t : TIERS) {
            if (t >= req) return std::min(t, max_ctx_);
        }
        uint32_t rounded = (req + 65535u) & ~65535u;
        return std::min(rounded, max_ctx_);
    }

    size_t estimate_mla_kv_bytes(uint32_t capacity) const {
        uint32_t n_layers = w_.mtp.loaded ? 12u : 11u;
        uint32_t max_pools = (capacity / Glm53Config::IDX_KPOOL) + 2u;
        size_t per_l = ((size_t)capacity * Glm53Config::MLA_KV_LORA * 2ull + 4095ull) & ~4095ull;
        per_l += ((size_t)max_pools * Glm53Config::IDX_HD * 2ull + 4095ull) & ~4095ull;
        size_t raw = (size_t)n_layers * per_l;
        constexpr size_t GRAN = 64ull << 20;
        return (raw + GRAN - 1ull) & ~(GRAN - 1ull);
    }

    void ensure_slot_allocated(uint32_t slot, bool commit = true) {
        if (slot >= MAX_SLOTS) return;
        if (!slot_allocated_[slot]) {
            uint32_t cap_r = (slot == 0u) ? KdaLayerCache::MAX_CAP : 4u;
            size_t fixed_mb = (slot == 0u) ? 448ull : 384ull;
            slot_arenas_[slot] = new MetalArena(ctx_, fixed_mb << 20, fixed_mb << 20, false, false);
            kv_[slot].allocate_fixed(*slot_arenas_[slot], max_ctx_, w_.mtp.loaded, cap_r);
            slot_allocated_[slot] = true;
            uint32_t sctx = init_slot_ctx(slot);
            ensure_slot_kv_capacity(slot, sctx, false, false);
            if (commit) mm_residency_commit(ctx_);
        } else if (kv_[slot].kv_cap == 0u) {
            ensure_slot_kv_capacity(slot, init_slot_ctx(slot), false, commit);
        }
    }

    bool ensure_slot_kv_capacity(uint32_t slot, uint32_t needed_tokens, bool preserve_data, bool commit = true) {
        if (slot >= MAX_SLOTS) return false;
        if (!slot_allocated_[slot]) ensure_slot_allocated(slot, false);
        if (needed_tokens > max_ctx_) needed_tokens = max_ctx_;
        if (kv_[slot].kv_cap >= needed_tokens && slot_kv_arenas_[slot] != nullptr) return true;

        uint32_t old_cap = kv_[slot].kv_cap;
        uint32_t new_cap = round_kv_tier(std::max(needed_tokens, init_slot_ctx(slot)));
        size_t old_bytes = slot_kv_arenas_[slot] ? slot_kv_arenas_[slot]->total_slab_bytes() : 0ull;
        size_t new_bytes = estimate_mla_kv_bytes(new_cap);

        if (total_elastic_kv_bytes_ - old_bytes + new_bytes > GLOBAL_ELASTIC_KV_BUDGET) {
            fprintf(stderr, "[engine] WARN: elastic KV budget exceeded for slot %u (%u -> %u tok, need %.2f GiB, cur=%.2f GiB / %.2f GiB)\n",
                    slot, old_cap, new_cap, (double)new_bytes / (1024.0*1024.0*1024.0),
                    (double)total_elastic_kv_bytes_ / (1024.0*1024.0*1024.0),
                    (double)GLOBAL_ELASTIC_KV_BUDGET / (1024.0*1024.0*1024.0));
            return false;
        }

        size_t slab_sz = std::min<size_t>(new_bytes, 4ull << 30);
        if (!preserve_data || kv_[slot].seq_len == 0u || !slot_kv_arenas_[slot]) {
            if (slot_kv_arenas_[slot]) {
                total_elastic_kv_bytes_ -= old_bytes;
                delete slot_kv_arenas_[slot];
                slot_kv_arenas_[slot] = nullptr;
                kv_[slot].clear_mla_kv_slices();
            }
            slot_kv_arenas_[slot] = new MetalArena(ctx_, slab_sz, new_bytes, false, false);
            kv_[slot].allocate_mla_kv(*slot_kv_arenas_[slot], new_cap, w_.mtp.loaded);
            total_elastic_kv_bytes_ += slot_kv_arenas_[slot]->total_slab_bytes();
            if (commit) mm_residency_commit(ctx_);
        } else {
            // Mid-generation elastic growth: flush pending repools, GPU-DMA copy live KV + pools, then free old arena!
            flush_pending_kda_replay(slot);
            Slice old_kv[12], old_pl[12];
            int mla_ls[11];
            int mi = 0;
            for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
                if (Glm53Config::is_mla_layer(l)) {
                    mla_ls[mi] = l;
                    old_kv[mi] = kv_[slot].mla[l].kv;
                    old_pl[mi] = kv_[slot].mla[l].pool_keys;
                    mi++;
                }
            }
            old_kv[11] = kv_[slot].mtp_mla.kv;
            old_pl[11] = kv_[slot].mtp_mla.pool_keys;

            MetalArena* old_arena = slot_kv_arenas_[slot];
            MetalArena* new_arena = new MetalArena(ctx_, slab_sz, new_bytes, false, false);
            kv_[slot].allocate_mla_kv(*new_arena, new_cap, w_.mtp.loaded);
            mm_residency_commit(ctx_);

            uint32_t old_pools = (old_cap / Glm53Config::IDX_KPOOL) + 2u;
            uint32_t copy_kv_main = std::min(old_cap, kv_[slot].seq_len + 16u);
            uint32_t copy_pl_main = std::min(old_pools, (copy_kv_main / Glm53Config::IDX_KPOOL) + 1u);
            uint32_t copy_kv_mtp  = std::min(old_cap, kv_[slot].mtp_pos + 16u);
            uint32_t copy_pl_mtp  = std::min(old_pools, (copy_kv_mtp / Glm53Config::IDX_KPOOL) + 1u);

            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            for (int i = 0; i < 11; ++i) {
                const auto& dst_m = kv_[slot].mla[mla_ls[i]];
                if (copy_kv_main > 0u && old_kv[i].buf) {
                    mm_enc_copy_buf(ctx_, old_kv[i].buf, old_kv[i].offset,
                                    dst_m.kv.buf, dst_m.kv.offset,
                                    (size_t)copy_kv_main * Glm53Config::MLA_KV_LORA * 2ull);
                }
                if (copy_pl_main > 0u && old_pl[i].buf) {
                    mm_enc_copy_buf(ctx_, old_pl[i].buf, old_pl[i].offset,
                                    dst_m.pool_keys.buf, dst_m.pool_keys.offset,
                                    (size_t)copy_pl_main * Glm53Config::IDX_HD * 2ull);
                }
            }
            if (w_.mtp.loaded) {
                const auto& dst_m = kv_[slot].mtp_mla;
                if (copy_kv_mtp > 0u && old_kv[11].buf) {
                    mm_enc_copy_buf(ctx_, old_kv[11].buf, old_kv[11].offset,
                                    dst_m.kv.buf, dst_m.kv.offset,
                                    (size_t)copy_kv_mtp * Glm53Config::MLA_KV_LORA * 2ull);
                }
                if (copy_pl_mtp > 0u && old_pl[11].buf) {
                    mm_enc_copy_buf(ctx_, old_pl[11].buf, old_pl[11].offset,
                                    dst_m.pool_keys.buf, dst_m.pool_keys.offset,
                                    (size_t)copy_pl_mtp * Glm53Config::IDX_HD * 2ull);
                }
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);

            total_elastic_kv_bytes_ -= old_bytes;
            delete old_arena;
            slot_kv_arenas_[slot] = new_arena;
            total_elastic_kv_bytes_ += new_arena->total_slab_bytes();
            if (commit) mm_residency_commit(ctx_);
        }
        if (new_cap > init_slot_ctx(slot)) {
            fprintf(stderr, "[engine] Elastic KV slot %u: %u -> %u tok (%.2f GiB, total_kv=%.2f GiB)\n",
                    slot, old_cap, new_cap,
                    (double)slot_kv_arenas_[slot]->total_slab_bytes() / (1024.0*1024.0*1024.0),
                    (double)total_elastic_kv_bytes_ / (1024.0*1024.0*1024.0));
        }
        return true;
    }

    // Reclaim oversized (> init_slot_ctx) elastic KV slabs back to OS once a long-context request finishes!
    // Zero-cost no-op on normal short-context requests (kv_cap <= init_slot_ctx).
    void release_slot_kv_if_oversized(uint32_t slot) {
        if (slot >= MAX_SLOTS || !slot_allocated_[slot] || !slot_kv_arenas_[slot]) return;
        if (kv_[slot].kv_cap <= init_slot_ctx(slot)) return;
        size_t freed_b = slot_kv_arenas_[slot]->total_slab_bytes();
        uint32_t old_cap = kv_[slot].kv_cap;
        total_elastic_kv_bytes_ -= freed_b;
        delete slot_kv_arenas_[slot];
        slot_kv_arenas_[slot] = nullptr;
        kv_[slot].clear_mla_kv_slices();
        mm_residency_commit(ctx_);
        fprintf(stderr, "[engine] Elastic KV slot %u reclaimed (%u tok, -%.2f GiB, total_kv=%.2f GiB)\n",
                slot, old_cap, (double)freed_b / (1024.0*1024.0*1024.0),
                (double)total_elastic_kv_bytes_ / (1024.0*1024.0*1024.0));
    }

    void ensure_c1_big_cap_allocated() {
        if (c1_big_cap_arena_) return;
        c1_big_cap_arena_ = new MetalArena(ctx_, 512ull << 20, 512ull << 20, false, false);
        constexpr uint32_t BIG_CAP = 128u;
        for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
            if (!Glm53Config::is_mla_layer(l)) {
                auto& k = c1_big_cap_[l];
                k.cap_rows = BIG_CAP;
                k.cap_qkv_raw = c1_big_cap_arena_->alloc((uint64_t)BIG_CAP * 3ull * Glm53Config::KDA_DIM * 2ull);
                k.cap_q = c1_big_cap_arena_->alloc((uint64_t)BIG_CAP * Glm53Config::KDA_DIM * 2ull);
                k.cap_k = c1_big_cap_arena_->alloc((uint64_t)BIG_CAP * Glm53Config::KDA_DIM * 2ull);
                k.cap_v = c1_big_cap_arena_->alloc((uint64_t)BIG_CAP * Glm53Config::KDA_DIM * 2ull);
                k.cap_a = c1_big_cap_arena_->alloc((uint64_t)BIG_CAP * Glm53Config::KDA_DIM * 2ull);
                k.cap_b = c1_big_cap_arena_->alloc((uint64_t)BIG_CAP * Glm53Config::KDA_HEADS * 2ull);
            }
        }
        mm_residency_commit(ctx_);
    }

    void ensure_slots_allocated(const uint32_t* slots, uint32_t n_slots) {
        bool any = false;
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            if (s < MAX_SLOTS && (!slot_allocated_[s] || kv_[s].kv_cap == 0u)) {
                ensure_slot_allocated(s, false);
                any = true;
            }
        }
        if (any) mm_residency_commit(ctx_);
    }

    void destroy() {
        if (!ctx_) return;
        prefix_cache_.destroy();
        if (vis_multi_buf_) { mm_buf_free(ctx_, vis_multi_buf_); vis_multi_buf_ = nullptr; vis_multi_cap_tokens_ = 0; }
        mm_residency_release(ctx_);
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            delete slot_kv_arenas_[s];
            slot_kv_arenas_[s] = nullptr;
            delete slot_arenas_[s];
            slot_arenas_[s] = nullptr;
            slot_allocated_[s] = false;
        }
        total_elastic_kv_bytes_ = 0ull;
        delete c1_big_cap_arena_; c1_big_cap_arena_ = nullptr;
        delete kv_arena_; kv_arena_ = nullptr;
        delete weight_arena_; weight_arena_ = nullptr;
        if (at_) { mm_argtable_destroy(at_); at_ = nullptr; }
        mm_destroy(ctx_);
        ctx_ = nullptr;
    }

    void reset_kv(uint32_t slot = 0) { ensure_slot_allocated(slot); kv_[slot].reset(); }
    uint32_t seq_len(uint32_t slot = 0) const { return kv_[slot].seq_len; }
    uint32_t num_slots() const { return num_slots_; }
    bool has_mtp() const { return w_.mtp.loaded; }
    bool has_vision() const { return w_.vision.loaded; }
    MtpStats& mtp_stats() { return mtp_stats_; }
    void set_c4_max_k(uint32_t k) { c4_max_k_ = (k >= 3u) ? 3u : 2u; }
    void set_c_hi_max_k(uint32_t k) { c_hi_max_k_ = std::max(1u, std::min(3u, k)); }
    void set_c32_m_cap(uint32_t m) { c32_m_cap_ = std::max(32u, std::min(128u, m)); }
    void set_c64_m_cap(uint32_t m) { c64_m_cap_ = std::max(64u, std::min(256u, m)); }
    void set_tree_mtp(bool v) { tree_mtp_ = v; }
    void set_moe_split_thresh(int t) { moe_split_thresh_ = t; }
    void set_sk_max_b(uint32_t b) { sk_max_b_ = b; }
    int moe_split_thresh() const { return moe_split_thresh_; }
    uint32_t max_ctx() const { return max_ctx_; }
    const float* last_logits(uint32_t row = 0) const {
        return (const float*)s_logits_.cpu_ptr + (size_t)row * Glm53Config::VOCAB_SIZE;
    }

    struct VisionImageInput {
        const uint16_t* patches = nullptr;
        uint32_t grid_h = 0;
        uint32_t grid_w = 0;
    };

    // ---- Native Metal 4.1 24-Layer Vision Encoder (Single + Multi-Image up to 16+ images!) ----
    // patches_bf16: [N_patches, 1176] uint16 (BF16 in [2, 14, 14, 3] layout), grid_h/grid_w even.
    // Writes [N_merged, 4096] BF16 into out_gpu_addr and returns N_merged = (grid_h/2)*(grid_w/2).
    uint32_t encode_vision_single_to(const uint16_t* patches_bf16, uint32_t grid_h, uint32_t grid_w, uint64_t out_gpu_addr) {
        if (!w_.vision.loaded) return 0u;
        uint32_t N = grid_h * grid_w;
        if (N == 0u || N > MAX_VIS_PATCHES || (grid_h & 1u) || (grid_w & 1u)) {
            fprintf(stderr, "[vision] Invalid patch grid %ux%u (N=%u, max=%u)\n", grid_h, grid_w, N, MAX_VIS_PATCHES);
            return 0u;
        }
        uint32_t N_merged = N >> 2;
        std::memcpy(s_vis_patch_.cpu_ptr, patches_bf16, (size_t)N * 1176ull * 2ull);

        // Precompute exact 2D RoPE cos/sin [N, 64] on CPU (< 0.5 ms!) matching vision.py lines 190-206!
        constexpr uint32_t HD = 64u;
        constexpr uint32_t ROT_D = 32u; // head_dim / 2
        constexpr uint32_t HALF_R = 16u;
        float inv_freq[HALF_R];
        for (uint32_t i = 0; i < HALF_R; ++i) {
            inv_freq[i] = 1.0f / std::pow(10000.0f, (float)(2u * i) / (float)ROT_D);
        }
        float* cos_p = (float*)s_vis_cos_.cpu_ptr;
        float* sin_p = (float*)s_vis_sin_.cpu_ptr;
        uint32_t mh = grid_h >> 1, mw = grid_w >> 1;
        uint32_t idx = 0u;
        for (uint32_t bh = 0; bh < mh; ++bh) {
            for (uint32_t bw = 0; bw < mw; ++bw) {
                for (uint32_t ih = 0; ih < 2u; ++ih) {
                    for (uint32_t iw = 0; iw < 2u; ++iw) {
                        float ph = (float)(bh * 2u + ih);
                        float pw = (float)(bw * 2u + iw);
                        float* cp = cos_p + (size_t)idx * HD;
                        float* sp = sin_p + (size_t)idx * HD;
                        for (uint32_t k = 0; k < HALF_R; ++k) {
                            float ah = ph * inv_freq[k];
                            float aw = pw * inv_freq[k];
                            float ch = std::cos(ah), sh = std::sin(ah);
                            float cw = std::cos(aw), sw = std::sin(aw);
                            cp[k] = ch;          sp[k] = sh;
                            cp[k + 16u] = cw;    sp[k + 16u] = sw;
                            cp[k + 32u] = ch;    sp[k + 32u] = sh;
                            cp[k + 48u] = cw;    sp[k + 48u] = sw;
                        }
                        idx++;
                    }
                }
            }
        }

        const auto& vw = w_.vision;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // 1. PatchEmbed: [N, 1176] @ [1024, 1176].T + patch_b -> s_vis_x_ [N, 1024]
        encode_bf16_nax_bias(s_vis_patch_.gpu_addr, vw.patch_w.gpu_addr, vw.patch_b.gpu_addr, s_vis_x_.gpu_addr, N, 1024u, 1176u);
        mm_enc_barrier(ctx_);

        // 2. 24 Vision Transformer Blocks (100% NAX BF16 + NAX 64x64x64 Bidirectional FlashAttention!)
        for (int b = 0; b < (int)Glm53Config::VIS_DEPTH; ++b) {
            const auto& blk = vw.blocks[b];
            // Attn: norm1 -> qkv -> qkv_norm_rope -> vision_sdpa_nax -> proj -> residual add
            {
                struct { uint32_t B, D; float eps; } rp{N, 1024u, Glm53Config::RMS_EPS};
                bind_and_dispatch(pso_rms_, {s_vis_x_.gpu_addr, blk.norm1.gpu_addr, s_vis_xn_.gpu_addr}, &rp, sizeof(rp), N, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }
            encode_bf16_nax_bias(s_vis_xn_.gpu_addr, blk.qkv_w.gpu_addr, blk.qkv_b.gpu_addr, s_vis_qkv_.gpu_addr, N, 3072u, 1024u);
            mm_enc_barrier(ctx_);
            {
                struct { uint32_t N, H, D; float eps; } qp{N, 16u, 64u, Glm53Config::RMS_EPS};
                bind_and_dispatch(pso_vis_qkv_,
                                  {s_vis_qkv_.gpu_addr, blk.q_norm.gpu_addr, blk.k_norm.gpu_addr,
                                   s_vis_cos_.gpu_addr, s_vis_sin_.gpu_addr,
                                   s_vis_q_.gpu_addr, s_vis_k_.gpu_addr, s_vis_v_.gpu_addr},
                                  &qp, sizeof(qp), 16, N, 1, 64);
                mm_enc_barrier(ctx_);
            }
            {
                struct { uint32_t N, H; float scale; } sp{N, 16u, 0.125f};
                bind_and_dispatch(pso_vis_sdpa_,
                                  {s_vis_q_.gpu_addr, s_vis_k_.gpu_addr, s_vis_v_.gpu_addr, s_vis_xn_.gpu_addr},
                                  &sp, sizeof(sp), 16, (N + 31u) >> 5, 1, 128);
                mm_enc_barrier(ctx_);
            }
            encode_bf16_nax_bias(s_vis_xn_.gpu_addr, blk.proj_w.gpu_addr, blk.proj_b.gpu_addr, s_vis_br_.gpu_addr, N, 1024u, 1024u);
            mm_enc_barrier(ctx_);
            {
                struct { uint32_t n; } ep{N * 1024u};
                bind_and_dispatch(pso_vec_add_, {s_vis_x_.gpu_addr, s_vis_br_.gpu_addr},
                                  &ep, sizeof(ep), (ep.n / 4u + 255u) / 256u, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }

            // MLP: norm2 -> gate & up -> LimitedSwiGLU(10.0) -> down -> residual add
            {
                struct { uint32_t B, D; float eps; } rp{N, 1024u, Glm53Config::RMS_EPS};
                bind_and_dispatch(pso_rms_, {s_vis_x_.gpu_addr, blk.norm2.gpu_addr, s_vis_xn_.gpu_addr}, &rp, sizeof(rp), N, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }
            encode_bf16_nax_bias(s_vis_xn_.gpu_addr, blk.gate_w.gpu_addr, blk.gate_b.gpu_addr, s_vis_g_.gpu_addr, N, 4096u, 1024u);
            encode_bf16_nax_bias(s_vis_xn_.gpu_addr, blk.up_w.gpu_addr,   blk.up_b.gpu_addr,   s_vis_u_.gpu_addr, N, 4096u, 1024u);
            mm_enc_barrier(ctx_);
            {
                struct { uint32_t n; } ep{N * 4096u};
                bind_and_dispatch(pso_swiglu_pair_, {s_vis_g_.gpu_addr, s_vis_u_.gpu_addr, s_vis_g_.gpu_addr},
                                  &ep, sizeof(ep), (ep.n + 1023u) / 1024u, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }
            encode_bf16_nax_bias(s_vis_g_.gpu_addr, blk.down_w.gpu_addr, blk.down_b.gpu_addr, s_vis_br_.gpu_addr, N, 1024u, 4096u);
            mm_enc_barrier(ctx_);
            {
                struct { uint32_t n; } ep{N * 1024u};
                bind_and_dispatch(pso_vec_add_, {s_vis_x_.gpu_addr, s_vis_br_.gpu_addr},
                                  &ep, sizeof(ep), (ep.n / 4u + 255u) / 256u, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }
        }

        // 3. post_layernorm -> downsample [N_merged, 4096] -> merger (proj -> LN+GELU -> SwiGLU(10.0) MLP)
        {
            struct { uint32_t B, D; float eps; } rp{N, 1024u, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_vis_x_.gpu_addr, vw.post_ln.gpu_addr, s_vis_xn_.gpu_addr}, &rp, sizeof(rp), N, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        // s_vis_xn_ is [N_merged, 2, 2, 1024] = [N_merged, 4096] contiguous!
        encode_bf16_nax_bias(s_vis_xn_.gpu_addr, vw.down_w.gpu_addr, vw.down_b.gpu_addr, s_vis_m1_.gpu_addr, N_merged, 4096u, 4096u);
        mm_enc_barrier(ctx_);
        encode_bf16_linear(s_vis_m1_.gpu_addr, vw.merger_proj_w.gpu_addr, s_vis_m2_.gpu_addr, N_merged, 4096u, 4096u, 1u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } lp{N_merged, 4096u, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_vis_ln_gelu_,
                              {s_vis_m2_.gpu_addr, vw.merger_ln_w.gpu_addr, vw.merger_ln_b.gpu_addr},
                              &lp, sizeof(lp), N_merged, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_bf16_linear(s_vis_m2_.gpu_addr, vw.merger_gate_w.gpu_addr, s_vis_mg_.gpu_addr, N_merged, 10240u, 4096u, 1u);
        encode_bf16_linear(s_vis_m2_.gpu_addr, vw.merger_up_w.gpu_addr,   s_vis_mu_.gpu_addr, N_merged, 10240u, 4096u, 1u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t n; } ep{N_merged * 10240u};
            bind_and_dispatch(pso_swiglu_pair_, {s_vis_mg_.gpu_addr, s_vis_mu_.gpu_addr, s_vis_mg_.gpu_addr},
                              &ep, sizeof(ep), (ep.n + 1023u) / 1024u, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_bf16_linear(s_vis_mg_.gpu_addr, vw.merger_down_w.gpu_addr, out_gpu_addr, N_merged, 4096u, 10240u, 1u);
        mm_enc_barrier(ctx_);

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        return N_merged;
    }

    uint32_t encode_vision_image(const uint16_t* patches_bf16, uint32_t grid_h, uint32_t grid_w) {
        uint32_t nm = encode_vision_single_to(patches_bf16, grid_h, grid_w, s_vis_out_.gpu_addr);
        active_vis_out_addr_ = s_vis_out_.gpu_addr;
        vis_cached_tokens_ = nm;
        return nm;
    }

    // Encode 1..N images independently through the 24L ViT, storing concatenated [sum(N_merged), 4096] embeddings.
    uint32_t encode_vision_images(const std::vector<VisionImageInput>& imgs, std::vector<uint32_t>& out_counts) {
        out_counts.clear();
        vis_cached_tokens_ = 0u;
        active_vis_out_addr_ = s_vis_out_.gpu_addr;
        if (!w_.vision.loaded || imgs.empty()) return 0u;
        if (imgs.size() == 1u) {
            uint32_t nm = encode_vision_image(imgs[0].patches, imgs[0].grid_h, imgs[0].grid_w);
            out_counts.push_back(nm);
            return nm;
        }
        size_t total_expected = 0u;
        for (const auto& im : imgs) {
            if (!im.patches || im.grid_h == 0u || im.grid_w == 0u || (im.grid_h & 1u) || (im.grid_w & 1u)) continue;
            uint32_t N = im.grid_h * im.grid_w;
            if (N > MAX_VIS_PATCHES) continue;
            total_expected += (size_t)(N >> 2);
        }
        if (total_expected == 0u) return 0u;
        constexpr size_t SINGLE_CAP = (size_t)(MAX_VIS_PATCHES >> 2);
        uint64_t base_addr = s_vis_out_.gpu_addr;
        if (total_expected > SINGLE_CAP) {
            if (!vis_multi_buf_ || vis_multi_cap_tokens_ < total_expected) {
                if (vis_multi_buf_) { mm_buf_free(ctx_, vis_multi_buf_); vis_multi_buf_ = nullptr; vis_multi_cap_tokens_ = 0; }
                size_t bytes = total_expected * Glm53Config::H * 2ull;
                vis_multi_buf_ = mm_buf_alloc(ctx_, bytes);
                if (!vis_multi_buf_) {
                    fprintf(stderr, "[vision] FATAL: failed to alloc multi-image buffer (%.2f MiB)\n", (double)bytes / (1024.0*1024.0));
                    return 0u;
                }
                vis_multi_cap_tokens_ = total_expected;
                mm_residency_commit(ctx_);
            }
            base_addr = mm_buf_gpu_addr(vis_multi_buf_);
        }
        size_t off_toks = 0u;
        out_counts.reserve(imgs.size());
        for (const auto& im : imgs) {
            uint64_t dst_addr = base_addr + (uint64_t)off_toks * Glm53Config::H * 2ull;
            uint32_t nm = (im.patches) ? encode_vision_single_to(im.patches, im.grid_h, im.grid_w, dst_addr) : 0u;
            out_counts.push_back(nm);
            off_toks += nm;
        }
        active_vis_out_addr_ = base_addr;
        vis_cached_tokens_ = (uint32_t)off_toks;
        return (uint32_t)off_toks;
    }

    void release_vis_multi_if_large() {
        if (vis_multi_buf_) {
            mm_buf_free(ctx_, vis_multi_buf_);
            vis_multi_buf_ = nullptr;
            vis_multi_cap_tokens_ = 0;
            active_vis_out_addr_ = s_vis_out_.gpu_addr;
            mm_residency_commit(ctx_);
        }
    }

    // ---- Flush deferred KDA rollback replay for a slot (or multiple slots) ----
    void flush_pending_kda_replay(uint32_t slot) {
        bool need_repool = (kv_[slot].pending_mla_repool_to > kv_[slot].pending_mla_repool_from) ||
                           (kv_[slot].pending_mtp_repool_to > kv_[slot].pending_mtp_repool_from);
        if (kv_[slot].pending_kda_replay == 0u && !need_repool) return;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (kv_[slot].pending_kda_replay > 0u) encode_slots_kda_rollback_replay(&slot, 1u);
        encode_slot_pending_repools(slot);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        if (kv_[slot].pending_kda_replay > 0u) {
            for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
                if (!Glm53Config::is_mla_layer(l)) kv_[slot].kda[l].cur ^= 1;
            }
            kv_[slot].pending_kda_replay = 0u;
            kv_[slot].use_big_cap = false;
        }
    }

    // ---- Single-slot forward (supports text AND vision image-embedding splicing!) ----
    int32_t forward_tokens_slot(uint32_t slot, const int32_t* ids, uint32_t B, bool compute_logits = true,
                                bool all_logits = false, bool capture_verify = false,
                                MMCommitTiming* timing = nullptr, bool compute_all_hidden = false,
                                const int32_t* img_idx = nullptr, float cand_temp = 0.0f, uint32_t br1_off = 0u,
                                bool use_big_cap = false, PrefixSnapshot* chk_snap = nullptr, uint32_t chk_local = 0u) {
        flush_pending_kda_replay(slot);
        auto& kv = kv_[slot];
        uint32_t start_pos = kv.seq_len;
        if (!ensure_slot_kv_capacity(slot, start_pos + B, start_pos > 0u)) {
            fprintf(stderr, "[engine] FATAL: elastic KV capacity exhausted on slot %u (need %u)\n", slot, start_pos + B);
            return -1;
        }
        std::memcpy(s_token_ids_.cpu_ptr, ids, B * sizeof(int32_t));
        if (img_idx) std::memcpy(s_img_idx_.cpu_ptr, img_idx, B * sizeof(int32_t));
        if (cand_temp > 1e-6f) std::memset(s_cand_cnt_.cpu_ptr, 0, MAX_VERIFY * sizeof(uint32_t));

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        if (img_idx) {
            uint64_t vis_addr = active_vis_out_addr_ ? active_vis_out_addr_ : s_vis_out_.gpu_addr;
            struct { uint32_t B, H, hc_mult; int32_t img_tok; } ep{B, Glm53Config::H, Glm53Config::HC_MULT, 154854};
            bind_and_dispatch(pso_embed_splice_,
                              {s_token_ids_.gpu_addr, s_img_idx_.gpu_addr, vis_addr,
                               w_.embed_tokens.w.gpu_addr, w_.embed_tokens.s.gpu_addr, w_.embed_tokens.b.gpu_addr,
                               s_hc_a_.gpu_addr},
                              &ep, sizeof(ep), (Glm53Config::H / 4u + 255u) / 256u, B, 1, 256);
        } else {
            struct { uint32_t B, H, hc_mult; } ep{B, Glm53Config::H, Glm53Config::HC_MULT};
            bind_and_dispatch(pso_embed_,
                              {s_token_ids_.gpu_addr, w_.embed_tokens.w.gpu_addr,
                               w_.embed_tokens.s.gpu_addr, w_.embed_tokens.b.gpu_addr, s_hc_a_.gpu_addr},
                              &ep, sizeof(ep), (Glm53Config::H / 4u + 255u) / 256u, B, 1, 256);
        }
        mm_enc_barrier(ctx_);

        Slice* h_cur = &s_hc_a_;
        Slice* h_nxt = &s_hc_b_;

        bool fuse_mhc = true;
        if (fuse_mhc) {
            encode_mhc_collapse(h_cur->gpu_addr, w_.layers[0].attn_hc, w_.layers[0].attn_norm.gpu_addr, B);
        }
        for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
            const LayerWeights& lw = w_.layers[l];
            if (!fuse_mhc) encode_mhc_collapse(h_cur->gpu_addr, lw.attn_hc, lw.attn_norm.gpu_addr, B);
            if (!lw.is_mla) {
                const KdaLayerCache* big_c = (capture_verify && use_big_cap) ? &c1_big_cap_[l] : nullptr;
                encode_kda_attn(lw.kda, kv.kda[l], B, capture_verify, br1_off, l, big_c, chk_snap, chk_local);
            } else {
                encode_mla_attn(lw.mla, kv.mla[l], B, start_pos, br1_off);
            }
            if (fuse_mhc) {
                encode_mhc_expand_collapse(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr,
                                           lw.ffn_hc, lw.ffn_norm.gpu_addr, B);
            } else {
                encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B);
                encode_mhc_collapse(h_nxt->gpu_addr, lw.ffn_hc, lw.ffn_norm.gpu_addr, B);
            }
            std::swap(h_cur, h_nxt);

            if (lw.is_dense) encode_dense_mlp(lw.dense_mlp, B);
            else             encode_moe(lw.moe, B);
            if (fuse_mhc && l + 1 < (int)Glm53Config::NUM_LAYERS) {
                const LayerWeights& nl = w_.layers[l + 1];
                encode_mhc_expand_collapse(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr,
                                           nl.attn_hc, nl.attn_norm.gpu_addr, B);
            } else {
                encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B);
            }
            std::swap(h_cur, h_nxt);
        }

        uint32_t n_lg = (compute_logits && all_logits) ? B : 1u;
        if (compute_logits || capture_verify || compute_all_hidden) {
            bool need_all = (all_logits || capture_verify || compute_all_hidden);
            uint32_t n_h = need_all ? B : 1u;
            uint64_t hc_src = need_all
                ? h_cur->gpu_addr
                : (h_cur->gpu_addr + (uint64_t)(B - 1u) * 4ull * Glm53Config::H * 2ull);
            {
                struct { uint32_t B, D; float eps; } rp{n_h, Glm53Config::H, Glm53Config::RMS_EPS};
                bind_and_dispatch(pso_mean_rms_, {hc_src, w_.norm_w.gpu_addr, s_final_h_.gpu_addr},
                                  &rp, sizeof(rp), n_h, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }
            if (compute_logits) {
                uint64_t lg_in = (!all_logits && need_all)
                    ? (s_final_h_.gpu_addr + (uint64_t)(B - 1u) * Glm53Config::H * 2ull)
                    : s_final_h_.gpu_addr;
                encode_affine_linear(lg_in, w_.lm_head, s_logits_.gpu_addr, n_lg, 1u);
                mm_enc_barrier(ctx_);
                if (cand_temp > 1e-6f) {
                    encode_argmax_conf(n_lg, s_out_tok_.gpu_addr, s_out_probs_.gpu_addr, s_out_max_lg_.gpu_addr);
                    mm_enc_barrier(ctx_);
                    encode_cand_filter(n_lg, s_out_max_lg_.gpu_addr, cand_temp);
                } else {
                    encode_argmax(n_lg, s_out_tok_.gpu_addr);
                }
            }
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, timing);

        if (!capture_verify) kv.seq_len += B;
        return compute_logits ? *(const int32_t*)s_out_tok_.cpu_ptr : -1;
    }

    // Legacy slot-0 wrapper for test_main.cpp
    int32_t forward_tokens(const int32_t* ids, uint32_t B, bool compute_logits = true,
                           bool all_logits = false, bool capture_verify = false,
                           MMCommitTiming* timing = nullptr, bool compute_all_hidden = false) {
        return forward_tokens_slot(0u, ids, B, compute_logits, all_logits, capture_verify, timing, compute_all_hidden, nullptr);
    }

    // ---- Multi-Slot Ragged Batched Forward (`n_slots <= 4`, per-slot `k_arr[i]` in 1..3 -> `B_tot <= 12`) ----
    void forward_batch_slots_ragged(const uint32_t* slots, uint32_t n_slots, const int32_t* ids,
                                    const uint32_t* k_arr, bool capture_verify, float cand_temp = 0.0f) {
        ensure_slots_allocated(slots, n_slots);
        // Flush any pending KDA replay on participating slots (normally already flushed in draft CB!)
        bool any_pend = false;
        for (uint32_t i = 0; i < n_slots; ++i) if (kv_[slots[i]].pending_kda_replay > 0u) any_pend = true;
        if (any_pend) {
            mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
            encode_slots_kda_rollback_replay(slots, n_slots);
            mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            for (uint32_t i = 0; i < n_slots; ++i) {
                uint32_t s = slots[i];
                if (kv_[s].pending_kda_replay > 0u) {
                    for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l)
                        if (!Glm53Config::is_mla_layer(l)) kv_[s].kda[l].cur ^= 1;
                    kv_[s].pending_kda_replay = 0u;
                    kv_[s].use_big_cap = false;
                }
            }
        }

        uint32_t tok_offs[MAX_SLOTS];
        uint32_t B_tot = 0u;
        for (uint32_t i = 0; i < n_slots; ++i) { tok_offs[i] = B_tot; B_tot += k_arr[i]; }
        std::memcpy(s_token_ids_.cpu_ptr, ids, B_tot * sizeof(int32_t));
        if (cand_temp > 1e-6f) std::memset(s_cand_cnt_.cpu_ptr, 0, MAX_VERIFY * sizeof(uint32_t));

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        {
            struct { uint32_t B, H, hc_mult; } ep{B_tot, Glm53Config::H, Glm53Config::HC_MULT};
            bind_and_dispatch(pso_embed_,
                              {s_token_ids_.gpu_addr, w_.embed_tokens.w.gpu_addr,
                               w_.embed_tokens.s.gpu_addr, w_.embed_tokens.b.gpu_addr, s_hc_a_.gpu_addr},
                              &ep, sizeof(ep), (Glm53Config::H / 4u + 255u) / 256u, B_tot, 1, 256);
            mm_enc_barrier(ctx_);
        }

        Slice* h_cur = &s_hc_a_;
        Slice* h_nxt = &s_hc_b_;

        bool fuse_mhc = true;
        if (fuse_mhc) {
            encode_mhc_collapse(h_cur->gpu_addr, w_.layers[0].attn_hc, w_.layers[0].attn_norm.gpu_addr, B_tot);
        }
        for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
            const LayerWeights& lw = w_.layers[l];
            if (!fuse_mhc) encode_mhc_collapse(h_cur->gpu_addr, lw.attn_hc, lw.attn_norm.gpu_addr, B_tot);
            if (!lw.is_mla) {
                encode_kda_attn_batch_ragged(lw.kda, l, slots, n_slots, k_arr, tok_offs, B_tot, capture_verify);
            } else {
                encode_mla_attn_batch_ragged(lw.mla, l, slots, n_slots, k_arr, tok_offs, B_tot);
            }
            if (fuse_mhc) {
                encode_mhc_expand_collapse(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr,
                                           lw.ffn_hc, lw.ffn_norm.gpu_addr, B_tot);
            } else {
                encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B_tot);
                encode_mhc_collapse(h_nxt->gpu_addr, lw.ffn_hc, lw.ffn_norm.gpu_addr, B_tot);
            }
            std::swap(h_cur, h_nxt);

            if (lw.is_dense) encode_dense_mlp(lw.dense_mlp, B_tot);
            else             encode_moe(lw.moe, B_tot);
            if (fuse_mhc && l + 1 < (int)Glm53Config::NUM_LAYERS) {
                const LayerWeights& nl = w_.layers[l + 1];
                encode_mhc_expand_collapse(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr,
                                           nl.attn_hc, nl.attn_norm.gpu_addr, B_tot);
            } else {
                encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B_tot);
            }
            std::swap(h_cur, h_nxt);
        }

        {
            struct { uint32_t B, D; float eps; } rp{B_tot, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_mean_rms_, {h_cur->gpu_addr, w_.norm_w.gpu_addr, s_final_h_.gpu_addr},
                              &rp, sizeof(rp), B_tot, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_affine_linear(s_final_h_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, B_tot, 1u);
        mm_enc_barrier(ctx_);
        if (cand_temp > 1e-6f) {
            encode_argmax_conf(B_tot, s_out_tok_.gpu_addr, s_out_probs_.gpu_addr, s_out_max_lg_.gpu_addr);
            mm_enc_barrier(ctx_);
            encode_cand_filter(B_tot, s_out_max_lg_.gpu_addr, cand_temp);
        } else {
            encode_argmax(B_tot, s_out_tok_.gpu_addr);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        if (!capture_verify) {
            for (uint32_t i = 0; i < n_slots; ++i) kv_[slots[i]].seq_len += k_arr[i];
        }
    }

    void forward_batch_slots(const uint32_t* slots, uint32_t n_slots, const int32_t* ids,
                             uint32_t k_per_slot, bool capture_verify, float cand_temp = 0.0f) {
        uint32_t k_arr[MAX_SLOTS];
        for (uint32_t i = 0; i < n_slots; ++i) k_arr[i] = k_per_slot;
        forward_batch_slots_ragged(slots, n_slots, ids, k_arr, capture_verify, cand_temp);
    }

    // ---- Multi-Slot Cold Burst Prefill (1 weight sweep across n_slots <= 8 short uncached bursts!) ----
    bool prefill_batch_cold(const uint32_t* slots, const int32_t* const* prompts, const uint32_t* lens,
                            uint32_t n_slots, const SampleParams* sps, bool prime_mtp, int32_t* first_toks_out) {
        if (n_slots == 0u || n_slots > num_slots_) return false;
        uint32_t tok_offs[MAX_SLOTS];
        uint32_t B_tot = 0u;
        float max_temp = 0.0f;
        for (uint32_t i = 0; i < n_slots; ++i) {
            if (lens[i] == 0u || lens[i] >= max_ctx_) return false;
            tok_offs[i] = B_tot;
            B_tot += lens[i];
            max_temp = std::max(max_temp, sps[i].temperature);
        }
        if (B_tot == 0u || B_tot > MAX_CHUNK) return false;
        ensure_slots_allocated(slots, n_slots);
        for (uint32_t i = 0; i < n_slots; ++i) {
            if (!ensure_slot_kv_capacity(slots[i], lens[i] + 256u, false)) return false;
            auto& kv = kv_[slots[i]];
            kv.reset();
            kv.state_dirty = true;
            kv.sp = sps[i];
            kv.rng = SplitMix64(sps[i].seed);
            kv.pld.reset(prompts[i], lens[i]);
        }

        int32_t* tid_dst = (int32_t*)s_token_ids_.cpu_ptr;
        for (uint32_t i = 0; i < n_slots; ++i) {
            std::memcpy(tid_dst + tok_offs[i], prompts[i], (size_t)lens[i] * sizeof(int32_t));
        }
        if (max_temp > 1e-6f) std::memset(s_cand_cnt_.cpu_ptr, 0, MAX_VERIFY * sizeof(uint32_t));

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        {
            struct { uint32_t B, H, hc_mult; } ep{B_tot, Glm53Config::H, Glm53Config::HC_MULT};
            bind_and_dispatch(pso_embed_,
                              {s_token_ids_.gpu_addr, w_.embed_tokens.w.gpu_addr,
                               w_.embed_tokens.s.gpu_addr, w_.embed_tokens.b.gpu_addr, s_hc_a_.gpu_addr},
                              &ep, sizeof(ep), (Glm53Config::H / 4u + 255u) / 256u, B_tot, 1, 256);
            mm_enc_barrier(ctx_);
        }

        Slice* h_cur = &s_hc_a_;
        Slice* h_nxt = &s_hc_b_;
        encode_mhc_collapse(h_cur->gpu_addr, w_.layers[0].attn_hc, w_.layers[0].attn_norm.gpu_addr, B_tot);
        for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
            const LayerWeights& lw = w_.layers[l];
            if (!lw.is_mla) {
                encode_kda_attn_batch_ragged(lw.kda, l, slots, n_slots, lens, tok_offs, B_tot, false);
            } else {
                encode_mla_attn_batch_ragged(lw.mla, l, slots, n_slots, lens, tok_offs, B_tot);
            }
            encode_mhc_expand_collapse(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr,
                                       lw.ffn_hc, lw.ffn_norm.gpu_addr, B_tot);
            std::swap(h_cur, h_nxt);

            if (lw.is_dense) encode_dense_mlp(lw.dense_mlp, B_tot);
            else             encode_moe(lw.moe, B_tot);
            if (l + 1 < (int)Glm53Config::NUM_LAYERS) {
                const LayerWeights& nl = w_.layers[l + 1];
                encode_mhc_expand_collapse(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr,
                                           nl.attn_hc, nl.attn_norm.gpu_addr, B_tot);
            } else {
                encode_mhc_expand(s_branch_out_.gpu_addr, h_cur->gpu_addr, h_nxt->gpu_addr, B_tot);
            }
            std::swap(h_cur, h_nxt);
        }

        {
            struct { uint32_t B, D; float eps; } rp{B_tot, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_mean_rms_, {h_cur->gpu_addr, w_.norm_w.gpu_addr, s_final_h_.gpu_addr},
                              &rp, sizeof(rp), B_tot, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        constexpr size_t row_b = (size_t)Glm53Config::H * 2ull;
        for (uint32_t i = 0; i < n_slots; ++i) {
            size_t last_idx = (size_t)(tok_offs[i] + lens[i] - 1u);
            mm_enc_copy_buf(ctx_, s_final_h_.buf, s_final_h_.offset + last_idx * row_b,
                            s_mtp_h_out_.buf, s_mtp_h_out_.offset + (size_t)i * row_b, row_b);
        }
        mm_enc_barrier(ctx_);
        encode_affine_linear(s_mtp_h_out_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, n_slots, 1u);
        mm_enc_barrier(ctx_);
        if (max_temp > 1e-6f) {
            encode_argmax_conf(n_slots, s_out_tok_.gpu_addr, s_out_probs_.gpu_addr, s_out_max_lg_.gpu_addr);
            mm_enc_barrier(ctx_);
            encode_cand_filter(n_slots, s_out_max_lg_.gpu_addr, max_temp);
        } else {
            encode_argmax(n_slots, s_out_tok_.gpu_addr);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* am = (const int32_t*)s_out_tok_.cpu_ptr;
        bool any_prime = false;
        uint32_t p_off = 0u;
        uint32_t p_offs[MAX_SLOTS]{}, p_lens[MAX_SLOTS]{};
        for (uint32_t i = 0; i < n_slots; ++i) {
            auto& kv = kv_[slots[i]];
            kv.seq_len = lens[i];
            std::memcpy(kv.mtp_h_save.cpu_ptr,
                        (const uint8_t*)s_mtp_h_out_.cpu_ptr + (size_t)i * row_b, row_b);
            if (sps[i].temperature <= 1e-6f) {
                first_toks_out[i] = am[i];
            } else {
                SparseDist dist;
                build_dist_for_row(i, sps[i], dist, true);
                first_toks_out[i] = dist.sample(kv.rng);
            }
            if (prime_mtp && w_.mtp.loaded && lens[i] > 1u) {
                uint32_t np = lens[i] - 1u;
                p_offs[i] = p_off;
                p_lens[i] = np;
                std::memcpy((uint8_t*)s_mtp_h_prime_.cpu_ptr + (size_t)p_off * row_b,
                            (const uint8_t*)s_final_h_.cpu_ptr + (size_t)tok_offs[i] * row_b,
                            (size_t)np * row_b);
                std::memcpy((int32_t*)s_mtp_toks_.cpu_ptr + p_off,
                            prompts[i] + 1, (size_t)np * sizeof(int32_t));
                p_off += np;
                any_prime = true;
            }
        }
        if (any_prime) {
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if (use_r6_fused_batch_ && p_off > 0u) {
                // Move 37 Wave 3: Single-Pass Batched MTP Priming across all n_slots (32x fewer GEMMs!)
                const auto& a = w_.mtp.mla;
                {
                    struct { uint32_t B, H, hc_mult; } ep{p_off, Glm53Config::H, 1u};
                    bind_and_dispatch(pso_embed_,
                                      {s_mtp_toks_.gpu_addr, w_.embed_tokens.w.gpu_addr, w_.embed_tokens.s.gpu_addr,
                                       w_.embed_tokens.b.gpu_addr, s_mtp_e_.gpu_addr},
                                      &ep, sizeof(ep), (Glm53Config::H / 4u + 255u) / 256u, p_off, 1, 256);
                    mm_enc_barrier(ctx_);
                }
                {
                    struct { uint32_t B, D; float eps; } rp{p_off, Glm53Config::H, Glm53Config::RMS_EPS};
                    bind_and_dispatch(pso_mtp_eh_,
                                      {s_mtp_e_.gpu_addr, s_mtp_h_prime_.gpu_addr, w_.mtp.enorm.gpu_addr, w_.mtp.hnorm.gpu_addr,
                                       s_mtp_eh_.gpu_addr},
                                      &rp, sizeof(rp), p_off, 2, 1, 256);
                    mm_enc_barrier(ctx_);
                }
                encode_bf16_linear(s_mtp_eh_.gpu_addr, w_.mtp.eh_proj.gpu_addr, s_mtp_x_.gpu_addr,
                                   p_off, Glm53Config::H, 2u * Glm53Config::H, 1u);
                mm_enc_barrier(ctx_);
                {
                    struct { uint32_t B, D; float eps; } rp{p_off, Glm53Config::H, Glm53Config::RMS_EPS};
                    bind_and_dispatch(pso_rms_, {s_mtp_x_.gpu_addr, w_.mtp.attn_norm.gpu_addr, s_norm_x_.gpu_addr},
                                      &rp, sizeof(rp), p_off, 1, 1, 256);
                    mm_enc_barrier(ctx_);
                }
                encode_affine_linear(s_norm_x_.gpu_addr, a.kv_a_proj, s_mla_kva_.gpu_addr, p_off);
                encode_affine_linear(s_norm_x_.gpu_addr, a.idx_wk,    s_idx_k_.gpu_addr,   p_off);
                encode_bf16_linear(s_norm_x_.gpu_addr, a.idx_kpool_gate.gpu_addr, s_idx_g_.gpu_addr, p_off, 128u, 4096u, 0u);
                mm_enc_barrier(ctx_);

                MlaSlotDescR6* mds = (MlaSlotDescR6*)s_mla_bat_desc_.cpu_ptr + 15ull * MAX_SLOTS;
                uint32_t max_p = 1u;
                for (uint32_t i = 0; i < n_slots; ++i) {
                    const auto& c = kv_[slots[i]].mtp_mla;
                    mds[i] = {c.kv.gpu_addr, c.ring_k.gpu_addr, c.ring_g.gpu_addr, p_offs[i], p_lens[i], 0u, 0u, 0u, 0u};
                    if (p_lens[i] > max_p) max_p = p_lens[i];
                }
                uint64_t mla_desc_addr = s_mla_bat_desc_.gpu_addr + 15ull * MAX_SLOTS * sizeof(MlaSlotDescR6);
                struct { uint32_t n_slots, ring_cap; float eps; } kwp{n_slots, MlaLayerCache::RING_CAP, Glm53Config::RMS_EPS};
                bind_and_dispatch(pso_mla_kvw_bat_r6_, {s_mla_kva_.gpu_addr, a.kv_a_norm.gpu_addr, mla_desc_addr},
                                  &kwp, sizeof(kwp), max_p, n_slots, 1, 256);
                struct { uint32_t n_slots, ring_cap; float eps; } iwp{n_slots, MlaLayerCache::RING_CAP, Glm53Config::LN_EPS};
                bind_and_dispatch(pso_mla_idxkw_bat_r6_,
                                  {s_idx_k_.gpu_addr, s_idx_g_.gpu_addr, a.idx_k_norm_w.gpu_addr, a.idx_k_norm_b.gpu_addr, mla_desc_addr},
                                  &iwp, sizeof(iwp), max_p, n_slots, 1, 128);
                mm_enc_barrier(ctx_);
                bool any_pool = false;
                for (uint32_t i = 0; i < n_slots; ++i) {
                    uint32_t np = p_lens[i] / Glm53Config::IDX_KPOOL;
                    if (np > 0u) {
                        const auto& c = kv_[slots[i]].mtp_mla;
                        struct { uint32_t first_pool, num_pools, ring_cap; } pp{0u, np, MlaLayerCache::RING_CAP};
                        bind_and_dispatch(pso_mla_idx_pool_,
                                          {c.ring_k.gpu_addr, c.ring_g.gpu_addr, a.idx_kpool_ape.gpu_addr, c.pool_keys.gpu_addr},
                                          &pp, sizeof(pp), np, 1, 1, 128);
                        any_pool = true;
                    }
                }
                if (any_pool) mm_enc_barrier(ctx_);
            } else {
                for (uint32_t i = 0; i < n_slots; ++i) {
                    if (p_lens[i] == 0u) continue;
                    encode_mtp_prime_batch(slots[i],
                                           s_mtp_h_prime_.gpu_addr + (uint64_t)p_offs[i] * row_b,
                                           s_mtp_toks_.gpu_addr + (uint64_t)p_offs[i] * sizeof(int32_t),
                                           p_lens[i], 0u);
                }
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            for (uint32_t i = 0; i < n_slots; ++i) kv_[slots[i]].mtp_pos = p_lens[i];
        }
        return true;
    }

    // ---- Prefill Slot with Exact Prefix Cache + MTP Prompt Priming + Vision Splicing ----
    struct PrefillResult {
        int32_t first_token = -1;
        uint32_t cached_tokens = 0;
    };

    PrefillResult prefill_slot(uint32_t slot, const std::vector<int32_t>& prompt_ids,
                               const SampleParams& sp, bool prime_mtp = true,
                               bool use_prefix_cache = true, bool has_vision_img = false) {
        ensure_slot_allocated(slot);
        PrefillResult res{};
        size_t n = prompt_ids.size();
        if (n == 0u || n >= max_ctx_) return res;
        uint32_t want_cap = (uint32_t)std::min<size_t>(n + 256u, max_ctx_);
        if (!ensure_slot_kv_capacity(slot, want_cap, false)) return res;
        auto& kv = kv_[slot];
        kv.reset();
        kv.state_dirty = true;
        kv.sp = sp;
        kv.rng = SplitMix64(sp.seed);
        kv.pld.reset(prompt_ids.data(), prompt_ids.size());

        size_t off = 0;
        std::vector<uint16_t> prev_h(Glm53Config::H);
        bool has_prev = false;
        const bool pfx_eligible = use_prefix_cache && !has_vision_img && (n <= prefix_cache_.max_ctx());

        // Build per-token image index mapping if vision image was encoded
        std::vector<int32_t> img_map;
        if (has_vision_img && vis_cached_tokens_ > 0u) {
            img_map.resize(n, -1);
            int32_t cur_img = 0;
            for (size_t i = 0; i < n; ++i) {
                if (prompt_ids[i] == 154854 && cur_img < (int32_t)vis_cached_tokens_) {
                    img_map[i] = cur_img++;
                }
            }
        }

        // 0. Move 37 Zero-Cost Exact-Repeat Full-Prompt Cache (0 forward pass -> < 3 ms exact warm TTFT!)
        if (pfx_eligible && sp.temperature <= 1e-6f && n >= 256u) {
            const PrefixSnapshot* exact = prefix_cache_.find_exact(prompt_ids.data(), n);
            if (exact) {
                prefix_cache_.restore_exact(*exact, kv);
                res.first_token = exact->exact_first_tok;
                res.cached_tokens = (uint32_t)n;
                return res;
            }
        }

        // 1. Try Exact Prefix Cache restore (text prompts only, aligned to 4 tokens!)
        if (use_prefix_cache && !has_vision_img && n > PrefixCache::MIN_LEN) {
            uint32_t matched = 0;
            const PrefixSnapshot* snap = prefix_cache_.find_best(prompt_ids.data(), n, matched);
            if (snap && matched > 0u) {
                prefix_cache_.restore(*snap, kv, prev_h.data());
                off = matched;
                has_prev = true;
                res.cached_tokens = matched;
            }
        }

        bool do_prime = prime_mtp && w_.mtp.loaded && n > 1;
        // Pick an automatic near-end prefix cache checkpoint for prompts within prefix_cache_.max_ctx()
        // so subsequent prompts sharing the system/document prefix with a different question get ~99% cache hit!
        size_t near_end_snap = 0;
        if (pfx_eligible && n >= 160) {
            size_t turn_snap = 0;
            for (size_t i = n - 8; i > off + 128; --i) {
                if (prompt_ids[i] == 154827 || prompt_ids[i] == 154828) {
                    size_t cand = (i / 4u) * 4u;
                    if (cand > off + 128 && cand + 8 <= n) { turn_snap = cand; break; }
                }
            }
            if (turn_snap > 0 && n < 512) {
                near_end_snap = turn_snap;
            } else if (n >= 512) {
                size_t candidate = ((n > 8 ? n - 8 : n - 4) / 4u) * 4u;
                if (candidate > off + 128) near_end_snap = candidate;
            }
        }
        // Skip synchronous MTP priming on short prefix-cache hit tails (< 64 tok) to minimize warm TTFT!
        bool skip_tail_prime = (res.cached_tokens > 0u && (n - off) < 64u);

        while (off < n) {
            size_t target_end = std::min<size_t>(n, off + MAX_CHUNK);
            PrefixSnapshot* inflight_snap = nullptr;
            uint32_t chk_local = 0u;
            size_t inline_snap_pos = 0u;
            if (near_end_snap > off && near_end_snap < target_end) {
                uint32_t full_chunk = (uint32_t)(target_end - off);
                uint32_t aligned_local = (uint32_t)(((near_end_snap - off) / 4u) * 4u);
                if (use_kda_chunk_ && !has_vision_img && full_chunk >= 64u &&
                    aligned_local >= 32u && aligned_local < full_chunk && (off + aligned_local) >= PrefixCache::MIN_LEN) {
                    // Move 37 Exact 4-Aligned Zero-Split Inline Prefix Checkpoint!
                    inflight_snap = prefix_cache_.prepare_inflight(prompt_ids.data(), off + aligned_local);
                    if (inflight_snap) {
                        chk_local = aligned_local;
                        inline_snap_pos = off + aligned_local;
                    }
                } else {
                    target_end = near_end_snap;
                }
            }
            uint32_t chunk = (uint32_t)(target_end - off);
            bool is_last = (off + chunk == n);
            const int32_t* chunk_img = (!img_map.empty()) ? (img_map.data() + off) : nullptr;
            bool need_prime_here = do_prime && !skip_tail_prime;
            bool need_all_h = need_prime_here || (inflight_snap != nullptr);
            forward_tokens_slot(slot, prompt_ids.data() + off, chunk, is_last, false, false, nullptr, need_all_h, chunk_img,
                                is_last ? sp.temperature : 0.0f, 0u, false, inflight_snap, chk_local);

            std::vector<uint16_t> chk_h;
            if (inflight_snap && chk_local > 0u) {
                chk_h.resize(Glm53Config::H);
                std::memcpy(chk_h.data(),
                            (const uint8_t*)s_final_h_.cpu_ptr + (size_t)(chk_local - 1u) * Glm53Config::H * 2ull,
                            (size_t)Glm53Config::H * 2ull);
            }

            if (need_prime_here) {
                uint32_t np = has_prev ? chunk : (chunk > 1u ? chunk - 1u : 0u);
                if (np > 0u) {
                    int32_t* dst_t = (int32_t*)s_mtp_toks_.cpu_ptr;
                    uint8_t* dst_h = (uint8_t*)s_mtp_h_prime_.cpu_ptr;
                    const uint8_t* src_h = (const uint8_t*)s_final_h_.cpu_ptr;
                    constexpr size_t row_b = (size_t)Glm53Config::H * 2ull;
                    uint32_t out_i = 0u;
                    if (has_prev) {
                        std::memcpy(dst_h, prev_h.data(), row_b);
                        dst_t[0] = prompt_ids[off];
                        out_i = 1u;
                    }
                    for (uint32_t j = 0u; j + 1u < chunk; ++j) {
                        std::memcpy(dst_h + (size_t)out_i * row_b, src_h + (size_t)j * row_b, row_b);
                        dst_t[out_i] = prompt_ids[off + j + 1u];
                        out_i++;
                    }
                    mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                    encode_mtp_prime_batch(slot, s_mtp_h_prime_.gpu_addr, s_mtp_toks_.gpu_addr, np, kv.mtp_pos);
                    mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                    kv.mtp_pos += np;
                }
                std::memcpy(prev_h.data(),
                            (const uint8_t*)s_final_h_.cpu_ptr + (size_t)(chunk - 1u) * Glm53Config::H * 2ull,
                            (size_t)Glm53Config::H * 2ull);
                has_prev = true;
            }
            off += chunk;

            if (inflight_snap && inline_snap_pos > 0u) {
                prefix_cache_.finalize_inflight(inflight_snap, kv, prompt_ids.data(), inline_snap_pos, chk_h.data());
            }

            // Save exact 4-aligned prefix cache snapshot at chunk boundary or near_end_snap!
            if (pfx_eligible && !is_last && off >= 128 && (off & 3u) == 0u) {
                if (off == near_end_snap || (off % MAX_CHUNK == 0u)) {
                    prefix_cache_.save(kv, prompt_ids.data(), off, prev_h.data());
                }
            }
        }

        if (do_prime && !skip_tail_prime) {
            std::memcpy(kv.mtp_h_save.cpu_ptr, prev_h.data(), (size_t)Glm53Config::H * 2ull);
        } else {
            std::memcpy(kv.mtp_h_save.cpu_ptr, s_final_h_.cpu_ptr, (size_t)Glm53Config::H * 2ull);
            if (!do_prime) kv.mtp_pos = 0;
        }

        // Sample first token from exact target logits
        if (sp.temperature <= 1e-6f) {
            res.first_token = *(const int32_t*)s_out_tok_.cpu_ptr;
        } else {
            SparseDist dist;
            build_dist_for_row(0u, sp, dist, true);
            res.first_token = dist.sample(kv.rng);
        }
        return res;
    }

    // Deferred post-TTFT exact full-prompt cache save (0.00 ms added to cold TTFT!)
    void save_exact_prefix_cache(uint32_t slot, const std::vector<int32_t>& prompt_ids, int32_t first_tok) {
        if (slot >= MAX_SLOTS || !slot_allocated_[slot] || first_tok < 0 ||
            prompt_ids.size() < 256u || prompt_ids.size() > prefix_cache_.max_ctx()) return;
        const auto& kv = kv_[slot];
        if (kv.seq_len != prompt_ids.size()) return;
        prefix_cache_.save_exact(kv, prompt_ids.data(), prompt_ids.size(), kv.mtp_h_save.cpu_ptr, first_tok);
    }

    // Legacy wrapper for test_main.cpp
    int32_t prefill(const std::vector<int32_t>& prompt_ids, bool prime_mtp = true) {
        SampleParams sp{};
        return prefill_slot(0u, prompt_ids, sp, prime_mtp, false, false).first_token;
    }

    // ---- Single-Slot (`c1`) 100% Lossless Speculative Step (Bayes-Optimal Martingale MTP + Zero-Cost PLD + Leviathan/Chen T>=0!) ----
    int32_t step_c1_spec(uint32_t slot, int32_t anchor, int max_depth, bool use_q4_head,
                         std::vector<int32_t>& emitted_out, bool enable_pld = true) {
        ensure_slot_allocated(slot);
        auto& kv = kv_[slot];
        uint32_t need_cap = std::min(max_ctx_, std::max(kv.seq_len + 136u, kv.mtp_pos + 16u));
        ensure_slot_kv_capacity(slot, need_cap, true);
        uint32_t eff_lim = kv.kv_cap;
        bool is_greedy = (kv.sp.temperature <= 1e-6f);
        int draft_cap = std::min(std::max(max_depth, 1), 5);
        if (kv.seq_len + (uint32_t)draft_cap + 2u > eff_lim) {
            draft_cap = std::max(1, (int)eff_lim - (int)kv.seq_len - 2);
        }

        int32_t verify_ids[128];
        verify_ids[0] = anchor;
        int n_draft = 0;
        int n_b1 = 0;
        uint32_t br1_off = 0u;
        bool used_pld = false;
        if (is_greedy && enable_pld && kv.seq_len + 8u < eff_lim) {
            int pld_max = (kv.pld.prompt_len >= 128u) ? kv.pld.escalated_cap(15, 127) : 5;
            int room_pld = (int)(eff_lim - kv.seq_len - 2u);
            pld_max = std::min(pld_max, std::min(127, room_pld));
            int bypass_cap = (kv.pld.prompt_len >= 128u) ? std::min(63, room_pld) : std::min(5, room_pld);
            if (pld_max >= 3) {
                int pld_d = kv.pld.try_draft(anchor, pld_max, verify_ids + 1, bypass_cap);
                if (pld_d >= 3) {
                    n_draft = pld_d;
                    used_pld = true;
                    mtp_stats_.pld_hits++;
                }
            }
        }
        kv.pld.push(anchor);

        std::vector<SparseDist> q_dists;
        std::vector<SparseDist> q_b1_dists;
        float draft_probs[8]{};
        bool can_tree = tree_mtp_ && !used_pld && (draft_cap >= 2) &&
                        (kv.seq_len + 8u < 2048u) && (kv.mtp_pos + 8u < 2048u);
        int32_t b1_ids[4]{};
        float b1_probs[4]{};

        if (!used_pld) {
            double t_d0 = now_s();
            const AffineLinear& draft_head = use_q4_head ? w_.lm_head_q4 : w_.lm_head;
            uint32_t mp = kv.mtp_pos;

            if (is_greedy && can_tree) {
                *(int32_t*)s_mtp_toks_.cpu_ptr = anchor;
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                if (kv.pending_kda_replay > 0u) encode_slots_kda_rollback_replay(&slot, 1u);
                encode_slot_pending_repools(slot);
                encode_mtp_one_step(slot, kv.mtp_h_save.gpu_addr, s_mtp_toks_.gpu_addr, mp, draft_head,
                                    s_mtp_draft_ids_.gpu_addr, s_mtp_draft_probs_.gpu_addr,
                                    s_mtp_draft_max_.gpu_addr, true, 0.0f, true);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                if (kv.pending_kda_replay > 0u) {
                    for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l)
                        if (!Glm53Config::is_mla_layer(l)) kv.kda[l].cur ^= 1;
                    kv.pending_kda_replay = 0u;
                    kv.use_big_cap = false;
                }
                int32_t d0_0 = ((const int32_t*)s_mtp_draft_ids_.cpu_ptr)[0];
                int32_t d0_1 = ((const int32_t*)s_mtp_draft_ids_.cpu_ptr)[1];
                float   p0_0 = ((const float*)s_mtp_draft_probs_.cpu_ptr)[0];
                float   p0_1 = ((const float*)s_mtp_draft_probs_.cpu_ptr)[1];
                verify_ids[1] = d0_0;
                draft_probs[0] = p0_0;

                bool spawn_b1 = (p0_0 < 0.78f && p0_1 >= 0.14f && d0_1 != d0_0);
                if (!spawn_b1) {
                    int run_d = draft_cap;
                    if (bayes_prune_) {
                        if (run_d >= 4 && kv.accept_ema < 0.72f) run_d = 3;
                        else if (run_d == 3 && kv.accept_ema > 0.76f) run_d = 4;
                        if (run_d == 4 && max_depth >= 4 && kv.accept_ema > 0.88f) run_d = 5;
                    }
                    if (run_d > 1) {
                        mm_cmd_begin(ctx_);
                        mm_enc_begin(ctx_);
                        for (int k = 1; k < run_d; ++k) {
                            uint64_t tok_addr = (k == 1)
                                ? s_mtp_draft_ids_.gpu_addr
                                : (s_mtp_draft_ids_.gpu_addr + (uint64_t)(k) * sizeof(int32_t));
                            encode_mtp_one_step(slot, s_mtp_h_out_.gpu_addr, tok_addr, mp + (uint32_t)k, draft_head,
                                                s_mtp_draft_ids_.gpu_addr + (uint64_t)(k + 1) * sizeof(int32_t),
                                                s_mtp_draft_probs_.gpu_addr + (uint64_t)(k + 1) * sizeof(float),
                                                s_mtp_draft_max_.gpu_addr + (uint64_t)(k + 1) * sizeof(float), true, 0.0f, false);
                        }
                        mm_enc_end(ctx_);
                        mm_cmd_submit_and_wait(ctx_, nullptr);
                        for (int k = 1; k < run_d; ++k) {
                            verify_ids[k + 1] = ((const int32_t*)s_mtp_draft_ids_.cpu_ptr)[k + 1];
                            draft_probs[k]    = ((const float*)s_mtp_draft_probs_.cpu_ptr)[k + 1];
                        }
                    }
                    double d_ms = (now_s() - t_d0) * 1000.0;
                    if (bayes_prune_ && run_d >= 2) {
                        int best_k = 1; float best_tps = -1.0f; float cum_p = 1.0f, e_tok = 1.0f;
                        for (int k = 1; k <= run_d; ++k) {
                            cum_p *= std::clamp(kv.gamma_ema * draft_probs[k - 1], 0.0f, 0.995f);
                            e_tok += cum_p;
                            float tps = e_tok / ((float)d_ms + kv.verify_base_ms + kv.verify_slope_ms * (float)k);
                            if (tps > best_tps) { best_tps = tps; best_k = k; }
                        }
                        n_draft = best_k;
                    } else {
                        n_draft = run_d;
                    }
                } else {
                    std::memcpy((uint8_t*)s_mtp_h_prime_.cpu_ptr, s_mtp_h_out_.cpu_ptr, (size_t)Glm53Config::H * 2ull);
                    std::memcpy((uint8_t*)s_mtp_h_prime_.cpu_ptr + (size_t)Glm53Config::H * 2ull, s_mtp_h_out_.cpu_ptr, (size_t)Glm53Config::H * 2ull);
                    ((int32_t*)s_mtp_toks_.cpu_ptr)[0] = d0_0;
                    ((int32_t*)s_mtp_toks_.cpu_ptr)[1] = d0_1;
                    int tree_steps = std::min(draft_cap, 3);
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    for (int k = 1; k < tree_steps; ++k) {
                        uint64_t h_in = (k == 1) ? s_mtp_h_prime_.gpu_addr : s_mtp_h_out_.gpu_addr;
                        uint64_t t_in = (k == 1) ? s_mtp_toks_.gpu_addr : (s_mtp_draft_ids_.gpu_addr + (uint64_t)(2 * k) * sizeof(int32_t));
                        encode_mtp_tree_step_b2(slot, h_in, t_in, mp, (uint32_t)k, draft_head,
                                                s_mtp_draft_ids_.gpu_addr + (uint64_t)(2 * (k + 1)) * sizeof(int32_t),
                                                s_mtp_draft_probs_.gpu_addr + (uint64_t)(2 * (k + 1)) * sizeof(float),
                                                s_mtp_draft_max_.gpu_addr + (uint64_t)(2 * (k + 1)) * sizeof(float), 0.0f);
                    }
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);

                    int32_t b0_ids[4]; float b0_pr[4];
                    b0_ids[0] = d0_0; b0_pr[0] = p0_0;
                    b1_ids[0] = d0_1; b1_probs[0] = p0_1;
                    for (int k = 1; k < tree_steps; ++k) {
                        b0_ids[k]   = ((const int32_t*)s_mtp_draft_ids_.cpu_ptr)[2 * (k + 1) + 0];
                        b1_ids[k]   = ((const int32_t*)s_mtp_draft_ids_.cpu_ptr)[2 * (k + 1) + 1];
                        b0_pr[k]    = ((const float*)s_mtp_draft_probs_.cpu_ptr)[2 * (k + 1) + 0];
                        b1_probs[k] = ((const float*)s_mtp_draft_probs_.cpu_ptr)[2 * (k + 1) + 1];
                    }

                    double d_ms = (now_s() - t_d0) * 1000.0;
                    float e0[4], e1[4];
                    e0[0] = 0.0f; e1[0] = 0.0f;
                    float c0 = 1.0f, c1 = 1.0f;
                    for (int k = 1; k <= tree_steps; ++k) {
                        c0 *= std::clamp(kv.gamma_ema * b0_pr[k - 1], 0.0f, 0.995f);
                        e0[k] = e0[k - 1] + c0;
                        c1 *= std::clamp(kv.gamma_ema * b1_probs[k - 1], 0.0f, 0.995f);
                        e1[k] = e1[k - 1] + c1;
                    }
                    int best_k0 = 1, best_k1 = 0;
                    float best_tps = -1.0f;
                    int max_k1 = std::min(tree_steps, 2);
                    for (int k0 = 1; k0 <= tree_steps; ++k0) {
                        for (int k1 = 0; k1 <= max_k1; ++k1) {
                            if (k0 + k1 > 5) continue;
                            float e_tok = 1.0f + e0[k0] + e1[k1];
                            float t_est = (float)d_ms + kv.verify_base_ms + kv.verify_slope_ms * (float)(k0 + k1);
                            float tps = e_tok / t_est;
                            if (tps > best_tps) { best_tps = tps; best_k0 = k0; best_k1 = k1; }
                        }
                    }
                    n_draft = best_k0;
                    for (int k = 0; k < best_k0; ++k) {
                        verify_ids[1 + k] = b0_ids[k];
                        draft_probs[k] = b0_pr[k];
                    }
                    if (best_k1 > 0) {
                        n_b1 = best_k1;
                        br1_off = (uint32_t)(1 + best_k0);
                        for (int k = 0; k < best_k1; ++k) verify_ids[br1_off + (uint32_t)k] = b1_ids[k];
                    }
                }
            } else if (is_greedy) {
                int run_d = draft_cap;
                if (bayes_prune_) {
                    if (run_d >= 4 && kv.accept_ema < 0.72f) run_d = 3;
                    else if (run_d == 3 && kv.accept_ema > 0.76f) run_d = 4;
                    if (run_d == 4 && max_depth >= 4 && kv.accept_ema > 0.88f) run_d = 5;
                } else {
                    if (run_d >= 3 && kv.accept_ema < 0.48f) run_d = 2;
                }
                *(int32_t*)s_mtp_toks_.cpu_ptr = anchor;
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                if (kv.pending_kda_replay > 0u) encode_slots_kda_rollback_replay(&slot, 1u);
                encode_slot_pending_repools(slot);
                for (int k = 0; k < run_d; ++k) {
                    uint64_t tok_addr = (k == 0)
                        ? s_mtp_toks_.gpu_addr
                        : (s_mtp_draft_ids_.gpu_addr + (uint64_t)(k - 1) * sizeof(int32_t));
                    uint64_t h_in_addr = (k == 0) ? kv.mtp_h_save.gpu_addr : s_mtp_h_out_.gpu_addr;
                    encode_mtp_one_step(slot, h_in_addr, tok_addr, mp + (uint32_t)k, draft_head,
                                        s_mtp_draft_ids_.gpu_addr + (uint64_t)k * sizeof(int32_t),
                                        s_mtp_draft_probs_.gpu_addr + (uint64_t)k * sizeof(float),
                                        s_mtp_draft_max_.gpu_addr + (uint64_t)k * sizeof(float), true, 0.0f, false);
                }
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                if (kv.pending_kda_replay > 0u) {
                    for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l)
                        if (!Glm53Config::is_mla_layer(l)) kv.kda[l].cur ^= 1;
                    kv.pending_kda_replay = 0u;
                    kv.use_big_cap = false;
                }
                double d_ms = (now_s() - t_d0) * 1000.0;
                std::memcpy(verify_ids + 1, s_mtp_draft_ids_.cpu_ptr, (size_t)run_d * sizeof(int32_t));
                std::memcpy(draft_probs, s_mtp_draft_probs_.cpu_ptr, (size_t)run_d * sizeof(float));

                if (bayes_prune_ && run_d >= 2) {
                    int best_k = 1; float best_tps = -1.0f; float cum_p = 1.0f, e_tok = 1.0f;
                    for (int k = 1; k <= run_d; ++k) {
                        cum_p *= std::clamp(kv.gamma_ema * draft_probs[k - 1], 0.0f, 0.995f);
                        e_tok += cum_p;
                        float tps = e_tok / ((float)d_ms + kv.verify_base_ms + kv.verify_slope_ms * (float)k);
                        if (tps > best_tps) { best_tps = tps; best_k = k; }
                    }
                    n_draft = best_k;
                } else {
                    n_draft = run_d;
                }
            } else {
                q_dists.clear(); q_dists.reserve((size_t)draft_cap);
                q_b1_dists.clear();
                *(int32_t*)s_mtp_toks_.cpu_ptr = anchor;
                std::memset(s_cand_cnt_.cpu_ptr, 0, sizeof(uint32_t));
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                if (kv.pending_kda_replay > 0u) encode_slots_kda_rollback_replay(&slot, 1u);
                encode_slot_pending_repools(slot);
                encode_mtp_one_step(slot, kv.mtp_h_save.gpu_addr, s_mtp_toks_.gpu_addr, mp, draft_head,
                                    s_mtp_draft_ids_.gpu_addr, s_mtp_draft_probs_.gpu_addr,
                                    s_out_max_lg_.gpu_addr, true, kv.sp.temperature, false);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                if (kv.pending_kda_replay > 0u) {
                    for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l)
                        if (!Glm53Config::is_mla_layer(l)) kv.kda[l].cur ^= 1;
                    kv.pending_kda_replay = 0u;
                    kv.use_big_cap = false;
                }
                SparseDist q0;
                build_dist_for_row(0u, kv.sp, q0, true);
                int32_t d0_0 = q0.sample(kv.rng);
                float q0_0 = q0.prob_of(d0_0);
                int32_t d0_1 = -1; float q0_1 = 0.0f;
                for (size_t j = 0; j < q0.ids.size(); ++j) {
                    if (q0.ids[j] != d0_0 && q0.probs[j] > q0_1) { q0_1 = q0.probs[j]; d0_1 = q0.ids[j]; }
                }
                float p0_est = std::clamp(std::pow(std::max(((const float*)s_mtp_draft_probs_.cpu_ptr)[0], 0.05f), 0.35f), 0.50f, 0.99f);
                draft_probs[0] = p0_est;
                q_dists.push_back(std::move(q0));
                verify_ids[1] = d0_0;
                n_draft = 1;

                bool spawn_b1 = can_tree && (d0_1 >= 0) && (q0_0 < 0.72f) && (q0_1 >= 0.16f);
                if (spawn_b1) {
                    std::memcpy((uint8_t*)s_mtp_h_prime_.cpu_ptr, s_mtp_h_out_.cpu_ptr, (size_t)Glm53Config::H * 2ull);
                    std::memcpy((uint8_t*)s_mtp_h_prime_.cpu_ptr + (size_t)Glm53Config::H * 2ull, s_mtp_h_out_.cpu_ptr, (size_t)Glm53Config::H * 2ull);
                    ((int32_t*)s_mtp_toks_.cpu_ptr)[0] = d0_0;
                    ((int32_t*)s_mtp_toks_.cpu_ptr)[1] = d0_1;
                    std::memset(s_cand_cnt_.cpu_ptr, 0, 2u * sizeof(uint32_t));
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    encode_mtp_tree_step_b2(slot, s_mtp_h_prime_.gpu_addr, s_mtp_toks_.gpu_addr, mp, 1u, draft_head,
                                            s_mtp_draft_ids_.gpu_addr + 2ull * sizeof(int32_t),
                                            s_mtp_draft_probs_.gpu_addr + 2ull * sizeof(float),
                                            s_out_max_lg_.gpu_addr, kv.sp.temperature);
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);
                    SparseDist q1_0, q1_1;
                    build_dist_for_row(0u, kv.sp, q1_0, true);
                    build_dist_for_row(1u, kv.sp, q1_1, true);
                    int32_t d1_0 = q1_0.sample(kv.rng);
                    int32_t d1_1 = q1_1.sample(kv.rng);
                    float p1_0 = std::clamp(std::pow(std::max(((const float*)s_mtp_draft_probs_.cpu_ptr)[2], 0.05f), 0.35f), 0.50f, 0.99f);
                    float p1_1 = std::clamp(std::pow(std::max(((const float*)s_mtp_draft_probs_.cpu_ptr)[3], 0.05f), 0.35f), 0.50f, 0.99f);
                    verify_ids[2] = d1_0; draft_probs[1] = p1_0;
                    q_dists.push_back(std::move(q1_0));
                    n_draft = 2;

                    if (draft_cap >= 3) {
                        ((int32_t*)s_mtp_toks_.cpu_ptr)[0] = d1_0;
                        ((int32_t*)s_mtp_toks_.cpu_ptr)[1] = d1_1;
                        std::memset(s_cand_cnt_.cpu_ptr, 0, 2u * sizeof(uint32_t));
                        mm_cmd_begin(ctx_);
                        mm_enc_begin(ctx_);
                        encode_mtp_tree_step_b2(slot, s_mtp_h_out_.gpu_addr, s_mtp_toks_.gpu_addr, mp, 2u, draft_head,
                                                s_mtp_draft_ids_.gpu_addr + 4ull * sizeof(int32_t),
                                                s_mtp_draft_probs_.gpu_addr + 4ull * sizeof(float),
                                                s_out_max_lg_.gpu_addr, kv.sp.temperature);
                        mm_enc_end(ctx_);
                        mm_cmd_submit_and_wait(ctx_, nullptr);
                        SparseDist q2_0;
                        build_dist_for_row(0u, kv.sp, q2_0, true);
                        int32_t d2_0 = q2_0.sample(kv.rng);
                        float p2_0 = std::clamp(std::pow(std::max(((const float*)s_mtp_draft_probs_.cpu_ptr)[4], 0.05f), 0.35f), 0.50f, 0.99f);
                        verify_ids[3] = d2_0; draft_probs[2] = p2_0;
                        q_dists.push_back(std::move(q2_0));
                        n_draft = 3;
                    }
                    double d_ms = (now_s() - t_d0) * 1000.0;
                    float e_b0 = 1.0f, c0 = 1.0f;
                    for (int k = 0; k < n_draft; ++k) { c0 *= std::clamp(kv.gamma_ema * draft_probs[k], 0.0f, 0.995f); e_b0 += c0; }
                    float t_b0 = (float)d_ms + kv.verify_base_ms + kv.verify_slope_ms * (float)n_draft;
                    float p_hit_b1 = std::clamp((1.0f - p0_est) * (q0_1 / std::max(1.0f - q0_0, 0.15f)) * 1.4f, 0.0f, 0.45f);
                    float e_add1 = p_hit_b1;
                    float e_add2 = p_hit_b1 * (1.0f + std::clamp(kv.gamma_ema * p1_1, 0.0f, 0.99f));
                    float tps0 = e_b0 / t_b0;
                    float tps1 = (e_b0 + e_add1) / (t_b0 + kv.verify_slope_ms);
                    float tps2 = (e_b0 + e_add2) / (t_b0 + 2.0f * kv.verify_slope_ms);
                    if (tps2 > tps0 && tps2 >= tps1 && n_draft + 2 <= 5) {
                        br1_off = (uint32_t)(1 + n_draft);
                        verify_ids[br1_off + 0u] = d0_1;
                        verify_ids[br1_off + 1u] = d1_1;
                        q_b1_dists.push_back(std::move(q1_1));
                        n_b1 = 2;
                    } else if (tps1 > tps0 && n_draft + 1 <= 5) {
                        br1_off = (uint32_t)(1 + n_draft);
                        verify_ids[br1_off + 0u] = d0_1;
                        n_b1 = 1;
                    }
                } else {
                    int32_t cur_tok = d0_0;
                    float cum_p = std::clamp(kv.gamma_ema * p0_est, 0.0f, 0.995f);
                    float e_tok = 1.0f + cum_p;
                    for (int k = 1; k < draft_cap; ++k) {
                        if (bayes_prune_) {
                            float t_now = (float)((now_s() - t_d0) * 1000.0) + kv.verify_base_ms + kv.verify_slope_ms * (float)k;
                            float tps_now = e_tok / t_now;
                            float p_next = cum_p * std::clamp(kv.gamma_ema * 0.78f, 0.0f, 0.99f);
                            if ((e_tok + p_next) / (t_now + 0.95f + kv.verify_slope_ms) < tps_now) break;
                        }
                        *(int32_t*)s_mtp_toks_.cpu_ptr = cur_tok;
                        std::memset(s_cand_cnt_.cpu_ptr, 0, sizeof(uint32_t));
                        mm_cmd_begin(ctx_);
                        mm_enc_begin(ctx_);
                        encode_mtp_one_step(slot, s_mtp_h_out_.gpu_addr, s_mtp_toks_.gpu_addr, mp + (uint32_t)k, draft_head,
                                            s_mtp_draft_ids_.gpu_addr + (uint64_t)k * sizeof(int32_t),
                                            s_mtp_draft_probs_.gpu_addr + (uint64_t)k * sizeof(float),
                                            s_out_max_lg_.gpu_addr, true, kv.sp.temperature, false);
                        mm_enc_end(ctx_);
                        mm_cmd_submit_and_wait(ctx_, nullptr);
                        SparseDist qk;
                        build_dist_for_row(0u, kv.sp, qk, true);
                        cur_tok = qk.sample(kv.rng);
                        float q_top1 = ((const float*)s_mtp_draft_probs_.cpu_ptr)[k];
                        float p_est = std::clamp(std::pow(std::max(q_top1, 0.05f), 0.35f), 0.50f, 0.99f);
                        draft_probs[k] = p_est;
                        q_dists.push_back(std::move(qk));
                        verify_ids[k + 1] = cur_tok;
                        n_draft = k + 1;
                        cum_p *= std::clamp(kv.gamma_ema * p_est, 0.0f, 0.995f);
                        e_tok += cum_p;
                    }
                }
            }
            mtp_stats_.draft_ms += (now_s() - t_d0) * 1000.0;
        }

        uint32_t S = (uint32_t)(1 + n_draft + n_b1);
        bool use_big_cap = (S > kv.kda[0].cap_rows);
        if (use_big_cap) ensure_c1_big_cap_allocated();
        uint32_t old_seq = kv.seq_len;
        uint32_t old_mp  = kv.mtp_pos;
        double t_v0 = now_s();
        forward_tokens_slot(slot, verify_ids, S, true, true, true, nullptr, false, nullptr,
                            is_greedy ? 0.0f : kv.sp.temperature, br1_off, use_big_cap);
        double v_ms = (now_s() - t_v0) * 1000.0;
        mtp_stats_.verify_ms += v_ms;

        int n_acc = 0;
        int32_t bonus = -1;
        bool won_b1 = false;
        int n_b1_acc = 0;

        if (is_greedy) {
            const int32_t* tgt = (const int32_t*)s_out_tok_.cpu_ptr;
            if (tgt[0] == verify_ids[1]) {
                for (int i = 0; i < n_draft; ++i) {
                    if (tgt[i] == verify_ids[i + 1]) {
                        emitted_out.push_back(verify_ids[i + 1]);
                        kv.pld.push(verify_ids[i + 1]);
                        n_acc++;
                    } else break;
                }
                bonus = tgt[n_acc];
            } else if (n_b1 > 0 && tgt[0] == verify_ids[br1_off]) {
                won_b1 = true;
                emitted_out.push_back(verify_ids[br1_off]);
                kv.pld.push(verify_ids[br1_off]);
                n_b1_acc = 1;
                for (int j = 0; j + 1 < n_b1; ++j) {
                    if (tgt[br1_off + (uint32_t)j] == verify_ids[br1_off + (uint32_t)j + 1u]) {
                        emitted_out.push_back(verify_ids[br1_off + (uint32_t)j + 1u]);
                        kv.pld.push(verify_ids[br1_off + (uint32_t)j + 1u]);
                        n_b1_acc++;
                    } else break;
                }
                bonus = tgt[br1_off + (uint32_t)(n_b1_acc - 1)];
                n_acc = n_b1_acc;
            } else {
                bonus = tgt[0];
            }
        } else {
            SparseDist p_dist;
            bool rejected = false;
            for (int i = 0; i < n_draft; ++i) {
                build_dist_for_row((uint32_t)i, kv.sp, p_dist, true);
                int32_t x = verify_ids[i + 1];
                float px = p_dist.prob_of(x);
                float qx = q_dists[(size_t)i].prob_of(x);
                float alpha = (qx > 0.0f) ? std::min(1.0f, px / qx) : ((px > 0.0f) ? 1.0f : 0.0f);
                if (kv.rng.next_f32() < alpha) {
                    emitted_out.push_back(x);
                    kv.pld.push(x);
                    n_acc++;
                } else {
                    int32_t res_tok = sample_residual(p_dist, q_dists[(size_t)i], kv.rng);
                    if (i == 0 && n_b1 > 0 && res_tok == verify_ids[br1_off]) {
                        won_b1 = true;
                        emitted_out.push_back(res_tok);
                        kv.pld.push(res_tok);
                        n_b1_acc = 1;
                        bool b1_rej = false;
                        for (int j = 0; j + 1 < n_b1; ++j) {
                            build_dist_for_row(br1_off + (uint32_t)j, kv.sp, p_dist, true);
                            int32_t xb = verify_ids[br1_off + (uint32_t)j + 1u];
                            float pxb = p_dist.prob_of(xb);
                            float qxb = q_b1_dists[(size_t)j].prob_of(xb);
                            float ab = (qxb > 0.0f) ? std::min(1.0f, pxb / qxb) : ((pxb > 0.0f) ? 1.0f : 0.0f);
                            if (kv.rng.next_f32() < ab) {
                                emitted_out.push_back(xb);
                                kv.pld.push(xb);
                                n_b1_acc++;
                            } else {
                                bonus = sample_residual(p_dist, q_b1_dists[(size_t)j], kv.rng);
                                b1_rej = true;
                                break;
                            }
                        }
                        if (!b1_rej) {
                            build_dist_for_row(br1_off + (uint32_t)(n_b1_acc - 1), kv.sp, p_dist, true);
                            bonus = p_dist.sample(kv.rng);
                        }
                        n_acc = n_b1_acc;
                    } else {
                        bonus = res_tok;
                    }
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                build_dist_for_row((uint32_t)n_draft, kv.sp, p_dist, true);
                bonus = p_dist.sample(kv.rng);
            }
        }
        emitted_out.push_back(bonus);
        uint32_t keep_m = (uint32_t)(n_acc + 1);
        kv.seq_len = old_seq + keep_m;

        if (used_pld) kv.pld.observe_outcome(n_acc, n_draft);
        if (!used_pld && n_draft > 0) {
            int n_tot_prop = n_draft + n_b1;
            float rate = (float)n_acc / (float)n_draft;
            kv.accept_ema = 0.75f * kv.accept_ema + 0.25f * std::min(rate, 1.0f);
            if (!won_b1) {
                int n_obs = std::min(n_acc + 1, n_draft);
                float sum_p = 0.0f;
                for (int i = 0; i < n_obs; ++i) sum_p += draft_probs[i];
                if (sum_p > 0.25f) {
                    float obs_g = std::clamp((float)n_acc / sum_p, 0.55f, 1.05f);
                    kv.gamma_ema = 0.85f * kv.gamma_ema + 0.15f * obs_g;
                }
            }
            if (n_tot_prop >= 1 && v_ms > 10.0 && v_ms < 80.0) {
                float pred = kv.verify_base_ms + kv.verify_slope_ms * (float)n_tot_prop;
                float err = (float)v_ms - pred;
                kv.verify_slope_ms = std::clamp(kv.verify_slope_ms + 0.04f * err / (float)n_tot_prop, 2.0f, 6.0f);
            }
        }

        if (won_b1) {
            uint32_t h_idx = br1_off + (uint32_t)(n_b1_acc - 1);
            std::memcpy(kv.mtp_h_save.cpu_ptr,
                        (const uint8_t*)s_final_h_.cpu_ptr + (size_t)h_idx * Glm53Config::H * 2ull,
                        (size_t)Glm53Config::H * 2ull);
            bool full_b1 = (n_b1_acc == n_b1);
            commit_tree_branch1_state(slot, old_seq, old_mp, br1_off, (uint32_t)n_b1_acc, full_b1);
            if (full_b1) {
                for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l)
                    if (!Glm53Config::is_mla_layer(l)) kv.kda[l].cur ^= 1;
                kv.pending_kda_replay = 0u;
                kv.use_big_cap = false;
            } else {
                kv.pending_kda_replay = keep_m;
                kv.use_big_cap = use_big_cap;
            }
        } else {
            std::memcpy(kv.mtp_h_save.cpu_ptr,
                        (const uint8_t*)s_final_h_.cpu_ptr + (size_t)(keep_m - 1u) * Glm53Config::H * 2ull,
                        (size_t)Glm53Config::H * 2ull);
            if (br1_off == 0u && keep_m == S) {
                for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l)
                    if (!Glm53Config::is_mla_layer(l)) kv.kda[l].cur ^= 1;
                kv.pending_kda_replay = 0u;
                kv.use_big_cap = false;
            } else {
                kv.pending_kda_replay = keep_m;
                kv.use_big_cap = use_big_cap;
            }
        }
        if (!used_pld) kv.mtp_pos += keep_m;

        mtp_stats_.cycles++;
        mtp_stats_.proposed += (uint64_t)n_draft;
        mtp_stats_.accepted += (uint64_t)n_acc;
        mtp_stats_.emitted  += (uint64_t)keep_m;
        return bonus;
    }

    // Legacy greedy wrapper for test_main.cpp
    int32_t mtp_step_greedy(int32_t anchor, int depth, bool use_q4_head,
                            std::vector<int32_t>& emitted_out,
                            bool /*post_norm_chain*/ = true, bool /*sync_kv*/ = false) {
        return step_c1_spec(0u, anchor, depth, use_q4_head, emitted_out, false);
    }

    // ---- Multi-Slot `c2..c4 + K=1` Batched MTP Step (100% lossless greedy & Leviathan/Chen T>0!) ----
    // Each active slot i proposes 1 draft token (all n_slots in ONE batched draft CB ~1.6ms!),
    // then verifies [anchor_i, draft_i] across ALL n_slots in ONE batched verify CB (B_tot = 2*n_slots <= 8)!
    // Outputs 1 or 2 tokens per slot into emitted_out[i] and returns new anchor[i] = bonus!
    void step_batch_k1_mtp(const uint32_t* slots, const int32_t* anchors, uint32_t n_slots,
                           bool use_q4_head, int32_t* out_tok0, int32_t* out_tok1, int32_t* out_cnt) {
        if (n_slots == 0u || n_slots > MAX_SLOTS) return;
        ensure_slots_allocated(slots, n_slots);
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            ensure_slot_kv_capacity(s, std::min(max_ctx_, std::max(kv_[s].seq_len + 8u, kv_[s].mtp_pos + 8u)), true);
        }
        const AffineLinear& draft_head = use_q4_head ? w_.lm_head_q4 : w_.lm_head;

        // 1. Batched d=1 MTP Draft across all n_slots (+ deferred KDA rollback replay!) in ONE command buffer!
        float max_temp = 0.0f;
        for (uint32_t i = 0; i < n_slots; ++i) max_temp = std::max(max_temp, kv_[slots[i]].sp.temperature);
        double t_d0 = now_s();
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            ((int32_t*)s_mtp_toks_.cpu_ptr)[i] = anchors[i];
            std::memcpy((uint8_t*)s_mtp_h_prime_.cpu_ptr + (size_t)i * Glm53Config::H * 2ull,
                        kv_[s].mtp_h_save.cpu_ptr, (size_t)Glm53Config::H * 2ull);
        }
        if (max_temp > 1e-6f) std::memset(s_cand_cnt_.cpu_ptr, 0, MAX_VERIFY * sizeof(uint32_t));
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_slots_kda_rollback_replay(slots, n_slots);
        encode_mtp_batch_d1(slots, n_slots, draft_head, max_temp);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            if (kv_[s].pending_kda_replay > 0u) {
                for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l)
                    if (!Glm53Config::is_mla_layer(l)) kv_[s].kda[l].cur ^= 1;
                kv_[s].pending_kda_replay = 0u;
            }
        }
        mtp_stats_.draft_ms += (now_s() - t_d0) * 1000.0;

        // Sample draft token per slot (greedy argmax OR filtered q_dist for T>0!)
        int32_t verify_ids[2 * MAX_SLOTS];
        SparseDist q_dists[MAX_SLOTS];
        const int32_t* draft_argmax = (const int32_t*)s_mtp_draft_ids_.cpu_ptr;
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            verify_ids[2u * i] = anchors[i];
            if (kv_[s].sp.temperature <= 1e-6f) {
                verify_ids[2u * i + 1u] = draft_argmax[i];
            } else {
                build_dist_for_row(i, kv_[s].sp, q_dists[i], true);
                verify_ids[2u * i + 1u] = q_dists[i].sample(kv_[s].rng);
            }
        }

        // 2. ONE Batched Target Verify pass on B_tot = 2 * n_slots (<= 8 tokens)!
        double t_v0 = now_s();
        forward_batch_slots(slots, n_slots, verify_ids, 2u, true, max_temp);
        mtp_stats_.verify_ms += (now_s() - t_v0) * 1000.0;

        // 3. Per-slot exact lossless verification + state commit/defer!
        const int32_t* tgt = (const int32_t*)s_out_tok_.cpu_ptr;
        SparseDist p_dist;
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            auto& kv = kv_[s];
            int32_t d0 = verify_ids[2u * i + 1u];
            bool acc = false;
            int32_t bonus = -1;

            if (kv.sp.temperature <= 1e-6f) {
                if (tgt[2u * i] == d0) {
                    acc = true;
                    bonus = tgt[2u * i + 1u];
                } else {
                    bonus = tgt[2u * i];
                }
            } else {
                build_dist_for_row(2u * i, kv.sp, p_dist, true);
                float px = p_dist.prob_of(d0);
                float qx = q_dists[i].prob_of(d0);
                float alpha = (qx > 0.0f) ? std::min(1.0f, px / qx) : ((px > 0.0f) ? 1.0f : 0.0f);
                if (kv.rng.next_f32() < alpha) {
                    acc = true;
                    build_dist_for_row(2u * i + 1u, kv.sp, p_dist, true);
                    bonus = p_dist.sample(kv.rng);
                } else {
                    bonus = sample_residual(p_dist, q_dists[i], kv.rng);
                }
            }

            uint32_t keep_m = acc ? 2u : 1u;
            if (acc) { out_tok0[i] = d0; out_tok1[i] = bonus; out_cnt[i] = 2; }
            else     { out_tok0[i] = bonus; out_tok1[i] = -1; out_cnt[i] = 1; }

            kv.seq_len += keep_m;
            kv.mtp_pos += keep_m;
            std::memcpy(kv.mtp_h_save.cpu_ptr,
                        (const uint8_t*)s_final_h_.cpu_ptr + (size_t)(2u * i + keep_m - 1u) * Glm53Config::H * 2ull,
                        (size_t)Glm53Config::H * 2ull);

            if (keep_m == 2u) {
                for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l)
                    if (!Glm53Config::is_mla_layer(l)) kv.kda[l].cur ^= 1;
                kv.pending_kda_replay = 0u;
            } else {
                kv.pending_kda_replay = 1u;
            }
            mtp_stats_.proposed += 1u;
            mtp_stats_.accepted += (acc ? 1u : 0u);
            mtp_stats_.emitted  += keep_m;
        }
        mtp_stats_.cycles++;
    }

    // Multi-slot AR batch step (`K=0`, B_tot = n_slots <= 4 -> 0 draft overhead, 0 KDA blits!)
    void step_batch_ar(const uint32_t* slots, const int32_t* anchors, uint32_t n_slots,
                       int32_t* out_tok0, int32_t* out_tok1, int32_t* out_cnt) {
        if (n_slots == 0u || n_slots > MAX_SLOTS) return;
        ensure_slots_allocated(slots, n_slots);
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            ensure_slot_kv_capacity(s, std::min(max_ctx_, kv_[s].seq_len + 4u), true);
        }
        double t_v0 = now_s();
        forward_batch_slots(slots, n_slots, anchors, 1u, false);
        mtp_stats_.verify_ms += (now_s() - t_v0) * 1000.0;
        const int32_t* tgt = (const int32_t*)s_out_tok_.cpu_ptr;
        SparseDist p_dist;
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            auto& kv = kv_[s];
            int32_t tok;
            if (kv.sp.temperature <= 1e-6f) {
                tok = tgt[i];
            } else {
                build_filtered_dist(last_logits(i), Glm53Config::VOCAB_VALID, kv.sp, p_dist, sample_scratch_);
                tok = p_dist.sample(kv.rng);
            }
            out_tok0[i] = tok;
            out_tok1[i] = -1;
            out_cnt[i] = 1;
            std::memcpy(kv.mtp_h_save.cpu_ptr,
                        (const uint8_t*)s_final_h_.cpu_ptr + (size_t)i * Glm53Config::H * 2ull,
                        (size_t)Glm53Config::H * 2ull);
            mtp_stats_.emitted += 1u;
        }
        mtp_stats_.cycles++;
    }

    // Multi-slot `c2..c4 + K=2` Batched MTP Step with Move 37 Multi-Stream Marginal-Cost R* Pruner!
    // 100% lossless greedy T=0.0 AND Leviathan/Chen T>0.0!
    // Writes 1..3 tokens per slot into out_toks[i*4 + 0..2] and count into out_cnt[i]!
    void step_batch_k2_mtp(const uint32_t* slots, const int32_t* anchors, uint32_t n_slots,
                           bool use_q4_head, int32_t* out_toks_flat, int32_t* out_cnt,
                           const int32_t* rem_tokens = nullptr) {
        if (n_slots == 0u || n_slots > MAX_SLOTS) return;
        ensure_slots_allocated(slots, n_slots);
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            ensure_slot_kv_capacity(s, std::min(max_ctx_, std::max(kv_[s].seq_len + 12u, kv_[s].mtp_pos + 12u)), true);
        }
        const AffineLinear& draft_head = use_q4_head ? w_.lm_head_q4 : w_.lm_head;
        const uint32_t max_k = (n_slots <= 16u) ? ((c4_max_k_ >= 3u) ? 3u : 2u) : c_hi_max_k_;
        const uint32_t m_cap = (n_slots <= 4u) ? c4_m_cap_ : ((n_slots <= 8u) ? c8_m_cap_ : ((n_slots <= 16u) ? c16_m_cap_ : ((n_slots <= 32u) ? c32_m_cap_ : c64_m_cap_)));

        float max_temp = 0.0f;
        for (uint32_t i = 0; i < n_slots; ++i) max_temp = std::max(max_temp, kv_[slots[i]].sp.temperature);
        bool all_greedy = (max_temp <= 1e-6f);

        int32_t cand_d[3][MAX_SLOTS];
        float p_d[3][MAX_SLOTS];
        SparseDist q_dists[3][MAX_SLOTS];

        // 1. Batched d=2..3 MTP Draft across all n_slots <= 8 (+ deferred KDA rollback + exact softmax conf!)
        double t_d0 = now_s();
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            ((int32_t*)s_mtp_toks_.cpu_ptr)[i] = anchors[i];
            std::memcpy((uint8_t*)s_mtp_h_prime_.cpu_ptr + (size_t)i * Glm53Config::H * 2ull,
                        kv_[s].mtp_h_save.cpu_ptr, (size_t)Glm53Config::H * 2ull);
        }

        if (all_greedy) {
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            encode_slots_kda_rollback_replay(slots, n_slots);
            encode_mtp_batch_step(slots, n_slots, s_mtp_h_prime_.gpu_addr, s_mtp_toks_.gpu_addr, 0u, draft_head,
                                  s_mtp_draft_ids_.gpu_addr, s_mtp_draft_probs_.gpu_addr, 0.0f);
            encode_mtp_batch_step(slots, n_slots, s_mtp_h_out_.gpu_addr, s_mtp_draft_ids_.gpu_addr, 1u, draft_head,
                                  s_mtp_draft_ids_.gpu_addr + (uint64_t)MAX_SLOTS * sizeof(int32_t),
                                  s_mtp_draft_probs_.gpu_addr + (uint64_t)MAX_SLOTS * sizeof(float), 0.0f);
            if (max_k >= 3u) {
                encode_mtp_batch_step(slots, n_slots, s_mtp_h_out_.gpu_addr,
                                      s_mtp_draft_ids_.gpu_addr + (uint64_t)MAX_SLOTS * sizeof(int32_t), 2u, draft_head,
                                      s_mtp_draft_ids_.gpu_addr + 2ull * (uint64_t)MAX_SLOTS * sizeof(int32_t),
                                      s_mtp_draft_probs_.gpu_addr + 2ull * (uint64_t)MAX_SLOTS * sizeof(float), 0.0f);
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            for (uint32_t i = 0; i < n_slots; ++i) {
                uint32_t s = slots[i];
                if (kv_[s].pending_kda_replay > 0u) {
                    for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l)
                        if (!Glm53Config::is_mla_layer(l)) kv_[s].kda[l].cur ^= 1;
                    kv_[s].pending_kda_replay = 0u;
                    kv_[s].use_big_cap = false;
                }
            }
            const int32_t* d_ids = (const int32_t*)s_mtp_draft_ids_.cpu_ptr;
            const float* d_pr = (const float*)s_mtp_draft_probs_.cpu_ptr;
            for (uint32_t k = 0; k < max_k; ++k) {
                for (uint32_t i = 0; i < n_slots; ++i) {
                    cand_d[k][i] = d_ids[k * MAX_SLOTS + i];
                    p_d[k][i] = d_pr[k * MAX_SLOTS + i];
                }
            }
        } else {
            // Lossless Leviathan/Chen T>0 batched K=2..3 draft with GPU candidate filter!
            for (uint32_t k = 0; k < max_k; ++k) {
                std::memset(s_cand_cnt_.cpu_ptr, 0, MAX_VERIFY * sizeof(uint32_t));
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                if (k == 0u) encode_slots_kda_rollback_replay(slots, n_slots);
                uint64_t h_in = (k == 0u) ? s_mtp_h_prime_.gpu_addr : s_mtp_h_out_.gpu_addr;
                encode_mtp_batch_step(slots, n_slots, h_in, s_mtp_toks_.gpu_addr, k, draft_head,
                                      s_mtp_draft_ids_.gpu_addr + (uint64_t)k * MAX_SLOTS * sizeof(int32_t),
                                      s_mtp_draft_probs_.gpu_addr + (uint64_t)k * MAX_SLOTS * sizeof(float), max_temp);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                if (k == 0u) {
                    for (uint32_t i = 0; i < n_slots; ++i) {
                        uint32_t s = slots[i];
                        if (kv_[s].pending_kda_replay > 0u) {
                            for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l)
                                if (!Glm53Config::is_mla_layer(l)) kv_[s].kda[l].cur ^= 1;
                            kv_[s].pending_kda_replay = 0u;
                        }
                    }
                }
                const int32_t* dk_arg = (const int32_t*)s_mtp_draft_ids_.cpu_ptr + k * MAX_SLOTS;
                const float* prk = (const float*)s_mtp_draft_probs_.cpu_ptr + k * MAX_SLOTS;
                int32_t* tok_in = (int32_t*)s_mtp_toks_.cpu_ptr;
                for (uint32_t i = 0; i < n_slots; ++i) {
                    uint32_t s = slots[i];
                    if (kv_[s].sp.temperature <= 1e-6f) {
                        tok_in[i] = dk_arg[i];
                        p_d[k][i] = prk[i];
                    } else {
                        build_dist_for_row(i, kv_[s].sp, q_dists[k][i], true);
                        tok_in[i] = q_dists[k][i].sample(kv_[s].rng);
                        p_d[k][i] = std::clamp(std::pow(std::max(prk[i], 0.05f), 0.35f), 0.50f, 0.99f);
                    }
                    cand_d[k][i] = tok_in[i];
                }
            }
        }
        double d_ms = (now_s() - t_d0) * 1000.0;
        mtp_stats_.draft_ms += d_ms;

        // 2. Move 37 Two-Regime Global-Argmax Concave HETERO_BATCH R* Allocation across c2..c16!
        uint32_t k_arr[MAX_SLOTS];
        if (c4_rstar_) {
            struct Cand { float gain; float score; uint32_t slot_i; };
            Cand cands[3 * MAX_SLOTS];
            uint32_t n_cands = 0u;
            float avg_rem = 0.0f;
            if (rem_tokens && n_slots > 1u) {
                for (uint32_t i = 0; i < n_slots; ++i) avg_rem += (float)std::max<int32_t>(1, rem_tokens[i]);
                avg_rem /= (float)n_slots;
            }
            for (uint32_t i = 0; i < n_slots; ++i) {
                k_arr[i] = 1u;
                float urg = 1.0f;
                if (rem_tokens && avg_rem > 1.0f) {
                    float rel = ((float)std::max<int32_t>(1, rem_tokens[i]) - avg_rem) / std::max(avg_rem, 16.0f);
                    urg = 1.0f + 0.35f * std::max(-0.5f, std::min(1.0f, rel));
                }
                uint32_t lim_k = max_k;
                if (rem_tokens && rem_tokens[i] > 0) {
                    lim_k = std::min<uint32_t>(lim_k, (uint32_t)std::max<int32_t>(0, rem_tokens[i] - 1));
                }
                float gam = kv_[slots[i]].gamma_ema;
                float cum = 1.0f;
                for (uint32_t k = 0; k < lim_k; ++k) {
                    cum *= std::clamp(gam * p_d[k][i], 0.0f, 0.995f);
                    cands[n_cands++] = {cum, cum * urg, i};
                }
            }
            std::sort(cands, cands + n_cands, [](const Cand& a, const Cand& b) { return a.score > b.score; });
            auto est_t = [&](uint32_t B) -> float {
                // Empirical M5 Ultra marginal cost: R4 ver_2r_r3 (B<30) + R5 Count-Split nax16_db (B>=30)!
                // Two-Regime M5 Ultra cost: Wave 1 winner for c2..c8 + Wave 2 multi-slot concave curve for c9..c32!
                if (n_slots <= 8u) {
                    float base = (float)d_ms + 18.0f + 2.55f * (float)(std::min(B, 16u) - 1u);
                    if (B > 16u) base += 1.65f * (float)(std::min(B, 32u) - 16u);
                    if (B > 32u) base += 0.88f * (float)(B - 32u);
                    return base;
                }
                float base = (float)d_ms + 18.0f + 1.05f * (float)n_slots + 2.10f * (float)(std::min(B, 16u) - 1u);
                if (B > 16u) base += 1.45f * (float)(std::min(B, 32u) - 16u);
                if (B > 32u) base += 0.78f * (float)(std::min(B, 64u) - 32u);
                if (B > 64u) base += 0.55f * (float)(std::min(B, 128u) - 64u);
                if (B > 128u) base += 0.36f * (float)(B - 128u);
                return base;
            };
            uint32_t max_B = std::min<uint32_t>(m_cap, std::min<uint32_t>(MAX_VERIFY, (max_k + 1u) * n_slots));
            float best_tps = (float)n_slots / est_t(n_slots);
            uint32_t best_add = 0u;
            float e_tok = (float)n_slots;
            for (uint32_t a = 0u; a < n_cands && (n_slots + a + 1u) <= max_B; ++a) {
                e_tok += cands[a].gain;
                float tps = e_tok / est_t(n_slots + a + 1u);
                if (tps > best_tps) {
                    best_tps = tps;
                    best_add = a + 1u;
                }
            }
            for (uint32_t a = 0u; a < best_add; ++a) k_arr[cands[a].slot_i]++;
        } else {
            uint32_t per = std::max(1u, std::min(max_k + 1u, MAX_VERIFY / n_slots));
            for (uint32_t i = 0; i < n_slots; ++i) k_arr[i] = per;
        }

        int32_t verify_ids[MAX_VERIFY];
        uint32_t tok_offs[MAX_SLOTS];
        uint32_t B_tot = 0u;
        for (uint32_t i = 0; i < n_slots; ++i) {
            tok_offs[i] = B_tot;
            verify_ids[B_tot++] = anchors[i];
            for (uint32_t k = 0; k + 1u < k_arr[i]; ++k) verify_ids[B_tot++] = cand_d[k][i];
        }

        // 3. ONE Ragged Batched Verify Pass on B_tot <= 32 tokens!
        double t_v0 = now_s();
        forward_batch_slots_ragged(slots, n_slots, verify_ids, k_arr, true, max_temp);
        mtp_stats_.verify_ms += (now_s() - t_v0) * 1000.0;

        // 4. Per-slot exact lossless verification (greedy OR Leviathan/Chen T>0!)
        const int32_t* tgt = (const int32_t*)s_out_tok_.cpu_ptr;
        SparseDist p_dist;
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            auto& kv = kv_[s];
            uint32_t off = tok_offs[i];
            int n_draft = (int)k_arr[i] - 1;
            int n_acc = 0;
            int32_t bonus = -1;
            if (kv.sp.temperature <= 1e-6f) {
                for (int k = 0; k < n_draft; ++k) {
                    if (tgt[off + (uint32_t)k] == verify_ids[off + (uint32_t)k + 1u]) {
                        out_toks_flat[4u * i + (uint32_t)n_acc] = verify_ids[off + (uint32_t)k + 1u];
                        n_acc++;
                    } else break;
                }
                bonus = tgt[off + (uint32_t)n_acc];
            } else {
                bool rejected = false;
                for (int k = 0; k < n_draft; ++k) {
                    build_dist_for_row(off + (uint32_t)k, kv.sp, p_dist, true);
                    int32_t x = verify_ids[off + (uint32_t)k + 1u];
                    const SparseDist& qd = q_dists[k][i];
                    float px = p_dist.prob_of(x);
                    float qx = qd.prob_of(x);
                    float alpha = (qx > 0.0f) ? std::min(1.0f, px / qx) : ((px > 0.0f) ? 1.0f : 0.0f);
                    if (kv.rng.next_f32() < alpha) {
                        out_toks_flat[4u * i + (uint32_t)n_acc] = x;
                        n_acc++;
                    } else {
                        bonus = sample_residual(p_dist, qd, kv.rng);
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    build_dist_for_row(off + (uint32_t)n_draft, kv.sp, p_dist, true);
                    bonus = p_dist.sample(kv.rng);
                }
            }
            out_toks_flat[4u * i + (uint32_t)n_acc] = bonus;
            uint32_t keep_m = (uint32_t)(n_acc + 1);
            out_cnt[i] = (int32_t)keep_m;
            kv.seq_len += keep_m;
            kv.mtp_pos += keep_m;
            std::memcpy(kv.mtp_h_save.cpu_ptr,
                        (const uint8_t*)s_final_h_.cpu_ptr + (size_t)(off + keep_m - 1u) * Glm53Config::H * 2ull,
                        (size_t)Glm53Config::H * 2ull);
            if (keep_m == k_arr[i]) {
                for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l)
                    if (!Glm53Config::is_mla_layer(l)) kv.kda[l].cur ^= 1;
                kv.pending_kda_replay = 0u;
            } else {
                kv.pending_kda_replay = keep_m;
            }
            if (n_draft > 0) {
                int n_obs = std::min(n_acc + 1, n_draft);
                float sum_p = 0.0f;
                for (int k = 0; k < n_obs; ++k) sum_p += p_d[k][i];
                if (sum_p > 0.25f) {
                    float obs_g = std::clamp((float)n_acc / sum_p, 0.55f, 1.05f);
                    kv.gamma_ema = 0.85f * kv.gamma_ema + 0.15f * obs_g;
                }
            }
            mtp_stats_.proposed += (uint64_t)n_draft;
            mtp_stats_.accepted += (uint64_t)n_acc;
            mtp_stats_.emitted  += keep_m;
        }
        mtp_stats_.cycles++;
    }

    void profile_b1_breakdown() {
        int32_t tok = 785;
        std::memcpy(s_token_ids_.cpu_ptr, &tok, sizeof(int32_t));
        uint32_t pos = kv_[0].seq_len;
        auto time_fn = [&](auto&& fn, int reps = 5) -> double {
            double best = 1e9;
            for (int r = 0; r < reps; ++r) {
                MMCommitTiming tm{};
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                fn();
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, &tm);
                double ms = (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                if (ms < best) best = ms;
            }
            return best;
        };
        double ms_mhc  = time_fn([&]() { encode_mhc_expand_collapse(s_branch_out_.gpu_addr, s_hc_a_.gpu_addr, s_hc_b_.gpu_addr, w_.layers[0].attn_hc, w_.layers[0].attn_norm.gpu_addr, 1u); });
        double ms_kda  = time_fn([&]() { encode_kda_attn(w_.layers[0].kda, kv_[0].kda[0], 1u, false); });
        double ms_mla  = time_fn([&]() { encode_mla_attn(w_.layers[3].mla, kv_[0].mla[3], 1u, pos); });
        double ms_dmlp = time_fn([&]() { encode_dense_mlp(w_.layers[0].dense_mlp, 1u); });
        double ms_moe  = time_fn([&]() { encode_moe(w_.layers[3].moe, 1u); });
        double ms_head = time_fn([&]() {
            struct { uint32_t B, D; float eps; } rp{1u, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_mean_rms_, {s_hc_a_.gpu_addr, w_.norm_w.gpu_addr, s_final_h_.gpu_addr}, &rp, sizeof(rp), 1, 1, 1, 256);
            mm_enc_barrier(ctx_);
            encode_affine_linear(s_final_h_.gpu_addr, w_.lm_head, s_logits_.gpu_addr, 1u, 1u);
        });
        printf("\n=== GLM-5.3-Flash B=1 GPU Breakdown (best of 5) ===\n");
        printf("  mHC (c+e) x90 : %.2f ms (%.3f / call)\n", ms_mhc * 90, ms_mhc);
        printf("  KDA attn  x34 : %.2f ms (%.3f / L)\n", ms_kda * 34, ms_kda);
        printf("  MLA attn  x11 : %.2f ms (%.3f / L)\n", ms_mla * 11, ms_mla);
        printf("  Dense MLP x 3 : %.2f ms (%.3f / L)\n", ms_dmlp * 3, ms_dmlp);
        printf("  MoE (288) x42 : %.2f ms (%.3f / L)\n", ms_moe * 42, ms_moe);
        printf("  Head + lm_head: %.2f ms\n", ms_head);
        double est = ms_mhc*90 + ms_kda*34 + ms_mla*11 + ms_dmlp*3 + ms_moe*42 + ms_head;
        printf("  Estimated Sum : %.2f ms (%.1f tok/s AR)\n\n", est, 1000.0 / est);

        // Also profile B=2048 prefill component breakdown (1 chunk = 2048 tokens!)
        const uint32_t PB = 2048u;
        auto time_pf = [&](auto&& fn) -> double {
            double best = 1e9;
            for (int r = 0; r < 3; ++r) {
                MMCommitTiming tm{};
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                fn();
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, &tm);
                double ms = (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                if (ms < best) best = ms;
            }
            return best;
        };
        double pf_mhc   = time_pf([&]() { encode_mhc_collapse(s_hc_a_.gpu_addr, w_.layers[0].attn_hc, w_.layers[0].attn_norm.gpu_addr, PB); encode_mhc_expand(s_branch_out_.gpu_addr, s_hc_a_.gpu_addr, s_hc_b_.gpu_addr, PB); });
        double pf_kda   = time_pf([&]() { encode_kda_attn(w_.layers[0].kda, kv_[0].kda[0], PB, false); });
        double pf_kda_prep = 0.0, pf_kda_scan = 0.0;
        double pf_kda_delta = time_pf([&]() {
            if (use_kda_chunk_) {
                uint32_t n_chunks = (PB + 31u) >> 5;
                auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
                uint64_t qdec_addr = s_kda_g_f32_.gpu_addr;
                uint64_t gend_addr = qdec_addr + al256((size_t)PB * 8192ull * 2ull);
                uint64_t mqk_addr  = gend_addr + al256((size_t)n_chunks * 64ull * 128ull * sizeof(float));
                struct { uint32_t B, H, D, n_chunks; float lower_bound; uint32_t chk_chunk; } kp{
                    PB, Glm53Config::KDA_HEADS, Glm53Config::KDA_HD, n_chunks, Glm53Config::KDA_LOWER_BND, 0u
                };
                bind_and_dispatch(pso_kda_chunk_prep_r4_,
                                  {s_kda_q_out_.gpu_addr, s_kda_k_out_.gpu_addr, s_kda_v_out_.gpu_addr,
                                   s_kda_a_.gpu_addr, s_kda_b_.gpu_addr,
                                   w_.layers[0].kda.A_log.gpu_addr, w_.layers[0].kda.dt_bias.gpu_addr,
                                   s_kda_q_.gpu_addr, s_kda_k_.gpu_addr, s_kda_v_.gpu_addr,
                                   qdec_addr, gend_addr, mqk_addr},
                                  &kp, sizeof(kp), n_chunks, Glm53Config::KDA_HEADS, 1, 128);
                mm_enc_barrier(ctx_);
                bind_and_dispatch(pso_kda_chunk_scan_r4_,
                                  {s_kda_q_.gpu_addr, s_kda_k_.gpu_addr, s_kda_v_.gpu_addr,
                                   qdec_addr, gend_addr, mqk_addr,
                                   kv_[0].kda[0].state[0].gpu_addr, kv_[0].kda[0].state[0].gpu_addr,
                                   s_kda_y_.gpu_addr, kv_[0].kda[0].state[0].gpu_addr},
                                  &kp, sizeof(kp), Glm53Config::KDA_HD / 32u, Glm53Config::KDA_HEADS, 1, 128);
            } else {
                struct { uint32_t B, H, D; float lower_bound; } dp{PB, Glm53Config::KDA_HEADS, Glm53Config::KDA_HD, Glm53Config::KDA_LOWER_BND};
                bind_and_dispatch(pso_kda_delta_r4_,
                                  {s_kda_q_out_.gpu_addr, s_kda_k_out_.gpu_addr, s_kda_v_out_.gpu_addr,
                                   s_kda_a_.gpu_addr, s_kda_b_.gpu_addr,
                                   w_.layers[0].kda.A_log.gpu_addr, w_.layers[0].kda.dt_bias.gpu_addr,
                                   kv_[0].kda[0].state[0].gpu_addr, kv_[0].kda[0].state[0].gpu_addr, s_kda_y_.gpu_addr},
                                  &dp, sizeof(dp), Glm53Config::KDA_HD / 32u, Glm53Config::KDA_HEADS, 1, 256);
            }
        });
        if (use_kda_chunk_) {
            uint32_t n_chunks = (PB + 31u) >> 5;
            auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
            uint64_t qdec_addr = s_kda_g_f32_.gpu_addr;
            uint64_t gend_addr = qdec_addr + al256((size_t)PB * 8192ull * 2ull);
            uint64_t mqk_addr  = gend_addr + al256((size_t)n_chunks * 64ull * 128ull * sizeof(float));
            struct { uint32_t B, H, D, n_chunks; float lower_bound; uint32_t chk_chunk; } kp{
                PB, Glm53Config::KDA_HEADS, Glm53Config::KDA_HD, n_chunks, Glm53Config::KDA_LOWER_BND, 0u
            };
            pf_kda_prep = time_pf([&]() {
                bind_and_dispatch(pso_kda_chunk_prep_r4_,
                                  {s_kda_q_out_.gpu_addr, s_kda_k_out_.gpu_addr, s_kda_v_out_.gpu_addr,
                                   s_kda_a_.gpu_addr, s_kda_b_.gpu_addr,
                                   w_.layers[0].kda.A_log.gpu_addr, w_.layers[0].kda.dt_bias.gpu_addr,
                                   s_kda_q_.gpu_addr, s_kda_k_.gpu_addr, s_kda_v_.gpu_addr,
                                   qdec_addr, gend_addr, mqk_addr},
                                  &kp, sizeof(kp), n_chunks, Glm53Config::KDA_HEADS, 1, 128);
            });
            pf_kda_scan = time_pf([&]() {
                bind_and_dispatch(pso_kda_chunk_scan_r4_,
                                  {s_kda_q_.gpu_addr, s_kda_k_.gpu_addr, s_kda_v_.gpu_addr,
                                   qdec_addr, gend_addr, mqk_addr,
                                   kv_[0].kda[0].state[0].gpu_addr, kv_[0].kda[0].state[0].gpu_addr,
                                   s_kda_y_.gpu_addr, kv_[0].kda[0].state[0].gpu_addr},
                                  &kp, sizeof(kp), Glm53Config::KDA_HD / 32u, Glm53Config::KDA_HEADS, 1, 128);
            });
        }
        double pf_kda_conv = time_pf([&]() {
            struct { uint32_t B, D, head_dim; float eps, q_scale; uint32_t chk_r; } cp{PB, Glm53Config::KDA_DIM, Glm53Config::KDA_HD, 1e-6f, 1.0f / std::sqrt(128.0f), 0u};
            bind_and_dispatch(pso_kda_conv_pf_r4_,
                              {s_kda_q_.gpu_addr, s_kda_k_.gpu_addr, s_kda_v_.gpu_addr,
                               s_kda_q_out_.gpu_addr, s_kda_k_out_.gpu_addr, s_kda_v_out_.gpu_addr,
                               w_.layers[0].kda.q_conv1d.gpu_addr, w_.layers[0].kda.k_conv1d.gpu_addr, w_.layers[0].kda.v_conv1d.gpu_addr,
                               kv_[0].kda[0].conv[0].gpu_addr, kv_[0].kda[0].conv[0].gpu_addr, kv_[0].kda[0].conv[0].gpu_addr},
                              &cp, sizeof(cp), Glm53Config::KDA_HEADS, (PB + 31u) >> 5, 3, Glm53Config::KDA_HD);
            mm_enc_barrier(ctx_);
            struct { uint32_t B, D, head_dim; float eps, q_scale; } cpw{PB, Glm53Config::KDA_DIM, Glm53Config::KDA_HD, 1e-6f, 1.0f / std::sqrt(128.0f)};
            bind_and_dispatch(pso_kda_conv_ws_,
                              {s_kda_q_.gpu_addr, s_kda_k_.gpu_addr, s_kda_v_.gpu_addr, kv_[0].kda[0].conv[0].gpu_addr},
                              &cpw, sizeof(cpw), Glm53Config::KDA_HEADS, 3, 1, Glm53Config::KDA_HD);
        });
        double pf_mla   = time_pf([&]() { encode_mla_attn(w_.layers[3].mla, kv_[0].mla[3], PB, 0u); });
        double pf_mla_16k = time_pf([&]() { encode_mla_attn(w_.layers[3].mla, kv_[0].mla[3], PB, 14336u); });
        double pf_dmlp  = time_pf([&]() { encode_dense_mlp(w_.layers[0].dense_mlp, PB); });
        double pf_moe   = time_pf([&]() { encode_moe(w_.layers[3].moe, PB); });
        double pf_moe_sh = time_pf([&]() {
            const auto& m = w_.layers[3].moe;
            encode_bf16_linear(s_norm_x_.gpu_addr, m.gate_w.gpu_addr, s_router_lg_.gpu_addr, PB, Glm53Config::NUM_EXPERTS, Glm53Config::H, 0u);
            encode_affine_linear(s_norm_x_.gpu_addr, m.sh_gate, s_sh_g_.gpu_addr, PB);
            encode_affine_linear(s_norm_x_.gpu_addr, m.sh_up,   s_sh_u_.gpu_addr, PB);
            mm_enc_barrier(ctx_);
            struct { uint32_t n; } ep{PB * m.sh_gate.N};
            bind_and_dispatch(pso_swiglu_pair_, {s_sh_g_.gpu_addr, s_sh_u_.gpu_addr, s_sh_g_.gpu_addr}, &ep, sizeof(ep), (ep.n + 1023u) / 1024u, 1, 1, 256);
            mm_enc_barrier(ctx_);
            encode_affine_linear(s_sh_g_.gpu_addr, m.sh_down, s_sh_out_.gpu_addr, PB);
        });
        double pf_sum   = pf_mhc*90 + pf_kda*34 + pf_mla*11 + pf_dmlp*3 + pf_moe*42;
        printf("=== GLM-5.3-Flash B=2048 Prefill GPU Breakdown (best of 3) ===\n");
        printf("  mHC (c+e) x90 : %6.1f ms (%5.2f / call)\n", pf_mhc * 90, pf_mhc);
        printf("  KDA attn  x34 : %6.1f ms (%5.2f / L)  [conv=%.1fms delta=%.1fms (prep=%.1f+scan=%.1f) projs=%.1fms]\n",
               pf_kda * 34, pf_kda, pf_kda_conv * 34, pf_kda_delta * 34, pf_kda_prep * 34, pf_kda_scan * 34,
               (pf_kda - pf_kda_conv - pf_kda_delta) * 34);
        printf("  MLA attn  x11 : %6.1f ms (%5.2f / L)  [@16K_sparse: %.1f ms (%.2f / L)]\n",
               pf_mla * 11, pf_mla, pf_mla_16k * 11, pf_mla_16k);
        printf("  Dense MLP x 3 : %6.1f ms (%5.2f / L)\n", pf_dmlp * 3, pf_dmlp);
        printf("  MoE (288) x42 : %6.1f ms (%5.2f / L)  [sh+rtr=%.1fms routed=%.1fms]\n",
               pf_moe * 42, pf_moe, pf_moe_sh * 42, (pf_moe - pf_moe_sh) * 42);
        printf("  Estimated Sum : %6.1f ms -> %.1f tok/s\n\n", pf_sum, (double)PB * 1000.0 / pf_sum);
    }

    // Move 37 Round 7 Wave 2: Noise-Controlled mla_sdpa_mpp8_r7 A/B + Parity!
    void shootout_r7(const std::vector<int32_t>& prompt) {
        auto time_med = [&](auto&& fn, int warm = 2, int reps = 5) -> double {
            for (int w = 0; w < warm; ++w) {
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            }
            std::vector<double> ts;
            ts.reserve(reps);
            for (int r = 0; r < reps; ++r) {
                MMCommitTiming tm{};
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, &tm);
                ts.push_back((double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6);
            }
            std::sort(ts.begin(), ts.end());
            return ts[reps / 2];
        };
        auto bf16_to_f32 = [](uint16_t b) -> float {
            uint32_t u = (uint32_t)b << 16;
            float f; std::memcpy(&f, &u, 4); return f;
        };
        const uint32_t PB = 2048u;
        {
            std::vector<int32_t> p(PB);
            for (size_t i = 0; i < PB; ++i) p[i] = prompt[(i * 13u + 5u) % prompt.size()];
            std::memcpy(s_token_ids_.cpu_ptr, p.data(), PB * sizeof(int32_t));
            mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
            struct { uint32_t B, H, hc_mult; } ep{PB, Glm53Config::H, Glm53Config::HC_MULT};
            bind_and_dispatch(pso_embed_, {s_token_ids_.gpu_addr, w_.embed_tokens.w.gpu_addr,
                              w_.embed_tokens.s.gpu_addr, w_.embed_tokens.b.gpu_addr, s_hc_a_.gpu_addr},
                              &ep, sizeof(ep), (Glm53Config::H / 4u + 255u) / 256u, PB, 1, 256);
            mm_enc_barrier(ctx_);
            encode_mhc_collapse(s_hc_a_.gpu_addr, w_.layers[3].attn_hc, w_.layers[3].attn_norm.gpu_addr, PB);
            encode_mla_attn(w_.layers[3].mla, kv_[0].mla[3], PB, 0u);
            mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
        }
        const auto& c = kv_[0].mla[3];
        // Populate realistic sel_idx for sparse 16K
        int32_t* si = (int32_t*)s_idx_sel_.cpu_ptr;
        for (uint32_t b = 0; b < PB; ++b) {
            for (uint32_t k = 0; k < Glm53Config::IDX_OUT_W; ++k) si[(size_t)b * Glm53Config::IDX_OUT_W + k] = (int32_t)((k * 7u + b) % 14336u);
        }
        printf("\n=== R7 Wave 2: mla_sdpa_mpp8_r7 (8-SG 32H Lockstep) vs mla_sdpa_mpp4_r4 ===\n");
        for (int mode = 0; mode < 2; ++mode) {
            uint32_t sp_pos = (mode == 0) ? 0u : 14336u;
            uint32_t sp_len = (mode == 0) ? 0u : Glm53Config::IDX_OUT_W;
            struct { uint32_t B, start_pos, sparse_len; float scale; } ap{PB, sp_pos, sp_len, 1.0f / std::sqrt(256.0f)};
            double ms_r4 = time_med([&]() {
                bind_and_dispatch(pso_mla_sdpa_mpp4_r4_, {s_mla_q_abs_.gpu_addr, c.kv.gpu_addr, s_idx_sel_.gpu_addr, s_mla_o_abs_.gpu_addr},
                                  &ap, sizeof(ap), 4, PB, 1, 128);
            });
            size_t chk_n = 65536u;
            std::vector<uint16_t> ref(chk_n);
            std::memcpy(ref.data(), s_mla_o_abs_.cpu_ptr, chk_n * 2);
            double ms_r7_8 = time_med([&]() {
                bind_and_dispatch(pso_mla_sdpa_mpp8_r7_, {s_mla_q_abs_.gpu_addr, c.kv.gpu_addr, s_idx_sel_.gpu_addr, s_mla_o_abs_.gpu_addr},
                                  &ap, sizeof(ap), 2, PB, 1, 256);
            });
            float err8 = 0.0f;
            for (size_t i = 0; i < chk_n; ++i) err8 = std::max(err8, std::fabs(bf16_to_f32(ref[i]) - bf16_to_f32(((const uint16_t*)s_mla_o_abs_.cpu_ptr)[i])));
            printf("  [MLA SDPA %-10s B=%u] R4_4sg=%.3fms | R7_8sg=%.3fms(%+.1f%% err=%.5f)\n",
                   (mode == 0 ? "dense2k" : "sparse16k"), PB, ms_r4,
                   ms_r7_8, 100.0*(ms_r7_8-ms_r4)/ms_r4, err8);
        }
        printf("=== End R7 Wave 2 MLA Shootout ===\n\n");
    }

private:
    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    MetalArena* weight_arena_ = nullptr;
    MetalArena* kv_arena_ = nullptr;
    MetalArena* slot_arenas_[MAX_SLOTS]{};
    MetalArena* slot_kv_arenas_[MAX_SLOTS]{};
    bool slot_allocated_[MAX_SLOTS]{};
    size_t total_elastic_kv_bytes_ = 0ull;
    static constexpr size_t GLOBAL_ELASTIC_KV_BUDGET = 160ull << 30; // 160 GiB elastic KV safety ceiling (total RSS << 445 GiB!)
    uint32_t max_ctx_ = 20480u;
    uint32_t num_slots_ = MAX_SLOTS;
    uint32_t vis_cached_tokens_ = 0u;
    MMBuffer* vis_multi_buf_ = nullptr;
    size_t vis_multi_cap_tokens_ = 0u;
    uint64_t active_vis_out_addr_ = 0ull;
    size_t idx_scores_cap_floats_ = 0u;
    bool bayes_prune_ = true;
    bool c4_rstar_ = true;
    uint32_t c4_m_cap_ = 20u;
    uint32_t c8_m_cap_ = 36u;
    uint32_t c16_m_cap_ = 64u;
    uint32_t c32_m_cap_ = 128u;
    uint32_t c64_m_cap_ = 256u;
    uint32_t c_hi_max_k_ = 3u;
    uint32_t sk_max_b_ = 64u;
    bool use_r6_fused_batch_ = true;
    int moe_split_thresh_ = 2;
    MetalArena* c1_big_cap_arena_ = nullptr;
    KdaLayerCache c1_big_cap_[Glm53Config::NUM_LAYERS]{};
    uint32_t moe_bm64_max_ = 2560u;
    bool use_kda_chunk_ = true;
    static constexpr uint32_t MAX_CAND = 512u;
    Glm53Weights w_;
    KVCacheSlot kv_[MAX_SLOTS];
    PrefixCache prefix_cache_;
    MtpStats mtp_stats_;
    std::vector<std::pair<float, int32_t>> sample_scratch_;

    MMPipeline *pso_first_touch_=nullptr, *pso_embed_=nullptr, *pso_embed_splice_=nullptr,
               *pso_rms_=nullptr, *pso_mean_rms_=nullptr, *pso_mtp_eh_=nullptr, *pso_vec_add_=nullptr,
               *pso_mhc_mix_=nullptr, *pso_mhc_pack25_=nullptr, *pso_mhc_sink_=nullptr, *pso_mhc_expand_=nullptr, *pso_mhc_exp_mix_=nullptr,
               *pso_aff_b1_=nullptr, *pso_aff_mb_=nullptr, *pso_q8_gu_b1_=nullptr, *pso_swiglu_pair_=nullptr,
               *pso_bf16_b1_=nullptr, *pso_bf16_mb_=nullptr, *pso_router_topk_=nullptr,
               *pso_moe_gu_=nullptr, *pso_moe_down_=nullptr, *pso_moe_comb_=nullptr,
               *pso_kda_conv_=nullptr, *pso_kda_conv_pf_=nullptr, *pso_kda_conv_ws_=nullptr,
               *pso_kda_preg_=nullptr, *pso_kda_delta_=nullptr, *pso_kda_delta_4dv_=nullptr, *pso_kda_onorm_=nullptr,
               *pso_mla_q_emb_=nullptr, *pso_mla_unemb_=nullptr, *pso_mla_kv_w_=nullptr,
               *pso_mla_idx_kw_=nullptr, *pso_mla_idx_pool_=nullptr, *pso_mla_idx_score_=nullptr,
               *pso_mla_idx_topk_=nullptr, *pso_mla_sdpa_=nullptr, *pso_argmax1_=nullptr, *pso_argmax2_=nullptr,
               *pso_argmax_c1_=nullptr, *pso_argmax_c2_=nullptr, *pso_cand_filt_=nullptr,
               *pso_aff_nax_=nullptr, *pso_aff_nax_m128_=nullptr, *pso_aff_nax_m64_=nullptr, *pso_aff_nax_m32_=nullptr, *pso_aff_nax_m16_=nullptr, *pso_bf16_nax_=nullptr, *pso_moe_bkt_build_=nullptr, *pso_moe_gather_=nullptr,
               *pso_moe_ver_gu_=nullptr, *pso_moe_ver_dn_=nullptr, *pso_moe_nax_gu_=nullptr,
               *pso_moe_nax_dn_=nullptr, *pso_mla_idx_score_nax_=nullptr,
               *pso_mla_sdpa_dense_=nullptr, *pso_mla_sdpa_sparse_=nullptr, *pso_mla_head_nax_=nullptr, *pso_moe_up_seg128_=nullptr, *pso_moe_dn_seg128_=nullptr,
                *pso_aff_seg128_=nullptr, *pso_mla_idx_topk_r8_=nullptr,
                *pso_mla_sdpa_mpp_r3_=nullptr, *pso_mla_sdpa_nope_r3_=nullptr,
                *pso_aff_nax_m16_sk_r3_=nullptr, *pso_splitk_red_r3_=nullptr,
                *pso_aff_mb_lo_r3_=nullptr, *pso_aff_mb_hi_r3_=nullptr,
                *pso_rtr_bkt_r3_=nullptr, *pso_moe_ver_gu_2r_r3_=nullptr, *pso_moe_ver_dn_2r_r3_=nullptr,
                *pso_aff_nax_m16_r3_=nullptr, *pso_amx_top2_1_r3_=nullptr, *pso_amx_top2_2_r3_=nullptr,
                *pso_kda_conv_tree_r3_=nullptr, *pso_kda_delta_tree_r3_=nullptr, *pso_mla_sdpa_tree_r3_=nullptr,
                *pso_vis_qkv_=nullptr, *pso_vis_sdpa_=nullptr, *pso_vis_ln_gelu_=nullptr,
                *pso_mhc_mix_r4_=nullptr, *pso_kda_delta_r4_=nullptr, *pso_mla_idx_score_r4_=nullptr,
                *pso_mla_sdpa_mpp4_r4_=nullptr, *pso_aff_seg128_r4_=nullptr, *pso_bf16_seg128_r4_=nullptr,
                *pso_mla_head_seg128_r4_=nullptr, *pso_moe_up_seg64_r4_=nullptr, *pso_moe_dn_seg64_r4_=nullptr,
                *pso_mhc_expand_r4_=nullptr, *pso_aff_nax_m32_r4_=nullptr,
                *pso_kda_chunk_prep_r4_=nullptr, *pso_kda_chunk_scan_r4_=nullptr,
                *pso_kda_conv_pf_r4_=nullptr, *pso_kda_onorm_r4_=nullptr,
                *pso_rtr_bkt_split_r5_=nullptr, *pso_moe_nax16_db_gu_=nullptr, *pso_moe_nax16_db_dn_=nullptr,
                *pso_kda_conv_bat_r6_=nullptr, *pso_kda_delta_bat_r6_=nullptr,
                *pso_kda_rb_conv_r6_=nullptr, *pso_kda_rb_delta_r6_=nullptr,
                *pso_mla_kvw_bat_r6_=nullptr, *pso_mla_idxkw_bat_r6_=nullptr, *pso_mla_sdpa_bat_r6_=nullptr,
                *pso_aff_m128_n32_8k_r7_=nullptr,
                *pso_moe_nax64_3tg_gu_r7_=nullptr, *pso_moe_nax64_3tg_dn_r7_=nullptr,
                *pso_rtr_bkt_split3_r7_=nullptr,
                *pso_mhc_exp_mix_nax_r7_=nullptr, *pso_mhc_mix_nax_r7_=nullptr,
                *pso_mla_sdpa_mpp8_r7_=nullptr;

    struct KdaSlotDescR6 {
        uint64_t conv_in, conv_out, state_in, state_out;
        uint64_t cap_qkv, cap_q, cap_k, cap_v, cap_a, cap_b;
        uint32_t tok_off, k_len, cap_rows, _pad;
    };
    struct KdaRollbackDescR6 {
        uint64_t q_cw, k_cw, v_cw, a_log, dt_b;
        uint64_t conv_in, conv_out, state_in, state_out;
        uint64_t cap_qkv, cap_q, cap_k, cap_v, cap_a, cap_b;
        uint32_t km, cap_rows;
    };
    struct MlaSlotDescR6 {
        uint64_t kv_cache, ring_k, ring_g;
        uint32_t tok_off, k_len, start_pos, sparse_len, _pad0, _pad1;
    };
    Slice s_kda_bat_desc_, s_kda_rb_desc_, s_mla_bat_desc_;

    // LLM Scratch buffers
    Slice s_token_ids_, s_img_idx_, s_hc_a_, s_hc_b_, s_mhc_mix_, s_mhc_mix24_, s_mhc_post_, s_mhc_comb_, s_norm_x_, s_branch_out_;
    Slice s_kda_q_, s_kda_k_, s_kda_v_, s_kda_q_out_, s_kda_k_out_, s_kda_v_out_, s_kda_g_f32_, s_kda_fa_, s_kda_ga_, s_kda_a_, s_kda_g_, s_kda_b_, s_kda_y_;
    Slice s_mla_qa_, s_mla_qb_, s_mla_kva_, s_mla_q_abs_, s_mla_o_abs_, s_mla_o_;
    Slice s_idx_k_, s_idx_g_, s_idx_q_, s_idx_w_, s_idx_scores_, s_idx_sel_;
    Slice s_dense_g_, s_dense_u_, s_router_lg_, s_exp_ids_, s_exp_w_;
    Slice s_moe_mid_, s_moe_out_, s_sh_g_, s_sh_u_, s_sh_out_;
    Slice s_moe_offs_, s_moe_sorted_, s_moe_tiles_, s_moe_ind_gu_, s_moe_ind_dn_, s_moe_ind_hi_gu_, s_moe_ind_hi_dn_, s_moe_ind_mega_gu_, s_moe_ind_mega_dn_;
    Slice s_final_h_, s_logits_, s_am_val_, s_am_idx_, s_am_sum_, s_out_tok_, s_out_probs_, s_out_max_lg_;
    Slice s_cand_cnt_, s_cand_ids_, s_cand_vals_;
    Slice s_mtp_toks_, s_mtp_e_, s_mtp_eh_, s_mtp_x_, s_mtp_h_out_, s_mtp_h_prime_, s_mtp_draft_ids_, s_mtp_draft_probs_, s_mtp_draft_max_;
    Slice s_sk_tmp_, s_sk_tmp2_, s_am_v2_, s_am_i2_;
    uint32_t c4_max_k_ = 3u;
    bool tree_mtp_ = false;

    // Vision Scratch buffers (only allocated when load_vision=true, ~0.85 GiB!)
    Slice s_vis_patch_, s_vis_cos_, s_vis_sin_, s_vis_x_, s_vis_xn_, s_vis_br_;
    Slice s_vis_qkv_, s_vis_q_, s_vis_k_, s_vis_v_, s_vis_g_, s_vis_u_;
    Slice s_vis_m1_, s_vis_m2_, s_vis_mg_, s_vis_mu_, s_vis_out_;

    void alloc_scratch(MetalArena& a, uint32_t /*max_ctx*/, bool with_vision) {
        size_t B = MAX_CHUNK;
        // Fixed 132 MiB indexer score scratch (identical to 32K baseline -> ZERO cold RSS bloat at 1M context!).
        // Long-context (>32K) prefills automatically sub-tile score+topk within idx_scores_cap_floats_.
        idx_scores_cap_floats_ = B * (32768u / 4u + 2u);
        s_token_ids_  = a.alloc(B * sizeof(int32_t));
        s_img_idx_    = a.alloc(B * sizeof(int32_t));
        s_hc_a_       = a.alloc(B * 4ull * 4096 * 2);
        s_hc_b_       = a.alloc(B * 4ull * 4096 * 2);
        s_mhc_mix_    = a.alloc(B * 25ull * 4ull * sizeof(float));
        s_mhc_mix24_  = a.alloc(B * 24ull * sizeof(float));
        s_mhc_post_   = a.alloc(B * 4ull * sizeof(float));
        s_mhc_comb_   = a.alloc(B * 16ull * sizeof(float));
        s_norm_x_     = a.alloc(B * 4096 * 2);
        s_branch_out_ = a.alloc(B * 4096 * 2);

        // Move 37 R3 Pool A Aliased Scratch: KDA, MLA, DenseMLP, and MoE are strictly mutually exclusive!
        auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
        size_t sz_kda = al256(B*8192*2)*9 + al256(B*8192*4) + al256(B*128*2)*2 + al256(B*64*2);
        size_t sz_mla = al256(B*1536*2) + al256(B*16384*2)*2 + al256(B*512*2) + al256(B*64ull*512*2)*2
                      + al256(B*128*2) + al256(B*128*4) + al256(B*4096*2) + al256(B*32*2)
                      + al256(idx_scores_cap_floats_ * sizeof(float)) + al256(B*Glm53Config::IDX_OUT_W*4);
        size_t sz_moe = al256(B*Glm53Config::DENSE_I*2)*2 + al256(B*Glm53Config::NUM_EXPERTS*4)
                      + al256(B*Glm53Config::TOP_K*4)*2 + al256(B*Glm53Config::TOP_K*Glm53Config::MOE_INTER*2)
                      + al256(B*Glm53Config::TOP_K*Glm53Config::H*2) + al256(B*Glm53Config::MOE_INTER*2)*2
                      + al256(B*Glm53Config::H*2) + al256((Glm53Config::NUM_EXPERTS+1u)*4)
                      + al256(B*Glm53Config::TOP_K*4) + al256((Glm53Config::NUM_EXPERTS+B*Glm53Config::TOP_K)*8ull) + 1024ull;
        size_t pool_sz = std::max({sz_kda, sz_mla, sz_moe});
        Slice poolA = a.alloc(pool_sz);
        auto carve = [&](size_t& cur, size_t bytes) -> Slice {
            Slice s;
            s.buf = poolA.buf;
            s.offset = poolA.offset + cur;
            s.size = bytes;
            s.gpu_addr = poolA.gpu_addr + cur;
            s.cpu_ptr = (uint8_t*)poolA.cpu_ptr + cur;
            cur += al256(bytes);
            return s;
        };
        {
            size_t c = 0;
            s_kda_q_      = carve(c, B * 8192 * 2);
            s_kda_k_      = carve(c, B * 8192 * 2);
            s_kda_v_      = carve(c, B * 8192 * 2);
            s_kda_q_out_  = carve(c, B * 8192 * 2);
            s_kda_k_out_  = carve(c, B * 8192 * 2);
            s_kda_v_out_  = carve(c, B * 8192 * 2);
            s_kda_g_f32_  = carve(c, B * 8192 * sizeof(float));
            s_kda_fa_     = carve(c, B * 128 * 2);
            s_kda_ga_     = carve(c, B * 128 * 2);
            s_kda_a_      = carve(c, B * 8192 * 2);
            s_kda_g_      = carve(c, B * 8192 * 2);
            s_kda_b_      = carve(c, B * 64 * 2);
            s_kda_y_      = carve(c, B * 8192 * 2);
        }
        {
            size_t c = 0;
            s_mla_qa_     = carve(c, B * 1536 * 2);
            s_mla_qb_     = carve(c, B * 16384 * 2);
            s_mla_kva_    = carve(c, B * 512 * 2);
            s_mla_q_abs_  = carve(c, B * 64ull * 512 * 2);
            s_mla_o_abs_  = carve(c, B * 64ull * 512 * 2);
            s_mla_o_      = carve(c, B * 16384 * 2);
            s_idx_k_      = carve(c, B * 128 * 2);
            s_idx_g_      = carve(c, B * 128 * sizeof(float));
            s_idx_q_      = carve(c, B * 4096 * 2);
            s_idx_w_      = carve(c, B * 32 * 2);
            s_idx_scores_ = carve(c, idx_scores_cap_floats_ * sizeof(float));
            s_idx_sel_    = carve(c, B * Glm53Config::IDX_OUT_W * sizeof(int32_t));
        }
        {
            size_t c = 0;
            s_dense_g_    = carve(c, B * Glm53Config::DENSE_I * 2);
            s_dense_u_    = carve(c, B * Glm53Config::DENSE_I * 2);
            s_router_lg_  = carve(c, B * Glm53Config::NUM_EXPERTS * sizeof(float));
            s_exp_ids_    = carve(c, B * Glm53Config::TOP_K * sizeof(uint32_t));
            s_exp_w_      = carve(c, B * Glm53Config::TOP_K * sizeof(float));
            s_moe_mid_    = carve(c, B * Glm53Config::TOP_K * Glm53Config::MOE_INTER * 2);
            s_moe_out_    = carve(c, B * Glm53Config::TOP_K * Glm53Config::H * 2);
            s_sh_g_       = carve(c, B * Glm53Config::MOE_INTER * 2);
            s_sh_u_       = carve(c, B * Glm53Config::MOE_INTER * 2);
            s_sh_out_     = carve(c, B * Glm53Config::H * 2);
            s_moe_offs_   = carve(c, (Glm53Config::NUM_EXPERTS + 1u) * sizeof(uint32_t));
            s_moe_sorted_ = carve(c, B * Glm53Config::TOP_K * sizeof(uint32_t));
            s_moe_tiles_  = carve(c, (Glm53Config::NUM_EXPERTS + B * Glm53Config::TOP_K) * 2ull * sizeof(uint32_t));
            s_moe_ind_gu_ = carve(c, 4ull * sizeof(uint32_t));
            s_moe_ind_dn_ = carve(c, 4ull * sizeof(uint32_t));
            s_moe_ind_hi_gu_ = carve(c, 4ull * sizeof(uint32_t));
            s_moe_ind_hi_dn_ = carve(c, 4ull * sizeof(uint32_t));
            s_moe_ind_mega_gu_ = carve(c, 4ull * sizeof(uint32_t));
            s_moe_ind_mega_dn_ = carve(c, 4ull * sizeof(uint32_t));
        }

        s_final_h_    = a.alloc(B * Glm53Config::H * 2);
        s_logits_     = a.alloc((size_t)MAX_VERIFY * Glm53Config::VOCAB_SIZE * sizeof(float));
        s_am_val_     = a.alloc((size_t)MAX_VERIFY * 256 * sizeof(float));
        s_am_idx_     = a.alloc((size_t)MAX_VERIFY * 256 * sizeof(int32_t));
        s_am_sum_     = a.alloc((size_t)MAX_VERIFY * 256 * sizeof(float));
        s_out_tok_    = a.alloc((size_t)MAX_VERIFY * sizeof(int32_t));
        s_out_probs_  = a.alloc((size_t)MAX_VERIFY * sizeof(float));
        s_out_max_lg_ = a.alloc((size_t)MAX_VERIFY * sizeof(float));
        s_cand_cnt_   = a.alloc((size_t)MAX_VERIFY * sizeof(uint32_t));
        s_cand_ids_   = a.alloc((size_t)MAX_VERIFY * MAX_CAND * sizeof(int32_t));
        s_cand_vals_  = a.alloc((size_t)MAX_VERIFY * MAX_CAND * sizeof(float));

        s_mtp_toks_        = a.alloc(B * sizeof(int32_t));
        s_mtp_e_           = a.alloc(B * Glm53Config::H * 2);
        s_mtp_eh_          = a.alloc(B * 2ull * Glm53Config::H * 2);
        s_mtp_x_           = a.alloc(B * Glm53Config::H * 2);
        s_mtp_h_out_       = a.alloc((size_t)MAX_SLOTS * Glm53Config::H * 2);
        s_mtp_h_prime_     = a.alloc(B * Glm53Config::H * 2);
        s_mtp_draft_ids_   = a.alloc((size_t)MAX_VERIFY * sizeof(int32_t));
        s_mtp_draft_probs_ = a.alloc((size_t)MAX_VERIFY * sizeof(float));
        s_mtp_draft_max_   = a.alloc((size_t)MAX_VERIFY * sizeof(float));
        s_sk_tmp_          = a.alloc(4ull * 64ull * 16384ull * sizeof(float)); // 16 MiB Split-K partials #0 (M<=64!)
        s_sk_tmp2_         = a.alloc(4ull * 64ull * 4096ull * sizeof(float));  // 4 MiB Split-K partials #1 (parallel sh_up M<=64!)
        s_am_v2_           = a.alloc((size_t)MAX_VERIFY * 256 * sizeof(float));
        s_am_i2_           = a.alloc((size_t)MAX_VERIFY * 256 * sizeof(int32_t));
        s_kda_bat_desc_    = a.alloc(34ull * MAX_SLOTS * sizeof(KdaSlotDescR6));
        s_kda_rb_desc_     = a.alloc(34ull * MAX_SLOTS * sizeof(KdaRollbackDescR6));
        s_mla_bat_desc_    = a.alloc(16ull * MAX_SLOTS * sizeof(MlaSlotDescR6));

        if (with_vision) {
            size_t Np = MAX_VIS_PATCHES;
            size_t Nm = Np >> 2;
            s_vis_patch_ = a.alloc(Np * 1176ull * 2);
            s_vis_cos_   = a.alloc(Np * 64ull * sizeof(float));
            s_vis_sin_   = a.alloc(Np * 64ull * sizeof(float));
            s_vis_x_     = a.alloc(Np * 1024ull * 2);
            s_vis_xn_    = a.alloc(Np * 1024ull * 2);
            s_vis_br_    = a.alloc(Np * 1024ull * 2);
            s_vis_qkv_   = a.alloc(Np * 3072ull * 2);
            s_vis_q_     = a.alloc(Np * 1024ull * 2);
            s_vis_k_     = a.alloc(Np * 1024ull * 2);
            s_vis_v_     = a.alloc(Np * 1024ull * 2);
            s_vis_g_     = a.alloc(Np * 4096ull * 2);
            s_vis_u_     = a.alloc(Np * 4096ull * 2);
            s_vis_m1_    = a.alloc(Nm * 4096ull * 2);
            s_vis_m2_    = a.alloc(Nm * 4096ull * 2);
            s_vis_mg_    = a.alloc(Nm * 10240ull * 2);
            s_vis_mu_    = a.alloc(Nm * 10240ull * 2);
            s_vis_out_   = a.alloc(Nm * 4096ull * 2);
        }
    }

    void bind_and_dispatch(MMPipeline* pso, std::initializer_list<uint64_t> bufs,
                           const void* params, size_t psize,
                           uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx) {
        mm_enc_set_pipeline(ctx_, pso);
        uint32_t idx = 0;
        for (uint64_t addr : bufs) mm_argtable_set_addr(at_, idx++, addr);
        if (params && psize > 0) {
            uint64_t pa = mm_push_constants(ctx_, params, psize);
            mm_argtable_set_addr(at_, idx, pa);
        }
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, gx, gy, gz, tx, 1, 1);
    }

    void bind_and_dispatch_indirect(MMPipeline* pso, std::initializer_list<uint64_t> bufs,
                                    const void* params, size_t psize,
                                    uint64_t indirect_addr, uint32_t tx) {
        mm_enc_set_pipeline(ctx_, pso);
        uint32_t idx = 0;
        for (uint64_t addr : bufs) mm_argtable_set_addr(at_, idx++, addr);
        if (params && psize > 0) {
            uint64_t pa = mm_push_constants(ctx_, params, psize);
            mm_argtable_set_addr(at_, idx, pa);
        }
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg_indirect(ctx_, indirect_addr, tx, 1, 1);
    }

    void encode_affine_linear(uint64_t x_addr, const AffineLinear& al, uint64_t y_addr,
                              uint32_t B, uint32_t flags = 0u, uint64_t aux_addr = 0ull, bool allow_sk = false) {
        if (allow_sk && B >= 8u && B <= sk_max_b_ && (al.K & 63u) == 0u && (flags & 2u) == 0u &&
            (al.bits == 4u || al.bits == 8u) && al.N <= 16384u && al.K >= 2048u) {
            uint32_t sk = (B <= 16u)
                ? ((al.K >= 8192u) ? 8u : ((al.K >= 4096u) ? 4u : 2u))
                : ((al.K >= 8192u) ? 4u : 2u);
            if (al.N > 8192u && sk > 4u) sk = 4u;
            struct { uint32_t M, N, K, bits, SK, flags; } sp{B, al.N, al.K, al.bits, sk, flags};
            bind_and_dispatch(pso_aff_nax_m16_sk_r3_,
                              {x_addr, al.w.gpu_addr, al.s.gpu_addr, al.b.gpu_addr, s_sk_tmp_.gpu_addr},
                              &sp, sizeof(sp), (al.N + 31u) >> 5, sk, (B + 15u) >> 4, 128);
            mm_enc_barrier(ctx_);
            bind_and_dispatch(pso_splitk_red_r3_, {s_sk_tmp_.gpu_addr, y_addr},
                              &sp, sizeof(sp), (al.N + 255u) >> 8, B, 1, 256);
            return;
        }
        if (B >= 9u && (al.K & 63u) == 0u && (flags & 2u) == 0u) {
            struct { uint32_t M, N, K, bits, flags; } np{B, al.N, al.K, al.bits, flags};
            if (B <= 16u) {
                if (al.bits == 4u || al.bits == 8u) {
                    bind_and_dispatch(pso_aff_nax_m16_r3_, {x_addr, al.w.gpu_addr, al.s.gpu_addr, al.b.gpu_addr, y_addr},
                                      &np, sizeof(np), (al.N + 31u) >> 5, 1u, 1, 128);
                } else {
                    bind_and_dispatch(pso_aff_nax_m16_, {x_addr, al.w.gpu_addr, al.s.gpu_addr, al.b.gpu_addr, y_addr},
                                      &np, sizeof(np), (al.N + 31u) >> 5, 1u, 1, 128);
                }
            } else if (B < 96u && (al.K & 127u) == 0u && (al.bits == 4u || al.bits == 8u)) {
                bind_and_dispatch(pso_aff_nax_m32_r4_, {x_addr, al.w.gpu_addr, al.s.gpu_addr, al.b.gpu_addr, y_addr},
                                  &np, sizeof(np), (al.N + 63u) >> 6, (B + 31u) >> 5, 1, 128);
            } else if (B <= 32u) {
                bind_and_dispatch(pso_aff_nax_m32_, {x_addr, al.w.gpu_addr, al.s.gpu_addr, al.b.gpu_addr, y_addr},
                                  &np, sizeof(np), (al.N + 63u) >> 6, 1u, 1, 128);
            } else if (B < 96u) {
                bind_and_dispatch(pso_aff_nax_m64_, {x_addr, al.w.gpu_addr, al.s.gpu_addr, al.b.gpu_addr, y_addr},
                                  &np, sizeof(np), (al.N + 63u) >> 6, (B + 63u) >> 6, 1, 128);
            } else if ((al.K & 127u) == 0u && (al.bits == 4u || al.bits == 8u)) {
                if ((al.bits == 8u && al.N <= 4096u) || (al.bits == 4u && al.N >= 16384u && al.K <= 2048u)) {
                    bind_and_dispatch(pso_aff_m128_n32_8k_r7_, {x_addr, al.w.gpu_addr, al.s.gpu_addr, al.b.gpu_addr, y_addr},
                                      &np, sizeof(np), (al.N + 31u) >> 5, (B + 127u) >> 7, 1, 128);
                } else {
                    bind_and_dispatch(pso_aff_seg128_r4_, {x_addr, al.w.gpu_addr, al.s.gpu_addr, al.b.gpu_addr, y_addr},
                                      &np, sizeof(np), (al.N + 63u) >> 6, (B + 127u) >> 7, 1, 256);
                }
            } else {
                bind_and_dispatch(pso_aff_nax_m128_, {x_addr, al.w.gpu_addr, al.s.gpu_addr, al.b.gpu_addr, y_addr},
                                  &np, sizeof(np), (al.N + 63u) >> 6, (B + 127u) >> 7, 1, 256);
            }
            return;
        }
        struct { uint32_t B, N, K, bits, flags; } p{B, al.N, al.K, al.bits, flags};
        uint64_t aux = aux_addr ? aux_addr : y_addr;
        if (B == 1u) {
            bind_and_dispatch(pso_aff_b1_, {x_addr, al.w.gpu_addr, al.s.gpu_addr, al.b.gpu_addr, aux, y_addr},
                              &p, sizeof(p), (al.N + 7u) >> 3, 1, 1, 128);
        } else if (B <= 4u) {
            bind_and_dispatch(pso_aff_mb_lo_r3_, {x_addr, al.w.gpu_addr, al.s.gpu_addr, al.b.gpu_addr, aux, y_addr},
                              &p, sizeof(p), (al.N + 7u) >> 3, 1u, 1, 128);
        } else {
            bind_and_dispatch(pso_aff_mb_hi_r3_, {x_addr, al.w.gpu_addr, al.s.gpu_addr, al.b.gpu_addr, aux, y_addr},
                              &p, sizeof(p), (al.N + 7u) >> 3, (B + 7u) >> 3, 1, 128);
        }
    }

    void encode_bf16_linear(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr,
                            uint32_t B, uint32_t N, uint32_t K, uint32_t out_bf16) {
        if (B >= 96u && (K & 127u) == 0u) {
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)B, (int32_t)N, (int32_t)K, out_bf16 ? 1u : 0u};
            bind_and_dispatch(pso_bf16_seg128_r4_, {x_addr, w_addr, y_addr},
                              &np, sizeof(np), (N + 63u) >> 6, (B + 127u) >> 7, 1, 256);
            return;
        }
        if (B >= 16u) {
            struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)B, (int32_t)N, (int32_t)K, out_bf16 ? 1u : 0u};
            bind_and_dispatch(pso_bf16_nax_, {x_addr, w_addr, y_addr, y_addr},
                              &np, sizeof(np), (N + 63u) >> 6, (B + 63u) >> 6, 1, 128);
            return;
        }
        struct { uint32_t B, N, K, out_bf16; } p{B, N, K, out_bf16};
        if (B == 1u) {
            bind_and_dispatch(pso_bf16_b1_, {x_addr, w_addr, y_addr}, &p, sizeof(p), (N + 7u) >> 3, 1, 1, 64);
        } else {
            bind_and_dispatch(pso_bf16_mb_, {x_addr, w_addr, y_addr}, &p, sizeof(p), (N + 3u) >> 2, (B + 7u) >> 3, 1, 64);
        }
    }

    void encode_bf16_nax_bias(uint64_t x_addr, uint64_t w_addr, uint64_t b_addr, uint64_t y_addr,
                              uint32_t M, uint32_t N, uint32_t K) {
        struct { int32_t M, N, K; uint32_t flags; } np{(int32_t)M, (int32_t)N, (int32_t)K, 3u}; // out_bf16 | has_bias
        bind_and_dispatch(pso_bf16_nax_, {x_addr, w_addr, b_addr, y_addr},
                          &np, sizeof(np), (N + 63u) >> 6, (M + 63u) >> 6, 1, 128);
    }

    void encode_argmax(uint32_t B, uint64_t out_ids_addr) {
        constexpr uint32_t NBLK = 256u;
        struct { uint32_t B, V, V_valid, n_blocks; } ap{B, Glm53Config::VOCAB_SIZE, Glm53Config::VOCAB_VALID, NBLK};
        bind_and_dispatch(pso_argmax1_, {s_logits_.gpu_addr, s_am_val_.gpu_addr, s_am_idx_.gpu_addr},
                          &ap, sizeof(ap), NBLK, B, 1, 256);
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_argmax2_, {s_am_val_.gpu_addr, s_am_idx_.gpu_addr, out_ids_addr},
                          &ap, sizeof(ap), B, 1, 1, 256);
    }

    void encode_argmax_conf_top2(uint32_t B, uint64_t out_ids_addr, uint64_t out_probs_addr, uint64_t out_max_addr) {
        constexpr uint32_t NBLK = 256u;
        struct { uint32_t B, V, V_valid, n_blocks; } ap{B, Glm53Config::VOCAB_SIZE, Glm53Config::VOCAB_VALID, NBLK};
        bind_and_dispatch(pso_amx_top2_1_r3_,
                          {s_logits_.gpu_addr, s_am_val_.gpu_addr, s_am_idx_.gpu_addr,
                           s_am_v2_.gpu_addr, s_am_i2_.gpu_addr, s_am_sum_.gpu_addr},
                          &ap, sizeof(ap), NBLK, B, 1, 256);
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_amx_top2_2_r3_,
                          {s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_v2_.gpu_addr, s_am_i2_.gpu_addr,
                           s_am_sum_.gpu_addr, out_ids_addr, out_probs_addr, out_max_addr},
                          &ap, sizeof(ap), B, 1, 1, 256);
    }

    void encode_argmax_conf(uint32_t B, uint64_t out_ids_addr, uint64_t out_probs_addr, uint64_t out_max_addr) {
        constexpr uint32_t NBLK = 256u;
        struct { uint32_t B, V, V_valid, n_blocks; } ap{B, Glm53Config::VOCAB_SIZE, Glm53Config::VOCAB_VALID, NBLK};
        bind_and_dispatch(pso_argmax_c1_, {s_logits_.gpu_addr, s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_sum_.gpu_addr},
                          &ap, sizeof(ap), NBLK, B, 1, 256);
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_argmax_c2_, {s_am_val_.gpu_addr, s_am_idx_.gpu_addr, s_am_sum_.gpu_addr,
                                           out_ids_addr, out_probs_addr, out_max_addr},
                          &ap, sizeof(ap), B, 1, 1, 256);
    }

    void encode_cand_filter(uint32_t B, uint64_t max_lg_addr, float max_temp) {
        struct { uint32_t B, V, V_valid, max_cand; float margin; } cp{
            B, Glm53Config::VOCAB_SIZE, Glm53Config::VOCAB_VALID, MAX_CAND, 16.0f * std::max(max_temp, 0.25f)
        };
        bind_and_dispatch(pso_cand_filt_, {s_logits_.gpu_addr, max_lg_addr, s_cand_cnt_.gpu_addr,
                                           s_cand_ids_.gpu_addr, s_cand_vals_.gpu_addr},
                          &cp, sizeof(cp), 128u, B, 1, 256);
    }

    void build_dist_for_row(uint32_t row, const SampleParams& sp, SparseDist& out, bool has_cands) {
        if (!has_cands) {
            build_filtered_dist(last_logits(row), Glm53Config::VOCAB_VALID, sp, out, sample_scratch_);
            return;
        }
        uint32_t n_cand = ((const uint32_t*)s_cand_cnt_.cpu_ptr)[row];
        float mx = ((const float*)s_out_max_lg_.cpu_ptr)[row];
        const int32_t* c_ids = (const int32_t*)s_cand_ids_.cpu_ptr + (size_t)row * MAX_CAND;
        const float* c_vals  = (const float*)s_cand_vals_.cpu_ptr + (size_t)row * MAX_CAND;
        build_filtered_dist_from_cands(c_ids, c_vals, n_cand, MAX_CAND, last_logits(row), Glm53Config::VOCAB_VALID,
                                       mx, sp, out, sample_scratch_);
    }

    void encode_mhc_collapse(uint64_t x_hc, const MhcWeights& hc, uint64_t norm_w, uint32_t B) {
        uint32_t sk = 4u;
        struct { uint32_t B, H, iters; float eps, rms_eps; uint32_t sk; } p{
            B, Glm53Config::H, Glm53Config::HC_ITERS, Glm53Config::HC_EPS, Glm53Config::RMS_EPS, sk
        };
        if (B >= 32u) {
            struct { uint32_t B, H; } mp{B, Glm53Config::H};
            bind_and_dispatch(pso_mhc_mix_nax_r7_, {x_hc, hc.fn.gpu_addr, s_mhc_mix_.gpu_addr},
                              &mp, sizeof(mp), (B + 15u) >> 4, 4u, 1, 128);
            mm_enc_barrier(ctx_);
        } else {
            // Split-K=4 -> 25 * 4 = 100 TGs at B=1 saturating ALL 80 M5 Ultra cores!
            bind_and_dispatch(pso_mhc_mix_, {x_hc, hc.fn.gpu_addr, s_mhc_mix_.gpu_addr},
                              &p, sizeof(p), 25, 4, B, 128);
            mm_enc_barrier(ctx_);
        }
        bind_and_dispatch(pso_mhc_sink_,
                          {x_hc, s_mhc_mix_.gpu_addr, hc.scale.gpu_addr, hc.base.gpu_addr,
                           norm_w, s_norm_x_.gpu_addr, s_mhc_post_.gpu_addr, s_mhc_comb_.gpu_addr},
                          &p, sizeof(p), B, 1, 1, 256);
        mm_enc_barrier(ctx_);
    }

    void encode_mhc_expand(uint64_t branch, uint64_t x_old, uint64_t x_new, uint32_t B) {
        struct { uint32_t B, H, iters; float eps, rms_eps; uint32_t sk; } p{
            B, Glm53Config::H, Glm53Config::HC_ITERS, Glm53Config::HC_EPS, Glm53Config::RMS_EPS, 1u
        };
        if (B >= 32u) {
            bind_and_dispatch(pso_mhc_expand_r4_, {branch, x_old, s_mhc_post_.gpu_addr, s_mhc_comb_.gpu_addr, x_new},
                              &p, sizeof(p), (Glm53Config::H / 4u + 255u) / 256u, B, 1, 256);
        } else {
            bind_and_dispatch(pso_mhc_expand_, {branch, x_old, s_mhc_post_.gpu_addr, s_mhc_comb_.gpu_addr, x_new},
                              &p, sizeof(p), (Glm53Config::H / 4u + 63u) / 64u, B, 1, 64);
        }
        mm_enc_barrier(ctx_);
    }

    // Fused mHC Expand + Next mHC Collapse for ALL B (R3 scalar for B<32, R7 6 KiB Fused NAX for B>=32!)
    void encode_mhc_expand_collapse(uint64_t branch, uint64_t x_old, uint64_t x_new,
                                    const MhcWeights& next_hc, uint64_t next_norm_w, uint32_t B) {
        struct { uint32_t B, H, iters; float eps, rms_eps; uint32_t sk; } p{
            B, Glm53Config::H, Glm53Config::HC_ITERS, Glm53Config::HC_EPS, Glm53Config::RMS_EPS, 4u
        };
        if (B >= 32u) {
            struct { uint32_t B, H; } mp{B, Glm53Config::H};
            bind_and_dispatch(pso_mhc_exp_mix_nax_r7_,
                              {branch, x_old, s_mhc_post_.gpu_addr, s_mhc_comb_.gpu_addr,
                               x_new, next_hc.fn.gpu_addr, s_mhc_mix_.gpu_addr},
                              &mp, sizeof(mp), (B + 15u) >> 4, 4u, 1, 128);
        } else {
            bind_and_dispatch(pso_mhc_exp_mix_,
                              {branch, x_old, s_mhc_post_.gpu_addr, s_mhc_comb_.gpu_addr,
                               x_new, next_hc.fn.gpu_addr, s_mhc_mix_.gpu_addr},
                              &p, sizeof(p), 25, 4, B, 128);
        }
        mm_enc_barrier(ctx_);
        bind_and_dispatch(pso_mhc_sink_,
                          {x_new, s_mhc_mix_.gpu_addr, next_hc.scale.gpu_addr, next_hc.base.gpu_addr,
                           next_norm_w, s_norm_x_.gpu_addr, s_mhc_post_.gpu_addr, s_mhc_comb_.gpu_addr},
                          &p, sizeof(p), B, 1, 1, 256);
        mm_enc_barrier(ctx_);
    }

    void encode_kda_attn(const KdaAttnWeights& a, const KdaLayerCache& c, uint32_t B, bool capture_verify,
                         uint32_t br1_off = 0u, int layer_idx = -1, const KdaLayerCache* big_c = nullptr,
                         PrefixSnapshot* chk_snap = nullptr, uint32_t chk_local = 0u) {
        const KdaLayerCache& cap = (capture_verify && big_c) ? *big_c : c;
        const uint64_t RAW_STRIDE = (uint64_t)cap.cap_rows * Glm53Config::KDA_DIM * 2ull;
        uint64_t q_raw = capture_verify ? (cap.cap_qkv_raw.gpu_addr)                   : s_kda_q_.gpu_addr;
        uint64_t k_raw = capture_verify ? (cap.cap_qkv_raw.gpu_addr + RAW_STRIDE)      : s_kda_k_.gpu_addr;
        uint64_t v_raw = capture_verify ? (cap.cap_qkv_raw.gpu_addr + 2ull*RAW_STRIDE) : s_kda_v_.gpu_addr;
        uint64_t q_dst = capture_verify ? cap.cap_q.gpu_addr : s_kda_q_.gpu_addr;
        uint64_t k_dst = capture_verify ? cap.cap_k.gpu_addr : s_kda_k_.gpu_addr;
        uint64_t v_dst = capture_verify ? cap.cap_v.gpu_addr : s_kda_v_.gpu_addr;
        uint64_t b_dst = capture_verify ? cap.cap_b.gpu_addr : s_kda_b_.gpu_addr;

        encode_affine_linear(s_norm_x_.gpu_addr, a.q_proj,   q_raw,             B);
        encode_affine_linear(s_norm_x_.gpu_addr, a.k_proj,   k_raw,             B);
        encode_affine_linear(s_norm_x_.gpu_addr, a.v_proj,   v_raw,             B);
        encode_affine_linear(s_norm_x_.gpu_addr, a.f_a_proj, s_kda_fa_.gpu_addr, B);
        encode_affine_linear(s_norm_x_.gpu_addr, a.g_a_proj, s_kda_ga_.gpu_addr, B);
        encode_affine_linear(s_norm_x_.gpu_addr, a.b_proj,   b_dst,             B);
        mm_enc_barrier(ctx_);

        uint64_t a_dst = capture_verify ? cap.cap_a.gpu_addr : s_kda_a_.gpu_addr;
        int src_i = c.cur;
        int dst_i = capture_verify ? (1 - c.cur) : c.cur;
        bool use_pf_kda = (!capture_verify && B >= 64u);
        uint64_t q_d = use_pf_kda ? s_kda_q_out_.gpu_addr : q_dst;
        uint64_t k_d = use_pf_kda ? s_kda_k_out_.gpu_addr : k_dst;
        uint64_t v_d = use_pf_kda ? s_kda_v_out_.gpu_addr : v_dst;
        {
            struct { uint32_t B, D, head_dim; float eps, q_scale; } cp{
                B, Glm53Config::KDA_DIM, Glm53Config::KDA_HD, 1e-6f, 1.0f / std::sqrt(128.0f)
            };
            if (use_pf_kda) {
                int kidx = (chk_snap && chk_local > 0u && layer_idx >= 0) ? prefix_cache_.kda_idx_for_layer(layer_idx) : -1;
                uint32_t chk_r = (kidx >= 0) ? chk_local : 0u;
                uint64_t conv_chk_addr = (kidx >= 0) ? chk_snap->kda_conv[kidx].gpu_addr : c.conv[dst_i].gpu_addr;
                struct { uint32_t B, D, head_dim; float eps, q_scale; uint32_t chk_r; } cpf{
                    B, Glm53Config::KDA_DIM, Glm53Config::KDA_HD, 1e-6f, 1.0f / std::sqrt(128.0f), chk_r
                };
                bind_and_dispatch(pso_kda_conv_pf_r4_,
                                  {q_raw, k_raw, v_raw, q_d, k_d, v_d,
                                   a.q_conv1d.gpu_addr, a.k_conv1d.gpu_addr, a.v_conv1d.gpu_addr,
                                   c.conv[src_i].gpu_addr, c.conv[dst_i].gpu_addr, conv_chk_addr},
                                  &cpf, sizeof(cpf), Glm53Config::KDA_HEADS, (B + 31u) >> 5, 3, Glm53Config::KDA_HD);
            } else if (br1_off > 0u) {
                struct { uint32_t B, D, head_dim; float eps, q_scale; uint32_t br1_off; } tcp{
                    B, Glm53Config::KDA_DIM, Glm53Config::KDA_HD, 1e-6f, 1.0f / std::sqrt(128.0f), br1_off
                };
                bind_and_dispatch(pso_kda_conv_tree_r3_,
                                  {q_raw, k_raw, v_raw, q_d, k_d, v_d,
                                   a.q_conv1d.gpu_addr, a.k_conv1d.gpu_addr, a.v_conv1d.gpu_addr,
                                   c.conv[src_i].gpu_addr, c.conv[dst_i].gpu_addr},
                                  &tcp, sizeof(tcp), Glm53Config::KDA_HEADS, 3, 1, Glm53Config::KDA_HD);
            } else {
                bind_and_dispatch(pso_kda_conv_,
                                  {q_raw, k_raw, v_raw, q_d, k_d, v_d,
                                   a.q_conv1d.gpu_addr, a.k_conv1d.gpu_addr, a.v_conv1d.gpu_addr,
                                   c.conv[src_i].gpu_addr, c.conv[dst_i].gpu_addr},
                                  &cp, sizeof(cp), Glm53Config::KDA_HEADS, 3, 1, Glm53Config::KDA_HD);
            }
        }
        encode_affine_linear(s_kda_fa_.gpu_addr, a.f_b_proj, a_dst,             B);
        encode_affine_linear(s_kda_ga_.gpu_addr, a.g_b_proj, s_kda_g_.gpu_addr, B);
        mm_enc_barrier(ctx_);

        {
            struct { uint32_t B, H, D; float lower_bound; } dp{
                B, Glm53Config::KDA_HEADS, Glm53Config::KDA_HD, Glm53Config::KDA_LOWER_BND
            };
            if (use_pf_kda) {
                struct { uint32_t B, D, head_dim; float eps, q_scale; } cp{
                    B, Glm53Config::KDA_DIM, Glm53Config::KDA_HD, 1e-6f, 1.0f / std::sqrt(128.0f)
                };
                bind_and_dispatch(pso_kda_conv_ws_,
                                  {q_raw, k_raw, v_raw, c.conv[dst_i].gpu_addr},
                                  &cp, sizeof(cp), Glm53Config::KDA_HEADS, 3, 1, Glm53Config::KDA_HD);
                if (use_kda_chunk_) {
                    // Move 37 Exact Chunkwise WY-Parallel NAX KDA Prefill (C=32, 0 extra RSS!)
                    mm_enc_barrier(ctx_);
                    uint32_t n_chunks = (B + 31u) >> 5;
                    auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };
                    uint64_t qdec_addr = s_kda_g_f32_.gpu_addr;
                    uint64_t gend_addr = qdec_addr + al256((size_t)B * 8192ull * 2ull);
                    uint64_t mqk_addr  = gend_addr + al256((size_t)n_chunks * 64ull * 128ull * sizeof(float));
                    int kidx = (chk_snap && chk_local >= 32u && layer_idx >= 0) ? prefix_cache_.kda_idx_for_layer(layer_idx) : -1;
                    uint32_t chk_chunk = (kidx >= 0) ? (chk_local >> 5) : 0u;
                    uint32_t chk_rem   = (kidx >= 0) ? (chk_local & 31u) : 0u;
                    uint64_t st_chk_addr = (kidx >= 0) ? chk_snap->kda_state[kidx].gpu_addr : c.state[dst_i].gpu_addr;
                    struct { uint32_t B, H, D, n_chunks; float lower_bound; uint32_t chk_chunk; } kp{
                        B, Glm53Config::KDA_HEADS, Glm53Config::KDA_HD, n_chunks, Glm53Config::KDA_LOWER_BND, chk_chunk
                    };
                    bind_and_dispatch(pso_kda_chunk_prep_r4_,
                                      {q_d, k_d, v_d, a_dst, b_dst, a.A_log.gpu_addr, a.dt_bias.gpu_addr,
                                       s_kda_q_.gpu_addr, s_kda_k_.gpu_addr, s_kda_v_.gpu_addr,
                                       qdec_addr, gend_addr, mqk_addr},
                                      &kp, sizeof(kp), n_chunks, Glm53Config::KDA_HEADS, 1, 128);
                    mm_enc_barrier(ctx_);
                    bind_and_dispatch(pso_kda_chunk_scan_r4_,
                                      {s_kda_q_.gpu_addr, s_kda_k_.gpu_addr, s_kda_v_.gpu_addr,
                                       qdec_addr, gend_addr, mqk_addr,
                                       c.state[src_i].gpu_addr, c.state[dst_i].gpu_addr, s_kda_y_.gpu_addr, st_chk_addr},
                                      &kp, sizeof(kp), Glm53Config::KDA_HD / 32u, Glm53Config::KDA_HEADS, 1, 128);
                    if (chk_rem > 0u) {
                        mm_enc_barrier(ctx_);
                        uint64_t base_t = (uint64_t)(chk_chunk << 5);
                        uint64_t off_d  = base_t * Glm53Config::KDA_DIM * 2ull;
                        uint64_t off_b  = base_t * Glm53Config::KDA_HEADS * 2ull;
                        struct { uint32_t B, H, D; float lower_bound; } rdp{
                            chk_rem, Glm53Config::KDA_HEADS, Glm53Config::KDA_HD, Glm53Config::KDA_LOWER_BND
                        };
                        bind_and_dispatch(pso_kda_delta_r4_,
                                          {q_d + off_d, k_d + off_d, v_d + off_d,
                                           a_dst + off_d, b_dst + off_b, a.A_log.gpu_addr, a.dt_bias.gpu_addr,
                                           st_chk_addr, st_chk_addr, s_kda_g_f32_.gpu_addr},
                                          &rdp, sizeof(rdp), Glm53Config::KDA_HD / 32u, Glm53Config::KDA_HEADS, 1, 256);
                    }
                } else {
                    bind_and_dispatch(pso_kda_delta_r4_,
                                      {q_d, k_d, v_d, a_dst, b_dst, a.A_log.gpu_addr, a.dt_bias.gpu_addr,
                                       c.state[src_i].gpu_addr, c.state[dst_i].gpu_addr, s_kda_y_.gpu_addr},
                                      &dp, sizeof(dp), Glm53Config::KDA_HD / 32u, Glm53Config::KDA_HEADS, 1, 256);
                }
            } else if (br1_off > 0u) {
                struct { uint32_t B, H, D; float lower_bound; uint32_t br1_off; } tdp{
                    B, Glm53Config::KDA_HEADS, Glm53Config::KDA_HD, Glm53Config::KDA_LOWER_BND, br1_off
                };
                bind_and_dispatch(pso_kda_delta_tree_r3_,
                                  {q_d, k_d, v_d, a_dst, b_dst, a.A_log.gpu_addr, a.dt_bias.gpu_addr,
                                   c.state[src_i].gpu_addr, c.state[dst_i].gpu_addr, s_kda_y_.gpu_addr},
                                  &tdp, sizeof(tdp), Glm53Config::KDA_HD / 4u, Glm53Config::KDA_HEADS, 1, 128);
            } else if (B >= 16u) {
                bind_and_dispatch(pso_kda_delta_r4_,
                                  {q_d, k_d, v_d, a_dst, b_dst, a.A_log.gpu_addr, a.dt_bias.gpu_addr,
                                   c.state[src_i].gpu_addr, c.state[dst_i].gpu_addr, s_kda_y_.gpu_addr},
                                  &dp, sizeof(dp), Glm53Config::KDA_HD / 32u, Glm53Config::KDA_HEADS, 1, 256);
            } else {
                bind_and_dispatch(pso_kda_delta_,
                                  {q_d, k_d, v_d, a_dst, b_dst, a.A_log.gpu_addr, a.dt_bias.gpu_addr,
                                   c.state[src_i].gpu_addr, c.state[dst_i].gpu_addr, s_kda_y_.gpu_addr},
                                  &dp, sizeof(dp), Glm53Config::KDA_HD / 4u, Glm53Config::KDA_HEADS, 1, 128);
            }
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; float eps; } rp{B, Glm53Config::KDA_HD, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_kda_onorm_r4_, {s_kda_y_.gpu_addr, s_kda_g_.gpu_addr, a.o_norm.gpu_addr},
                              &rp, sizeof(rp), Glm53Config::KDA_HEADS / 4u, (B + 3u) >> 2, 1, 128);
            mm_enc_barrier(ctx_);
        }
        encode_affine_linear(s_kda_y_.gpu_addr, a.o_proj, s_branch_out_.gpu_addr, B, 0u, 0ull, true);
        mm_enc_barrier(ctx_);
    }

    // Ragged multi-slot KDA: ALL 6 weight projections batched across B_tot = sum(k_arr[i]),
    // per-slot conv + delta launched in parallel!
    void encode_kda_attn_batch_ragged(const KdaAttnWeights& a, int l, const uint32_t* slots,
                                      uint32_t n_slots, const uint32_t* k_arr, const uint32_t* tok_offs,
                                      uint32_t B_tot, bool capture_verify) {
        encode_affine_linear(s_norm_x_.gpu_addr, a.q_proj,   s_kda_q_.gpu_addr,  B_tot);
        encode_affine_linear(s_norm_x_.gpu_addr, a.k_proj,   s_kda_k_.gpu_addr,  B_tot);
        encode_affine_linear(s_norm_x_.gpu_addr, a.v_proj,   s_kda_v_.gpu_addr,  B_tot);
        encode_affine_linear(s_norm_x_.gpu_addr, a.f_a_proj, s_kda_fa_.gpu_addr, B_tot);
        encode_affine_linear(s_norm_x_.gpu_addr, a.g_a_proj, s_kda_ga_.gpu_addr, B_tot);
        encode_affine_linear(s_norm_x_.gpu_addr, a.b_proj,   s_kda_b_.gpu_addr,  B_tot);
        mm_enc_barrier(ctx_);

        // Overlap f_b_proj & g_b_proj with Zero-Blit Single-Dispatch 3D Ragged KDA Conv+Capture!
        encode_affine_linear(s_kda_fa_.gpu_addr, a.f_b_proj, s_kda_a_.gpu_addr, B_tot);
        encode_affine_linear(s_kda_ga_.gpu_addr, a.g_b_proj, s_kda_g_.gpu_addr, B_tot);
        int kidx_r6 = use_r6_fused_batch_ ? prefix_cache_.kda_idx_for_layer(l) : -1;
        if (kidx_r6 >= 0) {
            size_t base_idx = (size_t)kidx_r6 * MAX_SLOTS;
            KdaSlotDescR6* ds = (KdaSlotDescR6*)s_kda_bat_desc_.cpu_ptr + base_idx;
            for (uint32_t i = 0; i < n_slots; ++i) {
                const auto& c = kv_[slots[i]].kda[l];
                int src_i = c.cur, dst_i = capture_verify ? (1 - c.cur) : c.cur;
                ds[i] = {
                    c.conv[src_i].gpu_addr, c.conv[dst_i].gpu_addr,
                    c.state[src_i].gpu_addr, c.state[dst_i].gpu_addr,
                    c.cap_qkv_raw.gpu_addr, c.cap_q.gpu_addr, c.cap_k.gpu_addr, c.cap_v.gpu_addr,
                    c.cap_a.gpu_addr, c.cap_b.gpu_addr,
                    tok_offs[i], k_arr[i], c.cap_rows, 0u
                };
            }
            uint64_t desc_addr = s_kda_bat_desc_.gpu_addr + (uint64_t)base_idx * sizeof(KdaSlotDescR6);
            struct { uint32_t n_slots, D, head_dim, capture_verify; float eps, q_scale; } cp{
                n_slots, Glm53Config::KDA_DIM, Glm53Config::KDA_HD, capture_verify ? 1u : 0u,
                1e-6f, 1.0f / std::sqrt(128.0f)
            };
            bind_and_dispatch(pso_kda_conv_bat_r6_,
                              {s_kda_q_.gpu_addr, s_kda_k_.gpu_addr, s_kda_v_.gpu_addr,
                               a.q_conv1d.gpu_addr, a.k_conv1d.gpu_addr, a.v_conv1d.gpu_addr,
                               desc_addr},
                              &cp, sizeof(cp), Glm53Config::KDA_HEADS, 3, n_slots, Glm53Config::KDA_HD);
            mm_enc_barrier(ctx_);

            struct { uint32_t n_slots, H, D, capture_verify; float lower_bound; } dp{
                n_slots, Glm53Config::KDA_HEADS, Glm53Config::KDA_HD, capture_verify ? 1u : 0u,
                Glm53Config::KDA_LOWER_BND
            };
            bind_and_dispatch(pso_kda_delta_bat_r6_,
                              {s_kda_q_.gpu_addr, s_kda_k_.gpu_addr, s_kda_v_.gpu_addr,
                               s_kda_a_.gpu_addr, s_kda_b_.gpu_addr,
                               a.A_log.gpu_addr, a.dt_bias.gpu_addr, s_kda_y_.gpu_addr, desc_addr},
                              &dp, sizeof(dp), Glm53Config::KDA_HD / 4u, Glm53Config::KDA_HEADS, n_slots, 128);
            mm_enc_barrier(ctx_);
        } else {
            if (capture_verify) {
                for (uint32_t i = 0; i < n_slots; ++i) {
                    const auto& c = kv_[slots[i]].kda[l];
                    const uint64_t RAW_STRIDE = (uint64_t)c.cap_rows * Glm53Config::KDA_DIM * 2ull;
                    size_t nb_qkv = (size_t)k_arr[i] * Glm53Config::KDA_DIM * 2ull;
                    size_t nb_b   = (size_t)k_arr[i] * Glm53Config::KDA_HEADS * 2ull;
                    size_t src_off = (size_t)tok_offs[i] * Glm53Config::KDA_DIM * 2ull;
                    size_t src_b   = (size_t)tok_offs[i] * Glm53Config::KDA_HEADS * 2ull;
                    mm_enc_copy_buf(ctx_, s_kda_q_.buf, s_kda_q_.offset + src_off, c.cap_qkv_raw.buf, c.cap_qkv_raw.offset, nb_qkv);
                    mm_enc_copy_buf(ctx_, s_kda_k_.buf, s_kda_k_.offset + src_off, c.cap_qkv_raw.buf, c.cap_qkv_raw.offset + RAW_STRIDE, nb_qkv);
                    mm_enc_copy_buf(ctx_, s_kda_v_.buf, s_kda_v_.offset + src_off, c.cap_qkv_raw.buf, c.cap_qkv_raw.offset + 2ull*RAW_STRIDE, nb_qkv);
                    mm_enc_copy_buf(ctx_, s_kda_b_.buf, s_kda_b_.offset + src_b,   c.cap_b.buf, c.cap_b.offset, nb_b);
                }
                mm_enc_barrier(ctx_);
            }
            for (uint32_t i = 0; i < n_slots; ++i) {
                const auto& c = kv_[slots[i]].kda[l];
                const uint64_t RAW_STRIDE = (uint64_t)c.cap_rows * Glm53Config::KDA_DIM * 2ull;
                int src_i = c.cur, dst_i = capture_verify ? (1 - c.cur) : c.cur;
                uint64_t off_d = (uint64_t)tok_offs[i] * Glm53Config::KDA_DIM * 2ull;
                uint64_t q_i = capture_verify ? c.cap_qkv_raw.gpu_addr : (s_kda_q_.gpu_addr + off_d);
                uint64_t k_i = capture_verify ? (c.cap_qkv_raw.gpu_addr + RAW_STRIDE) : (s_kda_k_.gpu_addr + off_d);
                uint64_t v_i = capture_verify ? (c.cap_qkv_raw.gpu_addr + 2ull*RAW_STRIDE) : (s_kda_v_.gpu_addr + off_d);
                uint64_t q_o = capture_verify ? c.cap_q.gpu_addr : (s_kda_q_.gpu_addr + off_d);
                uint64_t k_o = capture_verify ? c.cap_k.gpu_addr : (s_kda_k_.gpu_addr + off_d);
                uint64_t v_o = capture_verify ? c.cap_v.gpu_addr : (s_kda_v_.gpu_addr + off_d);
                struct { uint32_t B, D, head_dim; float eps, q_scale; } cp{
                    k_arr[i], Glm53Config::KDA_DIM, Glm53Config::KDA_HD, 1e-6f, 1.0f / std::sqrt(128.0f)
                };
                bind_and_dispatch(pso_kda_conv_,
                                  {q_i, k_i, v_i, q_o, k_o, v_o,
                                   a.q_conv1d.gpu_addr, a.k_conv1d.gpu_addr, a.v_conv1d.gpu_addr,
                                   c.conv[src_i].gpu_addr, c.conv[dst_i].gpu_addr},
                                  &cp, sizeof(cp), Glm53Config::KDA_HEADS, 3, 1, Glm53Config::KDA_HD);
            }
            if (capture_verify) {
                for (uint32_t i = 0; i < n_slots; ++i) {
                    const auto& c = kv_[slots[i]].kda[l];
                    size_t nb_a  = (size_t)k_arr[i] * Glm53Config::KDA_DIM * 2ull;
                    size_t src_a = (size_t)tok_offs[i] * Glm53Config::KDA_DIM * 2ull;
                    mm_enc_copy_buf(ctx_, s_kda_a_.buf, s_kda_a_.offset + src_a, c.cap_a.buf, c.cap_a.offset, nb_a);
                }
            }
            mm_enc_barrier(ctx_);
            for (uint32_t i = 0; i < n_slots; ++i) {
                const auto& c = kv_[slots[i]].kda[l];
                int src_i = c.cur, dst_i = capture_verify ? (1 - c.cur) : c.cur;
                uint64_t off_d = (uint64_t)tok_offs[i] * Glm53Config::KDA_DIM * 2ull;
                uint64_t off_b = (uint64_t)tok_offs[i] * Glm53Config::KDA_HEADS * 2ull;
                struct { uint32_t B, H, D; float lower_bound; } dp{
                    k_arr[i], Glm53Config::KDA_HEADS, Glm53Config::KDA_HD, Glm53Config::KDA_LOWER_BND
                };
                bind_and_dispatch(pso_kda_delta_,
                                  {capture_verify ? c.cap_q.gpu_addr : (s_kda_q_.gpu_addr + off_d),
                                   capture_verify ? c.cap_k.gpu_addr : (s_kda_k_.gpu_addr + off_d),
                                   capture_verify ? c.cap_v.gpu_addr : (s_kda_v_.gpu_addr + off_d),
                                   capture_verify ? c.cap_a.gpu_addr : (s_kda_a_.gpu_addr + off_d),
                                   capture_verify ? c.cap_b.gpu_addr : (s_kda_b_.gpu_addr + off_b),
                                   a.A_log.gpu_addr, a.dt_bias.gpu_addr,
                                   c.state[src_i].gpu_addr, c.state[dst_i].gpu_addr,
                                   s_kda_y_.gpu_addr + off_d},
                                  &dp, sizeof(dp), Glm53Config::KDA_HD / 4u, Glm53Config::KDA_HEADS, 1, 128);
            }
            mm_enc_barrier(ctx_);
        }

        {
            struct { uint32_t B, D; float eps; } rp{B_tot, Glm53Config::KDA_HD, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_kda_onorm_r4_, {s_kda_y_.gpu_addr, s_kda_g_.gpu_addr, a.o_norm.gpu_addr},
                              &rp, sizeof(rp), Glm53Config::KDA_HEADS / 4u, (B_tot + 3u) >> 2, 1, 128);
            mm_enc_barrier(ctx_);
        }
        encode_affine_linear(s_kda_y_.gpu_addr, a.o_proj, s_branch_out_.gpu_addr, B_tot, 0u, 0ull, true);
        mm_enc_barrier(ctx_);
    }

    // Parallel 34-layer exact KDA rollback replay across all participating slots in ONLY 2 dispatches total!
    void encode_slots_kda_rollback_replay(const uint32_t* slots, uint32_t n_slots) {
        uint32_t n_rb = 0u, max_km = 0u;
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t km = kv_[slots[i]].pending_kda_replay;
            if (km > 0u) { n_rb++; max_km = std::max(max_km, km); }
        }
        if (n_rb == 0u) return;

        if (use_r6_fused_batch_ && n_rb >= 2u) {
            KdaRollbackDescR6* ds = (KdaRollbackDescR6*)s_kda_rb_desc_.cpu_ptr;
            uint32_t n_items = 0u;
            for (uint32_t i = 0; i < n_slots; ++i) {
                uint32_t s = slots[i];
                uint32_t km = kv_[s].pending_kda_replay;
                if (km == 0u) continue;
                bool big = kv_[s].use_big_cap && (c1_big_cap_arena_ != nullptr);
                for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
                    if (Glm53Config::is_mla_layer(l)) continue;
                    const auto& a = w_.layers[l].kda;
                    const auto& c = kv_[s].kda[l];
                    const auto& cap = big ? c1_big_cap_[l] : c;
                    int src_i = c.cur, dst_i = 1 - c.cur;
                    ds[n_items++] = {
                        a.q_conv1d.gpu_addr, a.k_conv1d.gpu_addr, a.v_conv1d.gpu_addr,
                        a.A_log.gpu_addr, a.dt_bias.gpu_addr,
                        c.conv[src_i].gpu_addr, c.conv[dst_i].gpu_addr,
                        c.state[src_i].gpu_addr, c.state[dst_i].gpu_addr,
                        cap.cap_qkv_raw.gpu_addr, cap.cap_q.gpu_addr, cap.cap_k.gpu_addr, cap.cap_v.gpu_addr,
                        cap.cap_a.gpu_addr, cap.cap_b.gpu_addr,
                        km, cap.cap_rows
                    };
                }
            }
            struct { uint32_t n_items, H, D, head_dim; float eps, q_scale, lower_bound; } rp{
                n_items, Glm53Config::KDA_HEADS, Glm53Config::KDA_DIM, Glm53Config::KDA_HD,
                1e-6f, 1.0f / std::sqrt(128.0f), Glm53Config::KDA_LOWER_BND
            };
            bind_and_dispatch(pso_kda_rb_conv_r6_, {s_kda_rb_desc_.gpu_addr}, &rp, sizeof(rp),
                              Glm53Config::KDA_HEADS, 3, n_items, Glm53Config::KDA_HD);
            mm_enc_barrier(ctx_);
            bind_and_dispatch(pso_kda_rb_delta_r6_, {s_kda_rb_desc_.gpu_addr}, &rp, sizeof(rp),
                              Glm53Config::KDA_HD / 4u, Glm53Config::KDA_HEADS, n_items, 128);
            mm_enc_barrier(ctx_);
            return;
        }

        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            uint32_t km = kv_[s].pending_kda_replay;
            if (km == 0u) continue;
            bool big = kv_[s].use_big_cap && (c1_big_cap_arena_ != nullptr);
            struct { uint32_t B, D, head_dim; float eps, q_scale; } cp{
                km, Glm53Config::KDA_DIM, Glm53Config::KDA_HD, 1e-6f, 1.0f / std::sqrt(128.0f)
            };
            for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
                if (Glm53Config::is_mla_layer(l)) continue;
                const auto& a = w_.layers[l].kda;
                const auto& c = kv_[s].kda[l];
                const auto& cap = big ? c1_big_cap_[l] : c;
                const uint64_t RAW_STRIDE = (uint64_t)cap.cap_rows * Glm53Config::KDA_DIM * 2ull;
                int src_i = c.cur, dst_i = 1 - c.cur;
                bind_and_dispatch(pso_kda_conv_,
                                  {cap.cap_qkv_raw.gpu_addr, cap.cap_qkv_raw.gpu_addr + RAW_STRIDE,
                                   cap.cap_qkv_raw.gpu_addr + 2ull*RAW_STRIDE,
                                   cap.cap_q.gpu_addr, cap.cap_k.gpu_addr, cap.cap_v.gpu_addr,
                                   a.q_conv1d.gpu_addr, a.k_conv1d.gpu_addr, a.v_conv1d.gpu_addr,
                                   c.conv[src_i].gpu_addr, c.conv[dst_i].gpu_addr},
                                  &cp, sizeof(cp), Glm53Config::KDA_HEADS, 3, 1, Glm53Config::KDA_HD);
            }
        }
        mm_enc_barrier(ctx_);
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            uint32_t km = kv_[s].pending_kda_replay;
            if (km == 0u) continue;
            bool big = kv_[s].use_big_cap && (c1_big_cap_arena_ != nullptr);
            struct { uint32_t B, H, D; float lower_bound; } dp{
                km, Glm53Config::KDA_HEADS, Glm53Config::KDA_HD, Glm53Config::KDA_LOWER_BND
            };
            for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
                if (Glm53Config::is_mla_layer(l)) continue;
                const auto& a = w_.layers[l].kda;
                const auto& c = kv_[s].kda[l];
                const auto& cap = big ? c1_big_cap_[l] : c;
                int src_i = c.cur, dst_i = 1 - c.cur;
                if (km >= 16u) {
                    bind_and_dispatch(pso_kda_delta_r4_,
                                      {cap.cap_q.gpu_addr, cap.cap_k.gpu_addr, cap.cap_v.gpu_addr,
                                       cap.cap_a.gpu_addr, cap.cap_b.gpu_addr, a.A_log.gpu_addr, a.dt_bias.gpu_addr,
                                       c.state[src_i].gpu_addr, c.state[dst_i].gpu_addr, s_kda_y_.gpu_addr},
                                      &dp, sizeof(dp), Glm53Config::KDA_HD / 32u, Glm53Config::KDA_HEADS, 1, 256);
                } else {
                    bind_and_dispatch(pso_kda_delta_,
                                      {cap.cap_q.gpu_addr, cap.cap_k.gpu_addr, cap.cap_v.gpu_addr,
                                       cap.cap_a.gpu_addr, cap.cap_b.gpu_addr, a.A_log.gpu_addr, a.dt_bias.gpu_addr,
                                       c.state[src_i].gpu_addr, c.state[dst_i].gpu_addr, s_kda_y_.gpu_addr},
                                      &dp, sizeof(dp), Glm53Config::KDA_HD / 4u, Glm53Config::KDA_HEADS, 1, 128);
                }
            }
        }
        mm_enc_barrier(ctx_);
    }

    void encode_mla_attn(const MlaAttnWeights& a, const MlaLayerCache& c, uint32_t B, uint32_t start_pos, uint32_t br1_off = 0u) {
        uint32_t end_S = start_pos + B;
        uint32_t total_pools = end_S / Glm53Config::IDX_KPOOL;
        bool use_sparse = (total_pools > Glm53Config::IDX_SELECT_P);

        encode_affine_linear(s_norm_x_.gpu_addr, a.q_a_proj,  s_mla_qa_.gpu_addr,  B);
        encode_affine_linear(s_norm_x_.gpu_addr, a.kv_a_proj, s_mla_kva_.gpu_addr, B);
        encode_affine_linear(s_norm_x_.gpu_addr, a.idx_wk,    s_idx_k_.gpu_addr,   B);
        encode_bf16_linear(s_norm_x_.gpu_addr, a.idx_kpool_gate.gpu_addr, s_idx_g_.gpu_addr, B, 128u, 4096u, 0u);
        if (use_sparse) encode_affine_linear(s_norm_x_.gpu_addr, a.idx_weights_p, s_idx_w_.gpu_addr, B);
        mm_enc_barrier(ctx_);

        {
            struct { uint32_t B, D; float eps; } rp{B, Glm53Config::MLA_Q_LORA, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mla_qa_.gpu_addr, a.q_a_norm.gpu_addr, s_mla_qa_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 256);
            struct { uint32_t B, start_pos, ring_cap; float eps; } kp{B, start_pos, MlaLayerCache::RING_CAP, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_mla_kv_w_, {s_mla_kva_.gpu_addr, a.kv_a_norm.gpu_addr, c.kv.gpu_addr},
                              &kp, sizeof(kp), B, 1, 1, 256);
            struct { uint32_t B, start_pos, ring_cap; float eps; } ip{B, start_pos, MlaLayerCache::RING_CAP, Glm53Config::LN_EPS};
            bind_and_dispatch(pso_mla_idx_kw_,
                              {s_idx_k_.gpu_addr, s_idx_g_.gpu_addr, a.idx_k_norm_w.gpu_addr, a.idx_k_norm_b.gpu_addr,
                               c.ring_k.gpu_addr, c.ring_g.gpu_addr},
                              &ip, sizeof(ip), B, 1, 1, 128);
            mm_enc_barrier(ctx_);
        }

        encode_affine_linear(s_mla_qa_.gpu_addr, a.q_b_proj, s_mla_qb_.gpu_addr, B);
        if (use_sparse) encode_affine_linear(s_mla_qa_.gpu_addr, a.idx_wq_b, s_idx_q_.gpu_addr, B);
        uint32_t old_pools = start_pos / Glm53Config::IDX_KPOOL;
        if (total_pools > old_pools) {
            struct { uint32_t first_pool, num_pools, ring_cap; } pp{old_pools, total_pools - old_pools, MlaLayerCache::RING_CAP};
            bind_and_dispatch(pso_mla_idx_pool_,
                              {c.ring_k.gpu_addr, c.ring_g.gpu_addr, a.idx_kpool_ape.gpu_addr, c.pool_keys.gpu_addr},
                              &pp, sizeof(pp), total_pools - old_pools, 1, 1, 128);
        }
        mm_enc_barrier(ctx_);

        if (B >= 64u && (a.embed_q.bits == 4u || a.embed_q.bits == 8u)) {
            struct { uint32_t B, N, K, bits; } np{B, 512u, 256u, a.embed_q.bits};
            bind_and_dispatch(pso_mla_head_seg128_r4_,
                              {s_mla_qb_.gpu_addr, a.embed_q.w.gpu_addr, a.embed_q.s.gpu_addr, a.embed_q.b.gpu_addr,
                               s_mla_q_abs_.gpu_addr},
                              &np, sizeof(np), 512u >> 6, (B + 127u) >> 7, 64, 256);
        } else if (B >= 16u) {
            struct { uint32_t B, N, K, bits; } np{B, 512u, 256u, a.embed_q.bits};
            bind_and_dispatch(pso_mla_head_nax_,
                              {s_mla_qb_.gpu_addr, a.embed_q.w.gpu_addr, a.embed_q.s.gpu_addr, a.embed_q.b.gpu_addr,
                               s_mla_q_abs_.gpu_addr},
                              &np, sizeof(np), 512u >> 6, (B + 63u) >> 6, 64, 128);
        } else {
            struct { uint32_t B, bits; } ep{B, a.embed_q.bits};
            bind_and_dispatch(pso_mla_q_emb_,
                              {s_mla_qb_.gpu_addr, a.embed_q.w.gpu_addr, a.embed_q.s.gpu_addr, a.embed_q.b.gpu_addr,
                               s_mla_q_abs_.gpu_addr},
                              &ep, sizeof(ep), 512, (B + 11u) / 12u, 1, 128);
        }
        if (use_sparse) {
            size_t max_sub_raw = idx_scores_cap_floats_ / std::max<size_t>(total_pools, 1u);
            uint32_t max_b_sub = (max_sub_raw >= 16u) ? (uint32_t)(max_sub_raw & ~15ull) : (uint32_t)std::max<size_t>(1u, max_sub_raw);
            auto dispatch_idx_score = [&](uint32_t b_off, uint32_t cur_b, uint32_t cur_start, uint32_t cur_pools) {
                if (cur_pools <= Glm53Config::IDX_SELECT_P) return;
                struct { uint32_t B, start_pos, n_pools; float inv_sqrt_hd; } sp{
                    cur_b, cur_start, cur_pools, 1.0f / std::sqrt(32.0f * 128.0f)
                };
                uint64_t q_addr = s_idx_q_.gpu_addr + (uint64_t)b_off * 4096ull * 2ull;
                uint64_t w_addr = s_idx_w_.gpu_addr + (uint64_t)b_off * 32ull * 2ull;
                if (cur_b >= 8u || (cur_b >= 2u && cur_pools > 8192u)) {
                    bind_and_dispatch(pso_mla_idx_score_r4_,
                                      {q_addr, c.pool_keys.gpu_addr, w_addr, s_idx_scores_.gpu_addr},
                                      &sp, sizeof(sp), (cur_pools + 31u) >> 5, (cur_b + 15u) >> 4, 1, 256);
                } else {
                    bind_and_dispatch(pso_mla_idx_score_nax_,
                                      {q_addr, c.pool_keys.gpu_addr, w_addr, s_idx_scores_.gpu_addr},
                                      &sp, sizeof(sp), (cur_pools + 63u) >> 6, cur_b, 1, 128);
                }
            };
            // Overlap first sub-batch score with embed_q above!
            uint32_t b0_len = std::min(B, max_b_sub);
            uint32_t p0_cnt = (start_pos + b0_len) / Glm53Config::IDX_KPOOL;
            dispatch_idx_score(0u, b0_len, start_pos, p0_cnt);
            mm_enc_barrier(ctx_);
            {
                struct { uint32_t B, start_pos, n_pools, select_pools; } tp{b0_len, start_pos, p0_cnt, Glm53Config::IDX_SELECT_P};
                bind_and_dispatch(pso_mla_idx_topk_r8_, {s_idx_scores_.gpu_addr, s_idx_sel_.gpu_addr},
                                  &tp, sizeof(tp), b0_len, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }
            for (uint32_t b_off = b0_len; b_off < B; b_off += max_b_sub) {
                uint32_t cur_b = std::min(max_b_sub, B - b_off);
                uint32_t cur_start = start_pos + b_off;
                uint32_t cur_pools = (cur_start + cur_b) / Glm53Config::IDX_KPOOL;
                if (cur_pools > Glm53Config::IDX_SELECT_P) {
                    dispatch_idx_score(b_off, cur_b, cur_start, cur_pools);
                    mm_enc_barrier(ctx_);
                }
                struct { uint32_t B, start_pos, n_pools, select_pools; } tp{cur_b, cur_start, cur_pools, Glm53Config::IDX_SELECT_P};
                bind_and_dispatch(pso_mla_idx_topk_r8_,
                                  {s_idx_scores_.gpu_addr, s_idx_sel_.gpu_addr + (uint64_t)b_off * Glm53Config::IDX_OUT_W * sizeof(int32_t)},
                                  &tp, sizeof(tp), cur_b, 1, 1, 256);
                mm_enc_barrier(ctx_);
            }
        } else {
            mm_enc_barrier(ctx_);
        }

        {
            uint32_t sparse_len = use_sparse ? Glm53Config::IDX_OUT_W : 0u;
            struct { uint32_t B, start_pos, sparse_len; float scale; } ap{B, start_pos, sparse_len, 1.0f / std::sqrt(256.0f)};
            if (br1_off > 0u && !use_sparse) {
                struct { uint32_t B, start_pos, br1_off, pos0, pos1, mode; float scale; } tp{
                    B, start_pos, br1_off, 0u, 0u, 0u, 1.0f / std::sqrt(256.0f)
                };
                bind_and_dispatch(pso_mla_sdpa_tree_r3_,
                                  {s_mla_q_abs_.gpu_addr, c.kv.gpu_addr, s_mla_o_abs_.gpu_addr},
                                  &tp, sizeof(tp), 64, B, 1, 128);
            } else if (B >= 8u) {
                bind_and_dispatch(pso_mla_sdpa_mpp8_r7_,
                                  {s_mla_q_abs_.gpu_addr, c.kv.gpu_addr, s_idx_sel_.gpu_addr, s_mla_o_abs_.gpu_addr},
                                  &ap, sizeof(ap), 2, B, 1, 256);
            } else {
                bind_and_dispatch(pso_mla_sdpa_nope_r3_,
                                  {s_mla_q_abs_.gpu_addr, c.kv.gpu_addr, s_idx_sel_.gpu_addr, s_mla_o_abs_.gpu_addr},
                                  &ap, sizeof(ap), 64, B, 1, 128);
            }
            mm_enc_barrier(ctx_);
        }
        if (B >= 64u && (a.unembed_out.bits == 4u || a.unembed_out.bits == 8u)) {
            struct { uint32_t B, N, K, bits; } np{B, 256u, 512u, a.unembed_out.bits};
            bind_and_dispatch(pso_mla_head_seg128_r4_,
                              {s_mla_o_abs_.gpu_addr, a.unembed_out.w.gpu_addr, a.unembed_out.s.gpu_addr,
                               a.unembed_out.b.gpu_addr, s_mla_o_.gpu_addr},
                              &np, sizeof(np), 256u >> 6, (B + 127u) >> 7, 64, 256);
            mm_enc_barrier(ctx_);
        } else if (B >= 16u) {
            struct { uint32_t B, N, K, bits; } np{B, 256u, 512u, a.unembed_out.bits};
            bind_and_dispatch(pso_mla_head_nax_,
                              {s_mla_o_abs_.gpu_addr, a.unembed_out.w.gpu_addr, a.unembed_out.s.gpu_addr,
                               a.unembed_out.b.gpu_addr, s_mla_o_.gpu_addr},
                              &np, sizeof(np), 256u >> 6, (B + 63u) >> 6, 64, 128);
            mm_enc_barrier(ctx_);
        } else {
            struct { uint32_t B, bits; } up{B, a.unembed_out.bits};
            bind_and_dispatch(pso_mla_unemb_,
                              {s_mla_o_abs_.gpu_addr, a.unembed_out.w.gpu_addr, a.unembed_out.s.gpu_addr,
                               a.unembed_out.b.gpu_addr, s_mla_o_.gpu_addr},
                              &up, sizeof(up), 256, (B + 11u) / 12u, 1, 128);
            mm_enc_barrier(ctx_);
        }
        encode_affine_linear(s_mla_o_.gpu_addr, a.o_proj, s_branch_out_.gpu_addr, B, 0u, 0ull, true);
        mm_enc_barrier(ctx_);
    }

    // Ragged multi-slot MLA (l >= 0 for backbone MLA, l < 0 for MTP MLA with optional pos_offset!):
    void encode_mla_attn_batch_ragged(const MlaAttnWeights& a, int l, const uint32_t* slots,
                                      uint32_t n_slots, const uint32_t* k_arr, const uint32_t* tok_offs,
                                      uint32_t B_tot, uint32_t pos_offset = 0u) {
        bool any_sparse = false;
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t sp = ((l >= 0) ? kv_[slots[i]].seq_len : kv_[slots[i]].mtp_pos) + pos_offset;
            if ((sp + k_arr[i]) / Glm53Config::IDX_KPOOL > Glm53Config::IDX_SELECT_P) any_sparse = true;
        }

        encode_affine_linear(s_norm_x_.gpu_addr, a.q_a_proj,  s_mla_qa_.gpu_addr,  B_tot);
        encode_affine_linear(s_norm_x_.gpu_addr, a.kv_a_proj, s_mla_kva_.gpu_addr, B_tot);
        encode_affine_linear(s_norm_x_.gpu_addr, a.idx_wk,    s_idx_k_.gpu_addr,   B_tot);
        encode_bf16_linear(s_norm_x_.gpu_addr, a.idx_kpool_gate.gpu_addr, s_idx_g_.gpu_addr, B_tot, 128u, 4096u, 0u);
        if (any_sparse) encode_affine_linear(s_norm_x_.gpu_addr, a.idx_weights_p, s_idx_w_.gpu_addr, B_tot);
        mm_enc_barrier(ctx_);

        uint32_t mla_slot_slice = 0u;
        uint32_t max_k_batch = 1u;
        uint64_t mla_desc_addr = 0ull;
        if (use_r6_fused_batch_) {
            if (l >= 0) {
                uint32_t mi = 0u;
                for (int ll = 0; ll < l; ++ll) if (Glm53Config::is_mla_layer(ll)) mi++;
                mla_slot_slice = mi;
            } else {
                mla_slot_slice = 11u + std::min(pos_offset, 4u);
            }
            MlaSlotDescR6* mds = (MlaSlotDescR6*)s_mla_bat_desc_.cpu_ptr + (size_t)mla_slot_slice * MAX_SLOTS;
            for (uint32_t i = 0; i < n_slots; ++i) {
                uint32_t s = slots[i];
                const auto& c = (l >= 0) ? kv_[s].mla[l] : kv_[s].mtp_mla;
                uint32_t start_pos = ((l >= 0) ? kv_[s].seq_len : kv_[s].mtp_pos) + pos_offset;
                bool sp_on = ((start_pos + k_arr[i]) / Glm53Config::IDX_KPOOL > Glm53Config::IDX_SELECT_P);
                mds[i] = {
                    c.kv.gpu_addr, c.ring_k.gpu_addr, c.ring_g.gpu_addr,
                    tok_offs[i], k_arr[i], start_pos, sp_on ? Glm53Config::IDX_OUT_W : 0u, 0u, 0u
                };
                if (k_arr[i] > max_k_batch) max_k_batch = k_arr[i];
            }
            mla_desc_addr = s_mla_bat_desc_.gpu_addr + (uint64_t)mla_slot_slice * MAX_SLOTS * sizeof(MlaSlotDescR6);
        }
        {
            struct { uint32_t B, D; float eps; } rp{B_tot, Glm53Config::MLA_Q_LORA, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mla_qa_.gpu_addr, a.q_a_norm.gpu_addr, s_mla_qa_.gpu_addr},
                              &rp, sizeof(rp), B_tot, 1, 1, 256);
            if (use_r6_fused_batch_) {
                struct { uint32_t n_slots, ring_cap; float eps; } kwp{n_slots, MlaLayerCache::RING_CAP, Glm53Config::RMS_EPS};
                bind_and_dispatch(pso_mla_kvw_bat_r6_, {s_mla_kva_.gpu_addr, a.kv_a_norm.gpu_addr, mla_desc_addr},
                                  &kwp, sizeof(kwp), max_k_batch, n_slots, 1, 256);
                struct { uint32_t n_slots, ring_cap; float eps; } iwp{n_slots, MlaLayerCache::RING_CAP, Glm53Config::LN_EPS};
                bind_and_dispatch(pso_mla_idxkw_bat_r6_,
                                  {s_idx_k_.gpu_addr, s_idx_g_.gpu_addr, a.idx_k_norm_w.gpu_addr, a.idx_k_norm_b.gpu_addr, mla_desc_addr},
                                  &iwp, sizeof(iwp), max_k_batch, n_slots, 1, 128);
            } else {
                for (uint32_t i = 0; i < n_slots; ++i) {
                    uint32_t s = slots[i];
                    const auto& c = (l >= 0) ? kv_[s].mla[l] : kv_[s].mtp_mla;
                    uint32_t start_pos = ((l >= 0) ? kv_[s].seq_len : kv_[s].mtp_pos) + pos_offset;
                    uint64_t kv_off = (uint64_t)tok_offs[i] * 512ull * 2ull;
                    uint64_t ik_off = (uint64_t)tok_offs[i] * 128ull * 2ull;
                    uint64_t ig_off = (uint64_t)tok_offs[i] * 128ull * sizeof(float);
                    struct { uint32_t B, start_pos, ring_cap; float eps; } kp{k_arr[i], start_pos, MlaLayerCache::RING_CAP, Glm53Config::RMS_EPS};
                    bind_and_dispatch(pso_mla_kv_w_, {s_mla_kva_.gpu_addr + kv_off, a.kv_a_norm.gpu_addr, c.kv.gpu_addr},
                                      &kp, sizeof(kp), k_arr[i], 1, 1, 256);
                    struct { uint32_t B, start_pos, ring_cap; float eps; } ip{k_arr[i], start_pos, MlaLayerCache::RING_CAP, Glm53Config::LN_EPS};
                    bind_and_dispatch(pso_mla_idx_kw_,
                                      {s_idx_k_.gpu_addr + ik_off, s_idx_g_.gpu_addr + ig_off,
                                       a.idx_k_norm_w.gpu_addr, a.idx_k_norm_b.gpu_addr,
                                       c.ring_k.gpu_addr, c.ring_g.gpu_addr},
                                      &ip, sizeof(ip), k_arr[i], 1, 1, 128);
                }
            }
            mm_enc_barrier(ctx_);
        }

        encode_affine_linear(s_mla_qa_.gpu_addr, a.q_b_proj, s_mla_qb_.gpu_addr, B_tot);
        if (any_sparse) encode_affine_linear(s_mla_qa_.gpu_addr, a.idx_wq_b, s_idx_q_.gpu_addr, B_tot);
        for (uint32_t i = 0; i < n_slots; ++i) {
            uint32_t s = slots[i];
            const auto& c = (l >= 0) ? kv_[s].mla[l] : kv_[s].mtp_mla;
            uint32_t start_pos = ((l >= 0) ? kv_[s].seq_len : kv_[s].mtp_pos) + pos_offset;
            uint32_t old_p = start_pos / Glm53Config::IDX_KPOOL;
            uint32_t tot_p = (start_pos + k_arr[i]) / Glm53Config::IDX_KPOOL;
            if (tot_p > old_p) {
                struct { uint32_t first_pool, num_pools, ring_cap; } pp{old_p, tot_p - old_p, MlaLayerCache::RING_CAP};
                bind_and_dispatch(pso_mla_idx_pool_,
                                  {c.ring_k.gpu_addr, c.ring_g.gpu_addr, a.idx_kpool_ape.gpu_addr, c.pool_keys.gpu_addr},
                                  &pp, sizeof(pp), tot_p - old_p, 1, 1, 128);
            }
        }
        mm_enc_barrier(ctx_);

        if (B_tot >= 64u && (a.embed_q.bits == 4u || a.embed_q.bits == 8u)) {
            struct { uint32_t B, N, K, bits; } np{B_tot, 512u, 256u, a.embed_q.bits};
            bind_and_dispatch(pso_mla_head_seg128_r4_,
                              {s_mla_qb_.gpu_addr, a.embed_q.w.gpu_addr, a.embed_q.s.gpu_addr, a.embed_q.b.gpu_addr,
                               s_mla_q_abs_.gpu_addr},
                              &np, sizeof(np), 512u >> 6, (B_tot + 127u) >> 7, 64, 256);
        } else if (B_tot >= 16u) {
            struct { uint32_t B, N, K, bits; } np{B_tot, 512u, 256u, a.embed_q.bits};
            bind_and_dispatch(pso_mla_head_nax_,
                              {s_mla_qb_.gpu_addr, a.embed_q.w.gpu_addr, a.embed_q.s.gpu_addr, a.embed_q.b.gpu_addr,
                               s_mla_q_abs_.gpu_addr},
                              &np, sizeof(np), 512u >> 6, (B_tot + 63u) >> 6, 64, 128);
        } else {
            struct { uint32_t B, bits; } ep{B_tot, a.embed_q.bits};
            bind_and_dispatch(pso_mla_q_emb_,
                              {s_mla_qb_.gpu_addr, a.embed_q.w.gpu_addr, a.embed_q.s.gpu_addr, a.embed_q.b.gpu_addr,
                               s_mla_q_abs_.gpu_addr},
                              &ep, sizeof(ep), 512, (B_tot + 11u) / 12u, 1, 128);
        }
        if (any_sparse) {
            struct SparseSlotJob {
                uint32_t i;
                uint32_t start_pos;
                uint32_t tot_p;
                uint32_t k_len;
                uint32_t tok_off;
                uint64_t sc_byte_off;
            };
            SparseSlotJob jobs[MAX_SLOTS];
            uint32_t n_jobs = 0u;
            for (uint32_t i = 0; i < n_slots; ++i) {
                uint32_t s = slots[i];
                uint32_t start_pos = ((l >= 0) ? kv_[s].seq_len : kv_[s].mtp_pos) + pos_offset;
                uint32_t tot_p = (start_pos + k_arr[i]) / Glm53Config::IDX_KPOOL;
                if (tot_p <= Glm53Config::IDX_SELECT_P) continue;
                jobs[n_jobs++] = {i, start_pos, tot_p, k_arr[i], tok_offs[i], 0ull};
            }
            uint32_t j_cur = 0u;
            bool first_wave = true;
            while (j_cur < n_jobs) {
                size_t used_floats = 0u;
                uint32_t w_start = j_cur;
                while (j_cur < n_jobs) {
                    size_t need = (size_t)jobs[j_cur].k_len * (size_t)jobs[j_cur].tot_p;
                    if (used_floats > 0u && used_floats + need > idx_scores_cap_floats_) break;
                    jobs[j_cur].sc_byte_off = (uint64_t)used_floats * sizeof(float);
                    used_floats += need;
                    j_cur++;
                    if (need > idx_scores_cap_floats_) break; // handle solo oversized job via sub-tiling below
                }
                if (j_cur == w_start + 1u &&
                    (size_t)jobs[w_start].k_len * (size_t)jobs[w_start].tot_p > idx_scores_cap_floats_) {
                    // Sub-tile single huge slot within idx_scores_cap_floats_
                    const auto& jb = jobs[w_start];
                    const auto& c = (l >= 0) ? kv_[slots[jb.i]].mla[l] : kv_[slots[jb.i]].mtp_mla;
                    size_t msr = idx_scores_cap_floats_ / std::max<size_t>(jb.tot_p, 1u);
                    uint32_t mbs = (msr >= 16u) ? (uint32_t)(msr & ~15ull) : (uint32_t)std::max<size_t>(1u, msr);
                    for (uint32_t bo = 0u; bo < jb.k_len; bo += mbs) {
                        uint32_t cb = std::min(mbs, jb.k_len - bo);
                        uint32_t cs = jb.start_pos + bo;
                        uint32_t cp = (cs + cb) / Glm53Config::IDX_KPOOL;
                        if (cp > Glm53Config::IDX_SELECT_P) {
                            struct { uint32_t B, start_pos, n_pools; float inv_sqrt_hd; } sp{
                                cb, cs, cp, 1.0f / std::sqrt(32.0f * 128.0f)
                            };
                            bind_and_dispatch(pso_mla_idx_score_r4_,
                                              {s_idx_q_.gpu_addr + (uint64_t)(jb.tok_off + bo) * 4096ull * 2ull,
                                               c.pool_keys.gpu_addr,
                                               s_idx_w_.gpu_addr + (uint64_t)(jb.tok_off + bo) * 32ull * 2ull,
                                               s_idx_scores_.gpu_addr},
                                              &sp, sizeof(sp), (cp + 31u) >> 5, (cb + 15u) >> 4, 1, 256);
                        }
                        mm_enc_barrier(ctx_);
                        first_wave = false;
                        struct { uint32_t B, start_pos, n_pools, select_pools; } tp{cb, cs, cp, Glm53Config::IDX_SELECT_P};
                        bind_and_dispatch(pso_mla_idx_topk_r8_,
                                          {s_idx_scores_.gpu_addr,
                                           s_idx_sel_.gpu_addr + (uint64_t)(jb.tok_off + bo) * Glm53Config::IDX_OUT_W * sizeof(int32_t)},
                                          &tp, sizeof(tp), cb, 1, 1, 256);
                        mm_enc_barrier(ctx_);
                    }
                    continue;
                }
                for (uint32_t j = w_start; j < j_cur; ++j) {
                    const auto& jb = jobs[j];
                    const auto& c = (l >= 0) ? kv_[slots[jb.i]].mla[l] : kv_[slots[jb.i]].mtp_mla;
                    struct { uint32_t B, start_pos, n_pools; float inv_sqrt_hd; } sp{
                        jb.k_len, jb.start_pos, jb.tot_p, 1.0f / std::sqrt(32.0f * 128.0f)
                    };
                    uint64_t qa = s_idx_q_.gpu_addr + (uint64_t)jb.tok_off * 4096ull * 2ull;
                    uint64_t wa = s_idx_w_.gpu_addr + (uint64_t)jb.tok_off * 32ull * 2ull;
                    uint64_t sa = s_idx_scores_.gpu_addr + jb.sc_byte_off;
                    if (jb.k_len >= 8u || (jb.k_len >= 2u && jb.tot_p > 8192u)) {
                        bind_and_dispatch(pso_mla_idx_score_r4_, {qa, c.pool_keys.gpu_addr, wa, sa},
                                          &sp, sizeof(sp), (jb.tot_p + 31u) >> 5, (jb.k_len + 15u) >> 4, 1, 256);
                    } else {
                        bind_and_dispatch(pso_mla_idx_score_nax_, {qa, c.pool_keys.gpu_addr, wa, sa},
                                          &sp, sizeof(sp), (jb.tot_p + 63u) >> 6, jb.k_len, 1, 128);
                    }
                }
                mm_enc_barrier(ctx_);
                first_wave = false;
                for (uint32_t j = w_start; j < j_cur; ++j) {
                    const auto& jb = jobs[j];
                    struct { uint32_t B, start_pos, n_pools, select_pools; } tp{jb.k_len, jb.start_pos, jb.tot_p, Glm53Config::IDX_SELECT_P};
                    bind_and_dispatch(pso_mla_idx_topk_r8_,
                                      {s_idx_scores_.gpu_addr + jb.sc_byte_off,
                                       s_idx_sel_.gpu_addr + (uint64_t)jb.tok_off * Glm53Config::IDX_OUT_W * sizeof(int32_t)},
                                      &tp, sizeof(tp), jb.k_len, 1, 1, 256);
                }
                mm_enc_barrier(ctx_);
            }
            if (first_wave) mm_enc_barrier(ctx_);
        } else {
            mm_enc_barrier(ctx_);
        }

        if (use_r6_fused_batch_ && max_k_batch < 8u) {
            struct { uint32_t n_slots, idx_out_w; float scale; } ap{
                n_slots, Glm53Config::IDX_OUT_W, 1.0f / std::sqrt(256.0f)
            };
            bind_and_dispatch(pso_mla_sdpa_bat_r6_,
                              {s_mla_q_abs_.gpu_addr, s_idx_sel_.gpu_addr, s_mla_o_abs_.gpu_addr, mla_desc_addr},
                              &ap, sizeof(ap), 64, max_k_batch, n_slots, 128);
        } else {
            for (uint32_t i = 0; i < n_slots; ++i) {
                uint32_t s = slots[i];
                const auto& c = (l >= 0) ? kv_[s].mla[l] : kv_[s].mtp_mla;
                uint32_t start_pos = ((l >= 0) ? kv_[s].seq_len : kv_[s].mtp_pos) + pos_offset;
                bool sp_on = ((start_pos + k_arr[i]) / Glm53Config::IDX_KPOOL > Glm53Config::IDX_SELECT_P);
                uint32_t sparse_len = sp_on ? Glm53Config::IDX_OUT_W : 0u;
                uint64_t qo_off = (uint64_t)tok_offs[i] * 64ull * 512ull * 2ull;
                uint64_t sel_off = (uint64_t)tok_offs[i] * Glm53Config::IDX_OUT_W * sizeof(int32_t);
                struct { uint32_t B, start_pos, sparse_len; float scale; } ap{k_arr[i], start_pos, sparse_len, 1.0f / std::sqrt(256.0f)};
                if (k_arr[i] >= 8u) {
                    bind_and_dispatch(pso_mla_sdpa_mpp8_r7_,
                                      {s_mla_q_abs_.gpu_addr + qo_off, c.kv.gpu_addr,
                                       s_idx_sel_.gpu_addr + sel_off, s_mla_o_abs_.gpu_addr + qo_off},
                                      &ap, sizeof(ap), 2, k_arr[i], 1, 256);
                } else {
                    bind_and_dispatch(pso_mla_sdpa_nope_r3_,
                                      {s_mla_q_abs_.gpu_addr + qo_off, c.kv.gpu_addr,
                                       s_idx_sel_.gpu_addr + sel_off, s_mla_o_abs_.gpu_addr + qo_off},
                                      &ap, sizeof(ap), 64, k_arr[i], 1, 128);
                }
            }
        }
        mm_enc_barrier(ctx_);

        if (B_tot >= 64u && (a.unembed_out.bits == 4u || a.unembed_out.bits == 8u)) {
            struct { uint32_t B, N, K, bits; } np{B_tot, 256u, 512u, a.unembed_out.bits};
            bind_and_dispatch(pso_mla_head_seg128_r4_,
                              {s_mla_o_abs_.gpu_addr, a.unembed_out.w.gpu_addr, a.unembed_out.s.gpu_addr,
                               a.unembed_out.b.gpu_addr, s_mla_o_.gpu_addr},
                              &np, sizeof(np), 256u >> 6, (B_tot + 127u) >> 7, 64, 256);
            mm_enc_barrier(ctx_);
        } else if (B_tot >= 16u) {
            struct { uint32_t B, N, K, bits; } np{B_tot, 256u, 512u, a.unembed_out.bits};
            bind_and_dispatch(pso_mla_head_nax_,
                              {s_mla_o_abs_.gpu_addr, a.unembed_out.w.gpu_addr, a.unembed_out.s.gpu_addr,
                               a.unembed_out.b.gpu_addr, s_mla_o_.gpu_addr},
                              &np, sizeof(np), 256u >> 6, (B_tot + 63u) >> 6, 64, 128);
            mm_enc_barrier(ctx_);
        } else {
            struct { uint32_t B, bits; } up{B_tot, a.unembed_out.bits};
            bind_and_dispatch(pso_mla_unemb_,
                              {s_mla_o_abs_.gpu_addr, a.unembed_out.w.gpu_addr, a.unembed_out.s.gpu_addr,
                               a.unembed_out.b.gpu_addr, s_mla_o_.gpu_addr},
                              &up, sizeof(up), 256, (B_tot + 11u) / 12u, 1, 128);
            mm_enc_barrier(ctx_);
        }
        encode_affine_linear(s_mla_o_.gpu_addr, a.o_proj, s_branch_out_.gpu_addr, B_tot, 0u, 0ull, true);
        mm_enc_barrier(ctx_);
    }

    void encode_mla_attn_batch(const MlaAttnWeights& a, int l, const uint32_t* slots,
                               uint32_t n_slots, uint32_t k_per_slot, uint32_t pos_offset = 0u) {
        uint32_t k_arr[MAX_SLOTS], tok_offs[MAX_SLOTS];
        for (uint32_t i = 0; i < n_slots; ++i) { k_arr[i] = k_per_slot; tok_offs[i] = i * k_per_slot; }
        encode_mla_attn_batch_ragged(a, l, slots, n_slots, k_arr, tok_offs, n_slots * k_per_slot, pos_offset);
    }

    void encode_dense_mlp(const DenseMlpWeights& m, uint32_t B) {
        if (B == 1u) {
            struct { uint32_t B, N, K, bits, flags; } p{1u, m.gate.N, m.gate.K, 8u, 0u};
            bind_and_dispatch(pso_q8_gu_b1_,
                              {s_norm_x_.gpu_addr, m.gate.w.gpu_addr, m.gate.s.gpu_addr, m.gate.b.gpu_addr,
                               m.up.w.gpu_addr, m.up.s.gpu_addr, m.up.b.gpu_addr, s_dense_g_.gpu_addr},
                              &p, sizeof(p), (m.gate.N + 7u) >> 3, 1, 1, 128);
            mm_enc_barrier(ctx_);
        } else {
            encode_affine_linear(s_norm_x_.gpu_addr, m.gate, s_dense_g_.gpu_addr, B);
            encode_affine_linear(s_norm_x_.gpu_addr, m.up,   s_dense_u_.gpu_addr, B);
            mm_enc_barrier(ctx_);
            struct { uint32_t n; } ep{B * m.gate.N};
            bind_and_dispatch(pso_swiglu_pair_, {s_dense_g_.gpu_addr, s_dense_u_.gpu_addr, s_dense_g_.gpu_addr},
                              &ep, sizeof(ep), (ep.n + 1023u) / 1024u, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_affine_linear(s_dense_g_.gpu_addr, m.down, s_branch_out_.gpu_addr, B, 0u, 0ull, true);
        mm_enc_barrier(ctx_);
    }

    void encode_moe(const MoeWeights& m, uint32_t B) {
        encode_bf16_linear(s_norm_x_.gpu_addr, m.gate_w.gpu_addr, s_router_lg_.gpu_addr,
                           B, Glm53Config::NUM_EXPERTS, Glm53Config::H, 0u);
        if (B == 1u) {
            struct { uint32_t B, N, K, bits, flags; } p{1u, m.sh_gate.N, m.sh_gate.K, 8u, 0u};
            bind_and_dispatch(pso_q8_gu_b1_,
                              {s_norm_x_.gpu_addr, m.sh_gate.w.gpu_addr, m.sh_gate.s.gpu_addr, m.sh_gate.b.gpu_addr,
                               m.sh_up.w.gpu_addr, m.sh_up.s.gpu_addr, m.sh_up.b.gpu_addr, s_sh_g_.gpu_addr},
                              &p, sizeof(p), (m.sh_gate.N + 7u) >> 3, 1, 1, 128);
            mm_enc_barrier(ctx_);
        } else if (B >= 8u && B <= sk_max_b_ && (m.sh_gate.bits == 4u || m.sh_gate.bits == 8u)) {
            uint32_t sk_sh = (B <= 16u) ? 4u : 2u;
            uint32_t gz_sh = (B + 15u) >> 4;
            struct { uint32_t M, N, K, bits, SK, flags; } sp{B, m.sh_gate.N, m.sh_gate.K, m.sh_gate.bits, sk_sh, 0u};
            bind_and_dispatch(pso_aff_nax_m16_sk_r3_,
                              {s_norm_x_.gpu_addr, m.sh_gate.w.gpu_addr, m.sh_gate.s.gpu_addr, m.sh_gate.b.gpu_addr, s_sk_tmp_.gpu_addr},
                              &sp, sizeof(sp), (m.sh_gate.N + 31u) >> 5, sk_sh, gz_sh, 128);
            bind_and_dispatch(pso_aff_nax_m16_sk_r3_,
                              {s_norm_x_.gpu_addr, m.sh_up.w.gpu_addr, m.sh_up.s.gpu_addr, m.sh_up.b.gpu_addr, s_sk_tmp2_.gpu_addr},
                              &sp, sizeof(sp), (m.sh_up.N + 31u) >> 5, sk_sh, gz_sh, 128);
            mm_enc_barrier(ctx_);
            bind_and_dispatch(pso_splitk_red_r3_, {s_sk_tmp_.gpu_addr,  s_sh_g_.gpu_addr}, &sp, sizeof(sp), (m.sh_gate.N + 255u) >> 8, B, 1, 256);
            bind_and_dispatch(pso_splitk_red_r3_, {s_sk_tmp2_.gpu_addr, s_sh_u_.gpu_addr}, &sp, sizeof(sp), (m.sh_up.N   + 255u) >> 8, B, 1, 256);
            bool use_split_r5 = (B >= 30u && moe_split_thresh_ < 999);
            if (use_split_r5) {
                struct { uint32_t B, E, top_k, split_thresh, hi_tile_off; float scale; } sbp{
                    B, Glm53Config::NUM_EXPERTS, Glm53Config::TOP_K,
                    (uint32_t)std::max(0, moe_split_thresh_), 2048u, Glm53Config::ROUTED_SCALE
                };
                bind_and_dispatch(pso_rtr_bkt_split_r5_,
                                  {s_router_lg_.gpu_addr, m.corr_bias.gpu_addr, s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                   s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                   s_moe_ind_gu_.gpu_addr, s_moe_ind_dn_.gpu_addr,
                                   s_moe_ind_hi_gu_.gpu_addr, s_moe_ind_hi_dn_.gpu_addr},
                                  &sbp, sizeof(sbp), 1, 1, 1, 256);
            } else {
                struct { uint32_t B, E, top_k, n_tiles_gu, n_tiles_dn, tile_m; float scale; } rbp{
                    B, Glm53Config::NUM_EXPERTS, Glm53Config::TOP_K,
                    Glm53Config::MOE_INTER >> 3, Glm53Config::H >> 3, 16u, Glm53Config::ROUTED_SCALE
                };
                bind_and_dispatch(pso_rtr_bkt_r3_,
                                  {s_router_lg_.gpu_addr, m.corr_bias.gpu_addr, s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                   s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                   s_moe_ind_gu_.gpu_addr, s_moe_ind_dn_.gpu_addr},
                                  &rbp, sizeof(rbp), 1, 1, 1, 256);
            }
            mm_enc_barrier(ctx_);
            struct { uint32_t n; } ep{B * m.sh_gate.N};
            bind_and_dispatch(pso_swiglu_pair_, {s_sh_g_.gpu_addr, s_sh_u_.gpu_addr, s_sh_g_.gpu_addr},
                              &ep, sizeof(ep), (ep.n + 1023u) / 1024u, 1, 1, 256);
            struct { uint32_t top_k, N, K; } gp{Glm53Config::TOP_K, Glm53Config::MOE_INTER, Glm53Config::H};
            struct { uint32_t top_k, N, K, hi_tile_off; } gnp{Glm53Config::TOP_K, Glm53Config::MOE_INTER, Glm53Config::H, 2048u};
            if (!use_split_r5 || moe_split_thresh_ > 0) {
                bind_and_dispatch_indirect(pso_moe_ver_gu_2r_r3_,
                                           {s_norm_x_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_gate_w.gpu_addr, m.exp_gate_s.gpu_addr, m.exp_gate_b.gpu_addr,
                                            m.exp_up_w.gpu_addr,   m.exp_up_s.gpu_addr,   m.exp_up_b.gpu_addr,
                                            s_moe_mid_.gpu_addr},
                                           &gp, sizeof(gp), s_moe_ind_gu_.gpu_addr, 128u);
            }
            if (use_split_r5) {
                bind_and_dispatch_indirect(pso_moe_nax16_db_gu_,
                                           {s_norm_x_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_gate_w.gpu_addr, m.exp_gate_s.gpu_addr, m.exp_gate_b.gpu_addr,
                                            m.exp_up_w.gpu_addr,   m.exp_up_s.gpu_addr,   m.exp_up_b.gpu_addr,
                                            s_moe_mid_.gpu_addr},
                                           &gnp, sizeof(gnp), s_moe_ind_hi_gu_.gpu_addr, 64u);
            }
            mm_enc_barrier(ctx_);
            encode_affine_linear(s_sh_g_.gpu_addr, m.sh_down, s_sh_out_.gpu_addr, B);
            struct { uint32_t top_k, N, K; } dp{Glm53Config::TOP_K, Glm53Config::H, Glm53Config::MOE_INTER};
            struct { uint32_t top_k, N, K, hi_tile_off; } dnp{Glm53Config::TOP_K, Glm53Config::H, Glm53Config::MOE_INTER, 2048u};
            if (!use_split_r5 || moe_split_thresh_ > 0) {
                bind_and_dispatch_indirect(pso_moe_ver_dn_2r_r3_,
                                           {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_down_w.gpu_addr, m.exp_down_s.gpu_addr, m.exp_down_b.gpu_addr,
                                            s_moe_out_.gpu_addr},
                                           &dp, sizeof(dp), s_moe_ind_dn_.gpu_addr, 128u);
            }
            if (use_split_r5) {
                bind_and_dispatch_indirect(pso_moe_nax16_db_dn_,
                                           {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_down_w.gpu_addr, m.exp_down_s.gpu_addr, m.exp_down_b.gpu_addr,
                                            s_moe_out_.gpu_addr},
                                           &dnp, sizeof(dnp), s_moe_ind_hi_dn_.gpu_addr, 64u);
            }
            mm_enc_barrier(ctx_);
            struct { uint32_t B, top_k, N, K; } cp{B, Glm53Config::TOP_K, Glm53Config::H, Glm53Config::MOE_INTER};
            bind_and_dispatch(pso_moe_comb_,
                              {s_moe_out_.gpu_addr, s_exp_w_.gpu_addr, s_sh_out_.gpu_addr, s_branch_out_.gpu_addr},
                              &cp, sizeof(cp), (Glm53Config::H / 4u + 255u) / 256u, B, 1, 256);
            mm_enc_barrier(ctx_);
            return;
        } else {
            encode_affine_linear(s_norm_x_.gpu_addr, m.sh_gate, s_sh_g_.gpu_addr, B);
            encode_affine_linear(s_norm_x_.gpu_addr, m.sh_up,   s_sh_u_.gpu_addr, B);
            mm_enc_barrier(ctx_);
            struct { uint32_t n; } ep{B * m.sh_gate.N};
            bind_and_dispatch(pso_swiglu_pair_, {s_sh_g_.gpu_addr, s_sh_u_.gpu_addr, s_sh_g_.gpu_addr},
                              &ep, sizeof(ep), (ep.n + 1023u) / 1024u, 1, 1, 256);
        }

        if (B >= 2u && B <= 256u) {
            // Fused 1-TG Router Top-8 + Count-Split MoE Bucket Build runs IN PARALLEL with swiglu_pair!
            // R5 2-Way (B=30..143): ver_2r (c<=2) + nax16_db (c>2)
            // R7 3-Way (B=144..256): ver_2r (c<=2) + nax16_db (3<=c<=16) + 8.5 KiB 3-TG nax64 (c>16)!
            bool use_split3_r7 = (B >= 144u && moe_split_thresh_ < 999);
            bool use_split_r5  = (!use_split3_r7 && B >= 30u && moe_split_thresh_ < 999);
            if (use_split3_r7) {
                struct { uint32_t B, E, top_k, split_lo, split_hi, hi_tile_off, mega_tile_off; float scale; } s3p{
                    B, Glm53Config::NUM_EXPERTS, Glm53Config::TOP_K,
                    (uint32_t)std::max(0, moe_split_thresh_), 16u, 1024u, 2048u, Glm53Config::ROUTED_SCALE
                };
                bind_and_dispatch(pso_rtr_bkt_split3_r7_,
                                  {s_router_lg_.gpu_addr, m.corr_bias.gpu_addr, s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                   s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                   s_moe_ind_gu_.gpu_addr, s_moe_ind_dn_.gpu_addr,
                                   s_moe_ind_hi_gu_.gpu_addr, s_moe_ind_hi_dn_.gpu_addr,
                                   s_moe_ind_mega_gu_.gpu_addr, s_moe_ind_mega_dn_.gpu_addr},
                                  &s3p, sizeof(s3p), 1, 1, 1, 256);
            } else if (use_split_r5) {
                struct { uint32_t B, E, top_k, split_thresh, hi_tile_off; float scale; } sbp{
                    B, Glm53Config::NUM_EXPERTS, Glm53Config::TOP_K,
                    (uint32_t)std::max(0, moe_split_thresh_), 2048u, Glm53Config::ROUTED_SCALE
                };
                bind_and_dispatch(pso_rtr_bkt_split_r5_,
                                  {s_router_lg_.gpu_addr, m.corr_bias.gpu_addr, s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                   s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                   s_moe_ind_gu_.gpu_addr, s_moe_ind_dn_.gpu_addr,
                                   s_moe_ind_hi_gu_.gpu_addr, s_moe_ind_hi_dn_.gpu_addr},
                                  &sbp, sizeof(sbp), 1, 1, 1, 256);
            } else {
                struct { uint32_t B, E, top_k, n_tiles_gu, n_tiles_dn, tile_m; float scale; } rbp{
                    B, Glm53Config::NUM_EXPERTS, Glm53Config::TOP_K,
                    Glm53Config::MOE_INTER >> 3, Glm53Config::H >> 3, 16u, Glm53Config::ROUTED_SCALE
                };
                bind_and_dispatch(pso_rtr_bkt_r3_,
                                  {s_router_lg_.gpu_addr, m.corr_bias.gpu_addr, s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr,
                                   s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                   s_moe_ind_gu_.gpu_addr, s_moe_ind_dn_.gpu_addr},
                                  &rbp, sizeof(rbp), 1, 1, 1, 256);
            }
            mm_enc_barrier(ctx_);
            // sh_down + ver_gu_2r_r3 + nax16_db_gu (+ nax64_3tg_gu) run CONCURRENTLY!
            encode_affine_linear(s_sh_g_.gpu_addr, m.sh_down, s_sh_out_.gpu_addr, B);
            uint32_t hi_off = use_split3_r7 ? 1024u : 2048u;
            struct { uint32_t top_k, N, K; } gp{Glm53Config::TOP_K, Glm53Config::MOE_INTER, Glm53Config::H};
            struct { uint32_t top_k, N, K, hi_tile_off; } gnp{Glm53Config::TOP_K, Glm53Config::MOE_INTER, Glm53Config::H, hi_off};
            if ((!use_split_r5 && !use_split3_r7) || moe_split_thresh_ > 0) {
                bind_and_dispatch_indirect(pso_moe_ver_gu_2r_r3_,
                                           {s_norm_x_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_gate_w.gpu_addr, m.exp_gate_s.gpu_addr, m.exp_gate_b.gpu_addr,
                                            m.exp_up_w.gpu_addr,   m.exp_up_s.gpu_addr,   m.exp_up_b.gpu_addr,
                                            s_moe_mid_.gpu_addr},
                                           &gp, sizeof(gp), s_moe_ind_gu_.gpu_addr, 128u);
            }
            if (use_split_r5 || use_split3_r7) {
                bind_and_dispatch_indirect(pso_moe_nax16_db_gu_,
                                           {s_norm_x_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_gate_w.gpu_addr, m.exp_gate_s.gpu_addr, m.exp_gate_b.gpu_addr,
                                            m.exp_up_w.gpu_addr,   m.exp_up_s.gpu_addr,   m.exp_up_b.gpu_addr,
                                            s_moe_mid_.gpu_addr},
                                           &gnp, sizeof(gnp), s_moe_ind_hi_gu_.gpu_addr, 64u);
            }
            if (use_split3_r7) {
                struct { uint32_t top_k, N, K, tile_off, unsorted; } gmp{Glm53Config::TOP_K, Glm53Config::MOE_INTER, Glm53Config::H, 2048u, 1u};
                bind_and_dispatch_indirect(pso_moe_nax64_3tg_gu_r7_,
                                           {s_norm_x_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_gate_w.gpu_addr, m.exp_gate_s.gpu_addr, m.exp_gate_b.gpu_addr,
                                            m.exp_up_w.gpu_addr,   m.exp_up_s.gpu_addr,   m.exp_up_b.gpu_addr,
                                            s_moe_mid_.gpu_addr},
                                           &gmp, sizeof(gmp), s_moe_ind_mega_gu_.gpu_addr, 128u);
            }
            mm_enc_barrier(ctx_);

            struct { uint32_t top_k, N, K; } dp{Glm53Config::TOP_K, Glm53Config::H, Glm53Config::MOE_INTER};
            struct { uint32_t top_k, N, K, hi_tile_off; } dnp{Glm53Config::TOP_K, Glm53Config::H, Glm53Config::MOE_INTER, hi_off};
            if ((!use_split_r5 && !use_split3_r7) || moe_split_thresh_ > 0) {
                bind_and_dispatch_indirect(pso_moe_ver_dn_2r_r3_,
                                           {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_down_w.gpu_addr, m.exp_down_s.gpu_addr, m.exp_down_b.gpu_addr,
                                            s_moe_out_.gpu_addr},
                                           &dp, sizeof(dp), s_moe_ind_dn_.gpu_addr, 128u);
            }
            if (use_split_r5 || use_split3_r7) {
                bind_and_dispatch_indirect(pso_moe_nax16_db_dn_,
                                           {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_down_w.gpu_addr, m.exp_down_s.gpu_addr, m.exp_down_b.gpu_addr,
                                            s_moe_out_.gpu_addr},
                                           &dnp, sizeof(dnp), s_moe_ind_hi_dn_.gpu_addr, 64u);
            }
            if (use_split3_r7) {
                struct { uint32_t top_k, N, K, tile_off, unsorted; } dmp{Glm53Config::TOP_K, Glm53Config::H, Glm53Config::MOE_INTER, 2048u, 1u};
                bind_and_dispatch_indirect(pso_moe_nax64_3tg_dn_r7_,
                                           {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_down_w.gpu_addr, m.exp_down_s.gpu_addr, m.exp_down_b.gpu_addr,
                                            s_moe_out_.gpu_addr},
                                           &dmp, sizeof(dmp), s_moe_ind_mega_dn_.gpu_addr, 128u);
            }
            mm_enc_barrier(ctx_);

            struct { uint32_t B, top_k, N, K; } cp{B, Glm53Config::TOP_K, Glm53Config::H, Glm53Config::MOE_INTER};
            bind_and_dispatch(pso_moe_comb_,
                              {s_moe_out_.gpu_addr, s_exp_w_.gpu_addr, s_sh_out_.gpu_addr, s_branch_out_.gpu_addr},
                              &cp, sizeof(cp), (Glm53Config::H / 4u + 255u) / 256u, B, 1, 256);
            mm_enc_barrier(ctx_);
            return;
        }
        {
            struct { uint32_t B, E, top_k; float scale; } rp{
                B, Glm53Config::NUM_EXPERTS, Glm53Config::TOP_K, Glm53Config::ROUTED_SCALE
            };
            bind_and_dispatch(pso_router_topk_,
                              {s_router_lg_.gpu_addr, m.corr_bias.gpu_addr, s_exp_ids_.gpu_addr, s_exp_w_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 32);
        }
        if (B == 1u) {
            mm_enc_barrier(ctx_);
            encode_affine_linear(s_sh_g_.gpu_addr, m.sh_down, s_sh_out_.gpu_addr, 1u);
        } else {
            mm_enc_barrier(ctx_);
            encode_affine_linear(s_sh_g_.gpu_addr, m.sh_down, s_sh_out_.gpu_addr, B);
        }

        if (B == 1u) {
            struct { uint32_t B, top_k, N, K; } mp{1u, Glm53Config::TOP_K, Glm53Config::MOE_INTER, Glm53Config::H};
            bind_and_dispatch(pso_moe_gu_,
                              {s_norm_x_.gpu_addr, s_exp_ids_.gpu_addr,
                               m.exp_gate_w.gpu_addr, m.exp_gate_s.gpu_addr, m.exp_gate_b.gpu_addr,
                               m.exp_up_w.gpu_addr,   m.exp_up_s.gpu_addr,   m.exp_up_b.gpu_addr,
                               s_moe_mid_.gpu_addr},
                              &mp, sizeof(mp), (Glm53Config::MOE_INTER + 7u) >> 3, Glm53Config::TOP_K, 1, 128);
            mm_enc_barrier(ctx_);

            struct { uint32_t B, top_k, N, K; } dp{1u, Glm53Config::TOP_K, Glm53Config::H, Glm53Config::MOE_INTER};
            bind_and_dispatch(pso_moe_down_,
                              {s_moe_mid_.gpu_addr, s_exp_ids_.gpu_addr,
                               m.exp_down_w.gpu_addr, m.exp_down_s.gpu_addr, m.exp_down_b.gpu_addr,
                               s_moe_out_.gpu_addr},
                              &dp, sizeof(dp), (Glm53Config::H + 7u) >> 3, Glm53Config::TOP_K, 1, 128);
            mm_enc_barrier(ctx_);

            bind_and_dispatch(pso_moe_comb_,
                              {s_moe_out_.gpu_addr, s_exp_w_.gpu_addr, s_sh_out_.gpu_addr, s_branch_out_.gpu_addr},
                              &dp, sizeof(dp), (Glm53Config::H / 4u + 255u) / 256u, 1u, 1, 256);
            mm_enc_barrier(ctx_);
        } else {
            bool use_nax = (B >= 64u);
            bool use_bm64 = use_nax && (B <= moe_bm64_max_);
            struct { uint32_t total_slots, num_experts, n_tiles_gu, n_tiles_dn, tile_m; } bp{
                B * Glm53Config::TOP_K,
                Glm53Config::NUM_EXPERTS,
                use_nax ? (Glm53Config::MOE_INTER >> 5) : (Glm53Config::MOE_INTER >> 3),
                use_nax ? (Glm53Config::H >> 6)         : (Glm53Config::H >> 3),
                use_nax ? (use_bm64 ? 64u : 128u) : 16u
            };
            bind_and_dispatch(pso_moe_bkt_build_,
                              {s_exp_ids_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr,
                               s_moe_tiles_.gpu_addr, s_moe_ind_gu_.gpu_addr, s_moe_ind_dn_.gpu_addr},
                              &bp, sizeof(bp), 1, 1, 1, 256);
            mm_enc_barrier(ctx_);

            if (use_nax) {
                // Direct-Gather BM=64 (tail/low-reg) / BM=128 BK=128 Ws[64*136] 0x4300 MoE Gate+Up+LimitedSwiGLU & Down!
                struct { uint32_t top_k, N, K; } gp{Glm53Config::TOP_K, Glm53Config::MOE_INTER, Glm53Config::H};
                bind_and_dispatch_indirect(use_bm64 ? pso_moe_up_seg64_r4_ : pso_moe_up_seg128_,
                                           {s_norm_x_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_gate_w.gpu_addr, m.exp_gate_s.gpu_addr, m.exp_gate_b.gpu_addr,
                                            m.exp_up_w.gpu_addr,   m.exp_up_s.gpu_addr,   m.exp_up_b.gpu_addr,
                                            s_moe_mid_.gpu_addr},
                                           &gp, sizeof(gp), s_moe_ind_gu_.gpu_addr, 256u);
                mm_enc_barrier(ctx_);

                struct { uint32_t top_k, N, K; } dp{Glm53Config::TOP_K, Glm53Config::H, Glm53Config::MOE_INTER};
                bind_and_dispatch_indirect(use_bm64 ? pso_moe_dn_seg64_r4_ : pso_moe_dn_seg128_,
                                           {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_down_w.gpu_addr, m.exp_down_s.gpu_addr, m.exp_down_b.gpu_addr,
                                            s_moe_out_.gpu_addr},
                                           &dp, sizeof(dp), s_moe_ind_dn_.gpu_addr, 256u);
                mm_enc_barrier(ctx_);
            } else {
                struct { uint32_t top_k, N, K; } gp{Glm53Config::TOP_K, Glm53Config::MOE_INTER, Glm53Config::H};
                bind_and_dispatch_indirect(pso_moe_ver_gu_,
                                           {s_norm_x_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_gate_w.gpu_addr, m.exp_gate_s.gpu_addr, m.exp_gate_b.gpu_addr,
                                            m.exp_up_w.gpu_addr,   m.exp_up_s.gpu_addr,   m.exp_up_b.gpu_addr,
                                            s_moe_mid_.gpu_addr},
                                           &gp, sizeof(gp), s_moe_ind_gu_.gpu_addr, 128u);
                mm_enc_barrier(ctx_);

                struct { uint32_t top_k, N, K; } dp{Glm53Config::TOP_K, Glm53Config::H, Glm53Config::MOE_INTER};
                bind_and_dispatch_indirect(pso_moe_ver_dn_,
                                           {s_moe_mid_.gpu_addr, s_moe_offs_.gpu_addr, s_moe_sorted_.gpu_addr, s_moe_tiles_.gpu_addr,
                                            m.exp_down_w.gpu_addr, m.exp_down_s.gpu_addr, m.exp_down_b.gpu_addr,
                                            s_moe_out_.gpu_addr},
                                           &dp, sizeof(dp), s_moe_ind_dn_.gpu_addr, 128u);
                mm_enc_barrier(ctx_);
            }

            struct { uint32_t B, top_k, N, K; } cp{B, Glm53Config::TOP_K, Glm53Config::H, Glm53Config::MOE_INTER};
            bind_and_dispatch(pso_moe_comb_,
                              {s_moe_out_.gpu_addr, s_exp_w_.gpu_addr, s_sh_out_.gpu_addr, s_branch_out_.gpu_addr},
                              &cp, sizeof(cp), (Glm53Config::H / 4u + 255u) / 256u, B, 1, 256);
            mm_enc_barrier(ctx_);
        }
    }

    // KV+Pool-only MLA write for MTP prompt priming (100% bit-exact, skips unused Q/SDPA/unembed/O -> 15x faster!)
    void encode_mla_kv_only(const MlaAttnWeights& a, const MlaLayerCache& c, uint32_t B, uint32_t start_pos) {
        uint32_t end_S = start_pos + B;
        uint32_t total_pools = end_S / Glm53Config::IDX_KPOOL;
        uint32_t old_pools = start_pos / Glm53Config::IDX_KPOOL;

        encode_affine_linear(s_norm_x_.gpu_addr, a.kv_a_proj, s_mla_kva_.gpu_addr, B);
        encode_affine_linear(s_norm_x_.gpu_addr, a.idx_wk,    s_idx_k_.gpu_addr,   B);
        encode_bf16_linear(s_norm_x_.gpu_addr, a.idx_kpool_gate.gpu_addr, s_idx_g_.gpu_addr, B, 128u, 4096u, 0u);
        mm_enc_barrier(ctx_);

        struct { uint32_t B, start_pos, ring_cap; float eps; } kp{B, start_pos, MlaLayerCache::RING_CAP, Glm53Config::RMS_EPS};
        bind_and_dispatch(pso_mla_kv_w_, {s_mla_kva_.gpu_addr, a.kv_a_norm.gpu_addr, c.kv.gpu_addr},
                          &kp, sizeof(kp), B, 1, 1, 256);
        struct { uint32_t B, start_pos, ring_cap; float eps; } ip{B, start_pos, MlaLayerCache::RING_CAP, Glm53Config::LN_EPS};
        bind_and_dispatch(pso_mla_idx_kw_,
                          {s_idx_k_.gpu_addr, s_idx_g_.gpu_addr, a.idx_k_norm_w.gpu_addr, a.idx_k_norm_b.gpu_addr,
                           c.ring_k.gpu_addr, c.ring_g.gpu_addr},
                          &ip, sizeof(ip), B, 1, 1, 128);
        mm_enc_barrier(ctx_);

        if (total_pools > old_pools) {
            struct { uint32_t first_pool, num_pools, ring_cap; } pp{old_pools, total_pools - old_pools, MlaLayerCache::RING_CAP};
            bind_and_dispatch(pso_mla_idx_pool_,
                              {c.ring_k.gpu_addr, c.ring_g.gpu_addr, a.idx_kpool_ape.gpu_addr, c.pool_keys.gpu_addr},
                              &pp, sizeof(pp), total_pools - old_pools, 1, 1, 128);
            mm_enc_barrier(ctx_);
        }
    }

    void encode_mtp_prime_batch(uint32_t slot, uint64_t h_in_addr, uint64_t tok_ids_addr, uint32_t B, uint32_t start_pos) {
        {
            struct { uint32_t B, H, hc_mult; } ep{B, Glm53Config::H, 1u};
            bind_and_dispatch(pso_embed_,
                              {tok_ids_addr, w_.embed_tokens.w.gpu_addr, w_.embed_tokens.s.gpu_addr,
                               w_.embed_tokens.b.gpu_addr, s_mtp_e_.gpu_addr},
                              &ep, sizeof(ep), (Glm53Config::H / 4u + 255u) / 256u, B, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; float eps; } rp{B, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_mtp_eh_,
                              {s_mtp_e_.gpu_addr, h_in_addr, w_.mtp.enorm.gpu_addr, w_.mtp.hnorm.gpu_addr,
                               s_mtp_eh_.gpu_addr},
                              &rp, sizeof(rp), B, 2, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_bf16_linear(s_mtp_eh_.gpu_addr, w_.mtp.eh_proj.gpu_addr, s_mtp_x_.gpu_addr,
                           B, Glm53Config::H, 2u * Glm53Config::H, 1u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{B, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_x_.gpu_addr, w_.mtp.attn_norm.gpu_addr, s_norm_x_.gpu_addr},
                              &rp, sizeof(rp), B, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_mla_kv_only(w_.mtp.mla, kv_[slot].mtp_mla, B, start_pos);
    }

    void encode_mtp_one_step(uint32_t slot, uint64_t h_in_addr, uint64_t tok_id_addr, uint32_t mtp_pos,
                             const AffineLinear& head_w, uint64_t out_tok_addr,
                             uint64_t out_prob_addr, uint64_t out_max_addr,
                             bool post_norm_chain = true, float cand_temp = 0.0f, bool want_top2 = false) {
        {
            struct { uint32_t B, H, hc_mult; } ep{1u, Glm53Config::H, 1u};
            bind_and_dispatch(pso_embed_,
                              {tok_id_addr, w_.embed_tokens.w.gpu_addr, w_.embed_tokens.s.gpu_addr,
                               w_.embed_tokens.b.gpu_addr, s_mtp_e_.gpu_addr},
                              &ep, sizeof(ep), (Glm53Config::H / 4u + 255u) / 256u, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; float eps; } rp{1u, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_mtp_eh_,
                              {s_mtp_e_.gpu_addr, h_in_addr, w_.mtp.enorm.gpu_addr, w_.mtp.hnorm.gpu_addr,
                               s_mtp_eh_.gpu_addr},
                              &rp, sizeof(rp), 1, 2, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_bf16_linear(s_mtp_eh_.gpu_addr, w_.mtp.eh_proj.gpu_addr, s_mtp_x_.gpu_addr,
                           1u, Glm53Config::H, 2u * Glm53Config::H, 1u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{1u, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_x_.gpu_addr, w_.mtp.attn_norm.gpu_addr, s_norm_x_.gpu_addr},
                              &rp, sizeof(rp), 1, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_mla_attn(w_.mtp.mla, kv_[slot].mtp_mla, 1u, mtp_pos);
        {
            struct { uint32_t n; } ep{Glm53Config::H};
            bind_and_dispatch(pso_vec_add_, {s_mtp_x_.gpu_addr, s_branch_out_.gpu_addr},
                              &ep, sizeof(ep), (ep.n / 4u + 255u) / 256u, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; float eps; } rp{1u, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_x_.gpu_addr, w_.mtp.ffn_norm.gpu_addr, s_norm_x_.gpu_addr},
                              &rp, sizeof(rp), 1, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_moe(w_.mtp.moe, 1u);
        {
            struct { uint32_t n; } ep{Glm53Config::H};
            bind_and_dispatch(pso_vec_add_, {s_mtp_x_.gpu_addr, s_branch_out_.gpu_addr},
                              &ep, sizeof(ep), (ep.n / 4u + 255u) / 256u, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        if (!post_norm_chain) {
            mm_enc_copy_buf(ctx_, s_mtp_x_.buf, s_mtp_x_.offset, s_mtp_h_out_.buf, s_mtp_h_out_.offset, Glm53Config::H * 2ull);
        }
        {
            struct { uint32_t B, D; float eps; } rp{1u, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_x_.gpu_addr, w_.mtp.norm.gpu_addr, s_norm_x_.gpu_addr},
                              &rp, sizeof(rp), 1, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        if (post_norm_chain) {
            mm_enc_copy_buf(ctx_, s_norm_x_.buf, s_norm_x_.offset, s_mtp_h_out_.buf, s_mtp_h_out_.offset, Glm53Config::H * 2ull);
        }
        encode_affine_linear(s_norm_x_.gpu_addr, head_w, s_logits_.gpu_addr, 1u, 1u);
        mm_enc_barrier(ctx_);
        if (want_top2) encode_argmax_conf_top2(1u, out_tok_addr, out_prob_addr, out_max_addr);
        else           encode_argmax_conf(1u, out_tok_addr, out_prob_addr, out_max_addr);
        mm_enc_barrier(ctx_);
        if (cand_temp > 1e-6f) {
            encode_cand_filter(1u, out_max_addr, cand_temp);
            mm_enc_barrier(ctx_);
        }
    }

    // Zero-extra-pass B=2 MTP draft step for BR=2 Speculative Tree (Branch 0 @ mp+step_k, Branch 1 @ mp+4+step_k-1)
    void encode_mtp_tree_step_b2(uint32_t slot, uint64_t h_in_addr, uint64_t tok_in_addr,
                                 uint32_t mp, uint32_t step_k, const AffineLinear& head_w,
                                 uint64_t out_ids_addr, uint64_t out_probs_addr, uint64_t out_max_addr,
                                 float cand_temp = 0.0f) {
        const uint32_t pos0 = mp + step_k;
        const uint32_t br1_base = mp + 4u;
        const uint32_t pos1 = br1_base + (step_k - 1u);
        const auto& a = w_.mtp.mla;
        const auto& c = kv_[slot].mtp_mla;
        {
            struct { uint32_t B, H, hc_mult; } ep{2u, Glm53Config::H, 1u};
            bind_and_dispatch(pso_embed_,
                              {tok_in_addr, w_.embed_tokens.w.gpu_addr, w_.embed_tokens.s.gpu_addr,
                               w_.embed_tokens.b.gpu_addr, s_mtp_e_.gpu_addr},
                              &ep, sizeof(ep), (Glm53Config::H / 4u + 255u) / 256u, 2, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; float eps; } rp{2u, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_mtp_eh_,
                              {s_mtp_e_.gpu_addr, h_in_addr, w_.mtp.enorm.gpu_addr, w_.mtp.hnorm.gpu_addr,
                               s_mtp_eh_.gpu_addr},
                              &rp, sizeof(rp), 2, 2, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_bf16_linear(s_mtp_eh_.gpu_addr, w_.mtp.eh_proj.gpu_addr, s_mtp_x_.gpu_addr,
                           2u, Glm53Config::H, 2u * Glm53Config::H, 1u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{2u, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_x_.gpu_addr, w_.mtp.attn_norm.gpu_addr, s_norm_x_.gpu_addr},
                              &rp, sizeof(rp), 2, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_affine_linear(s_norm_x_.gpu_addr, a.q_a_proj,  s_mla_qa_.gpu_addr,  2u);
        encode_affine_linear(s_norm_x_.gpu_addr, a.kv_a_proj, s_mla_kva_.gpu_addr, 2u);
        encode_affine_linear(s_norm_x_.gpu_addr, a.idx_wk,    s_idx_k_.gpu_addr,   2u);
        encode_bf16_linear(s_norm_x_.gpu_addr, a.idx_kpool_gate.gpu_addr, s_idx_g_.gpu_addr, 2u, 128u, 4096u, 0u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{2u, Glm53Config::MLA_Q_LORA, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mla_qa_.gpu_addr, a.q_a_norm.gpu_addr, s_mla_qa_.gpu_addr},
                              &rp, sizeof(rp), 2, 1, 1, 256);
            struct { uint32_t B, start_pos, ring_cap; float eps; } kp0{1u, pos0, MlaLayerCache::RING_CAP, Glm53Config::RMS_EPS};
            struct { uint32_t B, start_pos, ring_cap; float eps; } kp1{1u, pos1, MlaLayerCache::RING_CAP, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_mla_kv_w_, {s_mla_kva_.gpu_addr, a.kv_a_norm.gpu_addr, c.kv.gpu_addr},
                              &kp0, sizeof(kp0), 1, 1, 1, 256);
            bind_and_dispatch(pso_mla_kv_w_, {s_mla_kva_.gpu_addr + 512ull * 2ull, a.kv_a_norm.gpu_addr, c.kv.gpu_addr},
                              &kp1, sizeof(kp1), 1, 1, 1, 256);
            struct { uint32_t B, start_pos, ring_cap; float eps; } ip0{1u, pos0, MlaLayerCache::RING_CAP, Glm53Config::LN_EPS};
            struct { uint32_t B, start_pos, ring_cap; float eps; } ip1{1u, pos1, MlaLayerCache::RING_CAP, Glm53Config::LN_EPS};
            bind_and_dispatch(pso_mla_idx_kw_,
                              {s_idx_k_.gpu_addr, s_idx_g_.gpu_addr, a.idx_k_norm_w.gpu_addr, a.idx_k_norm_b.gpu_addr,
                               c.ring_k.gpu_addr, c.ring_g.gpu_addr}, &ip0, sizeof(ip0), 1, 1, 1, 128);
            bind_and_dispatch(pso_mla_idx_kw_,
                              {s_idx_k_.gpu_addr + 128ull * 2ull, s_idx_g_.gpu_addr + 128ull * sizeof(float),
                               a.idx_k_norm_w.gpu_addr, a.idx_k_norm_b.gpu_addr, c.ring_k.gpu_addr, c.ring_g.gpu_addr},
                              &ip1, sizeof(ip1), 1, 1, 1, 128);
            mm_enc_barrier(ctx_);
        }
        encode_affine_linear(s_mla_qa_.gpu_addr, a.q_b_proj, s_mla_qb_.gpu_addr, 2u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, bits; } ep{2u, a.embed_q.bits};
            bind_and_dispatch(pso_mla_q_emb_,
                              {s_mla_qb_.gpu_addr, a.embed_q.w.gpu_addr, a.embed_q.s.gpu_addr, a.embed_q.b.gpu_addr,
                               s_mla_q_abs_.gpu_addr},
                              &ep, sizeof(ep), 512, 1, 1, 128);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, start_pos, br1_off, pos0, pos1, mode; float scale; } tp{
                2u, mp, br1_base, pos0, pos1, 1u, 1.0f / std::sqrt(256.0f)
            };
            bind_and_dispatch(pso_mla_sdpa_tree_r3_,
                              {s_mla_q_abs_.gpu_addr, c.kv.gpu_addr, s_mla_o_abs_.gpu_addr},
                              &tp, sizeof(tp), 64, 2, 1, 128);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, bits; } up{2u, a.unembed_out.bits};
            bind_and_dispatch(pso_mla_unemb_,
                              {s_mla_o_abs_.gpu_addr, a.unembed_out.w.gpu_addr, a.unembed_out.s.gpu_addr,
                               a.unembed_out.b.gpu_addr, s_mla_o_.gpu_addr},
                              &up, sizeof(up), 256, 1, 1, 128);
            mm_enc_barrier(ctx_);
        }
        encode_affine_linear(s_mla_o_.gpu_addr, a.o_proj, s_branch_out_.gpu_addr, 2u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t n; } ep{2u * Glm53Config::H};
            bind_and_dispatch(pso_vec_add_, {s_mtp_x_.gpu_addr, s_branch_out_.gpu_addr},
                              &ep, sizeof(ep), (ep.n / 4u + 255u) / 256u, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; float eps; } rp{2u, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_x_.gpu_addr, w_.mtp.ffn_norm.gpu_addr, s_norm_x_.gpu_addr},
                              &rp, sizeof(rp), 2, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_moe(w_.mtp.moe, 2u);
        {
            struct { uint32_t n; } ep{2u * Glm53Config::H};
            bind_and_dispatch(pso_vec_add_, {s_mtp_x_.gpu_addr, s_branch_out_.gpu_addr},
                              &ep, sizeof(ep), (ep.n / 4u + 255u) / 256u, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; float eps; } rp{2u, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_x_.gpu_addr, w_.mtp.norm.gpu_addr, s_norm_x_.gpu_addr},
                              &rp, sizeof(rp), 2, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        mm_enc_copy_buf(ctx_, s_norm_x_.buf, s_norm_x_.offset, s_mtp_h_out_.buf, s_mtp_h_out_.offset, 2ull * Glm53Config::H * 2ull);
        encode_affine_linear(s_norm_x_.gpu_addr, head_w, s_logits_.gpu_addr, 2u, 1u);
        mm_enc_barrier(ctx_);
        encode_argmax_conf(2u, out_ids_addr, out_probs_addr, out_max_addr);
        mm_enc_barrier(ctx_);
        if (cand_temp > 1e-6f) {
            encode_cand_filter(2u, out_max_addr, cand_temp);
            mm_enc_barrier(ctx_);
        }
    }

    void encode_slot_pending_repools(uint32_t slot) {
        auto& kv = kv_[slot];
        if (kv.pending_mla_repool_to > kv.pending_mla_repool_from) {
            uint32_t fp = kv.pending_mla_repool_from, np = kv.pending_mla_repool_to - fp;
            struct { uint32_t first_pool, num_pools, ring_cap; } pp{fp, np, MlaLayerCache::RING_CAP};
            for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
                if (!Glm53Config::is_mla_layer(l)) continue;
                const auto& c = kv.mla[l];
                bind_and_dispatch(pso_mla_idx_pool_,
                                  {c.ring_k.gpu_addr, c.ring_g.gpu_addr, w_.layers[l].mla.idx_kpool_ape.gpu_addr, c.pool_keys.gpu_addr},
                                  &pp, sizeof(pp), np, 1, 1, 128);
            }
            kv.pending_mla_repool_from = kv.pending_mla_repool_to = 0u;
        }
        if (kv.pending_mtp_repool_to > kv.pending_mtp_repool_from) {
            uint32_t fp = kv.pending_mtp_repool_from, np = kv.pending_mtp_repool_to - fp;
            struct { uint32_t first_pool, num_pools, ring_cap; } pp{fp, np, MlaLayerCache::RING_CAP};
            const auto& c = kv.mtp_mla;
            bind_and_dispatch(pso_mla_idx_pool_,
                              {c.ring_k.gpu_addr, c.ring_g.gpu_addr, w_.mtp.mla.idx_kpool_ape.gpu_addr, c.pool_keys.gpu_addr},
                              &pp, sizeof(pp), np, 1, 1, 128);
            kv.pending_mtp_repool_from = kv.pending_mtp_repool_to = 0u;
        }
    }

    void commit_tree_branch1_state(uint32_t slot, uint32_t old_seq, uint32_t old_mp,
                                   uint32_t br1_off, uint32_t n_b1, bool full_b1_acc) {
        auto& kv = kv_[slot];
        constexpr uint32_t RCAP = MlaLayerCache::RING_CAP;
        auto compact_mla = [&](MlaLayerCache& c, uint32_t base_pos, uint32_t src_off) {
            uint8_t* kv_p = (uint8_t*)c.kv.cpu_ptr;
            uint8_t* rk_p = (uint8_t*)c.ring_k.cpu_ptr;
            uint8_t* rg_p = (uint8_t*)c.ring_g.cpu_ptr;
            for (uint32_t j = 0; j < n_b1; ++j) {
                uint32_t dst_pos = base_pos + 1u + j;
                uint32_t src_pos = base_pos + src_off + j;
                std::memcpy(kv_p + (size_t)dst_pos * 512ull * 2ull,
                            kv_p + (size_t)src_pos * 512ull * 2ull, 512ull * 2ull);
                std::memcpy(rk_p + (size_t)(dst_pos % RCAP) * 128ull * 2ull,
                            rk_p + (size_t)(src_pos % RCAP) * 128ull * 2ull, 128ull * 2ull);
                std::memcpy(rg_p + (size_t)(dst_pos % RCAP) * 128ull * 2ull,
                            rg_p + (size_t)(src_pos % RCAP) * 128ull * 2ull, 128ull * 2ull);
            }
        };
        for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
            if (Glm53Config::is_mla_layer(l)) compact_mla(kv.mla[l], old_seq, br1_off);
        }
        compact_mla(kv.mtp_mla, old_mp, 4u);
        uint32_t new_seq = old_seq + 1u + n_b1;
        if (new_seq / Glm53Config::IDX_KPOOL > old_seq / Glm53Config::IDX_KPOOL) {
            kv.pending_mla_repool_from = old_seq / Glm53Config::IDX_KPOOL;
            kv.pending_mla_repool_to   = new_seq / Glm53Config::IDX_KPOOL;
        }
        uint32_t new_mp = old_mp + 1u + n_b1;
        if (new_mp / Glm53Config::IDX_KPOOL > old_mp / Glm53Config::IDX_KPOOL) {
            kv.pending_mtp_repool_from = old_mp / Glm53Config::IDX_KPOOL;
            kv.pending_mtp_repool_to   = new_mp / Glm53Config::IDX_KPOOL;
        }
        if (!full_b1_acc) {
            constexpr size_t ROW_KDA = Glm53Config::KDA_DIM * 2ull;
            constexpr size_t ROW_B   = Glm53Config::KDA_HEADS * 2ull;
            bool big = kv.use_big_cap && (c1_big_cap_arena_ != nullptr);
            for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
                if (Glm53Config::is_mla_layer(l)) continue;
                auto& k = big ? c1_big_cap_[l] : kv.kda[l];
                const size_t RAW_STRIDE = (size_t)k.cap_rows * Glm53Config::KDA_DIM * 2ull;
                uint8_t* qkv = (uint8_t*)k.cap_qkv_raw.cpu_ptr;
                uint8_t* ca  = (uint8_t*)k.cap_a.cpu_ptr;
                uint8_t* cb  = (uint8_t*)k.cap_b.cpu_ptr;
                for (uint32_t kind = 0; kind < 3u; ++kind) {
                    std::memmove(qkv + kind * RAW_STRIDE + ROW_KDA,
                                 qkv + kind * RAW_STRIDE + (size_t)br1_off * ROW_KDA,
                                 (size_t)n_b1 * ROW_KDA);
                }
                std::memmove(ca + ROW_KDA, ca + (size_t)br1_off * ROW_KDA, (size_t)n_b1 * ROW_KDA);
                std::memmove(cb + ROW_B,   cb + (size_t)br1_off * ROW_B,   (size_t)n_b1 * ROW_B);
            }
        }
    }

    // Batched 1-step MTP draft across n_slots <= 4 (reusable for d=1 and chained d=2, outputs exact softmax conf!)
    void encode_mtp_batch_step(const uint32_t* slots, uint32_t n_slots,
                               uint64_t h_in_addr, uint64_t tok_in_addr, uint32_t pos_offset,
                               const AffineLinear& head_w, uint64_t out_ids_addr,
                               uint64_t out_probs_addr, float cand_temp = 0.0f) {
        {
            struct { uint32_t B, H, hc_mult; } ep{n_slots, Glm53Config::H, 1u};
            bind_and_dispatch(pso_embed_,
                              {tok_in_addr, w_.embed_tokens.w.gpu_addr, w_.embed_tokens.s.gpu_addr,
                               w_.embed_tokens.b.gpu_addr, s_mtp_e_.gpu_addr},
                              &ep, sizeof(ep), (Glm53Config::H / 4u + 255u) / 256u, n_slots, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; float eps; } rp{n_slots, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_mtp_eh_,
                              {s_mtp_e_.gpu_addr, h_in_addr, w_.mtp.enorm.gpu_addr, w_.mtp.hnorm.gpu_addr,
                               s_mtp_eh_.gpu_addr},
                              &rp, sizeof(rp), n_slots, 2, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_bf16_linear(s_mtp_eh_.gpu_addr, w_.mtp.eh_proj.gpu_addr, s_mtp_x_.gpu_addr,
                           n_slots, Glm53Config::H, 2u * Glm53Config::H, 1u);
        mm_enc_barrier(ctx_);
        {
            struct { uint32_t B, D; float eps; } rp{n_slots, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_x_.gpu_addr, w_.mtp.attn_norm.gpu_addr, s_norm_x_.gpu_addr},
                              &rp, sizeof(rp), n_slots, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_mla_attn_batch(w_.mtp.mla, -1, slots, n_slots, 1u, pos_offset);
        {
            struct { uint32_t n; } ep{n_slots * Glm53Config::H};
            bind_and_dispatch(pso_vec_add_, {s_mtp_x_.gpu_addr, s_branch_out_.gpu_addr},
                              &ep, sizeof(ep), (ep.n / 4u + 255u) / 256u, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; float eps; } rp{n_slots, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_x_.gpu_addr, w_.mtp.ffn_norm.gpu_addr, s_norm_x_.gpu_addr},
                              &rp, sizeof(rp), n_slots, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        encode_moe(w_.mtp.moe, n_slots);
        {
            struct { uint32_t n; } ep{n_slots * Glm53Config::H};
            bind_and_dispatch(pso_vec_add_, {s_mtp_x_.gpu_addr, s_branch_out_.gpu_addr},
                              &ep, sizeof(ep), (ep.n / 4u + 255u) / 256u, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        {
            struct { uint32_t B, D; float eps; } rp{n_slots, Glm53Config::H, Glm53Config::RMS_EPS};
            bind_and_dispatch(pso_rms_, {s_mtp_x_.gpu_addr, w_.mtp.norm.gpu_addr, s_norm_x_.gpu_addr},
                              &rp, sizeof(rp), n_slots, 1, 1, 256);
            mm_enc_barrier(ctx_);
        }
        mm_enc_copy_buf(ctx_, s_norm_x_.buf, s_norm_x_.offset, s_mtp_h_out_.buf, s_mtp_h_out_.offset,
                        (size_t)n_slots * Glm53Config::H * 2ull);
        encode_affine_linear(s_norm_x_.gpu_addr, head_w, s_logits_.gpu_addr, n_slots, 1u);
        mm_enc_barrier(ctx_);
        encode_argmax_conf(n_slots, out_ids_addr, out_probs_addr, s_out_max_lg_.gpu_addr);
        mm_enc_barrier(ctx_);
        if (cand_temp > 1e-6f) {
            encode_cand_filter(n_slots, s_out_max_lg_.gpu_addr, cand_temp);
            mm_enc_barrier(ctx_);
        }
    }

    void encode_mtp_batch_d1(const uint32_t* slots, uint32_t n_slots, const AffineLinear& head_w, float cand_temp = 0.0f) {
        encode_mtp_batch_step(slots, n_slots, s_mtp_h_prime_.gpu_addr, s_mtp_toks_.gpu_addr, 0u, head_w,
                              s_mtp_draft_ids_.gpu_addr, s_mtp_draft_probs_.gpu_addr, cand_temp);
    }
};

} // namespace glm53
