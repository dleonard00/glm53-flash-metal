#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#include "arena.hpp"
#include "safetensors.hpp"

namespace glm53 {

using ergo::MetalArena;
using ergo::SafetensorsIndex;
using ergo::Slice;
using ergo::TensorInfo;

struct Glm53Config {
    static constexpr uint32_t NUM_LAYERS     = 45u;
    static constexpr uint32_t FIRST_K_DENSE  = 3u;
    static constexpr uint32_t H              = 4096u;
    static constexpr uint32_t HC_MULT        = 4u;
    static constexpr uint32_t HC_ITERS       = 20u;
    static constexpr float    HC_EPS         = 1e-6f;
    static constexpr float    RMS_EPS        = 1e-5f;
    static constexpr float    LN_EPS         = 1e-6f;
    static constexpr float    SWIGLU_LIMIT   = 10.0f;
    static constexpr uint32_t VOCAB_SIZE     = 154880u;
    static constexpr uint32_t VOCAB_VALID    = 154856u; // 24 padding rows

    // Dense MLP (layers 0, 1, 2)
    static constexpr uint32_t DENSE_I        = 12288u;

    // Sparse MoE (layers 3..44 + mtp.0)
    static constexpr uint32_t NUM_EXPERTS    = 288u;
    static constexpr uint32_t TOP_K          = 8u;
    static constexpr uint32_t MOE_INTER      = 2048u;
    static constexpr float    ROUTED_SCALE   = 2.5f;

    // KDA Linear Attention (34 layers)
    static constexpr uint32_t KDA_HEADS      = 64u;
    static constexpr uint32_t KDA_HD         = 128u;
    static constexpr uint32_t KDA_DIM        = 8192u; // 64 * 128
    static constexpr uint32_t KDA_CONV_K     = 4u;
    static constexpr float    KDA_LOWER_BND  = -5.0f;

    // MLA-DSA NoPE Attention (11 layers: 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43 + mtp.0)
    static constexpr uint32_t MLA_HEADS      = 64u;
    static constexpr uint32_t MLA_Q_LORA     = 1536u;
    static constexpr uint32_t MLA_KV_LORA    = 512u;
    static constexpr uint32_t MLA_QK_DIM     = 256u;
    static constexpr uint32_t MLA_V_DIM      = 256u;
    static constexpr uint32_t IDX_HEADS      = 32u;
    static constexpr uint32_t IDX_HD         = 128u;
    static constexpr uint32_t IDX_KPOOL      = 4u;
    static constexpr uint32_t IDX_TOPK       = 2048u;
    static constexpr uint32_t IDX_SELECT_P   = 512u; // 2048 / 4
    static constexpr uint32_t IDX_OUT_W      = 2051u; // 2048 + 3 tail

    // Vision Tower (24-layer ViT)
    static constexpr uint32_t VIS_DEPTH      = 24u;
    static constexpr uint32_t VIS_H          = 1024u;
    static constexpr uint32_t VIS_HEADS      = 16u;
    static constexpr uint32_t VIS_HD         = 64u;
    static constexpr uint32_t VIS_INTER      = 4096u;
    static constexpr uint32_t VIS_MERGE_I    = 10240u;

    static constexpr bool is_mla_layer(int l) {
        return (l % 4) == 3; // 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43 (11 layers)
    }
    static constexpr bool is_dense_mlp(int l) {
        return l < (int)FIRST_K_DENSE;
    }
};

struct AffineLinear {
    Slice w;          // U32 packed [N, K * bits / 32]
    Slice s;          // BF16 [N, K / 64]
    Slice b;          // BF16 [N, K / 64]
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t bits = 8; // 4, 5, 6, or 8 (group_size always 64!)
};

struct MhcWeights {
    Slice fn;    // [24, 16384] BF16
    Slice base;  // [24] BF16
    Slice scale; // [3] BF16
};

struct KdaAttnWeights {
    AffineLinear q_proj;   // [8192, 4096]
    AffineLinear k_proj;   // [8192, 4096]
    AffineLinear v_proj;   // [8192, 4096]
    AffineLinear f_a_proj; // [128, 4096]
    AffineLinear f_b_proj; // [8192, 128]
    AffineLinear g_a_proj; // [128, 4096]
    AffineLinear g_b_proj; // [8192, 128]
    AffineLinear b_proj;   // [64, 4096]
    AffineLinear o_proj;   // [4096, 8192]
    Slice q_conv1d;        // [8192, 1, 4] BF16
    Slice k_conv1d;        // [8192, 1, 4] BF16
    Slice v_conv1d;        // [8192, 1, 4] BF16
    Slice A_log;           // [64] BF16
    Slice dt_bias;         // [8192] BF16
    Slice o_norm;          // [128] BF16
};

struct MlaAttnWeights {
    AffineLinear q_a_proj;       // [1536, 4096]
    Slice q_a_norm;              // [1536] BF16
    AffineLinear q_b_proj;       // [16384, 1536]
    AffineLinear kv_a_proj;      // [512, 4096]
    Slice kv_a_norm;             // [512] BF16
    AffineLinear embed_q;        // [64, 512, 256] (bits=8 or 5)
    AffineLinear unembed_out;    // [64, 256, 512] (bits=8 or 5)
    AffineLinear o_proj;         // [4096, 16384]
    // DSA Indexer (index_kpool = 4)
    AffineLinear idx_wq_b;       // [4096, 1536]
    AffineLinear idx_wk;         // [128, 4096]
    AffineLinear idx_weights_p;  // [32, 4096]
    Slice idx_k_norm_w;          // [128] BF16
    Slice idx_k_norm_b;          // [128] BF16
    Slice idx_kpool_gate;        // [128, 4096] BF16
    Slice idx_kpool_ape;         // [4, 128] BF16
};

struct DenseMlpWeights {
    AffineLinear gate; // [12288, 4096] Q8
    AffineLinear up;   // [12288, 4096] Q8
    AffineLinear down; // [4096, 12288] Q8
};

struct MoeWeights {
    Slice gate_w;       // [288, 4096] BF16
    Slice corr_bias;    // [288] BF16
    AffineLinear sh_gate; // [2048, 4096] Q8
    AffineLinear sh_up;   // [2048, 4096] Q8
    AffineLinear sh_down; // [4096, 2048] Q8
    // 288 routed Q4 experts (g=64)
    Slice exp_gate_w, exp_gate_s, exp_gate_b; // [288, 2048, 512] U32 + [288, 2048, 64] BF16
    Slice exp_up_w,   exp_up_s,   exp_up_b;
    Slice exp_down_w, exp_down_s, exp_down_b; // [288, 4096, 256] U32 + [288, 4096, 32] BF16
};

struct LayerWeights {
    bool is_mla = false;
    bool is_dense = false;
    Slice attn_norm; // [4096] BF16
    Slice ffn_norm;  // [4096] BF16
    MhcWeights attn_hc;
    MhcWeights ffn_hc;
    KdaAttnWeights kda;
    MlaAttnWeights mla;
    DenseMlpWeights dense_mlp;
    MoeWeights moe;
};

struct MtpWeights {
    bool loaded = false;
    Slice eh_proj;   // [4096, 8192] BF16
    Slice enorm;     // [4096] BF16
    Slice hnorm;     // [4096] BF16
    Slice norm;      // [4096] BF16
    Slice attn_norm; // [4096] BF16
    Slice ffn_norm;  // [4096] BF16
    MlaAttnWeights mla;
    MoeWeights moe;
};

struct VisionBlockWeights {
    Slice norm1, norm2;
    Slice qkv_w, qkv_b;     // [3072, 1024], [3072]
    Slice q_norm, k_norm;   // [64]
    Slice proj_w, proj_b;   // [1024, 1024], [1024]
    Slice gate_w, gate_b;   // [4096, 1024], [4096]
    Slice up_w, up_b;       // [4096, 1024], [4096]
    Slice down_w, down_b;   // [1024, 4096], [1024]
};

struct VisionWeights {
    bool loaded = false;
    Slice patch_w, patch_b; // [1024, 2, 14, 14, 3] (or [1024, 1176]), [1024]
    VisionBlockWeights blocks[Glm53Config::VIS_DEPTH];
    Slice post_ln;          // [1024]
    Slice down_w, down_b;   // [4096, 2, 2, 1024] (= [4096, 4096]), [4096]
    Slice merger_proj_w;    // [4096, 4096]
    Slice merger_ln_w, merger_ln_b; // [4096]
    Slice merger_gate_w;    // [10240, 4096]
    Slice merger_up_w;      // [10240, 4096]
    Slice merger_down_w;    // [4096, 10240]
};

struct Glm53Weights {
    AffineLinear embed_tokens; // [154880, 4096] Q8
    AffineLinear lm_head;      // [154880, 4096] Q8 (exact!)
    AffineLinear lm_head_q4;   // [154880, 4096] Q4 (draft-only lossless acceleration!)
    Slice norm_w;              // [4096] BF16

    LayerWeights layers[Glm53Config::NUM_LAYERS];
    MtpWeights mtp;
    VisionWeights vision;

    struct CopyJob {
        std::string key;
        void* dst = nullptr;
        size_t expected_bytes = 0;
    };

    static inline float bf16_to_f32(uint16_t h) {
        uint32_t u = (uint32_t)h << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    static inline uint16_t f32_to_bf16(float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return (uint16_t)(u >> 16);
    }

    // Build draft-only Q4 g=64 copy of Q8 lm_head in ~50ms on 16 CPU threads (100% lossless: target always uses exact Q8!)
    void build_draft_lm_head_q4(MetalArena& arena) {
        uint32_t V = Glm53Config::VOCAB_SIZE;
        uint32_t K = Glm53Config::H;
        uint32_t n_grp = K >> 6;
        lm_head_q4.N = V;
        lm_head_q4.K = K;
        lm_head_q4.bits = 4u;
        lm_head_q4.w = arena.alloc((size_t)V * (K >> 1));
        lm_head_q4.s = arena.alloc((size_t)V * n_grp * 2u);
        lm_head_q4.b = arena.alloc((size_t)V * n_grp * 2u);

        const uint8_t* src_w = (const uint8_t*)lm_head.w.cpu_ptr;
        const uint16_t* src_s = (const uint16_t*)lm_head.s.cpu_ptr;
        const uint16_t* src_b = (const uint16_t*)lm_head.b.cpu_ptr;
        uint32_t* dst_w = (uint32_t*)lm_head_q4.w.cpu_ptr;
        uint16_t* dst_s = (uint16_t*)lm_head_q4.s.cpu_ptr;
        uint16_t* dst_b = (uint16_t*)lm_head_q4.b.cpu_ptr;

        constexpr int NT = 16;
        std::vector<std::thread> threads;
        threads.reserve(NT);
        for (int t = 0; t < NT; ++t) {
            threads.emplace_back([&, t]() {
                uint32_t r0 = (uint32_t)((uint64_t)V * t / NT);
                uint32_t r1 = (uint32_t)((uint64_t)V * (t + 1) / NT);
                for (uint32_t r = r0; r < r1; ++r) {
                    const uint8_t* wr = src_w + (size_t)r * K;
                    const uint16_t* sr = src_s + (size_t)r * n_grp;
                    const uint16_t* br = src_b + (size_t)r * n_grp;
                    uint32_t* dw = dst_w + (size_t)r * (K >> 3);
                    uint16_t* ds = dst_s + (size_t)r * n_grp;
                    uint16_t* db = dst_b + (size_t)r * n_grp;
                    for (uint32_t g = 0; g < n_grp; ++g) {
                        const uint8_t* wg = wr + g * 64u;
                        uint8_t mn = 255, mx = 0;
                        for (uint32_t i = 0; i < 64u; ++i) {
                            if (wg[i] < mn) mn = wg[i];
                            if (wg[i] > mx) mx = wg[i];
                        }
                        float s8 = bf16_to_f32(sr[g]);
                        float b8 = bf16_to_f32(br[g]);
                        float vmin = (float)mn * s8 + b8;
                        float vmax = (float)mx * s8 + b8;
                        if (vmin > vmax) std::swap(vmin, vmax); // TensorFold oQ4 can have negative scales!
                        float s4 = (vmax > vmin) ? ((vmax - vmin) / 15.0f) : 0.0f;
                        float inv_s4 = (s4 > 0.0f) ? (1.0f / s4) : 0.0f;
                        ds[g] = f32_to_bf16(s4);
                        db[g] = f32_to_bf16(vmin);
                        for (uint32_t w8 = 0; w8 < 8u; ++w8) {
                            uint32_t pack = 0u;
                            for (uint32_t j = 0; j < 8u; ++j) {
                                float val = (float)wg[w8 * 8u + j] * s8 + b8;
                                int q = (int)std::lrint((val - vmin) * inv_s4);
                                q = std::max(0, std::min(15, q));
                                pack |= ((uint32_t)q << (j * 4u));
                            }
                            dw[g * 8u + w8] = pack;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
    }

    bool load(const std::string& model_dir, MetalArena& arena, MMPipeline* first_touch_pso,
              bool load_mtp = true, bool load_vision = true, const SafetensorsIndex* preloaded_idx = nullptr) {
        SafetensorsIndex local_idx;
        if (!preloaded_idx) {
            if (!local_idx.load_directory(model_dir)) {
                fprintf(stderr, "[weights] FATAL: failed to open safetensors index in %s\n", model_dir.c_str());
                return false;
            }
        }
        const SafetensorsIndex& idx = preloaded_idx ? *preloaded_idx : local_idx;
        auto find_ti = [&](const std::string& k) -> const TensorInfo* {
            auto it = idx.tensors.find(k);
            return (it == idx.tensors.end()) ? nullptr : &it->second;
        };
        fprintf(stderr, "[weights] Indexed %zu tensors in %s\n", idx.tensors.size(), model_dir.c_str());

        std::vector<CopyJob> jobs;
        jobs.reserve(3200);

        auto req_raw = [&](const std::string& key, Slice& out) -> bool {
            const TensorInfo* ti = find_ti(key);
            if (!ti) {
                fprintf(stderr, "[weights] FATAL: missing tensor '%s'\n", key.c_str());
                return false;
            }
            out = arena.alloc(ti->nbytes);
            jobs.push_back({key, out.cpu_ptr, ti->nbytes});
            return true;
        };

        auto req_affine = [&](const std::string& base, AffineLinear& out, bool is_3d_heads = false) -> bool {
            const TensorInfo* tw = find_ti(base + ".weight");
            const TensorInfo* ts = find_ti(base + ".scales");
            const TensorInfo* tb = find_ti(base + ".biases");
            if (!tw || !ts || !tb) {
                fprintf(stderr, "[weights] FATAL: missing affine tensor '%s'\n", base.c_str());
                return false;
            }
            uint32_t n_grp = (uint32_t)ts->shape.back();
            uint32_t K = n_grp * 64u;
            uint32_t w_u32 = (uint32_t)tw->shape.back();
            uint32_t bits = (w_u32 * 32u) / K;
            uint32_t N = is_3d_heads ? (uint32_t)tw->shape[1] : (uint32_t)tw->shape[0];
            out.N = N; out.K = K; out.bits = bits;
            out.w = arena.alloc(tw->nbytes);
            out.s = arena.alloc(ts->nbytes);
            out.b = arena.alloc(tb->nbytes);
            jobs.push_back({base + ".weight", out.w.cpu_ptr, tw->nbytes});
            jobs.push_back({base + ".scales", out.s.cpu_ptr, ts->nbytes});
            jobs.push_back({base + ".biases", out.b.cpu_ptr, tb->nbytes});
            return true;
        };

        auto req_mla = [&](const std::string& pfx, MlaAttnWeights& m) -> bool {
            return req_affine(pfx + "q_a_proj", m.q_a_proj)
                && req_raw(pfx + "q_a_layernorm.weight", m.q_a_norm)
                && req_affine(pfx + "q_b_proj", m.q_b_proj)
                && req_affine(pfx + "kv_a_proj_with_mqa", m.kv_a_proj)
                && req_raw(pfx + "kv_a_layernorm.weight", m.kv_a_norm)
                && req_affine(pfx + "embed_q", m.embed_q, true)
                && req_affine(pfx + "unembed_out", m.unembed_out, true)
                && req_affine(pfx + "o_proj", m.o_proj)
                && req_affine(pfx + "indexer.wq_b", m.idx_wq_b)
                && req_affine(pfx + "indexer.wk", m.idx_wk)
                && req_affine(pfx + "indexer.weights_proj", m.idx_weights_p)
                && req_raw(pfx + "indexer.k_norm.weight", m.idx_k_norm_w)
                && req_raw(pfx + "indexer.k_norm.bias", m.idx_k_norm_b)
                && req_raw(pfx + "indexer.index_kpool_compress_gate", m.idx_kpool_gate)
                && req_raw(pfx + "indexer.index_kpool_compress_ape", m.idx_kpool_ape);
        };

        auto req_moe = [&](const std::string& pfx, MoeWeights& m) -> bool {
            return req_raw(pfx + "gate.weight", m.gate_w)
                && req_raw(pfx + "gate.e_score_correction_bias", m.corr_bias)
                && req_affine(pfx + "shared_experts.gate_proj", m.sh_gate)
                && req_affine(pfx + "shared_experts.up_proj", m.sh_up)
                && req_affine(pfx + "shared_experts.down_proj", m.sh_down)
                && req_raw(pfx + "switch_mlp.gate_proj.weight", m.exp_gate_w)
                && req_raw(pfx + "switch_mlp.gate_proj.scales", m.exp_gate_s)
                && req_raw(pfx + "switch_mlp.gate_proj.biases", m.exp_gate_b)
                && req_raw(pfx + "switch_mlp.up_proj.weight", m.exp_up_w)
                && req_raw(pfx + "switch_mlp.up_proj.scales", m.exp_up_s)
                && req_raw(pfx + "switch_mlp.up_proj.biases", m.exp_up_b)
                && req_raw(pfx + "switch_mlp.down_proj.weight", m.exp_down_w)
                && req_raw(pfx + "switch_mlp.down_proj.scales", m.exp_down_s)
                && req_raw(pfx + "switch_mlp.down_proj.biases", m.exp_down_b);
        };

        // Top-level language tensors
        if (!req_affine("language_model.model.embed_tokens", embed_tokens)) return false;
        if (!req_affine("language_model.lm_head", lm_head)) return false;
        if (!req_raw("language_model.model.norm.weight", norm_w)) return false;

        // 45 backbone layers
        for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
            std::string lp = "language_model.model.layers." + std::to_string(l) + ".";
            LayerWeights& lw = layers[l];
            lw.is_mla = Glm53Config::is_mla_layer(l);
            lw.is_dense = Glm53Config::is_dense_mlp(l);

            if (!req_raw(lp + "input_layernorm.weight", lw.attn_norm)) return false;
            if (!req_raw(lp + "post_attention_layernorm.weight", lw.ffn_norm)) return false;
            if (!req_raw(lp + "attn_hc.fn", lw.attn_hc.fn)) return false;
            if (!req_raw(lp + "attn_hc.base", lw.attn_hc.base)) return false;
            if (!req_raw(lp + "attn_hc.scale", lw.attn_hc.scale)) return false;
            if (!req_raw(lp + "ffn_hc.fn", lw.ffn_hc.fn)) return false;
            if (!req_raw(lp + "ffn_hc.base", lw.ffn_hc.base)) return false;
            if (!req_raw(lp + "ffn_hc.scale", lw.ffn_hc.scale)) return false;

            if (!lw.is_mla) {
                std::string ap = lp + "self_attn.";
                if (!req_affine(ap + "q_proj", lw.kda.q_proj)
                    || !req_affine(ap + "k_proj", lw.kda.k_proj)
                    || !req_affine(ap + "v_proj", lw.kda.v_proj)
                    || !req_affine(ap + "f_a_proj", lw.kda.f_a_proj)
                    || !req_affine(ap + "f_b_proj", lw.kda.f_b_proj)
                    || !req_affine(ap + "g_a_proj", lw.kda.g_a_proj)
                    || !req_affine(ap + "g_b_proj", lw.kda.g_b_proj)
                    || !req_affine(ap + "b_proj", lw.kda.b_proj)
                    || !req_affine(ap + "o_proj", lw.kda.o_proj)
                    || !req_raw(ap + "q_conv1d.weight", lw.kda.q_conv1d)
                    || !req_raw(ap + "k_conv1d.weight", lw.kda.k_conv1d)
                    || !req_raw(ap + "v_conv1d.weight", lw.kda.v_conv1d)
                    || !req_raw(ap + "A_log", lw.kda.A_log)
                    || !req_raw(ap + "dt_bias", lw.kda.dt_bias)
                    || !req_raw(ap + "o_norm.weight", lw.kda.o_norm)) return false;
            } else {
                if (!req_mla(lp + "self_attn.", lw.mla)) return false;
            }

            if (lw.is_dense) {
                if (!req_affine(lp + "mlp.gate_proj", lw.dense_mlp.gate)
                    || !req_affine(lp + "mlp.up_proj", lw.dense_mlp.up)
                    || !req_affine(lp + "mlp.down_proj", lw.dense_mlp.down)) return false;
            } else {
                if (!req_moe(lp + "mlp.", lw.moe)) return false;
            }
        }

        // Bundled MTP layer (language_model.mtp.0.*)
        if (load_mtp && find_ti("language_model.mtp.0.eh_proj.weight")) {
            std::string mp = "language_model.mtp.0.";
            if (!req_raw(mp + "eh_proj.weight", mtp.eh_proj)
                || !req_raw(mp + "enorm.weight", mtp.enorm)
                || !req_raw(mp + "hnorm.weight", mtp.hnorm)
                || !req_raw(mp + "norm.weight", mtp.norm)
                || !req_raw(mp + "block.input_layernorm.weight", mtp.attn_norm)
                || !req_raw(mp + "block.post_attention_layernorm.weight", mtp.ffn_norm)
                || !req_mla(mp + "block.self_attn.", mtp.mla)
                || !req_moe(mp + "block.mlp.", mtp.moe)) return false;
            mtp.loaded = true;
        }

        // 24-layer Vision Tower (vision_tower.*)
        if (load_vision && find_ti("vision_tower.patch_embed.proj.weight")) {
            if (!req_raw("vision_tower.patch_embed.proj.weight", vision.patch_w)
                || !req_raw("vision_tower.patch_embed.proj.bias", vision.patch_b)
                || !req_raw("vision_tower.post_layernorm.weight", vision.post_ln)
                || !req_raw("vision_tower.downsample.weight", vision.down_w)
                || !req_raw("vision_tower.downsample.bias", vision.down_b)
                || !req_raw("vision_tower.merger.proj.weight", vision.merger_proj_w)
                || !req_raw("vision_tower.merger.post_projection_norm.weight", vision.merger_ln_w)
                || !req_raw("vision_tower.merger.post_projection_norm.bias", vision.merger_ln_b)
                || !req_raw("vision_tower.merger.gate_proj.weight", vision.merger_gate_w)
                || !req_raw("vision_tower.merger.up_proj.weight", vision.merger_up_w)
                || !req_raw("vision_tower.merger.down_proj.weight", vision.merger_down_w)) return false;
            for (int b = 0; b < (int)Glm53Config::VIS_DEPTH; ++b) {
                std::string bp = "vision_tower.blocks." + std::to_string(b) + ".";
                auto& vb = vision.blocks[b];
                if (!req_raw(bp + "norm1.weight", vb.norm1)
                    || !req_raw(bp + "norm2.weight", vb.norm2)
                    || !req_raw(bp + "attn.qkv.weight", vb.qkv_w)
                    || !req_raw(bp + "attn.qkv.bias", vb.qkv_b)
                    || !req_raw(bp + "attn.q_norm.weight", vb.q_norm)
                    || !req_raw(bp + "attn.k_norm.weight", vb.k_norm)
                    || !req_raw(bp + "attn.proj.weight", vb.proj_w)
                    || !req_raw(bp + "attn.proj.bias", vb.proj_b)
                    || !req_raw(bp + "mlp.gate_proj.weight", vb.gate_w)
                    || !req_raw(bp + "mlp.gate_proj.bias", vb.gate_b)
                    || !req_raw(bp + "mlp.up_proj.weight", vb.up_w)
                    || !req_raw(bp + "mlp.up_proj.bias", vb.up_b)
                    || !req_raw(bp + "mlp.down_proj.weight", vb.down_w)
                    || !req_raw(bp + "mlp.down_proj.bias", vb.down_b)) return false;
            }
            vision.loaded = true;
        }

        // UltraFusion GPU first-touch across all weight slabs BEFORE Direct-DMA reads!
        fprintf(stderr, "[weights] Allocated %.2f GiB across %zu slabs (mtp=%d, vision=%d); GPU first-touch...\n",
                (double)arena.total_allocated_bytes() / (1024.0*1024.0*1024.0),
                arena.num_slabs(), (int)mtp.loaded, (int)vision.loaded);
        arena.commit_and_first_touch(first_touch_pso);

        // Group jobs by shard file_path for maximum sequential NVMe throughput across 16 Direct-DMA threads!
        std::unordered_map<std::string, size_t> path_to_idx;
        std::vector<std::string> shard_paths;
        std::vector<std::vector<size_t>> shard_jobs;
        for (size_t i = 0; i < jobs.size(); ++i) {
            const TensorInfo* ti = find_ti(jobs[i].key);
            auto it = path_to_idx.find(ti->file_path);
            size_t sid;
            if (it == path_to_idx.end()) {
                sid = shard_paths.size();
                path_to_idx[ti->file_path] = sid;
                shard_paths.push_back(ti->file_path);
                shard_jobs.emplace_back();
            } else {
                sid = it->second;
            }
            shard_jobs[sid].push_back(i);
        }
        for (auto& sj : shard_jobs) {
            std::sort(sj.begin(), sj.end(), [&](size_t a, size_t b) {
                return find_ti(jobs[a].key)->file_offset < find_ti(jobs[b].key)->file_offset;
            });
        }

        std::atomic<size_t> next_shard{0};
        std::atomic<bool> failed{false};
        constexpr int N_THREADS = 16;
        std::vector<std::thread> workers;
        workers.reserve(N_THREADS);

        for (int t = 0; t < N_THREADS; ++t) {
            workers.emplace_back([&]() {
                SafetensorsIndex::AlignedBounce bounce(4ull << 20);
                while (!failed.load(std::memory_order_relaxed)) {
                    size_t s = next_shard.fetch_add(1, std::memory_order_relaxed);
                    if (s >= shard_jobs.size()) break;
                    if (shard_jobs[s].empty()) continue;
                    int fd = ::open(shard_paths[s].c_str(), O_RDONLY);
                    if (fd < 0) { failed.store(true); return; }
                    SafetensorsIndex::configure_direct_io(fd);
                    struct stat st{};
                    uint64_t fsz = (::fstat(fd, &st) == 0 && st.st_size > 0) ? (uint64_t)st.st_size : 0ull;
                    for (size_t ji : shard_jobs[s]) {
                        const auto& job = jobs[ji];
                        const TensorInfo* ti = find_ti(job.key);
                        if (!SafetensorsIndex::pread_exact(fd, job.dst, ti->nbytes, ti->file_offset, bounce, fsz)) {
                            fprintf(stderr, "[weights] pread failed on %s\n", job.key.c_str());
                            failed.store(true);
                            break;
                        }
                    }
                    ::close(fd);
                }
            });
        }
        for (auto& w : workers) w.join();
        if (failed.load()) return false;

        // Build lossless draft-only Q4 lm_head (~50ms on 16 CPU threads!)
        if (mtp.loaded) {
            build_draft_lm_head_q4(arena);
        }
        return true;
    }
};

} // namespace glm53
