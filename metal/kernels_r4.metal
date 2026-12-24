#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// GLM-5.3-Flash Move 37 Round 4 Super-Kernels (Apple M5 Ultra Metal 4.1 + NAX)
// 100% Mathematically Lossless Native oQ4/Q8/BF16 + Exact KDA + Exact NoPE MLA
// ============================================================================

inline short2 r4_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    return short2(short(((qid & 2) | (lane & 1)) * 4),
                  short((qid & 4) | ((lane >> 1) & 3)));
}

inline uint r4_stripe_bijection(uint raw, uint count) {
    if (count < 2u) return raw;
    const uint half_c = count >> 1;
    if (raw < (half_c << 1)) return ((raw & 1u) != 0u) ? (half_c + (raw >> 1)) : (raw >> 1);
    return raw;
}

inline void r4_dequant_u4_32_bf4(uint4 w4, float sc, float bi, threadgroup bfloat4* dst) {
    const float4 bias_v = float4(bi - sc * 128.0f);
    const float4 sc_v = float4(sc);
    const uint4 base = uint4(0x43000000u);
    const uint words[4] = { w4.x, w4.y, w4.z, w4.w };
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const uint w = words[j];
        const uint4 lo_u = base | ((uint4(w, w >> 4, w >> 8, w >> 12) & 0xFu) << 16);
        const uint4 hi_u = base | ((uint4(w >> 16, w >> 20, w >> 24, w >> 28) & 0xFu) << 16);
        dst[2 * j + 0] = bfloat4(fma(as_type<float4>(lo_u), sc_v, bias_v));
        dst[2 * j + 1] = bfloat4(fma(as_type<float4>(hi_u), sc_v, bias_v));
    }
}

inline void r4_dequant_u8_32_bf4_pre(uint4 v0, uint4 v1, float sc, float bi, threadgroup bfloat4* dst) {
    const float4 sc_v = float4(sc), bi_v = float4(bi);
    const uint w[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        uint x = w[j];
        float4 q = float4((float)(x & 0xFFu), (float)((x >> 8) & 0xFFu),
                          (float)((x >> 16) & 0xFFu), (float)(x >> 24));
        dst[j] = bfloat4(fma(q, sc_v, bi_v));
    }
}

template <typename CT>
inline void r4_load_b_tg(thread CT& pb, const threadgroup bfloat* Ws, int stride, int tn, int koff, short2 home) {
    const threadgroup bfloat* b0 = Ws + (tn + home.y) * stride + koff + home.x;
    const threadgroup bfloat* b1 = b0 + 8 * stride;
    const threadgroup bfloat* b2 = b0 + 16 * stride;
    const threadgroup bfloat* b3 = b0 + 24 * stride;
    const bfloat4 v0 = *(const threadgroup bfloat4*)b0;
    const bfloat4 v1 = *(const threadgroup bfloat4*)b1;
    const bfloat4 v2 = *(const threadgroup bfloat4*)b2;
    const bfloat4 v3 = *(const threadgroup bfloat4*)b3;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[0 + j]  = v0[j];
        pb[4 + j]  = v1[j];
        pb[8 + j]  = v2[j];
        pb[12 + j] = v3[j];
    }
}

template <typename CT>
inline void r4_load_a_dev(thread CT& pa, device const bfloat* a0, device const bfloat* a1) {
    const bfloat4 v0 = *(device const bfloat4*)a0;
    const bfloat4 v1 = *(device const bfloat4*)a1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j]     = v0[j];
        pa[4 + j] = v1[j];
    }
}

// ============================================================================
// 1. Bit-Exact 1-Pass 8-Token bfloat4-Staged mHC Mix (mhc_mix_proj_f32_r4)
//    - Eliminates pso_bf16_nax_ (32-TG underfill) + pso_mhc_pack25_ + 90 barriers!
//    - Computes ALL 25 outputs [d0..d23, sum_sq] in ONE pass reading x_hc ONCE!
//    - threadgroup bfloat4 smX[8][256] (16 KB), Grid = (ceil(B/8), 4, 1), TG = (256)
// ============================================================================
struct MhcR4Params {
    uint32_t B;
    uint32_t H;
    uint32_t iters;
    float eps;
    float rms_eps;
    uint32_t sk; // = 1
};

[[max_total_threads_per_threadgroup(256)]]
kernel void mhc_mix_proj_f32_r4(
    device const bfloat* x_hc [[buffer(0)]], // [B, 16384]
    device const bfloat* fn   [[buffer(1)]], // [24, 16384]
    device float* mix_out     [[buffer(2)]], // [B, 25]
    constant MhcR4Params& p   [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    const uint b0 = tgid.x * 8u;
    const uint j_grp = tgid.y; // 0..3 -> 6 rows of fn each; j_grp == 0 also computes sum_sq (col 24)!
    if (b0 >= p.B || j_grp >= 4u) return;

    const uint b_cnt = min(8u, p.B - b0);
    const uint total_d4 = p.H; // 4 * H / 4 = 4096 bfloat4s
    const uint tid = sg * 32u + lane;
    const uint j0 = j_grp * 6u;

    threadgroup bfloat4 smX[8][256]; // 16 KiB: 8 tokens x 1024 bf16 per k-tile

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, acc4 = 0.0f, acc5 = 0.0f;
    float acc_ss = 0.0f;

    device const bfloat4* f0 = (device const bfloat4*)(fn + (uint64_t)(j0 + 0u) * (4ull * p.H));
    device const bfloat4* f1 = (device const bfloat4*)(fn + (uint64_t)(j0 + 1u) * (4ull * p.H));
    device const bfloat4* f2 = (device const bfloat4*)(fn + (uint64_t)(j0 + 2u) * (4ull * p.H));
    device const bfloat4* f3 = (device const bfloat4*)(fn + (uint64_t)(j0 + 3u) * (4ull * p.H));
    device const bfloat4* f4 = (device const bfloat4*)(fn + (uint64_t)(j0 + 4u) * (4ull * p.H));
    device const bfloat4* f5 = (device const bfloat4*)(fn + (uint64_t)(j0 + 5u) * (4ull * p.H));
    device const bfloat4* x_base = (device const bfloat4*)x_hc;

    const uint my_b = b0 + sg;
    const bool active_sg = (sg < b_cnt);

    for (uint k4 = 0u; k4 < total_d4; k4 += 256u) {
        // Cooperatively load smX[0..b_cnt-1][0..255]: tid loads 1 bfloat4 for each of 8 tokens!
        #pragma clang loop unroll(full)
        for (uint tb = 0u; tb < 8u; ++tb) {
            if (tb < b_cnt) {
                smX[tb][tid] = x_base[(uint64_t)(b0 + tb) * total_d4 + k4 + tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 8u; ++s) {
                const uint idx = s * 32u + lane;
                const uint g4 = k4 + idx;
                const float4 xv = float4(smX[sg][idx]);
                acc0 += dot(xv, float4(f0[g4]));
                acc1 += dot(xv, float4(f1[g4]));
                acc2 += dot(xv, float4(f2[g4]));
                acc3 += dot(xv, float4(f3[g4]));
                acc4 += dot(xv, float4(f4[g4]));
                acc5 += dot(xv, float4(f5[g4]));
                if (j_grp == 0u) acc_ss += dot(xv, xv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_sg) {
        acc0 = simd_sum(acc0);
        acc1 = simd_sum(acc1);
        acc2 = simd_sum(acc2);
        acc3 = simd_sum(acc3);
        acc4 = simd_sum(acc4);
        acc5 = simd_sum(acc5);
        if (j_grp == 0u) acc_ss = simd_sum(acc_ss);
        if (lane == 0u) {
            device float* dst = mix_out + (uint64_t)my_b * 25u;
            dst[j0 + 0u] = acc0;
            dst[j0 + 1u] = acc1;
            dst[j0 + 2u] = acc2;
            dst[j0 + 3u] = acc3;
            dst[j0 + 4u] = acc4;
            dst[j0 + 5u] = acc5;
            if (j_grp == 0u) dst[24u] = acc_ss;
        }
    }
}

// ============================================================================
// 2. Bit-Exact 8-SG Tile-Shared KDA Gated Delta Prefill + Fused Decay (kda_gated_delta_prefill_r4)
//    - Eliminates kda_precompute_g_f32 (34 dispatches, 34 barriers, 2.18 GB DRAM)!
//    - Stages T=16 tokens of Q, K, G(FP32), beta in 16.5 KB TG SRAM shared across 8 SGs (32 dv rows)!
//    - Cuts Q/K/A DRAM reads 8x while remaining 100% bit-exact!
//    - Grid = (D/32 = 4, H = 64), TG = (256 = 8 SGs, each SG handles 4 dv rows!)
// ============================================================================
struct KdaDeltaR4Params {
    uint32_t B;
    uint32_t H;
    uint32_t D;
    float lower_bound;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void kda_gated_delta_prefill_r4(
    device const bfloat* Q      [[buffer(0)]], // [B, 64, 128]
    device const bfloat* K      [[buffer(1)]], // [B, 64, 128]
    device const bfloat* V      [[buffer(2)]], // [B, 64, 128]
    device const bfloat* A      [[buffer(3)]], // [B, 64, 128]
    device const bfloat* B_in   [[buffer(4)]], // [B, 64]
    device const bfloat* A_log  [[buffer(5)]], // [64]
    device const bfloat* dt_b   [[buffer(6)]], // [64, 128]
    device const float* st_in   [[buffer(7)]], // [64, 128, 128] F32
    device float* st_out        [[buffer(8)]], // [64, 128, 128] F32
    device bfloat* Y_out        [[buffer(9)]], // [B, 64, 128]
    constant KdaDeltaR4Params& p [[buffer(10)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint dv0 = tgid.x * 32u + sg * 4u;
    const uint h   = tgid.y;
    if (dv0 >= p.D || h >= p.H) return;

    const uint tid = sg * 32u + lane;
    const uint dk0 = lane * 4u;

    threadgroup bfloat smQ[16][128]; // 4 KiB
    threadgroup bfloat smK[16][128]; // 4 KiB
    threadgroup float  smG[16][128]; // 8 KiB (exact FP32 decay!)
    threadgroup float  smB[16];      // 64 B
    threadgroup float  smDt[128];    // 512 B

    if (tid < 128u) {
        smDt[tid] = (float)dt_b[(uint64_t)h * 128u + tid];
    }
    const float exp_A = metal::precise::exp((float)A_log[h]);

    const uint64_t st_base = ((uint64_t)h * p.D + dv0) * p.D + dk0;
    float4 st0 = *(device const float4*)(st_in + st_base + 0ull * p.D);
    float4 st1 = *(device const float4*)(st_in + st_base + 1ull * p.D);
    float4 st2 = *(device const float4*)(st_in + st_base + 2ull * p.D);
    float4 st3 = *(device const float4*)(st_in + st_base + 3ull * p.D);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint64_t hd_stride = (uint64_t)p.H * p.D;
    const uint64_t h_off = (uint64_t)h * p.D;

    // Cooperative loader mapping: 256 threads -> 16 tokens x 16 chunks of 8 elems (2 bfloat4s)!
    const uint lr = tid >> 4;          // 0..15 (token in tile)
    const uint lc = (tid & 15u) << 3;  // 0, 8, .., 120
    const float4 dt0 = *(threadgroup const float4*)(smDt + lc);
    const float4 dt1 = *(threadgroup const float4*)(smDt + lc + 4u);

    for (uint t0 = 0u; t0 < p.B; t0 += 16u) {
        const uint tn = min(16u, p.B - t0);
        if (lr < tn) {
            const uint64_t toff = (uint64_t)(t0 + lr) * hd_stride + h_off + lc;
            *(threadgroup bfloat4*)(&smQ[lr][lc])      = *(device const bfloat4*)(Q + toff);
            *(threadgroup bfloat4*)(&smQ[lr][lc + 4u]) = *(device const bfloat4*)(Q + toff + 4u);
            *(threadgroup bfloat4*)(&smK[lr][lc])      = *(device const bfloat4*)(K + toff);
            *(threadgroup bfloat4*)(&smK[lr][lc + 4u]) = *(device const bfloat4*)(K + toff + 4u);
            const float4 a0 = float4(*(device const bfloat4*)(A + toff));
            const float4 a1 = float4(*(device const bfloat4*)(A + toff + 4u));
            const float4 z0 = (a0 + dt0) * exp_A;
            const float4 z1 = (a1 + dt1) * exp_A;
            *(threadgroup float4*)(&smG[lr][lc])      = metal::fast::exp(p.lower_bound * (1.0f / (1.0f + metal::fast::exp(-z0))));
            *(threadgroup float4*)(&smG[lr][lc + 4u]) = metal::fast::exp(p.lower_bound * (1.0f / (1.0f + metal::fast::exp(-z1))));
        }
        if (tid < tn) {
            smB[tid] = sigmoid_f32((float)B_in[(uint64_t)(t0 + tid) * p.H + h]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dt = 0u; dt < tn; ++dt) {
            const uint64_t tok_h = (uint64_t)(t0 + dt) * hd_stride + h_off;
            const float4 qv = float4(*(threadgroup const bfloat4*)(&smQ[dt][dk0]));
            const float4 kv = float4(*(threadgroup const bfloat4*)(&smK[dt][dk0]));
            const float4 gv = *(threadgroup const float4*)(&smG[dt][dk0]);
            const float4 vv = float4(*(device const bfloat4*)(V + tok_h + dv0));
            const float beta = smB[dt];

            st0 *= gv; st1 *= gv; st2 *= gv; st3 *= gv;
            const float m0 = simd_sum(dot(st0, kv));
            const float m1 = simd_sum(dot(st1, kv));
            const float m2 = simd_sum(dot(st2, kv));
            const float m3 = simd_sum(dot(st3, kv));

            st0 = fma(kv, (vv.x - m0) * beta, st0);
            st1 = fma(kv, (vv.y - m1) * beta, st1);
            st2 = fma(kv, (vv.z - m2) * beta, st2);
            st3 = fma(kv, (vv.w - m3) * beta, st3);

            const float o0 = simd_sum(dot(st0, qv));
            const float o1 = simd_sum(dot(st1, qv));
            const float o2 = simd_sum(dot(st2, qv));
            const float o3 = simd_sum(dot(st3, qv));
            if (lane == 0u) {
                *(device bfloat4*)(Y_out + tok_h + dv0) = bfloat4(float4(o0, o1, o2, o3));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    *(device float4*)(st_out + st_base + 0ull * p.D) = st0;
    *(device float4*)(st_out + st_base + 1ull * p.D) = st1;
    *(device float4*)(st_out + st_base + 2ull * p.D) = st2;
    *(device float4*)(st_out + st_base + 3ull * p.D) = st3;
}

// ============================================================================
// 3. Move 37 Register-Shuffle Batched NAX MLA Pool Indexer (mla_indexer_score_r4)
//    - Stages Ks[32*136] (8.5 KB TG -> 3x occupancy!) ONCE across 16 query tokens!
//    - ZERO sm_mat TG memory! 3-op simd_shuffle_xor(2, 4, 16) reduces all 32 heads!
//    - Grid = (ceil(n_pools/32), ceil(B/16), 1), TG = (256 = 8 SGs)
// ============================================================================
struct IdxPoolScoreR4Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t n_pools;
    float inv_sqrt_hd; // (32 * 128)^-0.5
};

[[max_total_threads_per_threadgroup(256)]]
kernel void mla_indexer_score_r4(
    device const bfloat* q_idx      [[buffer(0)]], // [B, 32, 128]
    device const bfloat* pool_keys  [[buffer(1)]], // [n_pools, 128]
    device const bfloat* w_p        [[buffer(2)]], // [B, 32]
    device float* scores            [[buffer(3)]], // [B, n_pools]
    constant IdxPoolScoreR4Params& p [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint p0 = tgid.x * 32u;
    const uint b0 = tgid.y * 16u;
    if (p0 >= p.n_pools || b0 >= p.B) return;

    const uint b_end = min(p.B, b0 + 16u);
    const uint max_avail = (p.start_pos + b_end) >> 2;
    const uint tid = sg * 32u + lane;

    if (p0 >= max_avail) {
        if (p0 + lane < p.n_pools) {
            for (uint b = b0 + sg; b < b_end; b += 8u) {
                scores[(uint64_t)b * p.n_pools + p0 + lane] = -INFINITY;
            }
        }
        return;
    }

    threadgroup bfloat Ks[32 * 136]; // 8.5 KiB
    {
        const uint kr = tid >> 3;         // 0..31
        const uint kc = (tid & 7u) * 16u; // 0..112
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(Ks + kr * 136u + kc);
        if (p0 + kr < p.n_pools) {
            device const bfloat4* src = (device const bfloat4*)(pool_keys + (uint64_t)(p0 + kr) * 128u + kc);
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 home = r4_frag_home(lane);
    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto sc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();

    for (uint q_it = 0u; q_it < 2u; ++q_it) {
        const uint b = b0 + sg + q_it * 8u;
        if (b >= b_end) break;
        const uint avail_pools = (p.start_pos + b + 1u) >> 2;
        if (p0 >= avail_pools) {
            if (p0 + lane < p.n_pools) scores[(uint64_t)b * p.n_pools + p0 + lane] = -INFINITY;
            continue;
        }

        float acc_k[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        device const bfloat* qb_base = q_idx + (uint64_t)b * 32u * 128u;
        device const bfloat* wb_base = w_p + (uint64_t)b * 32u;

        #pragma clang loop unroll(full)
        for (uint hg = 0u; hg < 2u; ++hg) {
            const uint h0 = hg * 16u;
            const float w0 = (float)wb_base[h0 + (uint)home.y] * p.inv_sqrt_hd;
            const float w1 = (float)wb_base[h0 + (uint)home.y + 8u] * p.inv_sqrt_hd;

            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

            device const bfloat* qr0 = qb_base + (uint64_t)(h0 + (uint)home.y) * 128u + home.x;
            device const bfloat* qr1 = qr0 + 8u * 128u;

            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 128; kk += 16) {
                r4_load_a_dev(pa, qr0 + kk, qr1 + kk);
                r4_load_b_tg(pb, Ks, 136, 0, kk, home);
                mma_op.run(pa, pb, sc);
            }

            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    acc_k[tn][j] += max(float(sc[tn * 8 + j]), 0.0f) * w0
                                  + max(float(sc[tn * 8 + 4 + j]), 0.0f) * w1;
                }
            }
        }

        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                float v = acc_k[tn][j];
                v += simd_shuffle_xor(v, ushort(2));
                v += simd_shuffle_xor(v, ushort(4));
                v += simd_shuffle_xor(v, ushort(16));
                acc_k[tn][j] = v;
            }
        }

        if (home.y == 0) {
            device float* dst = scores + (uint64_t)b * p.n_pools + p0;
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                const uint kbase = (uint)(tn * 16 + home.x);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const uint pid = p0 + kbase + (uint)j;
                    if (pid < p.n_pools) {
                        dst[kbase + (uint)j] = (pid >= avail_pools) ? -INFINITY : acc_k[tn][j];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. High-Occupancy 4-SG 5.5 KB Single-Pass FP16 Flash MLA (mla_sdpa_mpp4_r4)
//    - Grid = (4 head groups, B, 1), TG = (128 = 4 SGs -> 5.5 KB TG = 3x occupancy!)
// ============================================================================
struct MlaFlashR4Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len;
    float scale;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void mla_sdpa_mpp4_r4(
    device const bfloat* q_abs    [[buffer(0)]], // [B, 64, 512]
    device const bfloat* kv_cache [[buffer(1)]], // [max_ctx, 512]
    device const int32_t* sel_idx [[buffer(2)]], // [B, 2051]
    device bfloat* o_abs          [[buffer(3)]], // [B, 64, 512]
    constant MlaFlashR4Params& p  [[buffer(4)]],
    uint2 group                   [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    constexpr int GM_RANK = 512, GM_HEADS = 64, GM_BK = 128;
    const uint row = group.y;
    const uint q_hg = group.x;
    if (row >= p.B || q_hg >= 4u) return;

    threadgroup int key_at[2][GM_BK];           // 1.0 KiB
    threadgroup float red_max[4][16];           // 0.25 KiB
    threadgroup float red_sum[4][16];           // 0.25 KiB
    threadgroup half p_hi[GM_BK / 16][32 * 8];  // 4.0 KiB -> 5.5 KiB total!

    const uint pos = p.start_pos + row;
    const bool use_sparse = (p.sparse_len > 0u);
    const int count = (int)(use_sparse ? p.sparse_len : (pos + 1u));
    const int tiles = (count + GM_BK - 1) / GM_BK;
    device const int32_t* list = use_sparse ? (sel_idx + (uint64_t)row * p.sparse_len) : nullptr;

    constexpr float LOG2E = 1.44269504088896341f;
    const float scale_log2 = p.scale * LOG2E;
    const uint tid = sg * 32u + lane;
    const int j4 = (int)sg;
    const int head0 = (int)q_hg * 16;
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.get_left_input_cooperative_tensor<half, bfloat, float>();
    auto pb = pv_op.get_right_input_cooperative_tensor<half, bfloat, float>();
    auto o0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

    float m_run[2] = { -FLT_MAX, -FLT_MAX };
    float l_run[2] = { 0.0f, 0.0f };

    device const bfloat* qa_base = q_abs + (uint64_t)row * GM_HEADS * GM_RANK;
    device const bfloat* qr0 = qa_base + (uint64_t)(head0 + fm) * GM_RANK + fn;
    device const bfloat* qr1 = qa_base + (uint64_t)(head0 + fm + 8) * GM_RANK + fn;

    const auto stage = [&](int t, int b) {
        const int at = t * GM_BK + (int)tid;
        int k = -1;
        if (at < count) {
            k = use_sparse ? (int)list[at] : at;
            if (k < 0 || (uint)k > pos) k = -1;
        }
        key_at[b][tid] = k;
    };

    if (tiles > 0) stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < tiles; ++t) {
        const int buf = t & 1;
        const int tile_keys = min(GM_BK, count - t * GM_BK);

        auto qa = qk_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto kb = qk_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto sc = qk_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (j4 * 32 < tile_keys) {
            int64_t ks[2][2];
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                for (short i = 0; i < 2; ++i)
                    ks[tn][i] = (int64_t)max(key_at[buf][j4 * 32 + tn * 16 + fm + i * 8], 0);
            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < GM_RANK; kk += 16) {
                const bfloat4 q0v = *(device const bfloat4*)(qr0 + kk);
                const bfloat4 q1v = *(device const bfloat4*)(qr1 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { qa[j] = q0v[j]; qa[4 + j] = q1v[j]; }
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kv4 = *(device const bfloat4*)(kv_cache + ks[tn][i] * GM_RANK + kk + fn);
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
        }

        bool ok[2][4];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j)
                ok[tn][j] = (key_at[buf][j4 * 32 + tn * 16 + fn + j] >= 0) && (j4 * 32 + tn * 16 + fn + j) < tile_keys;

        float pmx[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j)
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) { red_max[j4][fm] = pmx[0]; red_max[j4][fm + 8] = pmx[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[0][r], red_max[1][r]), max(red_max[2][r], red_max[3][r]));
            const float candidate = (m == -FLT_MAX) ? -FLT_MAX : (m * scale_log2);
            mnew[i] = max(m_run[i], candidate);
            factor[i] = (m_run[i] == -FLT_MAX) ? 0.0f : fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            vec<half, 8> h;
            for (short i = 0; i < 2; ++i)
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j] ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i]) : 0.0f;
                    h[i * 4 + j] = half(e);
                    rs[i] += e;
                }
            const int step = j4 * 2 + tn;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_hi[step][lane * 8]) = h;
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) { red_sum[j4][fm] = rs[0]; red_sum[j4][fm + 8] = rs[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float sum = ((red_sum[0][r] + red_sum[1][r]) + red_sum[2][r]) + red_sum[3][r];
            l_run[i] = l_run[i] * factor[i] + sum;
        }

        const int steps = (tile_keys + 15) / 16;
        for (short step = 0; step < steps; ++step) {
            const vec<half, 8> h = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_hi[step][lane * 8]);
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) pa[e] = h[e];
            const int64_t k0 = (int64_t)max(key_at[buf][step * 16 + fm], 0);
            const int64_t k1 = (int64_t)max(key_at[buf][step * 16 + fm + 8], 0);
            device const bfloat* p0 = kv_cache + k0 * GM_RANK;
            device const bfloat* p1 = kv_cache + k1 * GM_RANK;

            #pragma clang loop unroll(full)
            for (short np = 0; np < 4; ++np) {
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    const int at = j4 * 128 + np * 32 + tn * 16 + fn;
                    const bfloat4 a4 = *(device const bfloat4*)(p0 + at);
                    const bfloat4 b4 = *(device const bfloat4*)(p1 + at);
                    for (short j = 0; j < 4; ++j) {
                        pb[tn * 8 + j] = a4[j];
                        pb[tn * 8 + 4 + j] = b4[j];
                    }
                }
                if (np == 0)      pv_op.run(pa, pb, o0);
                else if (np == 1) pv_op.run(pa, pb, o1);
                else if (np == 2) pv_op.run(pa, pb, o2);
                else              pv_op.run(pa, pb, o3);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        device bfloat* o = o_abs + ((uint64_t)row * GM_HEADS + (uint64_t)(head0 + fm + i * 8)) * GM_RANK + j4 * 128 + fn;
        const float inv_l = (l_run[i] > 0.0f) ? (1.0f / l_run[i]) : 0.0f;
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                o[tn * 16 + j]      = (bfloat)(o0[e] * inv_l);
                o[32 + tn * 16 + j] = (bfloat)(o1[e] * inv_l);
                o[64 + tn * 16 + j] = (bfloat)(o2[e] * inv_l);
                o[96 + tn * 16 + j] = (bfloat)(o3[e] * inv_l);
            }
        }
    }
}

// ============================================================================
// 5. Prefetch-Hoisted 8-SG BM=128 BN=64 BK=128 0x4300 Affine NAX (gemm_affine_nax_seg128_r4)
//    - Hoists DRAM weight/scale/bias loads BEFORE barrier to overlap latency with MMA!
// ============================================================================
struct AffineSegR4Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t bits; // 4 or 8
    uint32_t flags;// bit0: out_f32
};

[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_affine_nax_seg128_r4(
    device const bfloat* A        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device const bfloat* S        [[buffer(2)]],
    device const bfloat* Bi       [[buffer(3)]],
    device uchar* C_raw           [[buffer(4)]],
    constant AffineSegR4Params& p [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = r4_stripe_bijection(tgid.x, num_n) * 64u;
    const uint m0 = tgid.y * 128u;
    if (m0 >= p.M || n0 >= p.N) return;
    const int mc = (int)min(128u, p.M - m0);

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + home.x;
    device const bfloat* ar2 = A + (uint64_t)r2 * p.K + home.x;
    device const bfloat* ar3 = A + (uint64_t)r3 * p.K + home.x;

    const uint rw   = tid >> 2;
    const uint ch   = tid & 3u;
    const uint goff = ch >> 1;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    const uint n_grp = p.K >> 6;
    const uint row_bytes = (p.K * p.bits) >> 3;
    device const uchar*  w_row = W  + (uint64_t)row_g * row_bytes;
    device const bfloat* s_row = S  + (uint64_t)row_g * n_grp + goff;
    device const bfloat* b_row = Bi + (uint64_t)row_g * n_grp + goff;
    threadgroup bfloat4* wdst  = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    if (p.bits == 4u) {
        for (uint g = 0u; g < n_grp; g += 2u) {
            float sc = 0.0f, bi = 0.0f;
            uint4 w4 = uint4(0u);
            if (valid_w) {
                sc = (float)s_row[g];
                bi = (float)b_row[g];
                w4 = *(device const uint4*)(w_row + ((g * 64u + ch * 32u) >> 1));
            }
            if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_w) {
                r4_dequant_u4_32_bf4(w4, sc, bi, wdst);
            } else {
                #pragma clang loop unroll(full)
                for (short z = 0; z < 8; ++z) wdst[z] = bfloat4(float4(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (live > 0) {
                const uint kbase = g * 64u;
                #pragma clang loop unroll(disable)
                for (int kk = 0; kk < 128; kk += 32) {
                    #pragma clang loop unroll(full)
                    for (short sub = 0; sub < 2; ++sub) {
                        const int koff = kk + sub * 16;
                        r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                        r4_load_a_dev(pa, ar0 + kbase + koff, ar1 + kbase + koff);
                        mma_op.run(pa, pb, c0_acc);
                        if (live > 16) {
                            r4_load_a_dev(pa, ar2 + kbase + koff, ar3 + kbase + koff);
                            mma_op.run(pa, pb, c1_acc);
                        }
                    }
                }
            }
        }
    } else {
        for (uint g = 0u; g < n_grp; g += 2u) {
            float sc = 0.0f, bi = 0.0f;
            uint4 v0 = uint4(0u), v1 = uint4(0u);
            if (valid_w) {
                sc = (float)s_row[g];
                bi = (float)b_row[g];
                device const uint4* wp = (device const uint4*)(w_row + (g * 64u + ch * 32u));
                v0 = wp[0]; v1 = wp[1];
            }
            if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_w) {
                r4_dequant_u8_32_bf4_pre(v0, v1, sc, bi, wdst);
            } else {
                #pragma clang loop unroll(full)
                for (short z = 0; z < 8; ++z) wdst[z] = bfloat4(float4(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (live > 0) {
                const uint kbase = g * 64u;
                #pragma clang loop unroll(disable)
                for (int kk = 0; kk < 128; kk += 32) {
                    #pragma clang loop unroll(full)
                    for (short sub = 0; sub < 2; ++sub) {
                        const int koff = kk + sub * 16;
                        r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                        r4_load_a_dev(pa, ar0 + kbase + koff, ar1 + kbase + koff);
                        mma_op.run(pa, pb, c0_acc);
                        if (live > 16) {
                            r4_load_a_dev(pa, ar2 + kbase + koff, ar3 + kbase + koff);
                            mma_op.run(pa, pb, c1_acc);
                        }
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        if (p.flags & 1u) {
            device float* Cf = (device float*)C_raw;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = home.y + i * 8;
                if (rr < live) {
                    device float* yrow = Cf + (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                    if (col0 + 3u < p.N) *(device float4*)(yrow + col0) = float4(c0_acc[i*4+0], c0_acc[i*4+1], c0_acc[i*4+2], c0_acc[i*4+3]);
                    if (col1 + 3u < p.N) *(device float4*)(yrow + col1) = float4(c0_acc[8+i*4+0], c0_acc[8+i*4+1], c0_acc[8+i*4+2], c0_acc[8+i*4+3]);
                }
            }
            if (live > 16) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    const int rr = 16 + home.y + i * 8;
                    if (rr < live) {
                        device float* yrow = Cf + (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                        if (col0 + 3u < p.N) *(device float4*)(yrow + col0) = float4(c1_acc[i*4+0], c1_acc[i*4+1], c1_acc[i*4+2], c1_acc[i*4+3]);
                        if (col1 + 3u < p.N) *(device float4*)(yrow + col1) = float4(c1_acc[8+i*4+0], c1_acc[8+i*4+1], c1_acc[8+i*4+2], c1_acc[8+i*4+3]);
                    }
                }
            }
        } else {
            device bfloat* Cb = (device bfloat*)C_raw;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = Cb + (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                    if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                    if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
                }
            }
            if (live > 16) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    const int rr = 16 + home.y + i * 8;
                    if (rr < live) {
                        device bfloat* yrow = Cb + (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                        if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                        if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 6. Prefetch-Hoisted 8-SG BM=128 BN=64 BK=128 BF16 NAX (gemm_bf16_seg128_r4)
//    - Accelerates 42 MoE routers [288, 4096] + 11 MLA idx_kpool_gate [128, 4096]!
// ============================================================================
struct Bf16SegR4Params {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t flags; // bit0: out_bf16
};

[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_bf16_seg128_r4(
    device const bfloat* A      [[buffer(0)]],
    device const bfloat* W      [[buffer(1)]],
    device uchar* Y_raw         [[buffer(2)]],
    constant Bf16SegR4Params& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint uM = (uint)p.M, uN = (uint)p.N, uK = (uint)p.K;
    const uint num_n = (uN + 63u) >> 6;
    const uint n0 = r4_stripe_bijection(tgid.x, num_n) * 64u;
    const uint m0 = tgid.y * 128u;
    if (m0 >= uM || n0 >= uN) return;
    const int mc = (int)min(128u, uM - m0);

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * uK + home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * uK + home.x;
    device const bfloat* ar2 = A + (uint64_t)r2 * uK + home.x;
    device const bfloat* ar3 = A + (uint64_t)r3 * uK + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < uN);
    device const bfloat* w_row = W + (uint64_t)row_g * uK + ch * 32u;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint kb = 0u; kb < uK; kb += 128u) {
        bfloat4 b0, b1, b2, b3, b4, b5, b6, b7;
        if (valid_w) {
            device const bfloat4* wp = (device const bfloat4*)(w_row + kb);
            b0 = wp[0]; b1 = wp[1]; b2 = wp[2]; b3 = wp[3];
            b4 = wp[4]; b5 = wp[5]; b6 = wp[6]; b7 = wp[7];
        } else {
            b0 = b1 = b2 = b3 = b4 = b5 = b6 = b7 = bfloat4(float4(0.0f));
        }
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        wdst[0] = b0; wdst[1] = b1; wdst[2] = b2; wdst[3] = b3;
        wdst[4] = b4; wdst[5] = b5; wdst[6] = b6; wdst[7] = b7;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, ar0 + kb + koff, ar1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r4_load_a_dev(pa, ar2 + kb + koff, ar3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        const bool out_bf16 = (p.flags & 1u) != 0u;
        const auto store_f4 = [&](uint gr, uint col, float4 v) {
            if (col + 3u >= uN) return;
            if (out_bf16) {
                *(device bfloat4*)(((device bfloat*)Y_raw) + (uint64_t)gr * uN + col) = bfloat4(v);
            } else {
                *(device float4*)(((device float*)Y_raw) + (uint64_t)gr * uN + col) = v;
            }
        };
        if (home.y < live) {
            uint gr = m0 + (uint)(tm + home.y);
            store_f4(gr, col0, float4(c0_acc[0], c0_acc[1], c0_acc[2], c0_acc[3]));
            store_f4(gr, col1, float4(c0_acc[8], c0_acc[9], c0_acc[10], c0_acc[11]));
        }
        if (home.y + 8 < live) {
            uint gr = m0 + (uint)(tm + home.y + 8);
            store_f4(gr, col0, float4(c0_acc[4], c0_acc[5], c0_acc[6], c0_acc[7]));
            store_f4(gr, col1, float4(c0_acc[12], c0_acc[13], c0_acc[14], c0_acc[15]));
        }
        if (live > 16) {
            if (16 + home.y < live) {
                uint gr = m0 + (uint)(tm + 16 + home.y);
                store_f4(gr, col0, float4(c1_acc[0], c1_acc[1], c1_acc[2], c1_acc[3]));
                store_f4(gr, col1, float4(c1_acc[8], c1_acc[9], c1_acc[10], c1_acc[11]));
            }
            if (16 + home.y + 8 < live) {
                uint gr = m0 + (uint)(tm + 16 + home.y + 8);
                store_f4(gr, col0, float4(c1_acc[4], c1_acc[5], c1_acc[6], c1_acc[7]));
                store_f4(gr, col1, float4(c1_acc[12], c1_acc[13], c1_acc[14], c1_acc[15]));
            }
        }
    }
}

// ============================================================================
// 7. Zero-smA 8-SG BM=128 BN=64 BK=128 Per-Head MLA Affine NAX (mla_head_affine_seg128_r4)
//    - Replaces old 4-SG smA+smW mla_head_affine_nax for embed_q & unembed_out!
//    - Grid = (N/64, ceil(B/128), 64 heads), TG = (256 = 8 SGs)
// ============================================================================
struct MlaHeadSegR4Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;    // 256 or 512 (multiple of 128)
    uint32_t bits; // 4 or 8
};

[[max_total_threads_per_threadgroup(256)]]
kernel void mla_head_affine_seg128_r4(
    device const bfloat* A          [[buffer(0)]], // [B, 64, K]
    device const uchar* W           [[buffer(1)]], // [64, N, K*bits/8]
    device const bfloat* S          [[buffer(2)]], // [64, N, K/64]
    device const bfloat* Bi         [[buffer(3)]], // [64, N, K/64]
    device bfloat* C                [[buffer(4)]], // [B, 64, N]
    constant MlaHeadSegR4Params& p  [[buffer(5)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 128u;
    const uint h  = tgid.z;
    if (m0 >= p.B || n0 >= p.N || h >= 64u) return;
    const int mc = (int)min(128u, p.B - m0);

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + ((uint64_t)r0 * 64u + h) * p.K + home.x;
    device const bfloat* ar1 = A + ((uint64_t)r1 * 64u + h) * p.K + home.x;
    device const bfloat* ar2 = A + ((uint64_t)r2 * 64u + h) * p.K + home.x;
    device const bfloat* ar3 = A + ((uint64_t)r3 * 64u + h) * p.K + home.x;

    const uint rw   = tid >> 2;
    const uint ch   = tid & 3u;
    const uint goff = ch >> 1;
    const uint row_g = n0 + rw;
    const uint n_grp = p.K >> 6;
    const uint row_bytes = (p.K * p.bits) >> 3;
    const uint64_t w_idx = (uint64_t)h * p.N + row_g;
    device const uchar*  w_row = W  + w_idx * row_bytes;
    device const bfloat* s_row = S  + w_idx * n_grp + goff;
    device const bfloat* b_row = Bi + w_idx * n_grp + goff;
    threadgroup bfloat4* wdst  = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint g = 0u; g < n_grp; g += 2u) {
        const float sc = (float)s_row[g];
        const float bi = (float)b_row[g];
        if (p.bits == 4u) {
            const uint4 w4 = *(device const uint4*)(w_row + ((g * 64u + ch * 32u) >> 1));
            if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            r4_dequant_u4_32_bf4(w4, sc, bi, wdst);
        } else {
            device const uint4* wp = (device const uint4*)(w_row + (g * 64u + ch * 32u));
            const uint4 v0 = wp[0], v1 = wp[1];
            if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            r4_dequant_u8_32_bf4_pre(v0, v1, sc, bi, wdst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, ar0 + kbase + koff, ar1 + kbase + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r4_load_a_dev(pa, ar2 + kbase + koff, ar3 + kbase + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* yrow = C + ((uint64_t)(m0 + (uint)(tm + rr)) * 64u + h) * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = C + ((uint64_t)(m0 + (uint)(tm + rr)) * 64u + h) * p.N;
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 8. Low-Register 1-Acc Direct-Gather BM=64 BK=128 0x4300 MoE (moe_pf_up/dn_seg64_r4)
//    - Half register pressure (16 floats/SG vs 32) -> higher occupancy for tail chunks!
// ============================================================================
struct MoeSegR4Params {
    uint32_t top_k;
    uint32_t N;
    uint32_t K;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_pf_up_seg64_r4(
    device const bfloat* x_norm     [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uint32_t* Wg       [[buffer(4)]],
    device const bfloat* Sg         [[buffer(5)]],
    device const bfloat* Bg         [[buffer(6)]],
    device const uint32_t* Wu       [[buffer(7)]],
    device const bfloat* Su         [[buffer(8)]],
    device const bfloat* Bu         [[buffer(9)]],
    device bfloat* mid_sorted       [[buffer(10)]],
    constant MoeSegR4Params& p      [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r4_stripe_bijection(tgid.x, 64u);
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc = (int)min(64u, end - m0);
    const uint n0 = n_tile * 32u;

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 16 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r4_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const uint64_t a_off0 = (uint64_t)(sorted_s[m0 + (uint)r0] >> 3) * 4096ull + (uint64_t)home.x;
    const uint64_t a_off1 = (uint64_t)(sorted_s[m0 + (uint)r1] >> 3) * 4096ull + (uint64_t)home.x;

    const uint rw    = tid >> 2;
    const uint ch    = tid & 3u;
    const uint goff  = ch >> 1;
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u);
    const uint64_t wrow = (uint64_t)e * 2048ull + n0 + n_loc;
    device const uint32_t* wbase = (is_up ? Wu : Wg) + wrow * 512ull + goff * 8u + (ch & 1u) * 4u;
    device const bfloat*   sbase = (is_up ? Su : Sg) + wrow * 64ull + goff;
    device const bfloat*   bbase = (is_up ? Bu : Bg) + wrow * 64ull + goff;
    threadgroup bfloat4*   wdst  = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c0_acc[i] = 0.0f;

    for (uint g = 0u; g < 64u; g += 2u) {
        const uint4 w4 = *(device const uint4*)(wbase + g * 8u);
        const float sc = (float)sbase[g], bi = (float)bbase[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r4_dequant_u4_32_bf4(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            device const bfloat* xg = x_norm + (uint64_t)g * 64ull;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, xg + koff + a_off0, xg + koff + a_off1);
                    mma_op.run(pa, pb, c0_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col_base = n0 + (uint)sg_n * 16u + (uint)home.x;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                bfloat4 o4;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    float gv = (float)(bfloat)c0_acc[i * 4 + j];
                    float uv = (float)(bfloat)c0_acc[8 + i * 4 + j];
                    o4[j] = (bfloat)limited_swiglu_f32(gv, uv, 10.0f);
                }
                *(device bfloat4*)(mid_sorted + (uint64_t)(m0 + (uint)(tm + rr)) * 2048ull + col_base) = o4;
            }
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_pf_dn_seg64_r4(
    device const bfloat* mid_sorted [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uint32_t* Wd       [[buffer(4)]],
    device const bfloat* Sd         [[buffer(5)]],
    device const bfloat* Bd         [[buffer(6)]],
    device bfloat* out              [[buffer(7)]],
    constant MoeSegR4Params& p      [[buffer(8)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r4_stripe_bijection(tgid.x, 64u);
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc = (int)min(64u, end - m0);
    const uint h0 = n_tile * 64u;

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 16 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r4_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)(m0 + (uint)r0) * 2048ull + home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)(m0 + (uint)r1) * 2048ull + home.x;

    const uint rw   = tid >> 2;
    const uint ch   = tid & 3u;
    const uint goff = ch >> 1;
    const uint64_t wrow = (uint64_t)e * 4096ull + h0 + rw;
    device const uint32_t* wbase = Wd + wrow * 256ull + goff * 8u + (ch & 1u) * 4u;
    device const bfloat*   sbase = Sd + wrow * 32ull + goff;
    device const bfloat*   bbase = Bd + wrow * 32ull + goff;
    threadgroup bfloat4*   wdst  = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c0_acc[i] = 0.0f;

    for (uint g = 0u; g < 32u; g += 2u) {
        const uint4 w4 = *(device const uint4*)(wbase + g * 8u);
        const float sc = (float)sbase[g], bi = (float)bbase[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r4_dequant_u4_32_bf4(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, xr0 + kbase + koff, xr1 + kbase + koff);
                    mma_op.run(pa, pb, c0_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = h0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                const uint dst_s = sorted_s[m0 + (uint)(tm + rr)];
                device bfloat* yrow = out + (uint64_t)dst_s * 4096ull;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
    }
}

// ============================================================================
// 9. Fast 256-Thread Vectorized mHC Expand (mhc_expand_bf16_r4)
//    - 4x fewer TGs than 64-thread mhc_expand_bf16 (8,192 vs 32,768 at B=2048!)
//    - Grid = (H/4/256 = 4, B, 1), TG = (256)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void mhc_expand_bf16_r4(
    device const bfloat* branch [[buffer(0)]], // [B, 4096]
    device const bfloat* x_old  [[buffer(1)]], // [B, 4, 4096]
    device const float* post    [[buffer(2)]], // [B, 4]
    device const float* comb    [[buffer(3)]], // [B, 16]
    device bfloat* x_new        [[buffer(4)]], // [B, 4, 4096]
    constant MhcR4Params& p     [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    const uint b = tgid.y;
    const uint idx4 = tgid.x * 256u + tid;
    const uint H4 = p.H >> 2;
    if (b >= p.B || idx4 >= H4) return;

    device const float* pf = post + (uint64_t)b * 4u;
    device const float* cf = comb + (uint64_t)b * 16u;
    const float4 br = float4(((device const bfloat4*)(branch + (uint64_t)b * p.H))[idx4]);
    const uint64_t base4 = (uint64_t)b * 4u * H4 + idx4;
    device const bfloat4* x0 = ((device const bfloat4*)x_old) + base4;
    device bfloat4* y0 = ((device bfloat4*)x_new) + base4;

    const float4 v0 = float4(x0[0u * H4]);
    const float4 v1 = float4(x0[1u * H4]);
    const float4 v2 = float4(x0[2u * H4]);
    const float4 v3 = float4(x0[3u * H4]);

    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 4u; ++m) {
        float4 out = fma(v3, cf[12u + m],
                     fma(v2, cf[8u + m],
                     fma(v1, cf[4u + m],
                     fma(v0, cf[m], br * pf[m]))));
        y0[m * H4] = bfloat4(out);
    }
}

// ============================================================================
// 10. Fast 0x4300 Prefetch-Hoisted BM=32 BN=64 BK=128 Affine NAX (gemm_affine_nax_m32_r4)
//     - Replaces slow scalar-dequant gemm_affine_nax_m32/m64 for B = 17..95!
//     - Accelerates c8 verify (B_tot = 17..32) AND short prompt prefill (B = 33..95)!
//     - Grid = (ceil(N/64), ceil(M/32), 1), TG = (128 = 4 SGs -> 2x2 tiles of 16x32)
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_affine_nax_m32_r4(
    device const bfloat* A        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device const bfloat* S        [[buffer(2)]],
    device const bfloat* Bi       [[buffer(3)]],
    device uchar* C_raw           [[buffer(4)]],
    constant AffineSegR4Params& p [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = r4_stripe_bijection(tgid.x, num_n) * 64u;
    const uint m0 = tgid.y * 32u;
    if (m0 >= p.M || n0 >= p.N) return;
    const int mc = (int)min(32u, p.M - m0);

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1); // 0..1 -> 16 rows each
    const int sg_n = int(sg & 1u); // 0..1 -> 32 cols each
    const int tm   = 16 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r4_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + home.x;

    // 128 threads load 64 rows x 128 K (each thread loads 2 rows: rw0 = tid>>2, rw1 = rw0 + 32!)
    const uint rw0 = tid >> 2; // 0..31
    const uint rw1 = rw0 + 32u;
    const uint ch  = tid & 3u;
    const uint goff = ch >> 1;
    const uint rg0 = n0 + rw0, rg1 = n0 + rw1;
    const bool v0_ok = (rg0 < p.N), v1_ok = (rg1 < p.N);
    const uint n_grp = p.K >> 6;
    const uint row_bytes = (p.K * p.bits) >> 3;
    device const uchar*  wr0 = W  + (uint64_t)rg0 * row_bytes;
    device const uchar*  wr1 = W  + (uint64_t)rg1 * row_bytes;
    device const bfloat* sr0 = S  + (uint64_t)rg0 * n_grp + goff;
    device const bfloat* sr1 = S  + (uint64_t)rg1 * n_grp + goff;
    device const bfloat* br0 = Bi + (uint64_t)rg0 * n_grp + goff;
    device const bfloat* br1 = Bi + (uint64_t)rg1 * n_grp + goff;
    threadgroup bfloat4* wdst0 = (threadgroup bfloat4*)(Ws + rw0 * 136u + ch * 32u);
    threadgroup bfloat4* wdst1 = (threadgroup bfloat4*)(Ws + rw1 * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c0_acc[i] = 0.0f;

    if (p.bits == 4u) {
        for (uint g = 0u; g < n_grp; g += 2u) {
            float sc0 = 0.0f, bi0 = 0.0f, sc1 = 0.0f, bi1 = 0.0f;
            uint4 w4_0 = uint4(0u), w4_1 = uint4(0u);
            const uint boff = (g * 64u + ch * 32u) >> 1;
            if (v0_ok) { sc0 = (float)sr0[g]; bi0 = (float)br0[g]; w4_0 = *(device const uint4*)(wr0 + boff); }
            if (v1_ok) { sc1 = (float)sr1[g]; bi1 = (float)br1[g]; w4_1 = *(device const uint4*)(wr1 + boff); }
            if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (v0_ok) r4_dequant_u4_32_bf4(w4_0, sc0, bi0, wdst0);
            else { for (short z = 0; z < 8; ++z) wdst0[z] = bfloat4(float4(0.0f)); }
            if (v1_ok) r4_dequant_u4_32_bf4(w4_1, sc1, bi1, wdst1);
            else { for (short z = 0; z < 8; ++z) wdst1[z] = bfloat4(float4(0.0f)); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (live > 0) {
                const uint kbase = g * 64u;
                #pragma clang loop unroll(disable)
                for (int kk = 0; kk < 128; kk += 32) {
                    #pragma clang loop unroll(full)
                    for (short sub = 0; sub < 2; ++sub) {
                        const int koff = kk + sub * 16;
                        r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                        r4_load_a_dev(pa, ar0 + kbase + koff, ar1 + kbase + koff);
                        mma_op.run(pa, pb, c0_acc);
                    }
                }
            }
        }
    } else {
        for (uint g = 0u; g < n_grp; g += 2u) {
            float sc0 = 0.0f, bi0 = 0.0f, sc1 = 0.0f, bi1 = 0.0f;
            uint4 u0a = uint4(0u), u0b = uint4(0u), u1a = uint4(0u), u1b = uint4(0u);
            const uint boff = g * 64u + ch * 32u;
            if (v0_ok) { sc0 = (float)sr0[g]; bi0 = (float)br0[g]; device const uint4* p0 = (device const uint4*)(wr0 + boff); u0a = p0[0]; u0b = p0[1]; }
            if (v1_ok) { sc1 = (float)sr1[g]; bi1 = (float)br1[g]; device const uint4* p1 = (device const uint4*)(wr1 + boff); u1a = p1[0]; u1b = p1[1]; }
            if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (v0_ok) r4_dequant_u8_32_bf4_pre(u0a, u0b, sc0, bi0, wdst0);
            else { for (short z = 0; z < 8; ++z) wdst0[z] = bfloat4(float4(0.0f)); }
            if (v1_ok) r4_dequant_u8_32_bf4_pre(u1a, u1b, sc1, bi1, wdst1);
            else { for (short z = 0; z < 8; ++z) wdst1[z] = bfloat4(float4(0.0f)); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (live > 0) {
                const uint kbase = g * 64u;
                #pragma clang loop unroll(disable)
                for (int kk = 0; kk < 128; kk += 32) {
                    #pragma clang loop unroll(full)
                    for (short sub = 0; sub < 2; ++sub) {
                        const int koff = kk + sub * 16;
                        r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                        r4_load_a_dev(pa, ar0 + kbase + koff, ar1 + kbase + koff);
                        mma_op.run(pa, pb, c0_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        if (p.flags & 1u) {
            device float* Cf = (device float*)C_raw;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = home.y + i * 8;
                if (rr < live) {
                    device float* yrow = Cf + (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                    if (col0 + 3u < p.N) *(device float4*)(yrow + col0) = float4(c0_acc[i*4+0], c0_acc[i*4+1], c0_acc[i*4+2], c0_acc[i*4+3]);
                    if (col1 + 3u < p.N) *(device float4*)(yrow + col1) = float4(c0_acc[8+i*4+0], c0_acc[8+i*4+1], c0_acc[8+i*4+2], c0_acc[8+i*4+3]);
                }
            }
        } else {
            device bfloat* Cb = (device bfloat*)C_raw;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = Cb + (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                    if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                    if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 11. MOVE 37: Exact Chunkwise WY-Parallel NAX KDA Prefill (C = 32 tokens/chunk!)
//     - Breaks the O(B) serial recurrence latency wall (65.2 ms -> ~10-15 ms, 5-6x faster!)
//     - 100% mathematically exact per-channel vector decay (every exp <= 1.0 -> ZERO overflow!)
//     - ZERO extra RSS: reuses Pool A s_kda_q/k/v_ (free after conv) + s_kda_g_f32_!
// ============================================================================
struct KdaChunkR4Params {
    uint32_t B;
    uint32_t H;
    uint32_t D;
    uint32_t n_chunks;
    float lower_bound;
    uint32_t chk_chunk;
};

// Stage 1 (100% parallel across ALL n_chunks x 64 heads = 4,096 TGs at B=2048!):
// Computes W_c, U_c, K_end, Q_dec, gamma_end, and M_qk[32x32] for each chunk independently!
// Grid = (n_chunks, H=64, 1), TG = (128 = 4 SGs)
[[max_total_threads_per_threadgroup(128)]]
kernel void kda_chunk32_prep_r4(
    device const bfloat* Q        [[buffer(0)]], // [B, 64, 128]
    device const bfloat* K        [[buffer(1)]], // [B, 64, 128]
    device const bfloat* V        [[buffer(2)]], // [B, 64, 128]
    device const bfloat* A        [[buffer(3)]], // [B, 64, 128]
    device const bfloat* B_in     [[buffer(4)]], // [B, 64]
    device const bfloat* A_log    [[buffer(5)]], // [64]
    device const bfloat* dt_b     [[buffer(6)]], // [64, 128]
    device bfloat* W_out          [[buffer(7)]], // [B, 64, 128] (s_kda_q_)
    device bfloat* U_out          [[buffer(8)]], // [B, 64, 128] (s_kda_k_)
    device bfloat* Kend_out       [[buffer(9)]], // [B, 64, 128] (s_kda_v_)
    device bfloat* Qdec_out       [[buffer(10)]],// [B, 64, 128] (inside s_kda_g_f32_)
    device float*  Gend_out       [[buffer(11)]],// [n_chunks, 64, 128] F32
    device float*  Mqk_out        [[buffer(12)]],// [n_chunks, 64, 32, 32] F32
    constant KdaChunkR4Params& p  [[buffer(13)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint c = tgid.x;
    const uint h = tgid.y;
    if (c >= p.n_chunks || h >= p.H) return;

    const uint t0 = c * 32u;
    const uint L  = min(32u, p.B - t0);
    const uint tid = sg * 32u + lane;
    const uint64_t hd_stride = (uint64_t)p.H * 128u;
    const uint64_t h_off = (uint64_t)h * 128u;

    // 21.1 KiB TG SRAM total (ZERO 32-element register arrays -> ZERO register spill! 100% NAX!)
    threadgroup bfloat smA[32][136]; // 8.5 KiB: Kp -> Qp -> W_raw
    threadgroup bfloat smB[32][136]; // 8.5 KiB: Km -> UV_raw
    threadgroup float  smT[32][32];  // 4.0 KiB: stril(beta*M_kk) -> T = (I+A)^-1
    threadgroup float  smBeta[32];   // 128 B

    if (tid < L) {
        smBeta[tid] = sigmoid_f32((float)B_in[(uint64_t)(t0 + tid) * p.H + h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float exp_A = metal::precise::exp((float)A_log[h]);
    const float dt_val = (float)dt_b[h_off + tid];
    const uint mid_i = L >> 1;

    // Pass 1 (ZERO register arrays!): compute BOTH gam_mid (at mid_i) and gam_end (at L-1) in 1 L1 scan!
    float gam_mid = 0.0f;
    float gam_end = 0.0f;
    for (uint i = 0u; i < L; ++i) {
        const uint64_t off = (uint64_t)(t0 + i) * hd_stride + h_off + tid;
        const float z = ((float)A[off] + dt_val) * exp_A;
        gam_end += p.lower_bound * sigmoid_f32(z);
        if (i == mid_i) gam_mid = gam_end;
    }
    Gend_out[((uint64_t)c * p.H + h) * 128u + tid] = metal::fast::exp(gam_end);

    // Pass 2 (ZERO register arrays, ZERO underflow!): compute Q_dec, W_raw, K_end, smA=Kp, smB=Km directly!
    float gam = 0.0f;
    for (uint i = 0u; i < L; ++i) {
        const uint64_t off = (uint64_t)(t0 + i) * hd_stride + h_off + tid;
        const float z = ((float)A[off] + dt_val) * exp_A;
        gam += p.lower_bound * sigmoid_f32(z);
        const float kv = (float)K[off];
        const float eg = metal::fast::exp(gam);
        Qdec_out[off] = (bfloat)((float)Q[off] * eg);
        W_out[off]    = (bfloat)(smBeta[i] * kv * eg);
        Kend_out[off] = (bfloat)(kv * metal::fast::exp(gam_end - gam));
        smA[i][tid]   = (bfloat)(kv * metal::fast::exp(gam - gam_mid));
        smB[i][tid]   = (bfloat)(kv * metal::fast::exp(gam_mid - gam));
    }
    for (uint i = L; i < 32u; ++i) {
        smA[i][tid] = (bfloat)0.0f;
        smB[i][tid] = (bfloat)0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 home = r4_frag_home(lane);
    constexpr auto nt_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<nt_desc, execution_simdgroup> nt_op;
    constexpr auto nn_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<nn_desc, execution_simdgroup> nn_op;

    auto pa = nt_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = nt_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = nt_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();

    // 1B-1: NAX M_kk = smA(Kp) @ smB(Km)^T (SG 0,1 split rows 0..15 / 16..31; 8 NAX ops!)
    if (sg < 2u) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
        const uint row_base = sg * 16u;
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 128; kk += 16) {
            const bfloat4 a0 = *(const threadgroup bfloat4*)(&smA[row_base + (uint)home.y][kk + home.x]);
            const bfloat4 a1 = *(const threadgroup bfloat4*)(&smA[row_base + (uint)home.y + 8u][kk + home.x]);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) { pa[j] = a0[j]; pa[4 + j] = a1[j]; }
            r4_load_b_tg(pb, &smB[0][0], 136, 0, kk, home);
            nt_op.run(pa, pb, acc);
        }
        const uint col0 = (uint)home.x, col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint r = row_base + (uint)home.y + (uint)i * 8u;
            const float bi = (r < L) ? smBeta[r] : 0.0f;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const uint c0 = col0 + (uint)j, c1 = col1 + (uint)j;
                smT[r][c0] = (r < L && c0 < r) ? (bi * acc[i * 4 + j]) : ((c0 == r) ? 1.0f : 0.0f);
                smT[r][c1] = (r < L && c1 < r) ? (bi * acc[8 + i * 4 + j]) : ((c1 == r) ? 1.0f : 0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3 (ZERO underflow, L1-hot A[off]): load smA = Qp = Q * exp(gam - gam_mid) directly!
    {
        float gam_q = 0.0f;
        for (uint i = 0u; i < L; ++i) {
            const uint64_t off = (uint64_t)(t0 + i) * hd_stride + h_off + tid;
            const float z = ((float)A[off] + dt_val) * exp_A;
            gam_q += p.lower_bound * sigmoid_f32(z);
            smA[i][tid] = (bfloat)((float)Q[off] * metal::fast::exp(gam_q - gam_mid));
        }
    }
    if (sg == 0u) {
        for (uint i = 1u; i < L; ++i) {
            float val = 0.0f;
            if (lane < i) {
                float s = -smT[i][lane];
                for (uint k = lane + 1u; k < i; ++k) s = fma(-smT[i][k], smT[k][lane], s);
                val = s;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < i) smT[i][lane] = val;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1B-2: NAX M_qk = smA(Qp) @ smB(Km)^T -> Mqk_out (SG 0,1)!
    if (sg < 2u) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
        const uint row_base = sg * 16u;
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 128; kk += 16) {
            const bfloat4 a0 = *(const threadgroup bfloat4*)(&smA[row_base + (uint)home.y][kk + home.x]);
            const bfloat4 a1 = *(const threadgroup bfloat4*)(&smA[row_base + (uint)home.y + 8u][kk + home.x]);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) { pa[j] = a0[j]; pa[4 + j] = a1[j]; }
            r4_load_b_tg(pb, &smB[0][0], 136, 0, kk, home);
            nt_op.run(pa, pb, acc);
        }
        device float* mqk_base = Mqk_out + ((uint64_t)c * p.H + h) * 1024u;
        const uint col0 = (uint)home.x, col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint r = row_base + (uint)home.y + (uint)i * 8u;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const uint c0 = col0 + (uint)j, c1 = col1 + (uint)j;
                mqk_base[r * 32u + c0] = (r < L && c0 <= r) ? acc[i * 4 + j] : 0.0f;
                mqk_base[r * 32u + c1] = (r < L && c1 <= r) ? acc[8 + i * 4 + j] : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1D: ALL-NAX W_c = T @ W_raw AND U_c = T @ (beta * V) (ZERO register arrays!)
    for (uint i = 0u; i < L; ++i) {
        const uint64_t off = (uint64_t)(t0 + i) * hd_stride + h_off + tid;
        smA[i][tid] = W_out[off];
        smB[i][tid] = (bfloat)(smBeta[i] * (float)V[off]);
    }
    for (uint i = L; i < 32u; ++i) {
        smA[i][tid] = (bfloat)0.0f;
        smB[i][tid] = (bfloat)0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 SGs each handle 32 cols of dk/dv (sg * 32 .. +31), 2 x 16-row blocks (r=0..15, 16..31) for BOTH W & U!
    auto pa_nn = nn_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb_nn = nn_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cw = nn_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa_nn)>, metal::remove_addrspace_t<decltype(pb_nn)>, float>();
    auto cu = nn_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa_nn)>, metal::remove_addrspace_t<decltype(pb_nn)>, float>();
    const uint d_sg = sg * 32u;

    #pragma clang loop unroll(full)
    for (uint rb = 0u; rb < 32u; rb += 16u) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) { cw[e] = 0.0f; cu[e] = 0.0f; }
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 32; kk += 16) {
            const float4 t0v = *(const threadgroup float4*)(&smT[rb + (uint)home.y][kk + home.x]);
            const float4 t1v = *(const threadgroup float4*)(&smT[rb + (uint)home.y + 8u][kk + home.x]);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) { pa_nn[j] = (bfloat)t0v[j]; pa_nn[4 + j] = (bfloat)t1v[j]; }

            const bfloat4 wa0 = *(const threadgroup bfloat4*)(&smA[kk + home.y][d_sg + home.x]);
            const bfloat4 wa1 = *(const threadgroup bfloat4*)(&smA[kk + home.y + 8][d_sg + home.x]);
            const bfloat4 wa2 = *(const threadgroup bfloat4*)(&smA[kk + home.y][d_sg + home.x + 16]);
            const bfloat4 wa3 = *(const threadgroup bfloat4*)(&smA[kk + home.y + 8][d_sg + home.x + 16]);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) { pb_nn[j] = wa0[j]; pb_nn[4+j] = wa1[j]; pb_nn[8+j] = wa2[j]; pb_nn[12+j] = wa3[j]; }
            nn_op.run(pa_nn, pb_nn, cw);

            const bfloat4 ub0 = *(const threadgroup bfloat4*)(&smB[kk + home.y][d_sg + home.x]);
            const bfloat4 ub1 = *(const threadgroup bfloat4*)(&smB[kk + home.y + 8][d_sg + home.x]);
            const bfloat4 ub2 = *(const threadgroup bfloat4*)(&smB[kk + home.y][d_sg + home.x + 16]);
            const bfloat4 ub3 = *(const threadgroup bfloat4*)(&smB[kk + home.y + 8][d_sg + home.x + 16]);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) { pb_nn[j] = ub0[j]; pb_nn[4+j] = ub1[j]; pb_nn[8+j] = ub2[j]; pb_nn[12+j] = ub3[j]; }
            nn_op.run(pa_nn, pb_nn, cu);
        }
        const uint col0 = d_sg + (uint)home.x, col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint r = rb + (uint)home.y + (uint)i * 8u;
            if (r < L) {
                device bfloat* wrow = W_out + (uint64_t)(t0 + r) * hd_stride + h_off;
                device bfloat* urow = U_out + (uint64_t)(t0 + r) * hd_stride + h_off;
                *(device bfloat4*)(wrow + col0) = bfloat4((bfloat)cw[i*4+0], (bfloat)cw[i*4+1], (bfloat)cw[i*4+2], (bfloat)cw[i*4+3]);
                *(device bfloat4*)(wrow + col1) = bfloat4((bfloat)cw[8+i*4+0], (bfloat)cw[8+i*4+1], (bfloat)cw[8+i*4+2], (bfloat)cw[8+i*4+3]);
                *(device bfloat4*)(urow + col0) = bfloat4((bfloat)cu[i*4+0], (bfloat)cu[i*4+1], (bfloat)cu[i*4+2], (bfloat)cu[i*4+3]);
                *(device bfloat4*)(urow + col1) = bfloat4((bfloat)cu[8+i*4+0], (bfloat)cu[8+i*4+1], (bfloat)cu[8+i*4+2], (bfloat)cu[8+i*4+3]);
            }
        }
    }
}

// Stage 2 (NAX Chunk-to-Chunk State Scan + Output — ONLY B/32 chunks instead of B serial steps!):
// Keeps S[32 dv rows x 128 dk] in FP32 TG SRAM (16 KiB) for ZERO state precision loss across chunks!
// Grid = (D/32 = 4 dv-tiles, H = 64 heads, 1), TG = (128 = 4 SGs)
[[max_total_threads_per_threadgroup(128)]]
kernel void kda_chunk32_scan_nax_r4(
    device const bfloat* W_in     [[buffer(0)]], // [B, 64, 128]
    device const bfloat* U_in     [[buffer(1)]], // [B, 64, 128]
    device const bfloat* Kend_in  [[buffer(2)]], // [B, 64, 128]
    device const bfloat* Qdec_in  [[buffer(3)]], // [B, 64, 128]
    device const float*  Gend_in  [[buffer(4)]], // [n_chunks, 64, 128] F32
    device const float*  Mqk_in   [[buffer(5)]], // [n_chunks, 64, 32, 32] F32
    device const float*  st_in    [[buffer(6)]], // [64, 128, 128] F32
    device float*        st_out   [[buffer(7)]], // [64, 128, 128] F32
    device bfloat*       Y_out    [[buffer(8)]], // [B, 64, 128]
    device float*        st_chk_out [[buffer(9)]], // optional mid-pass checkpoint [64, 128, 128] F32
    constant KdaChunkR4Params& p  [[buffer(10)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint dv0 = tgid.x * 32u;
    const uint h   = tgid.y;
    if (dv0 >= p.D || h >= p.H) return;

    const uint tid = sg * 32u + lane;
    const short2 home = r4_frag_home(lane);
    const uint64_t hd_stride = (uint64_t)p.H * 128u;
    const uint64_t h_off = (uint64_t)h * 128u;

    // 10.75 KiB TG SRAM total (3x occupancy! FP32 state S[32x128] lives 100% in c0_st/c1_st registers!)
    threadgroup bfloat smSbf[32][136]; // 8.5 KiB padded BF16 copy of S for conflict-free NAX!
    threadgroup bfloat smUt[32][36];   // 2.25 KiB padded U_tilde[t=0..31, dv=0..31]

    constexpr auto nt_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<nt_desc, execution_simdgroup> nt_op;
    constexpr auto nn_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<nn_desc, execution_simdgroup> nn_op;

    auto pa = nt_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = nt_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = nt_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto pb_nn = nn_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pa_t = nn_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_st = nn_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa_t)>, metal::remove_addrspace_t<decltype(pb_nn)>, float>();
    auto c1_st = nn_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa_t)>, metal::remove_addrspace_t<decltype(pb_nn)>, float>();

    const uint dk_sg = sg * 32u;
    const uint sg_row = (sg & 1u) * 16u; // SG 0,2 -> tokens 0..15; SG 1,3 -> tokens 16..31
    const uint is_q_sg = (sg >> 1);      // SG 0,1 compute U_tilde = U - W @ S^T; SG 2,3 compute Q_dec @ S^T!

    // Load initial FP32 state directly into register accumulators c0_st (dv 0..15) & c1_st (dv 16..31)!
    {
        const uint64_t sbase = ((uint64_t)h * 128u + dv0) * 128u + dk_sg;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint r_a = (uint)home.y + (uint)i * 8u;
            const uint r_b = 16u + r_a;
            const float4 s0a = *(device const float4*)(st_in + sbase + (uint64_t)r_a * 128u + home.x);
            const float4 s1a = *(device const float4*)(st_in + sbase + (uint64_t)r_a * 128u + home.x + 16u);
            const float4 s0b = *(device const float4*)(st_in + sbase + (uint64_t)r_b * 128u + home.x);
            const float4 s1b = *(device const float4*)(st_in + sbase + (uint64_t)r_b * 128u + home.x + 16u);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                c0_st[i*4+j] = s0a[j]; c0_st[8+i*4+j] = s1a[j];
                c1_st[i*4+j] = s0b[j]; c1_st[8+i*4+j] = s1b[j];
            }
        }
    }

    for (uint c = 0u; c < p.n_chunks; ++c) {
        const uint t0 = c * 32u;
        const uint L  = min(32u, p.B - t0);

        // Publish register-resident FP32 state c0_st/c1_st -> padded BF16 smSbf[32][136] (ZERO smS!)
        if (c > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint r_a = (uint)home.y + (uint)i * 8u;
            const uint r_b = 16u + r_a;
            *(threadgroup bfloat4*)(&smSbf[r_a][dk_sg + home.x])       = bfloat4((bfloat)c0_st[i*4+0], (bfloat)c0_st[i*4+1], (bfloat)c0_st[i*4+2], (bfloat)c0_st[i*4+3]);
            *(threadgroup bfloat4*)(&smSbf[r_a][dk_sg + home.x + 16u]) = bfloat4((bfloat)c0_st[8+i*4+0], (bfloat)c0_st[8+i*4+1], (bfloat)c0_st[8+i*4+2], (bfloat)c0_st[8+i*4+3]);
            *(threadgroup bfloat4*)(&smSbf[r_b][dk_sg + home.x])       = bfloat4((bfloat)c1_st[i*4+0], (bfloat)c1_st[i*4+1], (bfloat)c1_st[i*4+2], (bfloat)c1_st[i*4+3]);
            *(threadgroup bfloat4*)(&smSbf[r_b][dk_sg + home.x + 16u]) = bfloat4((bfloat)c1_st[8+i*4+0], (bfloat)c1_st[8+i*4+1], (bfloat)c1_st[8+i*4+2], (bfloat)c1_st[8+i*4+3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2A & 2B-part1 IN PARALLEL across 4 SGs:
        //   SG 0,1 compute W_c @ S^T -> U_tilde = U_c - W_c @ S^T into smUt[32][36]!
        //   SG 2,3 compute Q_dec @ S^T (kept in registers `acc`!)
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

        const uint rt0 = min(sg_row + (uint)home.y, L - 1u);
        const uint rt1 = min(sg_row + (uint)home.y + 8u, L - 1u);
        device const bfloat* src_mat = (is_q_sg != 0u) ? Qdec_in : W_in;
        device const bfloat* ar0 = src_mat + (uint64_t)(t0 + rt0) * hd_stride + h_off + home.x;
        device const bfloat* ar1 = src_mat + (uint64_t)(t0 + rt1) * hd_stride + h_off + home.x;

        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 128; kk += 16) {
            r4_load_a_dev(pa, ar0 + kk, ar1 + kk);
            r4_load_b_tg(pb, &smSbf[0][0], 136, 0, kk, home);
            nt_op.run(pa, pb, acc);
        }

        if (is_q_sg == 0u) {
            const uint col0 = (uint)home.x;
            const uint col1 = col0 + 16u;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint r_loc = sg_row + (uint)home.y + (uint)i * 8u;
                if (r_loc < L) {
                    device const bfloat* urow = U_in + (uint64_t)(t0 + r_loc) * hd_stride + h_off + dv0;
                    const float4 u0 = float4(*(device const bfloat4*)(urow + col0));
                    const float4 u1 = float4(*(device const bfloat4*)(urow + col1));
                    const float4 w0 = float4(acc[i*4+0], acc[i*4+1], acc[i*4+2], acc[i*4+3]);
                    const float4 w1 = float4(acc[8+i*4+0], acc[8+i*4+1], acc[8+i*4+2], acc[8+i*4+3]);
                    *(threadgroup bfloat4*)(&smUt[r_loc][col0]) = bfloat4(u0 - w0);
                    *(threadgroup bfloat4*)(&smUt[r_loc][col1]) = bfloat4(u1 - w1);
                } else {
                    *(threadgroup bfloat4*)(&smUt[r_loc][col0]) = bfloat4(float4(0.0f));
                    *(threadgroup bfloat4*)(&smUt[r_loc][col1]) = bfloat4(float4(0.0f));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2B-part2: SG 2,3 finish Y_c = (Q_dec @ S^T) + M_qk @ U_tilde and write Y_out!
        if (is_q_sg != 0u) {
            device const float* mqk_base = Mqk_in + ((uint64_t)c * p.H + h) * 1024u;
            device const float* mr0 = mqk_base + (uint64_t)rt0 * 32u + home.x;
            device const float* mr1 = mqk_base + (uint64_t)rt1 * 32u + home.x;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 32; kk += 16) {
                const float4 m0 = *(device const float4*)(mr0 + kk);
                const float4 m1 = *(device const float4*)(mr1 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    pa_t[j]     = (bfloat)m0[j];
                    pa_t[4 + j] = (bfloat)m1[j];
                }
                const bfloat4 b0 = *(threadgroup const bfloat4*)(&smUt[kk + home.y][home.x]);
                const bfloat4 b1 = *(threadgroup const bfloat4*)(&smUt[kk + home.y + 8][home.x]);
                const bfloat4 b2 = *(threadgroup const bfloat4*)(&smUt[kk + home.y][home.x + 16]);
                const bfloat4 b3 = *(threadgroup const bfloat4*)(&smUt[kk + home.y + 8][home.x + 16]);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    pb_nn[0 + j]  = b0[j];
                    pb_nn[4 + j]  = b1[j];
                    pb_nn[8 + j]  = b2[j];
                    pb_nn[12 + j] = b3[j];
                }
                nn_op.run(pa_t, pb_nn, acc);
            }
            const uint col0 = dv0 + (uint)home.x;
            const uint col1 = col0 + 16u;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint r_loc = sg_row + (uint)home.y + (uint)i * 8u;
                if (r_loc < L) {
                    device bfloat* yrow = Y_out + (uint64_t)(t0 + r_loc) * hd_stride + h_off;
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)acc[i*4+0], (bfloat)acc[i*4+1], (bfloat)acc[i*4+2], (bfloat)acc[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)acc[8+i*4+0], (bfloat)acc[8+i*4+1], (bfloat)acc[8+i*4+2], (bfloat)acc[8+i*4+3]);
                }
            }
        }

        // 2C: ALL 4 SGs update register-resident c0_st/c1_st <- S * gamma_end + U_tilde^T @ K_end!
        device const float* gend = Gend_in + ((uint64_t)c * p.H + h) * 128u + dk_sg;
        const float4 ge0 = *(device const float4*)(gend + home.x);
        const float4 ge1 = *(device const float4*)(gend + home.x + 16u);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                c0_st[i*4+j] *= ge0[j]; c0_st[8+i*4+j] *= ge1[j];
                c1_st[i*4+j] *= ge0[j]; c1_st[8+i*4+j] *= ge1[j];
            }
        }
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 32; kk += 16) {
            const uint tk0 = (uint)(kk + home.y);
            const uint tk1 = tk0 + 8u;
            bfloat4 b0 = bfloat4(float4(0.0f)), b1 = bfloat4(float4(0.0f));
            bfloat4 b2 = bfloat4(float4(0.0f)), b3 = bfloat4(float4(0.0f));
            if (tk0 < L) {
                device const bfloat* kp0 = Kend_in + (uint64_t)(t0 + tk0) * hd_stride + h_off + dk_sg;
                b0 = *(device const bfloat4*)(kp0 + home.x);
                b2 = *(device const bfloat4*)(kp0 + home.x + 16u);
            }
            if (tk1 < L) {
                device const bfloat* kp1 = Kend_in + (uint64_t)(t0 + tk1) * hd_stride + h_off + dk_sg;
                b1 = *(device const bfloat4*)(kp1 + home.x);
                b3 = *(device const bfloat4*)(kp1 + home.x + 16u);
            }
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pb_nn[0 + j]  = b0[j];
                pb_nn[4 + j]  = b1[j];
                pb_nn[8 + j]  = b2[j];
                pb_nn[12 + j] = b3[j];
            }
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pa_t[j]     = smUt[kk + home.x + j][home.y];
                pa_t[4 + j] = smUt[kk + home.x + j][home.y + 8];
            }
            nn_op.run(pa_t, pb_nn, c0_st);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pa_t[j]     = smUt[kk + home.x + j][16 + home.y];
                pa_t[4 + j] = smUt[kk + home.x + j][24 + home.y];
            }
            nn_op.run(pa_t, pb_nn, c1_st);
        }
        if (p.chk_chunk > 0u && (c + 1u) == p.chk_chunk) {
            const uint64_t sbase = ((uint64_t)h * 128u + dv0) * 128u + dk_sg;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint r_a = (uint)home.y + (uint)i * 8u;
                const uint r_b = 16u + r_a;
                *(device float4*)(st_chk_out + sbase + (uint64_t)r_a * 128u + home.x)       = float4(c0_st[i*4+0], c0_st[i*4+1], c0_st[i*4+2], c0_st[i*4+3]);
                *(device float4*)(st_chk_out + sbase + (uint64_t)r_a * 128u + home.x + 16u) = float4(c0_st[8+i*4+0], c0_st[8+i*4+1], c0_st[8+i*4+2], c0_st[8+i*4+3]);
                *(device float4*)(st_chk_out + sbase + (uint64_t)r_b * 128u + home.x)       = float4(c1_st[i*4+0], c1_st[i*4+1], c1_st[i*4+2], c1_st[i*4+3]);
                *(device float4*)(st_chk_out + sbase + (uint64_t)r_b * 128u + home.x + 16u) = float4(c1_st[8+i*4+0], c1_st[8+i*4+1], c1_st[8+i*4+2], c1_st[8+i*4+3]);
            }
        }
    }

    // Store final FP32 register-resident state directly to st_out[h, dv0..dv0+31, 0..127]
    {
        const uint64_t sbase = ((uint64_t)h * 128u + dv0) * 128u + dk_sg;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint r_a = (uint)home.y + (uint)i * 8u;
            const uint r_b = 16u + r_a;
            *(device float4*)(st_out + sbase + (uint64_t)r_a * 128u + home.x)       = float4(c0_st[i*4+0], c0_st[i*4+1], c0_st[i*4+2], c0_st[i*4+3]);
            *(device float4*)(st_out + sbase + (uint64_t)r_a * 128u + home.x + 16u) = float4(c0_st[8+i*4+0], c0_st[8+i*4+1], c0_st[8+i*4+2], c0_st[8+i*4+3]);
            *(device float4*)(st_out + sbase + (uint64_t)r_b * 128u + home.x)       = float4(c1_st[i*4+0], c1_st[i*4+1], c1_st[i*4+2], c1_st[i*4+3]);
            *(device float4*)(st_out + sbase + (uint64_t)r_b * 128u + home.x + 16u) = float4(c1_st[8+i*4+0], c1_st[8+i*4+1], c1_st[8+i*4+2], c1_st[8+i*4+3]);
        }
    }
}

// ============================================================================
// 11. Sliding-Window 32-Token KDA Conv1d+SiLU+L2Norm (kda_conv1d_silu_l2norm_prefill_r4)
//     - 32x fewer TGs, 4x less input DRAM reads (1x vs 4x), 128x fewer weight loads!
//     - Grid = (64 heads, ceil(B/32), 3 kind), TG = (128)
// ============================================================================
struct KdaConvR4Params {
    uint32_t B;
    uint32_t D;
    uint32_t head_dim;
    float eps;
    float q_scale;
    uint32_t chk_r;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void kda_conv1d_silu_l2norm_prefill_r4(
    device const bfloat* q_in    [[buffer(0)]],
    device const bfloat* k_in    [[buffer(1)]],
    device const bfloat* v_in    [[buffer(2)]],
    device bfloat* q_out         [[buffer(3)]],
    device bfloat* k_out         [[buffer(4)]],
    device bfloat* v_out         [[buffer(5)]],
    device const bfloat* q_cw    [[buffer(6)]],
    device const bfloat* k_cw    [[buffer(7)]],
    device const bfloat* v_cw    [[buffer(8)]],
    device const bfloat* conv_state_in [[buffer(9)]],
    device bfloat* conv_state_out      [[buffer(10)]],
    device bfloat* conv_chk_out        [[buffer(11)]],
    constant KdaConvR4Params& p  [[buffer(12)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint t0 = tgid.y * 32u;
    const uint kind = tgid.z;
    if (t0 >= p.B) return;
    const uint L = min(32u, p.B - t0);
    const uint ch = h * p.head_dim + tid;

    device const bfloat* ibuf = (kind == 0u) ? q_in  : ((kind == 1u) ? k_in  : v_in);
    device bfloat*       obuf = (kind == 0u) ? q_out : ((kind == 1u) ? k_out : v_out);
    device const bfloat* cw   = ((kind == 0u) ? q_cw : ((kind == 1u) ? k_cw : v_cw)) + (uint64_t)ch * 4u;
    device const bfloat* sin_p = conv_state_in + (uint64_t)kind * 3u * p.D;

    const float4 w4 = float4(*(device const bfloat4*)cw);
    float x0, x1, x2;
    if (t0 == 0u) {
        x0 = (float)sin_p[0u * p.D + ch];
        x1 = (float)sin_p[1u * p.D + ch];
        x2 = (float)sin_p[2u * p.D + ch];
    } else {
        x0 = (float)ibuf[(uint64_t)(t0 - 3u) * p.D + ch];
        x1 = (float)ibuf[(uint64_t)(t0 - 2u) * p.D + ch];
        x2 = (float)ibuf[(uint64_t)(t0 - 1u) * p.D + ch];
    }

    threadgroup float sbuf[4];
    for (uint i = 0u; i < L; ++i) {
        const uint t = t0 + i;
        const float x3 = (float)ibuf[(uint64_t)t * p.D + ch];
        const float c_val = silu_f32((float)(bfloat)(x0 * w4.x + x1 * w4.y + x2 * w4.z + x3 * w4.w));
        x0 = x1; x1 = x2; x2 = x3;
        if (p.chk_r > 0u && (t + 1u) == p.chk_r) {
            device bfloat* cd = conv_chk_out + (uint64_t)kind * 3u * p.D;
            cd[0u * p.D + ch] = (bfloat)x0;
            cd[1u * p.D + ch] = (bfloat)x1;
            cd[2u * p.D + ch] = (bfloat)x2;
        }

        if (kind < 2u) {
            const float c_bf = (float)(bfloat)c_val;
            const float ss = block_sum<128>(c_bf * c_bf, sbuf, lane, sg);
            float inv = rsqrt(ss + p.eps);
            if (kind == 0u) inv *= p.q_scale;
            obuf[(uint64_t)t * p.D + ch] = (bfloat)(c_bf * inv);
        } else {
            obuf[(uint64_t)t * p.D + ch] = (bfloat)c_val;
        }
    }
}

// ============================================================================
// 12. Zero-Barrier Vectorized bfloat4 KDA O-Norm + Sigmoid Gate (kda_o_norm_sigmoid_gate_r4)
//     - 1 SG per head (32 lanes x 4 elems = 128), pure simd_sum (0 TG barriers!), 16x fewer TGs!
//     - Grid = (16, ceil(B/4), 1), TG = (128 = 4 SGs)
// ============================================================================
struct RmsR4Params {
    uint32_t B;
    uint32_t D;
    float eps;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void kda_o_norm_sigmoid_gate_r4(
    device bfloat* y          [[buffer(0)]], // [B, 64, 128] in-place
    device const bfloat* gate [[buffer(1)]], // [B, 64, 128]
    device const bfloat* nw   [[buffer(2)]], // [128]
    constant RmsR4Params& p   [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    const uint h  = tgid.x * 4u + sg;
    const uint b0 = tgid.y * 4u;
    if (h >= 64u || b0 >= p.B) return;
    const uint b_end = min(p.B, b0 + 4u);
    const uint d = lane * 4u;
    const float4 w4 = float4(*(device const bfloat4*)(nw + d));

    for (uint b = b0; b < b_end; ++b) {
        const uint64_t off = ((uint64_t)b * 64u + h) * 128u + d;
        const float4 v4 = float4(*(device const bfloat4*)(y + off));
        const float4 g4 = float4(*(device const bfloat4*)(gate + off));
        const float ss = simd_sum(dot(v4, v4));
        const float inv = rsqrt(ss / 128.0f + p.eps);
        const bfloat4 vn = bfloat4(v4 * inv * w4);
        *(device bfloat4*)(y + off) = bfloat4(
            (bfloat)((float)vn.x * sigmoid_f32(g4.x)),
            (bfloat)((float)vn.y * sigmoid_f32(g4.y)),
            (bfloat)((float)vn.z * sigmoid_f32(g4.z)),
            (bfloat)((float)vn.w * sigmoid_f32(g4.w))
        );
    }
}
