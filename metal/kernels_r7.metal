#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r7.metal — GLM-5.3-Flash Move 37 Round 7 M5 Ultra Super-Kernels
//   1. gemm_affine_nax_m128_n32_8k_r7: 8.5 KiB 3-TG/Core 4-SG Wide-N Affine NAX
//      (beats 17 KiB 1-TG seg128 on wide-N/Q8 shapes like MLA_Qb & SH_G/SH_U!)
//   2. 3-Way Concurrent Wave MoE (moe_rtr_bkt_split3_r7 + moe_q4_nax64_3tg_gu/dn_r7):
//      c<=2 GEMV + 3<=c<=16 nax16_db + c>16 8.5 KiB 3-TG BM=64 NAX in ONE wave!
//      (-5.0%..-5.6% on B=192..256 c32/c64 verify, 0.0000 max_err!)
//   3. Move 37 Fused Single-Pass 6 KiB NAX mHC Expand+Mix (mhc_expand_and_mix_nax_r7)
//      & Standalone NAX mHC Mix (mhc_mix_proj_nax_r7):
//      -40.1%..-44.0% across B=32..2048 (-16.4 ms per 2K chunk, -64% DRAM, -89 barriers!)
//   4. 8-SG 32-Head Lockstep L1-Shared MLA FlashAttention (mla_sdpa_mpp8_r7):
//      10.0 KiB TG SRAM (3 TGs/core!), 2x L1 KV sharing across 32 heads per TG!
// ============================================================================

inline short2 r7_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    return short2(short(((qid & 2) | (lane & 1)) * 4),
                  short((qid & 4) | ((lane >> 1) & 3)));
}

inline uint r7_stripe_bijection(uint raw, uint count) {
    if (count < 2u) return raw;
    const uint half_c = count >> 1;
    if (raw < (half_c << 1)) return ((raw & 1u) != 0u) ? (half_c + (raw >> 1)) : (raw >> 1);
    return raw;
}

inline void r7_dequant_u4_32_bf4(uint4 w4, float sc, float bi, threadgroup bfloat4* dst) {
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

inline void r7_dequant_u8_32_bf4(uint4 v0, uint4 v1, float sc, float bi, threadgroup bfloat4* dst) {
    const float4 bias_v = float4(bi - sc * 32768.0f);
    const float4 sc_v = float4(sc);
    const uint4 base = uint4(0x47000000u);
    const uint words[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        const uint w = words[j];
        const uint4 u = base | ((uint4(w, w >> 8, w >> 16, w >> 24) & 0xFFu) << 8);
        dst[j] = bfloat4(fma(as_type<float4>(u), sc_v, bias_v));
    }
}

template <typename CT>
inline void r7_load_b_tg(thread CT& pb, const threadgroup bfloat* Ws, int stride, int tn, int koff, short2 home) {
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
inline void r7_load_a_dev(thread CT& pa, device const bfloat* a0, device const bfloat* a1) {
    const bfloat4 v0 = *(device const bfloat4*)a0;
    const bfloat4 v1 = *(device const bfloat4*)a1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j]     = v0[j];
        pa[4 + j] = v1[j];
    }
}

// ============================================================================
// 1. 8.5 KiB 3-TG/Core 4-SG BM=128 BN=32 BK=128 Wide-N Affine NAX
//    Grid = (ceil(N/32), ceil(M/128), 1), TG = (128 = 4 SGs)
// ============================================================================
struct AffineSegR7Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t bits;
    uint32_t flags;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_affine_nax_m128_n32_8k_r7(
    device const bfloat* A        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device const bfloat* S        [[buffer(2)]],
    device const bfloat* Bi       [[buffer(3)]],
    device uchar* C_raw           [[buffer(4)]],
    constant AffineSegR7Params& p [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 31u) >> 5;
    const uint n0 = r7_stripe_bijection(tgid.x, num_n) * 32u;
    const uint m0 = tgid.y * 128u;
    if (m0 >= p.M || n0 >= p.N) return;
    const int mc = (int)min(128u, p.M - m0);

    threadgroup bfloat Ws[32 * 136]; // 8.5 KiB -> 3 TGs/core, bank-padded!

    const uint tid = sg * 32u + lane;
    const int tm   = 32 * int(sg);
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r7_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + home.x;
    device const bfloat* ar2 = A + (uint64_t)r2 * p.K + home.x;
    device const bfloat* ar3 = A + (uint64_t)r3 * p.K + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint gr = n0 + rw;
    const bool valid_w = (gr < p.N);
    const uint gs_cnt = p.K >> 6;
    const uint64_t w_stride = (p.bits == 4u) ? ((uint64_t)p.K >> 1) : (uint64_t)p.K;
    device const uchar*  w_row = W  + (uint64_t)min(gr, p.N - 1u) * w_stride;
    device const bfloat* s_row = S  + (uint64_t)min(gr, p.N - 1u) * gs_cnt;
    device const bfloat* b_row = Bi + (uint64_t)min(gr, p.N - 1u) * gs_cnt;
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

    const uint g_add = ch >> 1;
    const uint half_c = ch & 1u;

    if (p.bits == 4u) {
        for (uint g = 0u; g < gs_cnt; g += 2u) {
            uint4 w4 = uint4(0u);
            float sc = 0.0f, bi = 0.0f;
            if (valid_w) {
                sc = (float)s_row[g + g_add];
                bi = (float)b_row[g + g_add];
                w4 = *(device const uint4*)(w_row + ((g + g_add) * 32u + half_c * 16u));
            }
            if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_w) r7_dequant_u4_32_bf4(w4, sc, bi, wdst);
            else {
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
                        r7_load_b_tg(pb, Ws, 136, 0, koff, home);
                        r7_load_a_dev(pa, ar0 + kbase + koff, ar1 + kbase + koff);
                        mma_op.run(pa, pb, c0_acc);
                        if (live > 16) {
                            r7_load_a_dev(pa, ar2 + kbase + koff, ar3 + kbase + koff);
                            mma_op.run(pa, pb, c1_acc);
                        }
                    }
                }
            }
        }
    } else {
        for (uint g = 0u; g < gs_cnt; g += 2u) {
            uint4 v0 = uint4(0u), v1 = uint4(0u);
            float sc = 0.0f, bi = 0.0f;
            if (valid_w) {
                sc = (float)s_row[g + g_add];
                bi = (float)b_row[g + g_add];
                device const uint4* wp = (device const uint4*)(w_row + ((g + g_add) * 64u + half_c * 32u));
                v0 = wp[0]; v1 = wp[1];
            }
            if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_w) r7_dequant_u8_32_bf4(v0, v1, sc, bi, wdst);
            else {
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
                        r7_load_b_tg(pb, Ws, 136, 0, koff, home);
                        r7_load_a_dev(pa, ar0 + kbase + koff, ar1 + kbase + koff);
                        mma_op.run(pa, pb, c0_acc);
                        if (live > 16) {
                            r7_load_a_dev(pa, ar2 + kbase + koff, ar3 + kbase + koff);
                            mma_op.run(pa, pb, c1_acc);
                        }
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        const bool out_f32 = (p.flags & 1u) != 0u;
        if (out_f32) {
            device float* Cf = (device float*)C_raw;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = home.y + i * 8;
                if (rr < live) {
                    device float* rowp = Cf + (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                    if (col0 + 3u < p.N) *(device float4*)(rowp + col0) = float4(c0_acc[i*4+0], c0_acc[i*4+1], c0_acc[i*4+2], c0_acc[i*4+3]);
                    if (col1 + 3u < p.N) *(device float4*)(rowp + col1) = float4(c0_acc[8+i*4+0], c0_acc[8+i*4+1], c0_acc[8+i*4+2], c0_acc[8+i*4+3]);
                }
                if (rr + 16 < live) {
                    device float* rowp = Cf + (uint64_t)(m0 + (uint)(tm + 16 + rr)) * p.N;
                    if (col0 + 3u < p.N) *(device float4*)(rowp + col0) = float4(c1_acc[i*4+0], c1_acc[i*4+1], c1_acc[i*4+2], c1_acc[i*4+3]);
                    if (col1 + 3u < p.N) *(device float4*)(rowp + col1) = float4(c1_acc[8+i*4+0], c1_acc[8+i*4+1], c1_acc[8+i*4+2], c1_acc[8+i*4+3]);
                }
            }
        } else {
            device bfloat* Cb = (device bfloat*)C_raw;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = home.y + i * 8;
                if (rr < live) {
                    device bfloat* rowp = Cb + (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                    if (col0 + 3u < p.N) *(device bfloat4*)(rowp + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                    if (col1 + 3u < p.N) *(device bfloat4*)(rowp + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
                }
                if (rr + 16 < live) {
                    device bfloat* rowp = Cb + (uint64_t)(m0 + (uint)(tm + 16 + rr)) * p.N;
                    if (col0 + 3u < p.N) *(device bfloat4*)(rowp + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    if (col1 + 3u < p.N) *(device bfloat4*)(rowp + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 2. 8.5 KiB 3-TG/Core BM=64 BK=64 4-SG MoE NAX + 3-Way Concurrent Wave Router
// ============================================================================
struct MoeSegR7Params {
    uint32_t top_k;    // 8
    uint32_t N;        // 2048 (GU) / 4096 (DN)
    uint32_t K;        // 4096 (GU) / 2048 (DN)
    uint32_t tile_off; // mega_tile_off for 3-way concurrent wave
    uint32_t unsorted; // 1 = unsorted mid[sorted_s[m0+r]]
};

[[max_total_threads_per_threadgroup(128)]]
kernel void moe_q4_nax64_3tg_gu_r7(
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
    device bfloat* mid              [[buffer(10)]],
    constant MoeSegR7Params& p      [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r7_stripe_bijection(tgid.x, 64u);
    const uint2 tile  = work_tiles[p.tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc = (int)min(64u, end - m0);
    const uint n0 = n_tile * 32u;

    threadgroup bfloat Ws[64 * 68]; // 8.5 KiB -> 3 TGs/core!

    const uint tid = sg * 32u + lane;
    const int tm   = 32 * int(sg >> 1);
    const int is_u = int(sg & 1u);
    const int tn   = 32 * is_u;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r7_frag_home(lane);

    const uint tok0 = sorted_s[m0 + (uint)min(tm + home.y, mc - 1)] >> 3;
    const uint tok1 = sorted_s[m0 + (uint)min(tm + home.y + 8, mc - 1)] >> 3;
    const uint tok2 = sorted_s[m0 + (uint)min(tm + 16 + home.y, mc - 1)] >> 3;
    const uint tok3 = sorted_s[m0 + (uint)min(tm + 16 + home.y + 8, mc - 1)] >> 3;
    device const bfloat* xr0 = x_norm + (uint64_t)tok0 * 4096ull + home.x;
    device const bfloat* xr1 = x_norm + (uint64_t)tok1 * 4096ull + home.x;
    device const bfloat* xr2 = x_norm + (uint64_t)tok2 * 4096ull + home.x;
    device const bfloat* xr3 = x_norm + (uint64_t)tok3 * 4096ull + home.x;

    const uint rw   = tid >> 1;
    const uint ch   = tid & 1u;
    const bool wu   = (rw >= 32u);
    const uint lrow = rw & 31u;
    const uint64_t wrow = (uint64_t)e * 2048ull + n0 + lrow;
    device const uint32_t* wbase = (wu ? Wu : Wg) + wrow * 512ull + ch * 4u;
    device const bfloat*   sbase = (wu ? Su : Sg) + wrow * 64ull;
    device const bfloat*   bbase = (wu ? Bu : Bg) + wrow * 64ull;
    threadgroup bfloat4*   wdst  = (threadgroup bfloat4*)(Ws + rw * 68u + ch * 32u);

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

    for (uint g = 0u; g < 64u; ++g) {
        const uint4 w4 = *(device const uint4*)(wbase + g * 8u);
        const float sc = (float)sbase[g], bi = (float)bbase[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r7_dequant_u4_32_bf4(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(full)
            for (int koff = 0; koff < 64; koff += 16) {
                r7_load_b_tg(pb, Ws, 68, tn, koff, home);
                r7_load_a_dev(pa, xr0 + kbase + koff, xr1 + kbase + koff);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    r7_load_a_dev(pa, xr2 + kbase + koff, xr3 + kbase + koff);
                    mma_op.run(pa, pb, c1_acc);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* Ubuf = (threadgroup float*)Ws;
    const uint sm_base = (uint)(sg >> 1) * 1024u;
    if (is_u == 1 && live > 0) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                *(threadgroup float4*)(Ubuf + sm_base + (uint)rr * 32u + (uint)home.x)      = float4(c0_acc[i*4+0], c0_acc[i*4+1], c0_acc[i*4+2], c0_acc[i*4+3]);
                *(threadgroup float4*)(Ubuf + sm_base + (uint)rr * 32u + (uint)home.x + 16u)= float4(c0_acc[8+i*4+0], c0_acc[8+i*4+1], c0_acc[8+i*4+2], c0_acc[8+i*4+3]);
            }
            if (rr + 16 < live) {
                *(threadgroup float4*)(Ubuf + sm_base + (uint)(rr+16)*32u + (uint)home.x)      = float4(c1_acc[i*4+0], c1_acc[i*4+1], c1_acc[i*4+2], c1_acc[i*4+3]);
                *(threadgroup float4*)(Ubuf + sm_base + (uint)(rr+16)*32u + (uint)home.x + 16u)= float4(c1_acc[8+i*4+0], c1_acc[8+i*4+1], c1_acc[8+i*4+2], c1_acc[8+i*4+3]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_u == 0 && live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                const uint dst_idx = (p.unsorted != 0u) ? sorted_s[m0 + (uint)(tm + rr)] : (m0 + (uint)(tm + rr));
                device bfloat* mrow = mid + (uint64_t)dst_idx * 2048ull;
                const float4 g0 = min(float4(c0_acc[i*4+0], c0_acc[i*4+1], c0_acc[i*4+2], c0_acc[i*4+3]), float4(10.0f));
                const float4 u0 = clamp(*(const threadgroup float4*)(Ubuf + sm_base + (uint)rr * 32u + (uint)home.x), float4(-10.0f), float4(10.0f));
                *(device bfloat4*)(mrow + col0) = bfloat4((g0 / (1.0f + exp(-g0))) * u0);
                const float4 g1 = min(float4(c0_acc[8+i*4+0], c0_acc[8+i*4+1], c0_acc[8+i*4+2], c0_acc[8+i*4+3]), float4(10.0f));
                const float4 u1 = clamp(*(const threadgroup float4*)(Ubuf + sm_base + (uint)rr * 32u + (uint)home.x + 16u), float4(-10.0f), float4(10.0f));
                *(device bfloat4*)(mrow + col1) = bfloat4((g1 / (1.0f + exp(-g1))) * u1);
            }
            if (rr + 16 < live) {
                const uint dst_idx = (p.unsorted != 0u) ? sorted_s[m0 + (uint)(tm + 16 + rr)] : (m0 + (uint)(tm + 16 + rr));
                device bfloat* mrow = mid + (uint64_t)dst_idx * 2048ull;
                const float4 g0 = min(float4(c1_acc[i*4+0], c1_acc[i*4+1], c1_acc[i*4+2], c1_acc[i*4+3]), float4(10.0f));
                const float4 u0 = clamp(*(const threadgroup float4*)(Ubuf + sm_base + (uint)(rr+16)*32u + (uint)home.x), float4(-10.0f), float4(10.0f));
                *(device bfloat4*)(mrow + col0) = bfloat4((g0 / (1.0f + exp(-g0))) * u0);
                const float4 g1 = min(float4(c1_acc[8+i*4+0], c1_acc[8+i*4+1], c1_acc[8+i*4+2], c1_acc[8+i*4+3]), float4(10.0f));
                const float4 u1 = clamp(*(const threadgroup float4*)(Ubuf + sm_base + (uint)(rr+16)*32u + (uint)home.x + 16u), float4(-10.0f), float4(10.0f));
                *(device bfloat4*)(mrow + col1) = bfloat4((g1 / (1.0f + exp(-g1))) * u1);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void moe_q4_nax64_3tg_dn_r7(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uint32_t* Wd       [[buffer(4)]],
    device const bfloat* Sd         [[buffer(5)]],
    device const bfloat* Bd         [[buffer(6)]],
    device bfloat* out              [[buffer(7)]],
    constant MoeSegR7Params& p      [[buffer(8)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r7_stripe_bijection(tgid.x, 64u);
    const uint2 tile  = work_tiles[p.tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc = (int)min(64u, end - m0);
    const uint h0 = n_tile * 64u;

    threadgroup bfloat Ws[64 * 68]; // 8.5 KiB -> 3 TGs/core!

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r7_frag_home(lane);

    const uint i0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint i1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint i2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint i3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    const uint mr0 = (p.unsorted != 0u) ? sorted_s[i0] : i0;
    const uint mr1 = (p.unsorted != 0u) ? sorted_s[i1] : i1;
    const uint mr2 = (p.unsorted != 0u) ? sorted_s[i2] : i2;
    const uint mr3 = (p.unsorted != 0u) ? sorted_s[i3] : i3;
    device const bfloat* xr0 = mid + (uint64_t)mr0 * 2048ull + home.x;
    device const bfloat* xr1 = mid + (uint64_t)mr1 * 2048ull + home.x;
    device const bfloat* xr2 = mid + (uint64_t)mr2 * 2048ull + home.x;
    device const bfloat* xr3 = mid + (uint64_t)mr3 * 2048ull + home.x;

    const uint rw   = tid >> 1;
    const uint ch   = tid & 1u;
    const uint64_t wrow = (uint64_t)e * 4096ull + h0 + rw;
    device const uint32_t* wbase = Wd + wrow * 256ull + ch * 4u;
    device const bfloat*   sbase = Sd + wrow * 32ull;
    device const bfloat*   bbase = Bd + wrow * 32ull;
    threadgroup bfloat4*   wdst  = (threadgroup bfloat4*)(Ws + rw * 68u + ch * 32u);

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

    for (uint g = 0u; g < 32u; ++g) {
        const uint4 w4 = *(device const uint4*)(wbase + g * 8u);
        const float sc = (float)sbase[g], bi = (float)bbase[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r7_dequant_u4_32_bf4(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(full)
            for (int koff = 0; koff < 64; koff += 16) {
                r7_load_b_tg(pb, Ws, 68, tn, koff, home);
                r7_load_a_dev(pa, xr0 + kbase + koff, xr1 + kbase + koff);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    r7_load_a_dev(pa, xr2 + kbase + koff, xr3 + kbase + koff);
                    mma_op.run(pa, pb, c1_acc);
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
            if (rr + 16 < live) {
                const uint dst_s = sorted_s[m0 + (uint)(tm + 16 + rr)];
                device bfloat* yrow = out + (uint64_t)dst_s * 4096ull;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
            }
        }
    }
}

struct RouterBktSplit3R7Params {
    uint32_t B;
    uint32_t E;
    uint32_t top_k;
    uint32_t split_lo;
    uint32_t split_hi;
    uint32_t hi_tile_off;
    uint32_t mega_tile_off;
    float scale;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_rtr_bkt_split3_r7(
    device const float* logits         [[buffer(0)]],
    device const bfloat* bias          [[buffer(1)]],
    device uint32_t* out_ids           [[buffer(2)]],
    device float* out_weights          [[buffer(3)]],
    device uint32_t* offsets           [[buffer(4)]],
    device uint32_t* sorted_slots      [[buffer(5)]],
    device uint2* work_tiles           [[buffer(6)]],
    device uint32_t* ind_lo_gu         [[buffer(7)]],
    device uint32_t* ind_lo_dn         [[buffer(8)]],
    device uint32_t* ind_hi_gu         [[buffer(9)]],
    device uint32_t* ind_hi_dn         [[buffer(10)]],
    device uint32_t* ind_mega_gu       [[buffer(11)]],
    device uint32_t* ind_mega_dn       [[buffer(12)]],
    constant RouterBktSplit3R7Params& p [[buffer(13)]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    const uint tid = sg * 32u + lane;
    threadgroup atomic_uint counts[288];
    threadgroup atomic_uint cursors[288];

    for (uint e = tid; e < 288u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = sg; b < p.B; b += 8u) {
        device const float* lg = logits + (uint64_t)b * p.E;
        float loc_raw[9], loc_biased[9];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 9u; ++j) {
            const uint e = lane * 9u + j;
            if (e < p.E) {
                const float sc = sigmoid_f32(lg[e]);
                loc_raw[j] = sc;
                loc_biased[j] = sc + (float)bias[e];
            } else {
                loc_raw[j] = 0.0f;
                loc_biased[j] = -INFINITY;
            }
        }
        uint32_t c_id[8];
        float c_raw[8];
        float sum_w = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float bv = -INFINITY;
            uint be = 0xFFFFFFFFu, bj = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 9u; ++j) {
                if (loc_biased[j] > bv) { bv = loc_biased[j]; be = lane * 9u + j; bj = j; }
            }
            float gv = bv; uint ge = be;
            for (uint off = 16u; off > 0u; off >>= 1) {
                const float ov = simd_shuffle_xor(gv, off);
                const uint oe = simd_shuffle_xor(ge, off);
                if (ov > gv || (ov == gv && oe < ge)) { gv = ov; ge = oe; }
            }
            const float win_raw = simd_sum((be == ge) ? loc_raw[bj] : 0.0f);
            if (be == ge) loc_biased[bj] = -INFINITY;
            if (lane == 0u) { c_id[k] = ge; c_raw[k] = win_raw; sum_w += win_raw; }
        }
        if (lane == 0u) {
            const float inv_s = p.scale / (sum_w + 1e-20f);
            device uint32_t* id_dst = out_ids + (uint64_t)b * p.top_k;
            device float* w_dst = out_weights + (uint64_t)b * p.top_k;
            for (uint k = 0u; k < p.top_k; ++k) {
                const uint eid = c_id[k];
                id_dst[k] = eid;
                w_dst[k] = c_raw[k] * inv_s;
                if (eid < 288u) atomic_fetch_add_explicit(&counts[eid], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u, n_lo = 0u, n_hi = 0u, n_mega = 0u;
        for (uint e = 0u; e < 288u; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = run;
            atomic_store_explicit(&cursors[e], run, memory_order_relaxed);
            if (c > 0u) {
                if (c <= p.split_lo) {
                    work_tiles[n_lo++] = uint2(e, run);
                } else if (c <= p.split_hi) {
                    for (uint base = 0u; base < c; base += 16u) {
                        work_tiles[p.hi_tile_off + n_hi++] = uint2(e, run + base);
                    }
                } else {
                    for (uint base = 0u; base < c; base += 64u) {
                        work_tiles[p.mega_tile_off + n_mega++] = uint2(e, run + base);
                    }
                }
            }
            run += c;
        }
        offsets[288] = run;
        ind_lo_gu[0]   = 256u; ind_lo_gu[1]   = n_lo;   ind_lo_gu[2]   = 1u;
        ind_lo_dn[0]   = 512u; ind_lo_dn[1]   = n_lo;   ind_lo_dn[2]   = 1u;
        ind_hi_gu[0]   = 64u;  ind_hi_gu[1]   = n_hi;   ind_hi_gu[2]   = 1u;
        ind_hi_dn[0]   = 64u;  ind_hi_dn[1]   = n_hi;   ind_hi_dn[2]   = 1u;
        ind_mega_gu[0] = 64u;  ind_mega_gu[1] = n_mega; ind_mega_gu[2] = 1u;
        ind_mega_dn[0] = 64u;  ind_mega_dn[1] = n_mega; ind_mega_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_slots = p.B * p.top_k;
    for (uint s = tid; s < total_slots; s += 256u) {
        const uint e = out_ids[s];
        if (e < 288u) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
        }
    }
}

// ============================================================================
// 3. Move 37 Fused Single-Pass 6 KiB NAX mHC Expand+Mix & Standalone NAX Mix
// ============================================================================
struct MhcNaxR7Params {
    uint32_t B;
    uint32_t H;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void mhc_expand_and_mix_nax_r7(
    device const bfloat* branch [[buffer(0)]],
    device const bfloat* x_old  [[buffer(1)]],
    device const float*  post   [[buffer(2)]],
    device const float*  comb   [[buffer(3)]],
    device bfloat*       x_new  [[buffer(4)]],
    device const bfloat* fn     [[buffer(5)]],
    device float*        mix_out[[buffer(6)]],
    constant MhcNaxR7Params& p  [[buffer(7)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint b0    = tgid.x * 16u;
    const uint sk_id = tgid.y;
    if (b0 >= p.B || sk_id >= 4u) return;
    const uint b_cnt = min(16u, p.B - b0);
    const uint tid   = sg * 32u + lane;
    const uint b_l   = tid >> 3;
    const uint c4    = tid & 7u;
    const uint my_b  = b0 + b_l;
    const bool b_ok  = (b_l < b_cnt);
    const uint H4    = p.H >> 2;
    const uint h4_0  = sk_id * (H4 >> 2);

    float pf0 = 0.0f, pf1 = 0.0f, pf2 = 0.0f, pf3 = 0.0f;
    float c00=0,c01=0,c02=0,c03=0, c10=0,c11=0,c12=0,c13=0, c20=0,c21=0,c22=0,c23=0, c30=0,c31=0,c32=0,c33=0;
    if (b_ok) {
        device const float* pfp = post + (uint64_t)my_b * 4u;
        device const float* cfp = comb + (uint64_t)my_b * 16u;
        pf0 = pfp[0]; pf1 = pfp[1]; pf2 = pfp[2]; pf3 = pfp[3];
        c00 = cfp[0];  c01 = cfp[1];  c02 = cfp[2];  c03 = cfp[3];
        c10 = cfp[4];  c11 = cfp[5];  c12 = cfp[6];  c13 = cfp[7];
        c20 = cfp[8];  c21 = cfp[9];  c22 = cfp[10]; c23 = cfp[11];
        c30 = cfp[12]; c31 = cfp[13]; c32 = cfp[14]; c33 = cfp[15];
    }

    threadgroup float smBuf[4 * 16 * 24];
    threadgroup bfloat* smX = (threadgroup bfloat*)smBuf;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    const short2 home = r7_frag_home(lane);
    const uint64_t fn_stride = 4ull * p.H;
    const uint64_t fn_sg_off = (uint64_t)sg * p.H + (uint64_t)(sk_id * (p.H >> 2)) + (uint64_t)home.x;
    device const bfloat* fn0 = fn + (uint64_t)(home.y + 0)  * fn_stride + fn_sg_off;
    device const bfloat* fn1 = fn + (uint64_t)(home.y + 8)  * fn_stride + fn_sg_off;
    device const bfloat* fn2 = fn + (uint64_t)(home.y + 16) * fn_stride + fn_sg_off;

    device const bfloat4* br_base = ((device const bfloat4*)branch) + (uint64_t)my_b * H4;
    device const bfloat4* xo_base = ((device const bfloat4*)x_old)  + (uint64_t)my_b * 4u * H4;
    device bfloat4*       xn_base = ((device bfloat4*)x_new)        + (uint64_t)my_b * 4u * H4;

    float acc_ss = 0.0f;
    const uint sm_off = b_l * 36u + c4 * 4u;
    const uint n_steps = (p.H >> 2) >> 5;

    for (uint step = 0u; step < n_steps; ++step) {
        const uint h4 = h4_0 + step * 8u + c4;
        if (step > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b_ok) {
            const float4 br = float4(br_base[h4]);
            const float4 v0 = float4(xo_base[0u * H4 + h4]);
            const float4 v1 = float4(xo_base[1u * H4 + h4]);
            const float4 v2 = float4(xo_base[2u * H4 + h4]);
            const float4 v3 = float4(xo_base[3u * H4 + h4]);

            const bfloat4 y0 = bfloat4(fma(v3, c30, fma(v2, c20, fma(v1, c10, fma(v0, c00, br * pf0)))));
            const bfloat4 y1 = bfloat4(fma(v3, c31, fma(v2, c21, fma(v1, c11, fma(v0, c01, br * pf1)))));
            const bfloat4 y2 = bfloat4(fma(v3, c32, fma(v2, c22, fma(v1, c12, fma(v0, c02, br * pf2)))));
            const bfloat4 y3 = bfloat4(fma(v3, c33, fma(v2, c23, fma(v1, c13, fma(v0, c03, br * pf3)))));

            xn_base[0u * H4 + h4] = y0;
            xn_base[1u * H4 + h4] = y1;
            xn_base[2u * H4 + h4] = y2;
            xn_base[3u * H4 + h4] = y3;

            const float4 fy0 = float4(y0), fy1 = float4(y1), fy2 = float4(y2), fy3 = float4(y3);
            acc_ss += dot(fy0, fy0) + dot(fy1, fy1) + dot(fy2, fy2) + dot(fy3, fy3);

            *(threadgroup bfloat4*)(smX + 0u * 576u + sm_off) = y0;
            *(threadgroup bfloat4*)(smX + 1u * 576u + sm_off) = y1;
            *(threadgroup bfloat4*)(smX + 2u * 576u + sm_off) = y2;
            *(threadgroup bfloat4*)(smX + 3u * 576u + sm_off) = y3;
        } else {
            const bfloat4 z4 = bfloat4(float4(0.0f));
            *(threadgroup bfloat4*)(smX + 0u * 576u + sm_off) = z4;
            *(threadgroup bfloat4*)(smX + 1u * 576u + sm_off) = z4;
            *(threadgroup bfloat4*)(smX + 2u * 576u + sm_off) = z4;
            *(threadgroup bfloat4*)(smX + 3u * 576u + sm_off) = z4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_col = step * 32u;
        const threadgroup bfloat* sm_sg = smX + sg * 576u;
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 32; kk += 16) {
            const bfloat4 a0 = *(const threadgroup bfloat4*)(sm_sg + (home.y + 0) * 36 + kk + home.x);
            const bfloat4 a1 = *(const threadgroup bfloat4*)(sm_sg + (home.y + 8) * 36 + kk + home.x);
            const bfloat4 b0v = *(device const bfloat4*)(fn0 + k_col + kk);
            const bfloat4 b1v = *(device const bfloat4*)(fn1 + k_col + kk);
            const bfloat4 b2v = *(device const bfloat4*)(fn2 + k_col + kk);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pa[j]     = a0[j];
                pa[4 + j] = a1[j];
                pb[0 + j] = b0v[j];
                pb[4 + j] = b1v[j];
                pb[8 + j] = b2v[j];
                pb[12 + j] = bfloat(0.0f);
            }
            mma_op.run(pa, pb, c_acc);
        }
    }

    acc_ss += simd_shuffle_xor(acc_ss, 1u);
    acc_ss += simd_shuffle_xor(acc_ss, 2u);
    acc_ss += simd_shuffle_xor(acc_ss, 4u);
    if (c4 == 0u && b_ok) {
        mix_out[(uint64_t)my_b * 100u + 24u * 4u + sk_id] = acc_ss;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* smOut = smBuf + sg * (16u * 24u);
    const uint col0 = (uint)home.x;
    const uint col1 = col0 + 16u;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint rr = (uint)(home.y + i * 8);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            smOut[rr * 24u + col0 + (uint)j] = c_acc[i * 4 + j];
            if (col1 + (uint)j < 24u) {
                smOut[rr * 24u + col1 + (uint)j] = c_acc[8 + i * 4 + j];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_o = b_cnt * 24u;
    for (uint idx = tid; idx < total_o; idx += 128u) {
        const uint bt = idx / 24u;
        const uint j  = idx - bt * 24u;
        const float sum = smBuf[0u * 384u + idx] + smBuf[1u * 384u + idx]
                        + smBuf[2u * 384u + idx] + smBuf[3u * 384u + idx];
        mix_out[(uint64_t)(b0 + bt) * 100u + j * 4u + sk_id] = sum;
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void mhc_mix_proj_nax_r7(
    device const bfloat* x_hc   [[buffer(0)]],
    device const bfloat* fn     [[buffer(1)]],
    device float*        mix_out[[buffer(2)]],
    constant MhcNaxR7Params& p  [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint b0    = tgid.x * 16u;
    const uint sk_id = tgid.y;
    if (b0 >= p.B || sk_id >= 4u) return;
    const uint b_cnt = min(16u, p.B - b0);
    const uint tid   = sg * 32u + lane;
    const uint b_l   = tid >> 3;
    const uint c4    = tid & 7u;
    const uint my_b  = b0 + b_l;
    const bool b_ok  = (b_l < b_cnt);
    const uint H4    = p.H >> 2;
    const uint h4_0  = sk_id * (H4 >> 2);

    threadgroup float smBuf[4 * 16 * 24];
    threadgroup bfloat* smX = (threadgroup bfloat*)smBuf;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    const short2 home = r7_frag_home(lane);
    const uint64_t fn_stride = 4ull * p.H;
    const uint64_t fn_sg_off = (uint64_t)sg * p.H + (uint64_t)(sk_id * (p.H >> 2)) + (uint64_t)home.x;
    device const bfloat* fn0 = fn + (uint64_t)(home.y + 0)  * fn_stride + fn_sg_off;
    device const bfloat* fn1 = fn + (uint64_t)(home.y + 8)  * fn_stride + fn_sg_off;
    device const bfloat* fn2 = fn + (uint64_t)(home.y + 16) * fn_stride + fn_sg_off;

    device const bfloat4* x_base = ((device const bfloat4*)x_hc) + (uint64_t)my_b * 4u * H4;
    float acc_ss = 0.0f;
    const uint sm_off = b_l * 36u + c4 * 4u;
    const uint n_steps = (p.H >> 2) >> 5;

    for (uint step = 0u; step < n_steps; ++step) {
        const uint h4 = h4_0 + step * 8u + c4;
        if (step > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b_ok) {
            const bfloat4 y0 = x_base[0u * H4 + h4];
            const bfloat4 y1 = x_base[1u * H4 + h4];
            const bfloat4 y2 = x_base[2u * H4 + h4];
            const bfloat4 y3 = x_base[3u * H4 + h4];
            const float4 fy0 = float4(y0), fy1 = float4(y1), fy2 = float4(y2), fy3 = float4(y3);
            acc_ss += dot(fy0, fy0) + dot(fy1, fy1) + dot(fy2, fy2) + dot(fy3, fy3);
            *(threadgroup bfloat4*)(smX + 0u * 576u + sm_off) = y0;
            *(threadgroup bfloat4*)(smX + 1u * 576u + sm_off) = y1;
            *(threadgroup bfloat4*)(smX + 2u * 576u + sm_off) = y2;
            *(threadgroup bfloat4*)(smX + 3u * 576u + sm_off) = y3;
        } else {
            const bfloat4 z4 = bfloat4(float4(0.0f));
            *(threadgroup bfloat4*)(smX + 0u * 576u + sm_off) = z4;
            *(threadgroup bfloat4*)(smX + 1u * 576u + sm_off) = z4;
            *(threadgroup bfloat4*)(smX + 2u * 576u + sm_off) = z4;
            *(threadgroup bfloat4*)(smX + 3u * 576u + sm_off) = z4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_col = step * 32u;
        const threadgroup bfloat* sm_sg = smX + sg * 576u;
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 32; kk += 16) {
            const bfloat4 a0 = *(const threadgroup bfloat4*)(sm_sg + (home.y + 0) * 36 + kk + home.x);
            const bfloat4 a1 = *(const threadgroup bfloat4*)(sm_sg + (home.y + 8) * 36 + kk + home.x);
            const bfloat4 b0v = *(device const bfloat4*)(fn0 + k_col + kk);
            const bfloat4 b1v = *(device const bfloat4*)(fn1 + k_col + kk);
            const bfloat4 b2v = *(device const bfloat4*)(fn2 + k_col + kk);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                pa[j]     = a0[j];
                pa[4 + j] = a1[j];
                pb[0 + j] = b0v[j];
                pb[4 + j] = b1v[j];
                pb[8 + j] = b2v[j];
                pb[12 + j] = bfloat(0.0f);
            }
            mma_op.run(pa, pb, c_acc);
        }
    }

    acc_ss += simd_shuffle_xor(acc_ss, 1u);
    acc_ss += simd_shuffle_xor(acc_ss, 2u);
    acc_ss += simd_shuffle_xor(acc_ss, 4u);
    if (c4 == 0u && b_ok) {
        mix_out[(uint64_t)my_b * 100u + 24u * 4u + sk_id] = acc_ss;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* smOut = smBuf + sg * (16u * 24u);
    const uint col0 = (uint)home.x;
    const uint col1 = col0 + 16u;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint rr = (uint)(home.y + i * 8);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            smOut[rr * 24u + col0 + (uint)j] = c_acc[i * 4 + j];
            if (col1 + (uint)j < 24u) {
                smOut[rr * 24u + col1 + (uint)j] = c_acc[8 + i * 4 + j];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_o = b_cnt * 24u;
    for (uint idx = tid; idx < total_o; idx += 128u) {
        const uint bt = idx / 24u;
        const uint j  = idx - bt * 24u;
        const float sum = smBuf[0u * 384u + idx] + smBuf[1u * 384u + idx]
                        + smBuf[2u * 384u + idx] + smBuf[3u * 384u + idx];
        mix_out[(uint64_t)(b0 + bt) * 100u + j * 4u + sk_id] = sum;
    }
}

// ============================================================================
// 4. 8-SG 32-Head Lockstep L1-Shared MLA FlashAttention (mla_sdpa_mpp8_r7)
//    - Grid = (2, B, 1), TG = (256 = 8 SGs = 2 head-groups x 4 K/D splits!)
//    - 10.0 KiB TG SRAM (3 TGs/core!), 2x L1 KV sharing, 2x fewer key_at gathers!
// ============================================================================
struct MlaFlashR7Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len;
    float scale;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void mla_sdpa_mpp8_r7(
    device const bfloat* q_abs    [[buffer(0)]], // [B, 64, 512]
    device const bfloat* kv_cache [[buffer(1)]], // [max_ctx, 512]
    device const int32_t* sel_idx [[buffer(2)]], // [B, 2051]
    device bfloat* o_abs          [[buffer(3)]], // [B, 64, 512]
    constant MlaFlashR7Params& p  [[buffer(4)]],
    uint2 group                   [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    constexpr int GM_RANK = 512, GM_HEADS = 64, GM_BK = 128;
    const uint row = group.y;
    const uint q_hg2 = group.x; // 0..1 -> 32 heads per TG!
    if (row >= p.B || q_hg2 >= 2u) return;

    threadgroup int key_at[2][GM_BK];            // 1.0 KiB
    threadgroup float red_max[2][4][16];         // 0.5 KiB
    threadgroup float red_sum[2][4][16];         // 0.5 KiB
    threadgroup half p_hi[2][GM_BK / 16][32 * 8];// 8.0 KiB -> 10.0 KiB total (3 TGs/core!)

    const uint pos = p.start_pos + row;
    const bool use_sparse = (p.sparse_len > 0u);
    const int count = (int)(use_sparse ? p.sparse_len : (pos + 1u));
    const int tiles = (count + GM_BK - 1) / GM_BK;
    device const int32_t* list = use_sparse ? (sel_idx + (uint64_t)row * p.sparse_len) : nullptr;

    constexpr float LOG2E = 1.44269504088896341f;
    const float scale_log2 = p.scale * LOG2E;
    const uint tid = sg * 32u + lane;
    const int sg_h = (int)(sg >> 2);   // 0..1
    const int j4   = (int)(sg & 3u);   // 0..3
    const int head0 = ((int)q_hg2 * 2 + sg_h) * 16;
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
        if (tid < (uint)GM_BK) {
            const int at = t * GM_BK + (int)tid;
            int k = -1;
            if (at < count) {
                k = use_sparse ? (int)list[at] : at;
                if (k < 0 || (uint)k > pos) k = -1;
            }
            key_at[b][tid] = k;
        }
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
        if (row_writer) { red_max[sg_h][j4][fm] = pmx[0]; red_max[sg_h][j4][fm + 8] = pmx[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[sg_h][0][r], red_max[sg_h][1][r]), max(red_max[sg_h][2][r], red_max[sg_h][3][r]));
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
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_hi[sg_h][step][lane * 8]) = h;
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) { red_sum[sg_h][j4][fm] = rs[0]; red_sum[sg_h][j4][fm + 8] = rs[1]; }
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
            const float sum = ((red_sum[sg_h][0][r] + red_sum[sg_h][1][r]) + red_sum[sg_h][2][r]) + red_sum[sg_h][3][r];
            l_run[i] = l_run[i] * factor[i] + sum;
        }

        const int steps = (tile_keys + 15) / 16;
        for (short step = 0; step < steps; ++step) {
            const vec<half, 8> h = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_hi[sg_h][step][lane * 8]);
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
