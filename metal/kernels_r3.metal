#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r3.metal — GLM-5.3-Flash Move 37 Round 3 M5 Ultra Super-Kernels
// Credits:
//   - BM=128 BK=128 Ws[64*136] 0x4300 bitwise BF16 dequant, direct-gather MoE
//     FFN, and 8-bit 256-bin byte-radix top-k adapted from @LazyLocalLLM
//     (opt-v8b, https://github.com/LazyLocalLLM/glm53-m5-ultra) building on
//     @u1tra_instinct (drowzeys) and @ashxhart (TensorFold).
// ============================================================================

inline uint r3_stripe_bijection(uint tid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tid;
    const uint q = num_tiles / S;
    const uint r = num_tiles - q * S;
    const uint col = tid % S;
    const uint row = tid / S;
    return col * q + min(col, r) + row;
}

inline void r3_dequant_u4_32_bf4(uint4 w4, float sc, float bi, threadgroup bfloat4* dst) {
    const float b_off = bi - 128.0f * sc;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 4; ++i) {
        const uint w = w4[i];
        const ushort4 n0 = ushort4(w & 15u, (w >> 4) & 15u, (w >> 8) & 15u, (w >> 12) & 15u);
        const ushort4 n1 = ushort4((w >> 16) & 15u, (w >> 20) & 15u, (w >> 24) & 15u, (w >> 28) & 15u);
        dst[2 * i + 0] = bfloat4(fma(float4(as_type<bfloat4>(n0 | ushort4(0x4300u))), sc, b_off));
        dst[2 * i + 1] = bfloat4(fma(float4(as_type<bfloat4>(n1 | ushort4(0x4300u))), sc, b_off));
    }
}

inline void r3_dequant_u8_32_bf4(device const uchar* wp, float sc, float bi, threadgroup bfloat4* dst) {
    const uint4 a = *(device const uint4*)(wp);
    const uint4 b = *(device const uint4*)(wp + 16u);
    dst[0] = bfloat4(fma(float4(as_type<uchar4>(a.x)), sc, bi));
    dst[1] = bfloat4(fma(float4(as_type<uchar4>(a.y)), sc, bi));
    dst[2] = bfloat4(fma(float4(as_type<uchar4>(a.z)), sc, bi));
    dst[3] = bfloat4(fma(float4(as_type<uchar4>(a.w)), sc, bi));
    dst[4] = bfloat4(fma(float4(as_type<uchar4>(b.x)), sc, bi));
    dst[5] = bfloat4(fma(float4(as_type<uchar4>(b.y)), sc, bi));
    dst[6] = bfloat4(fma(float4(as_type<uchar4>(b.z)), sc, bi));
    dst[7] = bfloat4(fma(float4(as_type<uchar4>(b.w)), sc, bi));
}

inline short2 r3_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm); // .x = col (0,4,8,12), .y = row (0..7)
}

template <typename P>
inline void r3_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
    const threadgroup bfloat* q0 = Ws + (tn + home.y) * ld + (koff + home.x);
    const bfloat4 r0 = *(const threadgroup bfloat4*)q0;
    const bfloat4 r1 = *(const threadgroup bfloat4*)(q0 + 8 * ld);
    const threadgroup bfloat* q1 = Ws + (tn + 16 + home.y) * ld + (koff + home.x);
    const bfloat4 r2 = *(const threadgroup bfloat4*)q1;
    const bfloat4 r3 = *(const threadgroup bfloat4*)(q1 + 8 * ld);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[j] = r0[j]; pb[4 + j] = r1[j];
        pb[8 + j] = r2[j]; pb[12 + j] = r3[j];
    }
}

template <typename P>
inline void r3_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

struct MoeSegR3Params {
    uint32_t top_k; // 8
    uint32_t N;     // 2048 (gu) or 4096 (down)
    uint32_t K;     // 4096 (gu) or 2048 (down)
};

// ============================================================================
// 1. Direct-Gather BM=128 BN=64(32G+32U) BK=128 Ws[64*136] 0x4300 MoE Gate+Up+LimitedSwiGLU(10.0)
//    - Eliminates moe_gather_sorted_x completely!
//    - Zero TG SwiGLU epilogue (each SG holds matching Gate+Up in registers!)
//    - Grid indirect = (64, n_tiles, 1), TG = (256 = 8 SGs)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_pf_up_seg128_r3(
    device const bfloat* x_norm     [[buffer(0)]], // [B, 4096]
    device const uint32_t* offsets  [[buffer(1)]], // [289]
    device const uint32_t* sorted_s [[buffer(2)]], // [B * 8] (slot = tok * 8 + k)
    device const uint2* work_tiles  [[buffer(3)]], // (e, base)
    device const uint32_t* Wg       [[buffer(4)]], // [288, 2048, 512] u32
    device const bfloat* Sg         [[buffer(5)]], // [288, 2048, 64]
    device const bfloat* Bg         [[buffer(6)]], // [288, 2048, 64]
    device const uint32_t* Wu       [[buffer(7)]],
    device const bfloat* Su         [[buffer(8)]],
    device const bfloat* Bu         [[buffer(9)]],
    device bfloat* mid_sorted       [[buffer(10)]], // [B * 8, 2048]
    constant MoeSegR3Params& p      [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint2 grid_dim                  [[threadgroups_per_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r3_stripe_bijection(tgid.x, 64u); // 0..63 (2048 / 32)
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc = (int)min(128u, end - m0);
    const uint n0 = n_tile * 32u;

    threadgroup bfloat Ws[64 * 136]; // 17.0 KiB, padded stride 136 = zero bank conflicts

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r3_frag_home(lane);

    uint64_t a_off[2][2];
    #pragma clang loop unroll(full)
    for (short m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = min(tm + m * 16 + home.y + i * 8, mc - 1);
            const uint tok = sorted_s[m0 + (uint)r] >> 3; // top_k = 8
            a_off[m][i] = (uint64_t)tok * 4096ull + (uint64_t)home.x;
        }
    }

    const uint rw    = tid >> 2;          // 0..63
    const uint ch    = tid & 3u;          // 0..3
    const uint goff  = ch >> 1;           // 0 or 1
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u); // 0..31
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
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint g = 0u; g < 64u; g += 2u) {
        const uint4 w4 = *(device const uint4*)(wbase + g * 8u);
        const float sc = (float)sbase[g], bi = (float)bbase[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r3_dequant_u4_32_bf4(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            device const bfloat* xg = x_norm + (uint64_t)g * 64ull;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r3_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r3_load_a_dev(pa, xg + koff + a_off[0][0], xg + koff + a_off[0][1]);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r3_load_a_dev(pa, xg + koff + a_off[1][0], xg + koff + a_off[1][1]);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col_base = n0 + (uint)sg_n * 16u + (uint)home.x;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r0 = home.y + i * 8;
            if (r0 < live) {
                bfloat4 o4;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    float gv = (float)(bfloat)c0_acc[i * 4 + j];
                    float uv = (float)(bfloat)c0_acc[8 + i * 4 + j];
                    o4[j] = (bfloat)limited_swiglu_f32(gv, uv, 10.0f);
                }
                *(device bfloat4*)(mid_sorted + (uint64_t)(m0 + (uint)(tm + r0)) * 2048ull + col_base) = o4;
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int r1 = 16 + home.y + i * 8;
                if (r1 < live) {
                    bfloat4 o4;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        float gv = (float)(bfloat)c1_acc[i * 4 + j];
                        float uv = (float)(bfloat)c1_acc[8 + i * 4 + j];
                        o4[j] = (bfloat)limited_swiglu_f32(gv, uv, 10.0f);
                    }
                    *(device bfloat4*)(mid_sorted + (uint64_t)(m0 + (uint)(tm + r1)) * 2048ull + col_base) = o4;
                }
            }
        }
    }
}

// ============================================================================
// 2. BM=128 BN=64 BK=128 Ws[64*136] 0x4300 MoE Down (K=2048, N=4096 = 64 N-tiles)
//    Direct scatter to out[sorted_s[m0 + r], col] -> zero extra reorder!
//    Grid indirect = (64, n_tiles, 1), TG = (256 = 8 SGs)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_pf_dn_seg128_r3(
    device const bfloat* mid_sorted [[buffer(0)]], // [B * 8, 2048]
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uint32_t* Wd       [[buffer(4)]], // [288, 4096, 256] u32
    device const bfloat* Sd         [[buffer(5)]], // [288, 4096, 32]
    device const bfloat* Bd         [[buffer(6)]], // [288, 4096, 32]
    device bfloat* out              [[buffer(7)]], // [B * 8, 4096]
    constant MoeSegR3Params& p      [[buffer(8)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint2 grid_dim                  [[threadgroups_per_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r3_stripe_bijection(tgid.x, 64u); // 0..63 (4096 / 64)
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc = (int)min(128u, end - m0);
    const uint h0 = n_tile * 64u;

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r3_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)(m0 + (uint)r0) * 2048ull + home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)(m0 + (uint)r1) * 2048ull + home.x;
    device const bfloat* xr2 = mid_sorted + (uint64_t)(m0 + (uint)r2) * 2048ull + home.x;
    device const bfloat* xr3 = mid_sorted + (uint64_t)(m0 + (uint)r3) * 2048ull + home.x;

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
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint g = 0u; g < 32u; g += 2u) {
        const uint4 w4 = *(device const uint4*)(wbase + g * 8u);
        const float sc = (float)sbase[g], bi = (float)bbase[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r3_dequant_u4_32_bf4(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r3_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r3_load_a_dev(pa, xr0 + kbase + koff, xr1 + kbase + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r3_load_a_dev(pa, xr2 + kbase + koff, xr3 + kbase + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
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
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    const uint dst_s = sorted_s[m0 + (uint)(tm + rr)];
                    device bfloat* yrow = out + (uint64_t)dst_s * 4096ull;
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 3. BM=128 BN=64 BK=128 Ws[64*136] 0x4300 Q4 & Fast Q8 Dense Affine NAX
//    Grid = (ceil(N/64), ceil(M/128), 1), TG = (256 = 8 SGs)
// ============================================================================
struct AffineSegR3Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;    // multiple of 128
    uint32_t bits; // 4 or 8
    uint32_t flags;// bit0: out_f32
};

[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_affine_nax_seg128_r3(
    device const bfloat* A        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device const bfloat* S        [[buffer(2)]],
    device const bfloat* Bi       [[buffer(3)]],
    device uchar* C_raw           [[buffer(4)]],
    constant AffineSegR3Params& p [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = r3_stripe_bijection(tgid.x, num_n) * 64u;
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
    const short2 home = r3_frag_home(lane);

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

    for (uint g = 0u; g < n_grp; g += 2u) {
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            const float sc = (float)s_row[g], bi = (float)b_row[g];
            if (p.bits == 4u) {
                const uint4 w4 = *(device const uint4*)(w_row + ((g * 64u + ch * 32u) >> 1));
                r3_dequant_u4_32_bf4(w4, sc, bi, wdst);
            } else {
                r3_dequant_u8_32_bf4(w_row + (g * 64u + ch * 32u), sc, bi, wdst);
            }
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
                    r3_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r3_load_a_dev(pa, ar0 + kbase + koff, ar1 + kbase + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r3_load_a_dev(pa, ar2 + kbase + koff, ar3 + kbase + koff);
                        mma_op.run(pa, pb, c1_acc);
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
// 4. 8-Bit (256-Bin) Exact Byte-Radix Top-512 Pool Selection (4 passes vs 32!)
//    Grid = (B), TG = (256)
// ============================================================================
struct IdxTopkR3Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t n_pools;
    uint32_t select_pools; // 512
};

inline uint r3_float_to_order_key(float v) {
    uint u = as_type<uint>(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

kernel void mla_indexer_topk_r8(
    device const float* scores   [[buffer(0)]], // [B, n_pools]
    device int32_t* sel_idx      [[buffer(1)]], // [B, 2051]
    constant IdxTopkR3Params& p  [[buffer(2)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos = p.start_pos + b;
    uint vis = pos + 1u;
    uint avail_pools = vis >> 2;
    uint tail = vis & 3u;
    constexpr uint OUT_W = 2051u;
    device int32_t* dst = sel_idx + (uint64_t)b * OUT_W;

    if (avail_pools <= p.select_pools) {
        for (uint i = tid; i < OUT_W; i += 256u) {
            dst[i] = (i < vis) ? (int32_t)i : -1;
        }
        return;
    }

    device const float* sc = scores + (uint64_t)b * p.n_pools;
    threadgroup atomic_uint hist[256];
    threadgroup uint s_prefix, s_mask, s_rem, s_done;
    if (tid == 0u) { s_prefix = 0u; s_mask = 0u; s_rem = p.select_pools; s_done = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (s_done != 0u) break;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pref = s_prefix;
        uint mask = s_mask;
        for (uint pid = tid; pid < avail_pools; pid += 256u) {
            uint key = r3_float_to_order_key(sc[pid]);
            if ((key & mask) == pref) {
                atomic_fetch_add_explicit(&hist[(key >> (uint)shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint first = 255u - 8u * lane;
            uint counts[8];
            uint sum = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                counts[j] = atomic_load_explicit(&hist[first - j], memory_order_relaxed);
                sum += counts[j];
            }
            uint prior = simd_prefix_exclusive_sum(sum);
            uint need = s_rem;
            if (prior < need && need <= prior + sum) {
                for (uint j = 0u; j < 8u; ++j) {
                    if (prior + counts[j] >= need) {
                        uint chosen = first - j;
                        s_prefix = pref | (chosen << (uint)shift);
                        s_mask = mask | (255u << (uint)shift);
                        s_rem = need - prior;
                        if (prior + counts[j] == need) s_done = 1u;
                        break;
                    }
                    prior += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint thresh = s_prefix;

    threadgroup atomic_uint out_cnt;
    if (tid == 0u) atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pid = tid; pid < avail_pools; pid += 256u) {
        if (r3_float_to_order_key(sc[pid]) > thresh) {
            uint k = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (k < p.select_pools) {
                uint base = pid * 4u;
                dst[k*4u+0u] = (int32_t)(base+0u);
                dst[k*4u+1u] = (int32_t)(base+1u);
                dst[k*4u+2u] = (int32_t)(base+2u);
                dst[k*4u+3u] = (int32_t)(base+3u);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pid = tid; pid < avail_pools; pid += 256u) {
        if (r3_float_to_order_key(sc[pid]) == thresh) {
            uint k = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (k < p.select_pools) {
                uint base = pid * 4u;
                dst[k*4u+0u] = (int32_t)(base+0u);
                dst[k*4u+1u] = (int32_t)(base+1u);
                dst[k*4u+2u] = (int32_t)(base+2u);
                dst[k*4u+3u] = (int32_t)(base+3u);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 3u) {
        dst[2048u + tid] = (tid < tail) ? (int32_t)(avail_pools * 4u + tid) : -1;
    }
}

// ============================================================================
// 5. Zero-smK 8-SG Single-Pass FP16 Flash MLA NAX (NoPE, GM_BK=128)
//    Replaces slow smK[16][512] sparse kernel -> 8x fewer barriers, 87+ TFLOPS!
//    Grid = (2, B), TG = (256 = 8 SGs)
// ============================================================================
struct MlaFlashR3Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len; // 0 for dense [0..pos], 2051 for sparse
    float scale;         // 256^-0.5 = 0.0625
};

[[max_total_threads_per_threadgroup(256)]]
kernel void mla_sdpa_mpp_pf_r3(
    device const bfloat* q_abs    [[buffer(0)]], // [B, 64, 512]
    device const bfloat* kv_cache [[buffer(1)]], // [max_ctx, 512]
    device const int32_t* sel_idx [[buffer(2)]], // [B, 2051] (unused if sparse_len==0)
    device bfloat* o_abs          [[buffer(3)]], // [B, 64, 512]
    constant MlaFlashR3Params& p  [[buffer(4)]],
    uint2 group                   [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    constexpr int GM_RANK = 512, GM_HEADS = 64, GM_BK = 128;
    const uint row = group.y;
    const uint half_heads = group.x;
    if (row >= p.B || half_heads >= 2u) return;

    threadgroup int key_at[2][GM_BK];
    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    threadgroup half p_hi[2][GM_BK / 16][32 * 8];

    const uint pos = p.start_pos + row;
    const bool use_sparse = (p.sparse_len > 0u);
    const int count = (int)(use_sparse ? p.sparse_len : (pos + 1u));
    const int tiles = (count + GM_BK - 1) / GM_BK;

    device const int32_t* list = use_sparse ? (sel_idx + (uint64_t)row * p.sparse_len) : nullptr;

    constexpr float LOG2E = 1.44269504088896341f;
    const float scale_log2 = p.scale * LOG2E;
    const uint tid = sg * 32u + lane;
    const int hg = (int)sg / 4;
    const int j4 = (int)sg % 4;
    const int head0 = (int)half_heads * 32 + hg * 16;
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
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

    float m_run[2] = { -FLT_MAX, -FLT_MAX };
    float l_run[2] = { 0.0f, 0.0f };

    device const bfloat* qa_base = q_abs + (uint64_t)row * GM_HEADS * GM_RANK;
    device const bfloat* qr0 = qa_base + (uint64_t)(head0 + fm) * GM_RANK + fn;
    device const bfloat* qr1 = qa_base + (uint64_t)(head0 + fm + 8) * GM_RANK + fn;

    const auto stage = [&](int t, int b) {
        if (tid < uint(GM_BK)) {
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
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (j4 * 32 < tile_keys) {
            int64_t ks[2][2];
            for (short tn = 0; tn < 2; ++tn)
                for (short i = 0; i < 2; ++i)
                    ks[tn][i] = (int64_t)max(key_at[buf][j4 * 32 + tn * 16 + fm + i * 8], 0);
            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < GM_RANK; kk += 16) {
                for (short j = 0; j < 4; ++j) { qa[j] = qr0[kk + j]; qa[4 + j] = qr1[kk + j]; }
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kv4 = *(device const bfloat4*)(kv_cache + ks[tn][i] * GM_RANK + kk + fn);
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
        }

        bool ok[2][4];
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j)
                ok[tn][j] = (key_at[buf][j4 * 32 + tn * 16 + fn + j] >= 0) && (j4 * 32 + tn * 16 + fn + j) < tile_keys;

        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j)
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) { red_max[hg][j4][fm] = pmx[0]; red_max[hg][j4][fm + 8] = pmx[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]), max(red_max[hg][2][r], red_max[hg][3][r]));
            const float candidate = (m == -FLT_MAX) ? -FLT_MAX : (m * scale_log2);
            mnew[i] = max(m_run[i], candidate);
            factor[i] = (m_run[i] == -FLT_MAX) ? 0.0f : fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        for (short tn = 0; tn < 2; ++tn) {
            vec<half, 8> h;
            for (short i = 0; i < 2; ++i)
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j] ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i]) : 0.0f;
                    h[i * 4 + j] = half(e);
                    rs[i] += e;
                }
            const int step = j4 * 2 + tn;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_hi[hg][step][lane * 8]) = h;
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) { red_sum[hg][j4][fm] = rs[0]; red_sum[hg][j4][fm + 8] = rs[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float sum = ((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r];
            l_run[i] = l_run[i] * factor[i] + sum;
        }

        const int steps = (tile_keys + 15) / 16;
        for (short step = 0; step < steps; ++step) {
            const vec<half, 8> h = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_hi[hg][step][lane * 8]);
            for (short e = 0; e < 8; ++e) pa[e] = h[e];
            const int64_t k0 = (int64_t)max(key_at[buf][step * 16 + fm], 0);
            const int64_t k1 = (int64_t)max(key_at[buf][step * 16 + fm + 8], 0);
            device const bfloat* p0 = kv_cache + k0 * GM_RANK;
            device const bfloat* p1 = kv_cache + k1 * GM_RANK;

            for (short np = 0; np < 4; ++np) {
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

    for (short i = 0; i < 2; ++i) {
        device bfloat* o = o_abs + ((uint64_t)row * GM_HEADS + (uint64_t)(head0 + fm + i * 8)) * GM_RANK + j4 * 128 + fn;
        const float inv_l = (l_run[i] > 0.0f) ? (1.0f / l_run[i]) : 0.0f;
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
// 6. Fast 1-Cycle exp2 Absorbed NoPE MLA SDPA (B = 1..7, Grid = (64, B), TG = 128)
// ============================================================================
kernel void mla_sdpa_nope_r3(
    device const bfloat* q_abs    [[buffer(0)]],
    device const bfloat* kv_cache [[buffer(1)]],
    device const int32_t* sel_idx [[buffer(2)]],
    device bfloat* o_abs          [[buffer(3)]],
    constant MlaFlashR3Params& p  [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint pos = p.start_pos + b;
    constexpr float LOG2E = 1.44269504088896341f;
    float sc2 = p.scale * LOG2E;

    device const bfloat* qp = q_abs + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
    ulong2 qu0 = *(device const ulong2*)(qp), qu1 = *(device const ulong2*)(qp + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)) * sc2, q1 = float4(as_type<bfloat4>(qu0.y)) * sc2;
    float4 q2 = float4(as_type<bfloat4>(qu1.x)) * sc2, q3 = float4(as_type<bfloat4>(qu1.y)) * sc2;

    uint total_kv = (p.sparse_len > 0u) ? p.sparse_len : (pos + 1u);
    device const int32_t* s_row = (p.sparse_len > 0u) ? (sel_idx + (uint64_t)b * p.sparse_len) : nullptr;

    float m = -INFINITY, l = 0.0f;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        int32_t t = (p.sparse_len > 0u) ? s_row[idx] : (int32_t)idx;
        if (t < 0 || (uint)t > pos) continue;
        device const bfloat* kvp = kv_cache + (uint64_t)t * 512u + lane * 16u;
        ulong2 ku0 = *(device const ulong2*)(kvp), ku1 = *(device const ulong2*)(kvp + 8u);
        float4 k0 = float4(as_type<bfloat4>(ku0.x)), k1 = float4(as_type<bfloat4>(ku0.y));
        float4 k2 = float4(as_type<bfloat4>(ku1.x)), k3 = float4(as_type<bfloat4>(ku1.y));

        float s = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m, s);
        float alpha = (m == -INFINITY) ? 0.0f : fast::exp2(m - nm);
        float w = fast::exp2(s - nm);
        l = l * alpha + w;
        m = nm;
        a0 = fma(a0, alpha, k0 * w);
        a1 = fma(a1, alpha, k1 * w);
        a2 = fma(a2, alpha, k2 * w);
        a3 = fma(a3, alpha, k3 * w);
    }

    threadgroup float sm_m[4], sm_l[4];
    threadgroup float4 sm_a0[4][32], sm_a1[4][32], sm_a2[4][32], sm_a3[4][32];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_a0[sg][lane] = a0; sm_a1[sg][lane] = a1; sm_a2[sg][lane] = a2; sm_a3[sg][lane] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] == -INFINITY) ? 0.0f : fast::exp2(sm_m[0] - gm);
        float w1 = (sm_m[1] == -INFINITY) ? 0.0f : fast::exp2(sm_m[1] - gm);
        float w2 = (sm_m[2] == -INFINITY) ? 0.0f : fast::exp2(sm_m[2] - gm);
        float w3 = (sm_m[3] == -INFINITY) ? 0.0f : fast::exp2(sm_m[3] - gm);
        float inv_l = 1.0f / max(sm_l[0]*w0 + sm_l[1]*w1 + sm_l[2]*w2 + sm_l[3]*w3, 1e-20f);
        float4 r0 = (sm_a0[0][lane]*w0 + sm_a0[1][lane]*w1 + sm_a0[2][lane]*w2 + sm_a0[3][lane]*w3) * inv_l;
        float4 r1 = (sm_a1[0][lane]*w0 + sm_a1[1][lane]*w1 + sm_a1[2][lane]*w2 + sm_a1[3][lane]*w3) * inv_l;
        float4 r2 = (sm_a2[0][lane]*w0 + sm_a2[1][lane]*w1 + sm_a2[2][lane]*w2 + sm_a2[3][lane]*w3) * inv_l;
        float4 r3 = (sm_a3[0][lane]*w0 + sm_a3[1][lane]*w1 + sm_a3[2][lane]*w2 + sm_a3[3][lane]*w3) * inv_l;
        device bfloat* op = o_abs + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
        *(device bfloat4*)(op +  0u) = bfloat4(r0);
        *(device bfloat4*)(op +  4u) = bfloat4(r1);
        *(device bfloat4*)(op +  8u) = bfloat4(r2);
        *(device bfloat4*)(op + 12u) = bfloat4(r3);
    }
}


// ============================================================================
// Wave 2A: Decode & Verify Super-Kernels
//   - gemm_affine_nax_m16_n32_sk_r3 + splitk_reduce_r3 (SK=4/8 double-buffered NAX)
//   - gemv_affine_mb_lo_r3 (B=2..4 zero-spill) & gemv_affine_mb_hi_r3 (B=5..8)
//   - router_topk_and_buckets_r3 (fused 1-TG router + buckets for B=2..63)
//   - moe_q4_verify_gu_2r_r3 & moe_q4_verify_dn_2r_r3 (2-row unpack-once zero-spill)
// ============================================================================

inline void r3_dequant_u4_16_bf4(uint2 w2, float sc, float bi, threadgroup bfloat4* dst) {
    const float b_off = bi - 128.0f * sc;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint w = w2[i];
        const ushort4 n0 = ushort4(w & 15u, (w >> 4) & 15u, (w >> 8) & 15u, (w >> 12) & 15u);
        const ushort4 n1 = ushort4((w >> 16) & 15u, (w >> 20) & 15u, (w >> 24) & 15u, (w >> 28) & 15u);
        dst[2 * i + 0] = bfloat4(fma(float4(as_type<bfloat4>(n0 | ushort4(0x4300u))), sc, b_off));
        dst[2 * i + 1] = bfloat4(fma(float4(as_type<bfloat4>(n1 | ushort4(0x4300u))), sc, b_off));
    }
}

inline void r3_dequant_u8_16_bf4(device const uchar* wp, float sc, float bi, threadgroup bfloat4* dst) {
    const uint4 a = *(device const uint4*)(wp);
    dst[0] = bfloat4(fma(float4(as_type<uchar4>(a.x)), sc, bi));
    dst[1] = bfloat4(fma(float4(as_type<uchar4>(a.y)), sc, bi));
    dst[2] = bfloat4(fma(float4(as_type<uchar4>(a.z)), sc, bi));
    dst[3] = bfloat4(fma(float4(as_type<uchar4>(a.w)), sc, bi));
}

struct AffineSkR3Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t bits; // 4 or 8
    uint32_t SK;
    uint32_t flags; // bit0: out_f32 (used by reduce)
};

// Double-buffered Split-K BM=16 BN=32 BK=64 Affine NAX (Q4 0x4300 / Q8)
// Grid = (ceil(N/32), SK, 1), TG = (128 = 4 SGs), ONLY 8 KB TG mem!
[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_affine_nax_m16_n32_sk_r3(
    device bfloat* A               [[buffer(0)]],
    device const uchar* W          [[buffer(1)]],
    device const bfloat* S         [[buffer(2)]],
    device const bfloat* Bi        [[buffer(3)]],
    device float* partials         [[buffer(4)]], // [SK, M, N] F32
    constant AffineSkR3Params& p   [[buffer(5)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    const uint num_n = (p.N + 31u) >> 5;
    const uint n0 = r3_stripe_bijection(tgid.x, num_n) * 32u;
    const uint sk_id = tgid.y;
    const uint m0 = tgid.z * 16u;
    if (n0 >= p.N || sk_id >= p.SK || m0 >= p.M) return;
    const uint m_cnt = min(16u, p.M - m0);

    const uint n_grp = p.K >> 6;
    const uint g_start = (sk_id * n_grp) / p.SK;
    const uint g_end   = ((sk_id + 1u) * n_grp) / p.SK;
    if (g_start >= g_end) return;

    threadgroup bfloat smW[2][32][64]; // 8 KB double-buffered!
    const uint r_idx = tid >> 2;       // 0..31
    const uint c_off = (tid & 3u) << 4;// 0, 16, 32, 48
    const uint row_g = n0 + r_idx;
    const bool valid_w = (row_g < p.N);
    const uint row_bytes = (p.K * p.bits) >> 3;
    device const uchar* w_row  = W  + (uint64_t)row_g * row_bytes;
    device const bfloat* s_row = S  + (uint64_t)row_g * n_grp;
    device const bfloat* b_row = Bi + (uint64_t)row_g * n_grp;

    auto tA_full = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A + (uint64_t)m0 * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_cnt));
    auto tW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 32>());
    auto tW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA_full.slice(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    auto load_grp = [&](uint g, uint buf) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)&smW[buf][r_idx][c_off];
        if (valid_w) {
            const float sc = (float)s_row[g], bi = (float)b_row[g];
            const uint col = (g << 6) + c_off;
            if (p.bits == 4u) {
                const uint2 w2 = *(device const uint2*)(w_row + (col >> 1));
                r3_dequant_u4_16_bf4(w2, sc, bi, dst);
            } else {
                r3_dequant_u8_16_bf4(w_row + col, sc, bi, dst);
            }
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
    };

    load_grp(g_start, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = g_start; g < g_end; ++g) {
        const uint buf = (g - g_start) & 1u;
        auto mA = tA_full.slice((int32_t)(g << 6), 0);
        if (buf == 0u) op.run(mA, tW0, cT);
        else           op.run(mA, tW1, cT);
        if (g + 1u < g_end) {
            load_grp(g + 1u, buf ^ 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device float* p_out = partials + ((uint64_t)sk_id * p.M + m0) * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
        auto idx = cT.get_multidimensional_index(i);
        const uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
        if (rr < m_cnt && col < p.N) p_out[(uint64_t)rr * p.N + col] = cT[i];
    }
}

// Split-K Reduction: Grid = (ceil(N/256), M, 1), TG = (256)
kernel void splitk_reduce_r3(
    device const float* partials   [[buffer(0)]],
    device uchar* C_raw            [[buffer(1)]],
    constant AffineSkR3Params& p   [[buffer(2)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    const uint col = gid.x, row = gid.y;
    if (col >= p.N || row >= p.M) return;
    const uint64_t stride = (uint64_t)p.M * p.N;
    const uint64_t off = (uint64_t)row * p.N + col;
    float acc = 0.0f;
    for (uint s = 0u; s < p.SK; ++s) {
        acc += partials[(uint64_t)s * stride + off];
    }
    if (p.flags & 1u) ((device float*)C_raw)[off] = acc;
    else              ((device bfloat*)C_raw)[off] = (bfloat)acc;
}

// ============================================================================
// Register-Isolated Batched Affine GEMV:
//   - gemv_affine_mb_lo_r3 (B = 2..4 -> max NB=4, half registers, 2x occupancy!)
//   - gemv_affine_mb_hi_r3 (B = 5..8 -> NB=5..8, clean bijection stripe)
// ============================================================================
struct AffineGemvR3Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t bits;
    uint32_t flags; // bit0: out_f32, bit1: add_aux
};

template <uint NB>
inline void r3_gemv_affine_mb_body(
    device const bfloat* X,
    device const uchar* w0, device const uchar* w1,
    device const bfloat* s0, device const bfloat* b0_p,
    device const bfloat* s1, device const bfloat* b1_p,
    device const bfloat* aux, device uchar* Y_raw,
    uint b0, uint r0, uint r1, uint rb,
    constant AffineGemvR3Params& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    if (p.bits == 8u && (p.K & 511u) == 0u) {
        const uint sub_g = lane >> 2;
        const uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint kb = 0u; kb < p.K; kb += 512u) {
            const uint col = kb + l_col, g = (kb >> 6) + sub_g;
            const float sc0 = (float)s0[g], bi0 = (float)b0_p[g];
            const float sc1 = (float)s1[g], bi1 = (float)b1_p[g];
            const uint4 vw0 = *(device const uint4*)(w0 + col);
            const uint4 vw1 = *(device const uint4*)(w1 + col);
            const float4 q0a = unpack_q8_4(vw0.x), q0b = unpack_q8_4(vw0.y), q0c = unpack_q8_4(vw0.z), q0d = unpack_q8_4(vw0.w);
            const float4 q1a = unpack_q8_4(vw1.x), q1b = unpack_q8_4(vw1.y), q1c = unpack_q8_4(vw1.z), q1d = unpack_q8_4(vw1.w);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
                const ulong2 xu0 = *(device const ulong2*)(xp), xu1 = *(device const ulong2*)(xp + 8u);
                const float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
                const float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
                const float4 xs = x0 + x1 + x2 + x3;
                const float sx = xs.x + xs.y + xs.z + xs.w;
                const float d0 = dot(q0a, x0) + dot(q0b, x1) + dot(q0c, x2) + dot(q0d, x3);
                const float d1 = dot(q1a, x0) + dot(q1b, x1) + dot(q1c, x2) + dot(q1d, x3);
                a0[i] = fma(d0, sc0, fma(sx, bi0, a0[i]));
                a1[i] = fma(d1, sc1, fma(sx, bi1, a1[i]));
            }
        }
    } else if (p.bits == 4u && (p.K & 511u) == 0u) {
        const uint sub_g = lane >> 2;
        const uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint kb = 0u; kb < p.K; kb += 512u) {
            const uint col = kb + l_col, g = (kb >> 6) + sub_g;
            const float sc0 = (float)s0[g], bi0 = (float)b0_p[g];
            const float sc1 = (float)s1[g], bi1 = (float)b1_p[g];
            const uint2 vw0 = *(device const uint2*)(w0 + (col >> 1));
            const uint2 vw1 = *(device const uint2*)(w1 + (col >> 1));
            const float4 q0a = unpack_q4_lo4(vw0.x), q0b = unpack_q4_hi4(vw0.x), q0c = unpack_q4_lo4(vw0.y), q0d = unpack_q4_hi4(vw0.y);
            const float4 q1a = unpack_q4_lo4(vw1.x), q1b = unpack_q4_hi4(vw1.x), q1c = unpack_q4_lo4(vw1.y), q1d = unpack_q4_hi4(vw1.y);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
                const ulong2 xu0 = *(device const ulong2*)(xp), xu1 = *(device const ulong2*)(xp + 8u);
                const float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
                const float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
                const float4 xs = x0 + x1 + x2 + x3;
                const float sx = xs.x + xs.y + xs.z + xs.w;
                const float d0 = dot(q0a, x0) + dot(q0b, x1) + dot(q0c, x2) + dot(q0d, x3);
                const float d1 = dot(q1a, x0) + dot(q1b, x1) + dot(q1c, x2) + dot(q1d, x3);
                a0[i] = fma(d0, sc0, fma(sx, bi0, a0[i]));
                a1[i] = fma(d1, sc1, fma(sx, bi1, a1[i]));
            }
        }
    } else if (p.bits == 6u && (p.K & 511u) == 0u) {
        const uint sub_g = lane >> 2;
        const uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint kb = 0u; kb < p.K; kb += 512u) {
            const uint col = kb + l_col, g = (kb >> 6) + sub_g;
            const float sc0 = (float)s0[g], bi0 = (float)b0_p[g];
            const float sc1 = (float)s1[g], bi1 = (float)b1_p[g];
            float4 q0a, q0b, q0c, q0d, q1a, q1b, q1c, q1d;
            unpack_q6_16(w0, col, q0a, q0b, q0c, q0d);
            unpack_q6_16(w1, col, q1a, q1b, q1c, q1d);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
                const ulong2 xu0 = *(device const ulong2*)(xp), xu1 = *(device const ulong2*)(xp + 8u);
                const float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
                const float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
                const float4 xs = x0 + x1 + x2 + x3;
                const float sx = xs.x + xs.y + xs.z + xs.w;
                const float d0 = dot(q0a, x0) + dot(q0b, x1) + dot(q0c, x2) + dot(q0d, x3);
                const float d1 = dot(q1a, x0) + dot(q1b, x1) + dot(q1c, x2) + dot(q1d, x3);
                a0[i] = fma(d0, sc0, fma(sx, bi0, a0[i]));
                a1[i] = fma(d1, sc1, fma(sx, bi1, a1[i]));
            }
        }
    } else if (p.bits == 5u && (p.K & 511u) == 0u) {
        const uint sub_g = lane >> 2;
        const uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint kb = 0u; kb < p.K; kb += 512u) {
            const uint col = kb + l_col, g = (kb >> 6) + sub_g;
            const float sc0 = (float)s0[g], bi0 = (float)b0_p[g];
            const float sc1 = (float)s1[g], bi1 = (float)b1_p[g];
            float4 q0a, q0b, q0c, q0d, q1a, q1b, q1c, q1d;
            unpack_q5_16(w0, col, q0a, q0b, q0c, q0d);
            unpack_q5_16(w1, col, q1a, q1b, q1c, q1d);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
                const ulong2 xu0 = *(device const ulong2*)(xp), xu1 = *(device const ulong2*)(xp + 8u);
                const float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
                const float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
                const float4 xs = x0 + x1 + x2 + x3;
                const float sx = xs.x + xs.y + xs.z + xs.w;
                const float d0 = dot(q0a, x0) + dot(q0b, x1) + dot(q0c, x2) + dot(q0d, x3);
                const float d1 = dot(q1a, x0) + dot(q1b, x1) + dot(q1c, x2) + dot(q1d, x3);
                a0[i] = fma(d0, sc0, fma(sx, bi0, a0[i]));
                a1[i] = fma(d1, sc1, fma(sx, bi1, a1[i]));
            }
        }
    } else {
        for (uint kb = 0u; kb < p.K; kb += 128u) {
            const uint col = kb + lane * 4u, g = col >> 6;
            const float sc0 = (float)s0[g], bi0 = (float)b0_p[g];
            const float sc1 = (float)s1[g], bi1 = (float)b1_p[g];
            const float4 q0 = unpack_affine_4(w0, col, p.bits);
            const float4 q1 = unpack_affine_4(w1, col, p.bits);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                const float4 xv = float4(*(device const bfloat4*)(X + (uint64_t)(b0 + i) * p.K + col));
                const float sx = xv.x + xv.y + xv.z + xv.w;
                a0[i] = fma(dot(q0, xv), sc0, fma(sx, bi0, a0[i]));
                a1[i] = fma(dot(q1, xv), sc1, fma(sx, bi1, a1[i]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            const uint64_t row_off = (uint64_t)(b0 + i) * p.N;
            if (p.flags & 2u) {
                o0 = (float)(bfloat)o0 + (float)aux[row_off + r0];
                o1 = (float)(bfloat)o1 + (float)aux[row_off + r1];
            }
            if (p.flags & 1u) {
                device float* yf = (device float*)Y_raw + row_off;
                yf[r0] = o0;
                if (rb + 1u < p.N) yf[r1] = o1;
            } else {
                device bfloat* yb = (device bfloat*)Y_raw + row_off;
                yb[r0] = (bfloat)o0;
                if (rb + 1u < p.N) yb[r1] = (bfloat)o1;
            }
        }
    }
}

kernel void gemv_affine_mb_lo_r3(
    device const bfloat* X         [[buffer(0)]],
    device const uchar* W          [[buffer(1)]],
    device const bfloat* S         [[buffer(2)]],
    device const bfloat* Bi        [[buffer(3)]],
    device const bfloat* aux       [[buffer(4)]],
    device uchar* Y_raw            [[buffer(5)]],
    constant AffineGemvR3Params& p [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint num_tiles = (p.N + 7u) >> 3;
    const uint rb = r3_stripe_bijection(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    const uint b0 = tgid.y * 4u;
    if (b0 >= p.B) return;
    const uint nb = min(4u, p.B - b0);
    const uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    const uint n_grp = p.K >> 6, row_bytes = (p.K * p.bits) >> 3;
    device const uchar*  w0 = W  + (uint64_t)r0 * row_bytes, *w1 = W  + (uint64_t)r1 * row_bytes;
    device const bfloat* s0 = S  + (uint64_t)r0 * n_grp,     *b0_p = Bi + (uint64_t)r0 * n_grp;
    device const bfloat* s1 = S  + (uint64_t)r1 * n_grp,     *b1_p = Bi + (uint64_t)r1 * n_grp;
    switch (nb) {
        case 1u: r3_gemv_affine_mb_body<1u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 2u: r3_gemv_affine_mb_body<2u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 3u: r3_gemv_affine_mb_body<3u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        default: r3_gemv_affine_mb_body<4u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
    }
}

kernel void gemv_affine_mb_hi_r3(
    device const bfloat* X         [[buffer(0)]],
    device const uchar* W          [[buffer(1)]],
    device const bfloat* S         [[buffer(2)]],
    device const bfloat* Bi        [[buffer(3)]],
    device const bfloat* aux       [[buffer(4)]],
    device uchar* Y_raw            [[buffer(5)]],
    constant AffineGemvR3Params& p [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint num_tiles = (p.N + 7u) >> 3;
    const uint rb = r3_stripe_bijection(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    const uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    const uint nb = min(8u, p.B - b0);
    const uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    const uint n_grp = p.K >> 6, row_bytes = (p.K * p.bits) >> 3;
    device const uchar*  w0 = W  + (uint64_t)r0 * row_bytes, *w1 = W  + (uint64_t)r1 * row_bytes;
    device const bfloat* s0 = S  + (uint64_t)r0 * n_grp,     *b0_p = Bi + (uint64_t)r0 * n_grp;
    device const bfloat* s1 = S  + (uint64_t)r1 * n_grp,     *b1_p = Bi + (uint64_t)r1 * n_grp;
    switch (nb) {
        case 5u: r3_gemv_affine_mb_body<5u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 6u: r3_gemv_affine_mb_body<6u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 7u: r3_gemv_affine_mb_body<7u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        default: r3_gemv_affine_mb_body<8u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
    }
}

// ============================================================================
// Fused 1-TG Router Top-8 + MoE Bucket Build (B = 2..63)
// Eliminates 42 dispatches + 42 barriers per verify step AND overlaps sh_down!
// Grid = (1, 1, 1), TG = (256 = 8 SGs)
// ============================================================================
struct RouterBucketsR3Params {
    uint32_t B;
    uint32_t E;          // 288
    uint32_t top_k;      // 8
    uint32_t n_tiles_gu;
    uint32_t n_tiles_dn;
    uint32_t tile_m;     // 16
    float    scale;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void router_topk_and_buckets_r3(
    device const float* logits      [[buffer(0)]], // [B, 288]
    device const bfloat* bias       [[buffer(1)]], // [288]
    device uint32_t* out_ids        [[buffer(2)]], // [B * 8]
    device float* out_weights       [[buffer(3)]], // [B * 8]
    device uint32_t* offsets        [[buffer(4)]], // [289]
    device uint32_t* sorted_slots   [[buffer(5)]], // [B * 8]
    device uint2* work_tiles        [[buffer(6)]], // [max_tiles]
    device uint32_t* ind_gu         [[buffer(7)]], // [3]
    device uint32_t* ind_dn         [[buffer(8)]], // [3]
    constant RouterBucketsR3Params& p [[buffer(9)]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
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

    // CRITICAL: mem_device + mem_threadgroup so out_ids writes are visible to ALL 256 threads!
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u, n_tiles = 0u;
        for (uint e = 0u; e < 288u; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = run;
            atomic_store_explicit(&cursors[e], run, memory_order_relaxed);
            if (c > 0u) {
                for (uint base = 0u; base < c; base += p.tile_m) {
                    work_tiles[n_tiles++] = uint2(e, run + base);
                }
            }
            run += c;
        }
        offsets[288] = run;
        ind_gu[0] = p.n_tiles_gu; ind_gu[1] = n_tiles; ind_gu[2] = 1u;
        ind_dn[0] = p.n_tiles_dn; ind_dn[1] = n_tiles; ind_dn[2] = 1u;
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
// Zero-Spill 2-Row Unpack-Once Q4 MoE Verify Gate+Up+LimitedSwiGLU & Down
//   - Always processes 2 rows (r0, r1) simultaneously -> 2x less X DRAM traffic!
//   - Max NB=2 (gu: 8 accs) / NB=4 (down: 8 accs) -> ZERO register spilling!
//   - Indirect Grid = (N/8, n_work, 1), TG = (128 = 4 SGs)
// ============================================================================
template <uint NB>
inline void r3_moe_verify_gu_2r_chunk(
    device const bfloat* X, device const uint32_t* sorted_s,
    device const uchar* gw0, device const bfloat* gs0, device const bfloat* gb0,
    device const uchar* gw1, device const bfloat* gs1, device const bfloat* gb1,
    device const uchar* uw0, device const bfloat* us0, device const bfloat* ub0,
    device const uchar* uw1, device const bfloat* us1, device const bfloat* ub1,
    device bfloat* mid, uint base, uint r0, uint r1, uint rb,
    constant MoeSegR3Params& p, uint lane
) {
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) slots[i] = sorted_s[base + i];

    float ag0[NB], ag1[NB], au0[NB], au1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag0[i] = 0.0f; ag1[i] = 0.0f; au0[i] = 0.0f; au1[i] = 0.0f; }

    const uint sub_g = lane >> 2;
    const uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    for (uint kb0 = 0u; kb0 < p.K; kb0 += 512u) {
        const uint col = kb0 + l_col, g = (kb0 >> 6) + sub_g, bo = col >> 1;
        const float scg0 = (float)gs0[g], big0 = (float)gb0[g];
        const float scg1 = (float)gs1[g], big1 = (float)gb1[g];
        const float scu0 = (float)us0[g], biu0 = (float)ub0[g];
        const float scu1 = (float)us1[g], biu1 = (float)ub1[g];
        const uint2 vgw0 = *(device const uint2*)(gw0 + bo), vgw1 = *(device const uint2*)(gw1 + bo);
        const uint2 vuw0 = *(device const uint2*)(uw0 + bo), vuw1 = *(device const uint2*)(uw1 + bo);

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xb = X + (uint64_t)(slots[i] >> 3) * p.K + col;
            const ulong2 xr0 = *(device const ulong2*)(xb), xr1 = *(device const ulong2*)(xb + 8u);
            const float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            const float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            const float4 xs = x0 + x1 + x2 + x3;
            const float sx = xs.x + xs.y + xs.z + xs.w;

            const float dg0 = dot(unpack_q4_lo4(vgw0.x),x0)+dot(unpack_q4_hi4(vgw0.x),x1)+dot(unpack_q4_lo4(vgw0.y),x2)+dot(unpack_q4_hi4(vgw0.y),x3);
            const float dg1 = dot(unpack_q4_lo4(vgw1.x),x0)+dot(unpack_q4_hi4(vgw1.x),x1)+dot(unpack_q4_lo4(vgw1.y),x2)+dot(unpack_q4_hi4(vgw1.y),x3);
            const float du0 = dot(unpack_q4_lo4(vuw0.x),x0)+dot(unpack_q4_hi4(vuw0.x),x1)+dot(unpack_q4_lo4(vuw0.y),x2)+dot(unpack_q4_hi4(vuw0.y),x3);
            const float du1 = dot(unpack_q4_lo4(vuw1.x),x0)+dot(unpack_q4_hi4(vuw1.x),x1)+dot(unpack_q4_lo4(vuw1.y),x2)+dot(unpack_q4_hi4(vuw1.y),x3);
            ag0[i] = fma(dg0, scg0, fma(sx, big0, ag0[i]));
            ag1[i] = fma(dg1, scg1, fma(sx, big1, ag1[i]));
            au0[i] = fma(du0, scu0, fma(sx, biu0, au0[i]));
            au1[i] = fma(du1, scu1, fma(sx, biu1, au1[i]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        const float og0 = simd_sum(ag0[i]), og1 = simd_sum(ag1[i]);
        const float ou0 = simd_sum(au0[i]), ou1 = simd_sum(au1[i]);
        if (lane == 0u) {
            device bfloat* dst = mid + (uint64_t)slots[i] * p.N;
            dst[r0] = (bfloat)limited_swiglu_f32(og0, ou0, 10.0f);
            if (rb + 1u < p.N) dst[r1] = (bfloat)limited_swiglu_f32(og1, ou1, 10.0f);
        }
    }
}

kernel void moe_q4_verify_gu_2r_r3(
    device const bfloat* X          [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* gw_all      [[buffer(4)]],
    device const bfloat* gs_all     [[buffer(5)]],
    device const bfloat* gb_all     [[buffer(6)]],
    device const uchar* uw_all      [[buffer(7)]],
    device const bfloat* us_all     [[buffer(8)]],
    device const bfloat* ub_all     [[buffer(9)]],
    device bfloat* mid              [[buffer(10)]],
    constant MoeSegR3Params& p      [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint2 tile = work_tiles[tgid.y];
    const uint e = tile.x, base = tile.y;
    const uint end = offsets[e + 1u];
    if (base >= end) return;
    const uint cnt = min(16u, end - base);

    const uint num_tiles = (p.N + 7u) >> 3;
    const uint rb = r3_stripe_bijection(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    const uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    const uint64_t kb = p.K >> 1, kg = p.K >> 6;
    const uint64_t br0 = (uint64_t)e * p.N + r0, br1 = (uint64_t)e * p.N + r1;
    device const uchar* gw0 = gw_all + br0 * kb; device const uchar* gw1 = gw_all + br1 * kb;
    device const bfloat* gs0 = gs_all + br0 * kg; device const bfloat* gs1 = gs_all + br1 * kg;
    device const bfloat* gb0 = gb_all + br0 * kg; device const bfloat* gb1 = gb_all + br1 * kg;
    device const uchar* uw0 = uw_all + br0 * kb; device const uchar* uw1 = uw_all + br1 * kb;
    device const bfloat* us0 = us_all + br0 * kg; device const bfloat* us1 = us_all + br1 * kg;
    device const bfloat* ub0 = ub_all + br0 * kg; device const bfloat* ub1 = ub_all + br1 * kg;

    for (uint b_off = 0u; b_off < cnt; ) {
        const uint rem = cnt - b_off;
        if (rem >= 2u) {
            r3_moe_verify_gu_2r_chunk<2u>(X, sorted_s, gw0, gs0, gb0, gw1, gs1, gb1, uw0, us0, ub0, uw1, us1, ub1, mid, base + b_off, r0, r1, rb, p, lane);
            b_off += 2u;
        } else {
            r3_moe_verify_gu_2r_chunk<1u>(X, sorted_s, gw0, gs0, gb0, gw1, gs1, gb1, uw0, us0, ub0, uw1, us1, ub1, mid, base + b_off, r0, r1, rb, p, lane);
            b_off += 1u;
        }
    }
}

template <uint NB>
inline void r3_moe_verify_dn_2r_chunk(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* dw0, device const bfloat* ds0, device const bfloat* db0,
    device const uchar* dw1, device const bfloat* ds1, device const bfloat* db1,
    device bfloat* out, uint base, uint r0, uint r1, uint rb,
    constant MoeSegR3Params& p, uint lane
) {
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) slots[i] = sorted_s[base + i];

    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    const uint sub_g = lane >> 2;
    const uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    for (uint kb0 = 0u; kb0 < p.K; kb0 += 512u) {
        const uint col = kb0 + l_col, g = (kb0 >> 6) + sub_g, bo = col >> 1;
        const float sc0 = (float)ds0[g], bi0 = (float)db0[g];
        const float sc1 = (float)ds1[g], bi1 = (float)db1[g];
        const uint2 vw0 = *(device const uint2*)(dw0 + bo), vw1 = *(device const uint2*)(dw1 + bo);
        const float4 q0a = unpack_q4_lo4(vw0.x), q0b = unpack_q4_hi4(vw0.x), q0c = unpack_q4_lo4(vw0.y), q0d = unpack_q4_hi4(vw0.y);
        const float4 q1a = unpack_q4_lo4(vw1.x), q1b = unpack_q4_hi4(vw1.x), q1c = unpack_q4_lo4(vw1.y), q1d = unpack_q4_hi4(vw1.y);

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* mp = mid + (uint64_t)slots[i] * p.K + col;
            const ulong2 xr0 = *(device const ulong2*)(mp), xr1 = *(device const ulong2*)(mp + 8u);
            const float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            const float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            const float4 xs = x0 + x1 + x2 + x3;
            const float sx = xs.x + xs.y + xs.z + xs.w;

            a0[i] = fma(dot(q0a,x0)+dot(q0b,x1)+dot(q0c,x2)+dot(q0d,x3), sc0, fma(sx, bi0, a0[i]));
            a1[i] = fma(dot(q1a,x0)+dot(q1b,x1)+dot(q1c,x2)+dot(q1d,x3), sc1, fma(sx, bi1, a1[i]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        const float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            device bfloat* dst = out + (uint64_t)slots[i] * p.N;
            dst[r0] = (bfloat)o0;
            if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
        }
    }
}

kernel void moe_q4_verify_dn_2r_r3(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* dw_all      [[buffer(4)]],
    device const bfloat* ds_all     [[buffer(5)]],
    device const bfloat* db_all     [[buffer(6)]],
    device bfloat* out              [[buffer(7)]],
    constant MoeSegR3Params& p      [[buffer(8)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint2 tile = work_tiles[tgid.y];
    const uint e = tile.x, base = tile.y;
    const uint end = offsets[e + 1u];
    if (base >= end) return;
    const uint cnt = min(16u, end - base);

    const uint num_tiles = (p.N + 7u) >> 3;
    const uint rb = r3_stripe_bijection(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    const uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    const uint64_t kb = p.K >> 1, kg = p.K >> 6;
    const uint64_t br0 = (uint64_t)e * p.N + r0, br1 = (uint64_t)e * p.N + r1;
    device const uchar* dw0 = dw_all + br0 * kb; device const uchar* dw1 = dw_all + br1 * kb;
    device const bfloat* ds0 = ds_all + br0 * kg; device const bfloat* ds1 = ds_all + br1 * kg;
    device const bfloat* db0 = db_all + br0 * kg; device const bfloat* db1 = db_all + br1 * kg;

    for (uint b_off = 0u; b_off < cnt; ) {
        const uint rem = cnt - b_off;
        if (rem >= 4u) {
            r3_moe_verify_dn_2r_chunk<4u>(mid, sorted_s, dw0, ds0, db0, dw1, ds1, db1, out, base + b_off, r0, r1, rb, p, lane);
            b_off += 4u;
        } else if (rem == 3u) {
            r3_moe_verify_dn_2r_chunk<3u>(mid, sorted_s, dw0, ds0, db0, dw1, ds1, db1, out, base + b_off, r0, r1, rb, p, lane);
            b_off += 3u;
        } else if (rem == 2u) {
            r3_moe_verify_dn_2r_chunk<2u>(mid, sorted_s, dw0, ds0, db0, dw1, ds1, db1, out, base + b_off, r0, r1, rb, p, lane);
            b_off += 2u;
        } else {
            r3_moe_verify_dn_2r_chunk<1u>(mid, sorted_s, dw0, ds0, db0, dw1, ds1, db1, out, base + b_off, r0, r1, rb, p, lane);
            b_off += 1u;
        }
    }
}


// ============================================================================
// Wave 2B: Double-Buffered 0x4300 BM=16 BN=32 NAX + BR=2 Tree MTP Kernels
// ============================================================================

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_affine_nax_m16_n32_r3(
    device bfloat* A               [[buffer(0)]],
    device const uchar* W          [[buffer(1)]],
    device const bfloat* S         [[buffer(2)]],
    device const bfloat* Bi        [[buffer(3)]],
    device uchar* C_raw            [[buffer(4)]],
    constant AffineSegR3Params& p  [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    const uint num_n = (p.N + 31u) >> 5;
    const uint n0 = r3_stripe_bijection(tgid.x, num_n) * 32u;
    if (n0 >= p.N) return;
    const uint m_cnt = min(16u, p.M);

    threadgroup bfloat smW[2][32][64]; // 8 KB double-buffered!
    const uint r_idx = tid >> 2;
    const uint c_off = (tid & 3u) << 4;
    const uint n_grp = p.K >> 6;
    const uint row_g = n0 + r_idx;
    const bool valid_w = (row_g < p.N);
    const uint row_bytes = (p.K * p.bits) >> 3;
    device const uchar* w_row  = W  + (uint64_t)row_g * row_bytes;
    device const bfloat* s_row = S  + (uint64_t)row_g * n_grp;
    device const bfloat* b_row = Bi + (uint64_t)row_g * n_grp;

    auto tA_full = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_cnt));
    auto tW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 32>());
    auto tW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA_full.slice(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    auto load_grp = [&](uint g, uint buf) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)&smW[buf][r_idx][c_off];
        if (valid_w) {
            const float sc = (float)s_row[g], bi = (float)b_row[g];
            const uint col = (g << 6) + c_off;
            if (p.bits == 4u) {
                const uint2 w2 = *(device const uint2*)(w_row + (col >> 1));
                r3_dequant_u4_16_bf4(w2, sc, bi, dst);
            } else {
                r3_dequant_u8_16_bf4(w_row + col, sc, bi, dst);
            }
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
    };

    load_grp(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < n_grp; ++g) {
        const uint buf = g & 1u;
        auto mA = tA_full.slice((int32_t)(g << 6), 0);
        if (buf == 0u) op.run(mA, tW0, cT);
        else           op.run(mA, tW1, cT);
        if (g + 1u < n_grp) {
            load_grp(g + 1u, buf ^ 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (p.flags & 1u) {
        device float* Cf = (device float*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < m_cnt && col < p.N) Cf[(uint64_t)rr * p.N + col] = cT[i];
        }
    } else {
        device bfloat* Cb = (device bfloat*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < m_cnt && col < p.N) Cb[(uint64_t)rr * p.N + col] = (bfloat)cT[i];
        }
    }
}

// ============================================================================
// Single-Pass Top-2 + Exact Softmax Confidence (feeds BR=2 Speculative Tree!)
// ============================================================================
struct ArgmaxTop2R3Params {
    uint32_t B;
    uint32_t V;
    uint32_t V_valid;
    uint32_t n_blocks;
};

inline void r3_merge_top2(thread float& v1, thread int32_t& i1, thread float& v2, thread int32_t& i2,
                          float nv, int32_t ni) {
    if (ni < 0) return;
    if (nv > v1 || (nv == v1 && ni < i1)) {
        if (ni != i1) { v2 = v1; i2 = i1; }
        v1 = nv; i1 = ni;
    } else if (ni != i1 && (nv > v2 || (nv == v2 && ni < i2))) {
        v2 = nv; i2 = ni;
    }
}

kernel void argmax_conf_top2_stage1_r3(
    device const float* logits   [[buffer(0)]],
    device float* blk_v1         [[buffer(1)]],
    device int32_t* blk_i1       [[buffer(2)]],
    device float* blk_v2         [[buffer(3)]],
    device int32_t* blk_i2       [[buffer(4)]],
    device float* blk_sum        [[buffer(5)]],
    constant ArgmaxTop2R3Params& p [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    const uint b = tgid.y;
    if (b >= p.B) return;
    const uint blk = tgid.x;
    const uint stride = p.n_blocks * 256u;
    device const float* row = logits + (uint64_t)b * p.V;

    float v1 = -INFINITY, v2 = -INFINITY, bs = 0.0f;
    int32_t i1 = -1, i2 = -1;
    for (uint i = blk * 256u + tid; i < p.V_valid; i += stride) {
        const float v = row[i];
        if (v > v1) {
            bs = (v1 == -INFINITY) ? 1.0f : (bs * metal::fast::exp(v1 - v) + 1.0f);
            v2 = v1; i2 = i1;
            v1 = v;  i1 = (int32_t)i;
        } else {
            bs += metal::fast::exp(v - v1);
            if (v > v2) { v2 = v; i2 = (int32_t)i; }
        }
    }

    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov1 = simd_shuffle_down(v1, off), ov2 = simd_shuffle_down(v2, off), os = simd_shuffle_down(bs, off);
        const int32_t oi1 = simd_shuffle_down(i1, off), oi2 = simd_shuffle_down(i2, off);
        const float nm = max(v1, ov1);
        if (nm != -INFINITY) {
            bs = ((v1  == -INFINITY) ? 0.0f : bs * metal::fast::exp(v1  - nm))
               + ((ov1 == -INFINITY) ? 0.0f : os * metal::fast::exp(ov1 - nm));
        }
        r3_merge_top2(v1, i1, v2, i2, ov1, oi1);
        r3_merge_top2(v1, i1, v2, i2, ov2, oi2);
    }

    threadgroup float sv1[8], sv2[8], ss[8];
    threadgroup int32_t si1[8], si2[8];
    if (lane == 0u) { sv1[sg] = v1; si1[sg] = i1; sv2[sg] = v2; si2[sg] = i2; ss[sg] = bs; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        v1 = (lane < 8u) ? sv1[lane] : -INFINITY; i1 = (lane < 8u) ? si1[lane] : -1;
        v2 = (lane < 8u) ? sv2[lane] : -INFINITY; i2 = (lane < 8u) ? si2[lane] : -1;
        bs = (lane < 8u) ? ss[lane]  : 0.0f;
        for (uint off = 4u; off > 0u; off >>= 1) {
            const float ov1 = simd_shuffle_down(v1, off), ov2 = simd_shuffle_down(v2, off), os = simd_shuffle_down(bs, off);
            const int32_t oi1 = simd_shuffle_down(i1, off), oi2 = simd_shuffle_down(i2, off);
            const float nm = max(v1, ov1);
            if (nm != -INFINITY) {
                bs = ((v1  == -INFINITY) ? 0.0f : bs * metal::fast::exp(v1  - nm))
                   + ((ov1 == -INFINITY) ? 0.0f : os * metal::fast::exp(ov1 - nm));
            }
            r3_merge_top2(v1, i1, v2, i2, ov1, oi1);
            r3_merge_top2(v1, i1, v2, i2, ov2, oi2);
        }
        if (lane == 0u) {
            const uint64_t o = (uint64_t)b * p.n_blocks + blk;
            blk_v1[o] = v1; blk_i1[o] = i1; blk_v2[o] = v2; blk_i2[o] = i2; blk_sum[o] = bs;
        }
    }
}

kernel void argmax_conf_top2_stage2_r3(
    device const float* blk_v1   [[buffer(0)]],
    device const int32_t* blk_i1 [[buffer(1)]],
    device const float* blk_v2   [[buffer(2)]],
    device const int32_t* blk_i2 [[buffer(3)]],
    device const float* blk_sum  [[buffer(4)]],
    device int32_t* out_ids      [[buffer(5)]], // [2]: id1, id2
    device float* out_probs      [[buffer(6)]], // [2]: p1, p2
    device float* out_max_lg     [[buffer(7)]], // [1]: v1
    constant ArgmaxTop2R3Params& p [[buffer(8)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    if (b >= p.B) return;
    float v1 = -INFINITY, v2 = -INFINITY, bs = 0.0f;
    int32_t i1 = -1, i2 = -1;
    for (uint i = tid; i < p.n_blocks; i += 256u) {
        const uint64_t o = (uint64_t)b * p.n_blocks + i;
        const float ov1 = blk_v1[o], ov2 = blk_v2[o], os = blk_sum[o];
        const int32_t oi1 = blk_i1[o], oi2 = blk_i2[o];
        const float nm = max(v1, ov1);
        if (nm != -INFINITY) {
            bs = ((v1  == -INFINITY) ? 0.0f : bs * metal::fast::exp(v1  - nm))
               + ((ov1 == -INFINITY) ? 0.0f : os * metal::fast::exp(ov1 - nm));
        }
        r3_merge_top2(v1, i1, v2, i2, ov1, oi1);
        r3_merge_top2(v1, i1, v2, i2, ov2, oi2);
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov1 = simd_shuffle_down(v1, off), ov2 = simd_shuffle_down(v2, off), os = simd_shuffle_down(bs, off);
        const int32_t oi1 = simd_shuffle_down(i1, off), oi2 = simd_shuffle_down(i2, off);
        const float nm = max(v1, ov1);
        if (nm != -INFINITY) {
            bs = ((v1  == -INFINITY) ? 0.0f : bs * metal::fast::exp(v1  - nm))
               + ((ov1 == -INFINITY) ? 0.0f : os * metal::fast::exp(ov1 - nm));
        }
        r3_merge_top2(v1, i1, v2, i2, ov1, oi1);
        r3_merge_top2(v1, i1, v2, i2, ov2, oi2);
    }
    threadgroup float sv1[8], sv2[8], ss[8];
    threadgroup int32_t si1[8], si2[8];
    if (lane == 0u) { sv1[sg] = v1; si1[sg] = i1; sv2[sg] = v2; si2[sg] = i2; ss[sg] = bs; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        v1 = (lane < 8u) ? sv1[lane] : -INFINITY; i1 = (lane < 8u) ? si1[lane] : -1;
        v2 = (lane < 8u) ? sv2[lane] : -INFINITY; i2 = (lane < 8u) ? si2[lane] : -1;
        bs = (lane < 8u) ? ss[lane]  : 0.0f;
        for (uint off = 4u; off > 0u; off >>= 1) {
            const float ov1 = simd_shuffle_down(v1, off), ov2 = simd_shuffle_down(v2, off), os = simd_shuffle_down(bs, off);
            const int32_t oi1 = simd_shuffle_down(i1, off), oi2 = simd_shuffle_down(i2, off);
            const float nm = max(v1, ov1);
            if (nm != -INFINITY) {
                bs = ((v1  == -INFINITY) ? 0.0f : bs * metal::fast::exp(v1  - nm))
                   + ((ov1 == -INFINITY) ? 0.0f : os * metal::fast::exp(ov1 - nm));
            }
            r3_merge_top2(v1, i1, v2, i2, ov1, oi1);
            r3_merge_top2(v1, i1, v2, i2, ov2, oi2);
        }
        if (lane == 0u) {
            const float inv_s = 1.0f / max(bs, 1e-20f);
            out_ids[2u * b + 0u] = max(i1, 0);
            out_ids[2u * b + 1u] = max(i2, 0);
            out_probs[2u * b + 0u] = inv_s;
            out_probs[2u * b + 1u] = (v2 > -1e20f) ? (metal::fast::exp(v2 - v1) * inv_s) : 0.0f;
            out_max_lg[b] = v1;
        }
    }
}

// ============================================================================
// Zero-Overhead Tree-Aware KDA Conv1d + Gated Delta + NoPE MLA SDPA
// ============================================================================
struct KdaConvTreeR3Params {
    uint32_t B;
    uint32_t D;
    uint32_t head_dim;
    float eps;
    float q_scale;
    uint32_t br1_off;
};

kernel void kda_conv1d_silu_l2norm_tree_r3(
    device const bfloat* q_in          [[buffer(0)]],
    device const bfloat* k_in          [[buffer(1)]],
    device const bfloat* v_in          [[buffer(2)]],
    device bfloat* q_out               [[buffer(3)]],
    device bfloat* k_out               [[buffer(4)]],
    device bfloat* v_out               [[buffer(5)]],
    device const bfloat* q_cw          [[buffer(6)]],
    device const bfloat* k_cw          [[buffer(7)]],
    device const bfloat* v_cw          [[buffer(8)]],
    device const bfloat* conv_state_in [[buffer(9)]],
    device bfloat* conv_state_out      [[buffer(10)]],
    constant KdaConvTreeR3Params& p    [[buffer(11)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x, kind = tgid.y;
    const uint ch = h * p.head_dim + tid;

    device const bfloat* ibuf = (kind == 0u) ? q_in  : ((kind == 1u) ? k_in  : v_in);
    device bfloat*       obuf = (kind == 0u) ? q_out : ((kind == 1u) ? k_out : v_out);
    device const bfloat* cw = ((kind == 0u) ? q_cw : ((kind == 1u) ? k_cw : v_cw)) + (uint64_t)ch * 4u;
    const float w0 = (float)cw[0], w1 = (float)cw[1], w2 = (float)cw[2], w3 = (float)cw[3];

    device const bfloat* sin_p = conv_state_in + (uint64_t)kind * 3u * p.D;
    float s0 = (float)sin_p[0u * p.D + ch];
    float s1 = (float)sin_p[1u * p.D + ch];
    float s2 = (float)sin_p[2u * p.D + ch];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    threadgroup float sbuf[4];

    for (uint t = 0u; t < p.B; ++t) {
        if (p.br1_off > 0u && t == p.br1_off) { s0 = a0; s1 = a1; s2 = a2; }
        const float x = (float)ibuf[(uint64_t)t * p.D + ch];
        const float c_val = silu_f32((float)(bfloat)(s0 * w0 + s1 * w1 + s2 * w2 + x * w3));
        s0 = s1; s1 = s2; s2 = x;
        if (t == 0u) { a0 = s0; a1 = s1; a2 = s2; }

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

    device bfloat* sout_p = conv_state_out + (uint64_t)kind * 3u * p.D;
    sout_p[0u * p.D + ch] = (bfloat)s0;
    sout_p[1u * p.D + ch] = (bfloat)s1;
    sout_p[2u * p.D + ch] = (bfloat)s2;
}

struct KdaDeltaTreeR3Params {
    uint32_t B;
    uint32_t H;
    uint32_t D;
    float lower_bound;
    uint32_t br1_off;
};

kernel void kda_gated_delta_step_tree_r3(
    device const bfloat* Q           [[buffer(0)]],
    device const bfloat* K           [[buffer(1)]],
    device const bfloat* V           [[buffer(2)]],
    device const bfloat* A           [[buffer(3)]],
    device const bfloat* B_in        [[buffer(4)]],
    device const bfloat* A_log       [[buffer(5)]],
    device const bfloat* dt_b        [[buffer(6)]],
    device const float* st_in        [[buffer(7)]],
    device float* st_out             [[buffer(8)]],
    device bfloat* Y_out             [[buffer(9)]],
    constant KdaDeltaTreeR3Params& p [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint dv = tgid.x * 4u + sg;
    const uint h  = tgid.y;
    if (dv >= p.D || h >= p.H) return;

    const uint dk0 = lane * 4u;
    const uint64_t st_off = ((uint64_t)h * p.D + dv) * p.D + dk0;
    float4 st = *(device const float4*)(st_in + st_off);
    float4 st_anc = float4(0.0f);

    const float exp_A = metal::precise::exp((float)A_log[h]);
    const float4 dt4 = float4(*(device const bfloat4*)(dt_b + (uint64_t)h * p.D + dk0));
    const uint64_t hd_stride = (uint64_t)p.H * p.D;
    const uint64_t h_off = (uint64_t)h * p.D;

    for (uint t = 0u; t < p.B; ++t) {
        if (p.br1_off > 0u && t == p.br1_off) st = st_anc;
        const uint64_t tok_h = (uint64_t)t * hd_stride + h_off;
        const float4 qv = float4(*(device const bfloat4*)(Q + tok_h + dk0));
        const float4 kv = float4(*(device const bfloat4*)(K + tok_h + dk0));
        const float4 av = float4(*(device const bfloat4*)(A + tok_h + dk0));
        const float v_dv = (float)V[tok_h + dv];
        const float beta = sigmoid_f32((float)B_in[(uint64_t)t * p.H + h]);

        const float4 z = (av + dt4) * exp_A;
        const float4 g = float4(
            metal::fast::exp(p.lower_bound * sigmoid_f32(z.x)),
            metal::fast::exp(p.lower_bound * sigmoid_f32(z.y)),
            metal::fast::exp(p.lower_bound * sigmoid_f32(z.z)),
            metal::fast::exp(p.lower_bound * sigmoid_f32(z.w))
        );

        st *= g;
        const float kv_mem = simd_sum(dot(st, kv));
        const float delta = (v_dv - kv_mem) * beta;
        st = fma(kv, delta, st);
        if (t == 0u) st_anc = st;
        const float out = simd_sum(dot(st, qv));
        if (lane == 0u) Y_out[tok_h + dv] = (bfloat)out;
    }

    *(device float4*)(st_out + st_off) = st;
}

struct MlaTreeR3Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t br1_off;
    uint32_t pos0;
    uint32_t pos1;
    uint32_t mode;
    float    scale;
};

kernel void mla_sdpa_nope_tree_r3(
    device const bfloat* q_abs    [[buffer(0)]],
    device const bfloat* kv_cache [[buffer(1)]],
    device bfloat* o_abs          [[buffer(2)]],
    constant MlaTreeR3Params& p   [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;

    uint max_t = p.start_pos + b;
    uint skip_lo = 0xFFFFFFFFu, skip_hi = 0u;
    if (p.mode == 0u) {
        if (p.br1_off > 0u && b >= p.br1_off) {
            skip_lo = p.start_pos + 1u;
            skip_hi = p.start_pos + p.br1_off;
        }
    } else {
        if (b == 0u) {
            max_t = p.pos0;
        } else {
            max_t = p.pos1;
            skip_lo = p.start_pos + 1u;
            skip_hi = p.br1_off;
        }
    }

    constexpr float LOG2E = 1.44269504088896341f;
    const float sc2 = p.scale * LOG2E;
    device const bfloat* qp = q_abs + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
    const ulong2 qu0 = *(device const ulong2*)(qp), qu1 = *(device const ulong2*)(qp + 8u);
    const float4 q0 = float4(as_type<bfloat4>(qu0.x)) * sc2, q1 = float4(as_type<bfloat4>(qu0.y)) * sc2;
    const float4 q2 = float4(as_type<bfloat4>(qu1.x)) * sc2, q3 = float4(as_type<bfloat4>(qu1.y)) * sc2;

    float m = -INFINITY, l = 0.0f;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);

    for (uint t = sg; t <= max_t; t += 4u) {
        if (t >= skip_lo && t < skip_hi) continue;
        device const bfloat* kvp = kv_cache + (uint64_t)t * 512u + lane * 16u;
        const ulong2 ku0 = *(device const ulong2*)(kvp), ku1 = *(device const ulong2*)(kvp + 8u);
        const float4 k0 = float4(as_type<bfloat4>(ku0.x)), k1 = float4(as_type<bfloat4>(ku0.y));
        const float4 k2 = float4(as_type<bfloat4>(ku1.x)), k3 = float4(as_type<bfloat4>(ku1.y));

        const float s = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        const float nm = max(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : fast::exp2(m - nm);
        const float w = fast::exp2(s - nm);
        l = l * alpha + w;
        m = nm;
        a0 = fma(a0, alpha, k0 * w);
        a1 = fma(a1, alpha, k1 * w);
        a2 = fma(a2, alpha, k2 * w);
        a3 = fma(a3, alpha, k3 * w);
    }

    threadgroup float sm_m[4], sm_l[4];
    threadgroup float4 sm_a0[4][32], sm_a1[4][32], sm_a2[4][32], sm_a3[4][32];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_a0[sg][lane] = a0; sm_a1[sg][lane] = a1; sm_a2[sg][lane] = a2; sm_a3[sg][lane] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        const float w0 = (sm_m[0] == -INFINITY) ? 0.0f : fast::exp2(sm_m[0] - gm);
        const float w1 = (sm_m[1] == -INFINITY) ? 0.0f : fast::exp2(sm_m[1] - gm);
        const float w2 = (sm_m[2] == -INFINITY) ? 0.0f : fast::exp2(sm_m[2] - gm);
        const float w3 = (sm_m[3] == -INFINITY) ? 0.0f : fast::exp2(sm_m[3] - gm);
        const float inv_l = 1.0f / max(sm_l[0]*w0 + sm_l[1]*w1 + sm_l[2]*w2 + sm_l[3]*w3, 1e-20f);
        const float4 r0 = (sm_a0[0][lane]*w0 + sm_a0[1][lane]*w1 + sm_a0[2][lane]*w2 + sm_a0[3][lane]*w3) * inv_l;
        const float4 r1 = (sm_a1[0][lane]*w0 + sm_a1[1][lane]*w1 + sm_a1[2][lane]*w2 + sm_a1[3][lane]*w3) * inv_l;
        const float4 r2 = (sm_a2[0][lane]*w0 + sm_a2[1][lane]*w1 + sm_a2[2][lane]*w2 + sm_a2[3][lane]*w3) * inv_l;
        const float4 r3 = (sm_a3[0][lane]*w0 + sm_a3[1][lane]*w1 + sm_a3[2][lane]*w2 + sm_a3[3][lane]*w3) * inv_l;
        device bfloat* op = o_abs + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
        *(device bfloat4*)(op +  0u) = bfloat4(r0);
        *(device bfloat4*)(op +  4u) = bfloat4(r1);
        *(device bfloat4*)(op +  8u) = bfloat4(r2);
        *(device bfloat4*)(op + 12u) = bfloat4(r3);
    }
}
