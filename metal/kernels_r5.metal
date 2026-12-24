#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "common.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r5.metal — GLM-5.3-Flash Move 37 Round 5 M5 Ultra Super-Kernels
//   1. Fused 1-TG Router Top-8 + Count-Split Bucket Builder (moe_rtr_bkt_split_r5):
//      Splits active experts (288 total) by token count:
//        - c <= split_thresh -> zero-barrier 2-row GEMV (moe_q4_verify_gu/dn_2r_r3)
//        - c >  split_thresh -> Move 37 Double-Buffered BM=16 oQ4 NAX (nax16_db)
//      Both dispatches execute CONCURRENTLY in the same wave with ZERO extra barriers!
//   2. Double-Buffered BM=16 BN=32(G+U) BK=64 2-SG oQ4 NAX Gate+Up+LimitedSwiGLU(10)
//      (moe_q4_nax16_db_gu): 17.0 KiB Ws[2][64*68], 0x4300 bitwise BF16 dequant,
//      zero smX, 1 exact group_size=64 per iter, 1 barrier/K64!
//   3. Double-Buffered BM=16 BN=64 BK=64 2-SG oQ4 NAX Down
//      (moe_q4_nax16_db_dn): 17.0 KiB Ws[2][64*68], 0x4300 bitwise BF16 dequant!
// ============================================================================

inline short2 r5_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    return short2(short(((qid & 2) | (lane & 1)) * 4),
                  short((qid & 4) | ((lane >> 1) & 3)));
}

inline uint r5_stripe_bijection(uint raw, uint count) {
    if (count < 2u) return raw;
    const uint half_c = count >> 1;
    if (raw < (half_c << 1)) return ((raw & 1u) != 0u) ? (half_c + (raw >> 1)) : (raw >> 1);
    return raw;
}

inline void r5_dequant_u4_32_bf4(uint4 w4, float sc, float bi, threadgroup bfloat4* dst) {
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

template <typename CT>
inline void r5_load_b_tg(thread CT& pb, const threadgroup bfloat* Ws, int stride, int tn, int koff, short2 home) {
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
inline void r5_load_a_dev(thread CT& pa, device const bfloat* a0, device const bfloat* a1) {
    const bfloat4 v0 = *(device const bfloat4*)a0;
    const bfloat4 v1 = *(device const bfloat4*)a1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j]     = v0[j];
        pa[4 + j] = v1[j];
    }
}

// ============================================================================
// 1. Fused 1-TG Router Top-8 + Count-Split Bucket Builder (288 experts, B=2..63)
//    Emits:
//      - tiles_lo -> ind_lo_gu=(256, n_lo, 1), ind_lo_dn=(512, n_lo, 1) [ver_2r_r3]
//      - tiles_hi -> ind_hi_gu=(64,  n_hi, 1), ind_hi_dn=(64,  n_hi, 1) [nax16_db]
//    Grid = (1, 1, 1), TG = (256 = 8 SGs)
// ============================================================================
struct RouterBktSplitR5Params {
    uint32_t B;
    uint32_t E;            // 288
    uint32_t top_k;        // 8
    uint32_t split_thresh; // 0=pure NAX16, 1=(c==1 GEMV, c>=2 NAX16), 2=(c<=2 GEMV, c>=3 NAX16), 999=pure GEMV
    uint32_t hi_tile_off;  // offset in uint2s into work_tiles for tiles_hi (e.g. 2048)
    float scale;           // ROUTED_SCALE
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_rtr_bkt_split_r5(
    device const float* logits        [[buffer(0)]],  // [B, 288]
    device const bfloat* bias         [[buffer(1)]],  // [288]
    device uint32_t* out_ids          [[buffer(2)]],  // [B * 8]
    device float* out_weights         [[buffer(3)]],  // [B * 8]
    device uint32_t* offsets          [[buffer(4)]],  // [289]
    device uint32_t* sorted_slots     [[buffer(5)]],  // [B * 8]
    device uint2* work_tiles          [[buffer(6)]],  // [0..hi_tile_off-1]=lo, [hi_tile_off..]=hi
    device uint32_t* ind_lo_gu        [[buffer(7)]],  // [3] (256, n_lo, 1)
    device uint32_t* ind_lo_dn        [[buffer(8)]],  // [3] (512, n_lo, 1)
    device uint32_t* ind_hi_gu        [[buffer(9)]],  // [3] (64,  n_hi, 1)
    device uint32_t* ind_hi_dn        [[buffer(10)]], // [3] (64,  n_hi, 1)
    constant RouterBktSplitR5Params& p [[buffer(11)]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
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
        uint run = 0u, n_lo = 0u, n_hi = 0u;
        for (uint e = 0u; e < 288u; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = run;
            atomic_store_explicit(&cursors[e], run, memory_order_relaxed);
            if (c > 0u) {
                if (c <= p.split_thresh) {
                    for (uint base = 0u; base < c; base += 16u) {
                        work_tiles[n_lo++] = uint2(e, run + base);
                    }
                } else {
                    for (uint base = 0u; base < c; base += 16u) {
                        work_tiles[p.hi_tile_off + n_hi++] = uint2(e, run + base);
                    }
                }
            }
            run += c;
        }
        offsets[288] = run;
        ind_lo_gu[0] = 256u; ind_lo_gu[1] = n_lo; ind_lo_gu[2] = 1u;
        ind_lo_dn[0] = 512u; ind_lo_dn[1] = n_lo; ind_lo_dn[2] = 1u;
        ind_hi_gu[0] = 64u;  ind_hi_gu[1] = n_hi; ind_hi_gu[2] = 1u;
        ind_hi_dn[0] = 64u;  ind_hi_dn[1] = n_hi; ind_hi_dn[2] = 1u;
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

struct MoeNax16R5Params {
    uint32_t top_k;       // 8
    uint32_t N;           // 2048 (GU) / 4096 (DN)
    uint32_t K;           // 4096 (GU) / 2048 (DN)
    uint32_t hi_tile_off; // 2048
};

// ============================================================================
// 2. Move 37 Double-Buffered BM=16 BN=32(G+U) BK=64 2-SG oQ4 NAX Gate+Up+LimitedSwiGLU(10)
//    - 64 threads (2 SGs): 1 thread = 1 W-row = 1 exact oQ4 group_size=64 (2 uint4 + 1 sc + 1 bi)!
//    - Double-buffered Ws[2][64 * 68] = 17.0 KiB, ZERO smX, 1 barrier/K64!
//    - Writes UNSORTED mid[slot] so ver_2r_r3 & nax16_db run CONCURRENTLY!
//    - Grid indirect = (64, n_hi, 1), TG = (64 = 2 SGs)
// ============================================================================
[[max_total_threads_per_threadgroup(64)]]
kernel void moe_q4_nax16_db_gu(
    device const bfloat* x_norm     [[buffer(0)]],  // [B, 4096]
    device const uint32_t* offsets  [[buffer(1)]],  // [289]
    device const uint32_t* sorted_s [[buffer(2)]],  // [B * 8]
    device const uint2* work_tiles  [[buffer(3)]],  // tiles_hi at +p.hi_tile_off
    device const uint32_t* Wg       [[buffer(4)]],  // [288, 2048, 512] u32
    device const bfloat* Sg         [[buffer(5)]],  // [288, 2048, 64]
    device const bfloat* Bg         [[buffer(6)]],  // [288, 2048, 64]
    device const uint32_t* Wu       [[buffer(7)]],  // [288, 2048, 512] u32
    device const bfloat* Su         [[buffer(8)]],  // [288, 2048, 64]
    device const bfloat* Bu         [[buffer(9)]],  // [288, 2048, 64]
    device bfloat* mid              [[buffer(10)]], // [B * 8, 2048] UNSORTED
    constant MoeNax16R5Params& p    [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r5_stripe_bijection(tgid.x, 64u);
    const uint2 tile  = work_tiles[p.hi_tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(16u, end - m0);
    const uint n0     = n_tile * 32u;

    threadgroup bfloat Ws[2][64 * 68];

    const uint tid = sg * 32u + lane;
    const int tn   = int(sg) * 32;
    const short2 home = r5_frag_home(lane);

    const int r0 = min((int)home.y, mc - 1);
    const int r1 = min((int)home.y + 8, mc - 1);
    const uint slot0 = sorted_s[m0 + (uint)r0];
    const uint slot1 = sorted_s[m0 + (uint)r1];
    device const bfloat* x0_base = x_norm + (uint64_t)(slot0 >> 3) * 4096ull + (uint64_t)home.x;
    device const bfloat* x1_base = x_norm + (uint64_t)(slot1 >> 3) * 4096ull + (uint64_t)home.x;

    // 1 thread = 1 W-row: 0..15 sg0-G, 16..31 sg0-U, 32..47 sg1-G, 48..63 sg1-U
    const uint rw    = tid;
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u);
    const uint64_t wrow = (uint64_t)e * 2048ull + n0 + n_loc;
    device const uint32_t* wbase = (is_up ? Wu : Wg) + wrow * 512ull;
    device const bfloat*   sbase = (is_up ? Su : Sg) + wrow * 64ull;
    device const bfloat*   bbase = (is_up ? Bu : Bg) + wrow * 64ull;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    // Prologue: group g = 0 -> Ws[0]
    {
        const uint4 w4_0 = *(device const uint4*)(wbase);
        const uint4 w4_1 = *(device const uint4*)(wbase + 4u);
        const float sc = (float)sbase[0], bi = (float)bbase[0];
        threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[0] + rw * 68u);
        r5_dequant_u4_32_bf4(w4_0, sc, bi, wd);
        r5_dequant_u4_32_bf4(w4_1, sc, bi, wd + 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < 64u; ++g) {
        const uint cur = g & 1u;
        const uint nxt = cur ^ 1u;
        const bool has_next = (g + 1u < 64u);

        uint4 nw0 = uint4(0u), nw1 = uint4(0u);
        float nsc = 0.0f, nbi = 0.0f;
        if (has_next) {
            const uint ng = g + 1u;
            nw0 = *(device const uint4*)(wbase + ng * 8u);
            nw1 = *(device const uint4*)(wbase + ng * 8u + 4u);
            nsc = (float)sbase[ng];
            nbi = (float)bbase[ng];
        }

        const uint kb = g * 64u;
        device const bfloat* x0k = x0_base + kb;
        device const bfloat* x1k = x1_base + kb;
        #pragma clang loop unroll(full)
        for (short sub = 0; sub < 4; ++sub) {
            const int koff = sub * 16;
            r5_load_b_tg(pb, Ws[cur], 68, tn, koff, home);
            r5_load_a_dev(pa, x0k + koff, x1k + koff);
            mma_op.run(pa, pb, c_acc);
        }

        if (has_next) {
            threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[nxt] + rw * 68u);
            r5_dequant_u4_32_bf4(nw0, nsc, nbi, wd);
            r5_dequant_u4_32_bf4(nw1, nsc, nbi, wd + 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col_base = n0 + sg * 16u + (uint)home.x;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int rr = (int)home.y + i * 8;
        if (rr < mc) {
            bfloat4 o4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const float gv = (float)(bfloat)c_acc[i * 4 + j];
                const float uv = (float)(bfloat)c_acc[8 + i * 4 + j];
                o4[j] = (bfloat)limited_swiglu_f32(gv, uv, 10.0f);
            }
            const uint dst_s = (i == 0) ? slot0 : slot1;
            *(device bfloat4*)(mid + (uint64_t)dst_s * 2048ull + col_base) = o4;
        }
    }
}

// ============================================================================
// 3. Move 37 Double-Buffered BM=16 BN=64 BK=64 2-SG oQ4 NAX Down
//    - Reads UNSORTED mid[slot], writes UNSORTED out[slot]
//    - Grid indirect = (64, n_hi, 1), TG = (64 = 2 SGs)
// ============================================================================
[[max_total_threads_per_threadgroup(64)]]
kernel void moe_q4_nax16_db_dn(
    device const bfloat* mid        [[buffer(0)]], // [B * 8, 2048] UNSORTED
    device const uint32_t* offsets  [[buffer(1)]], // [289]
    device const uint32_t* sorted_s [[buffer(2)]], // [B * 8]
    device const uint2* work_tiles  [[buffer(3)]], // tiles_hi at +p.hi_tile_off
    device const uint32_t* Wd       [[buffer(4)]], // [288, 4096, 256] u32
    device const bfloat* Sd         [[buffer(5)]], // [288, 4096, 32]
    device const bfloat* Bd         [[buffer(6)]], // [288, 4096, 32]
    device bfloat* out              [[buffer(7)]], // [B * 8, 4096] UNSORTED
    constant MoeNax16R5Params& p    [[buffer(8)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r5_stripe_bijection(tgid.x, 64u);
    const uint2 tile  = work_tiles[p.hi_tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(16u, end - m0);
    const uint h0     = n_tile * 64u;

    threadgroup bfloat Ws[2][64 * 68];

    const uint tid = sg * 32u + lane;
    const int tn   = int(sg) * 32;
    const short2 home = r5_frag_home(lane);

    const int r0 = min((int)home.y, mc - 1);
    const int r1 = min((int)home.y + 8, mc - 1);
    const uint slot0 = sorted_s[m0 + (uint)r0];
    const uint slot1 = sorted_s[m0 + (uint)r1];
    device const bfloat* x0_base = mid + (uint64_t)slot0 * 2048ull + (uint64_t)home.x;
    device const bfloat* x1_base = mid + (uint64_t)slot1 * 2048ull + (uint64_t)home.x;

    const uint rw = tid;
    const uint64_t wrow = (uint64_t)e * 4096ull + h0 + rw;
    device const uint32_t* wbase = Wd + wrow * 256ull;
    device const bfloat*   sbase = Sd + wrow * 32ull;
    device const bfloat*   bbase = Bd + wrow * 32ull;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    {
        const uint4 w4_0 = *(device const uint4*)(wbase);
        const uint4 w4_1 = *(device const uint4*)(wbase + 4u);
        const float sc = (float)sbase[0], bi = (float)bbase[0];
        threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[0] + rw * 68u);
        r5_dequant_u4_32_bf4(w4_0, sc, bi, wd);
        r5_dequant_u4_32_bf4(w4_1, sc, bi, wd + 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < 32u; ++g) {
        const uint cur = g & 1u;
        const uint nxt = cur ^ 1u;
        const bool has_next = (g + 1u < 32u);

        uint4 nw0 = uint4(0u), nw1 = uint4(0u);
        float nsc = 0.0f, nbi = 0.0f;
        if (has_next) {
            const uint ng = g + 1u;
            nw0 = *(device const uint4*)(wbase + ng * 8u);
            nw1 = *(device const uint4*)(wbase + ng * 8u + 4u);
            nsc = (float)sbase[ng];
            nbi = (float)bbase[ng];
        }

        const uint kb = g * 64u;
        device const bfloat* x0k = x0_base + kb;
        device const bfloat* x1k = x1_base + kb;
        #pragma clang loop unroll(full)
        for (short sub = 0; sub < 4; ++sub) {
            const int koff = sub * 16;
            r5_load_b_tg(pb, Ws[cur], 68, tn, koff, home);
            r5_load_a_dev(pa, x0k + koff, x1k + koff);
            mma_op.run(pa, pb, c_acc);
        }

        if (has_next) {
            threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[nxt] + rw * 68u);
            r5_dequant_u4_32_bf4(nw0, nsc, nbi, wd);
            r5_dequant_u4_32_bf4(nw1, nsc, nbi, wd + 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col0 = h0 + (uint)tn + (uint)home.x;
    const uint col1 = col0 + 16u;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int rr = (int)home.y + i * 8;
        if (rr < mc) {
            const uint dst_s = (i == 0) ? slot0 : slot1;
            device bfloat* yrow = out + (uint64_t)dst_s * 4096ull;
            *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c_acc[i*4+0], (bfloat)c_acc[i*4+1], (bfloat)c_acc[i*4+2], (bfloat)c_acc[i*4+3]);
            *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c_acc[8+i*4+0], (bfloat)c_acc[8+i*4+1], (bfloat)c_acc[8+i*4+2], (bfloat)c_acc[8+i*4+3]);
        }
    }
}
