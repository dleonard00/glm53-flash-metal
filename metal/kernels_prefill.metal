#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_prefill.metal — Metal 4.1 NAX Prefill & Bucketed Q4 MoE Verify
// Supports native MLX affine (4/5/6/8-bit, g=64) weights + BF16 + LimitedSwiGLU(10.0)
// ============================================================================

// Dequantize 16 affine elements (k_off is multiple of 16, all 16 inside ONE group g = k_off >> 6!)
inline void dequant_affine_16_to_bf16(
    device const uchar* w_row, uint k_off, uint bits, float sc, float bi,
    threadgroup bfloat* dst
) {
    if (bits == 8u) {
        uint4 v = *(device const uint4*)(w_row + k_off);
        *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(fma(unpack_q8_4(v.x), sc, bi));
        *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(fma(unpack_q8_4(v.y), sc, bi));
        *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(fma(unpack_q8_4(v.z), sc, bi));
        *(threadgroup bfloat4*)(dst + 12u) = bfloat4(fma(unpack_q8_4(v.w), sc, bi));
    } else if (bits == 4u) {
        uint2 v = *(device const uint2*)(w_row + (k_off >> 1));
        *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(fma(unpack_q4_lo4(v.x), sc, bi));
        *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(fma(unpack_q4_hi4(v.x), sc, bi));
        *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(fma(unpack_q4_lo4(v.y), sc, bi));
        *(threadgroup bfloat4*)(dst + 12u) = bfloat4(fma(unpack_q4_hi4(v.y), sc, bi));
    } else if (bits == 5u) {
        float4 q0, q1, q2, q3;
        unpack_q5_16(w_row, k_off, q0, q1, q2, q3);
        *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(fma(q0, sc, bi));
        *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(fma(q1, sc, bi));
        *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(fma(q2, sc, bi));
        *(threadgroup bfloat4*)(dst + 12u) = bfloat4(fma(q3, sc, bi));
    } else {
        float4 q0, q1, q2, q3;
        unpack_q6_16(w_row, k_off, q0, q1, q2, q3);
        *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(fma(q0, sc, bi));
        *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(fma(q1, sc, bi));
        *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(fma(q2, sc, bi));
        *(threadgroup bfloat4*)(dst + 12u) = bfloat4(fma(q3, sc, bi));
    }
}

// Dedicated branchless Q4 dequant of 16 elements inside ONE group g (k_off multiple of 16)
inline void dequant_q4_16_to_bf16(
    device const uchar* w_row, uint k_off, float sc, float bi,
    threadgroup bfloat* dst
) {
    uint2 v = *(device const uint2*)(w_row + (k_off >> 1));
    *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(fma(unpack_q4_lo4(v.x), sc, bi));
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(fma(unpack_q4_hi4(v.x), sc, bi));
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(fma(unpack_q4_lo4(v.y), sc, bi));
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4(fma(unpack_q4_hi4(v.y), sc, bi));
}

// --- 1. NAX Native MLX Affine GEMM (128x64x64, execution_simdgroups<8> = 256 threads!) ---
// 24 KB TG mem, 32 accum regs/thread (ZERO spill!), 2x less W reads & dequant, 16 weights/thread!
// Grid = (ceil(N/64), ceil(M/128), 1), TG = (256)
struct AffineNaxParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t bits;   // 4, 5, 6, 8
    uint32_t flags;  // bit0: out_is_f32
};

kernel void gemm_affine_nax(
    device const bfloat* A      [[buffer(0)]], // [M, K]
    device const uchar* W       [[buffer(1)]], // [N, K*bits/8]
    device const bfloat* S      [[buffer(2)]], // [N, K/64]
    device const bfloat* Bi     [[buffer(3)]], // [N, K/64]
    device uchar* C_raw         [[buffer(4)]], // [M, N] bf16 or f32
    constant AffineNaxParams& p [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 128u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    uint m_cnt = min(128u, p.M - m0);

    threadgroup bfloat smA[128][64];
    threadgroup bfloat smW[64][64];

    // 256 threads -> 64 rows (r_idx = 0..63) x 4 col-blocks (c_off = 0, 16, 32, 48)
    uint r_idx = tid >> 2;          // 0..63
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint n_grp = p.K >> 6;
    uint row_bytes = (p.K * p.bits) >> 3;

    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    device const uchar* w_row = W + (uint64_t)row_g * row_bytes;
    device const bfloat* s_row = S + (uint64_t)row_g * n_grp;
    device const bfloat* b_row = Bi + (uint64_t)row_g * n_grp;

    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    if (m_cnt <= 32u) {
        constexpr auto desc32 = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc32, execution_simdgroups<8>> op32;
        auto tA32 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 32>());
        auto cT = op32.get_destination_cooperative_tensor<decltype(tA32), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 64u) {
            if (r_idx < 32u) {
                if (r_idx < m_cnt) {
                    uint64_t ao = (uint64_t)(m0 + r_idx) * p.K + k + c_off;
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(A + ao);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
                }
            }
            uint g = k >> 6;
            if (valid_w) dequant_affine_16_to_bf16(w_row, k + c_off, p.bits, (float)s_row[g], (float)b_row[g], &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op32.run(tA32, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (p.flags & 1u) {
            device float* Cf = (device float*)C_raw;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < m_cnt && col < p.N) Cf[(uint64_t)(m0 + rr) * p.N + col] = cT[i];
            }
        } else {
            device bfloat* Cb = (device bfloat*)C_raw;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < m_cnt && col < p.N) Cb[(uint64_t)(m0 + rr) * p.N + col] = (bfloat)cT[i];
            }
        }
    } else if (m_cnt <= 64u) {
        constexpr auto desc64 = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc64, execution_simdgroups<8>> op64;
        auto tA64 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 64>());
        auto cT = op64.get_destination_cooperative_tensor<decltype(tA64), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 64u) {
            if (r_idx < m_cnt) {
                uint64_t ao = (uint64_t)(m0 + r_idx) * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(A + ao);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
            }
            uint g = k >> 6;
            if (valid_w) dequant_affine_16_to_bf16(w_row, k + c_off, p.bits, (float)s_row[g], (float)b_row[g], &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op64.run(tA64, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (p.flags & 1u) {
            device float* Cf = (device float*)C_raw;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < m_cnt && col < p.N) Cf[(uint64_t)(m0 + rr) * p.N + col] = cT[i];
            }
        } else {
            device bfloat* Cb = (device bfloat*)C_raw;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < m_cnt && col < p.N) Cb[(uint64_t)(m0 + rr) * p.N + col] = (bfloat)cT[i];
            }
        }
    } else {
        constexpr auto desc128 = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc128, execution_simdgroups<8>> op128;
        auto tA128 = tensor<threadgroup bfloat, extents<int32_t, 64, 128>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 128>());
        auto cT = op128.get_destination_cooperative_tensor<decltype(tA128), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 64u) {
            {
                uint64_t ao0 = (uint64_t)(m0 + r_idx) * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(A + ao0);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(A + ao0 + 8u);
            }
            if (r_idx + 64u < m_cnt) {
                uint64_t ao1 = (uint64_t)(m0 + r_idx + 64u) * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_idx + 64u][c_off]      = *(device const ulong2*)(A + ao1);
                *(threadgroup ulong2*)&smA[r_idx + 64u][c_off + 8u] = *(device const ulong2*)(A + ao1 + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_idx + 64u][c_off]      = ulong2(0ull);
                *(threadgroup ulong2*)&smA[r_idx + 64u][c_off + 8u] = ulong2(0ull);
            }
            uint g = k >> 6;
            if (valid_w) dequant_affine_16_to_bf16(w_row, k + c_off, p.bits, (float)s_row[g], (float)b_row[g], &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op128.run(tA128, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (p.flags & 1u) {
            device float* Cf = (device float*)C_raw;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < m_cnt && col < p.N) Cf[(uint64_t)(m0 + rr) * p.N + col] = cT[i];
            }
        } else {
            device bfloat* Cb = (device bfloat*)C_raw;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < m_cnt && col < p.N) Cb[(uint64_t)(m0 + rr) * p.N + col] = (bfloat)cT[i];
            }
        }
    }
}

// --- 1B. Zero-smA Direct-Device-Tensor NAX Affine GEMM (8 KB TG mem, 4 SG = 128 threads -> 2-3x occupancy!) ---
// Reads A directly via Metal 4.1 hardware tensor slice (ZERO smA copy!), dequants 64x64 W tile into 8 KB smW.
// Grid = (ceil(N/64), ceil(M/64), 1), TG = (128)
template <uint BM>
inline void gemm_affine_nax_direct_impl(
    device bfloat* A,
    device const uchar* W,
    device const bfloat* S,
    device const bfloat* Bi,
    device uchar* C_raw,
    constant AffineNaxParams& p,
    threadgroup bfloat (&smW)[64][64],
    uint2 tgid,
    uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n_tile = stripe_tile_id(tgid.x, num_n);
    uint m0 = tgid.y * BM;
    uint n0 = n_tile * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    uint m_cnt = min(BM, p.M - m0);

    // 128 threads -> 32 rows per pass * 2 passes = 64 rows; 4 col-blocks (0, 16, 32, 48)
    uint r0_loc = tid >> 2;         // 0..31
    uint r1_loc = r0_loc + 32u;     // 32..63
    uint c_off  = (tid & 3u) << 4;  // 0, 16, 32, 48
    uint n_grp = p.K >> 6;
    uint row_bytes = (p.K * p.bits) >> 3;

    uint row_g0 = n0 + r0_loc, row_g1 = n0 + r1_loc;
    bool v0 = (row_g0 < p.N), v1 = (row_g1 < p.N);
    device const uchar* w_row0 = W + (uint64_t)row_g0 * row_bytes;
    device const uchar* w_row1 = W + (uint64_t)row_g1 * row_bytes;
    device const bfloat* s_row0 = S + (uint64_t)row_g0 * n_grp, *b_row0 = Bi + (uint64_t)row_g0 * n_grp;
    device const bfloat* s_row1 = S + (uint64_t)row_g1 * n_grp, *b_row1 = Bi + (uint64_t)row_g1 * n_grp;

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA_full = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA_full.slice(0, (int32_t)m0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (uint k = 0u; k < p.K; k += 64u) {
        uint g = k >> 6;
        if (v0) dequant_affine_16_to_bf16(w_row0, k + c_off, p.bits, (float)s_row0[g], (float)b_row0[g], &smW[r0_loc][c_off]);
        else { *(threadgroup ulong2*)&smW[r0_loc][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r0_loc][c_off + 8u] = ulong2(0ull); }
        if (v1) dequant_affine_16_to_bf16(w_row1, k + c_off, p.bits, (float)s_row1[g], (float)b_row1[g], &smW[r1_loc][c_off]);
        else { *(threadgroup ulong2*)&smW[r1_loc][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r1_loc][c_off + 8u] = ulong2(0ull); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA_full.slice((int32_t)k, (int32_t)m0);
        op.run(mA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.flags & 1u) {
        device float* Cf = (device float*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < m_cnt && col < p.N) Cf[(uint64_t)(m0 + rr) * p.N + col] = cT[i];
        }
    } else {
        device bfloat* Cb = (device bfloat*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < m_cnt && col < p.N) Cb[(uint64_t)(m0 + rr) * p.N + col] = (bfloat)cT[i];
        }
    }
}

kernel void gemm_affine_nax_m64(
    device bfloat* A            [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const bfloat* S      [[buffer(2)]],
    device const bfloat* Bi     [[buffer(3)]],
    device uchar* C_raw         [[buffer(4)]],
    constant AffineNaxParams& p [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[64][64]; gemm_affine_nax_direct_impl<64u>(A, W, S, Bi, C_raw, p, smW, tgid, tid); }

kernel void gemm_affine_nax_m32(
    device bfloat* A            [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const bfloat* S      [[buffer(2)]],
    device const bfloat* Bi     [[buffer(3)]],
    device uchar* C_raw         [[buffer(4)]],
    constant AffineNaxParams& p [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[64][64]; gemm_affine_nax_direct_impl<32u>(A, W, S, Bi, C_raw, p, smW, tgid, tid); }

// Ultra-high-occupancy 4 KB Zero-smA BM=16, BN=32, BK=64 NAX for c4 verify (B = 9..16 -> 2x TGs on 80 cores!)
// Grid = (ceil(N/32), 1, 1), TG = (128 = 4 simdgroups)
kernel void gemm_affine_nax_m16_n32(
    device bfloat* A            [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const bfloat* S      [[buffer(2)]],
    device const bfloat* Bi     [[buffer(3)]],
    device uchar* C_raw         [[buffer(4)]],
    constant AffineNaxParams& p [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    if (n0 >= p.N) return;
    uint m_cnt = min(16u, p.M);

    threadgroup bfloat smW[32][64]; // ONLY 4 KB!
    uint r_idx = tid >> 2;          // 0..31
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint n_grp = p.K >> 6;
    uint row_bytes = (p.K * p.bits) >> 3;
    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    device const uchar* w_row = W + (uint64_t)row_g * row_bytes;
    device const bfloat* s_row = S + (uint64_t)row_g * n_grp;
    device const bfloat* b_row = Bi + (uint64_t)row_g * n_grp;

    auto tA_full = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_cnt));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA_full.slice(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (uint k = 0u; k < p.K; k += 64u) {
        uint g = k >> 6;
        if (valid_w) dequant_affine_16_to_bf16(w_row, k + c_off, p.bits, (float)s_row[g], (float)b_row[g], &smW[r_idx][c_off]);
        else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA_full.slice((int32_t)k, 0);
        op.run(mA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.flags & 1u) {
        device float* Cf = (device float*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < m_cnt && col < p.N) Cf[(uint64_t)rr * p.N + col] = cT[i];
        }
    } else {
        device bfloat* Cb = (device bfloat*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < m_cnt && col < p.N) Cb[(uint64_t)rr * p.N + col] = (bfloat)cT[i];
        }
    }
}

// Zero-smA BM=128, BN=64, BK=64 with execution_simdgroups<8> (256 threads):
// ONLY 8 KB TG mem (smW only!), 32 accum regs/thread, 16 weights/thread dequant, 2x less W reads than m64!
// Grid = (ceil(N/64), ceil(M/128), 1), TG = (256)
kernel void gemm_affine_nax_m128(
    device bfloat* A            [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const bfloat* S      [[buffer(2)]],
    device const bfloat* Bi     [[buffer(3)]],
    device uchar* C_raw         [[buffer(4)]],
    constant AffineNaxParams& p [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n_tile = stripe_tile_id(tgid.x, num_n);
    uint m0 = tgid.y * 128u;
    uint n0 = n_tile * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    uint m_cnt = min(128u, p.M - m0);

    threadgroup bfloat smW[2][64][64]; // Double-buffered 16 KB -> 1 barrier per K-step!
    uint r_idx = tid >> 2;          // 0..63
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint n_grp = p.K >> 6;
    uint row_bytes = (p.K * p.bits) >> 3;

    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    device const uchar* w_row = W + (uint64_t)row_g * row_bytes;
    device const bfloat* s_row = S + (uint64_t)row_g * n_grp;
    device const bfloat* b_row = Bi + (uint64_t)row_g * n_grp;

    device bfloat* A_tile = A + (uint64_t)m0 * p.K;
    auto tA_tile = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A_tile, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_cnt));
    auto tW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA_tile.slice(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint buf = 0u;
    for (uint k = 0u; k < p.K; k += 64u) {
        uint g = k >> 6;
        if (valid_w) dequant_affine_16_to_bf16(w_row, k + c_off, p.bits, (float)s_row[g], (float)b_row[g], &smW[buf][r_idx][c_off]);
        else { *(threadgroup ulong2*)&smW[buf][r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[buf][r_idx][c_off + 8u] = ulong2(0ull); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA_tile.slice((int32_t)k, 0);
        if (buf == 0u) op.run(mA, tW0, cT);
        else           op.run(mA, tW1, cT);
        buf ^= 1u;
    }

    if (p.flags & 1u) {
        device float* Cf = (device float*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < m_cnt && col < p.N) Cf[(uint64_t)(m0 + rr) * p.N + col] = cT[i];
        }
    } else {
        device bfloat* Cb = (device bfloat*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < m_cnt && col < p.N) Cb[(uint64_t)(m0 + rr) * p.N + col] = (bfloat)cT[i];
        }
    }
}

// --- 2. NAX BF16 GEMM (64x64) -> BF16 or F32, optional BF16 bias add ---
struct Bf16NaxParams {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t flags; // bit0: out_bf16, bit1: has_bias
};

kernel void gemm_bf16_nax(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device uchar* C_raw       [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    int32_t m0 = (int32_t)(tgid.y * 64u);
    int32_t n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);

    bool has_b = (p.flags & 2u) != 0u;
    if (p.flags & 1u) {
        device bfloat* Cb = (device bfloat*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                float v = cT[i] + (has_b ? (float)bias[col] : 0.0f);
                Cb[(uint64_t)row * p.N + col] = (bfloat)v;
            }
        }
    } else {
        device float* Cf = (device float*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                float v = cT[i] + (has_b ? (float)bias[col] : 0.0f);
                Cf[(uint64_t)row * p.N + col] = v;
            }
        }
    }
}

// --- 3. GPU-Bucketed 288-Expert Q4 Affine MoE (Verify B=2..15 + NAX Prefill B>=16!) ---

struct MoeBucketBuildParams {
    uint32_t total_slots; // B * 8
    uint32_t num_experts; // 288
    uint32_t n_tiles_gu;  // 2048/8=256 (verify) or 2048/64=32 (NAX)
    uint32_t n_tiles_dn;  // 4096/8=512 (verify) or 4096/64=64 (NAX)
    uint32_t tile_m;      // 16 (verify) or 64 (NAX)
};

// Grid = (1), TG = (256)
kernel void moe_build_buckets_glm53(
    device const uint32_t* exp_ids [[buffer(0)]], // [B * 8]
    device uint32_t* offsets       [[buffer(1)]], // [289]
    device uint32_t* sorted_slots  [[buffer(2)]], // [B * 8]
    device uint2* work_tiles       [[buffer(3)]], // [max_tiles] (expert_id, base_offset)
    device uint32_t* ind_gu        [[buffer(4)]], // [3] (n_tiles_gu, n_work, 1)
    device uint32_t* ind_dn        [[buffer(5)]], // [3] (n_tiles_dn, n_work, 1)
    constant MoeBucketBuildParams& p [[buffer(6)]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[288];
    threadgroup atomic_uint cursors[288];

    for (uint e = tid; e < 288u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < 288u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u;
        uint n_tiles = 0u;
        for (uint e = 0u; e < 288u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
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

    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < 288u) {
            uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
        }
    }
}

struct MoeBucketParams {
    uint32_t top_k; // 8
    uint32_t N;     // 2048 (gu) or 4096 (down)
    uint32_t K;     // 4096 (gu) or 2048 (down)
};

// Zero-spill 1-row-per-simdgroup Q4 affine helper for cnt >= 2 (ONLY 2*NB regs + uint2 weights -> ZERO spilling, bit-exact with B=1!)
template <uint NB>
inline void moe_q4_verify_gu_1r(
    device const bfloat* X, device const uint32_t* sorted_s,
    device const uchar* gw, device const bfloat* gs, device const bfloat* gb,
    device const uchar* uw, device const bfloat* us, device const bfloat* ub,
    device bfloat* mid, uint base, uint r,
    constant MoeBucketParams& p, uint lane
) {
    float ag[NB], au[NB];
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; slots[i] = sorted_s[base + i]; }

    uint sub_g = lane >> 2;
    uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint g = (kb >> 6) + sub_g;
        uint bo = col >> 1;
        uint2 vgw = *(device const uint2*)(gw + bo);
        uint2 vuw = *(device const uint2*)(uw + bo);
        float sgv = (float)gs[g], bgv = (float)gb[g];
        float suv = (float)us[g], buv = (float)ub[g];
        float4 wg0 = unpack_q4_lo4(vgw.x), wg1 = unpack_q4_hi4(vgw.x), wg2 = unpack_q4_lo4(vgw.y), wg3 = unpack_q4_hi4(vgw.y);
        float4 wu0 = unpack_q4_lo4(vuw.x), wu1 = unpack_q4_hi4(vuw.x), wu2 = unpack_q4_lo4(vuw.y), wu3 = unpack_q4_hi4(vuw.y);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = X + (uint64_t)(slots[i] / p.top_k) * p.K + col;
            ulong2 xr0 = *(device const ulong2*)(xp), xr1 = *(device const ulong2*)(xp + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            float4 xs = x0 + x1 + x2 + x3;
            float sx = xs.x + xs.y + xs.z + xs.w;
            float dg = dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3);
            float du = dot(wu0, x0) + dot(wu1, x1) + dot(wu2, x2) + dot(wu3, x3);
            ag[i] = fma(dg, sgv, fma(sx, bgv, ag[i]));
            au[i] = fma(du, suv, fma(sx, buv, au[i]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = simd_sum(ag[i]);
        float ou = simd_sum(au[i]);
        if (lane == 0u) mid[(uint64_t)slots[i] * p.N + r] = (bfloat)limited_swiglu_f32(og, ou, 10.0f);
    }
}

template <uint NB>
inline void moe_q4_verify_down_1r(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* dw, device const bfloat* ds, device const bfloat* db,
    device bfloat* out, uint base, uint r,
    constant MoeBucketParams& p, uint lane
) {
    float a[NB];
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a[i] = 0.0f; slots[i] = sorted_s[base + i]; }

    uint sub_g = lane >> 2;
    uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint g = (kb >> 6) + sub_g;
        uint2 vdw = *(device const uint2*)(dw + (col >> 1));
        float sc = (float)ds[g], bi = (float)db[g];
        float4 wd0 = unpack_q4_lo4(vdw.x), wd1 = unpack_q4_hi4(vdw.x), wd2 = unpack_q4_lo4(vdw.y), wd3 = unpack_q4_hi4(vdw.y);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = mid + (uint64_t)slots[i] * p.K + col;
            ulong2 xr0 = *(device const ulong2*)(xp), xr1 = *(device const ulong2*)(xp + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            float4 xs = x0 + x1 + x2 + x3;
            float sx = xs.x + xs.y + xs.z + xs.w;
            float dd = dot(wd0, x0) + dot(wd1, x1) + dot(wd2, x2) + dot(wd3, x3);
            a[i] = fma(dd, sc, fma(sx, bi, a[i]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o = simd_sum(a[i]);
        if (lane == 0u) out[(uint64_t)slots[i] * p.N + r] = (bfloat)o;
    }
}

// Bucketed Q4 MoE Gate+Up+LimitedSwiGLU(10.0) for B=2..15 verify & c4!
// Indirect Grid = (N/8 = 256, n_work, 1), TG = (128) (4 sg * 2 rows = 8 rows/TG!)
kernel void moe_q4_verify_gu_swiglu(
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
    constant MoeBucketParams& p     [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(16u, end - base);

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    uint64_t br0 = (uint64_t)e * p.N + r0, br1 = (uint64_t)e * p.N + r1;
    device const uchar* gw0 = gw_all + br0 * kb; device const uchar* gw1 = gw_all + br1 * kb;
    device const bfloat* gs0 = gs_all + br0 * kg; device const bfloat* gs1 = gs_all + br1 * kg;
    device const bfloat* gb0 = gb_all + br0 * kg; device const bfloat* gb1 = gb_all + br1 * kg;
    device const uchar* uw0 = uw_all + br0 * kb; device const uchar* uw1 = uw_all + br1 * kb;
    device const bfloat* us0 = us_all + br0 * kg; device const bfloat* us1 = us_all + br1 * kg;
    device const bfloat* ub0 = ub_all + br0 * kg; device const bfloat* ub1 = ub_all + br1 * kg;

    if (cnt == 1u) {
        uint slot = sorted_s[base];
        device const bfloat* xb = X + (uint64_t)(slot / p.top_k) * p.K;
        float ag0=0, ag1=0, au0=0, au1=0;
        uint sub_g = lane >> 2;
        uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint kb0 = 0u; kb0 < p.K; kb0 += 512u) {
            uint col = kb0 + l_col, g = (kb0 >> 6) + sub_g, bo = col >> 1;
            ulong2 xr0 = *(device const ulong2*)(xb + col), xr1 = *(device const ulong2*)(xb + col + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            float4 xs = x0 + x1 + x2 + x3;
            float sx = xs.x + xs.y + xs.z + xs.w;

            uint2 vgw0 = *(device const uint2*)(gw0 + bo), vgw1 = *(device const uint2*)(gw1 + bo);
            uint2 vuw0 = *(device const uint2*)(uw0 + bo), vuw1 = *(device const uint2*)(uw1 + bo);
            float dg0 = dot(unpack_q4_lo4(vgw0.x), x0) + dot(unpack_q4_hi4(vgw0.x), x1) + dot(unpack_q4_lo4(vgw0.y), x2) + dot(unpack_q4_hi4(vgw0.y), x3);
            float dg1 = dot(unpack_q4_lo4(vgw1.x), x0) + dot(unpack_q4_hi4(vgw1.x), x1) + dot(unpack_q4_lo4(vgw1.y), x2) + dot(unpack_q4_hi4(vgw1.y), x3);
            float du0 = dot(unpack_q4_lo4(vuw0.x), x0) + dot(unpack_q4_hi4(vuw0.x), x1) + dot(unpack_q4_lo4(vuw0.y), x2) + dot(unpack_q4_hi4(vuw0.y), x3);
            float du1 = dot(unpack_q4_lo4(vuw1.x), x0) + dot(unpack_q4_hi4(vuw1.x), x1) + dot(unpack_q4_lo4(vuw1.y), x2) + dot(unpack_q4_hi4(vuw1.y), x3);

            ag0 = fma(dg0, (float)gs0[g], fma(sx, (float)gb0[g], ag0));
            ag1 = fma(dg1, (float)gs1[g], fma(sx, (float)gb1[g], ag1));
            au0 = fma(du0, (float)us0[g], fma(sx, (float)ub0[g], au0));
            au1 = fma(du1, (float)us1[g], fma(sx, (float)ub1[g], au1));
        }
        float og0 = simd_sum(ag0), og1 = simd_sum(ag1), ou0 = simd_sum(au0), ou1 = simd_sum(au1);
        if (lane == 0u) {
            device bfloat* dst = mid + (uint64_t)slot * p.N;
            dst[r0] = (bfloat)limited_swiglu_f32(og0, ou0, 10.0f);
            if (rb + 1u < p.N) dst[r1] = (bfloat)limited_swiglu_f32(og1, ou1, 10.0f);
        }
        return;
    }

    for (uint rr = 0u; rr < 2u; ++rr) {
        uint r = rb + rr;
        if (r >= p.N) break;
        device const uchar* gw = (rr == 0u) ? gw0 : gw1;
        device const bfloat* gs = (rr == 0u) ? gs0 : gs1;
        device const bfloat* gb = (rr == 0u) ? gb0 : gb1;
        device const uchar* uw = (rr == 0u) ? uw0 : uw1;
        device const bfloat* us = (rr == 0u) ? us0 : us1;
        device const bfloat* ub = (rr == 0u) ? ub0 : ub1;
        for (uint b_off = 0u; b_off < cnt; ) {
            uint rem = cnt - b_off;
            if (rem >= 8u)      { moe_q4_verify_gu_1r<8u>(X, sorted_s, gw, gs, gb, uw, us, ub, mid, base + b_off, r, p, lane); b_off += 8u; }
            else if (rem == 7u) { moe_q4_verify_gu_1r<7u>(X, sorted_s, gw, gs, gb, uw, us, ub, mid, base + b_off, r, p, lane); b_off += 7u; }
            else if (rem == 6u) { moe_q4_verify_gu_1r<6u>(X, sorted_s, gw, gs, gb, uw, us, ub, mid, base + b_off, r, p, lane); b_off += 6u; }
            else if (rem == 5u) { moe_q4_verify_gu_1r<5u>(X, sorted_s, gw, gs, gb, uw, us, ub, mid, base + b_off, r, p, lane); b_off += 5u; }
            else if (rem == 4u) { moe_q4_verify_gu_1r<4u>(X, sorted_s, gw, gs, gb, uw, us, ub, mid, base + b_off, r, p, lane); b_off += 4u; }
            else if (rem == 3u) { moe_q4_verify_gu_1r<3u>(X, sorted_s, gw, gs, gb, uw, us, ub, mid, base + b_off, r, p, lane); b_off += 3u; }
            else if (rem == 2u) { moe_q4_verify_gu_1r<2u>(X, sorted_s, gw, gs, gb, uw, us, ub, mid, base + b_off, r, p, lane); b_off += 2u; }
            else                { moe_q4_verify_gu_1r<1u>(X, sorted_s, gw, gs, gb, uw, us, ub, mid, base + b_off, r, p, lane); b_off += 1u; }
        }
    }
}

// Bucketed Q4 MoE Down for B=2..15 verify & c4!
// Indirect Grid = (N/8 = 512, n_work, 1), TG = (128)
kernel void moe_q4_verify_down(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* dw_all      [[buffer(4)]],
    device const bfloat* ds_all     [[buffer(5)]],
    device const bfloat* db_all     [[buffer(6)]],
    device bfloat* out              [[buffer(7)]],
    constant MoeBucketParams& p     [[buffer(8)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(16u, end - base);

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    uint64_t br0 = (uint64_t)e * p.N + r0, br1 = (uint64_t)e * p.N + r1;
    device const uchar* dw0 = dw_all + br0 * kb; device const uchar* dw1 = dw_all + br1 * kb;
    device const bfloat* ds0 = ds_all + br0 * kg; device const bfloat* ds1 = ds_all + br1 * kg;
    device const bfloat* db0 = db_all + br0 * kg; device const bfloat* db1 = db_all + br1 * kg;

    if (cnt == 1u) {
        uint slot = sorted_s[base];
        device const bfloat* mp = mid + (uint64_t)slot * p.K;
        float a0=0, a1=0;
        uint sub_g = lane >> 2;
        uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint kb0 = 0u; kb0 < p.K; kb0 += 512u) {
            uint col = kb0 + l_col, g = (kb0 >> 6) + sub_g, bo = col >> 1;
            ulong2 xr0 = *(device const ulong2*)(mp + col), xr1 = *(device const ulong2*)(mp + col + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            float4 xs = x0 + x1 + x2 + x3;
            float sx = xs.x + xs.y + xs.z + xs.w;

            uint2 vw0 = *(device const uint2*)(dw0 + bo), vw1 = *(device const uint2*)(dw1 + bo);
            float d0 = dot(unpack_q4_lo4(vw0.x), x0) + dot(unpack_q4_hi4(vw0.x), x1) + dot(unpack_q4_lo4(vw0.y), x2) + dot(unpack_q4_hi4(vw0.y), x3);
            float d1 = dot(unpack_q4_lo4(vw1.x), x0) + dot(unpack_q4_hi4(vw1.x), x1) + dot(unpack_q4_lo4(vw1.y), x2) + dot(unpack_q4_hi4(vw1.y), x3);
            a0 = fma(d0, (float)ds0[g], fma(sx, (float)db0[g], a0));
            a1 = fma(d1, (float)ds1[g], fma(sx, (float)db1[g], a1));
        }
        float o0 = simd_sum(a0), o1 = simd_sum(a1);
        if (lane == 0u) {
            device bfloat* dst = out + (uint64_t)slot * p.N;
            dst[r0] = (bfloat)o0;
            if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
        }
        return;
    }

    for (uint rr = 0u; rr < 2u; ++rr) {
        uint r = rb + rr;
        if (r >= p.N) break;
        device const uchar* dw = (rr == 0u) ? dw0 : dw1;
        device const bfloat* ds = (rr == 0u) ? ds0 : ds1;
        device const bfloat* db = (rr == 0u) ? db0 : db1;
        for (uint b_off = 0u; b_off < cnt; ) {
            uint rem = cnt - b_off;
            if (rem >= 8u)      { moe_q4_verify_down_1r<8u>(mid, sorted_s, dw, ds, db, out, base + b_off, r, p, lane); b_off += 8u; }
            else if (rem == 7u) { moe_q4_verify_down_1r<7u>(mid, sorted_s, dw, ds, db, out, base + b_off, r, p, lane); b_off += 7u; }
            else if (rem == 6u) { moe_q4_verify_down_1r<6u>(mid, sorted_s, dw, ds, db, out, base + b_off, r, p, lane); b_off += 6u; }
            else if (rem == 5u) { moe_q4_verify_down_1r<5u>(mid, sorted_s, dw, ds, db, out, base + b_off, r, p, lane); b_off += 5u; }
            else if (rem == 4u) { moe_q4_verify_down_1r<4u>(mid, sorted_s, dw, ds, db, out, base + b_off, r, p, lane); b_off += 4u; }
            else if (rem == 3u) { moe_q4_verify_down_1r<3u>(mid, sorted_s, dw, ds, db, out, base + b_off, r, p, lane); b_off += 3u; }
            else if (rem == 2u) { moe_q4_verify_down_1r<2u>(mid, sorted_s, dw, ds, db, out, base + b_off, r, p, lane); b_off += 2u; }
            else                { moe_q4_verify_down_1r<1u>(mid, sorted_s, dw, ds, db, out, base + b_off, r, p, lane); b_off += 1u; }
        }
    }
}

// --- 4. Zero-smA Sorted-Contiguous BM=128 NAX Bucketed Q4 MoE for Prefill (B >= 64)! ---
// Step A: Gather X[sorted_s[pos] / top_k] -> X_sorted[pos] ONCE (reuses s_moe_out_, ~0.14 ms/L!)
// Grid = (4096/1024 = 4, total_slots), TG = (256) (each thread copies 4 bf16 = 8B -> 16B/thread with 128T)
struct MoeGatherParams {
    uint32_t total_slots;
    uint32_t top_k;
    uint32_t H;
};

kernel void moe_gather_sorted_x(
    device const bfloat* X         [[buffer(0)]], // [B, H]
    device const uint32_t* sorted_s[[buffer(1)]], // [B * 8]
    device bfloat* X_sorted        [[buffer(2)]], // [B * 8, H]
    constant MoeGatherParams& p    [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint pos = tgid.y;
    if (pos >= p.total_slots) return;
    uint tok = sorted_s[pos] / p.top_k;
    uint col = tgid.x * 1024u + tid * 8u;
    if (col < p.H) {
        *(device ulong2*)(X_sorted + (uint64_t)pos * p.H + col) =
            *(device const ulong2*)(X + (uint64_t)tok * p.H + col);
    }
}

template <uint NB>
inline void moe_q4_sorted_gu_1r(
    device const bfloat* X_tile,
    device const uchar* gw, device const bfloat* gs, device const bfloat* gb,
    device const uchar* uw, device const bfloat* us, device const bfloat* ub,
    device bfloat* mid_sorted, uint base, uint r,
    constant MoeBucketParams& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }

    uint sub_g = lane >> 2;
    uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint g = (kb >> 6) + sub_g;
        uint bo = col >> 1;
        uint2 vgw = *(device const uint2*)(gw + bo);
        uint2 vuw = *(device const uint2*)(uw + bo);
        float sgv = (float)gs[g], bgv = (float)gb[g];
        float suv = (float)us[g], buv = (float)ub[g];
        float4 wg0 = unpack_q4_lo4(vgw.x), wg1 = unpack_q4_hi4(vgw.x), wg2 = unpack_q4_lo4(vgw.y), wg3 = unpack_q4_hi4(vgw.y);
        float4 wu0 = unpack_q4_lo4(vuw.x), wu1 = unpack_q4_hi4(vuw.x), wu2 = unpack_q4_lo4(vuw.y), wu3 = unpack_q4_hi4(vuw.y);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = X_tile + (uint64_t)i * p.K + col;
            ulong2 xr0 = *(device const ulong2*)(xp), xr1 = *(device const ulong2*)(xp + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            float4 xs = x0 + x1 + x2 + x3;
            float sx = xs.x + xs.y + xs.z + xs.w;
            float dg = dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3);
            float du = dot(wu0, x0) + dot(wu1, x1) + dot(wu2, x2) + dot(wu3, x3);
            ag[i] = fma(dg, sgv, fma(sx, bgv, ag[i]));
            au[i] = fma(du, suv, fma(sx, buv, au[i]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = simd_sum(ag[i]);
        float ou = simd_sum(au[i]);
        if (lane == 0u) mid_sorted[(uint64_t)(base + i) * p.N + r] = (bfloat)limited_swiglu_f32(og, ou, 10.0f);
    }
}

template <uint NB>
inline void moe_q4_sorted_down_1r(
    device const bfloat* mid_tile, device const uint32_t* sorted_s,
    device const uchar* dw, device const bfloat* ds, device const bfloat* db,
    device bfloat* out, uint base, uint r,
    constant MoeBucketParams& p, uint lane
) {
    float a[NB];
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a[i] = 0.0f; slots[i] = sorted_s[base + i]; }

    uint sub_g = lane >> 2;
    uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint g = (kb >> 6) + sub_g;
        uint2 vdw = *(device const uint2*)(dw + (col >> 1));
        float sc = (float)ds[g], bi = (float)db[g];
        float4 wd0 = unpack_q4_lo4(vdw.x), wd1 = unpack_q4_hi4(vdw.x), wd2 = unpack_q4_lo4(vdw.y), wd3 = unpack_q4_hi4(vdw.y);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = mid_tile + (uint64_t)i * p.K + col;
            ulong2 xr0 = *(device const ulong2*)(xp), xr1 = *(device const ulong2*)(xp + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            float4 xs = x0 + x1 + x2 + x3;
            float sx = xs.x + xs.y + xs.z + xs.w;
            float dd = dot(wd0, x0) + dot(wd1, x1) + dot(wd2, x2) + dot(wd3, x3);
            a[i] = fma(dd, sc, fma(sx, bi, a[i]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o = simd_sum(a[i]);
        if (lane == 0u) out[(uint64_t)slots[i] * p.N + r] = (bfloat)o;
    }
}

// 128x32x64 Zero-smA Fused Gate+Up with execution_simdgroups<8> (256 threads):
// ONLY 8 KB TG mem (smWg[32][64] + smWu[32][64]), ZERO smA, 16 Q4 elements/thread dequant, <= 32 accum regs!
// Indirect Grid = (N/32 = 64, n_work, 1), TG = (256)
kernel void moe_q4_bucket_gu_swiglu_nax(
    device bfloat* X_sorted         [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* gw_all      [[buffer(4)]],
    device const bfloat* gs_all     [[buffer(5)]],
    device const bfloat* gb_all     [[buffer(6)]],
    device const uchar* uw_all      [[buffer(7)]],
    device const bfloat* us_all     [[buffer(8)]],
    device const bfloat* ub_all     [[buffer(9)]],
    device bfloat* mid_sorted       [[buffer(10)]],
    constant MoeBucketParams& p     [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(128u, end - base);
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    if (n0 >= p.N) return;

    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    uint64_t ew_base = (uint64_t)e * p.N * kb;
    uint64_t es_base = (uint64_t)e * p.N * kg;
    device bfloat* X_tile = X_sorted + (uint64_t)base * p.K;

    if (cnt <= 3u) {
        uint row_start = n0 + sg * 4u;
        uint row_end = min(row_start + 4u, p.N);
        for (uint r = row_start; r < row_end; ++r) {
            device const uchar* gw = gw_all + ew_base + (uint64_t)r * kb;
            device const bfloat* gs = gs_all + es_base + (uint64_t)r * kg;
            device const bfloat* gb = gb_all + es_base + (uint64_t)r * kg;
            device const uchar* uw = uw_all + ew_base + (uint64_t)r * kb;
            device const bfloat* us = us_all + es_base + (uint64_t)r * kg;
            device const bfloat* ub = ub_all + es_base + (uint64_t)r * kg;
            if (cnt == 1u)      moe_q4_sorted_gu_1r<1u>(X_tile, gw, gs, gb, uw, us, ub, mid_sorted, base, r, p, lane);
            else if (cnt == 2u) moe_q4_sorted_gu_1r<2u>(X_tile, gw, gs, gb, uw, us, ub, mid_sorted, base, r, p, lane);
            else                moe_q4_sorted_gu_1r<3u>(X_tile, gw, gs, gb, uw, us, ub, mid_sorted, base, r, p, lane);
        }
        return;
    }

    threadgroup bfloat smWg[32][64]; // 4 KB
    threadgroup bfloat smWu[32][64]; // 4 KB (Total = 8 KB -> max occupancy!)
    // 256 threads: tid 0..127 dequant smWg[0..31][0..63], tid 128..255 dequant smWu[0..31][0..63] (ONLY 8 bytes/thread!)
    bool is_up = (tid >= 128u);
    uint t_loc = tid & 127u;
    uint r_idx = t_loc >> 2;         // 0..31
    uint c_off = (t_loc & 3u) << 4;  // 0, 16, 32, 48
    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    uint64_t row_w_off = ew_base + (uint64_t)row_g * kb;
    uint64_t row_s_off = es_base + (uint64_t)row_g * kg;
    device const uchar* w_ptr  = (is_up ? uw_all : gw_all) + row_w_off;
    device const bfloat* s_ptr = (is_up ? us_all : gs_all) + row_s_off;
    device const bfloat* b_ptr = (is_up ? ub_all : gb_all) + row_s_off;
    threadgroup bfloat* sm_dst = is_up ? &smWu[r_idx][c_off] : &smWg[r_idx][c_off];

    auto tA_tile = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X_tile, dextents<int32_t, 2>((int32_t)p.K, (int32_t)cnt));
    auto tWg = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smWg[0][0], extents<int32_t, 64, 32>());
    auto tWu = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smWu[0][0], extents<int32_t, 64, 32>());

    if (cnt <= 32u) {
        constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto cG = op.get_destination_cooperative_tensor<decltype(tA_tile.slice(0, 0)), decltype(tWg), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA_tile.slice(0, 0)), decltype(tWu), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = k >> 6;
            if (valid_w) dequant_q4_16_to_bf16(w_ptr, k + c_off, (float)s_ptr[g], (float)b_ptr[g], sm_dst);
            else { *(threadgroup ulong2*)sm_dst = ulong2(0ull); *(threadgroup ulong2*)(sm_dst + 8u) = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_tile.slice((int32_t)k, 0);
            op.run(mA, tWg, cG);
            op.run(mA, tWu, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) mid_sorted[(uint64_t)(base + rr) * p.N + col] = (bfloat)limited_swiglu_f32(cG[i], cU[i], 10.0f);
        }
    } else if (cnt <= 64u) {
        constexpr auto desc = matmul2d_descriptor(64, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto cG = op.get_destination_cooperative_tensor<decltype(tA_tile.slice(0, 0)), decltype(tWg), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA_tile.slice(0, 0)), decltype(tWu), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = k >> 6;
            if (valid_w) dequant_q4_16_to_bf16(w_ptr, k + c_off, (float)s_ptr[g], (float)b_ptr[g], sm_dst);
            else { *(threadgroup ulong2*)sm_dst = ulong2(0ull); *(threadgroup ulong2*)(sm_dst + 8u) = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_tile.slice((int32_t)k, 0);
            op.run(mA, tWg, cG);
            op.run(mA, tWu, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) mid_sorted[(uint64_t)(base + rr) * p.N + col] = (bfloat)limited_swiglu_f32(cG[i], cU[i], 10.0f);
        }
    } else {
        constexpr auto desc = matmul2d_descriptor(128, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto cG = op.get_destination_cooperative_tensor<decltype(tA_tile.slice(0, 0)), decltype(tWg), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA_tile.slice(0, 0)), decltype(tWu), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = k >> 6;
            if (valid_w) dequant_q4_16_to_bf16(w_ptr, k + c_off, (float)s_ptr[g], (float)b_ptr[g], sm_dst);
            else { *(threadgroup ulong2*)sm_dst = ulong2(0ull); *(threadgroup ulong2*)(sm_dst + 8u) = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_tile.slice((int32_t)k, 0);
            op.run(mA, tWg, cG);
            op.run(mA, tWu, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) mid_sorted[(uint64_t)(base + rr) * p.N + col] = (bfloat)limited_swiglu_f32(cG[i], cU[i], 10.0f);
        }
    }
}

// 128x64x64 Zero-smA Q4 MoE Down with execution_simdgroups<8> (256 threads):
// ONLY 8 KB TG mem (smW[64][64]), ZERO smA, 16 Q4 elements/thread dequant, <= 32 accum regs!
// Indirect Grid = (N/64 = 64, n_work, 1), TG = (256)
kernel void moe_q4_bucket_down_nax(
    device bfloat* mid_sorted       [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* dw_all      [[buffer(4)]],
    device const bfloat* ds_all     [[buffer(5)]],
    device const bfloat* db_all     [[buffer(6)]],
    device bfloat* out              [[buffer(7)]],
    constant MoeBucketParams& p     [[buffer(8)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(128u, end - base);
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup uint sm_slot[128];
    if (tid < cnt) sm_slot[tid] = sorted_s[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t kb = p.K >> 1, kg = p.K >> 6;
    uint64_t ew_base = (uint64_t)e * p.N * kb;
    uint64_t es_base = (uint64_t)e * p.N * kg;
    device bfloat* mid_tile = mid_sorted + (uint64_t)base * p.K;

    if (cnt <= 3u) {
        uint row_start = n0 + sg * 8u;
        uint row_end = min(row_start + 8u, p.N);
        for (uint r = row_start; r < row_end; ++r) {
            device const uchar* dw = dw_all + ew_base + (uint64_t)r * kb;
            device const bfloat* ds = ds_all + es_base + (uint64_t)r * kg;
            device const bfloat* db = db_all + es_base + (uint64_t)r * kg;
            if (cnt == 1u)      moe_q4_sorted_down_1r<1u>(mid_tile, sorted_s, dw, ds, db, out, base, r, p, lane);
            else if (cnt == 2u) moe_q4_sorted_down_1r<2u>(mid_tile, sorted_s, dw, ds, db, out, base, r, p, lane);
            else                moe_q4_sorted_down_1r<3u>(mid_tile, sorted_s, dw, ds, db, out, base, r, p, lane);
        }
        return;
    }

    threadgroup bfloat smW[64][64]; // ONLY 8 KB -> max occupancy!
    uint r_idx = tid >> 2;          // 0..63
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    uint64_t row_w = ew_base + (uint64_t)row_g * kb;
    uint64_t row_s = es_base + (uint64_t)row_g * kg;

    auto tA_tile = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(mid_tile, dextents<int32_t, 2>((int32_t)p.K, (int32_t)cnt));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    if (cnt <= 32u) {
        constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto cT = op.get_destination_cooperative_tensor<decltype(tA_tile.slice(0, 0)), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = k >> 6;
            if (valid_w) dequant_q4_16_to_bf16(dw_all + row_w, k + c_off, (float)ds_all[row_s + g], (float)db_all[row_s + g], &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_tile.slice((int32_t)k, 0);
            op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
        }
    } else if (cnt <= 64u) {
        constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto cT = op.get_destination_cooperative_tensor<decltype(tA_tile.slice(0, 0)), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = k >> 6;
            if (valid_w) dequant_q4_16_to_bf16(dw_all + row_w, k + c_off, (float)ds_all[row_s + g], (float)db_all[row_s + g], &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_tile.slice((int32_t)k, 0);
            op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
        }
    } else {
        constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto cT = op.get_destination_cooperative_tensor<decltype(tA_tile.slice(0, 0)), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 64u) {
            uint g = k >> 6;
            if (valid_w) dequant_q4_16_to_bf16(dw_all + row_w, k + c_off, (float)ds_all[row_s + g], (float)db_all[row_s + g], &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA_tile.slice((int32_t)k, 0);
            op.run(mA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
        }
    }
}

// --- 5. NAX Sparse Pool Indexer Scoring (32 heads x 64 pools x 128 dim in ONE matmul2d!) ---
// Grid = (ceil(n_pools / 64), B), TG = (128)
struct IdxPoolScoreNaxParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t n_pools;
    float inv_sqrt_hd; // (32 * 128)^-0.5
};

kernel void mla_indexer_score_nax(
    device bfloat* q_idx        [[buffer(0)]], // [B, 32, 128]
    device bfloat* pool_keys    [[buffer(1)]], // [n_pools, 128]
    device const bfloat* w_p    [[buffer(2)]], // [B, 32]
    device float* scores        [[buffer(3)]], // [B, n_pools]
    constant IdxPoolScoreNaxParams& p [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    uint p0 = tgid.x * 64u;
    if (p0 >= p.n_pools) return;
    uint pos = p.start_pos + b;
    uint avail_pools = (pos + 1u) >> 2;

    if (p0 >= avail_pools) {
        if (tid < 64u && (p0 + tid) < p.n_pools) {
            scores[(uint64_t)b * p.n_pools + p0 + tid] = -INFINITY;
        }
        return;
    }

    threadgroup float sm_w[32];
    threadgroup float sm_mat[32][64];
    if (tid < 32u) sm_w[tid] = (float)w_p[(uint64_t)b * 32u + tid] * p.inv_sqrt_hd;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(32, 64, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    device bfloat* qb = q_idx + (uint64_t)b * 32u * 128u;
    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(qb, dextents<int32_t, 2>(128, 32));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(pool_keys, dextents<int32_t, 2>(128, (int32_t)p.n_pools));
    auto mK = tK.slice(0, (int32_t)p0);
    auto cT = op.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(tQ, mK, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
        auto idx = cT.get_multidimensional_index(i);
        uint k_loc = (uint)idx[0], h = (uint)idx[1];
        sm_mat[h][k_loc] = max(cT[i], 0.0f) * sm_w[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u && (p0 + tid) < p.n_pools) {
        uint pid = p0 + tid;
        if (pid >= avail_pools) {
            scores[(uint64_t)b * p.n_pools + pid] = -INFINITY;
        } else {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < 32u; ++h) acc += sm_mat[h][tid];
            scores[(uint64_t)b * p.n_pools + pid] = acc;
        }
    }
}

// --- 6A. DENSE CAUSAL NAX FlashAttention for Absorbed NoPE MLA Prefill (16 queries x 64 keys x 512!) ---
// Grid = (64 heads, ceil(B / 16) query blocks), TG = (128 = 4 simdgroups)
struct MlaSdpaNaxParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len; // 0 = dense causal [0..pos], 2051 = sparse idx_sel[b]
    float scale;         // 1 / sqrt(256)
};

kernel void mla_sdpa_prefill_dense_nax(
    device const bfloat* q_abs   [[buffer(0)]], // [B, 64, 512]
    device bfloat* kv_cache      [[buffer(1)]], // [max_ctx, 512]
    device bfloat* o_abs         [[buffer(2)]], // [B, 64, 512]
    constant MlaSdpaNaxParams& p [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h  = tgid.x;
    uint q0 = tgid.y * 16u;
    if (h >= 64u || q0 >= p.B) return;
    uint nq = min(16u, p.B - q0);
    uint max_pos = p.start_pos + q0 + nq - 1u;
    uint S_lim = p.start_pos + p.B;

    // Load 16 queries of head h into smQ[16][512] (16 KB) ONCE!
    threadgroup bfloat smQ[16][512];
    threadgroup float  smS[16][64];
    threadgroup bfloat smP[16][64];
    threadgroup float  row_m[16];
    threadgroup float  row_l[16];
    threadgroup float  row_alpha[16];

    for (uint r = 0u; r < 16u; ++r) {
        uint col = tid * 4u;
        if (r < nq) {
            *(threadgroup bfloat4*)&smQ[r][col] = *(device const bfloat4*)(q_abs + ((uint64_t)(q0 + r) * 64u + h) * 512u + col);
        } else {
            *(threadgroup bfloat4*)&smQ[r][col] = bfloat4(0.0bf);
        }
    }
    if (tid < 16u) { row_m[tid] = -INFINITY; row_l[tid] = 0.0f; row_alpha[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(16, 64, 512, false, true, false);
    constexpr auto desc_pv = matmul2d_descriptor(16, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 512, 16>, tensor_inline>(&smQ[0][0], extents<int32_t, 512, 16>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 16>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 16>());
    auto tKV_full = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(kv_cache, dextents<int32_t, 2>(512, (int32_t)S_lim));

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_full.slice(0, 0)), float>();
    auto cO1 = cO0; auto cO2 = cO0; auto cO3 = cO0;
    auto cO4 = cO0; auto cO5 = cO0; auto cO6 = cO0; auto cO7 = cO0;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
        cO0[i]=0; cO1[i]=0; cO2[i]=0; cO3[i]=0; cO4[i]=0; cO5[i]=0; cO6[i]=0; cO7[i]=0;
    }

    for (uint t0 = 0u; t0 <= max_pos; t0 += 64u) {
        auto mK = tKV_full.slice(0, (int32_t)t0);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        op_qk.run(tQ, mK, cS);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint kc = (uint)idx[0], qr = (uint)idx[1];
            uint q_pos = p.start_pos + q0 + qr;
            smS[qr][kc] = (qr < nq && (t0 + kc) <= q_pos) ? (cS[i] * p.scale) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = 0u; rr < 4u; ++rr) {
            uint qr = sg * 4u + rr;
            float s0 = smS[qr][lane * 2u];
            float s1 = smS[qr][lane * 2u + 1u];
            float bmax = simd_max(max(s0, s1));
            float old_m = row_m[qr];
            float new_m = max(old_m, bmax);
            float alpha = (old_m == -INFINITY || bmax == -INFINITY) ? 1.0f : metal::fast::exp(old_m - new_m);
            float p0 = (s0 == -INFINITY) ? 0.0f : metal::fast::exp(s0 - new_m);
            float p1 = (s1 == -INFINITY) ? 0.0f : metal::fast::exp(s1 - new_m);
            float bsum = simd_sum(p0 + p1);
            if (lane == 0u) {
                row_alpha[qr] = (old_m == -INFINITY) ? 0.0f : alpha;
                row_l[qr] = row_l[qr] * row_alpha[qr] + bsum;
                row_m[qr] = new_m;
            }
            smP[qr][lane * 2u]      = (bfloat)p0;
            smP[qr][lane * 2u + 1u] = (bfloat)p1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
            uint qr = (uint)cO0.get_multidimensional_index(i)[1];
            float al = row_alpha[qr];
            cO0[i] *= al; cO1[i] *= al; cO2[i] *= al; cO3[i] *= al;
            cO4[i] *= al; cO5[i] *= al; cO6[i] *= al; cO7[i] *= al;
        }
        { auto v0 = tKV_full.slice(0,   (int32_t)t0); op_pv.run(tP, v0, cO0); }
        { auto v1 = tKV_full.slice(64,  (int32_t)t0); op_pv.run(tP, v1, cO1); }
        { auto v2 = tKV_full.slice(128, (int32_t)t0); op_pv.run(tP, v2, cO2); }
        { auto v3 = tKV_full.slice(192, (int32_t)t0); op_pv.run(tP, v3, cO3); }
        { auto v4 = tKV_full.slice(256, (int32_t)t0); op_pv.run(tP, v4, cO4); }
        { auto v5 = tKV_full.slice(320, (int32_t)t0); op_pv.run(tP, v5, cO5); }
        { auto v6 = tKV_full.slice(384, (int32_t)t0); op_pv.run(tP, v6, cO6); }
        { auto v7 = tKV_full.slice(448, (int32_t)t0); op_pv.run(tP, v7, cO7); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
        auto idx = cO0.get_multidimensional_index(i);
        uint dc = (uint)idx[0], qr = (uint)idx[1];
        if (qr < nq) {
            float inv_l = 1.0f / max(row_l[qr], 1e-20f);
            device bfloat* dst = o_abs + ((uint64_t)(q0 + qr) * 64u + h) * 512u + dc;
            dst[0u]   = (bfloat)(cO0[i] * inv_l); dst[64u]  = (bfloat)(cO1[i] * inv_l);
            dst[128u] = (bfloat)(cO2[i] * inv_l); dst[192u] = (bfloat)(cO3[i] * inv_l);
            dst[256u] = (bfloat)(cO4[i] * inv_l); dst[320u] = (bfloat)(cO5[i] * inv_l);
            dst[384u] = (bfloat)(cO6[i] * inv_l); dst[448u] = (bfloat)(cO7[i] * inv_l);
        }
    }
}

// --- 6B. SPARSE NAX FlashAttention (32 heads x 16 keys x 512, 8 simdgroups = 256T -> ZERO spill, 2x fewer gathers!) ---
// Grid = (2 head_halves [32 heads each], B query tokens), TG = (256 = 8 simdgroups)
kernel void mla_sdpa_prefill_sparse_nax(
    device bfloat* q_abs         [[buffer(0)]], // [B, 64, 512]
    device const bfloat* kv_cache[[buffer(1)]], // [max_ctx, 512]
    device const int32_t* idx_s  [[buffer(2)]], // [B, 2051]
    device bfloat* o_abs         [[buffer(3)]], // [B, 64, 512]
    constant MlaSdpaNaxParams& p [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h0 = tgid.x * 32u; // 0 or 32 (ONLY 2 TGs per query token!)
    uint b  = tgid.y;
    if (b >= p.B) return;

    uint pos = p.start_pos + b;
    uint S_max = p.sparse_len;
    device bfloat* qb = q_abs + ((uint64_t)b * 64u + h0) * 512u;
    device bfloat* ob = o_abs + ((uint64_t)b * 64u + h0) * 512u;
    auto tQ = tensor<device bfloat, extents<int32_t, 512, 32>, tensor_inline>(qb, extents<int32_t, 512, 32>());

    threadgroup bfloat smK[16][512]; // 16 KB
    threadgroup float  smS[32][16];  // 2 KB
    threadgroup bfloat smP[32][16];  // 1 KB
    threadgroup float  row_m[32];
    threadgroup float  row_l[32];
    threadgroup float  row_alpha[32];
    threadgroup int32_t sm_idx[16];

    if (tid < 32u) { row_m[tid] = -INFINITY; row_l[tid] = 0.0f; row_alpha[tid] = 1.0f; }

    constexpr auto desc_qk = matmul2d_descriptor(32, 16, 512, false, true, false);
    constexpr auto desc_pv = matmul2d_descriptor(32, 64, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto tK = tensor<threadgroup bfloat, extents<int32_t, 512, 16>, tensor_inline>(&smK[0][0], extents<int32_t, 512, 16>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 16, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 16, 32>());
    auto tV_full = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(&smK[0][0], dextents<int32_t, 2>(512, 16));

    // With 8 simdgroups (256 threads), each slice is ONLY 8 floats/thread -> 64 floats total = ZERO SPILL!
    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV_full.slice(0, 0)), float>();
    auto cO1 = cO0; auto cO2 = cO0; auto cO3 = cO0;
    auto cO4 = cO0; auto cO5 = cO0; auto cO6 = cO0; auto cO7 = cO0;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
        cO0[i]=0; cO1[i]=0; cO2[i]=0; cO3[i]=0; cO4[i]=0; cO5[i]=0; cO6[i]=0; cO7[i]=0;
    }
    device const int32_t* sel_b = idx_s + (uint64_t)b * S_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = 0u; t0 < S_max; t0 += 16u) {
        if (tid < 16u) {
            uint j = t0 + tid;
            int32_t ti = (j < S_max) ? sel_b[j] : -1;
            sm_idx[tid] = (ti >= 0 && (uint)ti <= pos) ? ti : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool any_valid = false;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 16u; ++r) if (sm_idx[r] >= 0) any_valid = true;
        if (!any_valid) continue;

        // 256 threads gather 16 * 512 BF16 = 8192 BF16 -> 32 BF16/thread (2 rows * 16 threads? tid>>7 selects row pair!)
        uint r_half = tid >> 7;        // 0 or 1
        uint col = (tid & 127u) * 4u;  // 0..508
        for (uint rr = r_half; rr < 16u; rr += 2u) {
            int32_t ti = sm_idx[rr];
            if (ti >= 0) {
                *(threadgroup bfloat4*)&smK[rr][col] = *(device const bfloat4*)(kv_cache + (uint64_t)ti * 512u + col);
            } else {
                *(threadgroup bfloat4*)&smK[rr][col] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        op_qk.run(tQ, tK, cS);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint kc = (uint)idx[0], hr = (uint)idx[1];
            smS[hr][kc] = (sm_idx[kc] >= 0) ? (cS[i] * p.scale) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 8 simdgroups each handle 4 rows (8 * 4 = 32 rows!)
        for (uint rr = 0u; rr < 4u; ++rr) {
            uint hr = sg * 4u + rr;
            float sv = (lane < 16u) ? smS[hr][lane] : -INFINITY;
            float bmax = simd_max(sv);
            float old_m = row_m[hr];
            float new_m = max(old_m, bmax);
            float alpha = (old_m == -INFINITY) ? 0.0f : metal::fast::exp(old_m - new_m);
            float pv = (lane < 16u && sv != -INFINITY) ? metal::fast::exp(sv - new_m) : 0.0f;
            float bsum = simd_sum(pv);
            if (lane == 0u) {
                row_alpha[hr] = alpha;
                row_l[hr] = row_l[hr] * alpha + bsum;
                row_m[hr] = new_m;
            }
            if (lane < 16u) smP[hr][lane] = (bfloat)pv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
            uint hr = (uint)cO0.get_multidimensional_index(i)[1];
            float al = row_alpha[hr];
            cO0[i] *= al; cO1[i] *= al; cO2[i] *= al; cO3[i] *= al;
            cO4[i] *= al; cO5[i] *= al; cO6[i] *= al; cO7[i] *= al;
        }
        { auto v0 = tV_full.slice(0,   0); op_pv.run(tP, v0, cO0); }
        { auto v1 = tV_full.slice(64,  0); op_pv.run(tP, v1, cO1); }
        { auto v2 = tV_full.slice(128, 0); op_pv.run(tP, v2, cO2); }
        { auto v3 = tV_full.slice(192, 0); op_pv.run(tP, v3, cO3); }
        { auto v4 = tV_full.slice(256, 0); op_pv.run(tP, v4, cO4); }
        { auto v5 = tV_full.slice(320, 0); op_pv.run(tP, v5, cO5); }
        { auto v6 = tV_full.slice(384, 0); op_pv.run(tP, v6, cO6); }
        { auto v7 = tV_full.slice(448, 0); op_pv.run(tP, v7, cO7); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) {
        auto idx = cO0.get_multidimensional_index(i);
        uint dc = (uint)idx[0], hr = (uint)idx[1];
        float inv_l = 1.0f / max(row_l[hr], 1e-20f);
        device bfloat* dst = ob + (uint64_t)hr * 512u + dc;
        dst[0u]   = (bfloat)(cO0[i] * inv_l); dst[64u]  = (bfloat)(cO1[i] * inv_l);
        dst[128u] = (bfloat)(cO2[i] * inv_l); dst[192u] = (bfloat)(cO3[i] * inv_l);
        dst[256u] = (bfloat)(cO4[i] * inv_l); dst[320u] = (bfloat)(cO5[i] * inv_l);
        dst[384u] = (bfloat)(cO6[i] * inv_l); dst[448u] = (bfloat)(cO7[i] * inv_l);
    }
}

// --- 7. Batched 64-Head NAX Affine GEMM for MLA embed_q (256->512) & unembed_out (512->256) ---
// Grid = (N/64, ceil(B/64), 64 heads), TG = (128)
struct MlaHeadNaxParams {
    uint32_t B;
    uint32_t N;    // 512 (embed_q) or 256 (unembed_out)
    uint32_t K;    // 256 (embed_q) or 512 (unembed_out)
    uint32_t bits; // 8 or 5
};

kernel void mla_head_affine_nax(
    device const bfloat* A       [[buffer(0)]], // [B, 64, K]
    device const uchar* W        [[buffer(1)]], // [64, N, K*bits/8]
    device const bfloat* S       [[buffer(2)]], // [64, N, K/64]
    device const bfloat* Bi      [[buffer(3)]], // [64, N, K/64]
    device bfloat* C             [[buffer(4)]], // [B, 64, N]
    constant MlaHeadNaxParams& p [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 64u;
    uint h  = tgid.z;
    if (m0 >= p.B || n0 >= p.N || h >= 64u) return;
    uint m_cnt = min(64u, p.B - m0);

    threadgroup bfloat smA[64][64];
    threadgroup bfloat smW[64][64];

    uint r_idx = tid >> 2;          // 0..31
    uint c_off = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint row_g0 = n0 + r_idx, row_g1 = n0 + r_idx + 32u;
    uint n_grp = p.K >> 6;
    uint row_bytes = (p.K * p.bits) >> 3;
    device const uchar* w_row0 = W + ((uint64_t)h * p.N + row_g0) * row_bytes;
    device const uchar* w_row1 = W + ((uint64_t)h * p.N + row_g1) * row_bytes;
    device const bfloat* s_row0 = S + ((uint64_t)h * p.N + row_g0) * n_grp, *b_row0 = Bi + ((uint64_t)h * p.N + row_g0) * n_grp;
    device const bfloat* s_row1 = S + ((uint64_t)h * p.N + row_g1) * n_grp, *b_row1 = Bi + ((uint64_t)h * p.N + row_g1) * n_grp;

    constexpr auto desc64 = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc64, execution_simdgroups<4>> op64;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 64>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());
    auto cT = op64.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (uint k = 0u; k < p.K; k += 64u) {
        if (r_idx < m_cnt) {
            uint64_t ao = ((uint64_t)(m0 + r_idx) * 64u + h) * p.K + k + c_off;
            *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(A + ao);
            *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
        } else {
            *(threadgroup ulong2*)&smA[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
        }
        if (r_idx + 32u < m_cnt) {
            uint64_t ao = ((uint64_t)(m0 + r_idx + 32u) * 64u + h) * p.K + k + c_off;
            *(threadgroup ulong2*)&smA[r_idx + 32u][c_off]      = *(device const ulong2*)(A + ao);
            *(threadgroup ulong2*)&smA[r_idx + 32u][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
        } else {
            *(threadgroup ulong2*)&smA[r_idx + 32u][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smA[r_idx + 32u][c_off + 8u] = ulong2(0ull);
        }
        uint g = k >> 6;
        dequant_affine_16_to_bf16(w_row0, k + c_off, p.bits, (float)s_row0[g], (float)b_row0[g], &smW[r_idx][c_off]);
        dequant_affine_16_to_bf16(w_row1, k + c_off, p.bits, (float)s_row1[g], (float)b_row1[g], &smW[r_idx + 32u][c_off]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op64.run(tA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
        auto idx = cT.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
        if (rr < m_cnt) C[((uint64_t)(m0 + rr) * 64u + h) * p.N + col] = (bfloat)cT[i];
    }
}
