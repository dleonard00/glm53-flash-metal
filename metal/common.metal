#pragma once
#include <metal_stdlib>
using namespace metal;

// ============================================================================
// common.metal — GLM-5.3-Flash Bare-Metal Metal 4.1 Helpers
// Exact MLX affine group_size=64 unpackers (4/5/6/8-bit), LimitedSwiGLU(10.0),
// UltraFusion tile striping, and block reductions.
// ============================================================================

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::fast::exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + metal::fast::exp(-x));
}

// Exact GLM-5.3-Flash LimitedSwiGLU(limit=10.0):
//   gate = min(gate, limit); up = clamp(up, -limit, limit); silu(gate) * up
inline float limited_swiglu_f32(float gate, float up, float limit) {
    float g = min(gate, limit);
    float u = clamp(up, -limit, limit);
    return silu_f32(g) * u;
}

// UltraFusion dual-die L2/SLC tile striping (spreads consecutive rows across both dies!)
inline uint stripe_tile_id(uint tid, uint num_tiles) {
    constexpr uint S = 64u;
    uint chunk = tid / S;
    uint in_c = tid % S;
    uint n_chunks = (num_tiles + S - 1u) / S;
    uint half_c = (n_chunks + 1u) >> 1;
    uint mapped_c = (chunk & 1u) ? (half_c + (chunk >> 1)) : (chunk >> 1);
    uint out = mapped_c * S + in_c;
    return (out < num_tiles) ? out : tid;
}

template <uint TG_SIZE>
inline float block_sum(float val, threadgroup float* shared, uint lane, uint sg) {
    val = simd_sum(val);
    if (lane == 0u) shared[sg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint NSG = TG_SIZE / 32u;
    float total = (lane < NSG) ? shared[lane] : 0.0f;
    total = simd_sum(total);
    return total;
}

// ---- Exact MLX affine (group_size=64) 4-element & 8-element dot helpers ----
// For any bits in {4, 5, 6, 8}: val = (float)q * scale + bias
// Notice: dot(q * scale + bias, x) = scale * dot(q, x) + bias * sum(x) !
// Computing (dot(q, x), sum(x)) avoids per-element FMA with bias & scale!!

inline float4 unpack_q4_lo4(uint32_t w) {
    return float4(float(w & 15u), float((w >> 4) & 15u), float((w >> 8) & 15u), float((w >> 12) & 15u));
}
inline float4 unpack_q4_hi4(uint32_t w) {
    return float4(float((w >> 16) & 15u), float((w >> 20) & 15u), float((w >> 24) & 15u), float((w >> 28) & 15u));
}

inline float4 unpack_q8_4(uint32_t w) {
    return float4(float(w & 255u), float((w >> 8) & 255u), float((w >> 16) & 255u), float((w >> 24) & 255u));
}

// Extract 4 x 5-bit values starting at bit offset (elem_idx * 5) from byte pointer `row_bytes`
// (elem_idx is a multiple of 4: 0, 4, 8, ... -> bit_off = elem_idx * 5)
inline float4 unpack_q5_4(device const uchar* row_bytes, uint elem_idx) {
    uint bit_off = elem_idx * 5u;
    uint byte_off = bit_off >> 3;
    uint sh = bit_off & 7u;
    // Load 4 bytes safely via unaligned byte assembly (20 bits + up to 7 shift = max 27 bits <= 32!)
    uint32_t raw = uint32_t(row_bytes[byte_off])
                 | (uint32_t(row_bytes[byte_off + 1u]) << 8)
                 | (uint32_t(row_bytes[byte_off + 2u]) << 16)
                 | (uint32_t(row_bytes[byte_off + 3u]) << 24);
    uint32_t v = raw >> sh;
    return float4(float(v & 31u), float((v >> 5) & 31u), float((v >> 10) & 31u), float((v >> 15) & 31u));
}

// Extract 4 x 6-bit values starting at elem_idx (multiple of 4 -> byte_off = (elem_idx >> 2) * 3, exact 24 bits!)
inline float4 unpack_q6_4(device const uchar* row_bytes, uint elem_idx) {
    uint byte_off = (elem_idx >> 2) * 3u;
    uint32_t v = uint32_t(row_bytes[byte_off])
               | (uint32_t(row_bytes[byte_off + 1u]) << 8)
               | (uint32_t(row_bytes[byte_off + 2u]) << 16);
    return float4(float(v & 63u), float((v >> 6) & 63u), float((v >> 12) & 63u), float((v >> 18) & 63u));
}

// Extract 16 x 6-bit values at elem_idx (multiple of 16 -> 12 bytes, 4-byte aligned!) -> 3 aligned uint32 loads!
inline void unpack_q6_16(device const uchar* row_bytes, uint elem_idx,
                         thread float4& q0, thread float4& q1, thread float4& q2, thread float4& q3) {
    device const uint32_t* p32 = (device const uint32_t*)(row_bytes + (elem_idx >> 4) * 12u);
    uint32_t w0 = p32[0], w1 = p32[1], w2 = p32[2];
    q0 = float4(float(w0 & 63u), float((w0 >> 6) & 63u), float((w0 >> 12) & 63u), float((w0 >> 18) & 63u));
    q1 = float4(float((w0 >> 24) & 63u), float(((w0 >> 30) & 3u) | ((w1 & 15u) << 2)),
                float((w1 >> 4) & 63u), float((w1 >> 10) & 63u));
    q2 = float4(float((w1 >> 16) & 63u), float((w1 >> 22) & 63u),
                float(((w1 >> 28) & 15u) | ((w2 & 3u) << 4)), float((w2 >> 2) & 63u));
    q3 = float4(float((w2 >> 8) & 63u), float((w2 >> 14) & 63u), float((w2 >> 20) & 63u), float((w2 >> 26) & 63u));
}

// Extract 16 x 5-bit values at elem_idx (multiple of 16 -> 10 bytes, 2-byte aligned!) -> 5 aligned ushort loads!
inline void unpack_q5_16(device const uchar* row_bytes, uint elem_idx,
                         thread float4& q0, thread float4& q1, thread float4& q2, thread float4& q3) {
    device const ushort* p16 = (device const ushort*)(row_bytes + (elem_idx >> 4) * 10u);
    uint64_t lo = uint64_t(p16[0]) | (uint64_t(p16[1]) << 16) | (uint64_t(p16[2]) << 32) | (uint64_t(p16[3]) << 48);
    uint32_t hi = uint32_t(p16[4]);
    q0 = float4(float(lo & 31u), float((lo >> 5) & 31u), float((lo >> 10) & 31u), float((lo >> 15) & 31u));
    q1 = float4(float((lo >> 20) & 31u), float((lo >> 25) & 31u), float((lo >> 30) & 31u), float((lo >> 35) & 31u));
    q2 = float4(float((lo >> 40) & 31u), float((lo >> 45) & 31u), float((lo >> 50) & 31u), float((lo >> 55) & 31u));
    q3 = float4(float(uint32_t((lo >> 60) & 15u) | ((hi & 1u) << 4)),
                float((hi >> 1) & 31u), float((hi >> 6) & 31u), float((hi >> 11) & 31u));
}

// Extract 4 elements for ANY bits in {4, 5, 6, 8} at elem_idx (multiple of 4)
inline float4 unpack_affine_4(device const uchar* row_bytes, uint elem_idx, uint bits) {
    if (bits == 8u) {
        uint32_t w = *(device const uint32_t*)(row_bytes + elem_idx);
        return unpack_q8_4(w);
    } else if (bits == 4u) {
        uint32_t w = *(device const uint32_t*)(row_bytes + ((elem_idx >> 3) << 2));
        return (elem_idx & 4u) ? unpack_q4_hi4(w) : unpack_q4_lo4(w);
    } else if (bits == 5u) {
        return unpack_q5_4(row_bytes, elem_idx);
    } else {
        return unpack_q6_4(row_bytes, elem_idx);
    }
}
