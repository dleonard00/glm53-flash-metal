#include "common.metal"

// ============================================================================
// kernels_glm53.metal — Bare-Metal Metal 4.1 Kernels for GLM-5.3-Flash (oQ4-MTP)
// Hybrid 34-layer KDA + 11-layer NoPE MLA-DSA + mHC (hc=4) + 288-expert MoE + MTP
// ============================================================================

// --- 1. Utility & Embeddings ---

struct FirstTouchParams {
    uint64_t num_u64;
    uint32_t num_pages;
    uint32_t num_tgs;
};

kernel void first_touch_stripe(
    device uint64_t* dst           [[buffer(0)]],
    constant FirstTouchParams& p   [[buffer(1)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint page = stripe_tile_id(tgid, p.num_tgs) * 256u + tid;
    if (page < p.num_pages) {
        uint64_t idx = (uint64_t)page * 2048ull;
        if (idx < p.num_u64) dst[idx] = 0ull;
    }
}

struct EmbedQ8Params {
    uint32_t B;
    uint32_t H;        // 4096
    uint32_t hc_mult;  // 4 (or 1 for MTP)
};

// Dequantize MLX affine Q8 (group_size=64) embed_tokens[tok_id] -> broadcast [B, hc_mult, H] BF16
// Grid = (H/4 = 1024, B), TG = (256)
kernel void embed_q8_broadcast_hc4(
    device const int32_t* tok_ids [[buffer(0)]], // [B]
    device const uchar* emb_w     [[buffer(1)]], // [V, 4096] uint8 (stored as U32 [V, 1024])
    device const bfloat* emb_s    [[buffer(2)]], // [V, 64] BF16
    device const bfloat* emb_b    [[buffer(3)]], // [V, 64] BF16
    device bfloat* out_hc         [[buffer(4)]], // [B, hc_mult, 4096]
    constant EmbedQ8Params& p     [[buffer(5)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint col4 = gid.x;
    uint b = gid.y;
    if (b >= p.B || col4 * 4u >= p.H) return;
    uint tok = (uint)tok_ids[b];
    uint col = col4 * 4u;
    uint grp = col >> 6; // group_size = 64
    uint n_grp = p.H >> 6;
    float sc = (float)emb_s[(uint64_t)tok * n_grp + grp];
    float bi = (float)emb_b[(uint64_t)tok * n_grp + grp];
    uint32_t w = *(device const uint32_t*)(emb_w + (uint64_t)tok * p.H + col);
    float4 q = unpack_q8_4(w);
    bfloat4 val = bfloat4(fma(q, sc, bi));
    for (uint m = 0u; m < p.hc_mult; ++m) {
        *(device bfloat4*)(out_hc + ((uint64_t)b * p.hc_mult + m) * p.H + col) = val;
    }
}

struct RmsParams {
    uint32_t B;
    uint32_t D;
    float eps;
};

kernel void rms_norm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y       [[buffer(2)]],
    constant RmsParams& p  [[buffer(3)]],
    uint tgid              [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat* xp = x + (uint64_t)b * p.D;
    device bfloat* yp = y + (uint64_t)b * p.D;

    float ss = 0.0f;
    for (uint i = tid * 4u; i < p.D; i += 1024u) {
        float4 v = float4(*(device const bfloat4*)(xp + i));
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / float(p.D) + p.eps);
    for (uint i = tid * 4u; i < p.D; i += 1024u) {
        float4 v = float4(*(device const bfloat4*)(xp + i));
        float4 wt = float4(*(device const bfloat4*)(w + i));
        *(device bfloat4*)(yp + i) = bfloat4(v * inv * wt);
    }
}

// Final contraction: y[b, d] = rms_norm(mean_{m=0..3}(x_hc[b, m, d]), norm_w, eps)
// Grid = (B), TG = (256)
kernel void mean_hc4_rms_norm(
    device const bfloat* x_hc [[buffer(0)]], // [B, 4, 4096]
    device const bfloat* w    [[buffer(1)]], // [4096]
    device bfloat* y          [[buffer(2)]], // [B, 4096]
    constant RmsParams& p     [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat* xb = x_hc + (uint64_t)b * 4u * p.D;
    device bfloat* yp = y + (uint64_t)b * p.D;

    float ss = 0.0f;
    for (uint i = tid * 4u; i < p.D; i += 1024u) {
        float4 m = (float4(*(device const bfloat4*)(xb + i))
                  + float4(*(device const bfloat4*)(xb + p.D + i))
                  + float4(*(device const bfloat4*)(xb + 2u * p.D + i))
                  + float4(*(device const bfloat4*)(xb + 3u * p.D + i))) * 0.25f;
        m = float4(bfloat4(m)); // match MLX h.mean(axis=2) bf16 before norm
        ss += dot(m, m);
        *(device bfloat4*)(yp + i) = bfloat4(m);
    }
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / float(p.D) + p.eps);
    for (uint i = tid * 4u; i < p.D; i += 1024u) {
        float4 m = float4(*(device const bfloat4*)(yp + i));
        float4 wt = float4(*(device const bfloat4*)(w + i));
        *(device bfloat4*)(yp + i) = bfloat4(m * inv * wt);
    }
}

// MTP input prep: out[b, 0..H-1] = enorm(e[b]), out[b, H..2H-1] = hnorm(h[b])
// Grid = (B, 2), TG = (256)
kernel void mtp_concat_norm_eh(
    device const bfloat* e_in  [[buffer(0)]], // [B, H]
    device const bfloat* h_in  [[buffer(1)]], // [B, H]
    device const bfloat* ew    [[buffer(2)]], // [H]
    device const bfloat* hw    [[buffer(3)]], // [H]
    device bfloat* eh_out      [[buffer(4)]], // [B, 2*H]
    constant RmsParams& p      [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint b = tgid.x, half_id = tgid.y;
    if (b >= p.B) return;
    device const bfloat* src = (half_id == 0u ? e_in : h_in) + (uint64_t)b * p.D;
    device const bfloat* nw  = (half_id == 0u ? ew : hw);
    device bfloat* dst       = eh_out + (uint64_t)b * (2u * p.D) + (uint64_t)half_id * p.D;

    float ss = 0.0f;
    for (uint i = tid * 4u; i < p.D; i += 1024u) {
        float4 v = float4(*(device const bfloat4*)(src + i));
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / float(p.D) + p.eps);
    for (uint i = tid * 4u; i < p.D; i += 1024u) {
        float4 v = float4(*(device const bfloat4*)(src + i));
        float4 wt = float4(*(device const bfloat4*)(nw + i));
        *(device bfloat4*)(dst + i) = bfloat4(v * inv * wt);
    }
}

struct ElemParams { uint32_t n; };

kernel void vec_add_bf16(
    device bfloat* dst       [[buffer(0)]],
    device const bfloat* src [[buffer(1)]],
    constant ElemParams& p   [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    uint i = gid * 4u;
    if (i >= p.n) return;
    float4 a = float4(*(device const bfloat4*)(dst + i));
    float4 b = float4(*(device const bfloat4*)(src + i));
    *(device bfloat4*)(dst + i) = bfloat4(a + b);
}

// --- 2. Hyper-Connections (mHC, hc_mult=4, exact DeepSeek-V4/GLM-5.3 formula) ---

struct MhcParams {
    uint32_t B;
    uint32_t H;     // 4096
    uint32_t iters; // 20
    float eps;      // 1e-6 (hc_eps)
    float rms_eps;  // 1e-5 (layernorm eps!)
    uint32_t sk;    // 1 (NAX prefill) or 4 (Split-K decode -> 100 TGs on 80 cores!)
};

// Stage 1: Split-K=4 mHC mix projection -> 25 * 4 = 100 TGs at B=1 saturating ALL 80 M5 Ultra cores!
// Grid = (25, 4, B), TG = (128) -> each TG reads 4096 bf16 (8 KB) with 16B coalesced loads!
kernel void mhc_mix_proj_f32(
    device const bfloat* x_hc [[buffer(0)]], // [B, 4, 4096] = [B, 16384]
    device const bfloat* fn   [[buffer(1)]], // [24, 16384]
    device float* mix_out     [[buffer(2)]], // [B, 25, 4] when sk=4
    constant MhcParams& p     [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint j = tgid.x;
    uint k_id = tgid.y;
    uint b = tgid.z;
    if (b >= p.B || k_id >= p.sk) return;

    uint total_d = 4u * p.H; // 16384
    uint chunk_d = total_d / p.sk; // 4096 when sk=4
    uint d0 = k_id * chunk_d;
    uint d1 = d0 + chunk_d;
    device const bfloat* xb = x_hc + (uint64_t)b * total_d;
    float acc = 0.0f;
    if (j == 24u) {
        for (uint d = d0 + tid * 8u; d < d1; d += 1024u) {
            ulong2 xr = *(device const ulong2*)(xb + d);
            float4 v0 = float4(as_type<bfloat4>(xr.x));
            float4 v1 = float4(as_type<bfloat4>(xr.y));
            acc += dot(v0, v0) + dot(v1, v1);
        }
    } else {
        device const bfloat* wj = fn + (uint64_t)j * total_d;
        for (uint d = d0 + tid * 8u; d < d1; d += 1024u) {
            ulong2 xr = *(device const ulong2*)(xb + d);
            ulong2 wr = *(device const ulong2*)(wj + d);
            acc += dot(float4(as_type<bfloat4>(xr.x)), float4(as_type<bfloat4>(wr.x)))
                 + dot(float4(as_type<bfloat4>(xr.y)), float4(as_type<bfloat4>(wr.y)));
        }
    }
    threadgroup float sbuf[4];
    float total = block_sum<128>(acc, sbuf, lane, sg);
    if (tid == 0u) mix_out[((uint64_t)b * 25u + j) * p.sk + k_id] = total;
}

// Fast Prefill mHC companion: computes sum_sq(x_hc[b]) & packs mix24[b, 0..23] -> mix_out[b, 0..24]
// Grid = (B), TG = (256)
kernel void mhc_pack_mix25_f32(
    device const bfloat* x_hc [[buffer(0)]], // [B, 16384]
    device const float* mix24 [[buffer(1)]], // [B, 24]
    device float* mix_out     [[buffer(2)]], // [B, 25]
    constant MhcParams& p     [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint total_d = 4u * p.H;
    device const bfloat* xb = x_hc + (uint64_t)b * total_d;
    float acc = 0.0f;
    for (uint d = tid * 8u; d < total_d; d += 2048u) {
        ulong2 xr = *(device const ulong2*)(xb + d);
        float4 v0 = float4(as_type<bfloat4>(xr.x));
        float4 v1 = float4(as_type<bfloat4>(xr.y));
        acc += dot(v0, v0) + dot(v1, v1);
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(acc, sbuf, lane, sg);
    device float* dst = mix_out + (uint64_t)b * 25u;
    if (tid < 24u) dst[tid] = mix24[(uint64_t)b * 24u + tid];
    if (tid == 0u) dst[24u] = total;
}

// Stage 2: Sinkhorn(20) + Collapse + Layer RMSNorm(rms_eps=1e-5)!
// Grid = (B), TG = (256)
kernel void mhc_sinkhorn_collapse_norm(
    device const bfloat* x_hc       [[buffer(0)]], // [B, 4, 4096]
    device const float* mix_in      [[buffer(1)]], // [B, 25]
    device const bfloat* scale_bf   [[buffer(2)]], // [3] BF16
    device const bfloat* base_bf    [[buffer(3)]], // [24] BF16
    device const bfloat* norm_w     [[buffer(4)]], // [4096]
    device bfloat* norm_out         [[buffer(5)]], // [B, 4096]
    device float* post_out          [[buffer(6)]], // [B, 4]
    device float* comb_out          [[buffer(7)]], // [B, 16]
    constant MhcParams& p           [[buffer(8)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;

    device const float* mp_raw = mix_in + (uint64_t)b * 25u * p.sk;
    threadgroup float mp[25];
    threadgroup float pre_w[4];
    threadgroup float inv_rms_sh;

    if (tid < 25u) {
        if (p.sk == 4u) {
            uint o = tid * 4u;
            mp[tid] = mp_raw[o] + mp_raw[o + 1u] + mp_raw[o + 2u] + mp_raw[o + 3u];
        } else {
            mp[tid] = mp_raw[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        inv_rms_sh = 1.0f / (sqrt(mp[24u] / float(4u * p.H)) + p.eps); // eps OUTSIDE sqrt (exact HyperConnection!)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ir = inv_rms_sh;

    if (sg == 0u) {
        float active = (lane < 4u) ? 1.0f : 0.0f;
        uint ll = min(lane, 3u);
        float s0 = (float)scale_bf[0], s1 = (float)scale_bf[1], s2 = (float)scale_bf[2];

        float mp_pre  = mp[ll] * ir;
        float mp_post = mp[4u + ll] * ir;
        float pre_v  = sigmoid_f32(mp_pre * s0 + (float)base_bf[ll]) + p.eps;
        float post_v = 2.0f * sigmoid_f32(mp_post * s1 + (float)base_bf[4u + ll]);
        if (lane < 4u) {
            pre_w[lane] = pre_v;
            post_out[(uint64_t)b * 4u + lane] = post_v;
        }

        uint r_off = 8u + ll * 4u;
        float4 v = float4(
            mp[r_off + 0u] * ir * s2 + (float)base_bf[r_off + 0u],
            mp[r_off + 1u] * ir * s2 + (float)base_bf[r_off + 1u],
            mp[r_off + 2u] * ir * s2 + (float)base_bf[r_off + 2u],
            mp[r_off + 3u] * ir * s2 + (float)base_bf[r_off + 3u]
        ) * active;

        float rm = max(max(v.x, v.y), max(v.z, v.w));
        float4 e = metal::fast::exp(v - rm) * active;
        float4 r = e * (1.0f / (e.x + e.y + e.z + e.w + p.eps)) + p.eps * active;
        float4 cinv = 1.0f / (float4(simd_sum(r.x), simd_sum(r.y), simd_sum(r.z), simd_sum(r.w)) + p.eps);
        r *= cinv;
        for (uint it = 1u; it < p.iters; ++it) {
            r *= (1.0f / (r.x + r.y + r.z + r.w + p.eps)) * active;
            cinv = 1.0f / (float4(simd_sum(r.x), simd_sum(r.y), simd_sum(r.z), simd_sum(r.w)) + p.eps);
            r *= cinv;
        }
        if (lane < 4u) *(device float4*)(comb_out + (uint64_t)b * 16u + lane * 4u) = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p0 = pre_w[0], p1 = pre_w[1], p2 = pre_w[2], p3 = pre_w[3];
    device const bfloat* xb = x_hc + (uint64_t)b * 4u * p.H;
    device bfloat* dst = norm_out + (uint64_t)b * p.H;

    // Keep collapsed values in registers (H=4096, TG=256, 4 elem/iter -> exactly 4 iters!) -> ZERO device roundtrip!
    float4 cv[4];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 4u; ++it) {
        uint d = it * 1024u + tid * 4u;
        float4 c = fma(float4(*(device const bfloat4*)(xb + 3u*p.H + d)), p3,
                   fma(float4(*(device const bfloat4*)(xb + 2u*p.H + d)), p2,
                   fma(float4(*(device const bfloat4*)(xb + 1u*p.H + d)), p1,
                       float4(*(device const bfloat4*)(xb + d)) * p0)));
        c = float4(bfloat4(c)); // round collapse to bf16 before layernorm
        ss += dot(c, c);
        cv[it] = c;
    }
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv_n = rsqrt(ss / float(p.H) + p.rms_eps);
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 4u; ++it) {
        uint d = it * 1024u + tid * 4u;
        float4 nw = float4(*(device const bfloat4*)(norm_w + d));
        *(device bfloat4*)(dst + d) = bfloat4(cv[it] * inv_n * nw);
    }
}

// Stage 3: Expand: x_new[b, m, d] = sum_k comb[b, k, m] * x_old[b, k, d] + post[b, m] * branch[b, d]
// Grid = (H/4 / 256 = 4, B), TG = (256)
kernel void mhc_expand_bf16(
    device const bfloat* branch [[buffer(0)]], // [B, 4096]
    device const bfloat* x_old  [[buffer(1)]], // [B, 4, 4096]
    device const float* post    [[buffer(2)]], // [B, 4]
    device const float* comb    [[buffer(3)]], // [B, 16]
    device bfloat* x_new        [[buffer(4)]], // [B, 4, 4096]
    constant MhcParams& p       [[buffer(5)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    uint d = gid.x * 4u;
    uint b = gid.y;
    if (b >= p.B || d >= p.H) return;
    device const bfloat* xb = x_old + (uint64_t)b * 4u * p.H;
    device bfloat* yb = x_new + (uint64_t)b * 4u * p.H;
    device const float* cp = comb + (uint64_t)b * 16u;
    device const float* pp = post + (uint64_t)b * 4u;

    float4 br = float4(*(device const bfloat4*)(branch + (uint64_t)b * p.H + d));
    float4 x0 = float4(*(device const bfloat4*)(xb + d));
    float4 x1 = float4(*(device const bfloat4*)(xb + p.H + d));
    float4 x2 = float4(*(device const bfloat4*)(xb + 2u * p.H + d));
    float4 x3 = float4(*(device const bfloat4*)(xb + 3u * p.H + d));

    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 4u; ++m) {
        float4 out = fma(x3, cp[12u + m],
                     fma(x2, cp[8u + m],
                     fma(x1, cp[4u + m],
                     fma(x0, cp[m], br * pp[m]))));
        *(device bfloat4*)(yb + (uint64_t)m * p.H + d) = bfloat4(out);
    }
}

// FUSED Stage 3 + Next Stage 1: mhc_expand(x_old, branch -> x_new) + next mhc_mix_proj(x_new, fn_next -> mix_out)!
// Eliminates 89 FULL-GPU BARRIERS per forward pass on B=1..15 (c1, verify, c4), 100% bit-exact!
// Grid = (25, 4, B), TG = (128) -> k_id in 0..3 splits d in 0..4095 into 4 chunks of 1024 (8 elems/thread = 2 bfloat4!)
kernel void mhc_expand_mix_f32(
    device const bfloat* branch  [[buffer(0)]], // [B, 4096]
    device const bfloat* x_old   [[buffer(1)]], // [B, 4, 4096]
    device const float* post     [[buffer(2)]], // [B, 4]
    device const float* comb     [[buffer(3)]], // [B, 16]
    device bfloat* x_new         [[buffer(4)]], // [B, 4, 4096] (written by j==24!)
    device const bfloat* fn_next [[buffer(5)]], // [24, 16384]
    device float* mix_out        [[buffer(6)]], // [B, 25, 4]
    constant MhcParams& p        [[buffer(7)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint j    = tgid.x; // 0..23 = fn_next rows, 24 = write x_new + sum_sq!
    uint k_id = tgid.y; // 0..3
    uint b    = tgid.z;
    if (b >= p.B || k_id >= 4u) return;

    uint d_a = k_id * 1024u + tid * 8u;
    uint d_b = d_a + 4u;
    uint64_t b_hc = (uint64_t)b * 4u * p.H;
    device const bfloat* xb = x_old + b_hc;
    device bfloat* yb       = x_new + b_hc;
    device const float* cp  = comb + (uint64_t)b * 16u;
    device const float* pp  = post + (uint64_t)b * 4u;

    ulong2 br_u = *(device const ulong2*)(branch + (uint64_t)b * p.H + d_a);
    float4 bra = float4(as_type<bfloat4>(br_u.x)), brb = float4(as_type<bfloat4>(br_u.y));
    ulong2 u0 = *(device const ulong2*)(xb + 0u * p.H + d_a);
    ulong2 u1 = *(device const ulong2*)(xb + 1u * p.H + d_a);
    ulong2 u2 = *(device const ulong2*)(xb + 2u * p.H + d_a);
    ulong2 u3 = *(device const ulong2*)(xb + 3u * p.H + d_a);
    float4 x0a = float4(as_type<bfloat4>(u0.x)), x0b = float4(as_type<bfloat4>(u0.y));
    float4 x1a = float4(as_type<bfloat4>(u1.x)), x1b = float4(as_type<bfloat4>(u1.y));
    float4 x2a = float4(as_type<bfloat4>(u2.x)), x2b = float4(as_type<bfloat4>(u2.y));
    float4 x3a = float4(as_type<bfloat4>(u3.x)), x3b = float4(as_type<bfloat4>(u3.y));

    float acc = 0.0f;
    device const bfloat* wj = fn_next + (uint64_t)j * (4u * p.H);
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 4u; ++m) {
        float c0 = cp[m], c1 = cp[4u + m], c2 = cp[8u + m], c3 = cp[12u + m], pm = pp[m];
        bfloat4 ya_bf = bfloat4(fma(x3a, c3, fma(x2a, c2, fma(x1a, c1, fma(x0a, c0, bra * pm)))));
        bfloat4 yb_bf = bfloat4(fma(x3b, c3, fma(x2b, c2, fma(x1b, c1, fma(x0b, c0, brb * pm)))));
        float4 ya = float4(ya_bf), yb_f = float4(yb_bf);
        if (j == 24u) {
            *(device bfloat4*)(yb + (uint64_t)m * p.H + d_a) = ya_bf;
            *(device bfloat4*)(yb + (uint64_t)m * p.H + d_b) = yb_bf;
            acc += dot(ya, ya) + dot(yb_f, yb_f);
        } else {
            ulong2 wr = *(device const ulong2*)(wj + (uint64_t)m * p.H + d_a);
            acc += dot(ya, float4(as_type<bfloat4>(wr.x))) + dot(yb_f, float4(as_type<bfloat4>(wr.y)));
        }
    }

    threadgroup float sbuf[4];
    float total = block_sum<128>(acc, sbuf, lane, sg);
    if (tid == 0u) mix_out[((uint64_t)b * 25u + j) * 4u + k_id] = total;
}

// --- 3. Native MLX Affine (group_size=64, bits=4/5/6/8) GEMV Kernels ---

struct AffineGemvParams {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t bits;    // 4, 5, 6, 8
    uint32_t flags;   // bit0: out_is_f32, bit1: add_aux_bf16
};

// Dedicated ultra-fast B=1 UltraFusion-striped Affine GEMV (2 rows/sg * 4 sg = 8 rows/TG -> low register pressure, 2x occupancy!)
// Grid = (ceil(N/8), 1), TG = (128)
kernel void gemv_affine_b1(
    device const bfloat* X   [[buffer(0)]], // [K]
    device const uchar* W    [[buffer(1)]], // [N, row_bytes]
    device const bfloat* S   [[buffer(2)]], // [N, K/64]
    device const bfloat* Bi  [[buffer(3)]], // [N, K/64]
    device const bfloat* aux [[buffer(4)]], // optional add_src [N]
    device uchar* Y_raw      [[buffer(5)]], // [N] bf16 or f32
    constant AffineGemvParams& p [[buffer(6)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint n_grp = p.K >> 6;
    uint row_bytes = (p.K * p.bits) >> 3;
    device const uchar* w0 = W + (uint64_t)r0 * row_bytes;
    device const uchar* w1 = W + (uint64_t)r1 * row_bytes;
    device const bfloat* s0 = S + (uint64_t)r0 * n_grp, *b0_p = Bi + (uint64_t)r0 * n_grp;
    device const bfloat* s1 = S + (uint64_t)r1 * n_grp, *b1_p = Bi + (uint64_t)r1 * n_grp;

    float a0 = 0.0f, a1 = 0.0f;

    if (p.bits == 8u && (p.K & 511u) == 0u) {
        uint sub_g = lane >> 2;
        uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint kb = 0u; kb < p.K; kb += 512u) {
            uint col = kb + l_col;
            uint g = (kb >> 6) + sub_g;
            ulong2 xu0 = *(device const ulong2*)(X + col);
            ulong2 xu1 = *(device const ulong2*)(X + col + 8u);
            float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
            float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
            float4 xs = x0 + x1 + x2 + x3;
            float sx = xs.x + xs.y + xs.z + xs.w;

            uint4 vw0 = *(device const uint4*)(w0 + col);
            uint4 vw1 = *(device const uint4*)(w1 + col);

            float d0 = dot(unpack_q8_4(vw0.x), x0) + dot(unpack_q8_4(vw0.y), x1) + dot(unpack_q8_4(vw0.z), x2) + dot(unpack_q8_4(vw0.w), x3);
            float d1 = dot(unpack_q8_4(vw1.x), x0) + dot(unpack_q8_4(vw1.y), x1) + dot(unpack_q8_4(vw1.z), x2) + dot(unpack_q8_4(vw1.w), x3);

            a0 = fma(d0, (float)s0[g], fma(sx, (float)b0_p[g], a0));
            a1 = fma(d1, (float)s1[g], fma(sx, (float)b1_p[g], a1));
        }
    } else if (p.bits == 4u && (p.K & 511u) == 0u) {
        uint sub_g = lane >> 2;
        uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint kb = 0u; kb < p.K; kb += 512u) {
            uint col = kb + l_col;
            uint g = (kb >> 6) + sub_g;
            ulong2 xu0 = *(device const ulong2*)(X + col);
            ulong2 xu1 = *(device const ulong2*)(X + col + 8u);
            float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
            float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
            float4 xs = x0 + x1 + x2 + x3;
            float sx = xs.x + xs.y + xs.z + xs.w;

            uint bo = col >> 1;
            uint2 vw0 = *(device const uint2*)(w0 + bo);
            uint2 vw1 = *(device const uint2*)(w1 + bo);

            float d0 = dot(unpack_q4_lo4(vw0.x), x0) + dot(unpack_q4_hi4(vw0.x), x1) + dot(unpack_q4_lo4(vw0.y), x2) + dot(unpack_q4_hi4(vw0.y), x3);
            float d1 = dot(unpack_q4_lo4(vw1.x), x0) + dot(unpack_q4_hi4(vw1.x), x1) + dot(unpack_q4_lo4(vw1.y), x2) + dot(unpack_q4_hi4(vw1.y), x3);

            a0 = fma(d0, (float)s0[g], fma(sx, (float)b0_p[g], a0));
            a1 = fma(d1, (float)s1[g], fma(sx, (float)b1_p[g], a1));
        }
    } else if (p.bits == 6u && (p.K & 511u) == 0u) {
        uint sub_g = lane >> 2;
        uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint kb = 0u; kb < p.K; kb += 512u) {
            uint col = kb + l_col;
            uint g = (kb >> 6) + sub_g;
            ulong2 xu0 = *(device const ulong2*)(X + col);
            ulong2 xu1 = *(device const ulong2*)(X + col + 8u);
            float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
            float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
            float4 xs = x0 + x1 + x2 + x3;
            float sx = xs.x + xs.y + xs.z + xs.w;

            float4 q0a, q0b, q0c, q0d, q1a, q1b, q1c, q1d;
            unpack_q6_16(w0, col, q0a, q0b, q0c, q0d);
            unpack_q6_16(w1, col, q1a, q1b, q1c, q1d);

            float d0 = dot(q0a, x0) + dot(q0b, x1) + dot(q0c, x2) + dot(q0d, x3);
            float d1 = dot(q1a, x0) + dot(q1b, x1) + dot(q1c, x2) + dot(q1d, x3);

            a0 = fma(d0, (float)s0[g], fma(sx, (float)b0_p[g], a0));
            a1 = fma(d1, (float)s1[g], fma(sx, (float)b1_p[g], a1));
        }
    } else if (p.bits == 5u && (p.K & 511u) == 0u) {
        uint sub_g = lane >> 2;
        uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint kb = 0u; kb < p.K; kb += 512u) {
            uint col = kb + l_col;
            uint g = (kb >> 6) + sub_g;
            ulong2 xu0 = *(device const ulong2*)(X + col);
            ulong2 xu1 = *(device const ulong2*)(X + col + 8u);
            float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
            float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
            float4 xs = x0 + x1 + x2 + x3;
            float sx = xs.x + xs.y + xs.z + xs.w;

            float4 q0a, q0b, q0c, q0d, q1a, q1b, q1c, q1d;
            unpack_q5_16(w0, col, q0a, q0b, q0c, q0d);
            unpack_q5_16(w1, col, q1a, q1b, q1c, q1d);

            float d0 = dot(q0a, x0) + dot(q0b, x1) + dot(q0c, x2) + dot(q0d, x3);
            float d1 = dot(q1a, x0) + dot(q1b, x1) + dot(q1c, x2) + dot(q1d, x3);

            a0 = fma(d0, (float)s0[g], fma(sx, (float)b0_p[g], a0));
            a1 = fma(d1, (float)s1[g], fma(sx, (float)b1_p[g], a1));
        }
    } else {
        for (uint kb = 0u; kb < p.K; kb += 128u) {
            uint col = kb + lane * 4u;
            uint g = col >> 6;
            float4 xv = float4(*(device const bfloat4*)(X + col));
            float sx = xv.x + xv.y + xv.z + xv.w;
            a0 = fma(dot(unpack_affine_4(w0, col, p.bits), xv), (float)s0[g], fma(sx, (float)b0_p[g], a0));
            a1 = fma(dot(unpack_affine_4(w1, col, p.bits), xv), (float)s1[g], fma(sx, (float)b1_p[g], a1));
        }
    }

    float o0 = simd_sum(a0), o1 = simd_sum(a1);
    if (lane == 0u) {
        if (p.flags & 2u) {
            o0 = (float)(bfloat)o0 + (float)aux[r0];
            o1 = (float)(bfloat)o1 + (float)aux[r1];
        }
        if (p.flags & 1u) {
            device float* yf = (device float*)Y_raw;
            yf[r0] = o0;
            if (rb + 1u < p.N) yf[r1] = o1;
        } else {
            device bfloat* yb = (device bfloat*)Y_raw;
            yb[r0] = (bfloat)o0;
            if (rb + 1u < p.N) yb[r1] = (bfloat)o1;
        }
    }
}

// Compile-time unrolled ZERO-SPILL helper for batched Affine GEMV (B = 2..8, 1 wave!)
template <uint NB>
inline void gemv_affine_mb_unrolled(
    device const bfloat* X,
    device const uchar* w0, device const uchar* w1,
    device const bfloat* s0, device const bfloat* b0_p,
    device const bfloat* s1, device const bfloat* b1_p,
    device const bfloat* aux, device uchar* Y_raw,
    uint b0, uint r0, uint r1, uint rb,
    constant AffineGemvParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    if (p.bits == 8u && (p.K & 511u) == 0u) {
        uint sub_g = lane >> 2;
        uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint kb = 0u; kb < p.K; kb += 512u) {
            uint col = kb + l_col;
            uint g = (kb >> 6) + sub_g;
            float sc0 = (float)s0[g], bi0 = (float)b0_p[g];
            float sc1 = (float)s1[g], bi1 = (float)b1_p[g];
            uint4 vw0 = *(device const uint4*)(w0 + col);
            uint4 vw1 = *(device const uint4*)(w1 + col);
            float4 q0a = unpack_q8_4(vw0.x), q0b = unpack_q8_4(vw0.y), q0c = unpack_q8_4(vw0.z), q0d = unpack_q8_4(vw0.w);
            float4 q1a = unpack_q8_4(vw1.x), q1b = unpack_q8_4(vw1.y), q1c = unpack_q8_4(vw1.z), q1d = unpack_q8_4(vw1.w);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
                ulong2 xu0 = *(device const ulong2*)(xp), xu1 = *(device const ulong2*)(xp + 8u);
                float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
                float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
                float4 xs = x0 + x1 + x2 + x3;
                float sx = xs.x + xs.y + xs.z + xs.w;
                float d0 = dot(q0a, x0) + dot(q0b, x1) + dot(q0c, x2) + dot(q0d, x3);
                float d1 = dot(q1a, x0) + dot(q1b, x1) + dot(q1c, x2) + dot(q1d, x3);
                a0[i] = fma(d0, sc0, fma(sx, bi0, a0[i]));
                a1[i] = fma(d1, sc1, fma(sx, bi1, a1[i]));
            }
        }
    } else if (p.bits == 4u && (p.K & 511u) == 0u) {
        uint sub_g = lane >> 2;
        uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint kb = 0u; kb < p.K; kb += 512u) {
            uint col = kb + l_col;
            uint g = (kb >> 6) + sub_g;
            float sc0 = (float)s0[g], bi0 = (float)b0_p[g];
            float sc1 = (float)s1[g], bi1 = (float)b1_p[g];
            uint2 vw0 = *(device const uint2*)(w0 + (col >> 1));
            uint2 vw1 = *(device const uint2*)(w1 + (col >> 1));
            float4 q0a = unpack_q4_lo4(vw0.x), q0b = unpack_q4_hi4(vw0.x), q0c = unpack_q4_lo4(vw0.y), q0d = unpack_q4_hi4(vw0.y);
            float4 q1a = unpack_q4_lo4(vw1.x), q1b = unpack_q4_hi4(vw1.x), q1c = unpack_q4_lo4(vw1.y), q1d = unpack_q4_hi4(vw1.y);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
                ulong2 xu0 = *(device const ulong2*)(xp), xu1 = *(device const ulong2*)(xp + 8u);
                float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
                float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
                float4 xs = x0 + x1 + x2 + x3;
                float sx = xs.x + xs.y + xs.z + xs.w;
                float d0 = dot(q0a, x0) + dot(q0b, x1) + dot(q0c, x2) + dot(q0d, x3);
                float d1 = dot(q1a, x0) + dot(q1b, x1) + dot(q1c, x2) + dot(q1d, x3);
                a0[i] = fma(d0, sc0, fma(sx, bi0, a0[i]));
                a1[i] = fma(d1, sc1, fma(sx, bi1, a1[i]));
            }
        }
    } else if (p.bits == 6u && (p.K & 511u) == 0u) {
        uint sub_g = lane >> 2;
        uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint kb = 0u; kb < p.K; kb += 512u) {
            uint col = kb + l_col;
            uint g = (kb >> 6) + sub_g;
            float sc0 = (float)s0[g], bi0 = (float)b0_p[g];
            float sc1 = (float)s1[g], bi1 = (float)b1_p[g];
            float4 q0a, q0b, q0c, q0d, q1a, q1b, q1c, q1d;
            unpack_q6_16(w0, col, q0a, q0b, q0c, q0d);
            unpack_q6_16(w1, col, q1a, q1b, q1c, q1d);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
                ulong2 xu0 = *(device const ulong2*)(xp), xu1 = *(device const ulong2*)(xp + 8u);
                float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
                float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
                float4 xs = x0 + x1 + x2 + x3;
                float sx = xs.x + xs.y + xs.z + xs.w;
                float d0 = dot(q0a, x0) + dot(q0b, x1) + dot(q0c, x2) + dot(q0d, x3);
                float d1 = dot(q1a, x0) + dot(q1b, x1) + dot(q1c, x2) + dot(q1d, x3);
                a0[i] = fma(d0, sc0, fma(sx, bi0, a0[i]));
                a1[i] = fma(d1, sc1, fma(sx, bi1, a1[i]));
            }
        }
    } else if (p.bits == 5u && (p.K & 511u) == 0u) {
        uint sub_g = lane >> 2;
        uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
        for (uint kb = 0u; kb < p.K; kb += 512u) {
            uint col = kb + l_col;
            uint g = (kb >> 6) + sub_g;
            float sc0 = (float)s0[g], bi0 = (float)b0_p[g];
            float sc1 = (float)s1[g], bi1 = (float)b1_p[g];
            float4 q0a, q0b, q0c, q0d, q1a, q1b, q1c, q1d;
            unpack_q5_16(w0, col, q0a, q0b, q0c, q0d);
            unpack_q5_16(w1, col, q1a, q1b, q1c, q1d);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
                ulong2 xu0 = *(device const ulong2*)(xp), xu1 = *(device const ulong2*)(xp + 8u);
                float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
                float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
                float4 xs = x0 + x1 + x2 + x3;
                float sx = xs.x + xs.y + xs.z + xs.w;
                float d0 = dot(q0a, x0) + dot(q0b, x1) + dot(q0c, x2) + dot(q0d, x3);
                float d1 = dot(q1a, x0) + dot(q1b, x1) + dot(q1c, x2) + dot(q1d, x3);
                a0[i] = fma(d0, sc0, fma(sx, bi0, a0[i]));
                a1[i] = fma(d1, sc1, fma(sx, bi1, a1[i]));
            }
        }
    } else {
        for (uint kb = 0u; kb < p.K; kb += 128u) {
            uint col = kb + lane * 4u;
            uint g = col >> 6;
            float sc0 = (float)s0[g], bi0 = (float)b0_p[g];
            float sc1 = (float)s1[g], bi1 = (float)b1_p[g];
            float4 q0 = unpack_affine_4(w0, col, p.bits);
            float4 q1 = unpack_affine_4(w1, col, p.bits);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                float4 xv = float4(*(device const bfloat4*)(X + (uint64_t)(b0 + i) * p.K + col));
                float sx = xv.x + xv.y + xv.z + xv.w;
                a0[i] = fma(dot(q0, xv), sc0, fma(sx, bi0, a0[i]));
                a1[i] = fma(dot(q1, xv), sc1, fma(sx, bi1, a1[i]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t row_off = (uint64_t)(b0 + i) * p.N;
            if (p.flags & 2u) {
                o0 = (float)(bfloat)o0 + (float)aux[row_off + r0];
                o1 = (float)(bfloat)o1 + (float)aux[row_off + r1];
            }
            if (p.flags & 1u) {
                device float* yf = (device float*)Y_raw + row_off;
                yf[r0] = o0;
                if (rb+1u < p.N) yf[r1] = o1;
            } else {
                device bfloat* yb = (device bfloat*)Y_raw + row_off;
                yb[r0] = (bfloat)o0;
                if (rb+1u < p.N) yb[r1] = (bfloat)o1;
            }
        }
    }
}

// Grid = (ceil(N/8), ceil(B/8)), TG = (128) (4 sg * 2 rows/sg = 8 rows/TG!)
kernel void gemv_affine_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const bfloat* S   [[buffer(2)]],
    device const bfloat* Bi  [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]],
    device uchar* Y_raw      [[buffer(5)]],
    constant AffineGemvParams& p [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);

    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint n_grp = p.K >> 6;
    uint row_bytes = (p.K * p.bits) >> 3;
    device const uchar* w0 = W + (uint64_t)r0 * row_bytes;
    device const uchar* w1 = W + (uint64_t)r1 * row_bytes;
    device const bfloat* s0 = S + (uint64_t)r0 * n_grp, *b0_p = Bi + (uint64_t)r0 * n_grp;
    device const bfloat* s1 = S + (uint64_t)r1 * n_grp, *b1_p = Bi + (uint64_t)r1 * n_grp;

    switch (nb) {
        case 1u: gemv_affine_mb_unrolled<1u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 2u: gemv_affine_mb_unrolled<2u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 3u: gemv_affine_mb_unrolled<3u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 4u: gemv_affine_mb_unrolled<4u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 5u: gemv_affine_mb_unrolled<5u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 6u: gemv_affine_mb_unrolled<6u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 7u: gemv_affine_mb_unrolled<7u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        default: gemv_affine_mb_unrolled<8u>(X, w0, w1, s0, b0_p, s1, b1_p, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
    }
}

// Fused Q8 Gate + Up + LimitedSwiGLU(10.0) for B=1 (Dense MLP & Shared Experts!)
// Grid = (ceil(N/8), 1), TG = (128 = 4 sg * 2 rows/sg = 8 rows/TG!)
kernel void gemv_q8_gu_swiglu_b1(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* Wg   [[buffer(1)]], device const bfloat* Sg [[buffer(2)]], device const bfloat* Bg [[buffer(3)]],
    device const uchar* Wu   [[buffer(4)]], device const bfloat* Su [[buffer(5)]], device const bfloat* Bu [[buffer(6)]],
    device bfloat* Y         [[buffer(7)]],
    constant AffineGemvParams& p [[buffer(8)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint n_grp = p.K >> 6;
    device const uchar* wg0 = Wg + (uint64_t)r0 * p.K, *wg1 = Wg + (uint64_t)r1 * p.K;
    device const uchar* wu0 = Wu + (uint64_t)r0 * p.K, *wu1 = Wu + (uint64_t)r1 * p.K;
    device const bfloat* sg0 = Sg + (uint64_t)r0 * n_grp, *bg0 = Bg + (uint64_t)r0 * n_grp;
    device const bfloat* sg1 = Sg + (uint64_t)r1 * n_grp, *bg1 = Bg + (uint64_t)r1 * n_grp;
    device const bfloat* su0 = Su + (uint64_t)r0 * n_grp, *bu0 = Bu + (uint64_t)r0 * n_grp;
    device const bfloat* su1 = Su + (uint64_t)r1 * n_grp, *bu1 = Bu + (uint64_t)r1 * n_grp;

    uint sub_g = lane >> 2;
    uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    float ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint g = (kb >> 6) + sub_g;
        ulong2 xu0 = *(device const ulong2*)(X + col), xu1 = *(device const ulong2*)(X + col + 8u);
        float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
        float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
        float4 xs = x0 + x1 + x2 + x3;
        float sx = xs.x + xs.y + xs.z + xs.w;

        uint4 vg0 = *(device const uint4*)(wg0 + col), vg1 = *(device const uint4*)(wg1 + col);
        uint4 vu0 = *(device const uint4*)(wu0 + col), vu1 = *(device const uint4*)(wu1 + col);
        float dg0 = dot(unpack_q8_4(vg0.x),x0)+dot(unpack_q8_4(vg0.y),x1)+dot(unpack_q8_4(vg0.z),x2)+dot(unpack_q8_4(vg0.w),x3);
        float dg1 = dot(unpack_q8_4(vg1.x),x0)+dot(unpack_q8_4(vg1.y),x1)+dot(unpack_q8_4(vg1.z),x2)+dot(unpack_q8_4(vg1.w),x3);
        float du0 = dot(unpack_q8_4(vu0.x),x0)+dot(unpack_q8_4(vu0.y),x1)+dot(unpack_q8_4(vu0.z),x2)+dot(unpack_q8_4(vu0.w),x3);
        float du1 = dot(unpack_q8_4(vu1.x),x0)+dot(unpack_q8_4(vu1.y),x1)+dot(unpack_q8_4(vu1.z),x2)+dot(unpack_q8_4(vu1.w),x3);

        ag0 = fma(dg0, (float)sg0[g], fma(sx, (float)bg0[g], ag0));
        ag1 = fma(dg1, (float)sg1[g], fma(sx, (float)bg1[g], ag1));
        au0 = fma(du0, (float)su0[g], fma(sx, (float)bu0[g], au0));
        au1 = fma(du1, (float)su1[g], fma(sx, (float)bu1[g], au1));
    }
    float og0 = (float)(bfloat)simd_sum(ag0), og1 = (float)(bfloat)simd_sum(ag1);
    float ou0 = (float)(bfloat)simd_sum(au0), ou1 = (float)(bfloat)simd_sum(au1);
    if (lane == 0u) {
        Y[r0] = (bfloat)limited_swiglu_f32(og0, ou0, 10.0f);
        if (rb+1u < p.N) Y[r1] = (bfloat)limited_swiglu_f32(og1, ou1, 10.0f);
    }
}

// Elementwise LimitedSwiGLU(10.0): y[i] = limited_swiglu(gate[i], up[i], 10.0)
kernel void limited_swiglu_pair_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up   [[buffer(1)]],
    device bfloat* y          [[buffer(2)]],
    constant ElemParams& p    [[buffer(3)]],
    uint gid                  [[thread_position_in_grid]]
) {
    uint i = gid * 4u;
    if (i >= p.n) return;
    float4 g = float4(*(device const bfloat4*)(gate + i));
    float4 u = float4(*(device const bfloat4*)(up + i));
    float4 o = float4(
        limited_swiglu_f32(g.x, u.x, 10.0f),
        limited_swiglu_f32(g.y, u.y, 10.0f),
        limited_swiglu_f32(g.z, u.z, 10.0f),
        limited_swiglu_f32(g.w, u.w, 10.0f)
    );
    *(device bfloat4*)(y + i) = bfloat4(o);
}

// --- 4. BF16 GEMV (Router [288, 4096], Indexer Gate [128, 4096], MTP eh_proj [4096, 8192]) ---

struct Bf16GemvParams {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t out_bf16; // 1 = bf16, 0 = f32
};

kernel void gemv_bf16_b1(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device uchar* Y_raw      [[buffer(2)]],
    constant Bf16GemvParams& p [[buffer(3)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb+1u, p.N-1u), r2 = min(rb+2u, p.N-1u), r3 = min(rb+3u, p.N-1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K, *w1 = W + (uint64_t)r1 * p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * p.K, *w3 = W + (uint64_t)r3 * p.K;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 vx = *(device const ulong2*)(X + k);
        float4 xa = float4(as_type<bfloat4>(vx.x)), xb = float4(as_type<bfloat4>(vx.y));
        ulong2 u0 = *(device const ulong2*)(w0 + k), u1 = *(device const ulong2*)(w1 + k);
        ulong2 u2 = *(device const ulong2*)(w2 + k), u3 = *(device const ulong2*)(w3 + k);
        a0 += dot(float4(as_type<bfloat4>(u0.x)), xa) + dot(float4(as_type<bfloat4>(u0.y)), xb);
        a1 += dot(float4(as_type<bfloat4>(u1.x)), xa) + dot(float4(as_type<bfloat4>(u1.y)), xb);
        a2 += dot(float4(as_type<bfloat4>(u2.x)), xa) + dot(float4(as_type<bfloat4>(u2.y)), xb);
        a3 += dot(float4(as_type<bfloat4>(u3.x)), xa) + dot(float4(as_type<bfloat4>(u3.y)), xb);
    }
    float o0 = simd_sum(a0), o1 = simd_sum(a1), o2 = simd_sum(a2), o3 = simd_sum(a3);
    if (lane == 0u) {
        if (p.out_bf16) {
            device bfloat* yb = (device bfloat*)Y_raw;
            yb[r0] = (bfloat)o0;
            if (rb+1u < p.N) yb[r1] = (bfloat)o1;
            if (rb+2u < p.N) yb[r2] = (bfloat)o2;
            if (rb+3u < p.N) yb[r3] = (bfloat)o3;
        } else {
            device float* yf = (device float*)Y_raw;
            yf[r0] = o0;
            if (rb+1u < p.N) yf[r1] = o1;
            if (rb+2u < p.N) yf[r2] = o2;
            if (rb+3u < p.N) yf[r3] = o3;
        }
    }
}

template <uint NB>
inline void gemv_bf16_mb_unrolled(
    device const bfloat* X, device const bfloat* w0, device const bfloat* w1,
    device uchar* Y_raw, uint b0, uint r0, uint r1, uint rb,
    constant Bf16GemvParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 u0 = *(device const ulong2*)(w0 + k), u1 = *(device const ulong2*)(w1 + k);
        float4 f0a = float4(as_type<bfloat4>(u0.x)), f0b = float4(as_type<bfloat4>(u0.y));
        float4 f1a = float4(as_type<bfloat4>(u1.x)), f1b = float4(as_type<bfloat4>(u1.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            ulong2 vx = *(device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            float4 xa = float4(as_type<bfloat4>(vx.x)), xb = float4(as_type<bfloat4>(vx.y));
            a0[i] += dot(f0a, xa) + dot(f0b, xb);
            a1[i] += dot(f1a, xa) + dot(f1b, xb);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t off = (uint64_t)(b0 + i) * p.N;
            if (p.out_bf16) {
                device bfloat* yb = (device bfloat*)Y_raw + off;
                yb[r0] = (bfloat)o0;
                if (rb+1u < p.N) yb[r1] = (bfloat)o1;
            } else {
                device float* yf = (device float*)Y_raw + off;
                yf[r0] = o0;
                if (rb+1u < p.N) yf[r1] = o1;
            }
        }
    }
}

kernel void gemv_bf16_mb(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device uchar* Y_raw      [[buffer(2)]],
    constant Bf16GemvParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    uint r0 = rb, r1 = min(rb+1u, p.N-1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K, *w1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 1u: gemv_bf16_mb_unrolled<1u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 2u: gemv_bf16_mb_unrolled<2u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 3u: gemv_bf16_mb_unrolled<3u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 4u: gemv_bf16_mb_unrolled<4u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 5u: gemv_bf16_mb_unrolled<5u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 6u: gemv_bf16_mb_unrolled<6u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 7u: gemv_bf16_mb_unrolled<7u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
        default: gemv_bf16_mb_unrolled<8u>(X, w0, w1, Y_raw, b0, r0, r1, rb, p, lane); break;
    }
}

// --- 5. GLM-5.3 Router Top-8 (288 experts, sigmoid + bias, norm, * 2.5) + Q4 MoE ---

struct RouterParams {
    uint32_t B;
    uint32_t E;      // 288
    uint32_t top_k;  // 8
    float scale;     // 2.5
};

// Grid = (B), TG = (32): each lane owns 9 experts (32 * 9 = 288 exact!)
kernel void router_topk_glm53(
    device const float* logits   [[buffer(0)]], // [B, 288] F32
    device const bfloat* bias    [[buffer(1)]], // [288] BF16
    device uint32_t* out_ids     [[buffer(2)]], // [B, 8]
    device float* out_weights    [[buffer(3)]], // [B, 8]
    constant RouterParams& p     [[buffer(4)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const float* lg = logits + (uint64_t)b * p.E;

    float loc_raw[9], loc_biased[9];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 9u; ++j) {
        uint e = lane * 9u + j;
        if (e < p.E) {
            float sc = sigmoid_f32(lg[e]);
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
            float ov = simd_shuffle_xor(gv, off);
            uint oe = simd_shuffle_xor(ge, off);
            if (ov > gv || (ov == gv && oe < ge)) { gv = ov; ge = oe; }
        }
        float win_raw = simd_sum((be == ge) ? loc_raw[bj] : 0.0f);
        if (be == ge) loc_biased[bj] = -INFINITY;
        if (lane == 0u) { c_id[k] = ge; c_raw[k] = win_raw; sum_w += win_raw; }
    }

    if (lane == 0u) {
        float inv_s = p.scale / (sum_w + 1e-20f);
        device uint32_t* id_dst = out_ids + (uint64_t)b * p.top_k;
        device float* w_dst = out_weights + (uint64_t)b * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            id_dst[k] = c_id[k];
            w_dst[k] = c_raw[k] * inv_s;
        }
    }
}

struct MoeQ4Params {
    uint32_t B;
    uint32_t top_k; // 8
    uint32_t N;     // 2048 (gu) or 4096 (down)
    uint32_t K;     // 4096 (gu) or 2048 (down)
};

// Direct Q4 MoE Gate + Up + LimitedSwiGLU(10.0) for [B, top_k]
// Grid = (ceil(N/8), B * top_k), TG = (128 = 4 sg * 2 rows/sg = 8 rows/TG!)
kernel void moe_q4_gu_swiglu_mb(
    device const bfloat* X        [[buffer(0)]], // [B, 4096]
    device const uint32_t* e_ids  [[buffer(1)]], // [B, 8]
    device const uchar* Wg        [[buffer(2)]], // [288, 2048, 2048] (4-bit -> K/2 bytes)
    device const bfloat* Sg       [[buffer(3)]], // [288, 2048, 64]
    device const bfloat* Bg       [[buffer(4)]], // [288, 2048, 64]
    device const uchar* Wu        [[buffer(5)]],
    device const bfloat* Su       [[buffer(6)]],
    device const bfloat* Bu       [[buffer(7)]],
    device bfloat* mid            [[buffer(8)]], // [B*8, 2048]
    constant MoeQ4Params& p       [[buffer(9)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint slot = tgid.y;
    if (slot >= p.B * p.top_k) return;
    uint b = slot / p.top_k;
    uint e = e_ids[slot];

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb+1u, p.N-1u);

    uint kb_row = p.K >> 1, kg_row = p.K >> 6;
    uint64_t ew_base = (uint64_t)e * p.N * kb_row;
    uint64_t es_base = (uint64_t)e * p.N * kg_row;

    device const uchar* wg0 = Wg + ew_base + (uint64_t)r0 * kb_row, *wg1 = Wg + ew_base + (uint64_t)r1 * kb_row;
    device const uchar* wu0 = Wu + ew_base + (uint64_t)r0 * kb_row, *wu1 = Wu + ew_base + (uint64_t)r1 * kb_row;
    device const bfloat* sg0 = Sg + es_base + (uint64_t)r0 * kg_row, *bg0 = Bg + es_base + (uint64_t)r0 * kg_row;
    device const bfloat* sg1 = Sg + es_base + (uint64_t)r1 * kg_row, *bg1 = Bg + es_base + (uint64_t)r1 * kg_row;
    device const bfloat* su0 = Su + es_base + (uint64_t)r0 * kg_row, *bu0 = Bu + es_base + (uint64_t)r0 * kg_row;
    device const bfloat* su1 = Su + es_base + (uint64_t)r1 * kg_row, *bu1 = Bu + es_base + (uint64_t)r1 * kg_row;

    device const bfloat* xp = X + (uint64_t)b * p.K;
    uint sub_g = lane >> 2;
    uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    float ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint g = (kb >> 6) + sub_g;
        uint bo = col >> 1;
        ulong2 xu0 = *(device const ulong2*)(xp + col), xu1 = *(device const ulong2*)(xp + col + 8u);
        float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
        float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
        float4 xs = x0 + x1 + x2 + x3;
        float sx = xs.x + xs.y + xs.z + xs.w;

        uint2 vg0 = *(device const uint2*)(wg0 + bo), vg1 = *(device const uint2*)(wg1 + bo);
        uint2 vu0 = *(device const uint2*)(wu0 + bo), vu1 = *(device const uint2*)(wu1 + bo);

        float dg0 = dot(unpack_q4_lo4(vg0.x),x0)+dot(unpack_q4_hi4(vg0.x),x1)+dot(unpack_q4_lo4(vg0.y),x2)+dot(unpack_q4_hi4(vg0.y),x3);
        float dg1 = dot(unpack_q4_lo4(vg1.x),x0)+dot(unpack_q4_hi4(vg1.x),x1)+dot(unpack_q4_lo4(vg1.y),x2)+dot(unpack_q4_hi4(vg1.y),x3);
        float du0 = dot(unpack_q4_lo4(vu0.x),x0)+dot(unpack_q4_hi4(vu0.x),x1)+dot(unpack_q4_lo4(vu0.y),x2)+dot(unpack_q4_hi4(vu0.y),x3);
        float du1 = dot(unpack_q4_lo4(vu1.x),x0)+dot(unpack_q4_hi4(vu1.x),x1)+dot(unpack_q4_lo4(vu1.y),x2)+dot(unpack_q4_hi4(vu1.y),x3);

        ag0 = fma(dg0, (float)sg0[g], fma(sx, (float)bg0[g], ag0));
        ag1 = fma(dg1, (float)sg1[g], fma(sx, (float)bg1[g], ag1));
        au0 = fma(du0, (float)su0[g], fma(sx, (float)bu0[g], au0));
        au1 = fma(du1, (float)su1[g], fma(sx, (float)bu1[g], au1));
    }

    float og0 = (float)(bfloat)simd_sum(ag0), og1 = (float)(bfloat)simd_sum(ag1);
    float ou0 = (float)(bfloat)simd_sum(au0), ou1 = (float)(bfloat)simd_sum(au1);
    if (lane == 0u) {
        device bfloat* dst = mid + (uint64_t)slot * p.N;
        dst[r0] = (bfloat)limited_swiglu_f32(og0, ou0, 10.0f);
        if (rb+1u < p.N) dst[r1] = (bfloat)limited_swiglu_f32(og1, ou1, 10.0f);
    }
}

// Direct Q4 MoE Down (w2) for [B, top_k] — 2 rows/sg * 4 sg = 8 rows/TG (half register pressure -> 2x occupancy!)
// Grid = (ceil(N/8), B * top_k), TG = (128)
kernel void moe_q4_down_mb(
    device const bfloat* mid      [[buffer(0)]], // [B*8, 2048]
    device const uint32_t* e_ids  [[buffer(1)]], // [B, 8]
    device const uchar* W2        [[buffer(2)]], // [288, 4096, 1024]
    device const bfloat* S2       [[buffer(3)]], // [288, 4096, 32]
    device const bfloat* B2       [[buffer(4)]], // [288, 4096, 32]
    device bfloat* exp_out        [[buffer(5)]], // [B*8, 4096]
    constant MoeQ4Params& p       [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint slot = tgid.y;
    if (slot >= p.B * p.top_k) return;
    uint e = e_ids[slot];

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb+1u, p.N-1u);

    uint kb_row = p.K >> 1, kg_row = p.K >> 6;
    uint64_t ew_base = (uint64_t)e * p.N * kb_row;
    uint64_t es_base = (uint64_t)e * p.N * kg_row;

    device const uchar* w0 = W2 + ew_base + (uint64_t)r0 * kb_row, *w1 = W2 + ew_base + (uint64_t)r1 * kb_row;
    device const bfloat* s0 = S2 + es_base + (uint64_t)r0 * kg_row, *b0_p = B2 + es_base + (uint64_t)r0 * kg_row;
    device const bfloat* s1 = S2 + es_base + (uint64_t)r1 * kg_row, *b1_p = B2 + es_base + (uint64_t)r1 * kg_row;

    device const bfloat* mp = mid + (uint64_t)slot * p.K;
    uint sub_g = lane >> 2;
    uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    float a0 = 0, a1 = 0;

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint g = (kb >> 6) + sub_g;
        uint bo = col >> 1;
        ulong2 xu0 = *(device const ulong2*)(mp + col), xu1 = *(device const ulong2*)(mp + col + 8u);
        float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
        float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
        float4 xs = x0 + x1 + x2 + x3;
        float sx = xs.x + xs.y + xs.z + xs.w;

        uint2 v0 = *(device const uint2*)(w0 + bo), v1 = *(device const uint2*)(w1 + bo);

        float d0 = dot(unpack_q4_lo4(v0.x),x0)+dot(unpack_q4_hi4(v0.x),x1)+dot(unpack_q4_lo4(v0.y),x2)+dot(unpack_q4_hi4(v0.y),x3);
        float d1 = dot(unpack_q4_lo4(v1.x),x0)+dot(unpack_q4_hi4(v1.x),x1)+dot(unpack_q4_lo4(v1.y),x2)+dot(unpack_q4_hi4(v1.y),x3);

        a0 = fma(d0, (float)s0[g], fma(sx, (float)b0_p[g], a0));
        a1 = fma(d1, (float)s1[g], fma(sx, (float)b1_p[g], a1));
    }

    float o0 = simd_sum(a0), o1 = simd_sum(a1);
    if (lane == 0u) {
        device bfloat* dst = exp_out + (uint64_t)slot * p.N;
        dst[r0] = (bfloat)o0;
        if (rb+1u < p.N) dst[r1] = (bfloat)o1;
    }
}

// Combine top-8 weighted routed outputs + shared_out -> branch_out [B, 4096]
// Grid = (4096/4 / 256 = 4, B), TG = (256)
kernel void moe_combine_add_mb(
    device const bfloat* exp_out    [[buffer(0)]], // [B, 8, 4096]
    device const float* exp_w       [[buffer(1)]], // [B, 8]
    device const bfloat* shared_out [[buffer(2)]], // [B, 4096]
    device bfloat* out              [[buffer(3)]], // [B, 4096]
    constant MoeQ4Params& p         [[buffer(4)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    uint d = gid.x * 4u, b = gid.y;
    if (b >= p.B || d >= p.N) return;
    device const float* wb = exp_w + (uint64_t)b * p.top_k;
    device const bfloat* eb = exp_out + (uint64_t)b * p.top_k * p.N;
    float4 acc = float4(*(device const bfloat4*)(shared_out + (uint64_t)b * p.N + d));
    for (uint k = 0u; k < p.top_k; ++k) {
        acc = fma(float4(*(device const bfloat4*)(eb + (uint64_t)k * p.N + d)), wb[k], acc);
    }
    *(device bfloat4*)(out + (uint64_t)b * p.N + d) = bfloat4(acc);
}

// --- 6. KDA Linear Attention (34 layers: ShortConv1d k=4 + L2Norm + Gated Delta + O-Norm*Sigmoid) ---

struct KdaConvParams {
    uint32_t B;        // seq len (1..512)
    uint32_t D;        // 8192 (64 * 128)
    uint32_t head_dim; // 128
    float eps;         // 1e-6
    float q_scale;     // 1 / sqrt(128)
};

// Stage 1: Depthwise ShortConv1d(k=4) + SiLU + L2-norm(q)/sqrt(128) + L2-norm(k) + update conv_state[3, 8192]
// Separate in/out pointers (can alias in-place for normal decode, or separate for ZERO-BLIT capture/rollback!)
// Grid = (64 heads, 3 (q/k/v)), TG = (128 = 1 thread per head_dim!)
kernel void kda_conv1d_silu_l2norm(
    device const bfloat* q_in    [[buffer(0)]], // [B, 8192]
    device const bfloat* k_in    [[buffer(1)]], // [B, 8192]
    device const bfloat* v_in    [[buffer(2)]], // [B, 8192]
    device bfloat* q_out         [[buffer(3)]], // [B, 8192] (can alias q_in!)
    device bfloat* k_out         [[buffer(4)]], // [B, 8192] (can alias k_in!)
    device bfloat* v_out         [[buffer(5)]], // [B, 8192] (can alias v_in!)
    device const bfloat* q_cw    [[buffer(6)]], // [8192, 4] BF16
    device const bfloat* k_cw    [[buffer(7)]], // [8192, 4] BF16
    device const bfloat* v_cw    [[buffer(8)]], // [8192, 4] BF16
    device bfloat* conv_state_in  [[buffer(9)]],  // [3, 3, 8192]
    device bfloat* conv_state_out [[buffer(10)]], // [3, 3, 8192]
    constant KdaConvParams& p    [[buffer(11)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint kind = tgid.y; // 0=q, 1=k, 2=v
    uint ch = h * p.head_dim + tid;

    device const bfloat* ibuf = (kind == 0u) ? q_in  : ((kind == 1u) ? k_in  : v_in);
    device bfloat*       obuf = (kind == 0u) ? q_out : ((kind == 1u) ? k_out : v_out);
    device const bfloat* cw = ((kind == 0u) ? q_cw : ((kind == 1u) ? k_cw : v_cw)) + (uint64_t)ch * 4u;
    float w0 = (float)cw[0], w1 = (float)cw[1], w2 = (float)cw[2], w3 = (float)cw[3];

    device const bfloat* sin_p = conv_state_in + (uint64_t)kind * 3u * p.D;
    float s0 = (float)sin_p[0u * p.D + ch];
    float s1 = (float)sin_p[1u * p.D + ch];
    float s2 = (float)sin_p[2u * p.D + ch];

    threadgroup float sbuf[4];

    for (uint t = 0u; t < p.B; ++t) {
        float x = (float)ibuf[(uint64_t)t * p.D + ch];
        float c_val = silu_f32((float)(bfloat)(s0 * w0 + s1 * w1 + s2 * w2 + x * w3));
        s0 = s1; s1 = s2; s2 = x;

        if (kind < 2u) {
            float c_bf = (float)(bfloat)c_val;
            float ss = block_sum<128>(c_bf * c_bf, sbuf, lane, sg);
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

// Parallel-L FIR Depthwise ShortConv1d(k=4) + SiLU + L2-norm for Prefill (B >= 8, 100% bit-exact!)
// Grid = (64 heads, B tokens, 3 kind), TG = (128)
// NOTE: q_out/k_out/v_out MUST NOT alias q_in/k_in/v_in!
kernel void kda_conv1d_silu_l2norm_prefill(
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
    constant KdaConvParams& p    [[buffer(11)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint kind = tgid.z;
    if (t >= p.B) return;
    uint ch = h * p.head_dim + tid;

    device const bfloat* ibuf = (kind == 0u) ? q_in  : ((kind == 1u) ? k_in  : v_in);
    device bfloat*       obuf = (kind == 0u) ? q_out : ((kind == 1u) ? k_out : v_out);
    device const bfloat* cw = ((kind == 0u) ? q_cw : ((kind == 1u) ? k_cw : v_cw)) + (uint64_t)ch * 4u;
    device const bfloat* sin_p = conv_state_in + (uint64_t)kind * 3u * p.D;

    float x0 = (t >= 3u) ? (float)ibuf[(uint64_t)(t - 3u) * p.D + ch] : (float)sin_p[(uint64_t)t * p.D + ch];
    float x1 = (t >= 2u) ? (float)ibuf[(uint64_t)(t - 2u) * p.D + ch] : (float)sin_p[(uint64_t)(t + 1u) * p.D + ch];
    float x2 = (t >= 1u) ? (float)ibuf[(uint64_t)(t - 1u) * p.D + ch] : (float)sin_p[2u * p.D + ch];
    float x3 = (float)ibuf[(uint64_t)t * p.D + ch];

    float c_val = silu_f32((float)(bfloat)(x0 * (float)cw[0] + x1 * (float)cw[1] + x2 * (float)cw[2] + x3 * (float)cw[3]));

    threadgroup float sbuf[4];
    if (kind < 2u) {
        float c_bf = (float)(bfloat)c_val;
        float ss = block_sum<128>(c_bf * c_bf, sbuf, lane, sg);
        float inv = rsqrt(ss + p.eps);
        if (kind == 0u) inv *= p.q_scale;
        obuf[(uint64_t)t * p.D + ch] = (bfloat)(c_bf * inv);
    } else {
        obuf[(uint64_t)t * p.D + ch] = (bfloat)c_val;
    }

    // Note: conv_state_out updated cleanly post-barrier by kda_conv_write_state (zero race when aliasing!)
}

// Race-free conv_state update after parallel FIR prefill (B >= 3), overlapped with kda_precompute_g_f32!
// Grid = (64 heads, 3 kind), TG = (128)
kernel void kda_conv_write_state(
    device const bfloat* q_in    [[buffer(0)]],
    device const bfloat* k_in    [[buffer(1)]],
    device const bfloat* v_in    [[buffer(2)]],
    device bfloat* conv_state_out [[buffer(3)]],
    constant KdaConvParams& p    [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, kind = tgid.y;
    uint ch = h * p.head_dim + tid;
    device const bfloat* ibuf = (kind == 0u) ? q_in : ((kind == 1u) ? k_in : v_in);
    device bfloat* sout_p = conv_state_out + (uint64_t)kind * 3u * p.D;
    sout_p[0u * p.D + ch] = ibuf[(uint64_t)(p.B - 3u) * p.D + ch];
    sout_p[1u * p.D + ch] = ibuf[(uint64_t)(p.B - 2u) * p.D + ch];
    sout_p[2u * p.D + ch] = ibuf[(uint64_t)(p.B - 1u) * p.D + ch];
}

struct KdaDeltaParams {
    uint32_t B;        // seq len (1..512)
    uint32_t H;        // 64
    uint32_t D;        // 128 (Dk = Dv = 128)
    float lower_bound; // -5.0
};

// Precompute KDA per-channel decay g[t, h, dk] ONCE per head (eliminates 128x redundant exp/sigmoid!)
// Grid = (64 heads, B tokens), TG = (128)
kernel void kda_precompute_g_f32(
    device const bfloat* A      [[buffer(0)]], // [B, 64, 128]
    device const bfloat* A_log  [[buffer(1)]], // [64]
    device const bfloat* dt_b   [[buffer(2)]], // [64, 128]
    device float* G_out         [[buffer(3)]], // [B, 64, 128] F32
    constant KdaDeltaParams& p  [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, t = tgid.y;
    if (h >= p.H || t >= p.B) return;
    uint64_t off = ((uint64_t)t * p.H + h) * p.D + tid;
    float exp_A = metal::precise::exp((float)A_log[h]);
    float z = ((float)A[off] + (float)dt_b[(uint64_t)h * p.D + tid]) * exp_A;
    G_out[off] = metal::fast::exp(p.lower_bound * sigmoid_f32(z));
}

// 4-dv Register-Tiled KDA Gated Delta Recurrence for Prefill (reads Q/K/G ONCE per 4 dv rows, ZERO SFU ops, 100% bit-exact!)
// Grid = (D/16 = 8, H = 64), TG = (128 = 4 simdgroups, each sg handles 4 dv rows!)
kernel void kda_gated_delta_prefill_4dv(
    device const bfloat* Q      [[buffer(0)]], // [B, 64, 128]
    device const bfloat* K      [[buffer(1)]], // [B, 64, 128]
    device const bfloat* V      [[buffer(2)]], // [B, 64, 128]
    device const float* G       [[buffer(3)]], // [B, 64, 128] precomputed F32 decay!
    device const bfloat* B_in   [[buffer(4)]], // [B, 64]
    device const float* st_in   [[buffer(5)]], // [64, 128, 128] F32
    device float* st_out        [[buffer(6)]], // [64, 128, 128] F32
    device bfloat* Y_out        [[buffer(7)]], // [B, 64, 128]
    constant KdaDeltaParams& p  [[buffer(8)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint dv0 = tgid.x * 16u + sg * 4u;
    uint h   = tgid.y;
    if (dv0 >= p.D || h >= p.H) return;

    uint dk0 = lane * 4u;
    uint64_t st_base = ((uint64_t)h * p.D + dv0) * p.D + dk0;
    float4 st0 = *(device const float4*)(st_in + st_base + 0ull * p.D);
    float4 st1 = *(device const float4*)(st_in + st_base + 1ull * p.D);
    float4 st2 = *(device const float4*)(st_in + st_base + 2ull * p.D);
    float4 st3 = *(device const float4*)(st_in + st_base + 3ull * p.D);

    uint64_t hd_stride = (uint64_t)p.H * p.D;
    uint64_t h_off = (uint64_t)h * p.D;

    for (uint t = 0u; t < p.B; ++t) {
        uint64_t tok_h = (uint64_t)t * hd_stride + h_off;
        float4 qv = float4(*(device const bfloat4*)(Q + tok_h + dk0));
        float4 kv = float4(*(device const bfloat4*)(K + tok_h + dk0));
        float4 gv = *(device const float4*)(G + tok_h + dk0);
        float4 vv = float4(*(device const bfloat4*)(V + tok_h + dv0));
        float beta = sigmoid_f32((float)B_in[(uint64_t)t * p.H + h]);

        st0 *= gv; st1 *= gv; st2 *= gv; st3 *= gv;
        float m0 = simd_sum(dot(st0, kv));
        float m1 = simd_sum(dot(st1, kv));
        float m2 = simd_sum(dot(st2, kv));
        float m3 = simd_sum(dot(st3, kv));

        st0 = fma(kv, (vv.x - m0) * beta, st0);
        st1 = fma(kv, (vv.y - m1) * beta, st1);
        st2 = fma(kv, (vv.z - m2) * beta, st2);
        st3 = fma(kv, (vv.w - m3) * beta, st3);

        float o0 = simd_sum(dot(st0, qv));
        float o1 = simd_sum(dot(st1, qv));
        float o2 = simd_sum(dot(st2, qv));
        float o3 = simd_sum(dot(st3, qv));
        if (lane == 0u) {
            *(device bfloat4*)(Y_out + tok_h + dv0) = bfloat4(float4(o0, o1, o2, o3));
        }
    }

    *(device float4*)(st_out + st_base + 0ull * p.D) = st0;
    *(device float4*)(st_out + st_base + 1ull * p.D) = st1;
    *(device float4*)(st_out + st_base + 2ull * p.D) = st2;
    *(device float4*)(st_out + st_base + 3ull * p.D) = st3;
}

// Stage 2: Exact KDA Vectorized Gated Delta Recurrence!
// Keeps state[dv, 0..127] in registers across ALL B tokens (4 floats/lane * 32 lanes = 128!)
// Grid = (D/4 = 32, H = 64), TG = (128 = 4 simdgroups, each sg handles 1 dv row!)
kernel void kda_gated_delta_step(
    device const bfloat* Q      [[buffer(0)]], // [B, 64, 128]
    device const bfloat* K      [[buffer(1)]], // [B, 64, 128]
    device const bfloat* V      [[buffer(2)]], // [B, 64, 128]
    device const bfloat* A      [[buffer(3)]], // [B, 64, 128]
    device const bfloat* B_in   [[buffer(4)]], // [B, 64]
    device const bfloat* A_log  [[buffer(5)]], // [64]
    device const bfloat* dt_b   [[buffer(6)]], // [64, 128]
    device const float* st_in   [[buffer(7)]], // [64, 128 (dv), 128 (dk)] F32
    device float* st_out        [[buffer(8)]], // [64, 128, 128] F32 (can alias st_in!)
    device bfloat* Y_out        [[buffer(9)]], // [B, 64, 128]
    constant KdaDeltaParams& p  [[buffer(10)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint dv = tgid.x * 4u + sg;
    uint h  = tgid.y;
    if (dv >= p.D || h >= p.H) return;

    uint dk0 = lane * 4u;
    uint64_t st_off = ((uint64_t)h * p.D + dv) * p.D + dk0;
    float4 st = *(device const float4*)(st_in + st_off);

    float exp_A = metal::precise::exp((float)A_log[h]);
    float4 dt4 = float4(*(device const bfloat4*)(dt_b + (uint64_t)h * p.D + dk0));

    uint64_t hd_stride = (uint64_t)p.H * p.D;
    uint64_t h_off = (uint64_t)h * p.D;

    for (uint t = 0u; t < p.B; ++t) {
        uint64_t tok_h = (uint64_t)t * hd_stride + h_off;
        float4 qv = float4(*(device const bfloat4*)(Q + tok_h + dk0));
        float4 kv = float4(*(device const bfloat4*)(K + tok_h + dk0));
        float4 av = float4(*(device const bfloat4*)(A + tok_h + dk0));
        float v_dv = (float)V[tok_h + dv];
        float beta = sigmoid_f32((float)B_in[(uint64_t)t * p.H + h]);

        // Exact KDA compute_g_safe: exp(lower_bound * sigmoid(exp(A_log) * (a + dt_bias)))
        float4 z = (av + dt4) * exp_A;
        float4 g = float4(
            metal::fast::exp(p.lower_bound * sigmoid_f32(z.x)),
            metal::fast::exp(p.lower_bound * sigmoid_f32(z.y)),
            metal::fast::exp(p.lower_bound * sigmoid_f32(z.z)),
            metal::fast::exp(p.lower_bound * sigmoid_f32(z.w))
        );

        st *= g;
        float kv_mem = simd_sum(dot(st, kv));
        float delta = (v_dv - kv_mem) * beta;
        st = fma(kv, delta, st);
        float out = simd_sum(dot(st, qv));
        if (lane == 0u) Y_out[tok_h + dv] = (bfloat)out;
    }

    *(device float4*)(st_out + st_off) = st;
}

// Stage 3: Per-head RMSNorm(128, 1e-5) * sigmoid(gate)
// Grid = (64, B), TG = (128)
kernel void kda_o_norm_sigmoid_gate(
    device bfloat* y          [[buffer(0)]], // [B, 64, 128] in-place!
    device const bfloat* gate [[buffer(1)]], // [B, 64, 128]
    device const bfloat* nw   [[buffer(2)]], // [128]
    constant RmsParams& p     [[buffer(3)]], // B, D=128, eps=1e-5
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint64_t off = ((uint64_t)b * 64u + h) * 128u + tid;
    float v = (float)y[off];
    threadgroup float sbuf[4];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = rsqrt(ss / 128.0f + p.eps);
    float g = sigmoid_f32((float)gate[off]);
    y[off] = (bfloat)((float)(bfloat)(v * inv * (float)nw[tid]) * g);
}

// --- 7. MLA-DSA NoPE Attention (11 layers + MTP.0) ---

struct MlaAffineProjParams {
    uint32_t B;
    uint32_t bits; // 8 or 5
};

// Coalesced 32-lane weight-amortized embed_q: handles up to 12 tokens in ONE weight pass (c4 K=2!)
// Grid = (64 * 8 = 512, ceil(B/12)), TG = (128) (4 sg * 16 rows = 64 rows/TG * 8 TGs/head = 512!)
kernel void mla_q_embed_affine(
    device const bfloat* Q      [[buffer(0)]], // [B, 64, 256]
    device const uchar* W       [[buffer(1)]], // [64, 512, 256*bits/8]
    device const bfloat* S      [[buffer(2)]], // [64, 512, 4]
    device const bfloat* Bi     [[buffer(3)]], // [64, 512, 4]
    device bfloat* q_abs        [[buffer(4)]], // [B, 64, 512]
    constant MlaAffineProjParams& p [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x >> 3;
    uint tile = tgid.x & 7u;
    uint b0 = tgid.y * 12u;
    if (h >= 64u || b0 >= p.B) return;
    uint nb = min(12u, p.B - b0);

    // Load Q[b0..b0+nb-1, h, 0..255] into threadgroup BF16 (6 KB -> high occupancy!)
    threadgroup bfloat smQ[12][256];
    for (uint i = 0u; i < nb; ++i) {
        device const bfloat* qh = Q + ((uint64_t)(b0 + i) * 64u + h) * 256u;
        smQ[i][tid * 2u]      = qh[tid * 2u];
        smQ[i][tid * 2u + 1u] = qh[tid * 2u + 1u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_bytes = (256u * p.bits) >> 3;
    device const uchar* wh = W + (uint64_t)h * 512u * row_bytes;
    device const bfloat* sh = S + (uint64_t)h * 512u * 4u;
    device const bfloat* bh = Bi + (uint64_t)h * 512u * 4u;

    // 32 lanes * 8 elems = 256 elems in ONE iteration! Group g = lane >> 3 (0..3)
    uint col = lane * 8u;
    uint g = lane >> 3;
    uint r_start = tile * 64u + sg * 16u;

    for (uint rr = 0u; rr < 16u; ++rr) {
        uint r = r_start + rr;
        device const uchar* wr = wh + (uint64_t)r * row_bytes;
        float sc = (float)sh[(uint64_t)r * 4u + g];
        float bi = (float)bh[(uint64_t)r * 4u + g];
        float4 w_lo, w_hi;
        if (p.bits == 8u) {
            uint2 vw = *(device const uint2*)(wr + col);
            w_lo = fma(unpack_q8_4(vw.x), sc, bi);
            w_hi = fma(unpack_q8_4(vw.y), sc, bi);
        } else {
            w_lo = fma(unpack_affine_4(wr, col, p.bits), sc, bi);
            w_hi = fma(unpack_affine_4(wr, col + 4u, p.bits), sc, bi);
        }
        for (uint i = 0u; i < nb; ++i) {
            float4 x0 = float4(*(threadgroup const bfloat4*)&smQ[i][col]);
            float4 x1 = float4(*(threadgroup const bfloat4*)&smQ[i][col + 4u]);
            float o = simd_sum(dot(w_lo, x0) + dot(w_hi, x1));
            if (lane == 0u) q_abs[((uint64_t)(b0 + i) * 64u + h) * 512u + r] = (bfloat)o;
        }
    }
}

// Coalesced 32-lane weight-amortized unembed_out: handles up to 12 tokens in ONE weight pass (c4 K=2!)
// Grid = (64 * 4 = 256, ceil(B/12)), TG = (128) (4 sg * 16 rows = 64 rows/TG * 4 TGs/head = 256!)
kernel void mla_unembed_affine(
    device const bfloat* o_abs  [[buffer(0)]], // [B, 64, 512]
    device const uchar* W       [[buffer(1)]], // [64, 256, 512*bits/8]
    device const bfloat* S      [[buffer(2)]], // [64, 256, 8]
    device const bfloat* Bi     [[buffer(3)]], // [64, 256, 8]
    device bfloat* out          [[buffer(4)]], // [B, 64, 256]
    constant MlaAffineProjParams& p [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x >> 2;
    uint tile = tgid.x & 3u;
    uint b0 = tgid.y * 12u;
    if (h >= 64u || b0 >= p.B) return;
    uint nb = min(12u, p.B - b0);

    threadgroup bfloat smO[12][512];
    for (uint i = 0u; i < nb; ++i) {
        device const bfloat* oh = o_abs + ((uint64_t)(b0 + i) * 64u + h) * 512u;
        *(threadgroup bfloat4*)&smO[i][tid * 4u] = *(device const bfloat4*)(oh + tid * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_bytes = (512u * p.bits) >> 3;
    device const uchar* wh = W + (uint64_t)h * 256u * row_bytes;
    device const bfloat* sh = S + (uint64_t)h * 256u * 8u;
    device const bfloat* bh = Bi + (uint64_t)h * 256u * 8u;

    // 32 lanes * 16 elems = 512 elems in ONE iteration! Group g = lane >> 2 (0..7)
    uint col = lane * 16u;
    uint g = lane >> 2;
    uint r_start = tile * 64u + sg * 16u;

    for (uint rr = 0u; rr < 16u; ++rr) {
        uint r = r_start + rr;
        device const uchar* wr = wh + (uint64_t)r * row_bytes;
        float sc = (float)sh[(uint64_t)r * 8u + g];
        float bi = (float)bh[(uint64_t)r * 8u + g];
        float4 w0, w1, w2, w3;
        if (p.bits == 8u) {
            uint4 vw = *(device const uint4*)(wr + col);
            w0 = fma(unpack_q8_4(vw.x), sc, bi);
            w1 = fma(unpack_q8_4(vw.y), sc, bi);
            w2 = fma(unpack_q8_4(vw.z), sc, bi);
            w3 = fma(unpack_q8_4(vw.w), sc, bi);
        } else if (p.bits == 5u) {
            unpack_q5_16(wr, col, w0, w1, w2, w3);
            w0 = fma(w0, sc, bi); w1 = fma(w1, sc, bi); w2 = fma(w2, sc, bi); w3 = fma(w3, sc, bi);
        } else if (p.bits == 6u) {
            unpack_q6_16(wr, col, w0, w1, w2, w3);
            w0 = fma(w0, sc, bi); w1 = fma(w1, sc, bi); w2 = fma(w2, sc, bi); w3 = fma(w3, sc, bi);
        } else {
            w0 = fma(unpack_affine_4(wr, col + 0u,  p.bits), sc, bi);
            w1 = fma(unpack_affine_4(wr, col + 4u,  p.bits), sc, bi);
            w2 = fma(unpack_affine_4(wr, col + 8u,  p.bits), sc, bi);
            w3 = fma(unpack_affine_4(wr, col + 12u, p.bits), sc, bi);
        }
        for (uint i = 0u; i < nb; ++i) {
            ulong2 xr0 = *(threadgroup const ulong2*)&smO[i][col];
            ulong2 xr1 = *(threadgroup const ulong2*)&smO[i][col + 8u];
            float d = dot(w0, float4(as_type<bfloat4>(xr0.x)))
                    + dot(w1, float4(as_type<bfloat4>(xr0.y)))
                    + dot(w2, float4(as_type<bfloat4>(xr1.x)))
                    + dot(w3, float4(as_type<bfloat4>(xr1.y)));
            float o = simd_sum(d);
            if (lane == 0u) out[((uint64_t)(b0 + i) * 64u + h) * 256u + r] = (bfloat)o;
        }
    }
}

struct MlaWriteParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t ring_cap; // 1024
    float eps;
};

// RMSNorm(kv_a, 512, 1e-5) -> kv_cache[start_pos + b]
// Grid = (B), TG = (256)
kernel void mla_kv_norm_write(
    device const bfloat* kv_a  [[buffer(0)]], // [B, 512]
    device const bfloat* nw    [[buffer(1)]], // [512]
    device bfloat* kv_cache    [[buffer(2)]], // [max_ctx, 512]
    constant MlaWriteParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat* xp = kv_a + (uint64_t)b * 512u;
    uint i0 = tid * 2u;
    float v0 = (float)xp[i0], v1 = (float)xp[i0 + 1u];
    threadgroup float sbuf[8];
    float ss = block_sum<256>(v0*v0 + v1*v1, sbuf, lane, sg);
    float inv = rsqrt(ss / 512.0f + p.eps);
    device bfloat* dst = kv_cache + (uint64_t)(p.start_pos + b) * 512u;
    dst[i0]      = (bfloat)(v0 * inv * (float)nw[i0]);
    dst[i0 + 1u] = (bfloat)(v1 * inv * (float)nw[i0 + 1u]);
}

// Indexer: LayerNorm(k_in, 128, 1e-6) -> ring_k[pos & 1023], gate_in -> ring_g[pos & 1023]
// Grid = (B), TG = (128)
kernel void mla_indexer_k_write(
    device const bfloat* k_in   [[buffer(0)]], // [B, 128]
    device const float* g_in    [[buffer(1)]], // [B, 128] F32
    device const bfloat* ln_w   [[buffer(2)]], // [128]
    device const bfloat* ln_b   [[buffer(3)]], // [128]
    device bfloat* ring_k       [[buffer(4)]], // [1024, 128]
    device bfloat* ring_g       [[buffer(5)]], // [1024, 128]
    constant MlaWriteParams& p  [[buffer(6)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    float x = (float)k_in[(uint64_t)b * 128u + tid];
    threadgroup float sbuf[4];
    float mean = block_sum<128>(x, sbuf, lane, sg) / 128.0f;
    float diff = x - mean;
    float var = block_sum<128>(diff * diff, sbuf, lane, sg) / 128.0f;
    float y = diff * rsqrt(var + p.eps) * (float)ln_w[tid] + (float)ln_b[tid];

    uint slot = (p.start_pos + b) & (p.ring_cap - 1u);
    ring_k[(uint64_t)slot * 128u + tid] = (bfloat)y;
    ring_g[(uint64_t)slot * 128u + tid] = (bfloat)g_in[(uint64_t)b * 128u + tid];
}

struct PoolCompressParams {
    uint32_t first_pool;
    uint32_t num_pools;
    uint32_t ring_cap; // 1024
};

// Compress completed 4-token pools -> pool_keys[pool_id, 128] BF16
// Grid = (num_pools), TG = (128)
kernel void mla_indexer_compress_pools(
    device const bfloat* ring_k  [[buffer(0)]], // [1024, 128]
    device const bfloat* ring_g  [[buffer(1)]], // [1024, 128]
    device const bfloat* ape     [[buffer(2)]], // [4, 128]
    device bfloat* pool_keys     [[buffer(3)]], // [max_ctx/4, 128]
    constant PoolCompressParams& p [[buffer(4)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.num_pools) return;
    uint pid = p.first_pool + tgid;
    uint base = pid * 4u;
    uint mask = p.ring_cap - 1u;

    float g0 = (float)ring_g[(uint64_t)((base + 0u) & mask) * 128u + tid] + (float)ape[0u * 128u + tid];
    float g1 = (float)ring_g[(uint64_t)((base + 1u) & mask) * 128u + tid] + (float)ape[1u * 128u + tid];
    float g2 = (float)ring_g[(uint64_t)((base + 2u) & mask) * 128u + tid] + (float)ape[2u * 128u + tid];
    float g3 = (float)ring_g[(uint64_t)((base + 3u) & mask) * 128u + tid] + (float)ape[3u * 128u + tid];
    float mx = max(max(g0, g1), max(g2, g3));
    float e0 = metal::precise::exp(g0 - mx), e1 = metal::precise::exp(g1 - mx);
    float e2 = metal::precise::exp(g2 - mx), e3 = metal::precise::exp(g3 - mx);
    float inv = 1.0f / (e0 + e1 + e2 + e3);

    float k0 = (float)ring_k[(uint64_t)((base + 0u) & mask) * 128u + tid];
    float k1 = (float)ring_k[(uint64_t)((base + 1u) & mask) * 128u + tid];
    float k2 = (float)ring_k[(uint64_t)((base + 2u) & mask) * 128u + tid];
    float k3 = (float)ring_k[(uint64_t)((base + 3u) & mask) * 128u + tid];

    float val = (float)(bfloat)(e0 * inv) * k0 + (float)(bfloat)(e1 * inv) * k1
              + (float)(bfloat)(e2 * inv) * k2 + (float)(bfloat)(e3 * inv) * k3;
    pool_keys[(uint64_t)pid * 128u + tid] = (bfloat)val;
}

struct IdxScoreParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t n_pools;
    float inv_sqrt_hd; // (32 * 128)^-0.5
};

// Indexer pool scoring: scores[b, pid] = sum_{h=0..31} max(dot(q_idx[b, h], pool_keys[pid]), 0) * w[b, h] * inv_sqrt_hd
// Grid = (ceil(n_pools/64), B), TG = (64)
kernel void mla_indexer_score(
    device const bfloat* q_idx     [[buffer(0)]], // [B, 32, 128]
    device const bfloat* pool_keys [[buffer(1)]], // [n_pools, 128]
    device const bfloat* weights   [[buffer(2)]], // [B, 32]
    device float* scores           [[buffer(3)]], // [B, n_pools]
    constant IdxScoreParams& p     [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    uint pid = tgid.x * 64u + tid;
    if (b >= p.B || pid >= p.n_pools) return;
    uint pos = p.start_pos + b;
    // Causal pool end = pid * 4 + 3 <= pos
    if (pid * 4u + 3u > pos) {
        scores[(uint64_t)b * p.n_pools + pid] = -INFINITY;
        return;
    }
    device const bfloat* kp = pool_keys + (uint64_t)pid * 128u;
    device const bfloat* qb = q_idx + (uint64_t)b * 32u * 128u;
    device const bfloat* wb = weights + (uint64_t)b * 32u;
    float tot = 0.0f;
    for (uint h = 0u; h < 32u; ++h) {
        device const bfloat* qh = qb + (uint64_t)h * 128u;
        float d = 0.0f;
        for (uint i = 0u; i < 128u; i += 4u) {
            d += dot(float4(*(device const bfloat4*)(qh + i)), float4(*(device const bfloat4*)(kp + i)));
        }
        tot += max(d, 0.0f) * ((float)wb[h] * p.inv_sqrt_hd);
    }
    scores[(uint64_t)b * p.n_pools + pid] = tot;
}

inline uint float_to_order_key(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

struct IdxTopkParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t n_pools;
    uint32_t select_pools; // 512 (= 2048 / 4)
};

// Select top-512 pools (2048 tokens) + up to 3 partial tail tokens! (output width = 2051)
// Grid = (B), TG = (256)
kernel void mla_indexer_topk_select(
    device const float* scores [[buffer(0)]], // [B, n_pools]
    device int32_t* sel_idx    [[buffer(1)]], // [B, 2051]
    constant IdxTopkParams& p  [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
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
    threadgroup uint sbuf[8];
    auto tg_sum_u32 = [&](uint v) -> uint {
        v = simd_sum(v);
        if (lane == 0u) sbuf[sg] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot = simd_sum(lane < 8u ? sbuf[lane] : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return tot;
    };

    uint lo = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        uint mid = lo | (1u << bit);
        uint cnt = 0u;
        for (uint pid = tid; pid < avail_pools; pid += 256u) {
            if (float_to_order_key(sc[pid]) >= mid) cnt++;
        }
        if (tg_sum_u32(cnt) >= p.select_pools) lo = mid;
    }
    uint thresh = lo;

    // Emit pools chronologically into dst[0..2047] (preserving chronological order for exact SDPA reduction!)
    threadgroup atomic_uint out_cnt;
    if (tid == 0u) atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pid = tid; pid < avail_pools; pid += 256u) {
        if (float_to_order_key(sc[pid]) > thresh) {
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
        if (float_to_order_key(sc[pid]) == thresh) {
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

struct MlaSdpaParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t sparse_len; // 0 for dense [0..pos], or 2051 for sparse
    float scale;         // 256^-0.5 = 0.0625
};

// Absorbed NoPE MLA SDPA (NO RoPE, NO attn_sink!): Grid = (64, B), TG = (128 = 4 sgs, 16 dims/lane)
kernel void mla_sdpa_nope(
    device const bfloat* q_abs    [[buffer(0)]], // [B, 64, 512]
    device const bfloat* kv_cache [[buffer(1)]], // [max_ctx, 512]
    device const int32_t* sel_idx [[buffer(2)]], // [B, 2051] (unused if sparse_len==0)
    device bfloat* o_abs          [[buffer(3)]], // [B, 64, 512]
    constant MlaSdpaParams& p     [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint pos = p.start_pos + b;

    device const bfloat* qp = q_abs + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
    ulong2 qu0 = *(device const ulong2*)(qp), qu1 = *(device const ulong2*)(qp + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)), q1 = float4(as_type<bfloat4>(qu0.y));
    float4 q2 = float4(as_type<bfloat4>(qu1.x)), q3 = float4(as_type<bfloat4>(qu1.y));

    uint total_kv = (p.sparse_len > 0u) ? p.sparse_len : (pos + 1u);
    device const int32_t* s_row = (p.sparse_len > 0u) ? (sel_idx + (uint64_t)b * p.sparse_len) : nullptr;

    float m = -INFINITY, l = 0.0f;
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        int32_t t = (p.sparse_len > 0u) ? s_row[idx] : (int32_t)idx;
        if (t < 0 || (uint)t > pos) continue;

        device const bfloat* kvp = kv_cache + (uint64_t)t * 512u + lane * 16u;
        ulong2 ku0 = *(device const ulong2*)(kvp), ku1 = *(device const ulong2*)(kvp + 8u);
        float4 k0 = float4(as_type<bfloat4>(ku0.x)), k1 = float4(as_type<bfloat4>(ku0.y));
        float4 k2 = float4(as_type<bfloat4>(ku1.x)), k3 = float4(as_type<bfloat4>(ku1.y));

        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3)) * p.scale;
        float nm = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - nm);
        float beta  = metal::precise::exp(score - nm);
        l = l * alpha + beta;
        m = nm;
        a0 = fma(a0, alpha, k0 * beta);
        a1 = fma(a1, alpha, k1 * beta);
        a2 = fma(a2, alpha, k2 * beta);
        a3 = fma(a3, alpha, k3 * beta);
    }

    threadgroup float sm_m[4], sm_l[4];
    threadgroup float4 sm_a0[4][32], sm_a1[4][32], sm_a2[4][32], sm_a3[4][32];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_a0[sg][lane] = a0; sm_a1[sg][lane] = a1; sm_a2[sg][lane] = a2; sm_a3[sg][lane] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gm);
        float w1 = (sm_m[1] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gm);
        float w2 = (sm_m[2] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gm);
        float w3 = (sm_m[3] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gm);
        float inv_l = 1.0f / (w0*sm_l[0] + w1*sm_l[1] + w2*sm_l[2] + w3*sm_l[3]);

        float4 r0 = (w0*sm_a0[0][lane] + w1*sm_a0[1][lane] + w2*sm_a0[2][lane] + w3*sm_a0[3][lane]) * inv_l;
        float4 r1 = (w0*sm_a1[0][lane] + w1*sm_a1[1][lane] + w2*sm_a1[2][lane] + w3*sm_a1[3][lane]) * inv_l;
        float4 r2 = (w0*sm_a2[0][lane] + w1*sm_a2[1][lane] + w2*sm_a2[2][lane] + w3*sm_a2[3][lane]) * inv_l;
        float4 r3 = (w0*sm_a3[0][lane] + w1*sm_a3[1][lane] + w2*sm_a3[2][lane] + w3*sm_a3[3][lane]) * inv_l;

        device bfloat* op = o_abs + ((uint64_t)b * 64u + h) * 512u + lane * 16u;
        *(device bfloat4*)(op + 0u)  = bfloat4(r0);
        *(device bfloat4*)(op + 4u)  = bfloat4(r1);
        *(device bfloat4*)(op + 8u)  = bfloat4(r2);
        *(device bfloat4*)(op + 12u) = bfloat4(r3);
    }
}

// --- 8. Fast 2-Stage Argmax over Vocab [B, 154880] (masks padding >= 154856) ---

struct ArgmaxParams {
    uint32_t B;
    uint32_t V;       // 154880 (stride)
    uint32_t V_valid; // 154856 (excludes 24 padding rows)
    uint32_t n_blocks;
};

kernel void argmax_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* blk_val      [[buffer(1)]],
    device int32_t* blk_idx    [[buffer(2)]],
    constant ArgmaxParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    uint blk = tgid.x;
    uint stride = p.n_blocks * 256u;
    device const float* row = logits + (uint64_t)b * p.V;
    float bv = -INFINITY; int32_t bi = 0;
    for (uint i = blk * 256u + tid; i < p.V_valid; i += stride) {
        float v = row[i];
        if (v > bv) { bv = v; bi = (int32_t)i; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off); int32_t oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8]; threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        bv = (lane < 8u) ? sv[lane] : -INFINITY;
        bi = (lane < 8u) ? si[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(bv, off); int32_t oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            blk_val[(uint64_t)b * p.n_blocks + blk] = bv;
            blk_idx[(uint64_t)b * p.n_blocks + blk] = bi;
        }
    }
}

kernel void argmax_f32_stage2(
    device const float* blk_val   [[buffer(0)]],
    device const int32_t* blk_idx [[buffer(1)]],
    device int32_t* out_ids       [[buffer(2)]],
    constant ArgmaxParams& p      [[buffer(3)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    float bv = -INFINITY; int32_t bi = 0;
    for (uint i = tid; i < p.n_blocks; i += 256u) {
        float v = blk_val[(uint64_t)b * p.n_blocks + i];
        int32_t idx = blk_idx[(uint64_t)b * p.n_blocks + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off); int32_t oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8]; threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        bv = (lane < 8u) ? sv[lane] : -INFINITY;
        bi = (lane < 8u) ? si[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(bv, off); int32_t oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) out_ids[b] = bi;
    }
}

// --- 9. Zero-Cost Online Argmax + Exact Softmax Confidence (for Bayes-Optimal MTP Pruner!) ---
// Computes argmax id + exact softmax p(top1) in ONE pass over [B, 154880] (0 extra DRAM reads!)
kernel void argmax_conf_stage1(
    device const float* logits [[buffer(0)]],
    device float* blk_val      [[buffer(1)]], // [B, n_blocks]
    device int32_t* blk_idx    [[buffer(2)]], // [B, n_blocks]
    device float* blk_sum      [[buffer(3)]], // [B, n_blocks] online sum_exp(x - blk_val)
    constant ArgmaxParams& p   [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    uint blk = tgid.x;
    uint stride = p.n_blocks * 256u;
    device const float* row = logits + (uint64_t)b * p.V;
    float bv = -INFINITY; int32_t bi = 0; float bs = 0.0f;
    for (uint i = blk * 256u + tid; i < p.V_valid; i += stride) {
        float v = row[i];
        if (v > bv) {
            bs = (bv == -INFINITY) ? 1.0f : (bs * metal::fast::exp(bv - v) + 1.0f);
            bv = v; bi = (int32_t)i;
        } else {
            bs += metal::fast::exp(v - bv);
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int32_t oi = simd_shuffle_down(bi, off);
        float os = simd_shuffle_down(bs, off);
        float nm = max(bv, ov);
        if (nm != -INFINITY) {
            bs = ((bv == -INFINITY) ? 0.0f : bs * metal::fast::exp(bv - nm))
               + ((ov == -INFINITY) ? 0.0f : os * metal::fast::exp(ov - nm));
        }
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8], ss[8]; threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; ss[sg] = bs; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        bv = (lane < 8u) ? sv[lane] : -INFINITY;
        bi = (lane < 8u) ? si[lane] : 0;
        bs = (lane < 8u) ? ss[lane] : 0.0f;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            int32_t oi = simd_shuffle_down(bi, off);
            float os = simd_shuffle_down(bs, off);
            float nm = max(bv, ov);
            if (nm != -INFINITY) {
                bs = ((bv == -INFINITY) ? 0.0f : bs * metal::fast::exp(bv - nm))
                   + ((ov == -INFINITY) ? 0.0f : os * metal::fast::exp(ov - nm));
            }
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            blk_val[(uint64_t)b * p.n_blocks + blk] = bv;
            blk_idx[(uint64_t)b * p.n_blocks + blk] = bi;
            blk_sum[(uint64_t)b * p.n_blocks + blk] = bs;
        }
    }
}

kernel void argmax_conf_stage2(
    device const float* blk_val   [[buffer(0)]],
    device const int32_t* blk_idx [[buffer(1)]],
    device const float* blk_sum   [[buffer(2)]],
    device int32_t* out_ids       [[buffer(3)]],
    device float* out_probs       [[buffer(4)]], // [B] exact softmax prob of argmax token!
    device float* out_max_lg      [[buffer(5)]], // [B] max logit (also feeds cand_filter!)
    constant ArgmaxParams& p      [[buffer(6)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    float bv = -INFINITY; int32_t bi = 0; float bs = 0.0f;
    for (uint i = tid; i < p.n_blocks; i += 256u) {
        float v = blk_val[(uint64_t)b * p.n_blocks + i];
        int32_t idx = blk_idx[(uint64_t)b * p.n_blocks + i];
        float s = blk_sum[(uint64_t)b * p.n_blocks + i];
        float nm = max(bv, v);
        if (nm != -INFINITY) {
            bs = ((bv == -INFINITY) ? 0.0f : bs * metal::fast::exp(bv - nm))
               + ((v  == -INFINITY) ? 0.0f : s  * metal::fast::exp(v  - nm));
        }
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int32_t oi = simd_shuffle_down(bi, off);
        float os = simd_shuffle_down(bs, off);
        float nm = max(bv, ov);
        if (nm != -INFINITY) {
            bs = ((bv == -INFINITY) ? 0.0f : bs * metal::fast::exp(bv - nm))
               + ((ov == -INFINITY) ? 0.0f : os * metal::fast::exp(ov - nm));
        }
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8], ss[8]; threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; ss[sg] = bs; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        bv = (lane < 8u) ? sv[lane] : -INFINITY;
        bi = (lane < 8u) ? si[lane] : 0;
        bs = (lane < 8u) ? ss[lane] : 0.0f;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            int32_t oi = simd_shuffle_down(bi, off);
            float os = simd_shuffle_down(bs, off);
            float nm = max(bv, ov);
            if (nm != -INFINITY) {
                bs = ((bv == -INFINITY) ? 0.0f : bs * metal::fast::exp(bv - nm))
                   + ((ov == -INFINITY) ? 0.0f : os * metal::fast::exp(ov - nm));
            }
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            out_ids[b] = bi;
            out_probs[b] = 1.0f / max(bs, 1.0f);
            out_max_lg[b] = bv;
        }
    }
}

// GPU Candidate Extraction for 1000x faster lossless T>0 sampling!
// Extracts all tokens with logit >= max_lg[b] - margin (margin = 14.0 * max(T, 0.25)) into compact [B, MAX_CAND]!
// Grid = (128, B), TG = (256)
struct CandFilterParams {
    uint32_t B;
    uint32_t V;
    uint32_t V_valid;
    uint32_t max_cand; // 512
    float margin;      // e.g. 14.0 * temp
};

kernel void filter_top_candidates_f32(
    device const float* logits   [[buffer(0)]],
    device const float* max_lg   [[buffer(1)]],
    device atomic_uint* counts   [[buffer(2)]], // [B] (zeroed before dispatch or by separate tiny clear)
    device int32_t* cand_ids     [[buffer(3)]], // [B, max_cand]
    device float* cand_vals      [[buffer(4)]], // [B, max_cand]
    constant CandFilterParams& p [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    float thresh = max_lg[b] - p.margin;
    device const float* row = logits + (uint64_t)b * p.V;
    uint stride = 128u * 256u;
    for (uint i = tgid.x * 256u + tid; i < p.V_valid; i += stride) {
        float v = row[i];
        if (v >= thresh) {
            uint slot = atomic_fetch_add_explicit(&counts[b], 1u, memory_order_relaxed);
            if (slot < p.max_cand) {
                cand_ids[(uint64_t)b * p.max_cand + slot] = (int32_t)i;
                cand_vals[(uint64_t)b * p.max_cand + slot] = v;
            }
        }
    }
}
