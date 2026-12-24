#include <metal_stdlib>
#include "common.metal"
using namespace metal;

// ============================================================================
// GLM-5.3-Flash Move 37 Round 6: Zero-Blit Single-Dispatch 3D Ragged Batch
// KDA + MLA + Rollback Kernels (100% Bit-Exact to Single-Slot Kernels!)
//
// Eliminates on c32:
//   - 5,440 mm_enc_copy_buf BLIT copies -> 0!
//   - 2,176 per-slot KDA dispatches     -> 68!
//   - 2,176 per-slot Rollback dispatches -> 2!
//   - 1,056 per-slot MLA dispatches     -> 33!
// ============================================================================

struct KdaSlotDescR6 {
    device const bfloat* conv_in;
    device bfloat*       conv_out;
    device const float*  state_in;
    device float*        state_out;
    device bfloat*       cap_qkv;
    device bfloat*       cap_q;
    device bfloat*       cap_k;
    device bfloat*       cap_v;
    device bfloat*       cap_a;
    device bfloat*       cap_b;
    uint32_t             tok_off;
    uint32_t             k_len;
    uint32_t             cap_rows;
    uint32_t             _pad;
};

struct KdaBatchConvR6Params {
    uint32_t n_slots;
    uint32_t D;
    uint32_t head_dim;
    uint32_t capture_verify;
    float    eps;
    float    q_scale;
};

// Grid = (KDA_HEADS=64, 3, n_slots), TG = (128)
kernel void kda_conv1d_batch_ragged_r6(
    device bfloat* q_buf                  [[buffer(0)]], // [B_tot, 8192]
    device bfloat* k_buf                  [[buffer(1)]], // [B_tot, 8192]
    device bfloat* v_buf                  [[buffer(2)]], // [B_tot, 8192]
    device const bfloat* q_cw             [[buffer(3)]], // [8192, 4]
    device const bfloat* k_cw             [[buffer(4)]], // [8192, 4]
    device const bfloat* v_cw             [[buffer(5)]], // [8192, 4]
    device const KdaSlotDescR6* descs     [[buffer(6)]], // [n_slots]
    constant KdaBatchConvR6Params& p      [[buffer(7)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    const uint h    = tgid.x;
    const uint kind = tgid.y; // 0=q, 1=k, 2=v
    const uint si   = tgid.z;
    if (si >= p.n_slots) return;
    const KdaSlotDescR6 d = descs[si];
    if (d.k_len == 0u) return;

    const uint ch = h * p.head_dim + tid;
    const uint64_t tok_base = (uint64_t)d.tok_off * p.D;
    device bfloat* io_buf = ((kind == 0u) ? q_buf : ((kind == 1u) ? k_buf : v_buf)) + tok_base;
    device bfloat* obuf = (p.capture_verify != 0u)
        ? ((kind == 0u) ? d.cap_q : ((kind == 1u) ? d.cap_k : d.cap_v))
        : io_buf;
    device bfloat* raw_dst = (p.capture_verify != 0u)
        ? (d.cap_qkv + (uint64_t)kind * (uint64_t)d.cap_rows * p.D)
        : nullptr;

    device const bfloat* cw = ((kind == 0u) ? q_cw : ((kind == 1u) ? k_cw : v_cw)) + (uint64_t)ch * 4u;
    const float w0 = (float)cw[0], w1 = (float)cw[1], w2 = (float)cw[2], w3 = (float)cw[3];

    device const bfloat* sin_p = d.conv_in + (uint64_t)kind * 3u * p.D;
    float s0 = (float)sin_p[0u * p.D + ch];
    float s1 = (float)sin_p[1u * p.D + ch];
    float s2 = (float)sin_p[2u * p.D + ch];

    threadgroup float sbuf[4];

    for (uint t = 0u; t < d.k_len; ++t) {
        const uint64_t off = (uint64_t)t * p.D + ch;
        const bfloat x_bf = io_buf[off];
        if (p.capture_verify != 0u) raw_dst[off] = x_bf;
        const float x = (float)x_bf;
        const float c_val = silu_f32((float)(bfloat)(s0 * w0 + s1 * w1 + s2 * w2 + x * w3));
        s0 = s1; s1 = s2; s2 = x;

        if (kind < 2u) {
            const float c_bf = (float)(bfloat)c_val;
            const float ss = block_sum<128>(c_bf * c_bf, sbuf, lane, sg);
            float inv = rsqrt(ss + p.eps);
            if (kind == 0u) inv *= p.q_scale;
            obuf[off] = (bfloat)(c_bf * inv);
        } else {
            obuf[off] = (bfloat)c_val;
        }
    }

    device bfloat* sout_p = d.conv_out + (uint64_t)kind * 3u * p.D;
    sout_p[0u * p.D + ch] = (bfloat)s0;
    sout_p[1u * p.D + ch] = (bfloat)s1;
    sout_p[2u * p.D + ch] = (bfloat)s2;
}

struct KdaBatchDeltaR6Params {
    uint32_t n_slots;
    uint32_t H;
    uint32_t D;
    uint32_t capture_verify;
    float    lower_bound;
};

// Grid = (KDA_HD/4=32, KDA_HEADS=64, n_slots), TG = (128)
kernel void kda_delta_batch_ragged_r6(
    device const bfloat* Q_all            [[buffer(0)]], // [B_tot, 64, 128]
    device const bfloat* K_all            [[buffer(1)]],
    device const bfloat* V_all            [[buffer(2)]],
    device const bfloat* A_all            [[buffer(3)]], // [B_tot, 64, 128]
    device const bfloat* B_all            [[buffer(4)]], // [B_tot, 64]
    device const bfloat* A_log            [[buffer(5)]], // [64]
    device const bfloat* dt_b             [[buffer(6)]], // [64, 128]
    device bfloat*       Y_all            [[buffer(7)]], // [B_tot, 64, 128]
    device const KdaSlotDescR6* descs     [[buffer(8)]], // [n_slots]
    constant KdaBatchDeltaR6Params& p     [[buffer(9)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    const uint dv = tgid.x * 4u + sg;
    const uint h  = tgid.y;
    const uint si = tgid.z;
    if (dv >= p.D || h >= p.H || si >= p.n_slots) return;
    const KdaSlotDescR6 d = descs[si];
    if (d.k_len == 0u) return;

    const uint dk0 = lane * 4u;
    const uint64_t st_off = ((uint64_t)h * p.D + dv) * p.D + dk0;
    float4 st = *(device const float4*)(d.state_in + st_off);

    const float exp_A = metal::precise::exp((float)A_log[h]);
    const float4 dt4 = float4(*(device const bfloat4*)(dt_b + (uint64_t)h * p.D + dk0));

    const uint64_t hd_stride = (uint64_t)p.H * p.D;
    const uint64_t h_off = (uint64_t)h * p.D;
    const uint64_t tok_base = (uint64_t)d.tok_off * hd_stride;

    device const bfloat* Q = (p.capture_verify != 0u) ? d.cap_q : (Q_all + tok_base);
    device const bfloat* K = (p.capture_verify != 0u) ? d.cap_k : (K_all + tok_base);
    device const bfloat* V = (p.capture_verify != 0u) ? d.cap_v : (V_all + tok_base);
    device const bfloat* A = A_all + tok_base;
    device const bfloat* B_in = B_all + (uint64_t)d.tok_off * p.H;
    device bfloat* Y_out = Y_all + tok_base;

    for (uint t = 0u; t < d.k_len; ++t) {
        const uint64_t tok_h = (uint64_t)t * hd_stride + h_off;
        const float4 qv = float4(*(device const bfloat4*)(Q + tok_h + dk0));
        const float4 kv = float4(*(device const bfloat4*)(K + tok_h + dk0));
        const bfloat4 av_bf = *(device const bfloat4*)(A + tok_h + dk0);
        const float4 av = float4(av_bf);
        const float v_dv = (float)V[tok_h + dv];
        const bfloat b_bf = B_in[(uint64_t)t * p.H + h];
        const float beta = sigmoid_f32((float)b_bf);

        if (p.capture_verify != 0u && dv == 0u) {
            *(device bfloat4*)(d.cap_a + tok_h + dk0) = av_bf;
            if (lane == 0u) d.cap_b[(uint64_t)t * p.H + h] = b_bf;
        }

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
        const float out = simd_sum(dot(st, qv));
        if (lane == 0u) Y_out[tok_h + dv] = (bfloat)out;
    }

    *(device float4*)(d.state_out + st_off) = st;
}

// ---- Single-Dispatch Multi-Slot x 34-Layer KDA Rollback Replay ----
struct KdaRollbackDescR6 {
    device const bfloat* q_cw;
    device const bfloat* k_cw;
    device const bfloat* v_cw;
    device const bfloat* a_log;
    device const bfloat* dt_b;
    device const bfloat* conv_in;
    device bfloat*       conv_out;
    device const float*  state_in;
    device float*        state_out;
    device const bfloat* cap_qkv;
    device bfloat*       cap_q;
    device bfloat*       cap_k;
    device bfloat*       cap_v;
    device const bfloat* cap_a;
    device const bfloat* cap_b;
    uint32_t             km;
    uint32_t             cap_rows;
};

struct KdaRollbackR6Params {
    uint32_t n_items;
    uint32_t H;
    uint32_t D;
    uint32_t head_dim;
    float    eps;
    float    q_scale;
    float    lower_bound;
};

// Grid = (64, 3, n_items), TG = (128)
kernel void kda_rollback_conv_r6(
    device const KdaRollbackDescR6* descs [[buffer(0)]],
    constant KdaRollbackR6Params& p       [[buffer(1)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    const uint h    = tgid.x;
    const uint kind = tgid.y;
    const uint idx  = tgid.z;
    if (idx >= p.n_items) return;
    const KdaRollbackDescR6 d = descs[idx];

    const uint ch = h * p.head_dim + tid;
    device const bfloat* ibuf = d.cap_qkv + (uint64_t)kind * (uint64_t)d.cap_rows * p.D;
    device bfloat*       obuf = (kind == 0u) ? d.cap_q : ((kind == 1u) ? d.cap_k : d.cap_v);
    device const bfloat* cw   = ((kind == 0u) ? d.q_cw : ((kind == 1u) ? d.k_cw : d.v_cw)) + (uint64_t)ch * 4u;
    const float w0 = (float)cw[0], w1 = (float)cw[1], w2 = (float)cw[2], w3 = (float)cw[3];

    device const bfloat* sin_p = d.conv_in + (uint64_t)kind * 3u * p.D;
    float s0 = (float)sin_p[0u * p.D + ch];
    float s1 = (float)sin_p[1u * p.D + ch];
    float s2 = (float)sin_p[2u * p.D + ch];

    threadgroup float sbuf[4];

    for (uint t = 0u; t < d.km; ++t) {
        const uint64_t off = (uint64_t)t * p.D + ch;
        const float x = (float)ibuf[off];
        const float c_val = silu_f32((float)(bfloat)(s0 * w0 + s1 * w1 + s2 * w2 + x * w3));
        s0 = s1; s1 = s2; s2 = x;

        if (kind < 2u) {
            const float c_bf = (float)(bfloat)c_val;
            const float ss = block_sum<128>(c_bf * c_bf, sbuf, lane, sg);
            float inv = rsqrt(ss + p.eps);
            if (kind == 0u) inv *= p.q_scale;
            obuf[off] = (bfloat)(c_bf * inv);
        } else {
            obuf[off] = (bfloat)c_val;
        }
    }

    device bfloat* sout_p = d.conv_out + (uint64_t)kind * 3u * p.D;
    sout_p[0u * p.D + ch] = (bfloat)s0;
    sout_p[1u * p.D + ch] = (bfloat)s1;
    sout_p[2u * p.D + ch] = (bfloat)s2;
}

// Grid = (32, 64, n_items), TG = (128)
kernel void kda_rollback_delta_r6(
    device const KdaRollbackDescR6* descs [[buffer(0)]],
    constant KdaRollbackR6Params& p       [[buffer(1)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    const uint dv  = tgid.x * 4u + sg;
    const uint h   = tgid.y;
    const uint idx = tgid.z;
    if (dv >= p.head_dim || h >= p.H || idx >= p.n_items) return;
    const KdaRollbackDescR6 d = descs[idx];

    const uint dk0 = lane * 4u;
    const uint64_t st_off = ((uint64_t)h * p.head_dim + dv) * p.head_dim + dk0;
    float4 st = *(device const float4*)(d.state_in + st_off);

    const float exp_A = metal::precise::exp((float)d.a_log[h]);
    const float4 dt4 = float4(*(device const bfloat4*)(d.dt_b + (uint64_t)h * p.head_dim + dk0));

    const uint64_t hd_stride = (uint64_t)p.H * p.head_dim;
    const uint64_t h_off = (uint64_t)h * p.head_dim;

    for (uint t = 0u; t < d.km; ++t) {
        const uint64_t tok_h = (uint64_t)t * hd_stride + h_off;
        const float4 kv = float4(*(device const bfloat4*)(d.cap_k + tok_h + dk0));
        const float4 av = float4(*(device const bfloat4*)(d.cap_a + tok_h + dk0));
        const float v_dv = (float)d.cap_v[tok_h + dv];
        const float beta = sigmoid_f32((float)d.cap_b[(uint64_t)t * p.H + h]);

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
    }

    *(device float4*)(d.state_out + st_off) = st;
}

// ---- Single-Dispatch 3D Ragged MLA KV Write + Indexer K Write + SDPA ----
struct MlaSlotDescR6 {
    device bfloat* kv_cache;
    device bfloat* ring_k;
    device bfloat* ring_g;
    uint32_t       tok_off;
    uint32_t       k_len;
    uint32_t       start_pos;
    uint32_t       sparse_len;
    uint32_t       _pad0;
    uint32_t       _pad1;
};

struct MlaBatchWriteR6Params {
    uint32_t n_slots;
    uint32_t ring_cap;
    float    eps;
};

// Grid = (max_k, n_slots, 1), TG = (256)
kernel void mla_kv_write_batch_r6(
    device const bfloat* kv_a_all         [[buffer(0)]],
    device const bfloat* nw               [[buffer(1)]],
    device const MlaSlotDescR6* descs     [[buffer(2)]],
    constant MlaBatchWriteR6Params& p     [[buffer(3)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    const uint b = tgid.x, si = tgid.y;
    if (si >= p.n_slots) return;
    const MlaSlotDescR6 d = descs[si];
    if (b >= d.k_len) return;

    device const bfloat* xp = kv_a_all + (uint64_t)(d.tok_off + b) * 512u;
    const uint i0 = tid * 2u;
    const float v0 = (float)xp[i0], v1 = (float)xp[i0 + 1u];
    threadgroup float sbuf[8];
    const float ss = block_sum<256>(v0 * v0 + v1 * v1, sbuf, lane, sg);
    const float inv = rsqrt(ss / 512.0f + p.eps);
    device bfloat* dst = d.kv_cache + (uint64_t)(d.start_pos + b) * 512u;
    dst[i0]      = (bfloat)(v0 * inv * (float)nw[i0]);
    dst[i0 + 1u] = (bfloat)(v1 * inv * (float)nw[i0 + 1u]);
}

// Grid = (max_k, n_slots, 1), TG = (128)
kernel void mla_idx_kw_batch_r6(
    device const bfloat* k_all            [[buffer(0)]],
    device const float*  g_all            [[buffer(1)]],
    device const bfloat* ln_w             [[buffer(2)]],
    device const bfloat* ln_b             [[buffer(3)]],
    device const MlaSlotDescR6* descs     [[buffer(4)]],
    constant MlaBatchWriteR6Params& p     [[buffer(5)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    const uint b = tgid.x, si = tgid.y;
    if (si >= p.n_slots) return;
    const MlaSlotDescR6 d = descs[si];
    if (b >= d.k_len) return;

    const uint64_t row = (uint64_t)(d.tok_off + b) * 128u + tid;
    const float x = (float)k_all[row];
    threadgroup float sbuf[4];
    const float mean = block_sum<128>(x, sbuf, lane, sg) / 128.0f;
    const float diff = x - mean;
    const float var  = block_sum<128>(diff * diff, sbuf, lane, sg) / 128.0f;
    const float y = diff * rsqrt(var + p.eps) * (float)ln_w[tid] + (float)ln_b[tid];

    const uint slot = (d.start_pos + b) & (p.ring_cap - 1u);
    d.ring_k[(uint64_t)slot * 128u + tid] = (bfloat)y;
    d.ring_g[(uint64_t)slot * 128u + tid] = (bfloat)g_all[row];
}

struct MlaBatchSdpaR6Params {
    uint32_t n_slots;
    uint32_t idx_out_w;
    float    scale;
};

// Grid = (64 heads, max_k, n_slots), TG = (128)
kernel void mla_sdpa_batch_r6(
    device const bfloat* q_abs_all        [[buffer(0)]],
    device const int32_t* sel_idx_all     [[buffer(1)]],
    device bfloat* o_abs_all              [[buffer(2)]],
    device const MlaSlotDescR6* descs     [[buffer(3)]],
    constant MlaBatchSdpaR6Params& p      [[buffer(4)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x, b = tgid.y, si = tgid.z;
    if (si >= p.n_slots) return;
    const MlaSlotDescR6 d = descs[si];
    if (b >= d.k_len) return;

    const uint pos = d.start_pos + b;
    constexpr float LOG2E = 1.44269504088896341f;
    const float sc2 = p.scale * LOG2E;

    const uint64_t gtok = (uint64_t)(d.tok_off + b);
    device const bfloat* qp = q_abs_all + (gtok * 64u + h) * 512u + lane * 16u;
    const ulong2 qu0 = *(device const ulong2*)(qp), qu1 = *(device const ulong2*)(qp + 8u);
    const float4 q0 = float4(as_type<bfloat4>(qu0.x)) * sc2, q1 = float4(as_type<bfloat4>(qu0.y)) * sc2;
    const float4 q2 = float4(as_type<bfloat4>(qu1.x)) * sc2, q3 = float4(as_type<bfloat4>(qu1.y)) * sc2;

    const uint total_kv = (d.sparse_len > 0u) ? d.sparse_len : (pos + 1u);
    device const int32_t* s_row = (d.sparse_len > 0u) ? (sel_idx_all + gtok * p.idx_out_w) : nullptr;

    float m = -INFINITY, l = 0.0f;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        const int32_t t = (d.sparse_len > 0u) ? s_row[idx] : (int32_t)idx;
        if (t < 0 || (uint)t > pos) continue;
        device const bfloat* kvp = d.kv_cache + (uint64_t)t * 512u + lane * 16u;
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
        device bfloat* op = o_abs_all + (gtok * 64u + h) * 512u + lane * 16u;
        *(device bfloat4*)(op +  0u) = bfloat4(r0);
        *(device bfloat4*)(op +  4u) = bfloat4(r1);
        *(device bfloat4*)(op +  8u) = bfloat4(r2);
        *(device bfloat4*)(op + 12u) = bfloat4(r3);
    }
}
