#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_vision.metal — Native Metal 4.1 24-Layer ViT (Glm5NextVisionModel)
// Bidirectional NAX 64x64x64 FlashAttention, 2D RoPE + q/k RMSNorm,
// LayerNorm + exact GELU, and <image> embedding splice into hc_mult=4!
// ============================================================================

struct VisQkvParams {
    uint32_t N;    // num_patches (e.g. up to 32768)
    uint32_t H;    // 16 heads
    uint32_t D;    // 64 head_dim
    float eps;     // 1e-5
};

// Split QKV [N, 3, 16, 64] -> Q, K, V [16, N, 64] + RMSNorm(q, k) + 2D rotate_half RoPE!
// Grid = (16 heads, N patches), TG = (64 = 1 thread per head_dim!)
kernel void vision_qkv_norm_rope(
    device const bfloat* qkv    [[buffer(0)]], // [N, 3072] = [N, 3, 16, 64]
    device const bfloat* q_nw   [[buffer(1)]], // [64]
    device const bfloat* k_nw   [[buffer(2)]], // [64]
    device const float* cos_tbl [[buffer(3)]], // [N, 64]
    device const float* sin_tbl [[buffer(4)]], // [N, 64]
    device bfloat* Q_out        [[buffer(5)]], // [16, N, 64]
    device bfloat* K_out        [[buffer(6)]], // [16, N, 64]
    device bfloat* V_out        [[buffer(7)]], // [16, N, 64]
    constant VisQkvParams& p    [[buffer(8)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint n = tgid.y;
    if (h >= p.H || n >= p.N) return;

    uint64_t row_base = (uint64_t)n * 3072u;
    float qv = (float)qkv[row_base + (0u * 16u + h) * 64u + tid];
    float kv = (float)qkv[row_base + (1u * 16u + h) * 64u + tid];
    float vv = (float)qkv[row_base + (2u * 16u + h) * 64u + tid];

    threadgroup float sbuf[2];
    float qss = block_sum<64>(qv * qv, sbuf, lane, sg);
    float qn = (float)(bfloat)(qv * rsqrt(qss / 64.0f + p.eps) * (float)q_nw[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float kss = block_sum<64>(kv * kv, sbuf, lane, sg);
    float kn = (float)(bfloat)(kv * rsqrt(kss / 64.0f + p.eps) * (float)k_nw[tid]);

    threadgroup float sh_q[64];
    threadgroup float sh_k[64];
    sh_q[tid] = qn;
    sh_k[tid] = kn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact rotate_half: [-x[32..63], x[0..31]]
    uint mate = (tid < 32u) ? (tid + 32u) : (tid - 32u);
    float sign = (tid < 32u) ? -1.0f : 1.0f;
    float c = cos_tbl[(uint64_t)n * 64u + tid];
    float s = sin_tbl[(uint64_t)n * 64u + tid];

    float qr = qn * c + (sign * sh_q[mate]) * s;
    float kr = kn * c + (sign * sh_k[mate]) * s;

    uint64_t dst = ((uint64_t)h * p.N + n) * 64u + tid;
    Q_out[dst] = (bfloat)qr;
    K_out[dst] = (bfloat)kr;
    V_out[dst] = (bfloat)vv;
}

struct VisSdpaParams {
    uint32_t N;      // total patches in this image
    uint32_t H;      // 16
    float scale;     // 1 / sqrt(64) = 0.125
};

// NAX 32x64x64 Bidirectional FlashAttention for Vision Tower (smQ cached ONCE -> 16 KB TG mem, 2x occupancy, ZERO redundant Q reads!)
// Grid = (16 heads, ceil(N / 32)), TG = (128 = 4 simdgroups)
kernel void vision_sdpa_nax(
    device const bfloat* Q      [[buffer(0)]], // [16, N, 64]
    device bfloat* K            [[buffer(1)]], // [16, N, 64]
    device bfloat* V            [[buffer(2)]], // [16, N, 64]
    device bfloat* O            [[buffer(3)]], // [N, 16, 64] = [N, 1024] directly!
    constant VisSdpaParams& p   [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint h  = tgid.x;
    uint q0 = tgid.y * 32u;
    if (h >= p.H || q0 >= p.N) return;
    uint nq = min(32u, p.N - q0);

    device const bfloat* qh = Q + (uint64_t)h * p.N * 64u;
    device bfloat* kh = K + (uint64_t)h * p.N * 64u;
    device bfloat* vh = V + (uint64_t)h * p.N * 64u;

    // Cache 32 queries in threadgroup ONCE (4 KB!) + smS (8 KB) + smP (4 KB) = 16 KB total!
    threadgroup bfloat smQ[32][64];
    threadgroup float  smS[32][64];
    threadgroup bfloat smP[32][64];
    threadgroup float  row_m[32];
    threadgroup float  row_l[32];
    threadgroup float  row_alpha[32];

    // 128 threads load 32 * 64 BF16 = 2048 BF16 -> 16 BF16 (2x ulong2) per thread!
    {
        uint r = tid >> 2;             // 0..31
        uint c = (tid & 3u) * 16u;     // 0, 16, 32, 48
        if (r < nq) {
            device const bfloat* src = qh + (uint64_t)(q0 + r) * 64u + c;
            *(threadgroup ulong2*)&smQ[r][c]      = *(device const ulong2*)(src);
            *(threadgroup ulong2*)&smQ[r][c + 8u] = *(device const ulong2*)(src + 8u);
        } else {
            *(threadgroup ulong2*)&smQ[r][c]      = ulong2(0ull);
            *(threadgroup ulong2*)&smQ[r][c + 8u] = ulong2(0ull);
        }
    }
    if (tid < 32u) { row_m[tid] = -INFINITY; row_l[tid] = 0.0f; row_alpha[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[0][0], extents<int32_t, 64, 32>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());
    auto tK_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(kh, dextents<int32_t, 2>(64, (int32_t)p.N));
    auto tV_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(vh, dextents<int32_t, 2>(64, (int32_t)p.N));

    constexpr auto desc_qk = matmul2d_descriptor(32, 64, 64, false, true, false);
    constexpr auto desc_pv = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto mV0 = tV_all.slice(0, 0);
    auto cO = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
        auto mK = tK_all.slice(0, (int32_t)k0);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        op_qk.run(tQ, mK, cS);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint kc = (uint)idx[0], qr = (uint)idx[1];
            smS[qr][kc] = ((k0 + kc) < p.N) ? (cS[i] * p.scale) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4 simdgroups each process 8 rows (32 lanes * 2 cols = 64 cols!)
        for (uint rr = 0u; rr < 8u; ++rr) {
            uint qr = sg * 8u + rr;
            float s0 = smS[qr][lane * 2u];
            float s1 = smS[qr][lane * 2u + 1u];
            float bmax = simd_max(max(s0, s1));
            float old_m = row_m[qr];
            float new_m = max(old_m, bmax);
            float alpha = (old_m == -INFINITY) ? 0.0f : metal::fast::exp(old_m - new_m);
            float p0 = (s0 == -INFINITY) ? 0.0f : metal::fast::exp(s0 - new_m);
            float p1 = (s1 == -INFINITY) ? 0.0f : metal::fast::exp(s1 - new_m);
            float bsum = simd_sum(p0 + p1);
            if (lane == 0u) {
                row_alpha[qr] = alpha;
                row_l[qr] = row_l[qr] * alpha + bsum;
                row_m[qr] = new_m;
            }
            smP[qr][lane * 2u]      = (bfloat)p0;
            smP[qr][lane * 2u + 1u] = (bfloat)p1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) {
            uint qr = (uint)cO.get_multidimensional_index(i)[1];
            cO[i] *= row_alpha[qr];
        }
        auto mV = tV_all.slice(0, (int32_t)k0);
        op_pv.run(tP, mV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) {
        auto idx = cO.get_multidimensional_index(i);
        uint dc = (uint)idx[0], qr = (uint)idx[1];
        if (qr < nq) {
            float inv_l = 1.0f / max(row_l[qr], 1e-20f);
            O[((uint64_t)(q0 + qr) * p.H + h) * 64u + dc] = (bfloat)(cO[i] * inv_l);
        }
    }
}

// Exact erf-based GELU: 0.5 * x * (1 + erf(x / sqrt(2))) (matches mx.nn.gelu!)
inline float gelu_exact_f32(float x) {
    // Abramowitz & Stegun 7.1.26 erf approximation (< 1.5e-7 error, identical in BF16!)
    float z = x * 0.7071067811865475f;
    float ax = fabs(z);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erf_v = copysign(1.0f - poly * metal::precise::exp(-ax * ax), z);
    return 0.5f * x * (1.0f + erf_v);
}

struct VisLnParams {
    uint32_t B;
    uint32_t D;   // 4096
    float eps;    // 1e-5
};

// LayerNorm(4096, eps=1e-5) + exact GELU (in-place!) for VisionPatchMerger
// Grid = (B), TG = (256)
kernel void vision_layernorm_gelu(
    device bfloat* x        [[buffer(0)]], // [B, 4096]
    device const bfloat* w  [[buffer(1)]], // [4096]
    device const bfloat* bi [[buffer(2)]], // [4096]
    constant VisLnParams& p [[buffer(3)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint sg                 [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device bfloat* xb = x + (uint64_t)b * p.D;
    float sum = 0.0f, sum2 = 0.0f;
    for (uint i = tid * 4u; i < p.D; i += 1024u) {
        float4 v = float4(*(device const bfloat4*)(xb + i));
        sum  += v.x + v.y + v.z + v.w;
        sum2 += dot(v, v);
    }
    threadgroup float sbuf[8];
    float mean = block_sum<256>(sum, sbuf, lane, sg) / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = max(0.0f, block_sum<256>(sum2, sbuf, lane, sg) / float(p.D) - mean * mean);
    float inv = rsqrt(var + p.eps);

    for (uint i = tid * 4u; i < p.D; i += 1024u) {
        float4 v  = float4(*(device const bfloat4*)(xb + i));
        float4 wt = float4(*(device const bfloat4*)(w + i));
        float4 bv = float4(*(device const bfloat4*)(bi + i));
        float4 ln = (v - mean) * inv * wt + bv;
        float4 g = float4(
            gelu_exact_f32((float)(bfloat)ln.x),
            gelu_exact_f32((float)(bfloat)ln.y),
            gelu_exact_f32((float)(bfloat)ln.z),
            gelu_exact_f32((float)(bfloat)ln.w)
        );
        *(device bfloat4*)(xb + i) = bfloat4(g);
    }
}

struct EmbedSpliceParams {
    uint32_t B;
    uint32_t H;       // 4096
    uint32_t hc_mult; // 4
    int32_t  img_tok; // 154854 (<|image|>)
};

// Embed Q8 text tokens OR splice precomputed Vision embeddings at img_idx[b] >= 0, broadcast to hc_mult=4!
// Grid = (H/4 / 256 = 4, B), TG = (256)
kernel void embed_q8_splice_hc4(
    device const int32_t* tok_ids [[buffer(0)]], // [B]
    device const int32_t* img_idx [[buffer(1)]], // [B]: -1 = text token, >= 0 = index into img_emb!
    device const bfloat* img_emb  [[buffer(2)]], // [N_img, 4096]
    device const uchar* W         [[buffer(3)]], // [V, 4096]
    device const bfloat* S        [[buffer(4)]], // [V, 64]
    device const bfloat* Bi       [[buffer(5)]], // [V, 64]
    device bfloat* out            [[buffer(6)]], // [B, hc_mult, 4096]
    constant EmbedSpliceParams& p [[buffer(7)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint d = gid.x * 4u;
    uint b = gid.y;
    if (b >= p.B || d >= p.H) return;

    int32_t ii = img_idx[b];
    bfloat4 b4;
    if (ii >= 0) {
        b4 = *(device const bfloat4*)(img_emb + (uint64_t)ii * p.H + d);
    } else {
        uint tok = (uint)tok_ids[b];
        uint n_grp = p.H >> 6;
        uint g = d >> 6;
        uint32_t w4 = *(device const uint32_t*)(W + (uint64_t)tok * p.H + d);
        float sc = (float)S[(uint64_t)tok * n_grp + g];
        float bi = (float)Bi[(uint64_t)tok * n_grp + g];
        b4 = bfloat4(fma(unpack_q8_4(w4), sc, bi));
    }
    device bfloat* dst = out + (uint64_t)b * p.hc_mult * p.H + d;
    for (uint m = 0u; m < p.hc_mult; ++m) {
        *(device bfloat4*)(dst + (uint64_t)m * p.H) = b4;
    }
}
