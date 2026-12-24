#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "engine.hpp"

extern "C" {

void* glm53_init(const char* model_dir, const char* metallib_path,
                 uint32_t max_ctx, int load_mtp, int load_vision, uint32_t n_slots) {
    auto* eng = new glm53::Glm53Engine();
    if (!eng->init(model_dir, metallib_path, max_ctx, load_mtp != 0, load_vision != 0, n_slots)) {
        delete eng;
        return nullptr;
    }
    return eng;
}

void glm53_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<glm53::Glm53Engine*>(handle);
}

int glm53_has_mtp(void* handle) {
    return handle ? (int)static_cast<glm53::Glm53Engine*>(handle)->has_mtp() : 0;
}

int glm53_has_vision(void* handle) {
    return handle ? (int)static_cast<glm53::Glm53Engine*>(handle)->has_vision() : 0;
}

uint32_t glm53_num_slots(void* handle) {
    return handle ? static_cast<glm53::Glm53Engine*>(handle)->num_slots() : 0u;
}

// Encode preprocessed image patches [N_patches, 1176] BF16 -> returns N_merged = (grid_h/2)*(grid_w/2)
uint32_t glm53_encode_vision(void* handle, const uint16_t* patches_bf16, uint32_t grid_h, uint32_t grid_w) {
    if (!handle || !patches_bf16) return 0u;
    return static_cast<glm53::Glm53Engine*>(handle)->encode_vision_image(patches_bf16, grid_h, grid_w);
}

// Prefill a slot; returns first sampled token and writes cached_tokens to *out_cached (if non-null)
int32_t glm53_prefill_slot(void* handle, uint32_t slot, const int32_t* prompt_ids, uint32_t prompt_len,
                           float temperature, float top_p, int32_t top_k, uint64_t seed,
                           int prime_mtp, int use_prefix_cache, int has_vision_img,
                           uint32_t* out_cached) {
    if (!handle || !prompt_ids || prompt_len == 0u) return -1;
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    std::vector<int32_t> ids(prompt_ids, prompt_ids + prompt_len);
    glm53::SampleParams sp{};
    sp.temperature = temperature;
    sp.top_p = top_p;
    sp.top_k = top_k;
    sp.seed = seed;
    auto res = eng->prefill_slot(slot, ids, sp, prime_mtp != 0, use_prefix_cache != 0, has_vision_img != 0);
    if (out_cached) *out_cached = res.cached_tokens;
    return res.first_token;
}

// Multi-slot cold burst prefill (1 weight sweep across n_slots <= 8 short uncached bursts!)
int32_t glm53_prefill_batch_cold(
    void* handle, const uint32_t* slots, const int32_t* flat_prompts, const uint32_t* lens,
    uint32_t n_slots, const float* temps, const float* top_ps, const int32_t* top_ks,
    const uint64_t* seeds, int prime_mtp, int32_t* first_toks_out
) {
    if (!handle || !slots || !flat_prompts || !lens || n_slots == 0u || n_slots > glm53::Glm53Engine::MAX_SLOTS) return -1;
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    const int32_t* ptrs[glm53::Glm53Engine::MAX_SLOTS];
    glm53::SampleParams sps[glm53::Glm53Engine::MAX_SLOTS];
    uint32_t off = 0u;
    for (uint32_t i = 0; i < n_slots; ++i) {
        ptrs[i] = flat_prompts + off;
        off += lens[i];
        sps[i].temperature = temps[i];
        sps[i].top_p = top_ps[i];
        sps[i].top_k = top_ks[i];
        sps[i].seed = seeds[i];
    }
    return eng->prefill_batch_cold(slots, ptrs, lens, n_slots, sps, prime_mtp != 0, first_toks_out) ? 0 : -2;
}

// Single-slot (`c1`) 100% lossless speculative step (MTP + PLD + Leviathan/Chen T>=0)
// Writes emitted tokens (1..max_depth+2) into out_tokens and returns count!
int32_t glm53_step_c1(void* handle, uint32_t slot, int32_t anchor, int max_depth,
                      int use_q4_head, int enable_pld, int32_t* out_tokens, int max_out) {
    if (!handle || !out_tokens || max_out <= 0) return 0;
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    std::vector<int32_t> emitted;
    emitted.reserve(8);
    eng->step_c1_spec(slot, anchor, max_depth, use_q4_head != 0, emitted, enable_pld != 0);
    int n = (int)std::min<size_t>(emitted.size(), (size_t)max_out);
    for (int i = 0; i < n; ++i) out_tokens[i] = emitted[(size_t)i];
    return n;
}

// Multi-slot (`c2..c4 + K=1`) batched MTP step (100% lossless greedy & Leviathan/Chen T>=0!)
void glm53_step_batch(void* handle, const uint32_t* slots, const int32_t* anchors, uint32_t n_slots,
                      int use_q4_head, int32_t* out_tok0, int32_t* out_tok1, int32_t* out_cnt) {
    if (!handle || !slots || !anchors || n_slots == 0u) return;
    static_cast<glm53::Glm53Engine*>(handle)->step_batch_k1_mtp(
        slots, anchors, n_slots, use_q4_head != 0, out_tok0, out_tok1, out_cnt);
}

// Multi-slot (`c2..c4 + K=0`) batched AR step (zero draft/rollback overhead!)
void glm53_step_batch_ar(void* handle, const uint32_t* slots, const int32_t* anchors, uint32_t n_slots,
                         int32_t* out_tok0, int32_t* out_tok1, int32_t* out_cnt) {
    if (!handle || !slots || !anchors || n_slots == 0u) return;
    static_cast<glm53::Glm53Engine*>(handle)->step_batch_ar(
        slots, anchors, n_slots, out_tok0, out_tok1, out_cnt);
}

// Multi-slot (`c2..c4 + K=2`) batched MTP step (greedy T=0.0, B_tot=3*n_slots<=12 in 1 NAX wave!)
void glm53_step_batch_k2(void* handle, const uint32_t* slots, const int32_t* anchors, uint32_t n_slots,
                         int use_q4_head, int32_t* out_toks_flat, int32_t* out_cnt) {
    if (!handle || !slots || !anchors || n_slots == 0u) return;
    static_cast<glm53::Glm53Engine*>(handle)->step_batch_k2_mtp(
        slots, anchors, n_slots, use_q4_head != 0, out_toks_flat, out_cnt);
}

void glm53_reset_slot(void* handle, uint32_t slot) {
    if (!handle) return;
    static_cast<glm53::Glm53Engine*>(handle)->reset_kv(slot);
}

void glm53_get_stats(void* handle, uint64_t* cycles, uint64_t* proposed, uint64_t* accepted,
                     uint64_t* emitted, uint64_t* pld_hits, double* draft_ms, double* verify_ms) {
    if (!handle) return;
    const auto& st = static_cast<glm53::Glm53Engine*>(handle)->mtp_stats();
    if (cycles)    *cycles    = st.cycles;
    if (proposed)  *proposed  = st.proposed;
    if (accepted)  *accepted  = st.accepted;
    if (emitted)   *emitted   = st.emitted;
    if (pld_hits)  *pld_hits  = st.pld_hits;
    if (draft_ms)  *draft_ms  = st.draft_ms;
    if (verify_ms) *verify_ms = st.verify_ms;
}

} // extern "C"
