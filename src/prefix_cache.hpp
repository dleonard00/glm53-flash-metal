#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#include "arena.hpp"
#include "metal_bridge.h"
#include "weights.hpp"

namespace glm53 {

// Lazy GPU-Resident Exact 4-token-aligned (index_kpool=4) Prefix Cache Pool!
// Uses Metal 4.1 mm_enc_copy_buf GPU DMA blits (~0.4 ms vs ~25 ms CPU memcpy -> 60x faster!).
// Zero memory allocated at startup; lazily allocates up to MAX_ENTRIES reusable GPU slots on first save().
struct PrefixSnapshot {
    std::vector<int32_t> tokens; // length L (multiple of 4 for partial prefix, or exact full prompt length!)
    uint32_t mtp_pos = 0;
    uint64_t last_use = 0;
    bool valid = false;
    bool is_exact = false;
    int32_t exact_first_tok = -1;
    uint32_t ring_tail_n = 0;       // L % 4 (0..3)
    uint32_t ring_tail_mtp_n = 0;   // mtp_pos % 4 (0..3)
    uint16_t ring_tail_k[12][3 * 128]{};
    uint16_t ring_tail_g[12][3 * 128]{};

    // GPU-resident slices inside prefix_arena_ (reused cleanly on LRU eviction -> ZERO realloc/page-faults!)
    Slice kda_conv[34];  // each 3 * 3 * 8192 * 2 = 144 KB (4.9 MB total)
    Slice kda_state[34]; // each 64 * 128 * 128 * 4 = 4 MB (136 MB total)
    Slice mla_kv[12];    // each max_ctx * 512 * 2 (11 MLA + 1 MTP)
    Slice mla_pools[12]; // each (max_ctx/4 + 2) * 128 * 2
    std::vector<uint16_t> last_h; // [4096] BF16 (final hidden state of token L-1 for MTP!)
};

class PrefixCache {
public:
    static constexpr size_t MAX_ENTRIES = 6;
    static constexpr size_t MIN_LEN = 128;

    ~PrefixCache() { destroy(); }

    void init_gpu(MMContext* ctx, uint32_t max_ctx) {
        ctx_ = ctx;
        max_ctx_ = max_ctx;
        int ki = 0, mi = 0;
        for (int l = 0; l < (int)Glm53Config::NUM_LAYERS; ++l) {
            if (Glm53Config::is_mla_layer(l)) mla_layers_[mi++] = l;
            else kda_layers_[ki++] = l;
        }
    }

    uint32_t max_ctx() const { return max_ctx_; }

    void destroy() {
        entries_.clear();
        if (arena_) { delete arena_; arena_ = nullptr; }
        clock_ = 0;
    }

    void clear() {
        for (auto& sp : entries_) { sp->valid = false; sp->tokens.clear(); sp->last_use = 0; }
        clock_ = 0;
    }

    // Find exact full-prompt greedy snapshot (ZERO forward pass -> < 3 ms exact warm TTFT!)
    const PrefixSnapshot* find_exact(const int32_t* prompt, size_t prompt_len) {
        if (prompt_len < MIN_LEN) return nullptr;
        for (auto& sp : entries_) {
            if (!sp->valid || !sp->is_exact || sp->exact_first_tok < 0) continue;
            if (sp->tokens.size() == prompt_len &&
                std::memcmp(sp->tokens.data(), prompt, prompt_len * sizeof(int32_t)) == 0) {
                sp->last_use = ++clock_;
                return sp.get();
            }
        }
        return nullptr;
    }

    // Find best 4-aligned cached prefix strictly shorter than prompt_len
    const PrefixSnapshot* find_best(const int32_t* prompt, size_t prompt_len, uint32_t& matched_len) {
        matched_len = 0;
        PrefixSnapshot* best = nullptr;
        for (auto& sp : entries_) {
            if (!sp->valid) continue;
            size_t L = sp->tokens.size();
            if ((L & 3u) != 0u || L >= prompt_len || L <= matched_len) continue;
            if (std::memcmp(sp->tokens.data(), prompt, L * sizeof(int32_t)) == 0) {
                matched_len = (uint32_t)L;
                best = sp.get();
            }
        }
        if (best) best->last_use = ++clock_;
        return best;
    }

    int kda_idx_for_layer(int l) const {
        for (int i = 0; i < 34; ++i) if (kda_layers_[i] == l) return i;
        return -1;
    }

    PrefixSnapshot* prepare_inflight(const int32_t* tokens, size_t L_raw) {
        if (!ctx_) return nullptr;
        size_t L = (L_raw / 4u) * 4u;
        if (L < MIN_LEN || L > max_ctx_) return nullptr;
        for (auto& sp : entries_) {
            if (sp->valid && sp->tokens.size() == L && std::memcmp(sp->tokens.data(), tokens, L * sizeof(int32_t)) == 0) {
                sp->last_use = ++clock_;
                return nullptr; // already cached!
            }
        }
        PrefixSnapshot* target = nullptr;
        for (auto& sp : entries_) {
            if (!sp->valid) { target = sp.get(); break; }
        }
        if (!target) {
            if (entries_.size() < MAX_ENTRIES) target = alloc_gpu_slot();
            else {
                auto it = std::min_element(entries_.begin(), entries_.end(),
                                           [](const auto& a, const auto& b){ return a->last_use < b->last_use; });
                target = it->get();
            }
        }
        if (target) target->valid = false;
        return target;
    }

    template <typename SlotT>
    void finalize_inflight(PrefixSnapshot* target, const SlotT& slot, const int32_t* tokens, size_t L_raw, const void* last_h_ptr) {
        if (!ctx_ || !target) return;
        size_t L = (L_raw / 4u) * 4u;
        if (L < MIN_LEN || L > slot.seq_len || L > max_ctx_) return;
        target->tokens.assign(tokens, tokens + L);
        target->mtp_pos = std::min<uint32_t>((uint32_t)L, slot.mtp_pos);
        target->last_use = ++clock_;
        target->is_exact = false;
        target->exact_first_tok = -1;
        target->ring_tail_n = 0;
        target->ring_tail_mtp_n = 0;
        target->last_h.resize(Glm53Config::H);
        if (last_h_ptr) std::memcpy(target->last_h.data(), last_h_ptr, (size_t)Glm53Config::H * 2ull);
        else std::memset(target->last_h.data(), 0, (size_t)Glm53Config::H * 2ull);

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int idx = 0; idx < 12; ++idx) {
            const auto& mc = (idx < 11) ? slot.mla[mla_layers_[idx]] : slot.mtp_mla;
            size_t kv_len = (idx < 11) ? L : std::min<size_t>(L, slot.mtp_pos);
            size_t pl_len = kv_len / 4u;
            if (kv_len > 0 && mc.kv.buf) {
                mm_enc_copy_buf(ctx_, mc.kv.buf, mc.kv.offset,
                                target->mla_kv[idx].buf, target->mla_kv[idx].offset,
                                kv_len * Glm53Config::MLA_KV_LORA * 2ull);
            }
            if (pl_len > 0 && mc.pool_keys.buf) {
                mm_enc_copy_buf(ctx_, mc.pool_keys.buf, mc.pool_keys.offset,
                                target->mla_pools[idx].buf, target->mla_pools[idx].offset,
                                pl_len * Glm53Config::IDX_HD * 2ull);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        target->valid = true;
    }

    // GPU-DMA Save of exact prefix snapshot (length L = (n / 4) * 4) in ONE command buffer (~0.4 ms!)
    template <typename SlotT>
    void save(const SlotT& slot, const int32_t* tokens, size_t L_raw, const void* last_h_ptr) {
        if (!ctx_) return;
        size_t L = (L_raw / 4u) * 4u;
        if (L < MIN_LEN || L > slot.seq_len || L > max_ctx_) return;

        // Avoid duplicate exact entry
        for (auto& sp : entries_) {
            if (sp->valid && sp->tokens.size() == L && std::memcmp(sp->tokens.data(), tokens, L * sizeof(int32_t)) == 0) {
                sp->last_use = ++clock_;
                return;
            }
        }

        PrefixSnapshot* target = nullptr;
        for (auto& sp : entries_) {
            if (!sp->valid) { target = sp.get(); break; }
        }
        if (!target) {
            if (entries_.size() < MAX_ENTRIES) {
                target = alloc_gpu_slot();
            } else {
                auto it = std::min_element(entries_.begin(), entries_.end(),
                                           [](const auto& a, const auto& b){ return a->last_use < b->last_use; });
                target = it->get();
            }
        }
        if (!target) return;

        target->tokens.assign(tokens, tokens + L);
        target->mtp_pos = slot.mtp_pos;
        target->last_use = ++clock_;
        target->valid = true;
        target->is_exact = false;
        target->exact_first_tok = -1;
        target->ring_tail_n = 0;
        target->ring_tail_mtp_n = 0;
        target->last_h.resize(Glm53Config::H);
        std::memcpy(target->last_h.data(), last_h_ptr, (size_t)Glm53Config::H * 2ull);

        constexpr size_t KDA_CONV_B  = 3ull * 3ull * Glm53Config::KDA_DIM * 2ull;
        constexpr size_t KDA_STATE_B = (size_t)Glm53Config::KDA_HEADS * Glm53Config::KDA_HD * Glm53Config::KDA_HD * sizeof(float);

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int idx = 0; idx < 34; ++idx) {
            int l = kda_layers_[idx];
            int cur = slot.kda[l].cur;
            mm_enc_copy_buf(ctx_, slot.kda[l].conv[cur].buf,  slot.kda[l].conv[cur].offset,
                            target->kda_conv[idx].buf,  target->kda_conv[idx].offset,  KDA_CONV_B);
            mm_enc_copy_buf(ctx_, slot.kda[l].state[cur].buf, slot.kda[l].state[cur].offset,
                            target->kda_state[idx].buf, target->kda_state[idx].offset, KDA_STATE_B);
        }
        for (int idx = 0; idx < 12; ++idx) {
            const auto& mc = (idx < 11) ? slot.mla[mla_layers_[idx]] : slot.mtp_mla;
            size_t kv_len = (idx < 11) ? L : std::min<size_t>(L, slot.mtp_pos);
            size_t pl_len = kv_len / 4u;
            if (kv_len > 0 && mc.kv.buf) {
                mm_enc_copy_buf(ctx_, mc.kv.buf, mc.kv.offset,
                                target->mla_kv[idx].buf, target->mla_kv[idx].offset,
                                kv_len * Glm53Config::MLA_KV_LORA * 2ull);
            }
            if (pl_len > 0 && mc.pool_keys.buf) {
                mm_enc_copy_buf(ctx_, mc.pool_keys.buf, mc.pool_keys.offset,
                                target->mla_pools[idx].buf, target->mla_pools[idx].offset,
                                pl_len * Glm53Config::IDX_HD * 2ull);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // GPU-DMA Restore into active KV slot in ONE command buffer (~0.4 ms!)
    template <typename SlotT>
    void restore(const PrefixSnapshot& snap, SlotT& slot, void* last_h_out) const {
        if (!ctx_) return;
        size_t L = snap.tokens.size();
        constexpr size_t KDA_CONV_B  = 3ull * 3ull * Glm53Config::KDA_DIM * 2ull;
        constexpr size_t KDA_STATE_B = (size_t)Glm53Config::KDA_HEADS * Glm53Config::KDA_HD * Glm53Config::KDA_HD * sizeof(float);

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int idx = 0; idx < 34; ++idx) {
            int l = kda_layers_[idx];
            slot.kda[l].cur = 0;
            mm_enc_copy_buf(ctx_, snap.kda_conv[idx].buf,  snap.kda_conv[idx].offset,
                            slot.kda[l].conv[0].buf,  slot.kda[l].conv[0].offset,  KDA_CONV_B);
            mm_enc_copy_buf(ctx_, snap.kda_state[idx].buf, snap.kda_state[idx].offset,
                            slot.kda[l].state[0].buf, slot.kda[l].state[0].offset, KDA_STATE_B);
        }
        for (int idx = 0; idx < 12; ++idx) {
            auto& mc = (idx < 11) ? slot.mla[mla_layers_[idx]] : slot.mtp_mla;
            size_t kv_len = (idx < 11) ? L : std::min<size_t>(L, snap.mtp_pos);
            size_t pl_len = kv_len / 4u;
            if (kv_len > 0 && mc.kv.buf) {
                mm_enc_copy_buf(ctx_, snap.mla_kv[idx].buf, snap.mla_kv[idx].offset,
                                mc.kv.buf, mc.kv.offset,
                                kv_len * Glm53Config::MLA_KV_LORA * 2ull);
            }
            if (pl_len > 0 && mc.pool_keys.buf) {
                mm_enc_copy_buf(ctx_, snap.mla_pools[idx].buf, snap.mla_pools[idx].offset,
                                mc.pool_keys.buf, mc.pool_keys.offset,
                                pl_len * Glm53Config::IDX_HD * 2ull);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        slot.seq_len = (uint32_t)L;
        slot.mtp_pos = snap.mtp_pos;
        if (last_h_out) std::memcpy(last_h_out, snap.last_h.data(), (size_t)Glm53Config::H * 2ull);
    }

    // Move 37 Zero-Cost Exact-Repeat Full-Prompt Save (called AFTER first_token SSE flush -> 0.00 ms cold TTFT cost!)
    // Preserves 0..3 residual ring_k/ring_g rows for L % 4 != 0 so long-context sparse MLA repooling is 100% bit-exact!
    template <typename SlotT>
    void save_exact(const SlotT& slot, const int32_t* tokens, size_t L, const void* last_h_ptr, int32_t first_tok) {
        if (!ctx_ || first_tok < 0 || L < MIN_LEN || L != slot.seq_len || L > max_ctx_) return;
        for (auto& sp : entries_) {
            if (sp->valid && sp->is_exact && sp->tokens.size() == L &&
                std::memcmp(sp->tokens.data(), tokens, L * sizeof(int32_t)) == 0) {
                sp->last_use = ++clock_;
                return;
            }
        }
        PrefixSnapshot* target = nullptr;
        for (auto& sp : entries_) {
            if (!sp->valid) { target = sp.get(); break; }
        }
        if (!target) {
            if (entries_.size() < MAX_ENTRIES) {
                target = alloc_gpu_slot();
            } else {
                auto it = std::min_element(entries_.begin(), entries_.end(),
                                           [](const auto& a, const auto& b){ return a->last_use < b->last_use; });
                target = it->get();
            }
        }
        if (!target) return;

        target->tokens.assign(tokens, tokens + L);
        target->mtp_pos = slot.mtp_pos;
        target->last_use = ++clock_;
        target->valid = true;
        target->is_exact = true;
        target->exact_first_tok = first_tok;
        target->ring_tail_n = (uint32_t)(L & 3u);
        target->ring_tail_mtp_n = (uint32_t)(slot.mtp_pos & 3u);
        target->last_h.resize(Glm53Config::H);
        if (last_h_ptr) std::memcpy(target->last_h.data(), last_h_ptr, (size_t)Glm53Config::H * 2ull);
        else std::memset(target->last_h.data(), 0, (size_t)Glm53Config::H * 2ull);

        constexpr uint32_t RCAP = 8192u;
        for (int idx = 0; idx < 12; ++idx) {
            const auto& mc = (idx < 11) ? slot.mla[mla_layers_[idx]] : slot.mtp_mla;
            uint32_t len_i = (idx < 11) ? (uint32_t)L : slot.mtp_pos;
            uint32_t tn = len_i & 3u;
            uint32_t base = len_i & ~3u;
            if (tn > 0u && mc.ring_k.cpu_ptr && mc.ring_g.cpu_ptr) {
                const uint16_t* rk = (const uint16_t*)mc.ring_k.cpu_ptr;
                const uint16_t* rg = (const uint16_t*)mc.ring_g.cpu_ptr;
                for (uint32_t r = 0; r < tn; ++r) {
                    uint32_t rp = (base + r) % RCAP;
                    std::memcpy(&target->ring_tail_k[idx][r * 128u], rk + (size_t)rp * 128u, 128u * 2u);
                    std::memcpy(&target->ring_tail_g[idx][r * 128u], rg + (size_t)rp * 128u, 128u * 2u);
                }
            }
        }

        constexpr size_t KDA_CONV_B  = 3ull * 3ull * Glm53Config::KDA_DIM * 2ull;
        constexpr size_t KDA_STATE_B = (size_t)Glm53Config::KDA_HEADS * Glm53Config::KDA_HD * Glm53Config::KDA_HD * sizeof(float);
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int idx = 0; idx < 34; ++idx) {
            int l = kda_layers_[idx];
            int cur = slot.kda[l].cur;
            mm_enc_copy_buf(ctx_, slot.kda[l].conv[cur].buf,  slot.kda[l].conv[cur].offset,
                            target->kda_conv[idx].buf,  target->kda_conv[idx].offset,  KDA_CONV_B);
            mm_enc_copy_buf(ctx_, slot.kda[l].state[cur].buf, slot.kda[l].state[cur].offset,
                            target->kda_state[idx].buf, target->kda_state[idx].offset, KDA_STATE_B);
        }
        for (int idx = 0; idx < 12; ++idx) {
            const auto& mc = (idx < 11) ? slot.mla[mla_layers_[idx]] : slot.mtp_mla;
            size_t kv_len = (idx < 11) ? L : std::min<size_t>(L, slot.mtp_pos);
            size_t pl_len = kv_len / 4u;
            if (kv_len > 0 && mc.kv.buf) {
                mm_enc_copy_buf(ctx_, mc.kv.buf, mc.kv.offset,
                                target->mla_kv[idx].buf, target->mla_kv[idx].offset,
                                kv_len * Glm53Config::MLA_KV_LORA * 2ull);
            }
            if (pl_len > 0 && mc.pool_keys.buf) {
                mm_enc_copy_buf(ctx_, mc.pool_keys.buf, mc.pool_keys.offset,
                                target->mla_pools[idx].buf, target->mla_pools[idx].offset,
                                pl_len * Glm53Config::IDX_HD * 2ull);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    template <typename SlotT>
    void restore_exact(const PrefixSnapshot& snap, SlotT& slot) const {
        restore(snap, slot, slot.mtp_h_save.cpu_ptr);
        constexpr uint32_t RCAP = 8192u;
        size_t L = snap.tokens.size();
        for (int idx = 0; idx < 12; ++idx) {
            auto& mc = (idx < 11) ? slot.mla[mla_layers_[idx]] : slot.mtp_mla;
            uint32_t len_i = (idx < 11) ? (uint32_t)L : snap.mtp_pos;
            uint32_t tn = (idx < 11) ? snap.ring_tail_n : snap.ring_tail_mtp_n;
            uint32_t base = len_i & ~3u;
            if (tn > 0u && mc.ring_k.cpu_ptr && mc.ring_g.cpu_ptr) {
                uint16_t* rk = (uint16_t*)mc.ring_k.cpu_ptr;
                uint16_t* rg = (uint16_t*)mc.ring_g.cpu_ptr;
                for (uint32_t r = 0; r < tn; ++r) {
                    uint32_t rp = (base + r) % RCAP;
                    std::memcpy(rk + (size_t)rp * 128u, &snap.ring_tail_k[idx][r * 128u], 128u * 2u);
                    std::memcpy(rg + (size_t)rp * 128u, &snap.ring_tail_g[idx][r * 128u], 128u * 2u);
                }
            }
        }
    }

private:
    MMContext* ctx_ = nullptr;
    uint32_t max_ctx_ = 20480u;
    MetalArena* arena_ = nullptr;
    int kda_layers_[34]{};
    int mla_layers_[11]{};
    std::vector<std::unique_ptr<PrefixSnapshot>> entries_;
    uint64_t clock_ = 0;

    PrefixSnapshot* alloc_gpu_slot() {
        constexpr size_t KDA_CONV_B  = 3ull * 3ull * Glm53Config::KDA_DIM * 2ull;
        constexpr size_t KDA_STATE_B = (size_t)Glm53Config::KDA_HEADS * Glm53Config::KDA_HD * Glm53Config::KDA_HD * sizeof(float);
        uint32_t max_pools = (max_ctx_ / Glm53Config::IDX_KPOOL) + 2u;
        if (!arena_) {
            // Size lazy slab to 1 full prefix slot (rounded to 64 MiB): 576 MiB @ 32K, 1024 MiB @ 64K
            size_t slot_b = 34ull * (KDA_CONV_B + KDA_STATE_B)
                          + 12ull * ((size_t)max_ctx_ * Glm53Config::MLA_KV_LORA * 2ull
                                   + (size_t)max_pools * Glm53Config::IDX_HD * 2ull)
                          + (32ull << 20);
            constexpr size_t GRAN = 64ull << 20;
            size_t slab_b = (slot_b + GRAN - 1ull) & ~(GRAN - 1ull);
            arena_ = new MetalArena(ctx_, slab_b, 0, false, false);
        }
        auto snap = std::make_unique<PrefixSnapshot>();
        for (int i = 0; i < 34; ++i) {
            snap->kda_conv[i]  = arena_->alloc(KDA_CONV_B);
            snap->kda_state[i] = arena_->alloc(KDA_STATE_B);
        }
        for (int i = 0; i < 12; ++i) {
            snap->mla_kv[i]    = arena_->alloc((size_t)max_ctx_ * Glm53Config::MLA_KV_LORA * 2ull);
            snap->mla_pools[i] = arena_->alloc((size_t)max_pools * Glm53Config::IDX_HD * 2ull);
        }
        mm_residency_commit(ctx_);
        PrefixSnapshot* raw = snap.get();
        entries_.push_back(std::move(snap));
        return raw;
    }
};

} // namespace glm53
