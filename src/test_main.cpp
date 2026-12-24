#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>
#include <algorithm>
#include "engine.hpp"

// First 26 golden greedy tokens from Control 0 (mlx-serve 26.12.4) on prose prompt (/tmp/glm53_prompt_ids.bin)
static const int32_t CTRL0_REF[26] = {
    785, 1196, 374, 10156, 369, 264, 11676, 16134, 315, 13247, 62524, 71268,
    323, 1246, 432, 14748, 279, 6303, 12877, 323, 2518, 7015, 4917, 13, 1096, 374
};

static std::vector<int32_t> load_ids(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open prompt ids: %s\n", path); std::exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<int32_t> ids(sz / sizeof(int32_t));
    f.read((char*)ids.data(), sz);
    return ids;
}

int main(int argc, char** argv) {
    const char* home_env = std::getenv("HOME");
    std::string default_model = std::string(home_env ? home_env : ".") + "/models/TensorFold/GLM-5.3-Flash-MLX-oQ4-MTP";
    std::string model_dir = (argc > 1) ? argv[1] : (std::getenv("MODEL_DIR") ? std::getenv("MODEL_DIR") : default_model);
    const char* metallib  = (argc > 2) ? argv[2] : "build/glm53_flash.metallib";
    const char* ids_path  = (argc > 3) ? argv[3] : "/tmp/glm53_prompt_ids.bin";
    int n_gen             = (argc > 4) ? std::atoi(argv[4]) : 128;

    auto prompt = load_ids(ids_path);
    printf("Loaded prompt: %zu tokens (first=%d, last=%d)\n", prompt.size(), prompt.front(), prompt.back());

    glm53::Glm53Engine eng;
    if (!eng.init(model_dir, metallib, 20480u, true, false)) {
        fprintf(stderr, "Engine init failed!\n");
        return 1;
    }

    // 1. Prefill + top-5 logits check + greedy AR generation
    double t0 = glm53::now_s();
    int32_t first_tok = eng.prefill(prompt, false);
    double t_pf = glm53::now_s() - t0;
    printf("\n[AR] Prefill (%zu tok): %.2f ms (%.1f tok/s), first_tok=%d (ref=%d)\n",
           prompt.size(), t_pf * 1000.0, (double)prompt.size() / t_pf, first_tok, CTRL0_REF[0]);

    std::vector<int32_t> ar_out;
    ar_out.push_back(first_tok);
    int32_t cur = first_tok;
    double t_dec0 = glm53::now_s();
    for (int i = 1; i < n_gen; ++i) {
        cur = eng.forward_tokens(&cur, 1u, true, false, false, nullptr);
        ar_out.push_back(cur);
    }
    double t_dec = glm53::now_s() - t_dec0;
    printf("[AR] %d decode tok in %.2f ms -> %.2f tok/s (%.2f ms/tok)\n",
           n_gen - 1, t_dec * 1000.0, (double)(n_gen - 1) / t_dec, t_dec * 1000.0 / (n_gen - 1));

    int match_ctrl0 = 0, first_diff_ctrl0 = -1;
    for (int i = 0; i < 26 && i < (int)ar_out.size(); ++i) {
        if (ar_out[i] == CTRL0_REF[i]) match_ctrl0++;
        else if (first_diff_ctrl0 < 0) first_diff_ctrl0 = i;
    }
    printf("  vs Control 0 Ref  : %d/26 match (first_diff=%d)\n", match_ctrl0, first_diff_ctrl0);

    // 2. Profile B=1, B=4 verify, and B=512 prefill breakdown!
    if (argc > 5 && std::strcmp(argv[5], "--ab-r7") == 0) {
        eng.shootout_r7(prompt);
        printf("\n=== R7 Wave 2: 4K & 16K Cold Prefill + c8/c16/c32/c64 Batch Decode ===\n");
        {
            std::vector<int32_t> p4k(4154);
            for (size_t i = 0; i < 4154; ++i) p4k[i] = prompt[(i * 13u + 3u) % prompt.size()];
            eng.prefill(p4k, true); // warmup
            double ts0 = glm53::now_s();
            eng.prefill(p4k, true);
            double dt4 = glm53::now_s() - ts0;
            printf("  [CLI 4K Cold  B=4154 +MTP] %.1f ms -> %.1f tok/s\n", dt4 * 1000.0, 4154.0 / dt4);

            std::vector<int32_t> p16k(16389);
            for (size_t i = 0; i < 16389; ++i) p16k[i] = prompt[(i * 17u + 5u) % prompt.size()];
            double ts1 = glm53::now_s();
            eng.prefill(p16k, true);
            double dt16 = glm53::now_s() - ts1;
            printf("  [CLI 16K Cold B=16389+MTP] %.1f ms -> %.1f tok/s\n", dt16 * 1000.0, 16389.0 / dt16);
        }
        for (auto cfg : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{
                 {32u, 2u, 96u}, {32u, 3u, 128u}, {64u, 2u, 192u}, {64u, 3u, 224u}, {64u, 3u, 256u}}) {
            uint32_t ns = std::get<0>(cfg), hk = std::get<1>(cfg), mc = std::get<2>(cfg);
            eng.set_c_hi_max_k(hk);
            if (ns == 32u) eng.set_c32_m_cap(mc);
            else           eng.set_c64_m_cap(mc);
            eng.mtp_stats().reset();
            uint32_t slots[64];
            const int32_t* ptrs[64];
            uint32_t lens[64];
            glm53::SampleParams sps[64];
            int32_t anchors[64];
            std::vector<std::vector<int32_t>> pbufs(ns);
            for (uint32_t i = 0; i < ns; ++i) {
                slots[i] = i;
                pbufs[i].resize(48);
                for (uint32_t j = 0; j < 48; ++j) pbufs[i][j] = prompt[(i * 5u + j * 3u) % prompt.size()];
                ptrs[i] = pbufs[i].data();
                lens[i] = 48u;
                sps[i].temperature = 0.0f;
            }
            double tp0 = glm53::now_s();
            bool ok = eng.prefill_batch_cold(slots, ptrs, lens, ns, sps, true, anchors);
            double pf_ms = (glm53::now_s() - tp0) * 1000.0;
            int32_t out_flat[64 * 4]{}, out_cnt[64]{}, rems[64];
            for (uint32_t i = 0; i < ns; ++i) rems[i] = 128;
            for (int c = 0; c < 2; ++c) {
                eng.step_batch_k2_mtp(slots, anchors, ns, true, out_flat, out_cnt, rems);
                for (uint32_t i = 0; i < ns; ++i) anchors[i] = out_flat[4u * i + (uint32_t)(out_cnt[i] - 1)];
            }
            eng.mtp_stats().reset();
            double td0 = glm53::now_s();
            uint64_t tot = 0;
            for (int c = 0; c < 20; ++c) {
                eng.step_batch_k2_mtp(slots, anchors, ns, true, out_flat, out_cnt, rems);
                for (uint32_t i = 0; i < ns; ++i) {
                    tot += (uint64_t)out_cnt[i];
                    anchors[i] = out_flat[4u * i + (uint32_t)(out_cnt[i] - 1)];
                }
            }
            double dt = glm53::now_s() - td0;
            const auto& st = eng.mtp_stats();
            printf("  [c%2u k=%u mcap=%3u] ok=%d pf=%.1fms | %.1f tok/s | d=%.2fms v=%.2fms tot=%.2fms | prop=%.1f emit=%.1f acc=%.1f%%\n",
                   ns, hk, mc, (int)ok, pf_ms, (double)tot / dt,
                   st.draft_ms / st.cycles, st.verify_ms / st.cycles, (dt * 1000.0) / st.cycles,
                   (double)st.proposed / st.cycles, (double)st.emitted / st.cycles, st.accept_pct());
        }
        // AR == MTP exact parity check
        eng.reset_kv(0u);
        int32_t m0 = eng.prefill(prompt, true);
        std::vector<int32_t> mtp_out;
        mtp_out.push_back(m0);
        int32_t cur_m = m0;
        std::vector<int32_t> em;
        while ((int)mtp_out.size() < n_gen) {
            em.clear();
            cur_m = eng.step_c1_spec(0u, cur_m, 4, true, em, false);
            for (int32_t t : em) { if ((int)mtp_out.size() < n_gen) mtp_out.push_back(t); }
        }
        int match = 0;
        for (int i = 0; i < n_gen; ++i) if (mtp_out[i] == ar_out[i]) match++;
        printf("  [AR == MTP Parity] %d/%d EXACT (%s)\n", match, n_gen, (match == n_gen ? "PASS" : "FAIL"));
        return 0;
    }
    if (argc > 5 && std::strcmp(argv[5], "--profile-r6") == 0) {
        printf("\n=== R6 Wave 2 Diagnostic: c16 & c32 Cycle Breakdown (diverse prompts) ===\n");
        for (uint32_t ns : {8u, 16u, 32u}) {
            eng.set_moe_split_thresh(2);
            eng.set_sk_max_b(64u);
            eng.set_c4_max_k(3u);
            eng.mtp_stats().reset();
            uint32_t slots[32];
            const int32_t* ptrs[32];
            uint32_t lens[32];
            glm53::SampleParams sps[32];
            int32_t anchors[32];
            std::vector<std::vector<int32_t>> pbufs(ns);
            for (uint32_t i = 0; i < ns; ++i) {
                slots[i] = i;
                pbufs[i].resize(48);
                for (uint32_t j = 0; j < 48; ++j) pbufs[i][j] = prompt[(i * 5u + j * 3u) % prompt.size()];
                ptrs[i] = pbufs[i].data();
                lens[i] = 48u;
                sps[i].temperature = 0.0f;
            }
            double tp0 = glm53::now_s();
            bool ok = eng.prefill_batch_cold(slots, ptrs, lens, ns, sps, true, anchors);
            double pf_ms = (glm53::now_s() - tp0) * 1000.0;
            int32_t out_flat[32 * 4]{}, out_cnt[32]{}, rems[32];
            for (uint32_t i = 0; i < ns; ++i) rems[i] = 128;
            // Warmup 2 cycles
            for (int c = 0; c < 2; ++c) {
                eng.step_batch_k2_mtp(slots, anchors, ns, true, out_flat, out_cnt, rems);
                for (uint32_t i = 0; i < ns; ++i) anchors[i] = out_flat[4u * i + (uint32_t)(out_cnt[i] - 1)];
            }
            eng.mtp_stats().reset();
            double td0 = glm53::now_s();
            uint64_t tot = 0;
            for (int c = 0; c < 20; ++c) {
                eng.step_batch_k2_mtp(slots, anchors, ns, true, out_flat, out_cnt, rems);
                for (uint32_t i = 0; i < ns; ++i) {
                    tot += (uint64_t)out_cnt[i];
                    anchors[i] = out_flat[4u * i + (uint32_t)(out_cnt[i] - 1)];
                }
            }
            double dt = glm53::now_s() - td0;
            const auto& st = eng.mtp_stats();
            printf("  [c%2u] ok=%d pf_cold=%.1fms | %.1f tok/s | cyc=%llu | d=%.2fms v=%.2fms tot=%.2fms | prop/cyc=%.1f emit/cyc=%.1f acc=%.1f%%\n",
                   ns, (int)ok, pf_ms, (double)tot / dt, (unsigned long long)st.cycles,
                   st.draft_ms / st.cycles, st.verify_ms / st.cycles, (dt * 1000.0) / st.cycles,
                   (double)st.proposed / st.cycles, (double)st.emitted / st.cycles, st.accept_pct());
        }
        return 0;
    }
    if (argc > 5 && std::strcmp(argv[5], "--ab-r6") == 0) {
        printf("\n=== R6 Wave 1: m16_n32_sk (M=8..64) + B=12..96 T_verify(B) + MoE Split A/B ===\n");
        for (uint32_t Bp : {16u, 33u, 64u, 80u, 96u}) {
            std::vector<int32_t> pv(Bp);
            for (uint32_t i = 0; i < Bp; ++i) pv[i] = prompt[(i * 7u) % prompt.size()];
            eng.set_sk_max_b(16u); eng.set_moe_split_thresh(999);
            int32_t ref = eng.prefill(pv, false);
            eng.set_sk_max_b(64u); eng.set_moe_split_thresh(2);
            int32_t t_w1 = eng.prefill(pv, false);
            eng.set_sk_max_b(64u); eng.set_moe_split_thresh(1);
            int32_t t_th1 = eng.prefill(pv, false);
            eng.set_sk_max_b(64u); eng.set_moe_split_thresh(0);
            int32_t t_th0 = eng.prefill(pv, false);
            printf("  [Parity B=%2u] ref=%d | sk64+th2=%d(%s) | sk64+th1=%d(%s) | sk64+th0=%d(%s)\n",
                   Bp, ref, t_w1, (t_w1==ref?"PASS":"DIFF"), t_th1, (t_th1==ref?"PASS":"DIFF"), t_th0, (t_th0==ref?"PASS":"DIFF"));
        }
        printf("\n--- T_verify(B) Sweep (ms/forward, median of 5 runs) ---\n");
        printf("  %4s | %11s | %11s | %11s | %11s | %10s\n", "B", "R5(sk16,t2)", "W1(sk64,t2)", "W1(sk64,t1)", "W1(sk64,t0)", "best vs R5");
        struct Cfg { uint32_t sk; int th; };
        Cfg cfgs[4] = {{16u, 2}, {64u, 2}, {64u, 1}, {64u, 0}};
        for (uint32_t Bv : {12u, 16u, 20u, 24u, 32u, 48u, 56u, 64u, 80u, 96u}) {
            std::vector<int32_t> pv(Bv);
            for (uint32_t i = 0; i < Bv; ++i) pv[i] = prompt[(i * 7u) % prompt.size()];
            double med[4]{};
            for (int ci = 0; ci < 4; ++ci) {
                eng.set_sk_max_b(cfgs[ci].sk);
                eng.set_moe_split_thresh(cfgs[ci].th);
                eng.prefill(pv, false);
                std::vector<double> ts;
                for (int r = 0; r < 5; ++r) {
                    double ts0 = glm53::now_s();
                    eng.prefill(pv, false);
                    ts.push_back((glm53::now_s() - ts0) * 1000.0);
                }
                std::sort(ts.begin(), ts.end());
                med[ci] = ts[2];
            }
            double best = std::min({med[1], med[2], med[3]});
            printf("  %4u | %9.2fms | %9.2fms | %9.2fms | %9.2fms | %+9.1f%%\n",
                   Bv, med[0], med[1], med[2], med[3], 100.0 * (best - med[0]) / med[0]);
        }
        {
            std::vector<int32_t> p4k(4154);
            for (size_t i = 0; i < 4154; ++i) p4k[i] = prompt[(i * 13u + 3u) % prompt.size()];
            eng.set_sk_max_b(64u); eng.set_moe_split_thresh(2);
            eng.prefill(p4k, false);
            double ts0 = glm53::now_s();
            eng.prefill(p4k, false);
            double dt = glm53::now_s() - ts0;
            printf("\n  [CLI 4K Cold B=4154] %.1f ms -> %.1f tok/s\n", dt * 1000.0, 4154.0 / dt);
        }
        return 0;
    }
    if (argc > 5 && std::strcmp(argv[5], "--ab-r5") == 0) {
        printf("\n=== R5 Wave 1: Count-Split Double-Buffered BM=16 oQ4 NAX MoE (nax16_db) A/B ===\n");
        // 2a. Exact greedy token parity across B=16, 32, 48, 64 (thresh=999 vs 2 vs 1 vs 0)
        {
            std::vector<int32_t> p33(33);
            for (size_t i = 0; i < 33; ++i) p33[i] = prompt[i % prompt.size()];
            eng.set_moe_split_thresh(999);
            int32_t ref33 = eng.prefill(p33, false);
            std::vector<int32_t> p64(64);
            for (size_t i = 0; i < 64; ++i) p64[i] = prompt[i % prompt.size()];
            int32_t ref64 = eng.prefill(p64, false);
            for (int th : {2, 1, 0}) {
                eng.set_moe_split_thresh(th);
                int32_t t33 = eng.prefill(p33, false);
                int32_t t64 = eng.prefill(p64, false);
                printf("  [Parity thresh=%d] pf33=%d (ref=%d %s) | pf64=%d (ref=%d %s)\n",
                       th, t33, ref33, (t33 == ref33 ? "PASS" : "DIFF"),
                       t64, ref64, (t64 == ref64 ? "PASS" : "DIFF"));
            }
        }
        // 2b. T_verify(B) GPU-latency sweep across B = 12, 16, 20, 24, 32, 48, 56, 64
        printf("\n--- T_verify(B) Sweep (ms/forward, median of 5 runs) ---\n");
        printf("  %4s | %9s | %9s | %9s | %9s\n", "B", "th=999", "th=2", "th=1", "th=0");
        for (uint32_t Bv : {12u, 16u, 20u, 24u, 32u, 48u, 56u, 64u}) {
            std::vector<int32_t> pv(Bv);
            for (uint32_t i = 0; i < Bv; ++i) pv[i] = prompt[(i * 7u) % prompt.size()];
            double med[4]{};
            int ths[4] = {999, 2, 1, 0};
            for (int ti = 0; ti < 4; ++ti) {
                eng.set_moe_split_thresh(ths[ti]);
                eng.prefill(pv, false); // warmup
                std::vector<double> ts;
                for (int r = 0; r < 5; ++r) {
                    double ts0 = glm53::now_s();
                    eng.prefill(pv, false);
                    ts.push_back((glm53::now_s() - ts0) * 1000.0);
                }
                std::sort(ts.begin(), ts.end());
                med[ti] = ts[2];
            }
            printf("  %4u | %7.2fms | %7.2fms | %7.2fms | %7.2fms  (best vs R4: %+.1f%%)\n",
                   Bv, med[0], med[1], med[2], med[3],
                   100.0 * (std::min({med[1], med[2], med[3]}) - med[0]) / med[0]);
        }
        // 2c. c4 / c8 / c16 End-to-End Batched MTP A/B (thresh=999 vs 2 vs 1) + Exact Parity!
        printf("\n--- c4 / c8 / c16 Batched MTP A/B (64 tok/slot, diverse-offset prompts) ---\n");
        for (uint32_t ns : {4u, 8u, 16u}) {
            for (int th : {999, 2, 1}) {
                for (float temp : {0.0f, 0.6f}) {
                    if (th == 1 && temp > 0.0f) continue; // keep matrix crisp
                    eng.set_moe_split_thresh(th);
                    eng.set_c4_max_k(3u);
                    eng.mtp_stats().reset();
                    uint32_t slots[16];
                    const int32_t* ptrs[16];
                    uint32_t lens[16];
                    glm53::SampleParams sps[16];
                    int32_t anchors[16]{};
                    for (uint32_t i = 0; i < ns; ++i) {
                        slots[i] = i;
                        ptrs[i] = prompt.data();
                        lens[i] = (uint32_t)prompt.size();
                        sps[i].temperature = temp;
                        sps[i].top_p = 0.95f;
                        sps[i].top_k = (temp > 0.0f) ? 40 : 1;
                        sps[i].seed = 9001ull + (uint64_t)i;
                    }
                    double t_pf0 = glm53::now_s();
                    bool ok_pf = eng.prefill_batch_cold(slots, ptrs, lens, ns, sps, true, anchors);
                    double pf_ms = (glm53::now_s() - t_pf0) * 1000.0;
                    std::vector<int32_t> outs[16];
                    for (uint32_t i = 0; i < ns; ++i) outs[i].push_back(anchors[i]);
                    int32_t tflat[64], cnts[16], rems[16];
                    double t0 = glm53::now_s();
                    while (true) {
                        uint32_t act_s[16]; int32_t act_a[16]; uint32_t imap[16]; uint32_t n_act = 0;
                        for (uint32_t i = 0; i < ns; ++i) {
                            if ((int)outs[i].size() < 64) {
                                act_s[n_act] = slots[i];
                                act_a[n_act] = anchors[i];
                                rems[n_act]  = 64 - (int32_t)outs[i].size();
                                imap[n_act]  = i;
                                n_act++;
                            }
                        }
                        if (n_act == 0) break;
                        eng.step_batch_k2_mtp(act_s, act_a, n_act, true, tflat, cnts, rems);
                        for (uint32_t j = 0; j < n_act; ++j) {
                            uint32_t i = imap[j]; int c = cnts[j];
                            for (int k = 0; k < c; ++k) outs[i].push_back(tflat[4u * j + (uint32_t)k]);
                            anchors[i] = tflat[4u * j + (uint32_t)(c - 1)];
                        }
                    }
                    double dt = glm53::now_s() - t0;
                    int tot_tok = 0, exact_slots = 0;
                    for (uint32_t i = 0; i < ns; ++i) {
                        tot_tok += (int)outs[i].size() - 1;
                        if (temp == 0.0f) {
                            bool ok = true;
                            size_t cmp = std::min(outs[i].size(), ar_out.size());
                            for (size_t k = 0; k < cmp; ++k) if (outs[i][k] != ar_out[k]) { ok = false; break; }
                            if (ok) exact_slots++;
                        }
                    }
                    auto st = eng.mtp_stats();
                    printf("  [c%-2u th=%-3d T=%.1f] %6.2f tok/s | pf=%.1fms(ok=%d) | acc=%5.1f%% | emit=%4.2f/cyc | d=%4.2fms v=%5.2fms | par=%d/%u\n",
                           ns, th, temp, tot_tok / dt, pf_ms, (int)ok_pf,
                           st.accept_pct(), st.mean_emit(),
                           st.cycles ? st.draft_ms / st.cycles : 0.0,
                           st.cycles ? st.verify_ms / st.cycles : 0.0,
                           exact_slots, ns);
                }
            }
        }
        return 0;
    }

    eng.profile_b1_breakdown();
    if (argc > 5 && std::strcmp(argv[5], "--profile") == 0) return 0;

    // 3. MTP A/B Grid (Q4 vs Q8 draft head, prime/post_norm/sync_kv, d=1..5)
    if (eng.has_mtp()) {
        printf("=== Bundled MTP Greedy A/B (%d tokens, vs exact AR) ===\n", n_gen);
        struct Cfg { const char* name; bool q4; bool prime; bool post_n; bool sync; };
        std::vector<Cfg> cfgs = {
            {"Q4_primed_post  ", true,  true,  true,  false},
        };
        for (const auto& c : cfgs) {
            for (int depth : {2, 3, 4}) {
                eng.mtp_stats().reset();
                int32_t tok = eng.prefill(prompt, c.prime);
                std::vector<int32_t> mtp_out;
                mtp_out.push_back(tok);
                double tm0 = glm53::now_s();
                while ((int)mtp_out.size() < n_gen) {
                    tok = eng.mtp_step_greedy(tok, depth, c.q4, mtp_out, c.post_n, c.sync);
                }
                double tm = glm53::now_s() - tm0;
                int gen = (int)mtp_out.size() - 1;
                int first_diff = -1;
                for (int i = 0; i < std::min((int)ar_out.size(), (int)mtp_out.size()); ++i) {
                    if (ar_out[i] != mtp_out[i]) { first_diff = i; break; }
                }
                const auto& st = eng.mtp_stats();
                printf("  [%s] d=%d : %6.2f tok/s | acc=%5.1f%% | emit=%.2f | d=%.2fms v=%.2fms | %s(%d)\n",
                       c.name, depth, (double)gen / tm,
                       st.accept_pct(), st.mean_emit(),
                       st.draft_ms / std::max<uint64_t>(1, st.cycles),
                       st.verify_ms / std::max<uint64_t>(1, st.cycles),
                       (first_diff < 0) ? "PASS" : "DIFF", first_diff);
            }
        }
    }

    // 4. NAX Prefill 4K & 16K Benchmark!
    printf("\n=== NAX 64x64 Cold Prefill Benchmark ===\n");
    for (uint32_t plen : {4096u, 16384u}) {
        std::vector<int32_t> p(plen);
        for (uint32_t i = 0; i < plen; ++i) p[i] = prompt[i % prompt.size()];
        double tp0 = glm53::now_s();
        int32_t tok = eng.prefill(p, true);
        double tp = glm53::now_s() - tp0;
        printf("  Prefill %5u tok (incl MTP prime): %.3fs -> %7.1f tok/s (first_tok=%d)\n",
               plen, tp, (double)plen / tp, tok);
    }


    // ---- BR=1 vs BR=2 Adaptive Speculative Tree MTP A/B (c1 T=0.0 & T=0.6) ----
    if (eng.has_mtp()) {
        printf("\n=== c1 BR=1 vs BR=2 Adaptive Speculative Tree A/B (128 tok) ===\n");
        for (int cfg = 0; cfg < 4; ++cfg) {
            bool tree = (cfg & 1) != 0;
            float temp = (cfg >= 2) ? 0.6f : 0.0f;
            eng.set_tree_mtp(tree);
            eng.mtp_stats() = {};
            glm53::SampleParams sp; sp.temperature = temp; sp.top_p = 0.95f; sp.seed = 42ull;
            auto pr = eng.prefill_slot(0u, prompt, sp, true, false, false);
            int32_t anc = pr.first_token;
            std::vector<int32_t> out_toks; out_toks.reserve(140);
            out_toks.push_back(anc);
            std::vector<int32_t> em;
            double t0 = glm53::now_s();
            while ((int)out_toks.size() < 128) {
                em.clear();
                anc = eng.step_c1_spec(0u, anc, 4, true, em, false);
                for (int32_t t : em) out_toks.push_back(t);
            }
            double dt = glm53::now_s() - t0;
            auto st = eng.mtp_stats();
            double acc = st.proposed ? (100.0 * st.accepted / st.proposed) : 0.0;
            double em_c = st.cycles ? ((double)st.emitted / st.cycles) : 0.0;
            int diff_idx = -1;
            if (temp == 0.0f) {
                size_t cmp = std::min(out_toks.size(), ar_out.size());
                for (size_t i = 0; i < cmp; ++i) if (out_toks[i] != ar_out[i]) { diff_idx = (int)i; break; }
            }
            printf("  [%s T=%.1f] %.2f tok/s | acc=%.1f%% | emit=%.2f | d=%.2fms v=%.2fms | %s(%d)\n",
                   tree ? "BR=2_Tree" : "BR=1_Line", temp, (out_toks.size() - 1) / dt, acc, em_c,
                   st.cycles ? st.draft_ms / st.cycles : 0.0,
                   st.cycles ? st.verify_ms / st.cycles : 0.0,
                   (temp > 0.0f) ? "LOSSLESS" : (diff_idx < 0 ? "PASS" : "DIFF"), diff_idx);
        }
        eng.set_tree_mtp(true);
    }

    // ---- c4 Ragged R* MTP A/B (K=2 vs K=3 greedy & T=0.6) ----
    if (eng.has_mtp()) {
        printf("\n=== c4 Ragged R* MTP A/B (4 slots x 128 tok) ===\n");
        for (int mode = 0; mode < 3; ++mode) {
            uint32_t mk = (mode == 0) ? 2u : 3u;
            float temp = (mode == 2) ? 0.6f : 0.0f;
            eng.set_c4_max_k(mk);
            eng.mtp_stats() = {};
            uint32_t slots[4] = {0, 1, 2, 3};
            int32_t anchors[4];
            for (uint32_t i = 0; i < 4; ++i) {
                glm53::SampleParams sp;
                sp.temperature = temp; sp.top_p = 0.95f; sp.seed = 42ull + i;
                auto pr = eng.prefill_slot(i, prompt, sp, true, false, false);
                anchors[i] = pr.first_token;
            }
            int gen_cnt[4] = {1, 1, 1, 1};
            int32_t tflat[16], cnts[4];
            double t0 = glm53::now_s();
            while (true) {
                uint32_t act_slots[4]; int32_t act_anc[4]; uint32_t n_act = 0;
                uint32_t idx_map[4];
                for (uint32_t i = 0; i < 4; ++i) {
                    if (gen_cnt[i] < 128) {
                        act_slots[n_act] = slots[i];
                        act_anc[n_act] = anchors[i];
                        idx_map[n_act] = i;
                        n_act++;
                    }
                }
                if (n_act == 0) break;
                eng.step_batch_k2_mtp(act_slots, act_anc, n_act, true, tflat, cnts);
                for (uint32_t j = 0; j < n_act; ++j) {
                    uint32_t i = idx_map[j];
                    int c = cnts[j];
                    anchors[i] = tflat[4u * j + (uint32_t)(c - 1)];
                    gen_cnt[i] += c;
                }
            }
            double dt = glm53::now_s() - t0;
            int tot_tok = 0;
            for (int i = 0; i < 4; ++i) tot_tok += (gen_cnt[i] - 1);
            auto st = eng.mtp_stats();
            double acc = st.proposed ? (100.0 * st.accepted / st.proposed) : 0.0;
            double em = st.cycles ? ((double)st.emitted / st.cycles) : 0.0;
            printf("  [c4 K=%u T=%.1f] %.2f tok/s | acc=%.1f%% | emit=%.2f/cyc | d=%.2fms v=%.2fms (%d tok in %.2fs)\n",
                   mk, temp, tot_tok / dt, acc, em,
                   st.cycles ? st.draft_ms / st.cycles : 0.0,
                   st.cycles ? st.verify_ms / st.cycles : 0.0, tot_tok, dt);
        }

        // c8 Cold Burst Prefill + Concave HETERO_BATCH MTP test (8 lazy slots!)
        printf("\n=== c8 Cold Burst Prefill + Concave HETERO_BATCH MTP (8 slots x 64 tok) ===\n");
        for (float temp : {0.0f, 0.6f}) {
            eng.set_c4_max_k(3u);
            eng.mtp_stats().reset();
            uint32_t slots8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            const int32_t* ptrs8[8];
            uint32_t lens8[8];
            glm53::SampleParams sps8[8];
            int32_t anchors8[8]{};
            for (int i = 0; i < 8; ++i) {
                ptrs8[i] = prompt.data();
                lens8[i] = (uint32_t)prompt.size();
                sps8[i].temperature = temp;
                sps8[i].top_p = 0.95f;
                sps8[i].top_k = (temp > 0.0f) ? 40 : 1;
                sps8[i].seed = 9001ull + (uint64_t)i;
            }
            double t_pf0 = glm53::now_s();
            bool ok_pf = eng.prefill_batch_cold(slots8, ptrs8, lens8, 8u, sps8, true, anchors8);
            double pf8_ms = (glm53::now_s() - t_pf0) * 1000.0;
            int gen_cnt8[8] = {1, 1, 1, 1, 1, 1, 1, 1};
            int32_t tflat8[32], cnts8[8];
            double t0 = glm53::now_s();
            while (true) {
                uint32_t act_s[8]; int32_t act_a[8]; uint32_t imap[8]; uint32_t n_act = 0;
                for (uint32_t i = 0; i < 8; ++i) {
                    if (gen_cnt8[i] < 64) { act_s[n_act] = slots8[i]; act_a[n_act] = anchors8[i]; imap[n_act] = i; n_act++; }
                }
                if (n_act == 0) break;
                eng.step_batch_k2_mtp(act_s, act_a, n_act, true, tflat8, cnts8);
                for (uint32_t j = 0; j < n_act; ++j) {
                    uint32_t i = imap[j]; int c = cnts8[j];
                    anchors8[i] = tflat8[4u * j + (uint32_t)(c - 1)];
                    gen_cnt8[i] += c;
                }
            }
            double dt = glm53::now_s() - t0;
            int tot_tok = 0;
            for (int i = 0; i < 8; ++i) tot_tok += (gen_cnt8[i] - 1);
            auto st = eng.mtp_stats();
            double acc = st.proposed ? (100.0 * st.accepted / st.proposed) : 0.0;
            double em = st.cycles ? ((double)st.emitted / st.cycles) : 0.0;
            printf("  [c8 K=3 T=%.1f] %.2f tok/s | pf8=%.1fms (ok=%d) | acc=%.1f%% | emit=%.2f/cyc | d=%.2fms v=%.2fms (%d tok in %.2fs)\n",
                   temp, tot_tok / dt, pf8_ms, (int)ok_pf, acc, em,
                   st.cycles ? st.draft_ms / st.cycles : 0.0,
                   st.cycles ? st.verify_ms / st.cycles : 0.0, tot_tok, dt);
        }
    }

    return 0;
}
