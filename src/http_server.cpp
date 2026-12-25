// ============================================================================
// glm53-flash-http — Native C++20 Bare-Metal HTTP/1.1 Keep-Alive + SSE Server
// for TensorFold/GLM-5.3-Flash-MLX-oQ4-MTP (MLA + KDA + mHC + oQ4 MoE + 24L ViT + MTP)
//
// Zero Python on the hot decode path / Zero GIL / Zero ctypes / O(1) 5ns Native
// Byte-Level BPE Detokenizer / Parallel Tokenizer + Engine Cold-Start /
// Dedicated QOS_CLASS_USER_INTERACTIVE C++ GPU Worker Thread / Split Lazy
// 16-Slot kv_arena_ (c1..c16!) / Zero-Penalty TokGuard Burst Coalescing /
// Exact Turn-Boundary Prefix Cache / Move 37 Two-Regime HETERO_BATCH +
// Count-Split Double-Buffered BM=16 oQ4 NAX MoE + 13-Token Prompt-Only PLD +
// Native 24L ViT Vision.
// 100% OpenAI (/v1/chat/completions, /v1/completions, /v1/models, /health,
// /stats) + Anthropic (/v1/messages NS+SSE) API compatible.
// ============================================================================
#include "engine.hpp"
#include "bpe_detok.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace glm53;

static constexpr int32_t TOK_EOS_EOT        = 154820; // <|endoftext|>
static constexpr int32_t TOK_EOS_USER       = 154827; // <|user|>
static constexpr int32_t TOK_EOS_OBS        = 154829; // <|observation|>
static constexpr int32_t TOK_THINK_OPEN     = 154841; // <think>
static constexpr int32_t TOK_THINK_CLOSE    = 154842; // </think>
static constexpr int32_t TOK_TOOL_CALL_OPEN = 154843; // <tool_call>
static constexpr int32_t TOK_TOOL_CALL_CLOSE= 154844; // </tool_call>
static constexpr int32_t TOK_ARG_KEY_OPEN   = 154847; // <arg_key>
static constexpr int32_t TOK_ARG_KEY_CLOSE  = 154848; // </arg_key>
static constexpr int32_t TOK_ARG_VAL_OPEN   = 154849; // <arg_value>
static constexpr int32_t TOK_ARG_VAL_CLOSE  = 154850; // </arg_value>
static constexpr int32_t TOK_IMAGE_ID       = 154854; // <|image|>
static constexpr int32_t TOK_SPECIAL_MIN    = 154820; // 0..154819 are regular ByteLevel BPE tokens

static inline bool is_stop_id(int32_t t) {
    return t == TOK_EOS_EOT || t == TOK_EOS_USER || t == TOK_EOS_OBS;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Prompt-Only GLM-5.3-Flash Tokenizer + ViT Preprocessor Sidecar
// ============================================================================
struct VisImageSpec {
    std::string file;
    uint32_t gh = 0;
    uint32_t gw = 0;
};

struct VisImageData {
    std::vector<uint16_t> patches;
    uint32_t gh = 0;
    uint32_t gw = 0;
};

struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<int32_t> ids;
    bool starts_in_think = false;
    bool stream = false;
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42ull;
    std::string req_model;
    std::vector<std::string> stop_strings;
    std::string vis_file;
    uint32_t vis_gh = 0;
    uint32_t vis_gw = 0;
    std::vector<VisImageSpec> vis_images;
};

class TokenizerClient {
public:
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int p_in[2], p_out[2];
        if (pipe(p_in) != 0 || pipe(p_out) != 0) return false;
        pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            const char* argv[] = {py_bin.c_str(), helper_script.c_str(), model_dir.c_str(), nullptr};
            execv(py_bin.c_str(), (char* const*)argv);
            _exit(127);
        }
        close(p_in[0]);
        close(p_out[1]);
        pid_ = pid;
        to_child_ = p_in[1];
        from_child_ = p_out[0];
        from_fp_ = fdopen(from_child_, "r");
        if (!from_fp_) return false;
        char buf[256];
        if (!fgets(buf, sizeof(buf), from_fp_) || strncmp(buf, "READY", 5) != 0) {
            fprintf(stderr, "[glm53-flash-http] tokenizer_helper failed to become READY\n");
            return false;
        }
        fprintf(stderr, "[glm53-flash-http] Prompt tokenizer helper READY (pid=%d)\n", (int)pid_);
        return true;
    }

    void stop() {
        if (to_child_ >= 0) { close(to_child_); to_child_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; from_child_ = -1; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 40);
        bool injected = false;
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append("\"_endpoint\":\"");
                    line.append(endpoint);
                    line.append("\",");
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        std::string resp;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (to_child_ < 0 || !from_fp_) { res.error = "tokenizer helper unavailable"; return res; }
            if (!write_all(to_child_, line.data(), line.size())) { res.error = "pipe write failed"; return res; }
            char* lbuf = nullptr;
            size_t cap = 0;
            ssize_t n = getline(&lbuf, &cap, from_fp_);
            if (n > 0) resp.assign(lbuf, (size_t)n);
            free(lbuf);
        }
        if (resp.empty()) { res.error = "empty tokenizer response"; return res; }
        if (resp.find("\"ok\":false") != std::string::npos || resp.find("\"error\"") != std::string::npos) {
            res.error = resp;
            return res;
        }

        auto find_val = [&](const char* key) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            BpeDetokenizer::skip_ws(resp, p);
            return p;
        };

        size_t p = find_val("ids");
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        while (p < resp.size()) {
            BpeDetokenizer::skip_ws(resp, p);
            if (p >= resp.size() || resp[p] == ']') break;
            if (resp[p] == ',') { ++p; continue; }
            char* endp = nullptr;
            long v = std::strtol(resp.c_str() + p, &endp, 10);
            if (!endp || endp == resp.c_str() + p) break;
            res.ids.push_back((int32_t)v);
            p = (size_t)(endp - resp.c_str());
        }
        if ((p = find_val("starts_in_think")) != std::string::npos) res.starts_in_think = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("model")) != std::string::npos && resp[p] == '"') {
            std::string m;
            if (BpeDetokenizer::parse_json_string(resp, p, m)) res.req_model = std::move(m);
        }
        if ((p = find_val("vis_file")) != std::string::npos && resp[p] == '"') {
            std::string vf;
            if (BpeDetokenizer::parse_json_string(resp, p, vf)) res.vis_file = std::move(vf);
        }
        if ((p = find_val("vis_gh")) != std::string::npos) res.vis_gh = (uint32_t)std::strtoul(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("vis_gw")) != std::string::npos) res.vis_gw = (uint32_t)std::strtoul(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("vis_images")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                BpeDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                if (resp[p] != '{') break;
                size_t obj_end = resp.find('}', p);
                if (obj_end == std::string::npos) break;
                std::string obj = resp.substr(p, obj_end - p + 1);
                VisImageSpec spec;
                auto find_obj_val = [&](const char* k) -> size_t {
                    std::string pat = std::string("\"") + k + "\"";
                    size_t q = obj.find(pat);
                    if (q == std::string::npos) return std::string::npos;
                    q = obj.find(':', q + pat.size());
                    if (q == std::string::npos) return std::string::npos;
                    ++q;
                    BpeDetokenizer::skip_ws(obj, q);
                    return q;
                };
                size_t q = find_obj_val("file");
                if (q != std::string::npos && obj[q] == '"') BpeDetokenizer::parse_json_string(obj, q, spec.file);
                if ((q = find_obj_val("gh")) != std::string::npos) spec.gh = (uint32_t)std::strtoul(obj.c_str() + q, nullptr, 10);
                if ((q = find_obj_val("gw")) != std::string::npos) spec.gw = (uint32_t)std::strtoul(obj.c_str() + q, nullptr, 10);
                if (!spec.file.empty() && spec.gh > 0u && spec.gw > 0u) res.vis_images.push_back(std::move(spec));
                p = obj_end + 1;
            }
        }
        if (res.vis_images.empty() && !res.vis_file.empty() && res.vis_gh > 0u && res.vis_gw > 0u) {
            res.vis_images.push_back({res.vis_file, res.vis_gh, res.vis_gw});
        }
        if ((p = find_val("seed")) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
        } else {
            res.seed = (res.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFFFFFull)
                : 42ull;
        }
        if ((p = find_val("stop")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                BpeDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!BpeDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        res.ok = !res.ids.empty();
        return res;
    }
};

// ============================================================================
// GLM-5.3-Flash O(1) Streaming Channel State (<think> / </think>)
// ============================================================================
struct Glm53ChannelState {
    bool in_think = false;
    StreamDetok detok;

    explicit Glm53ChannelState(bool starts_in_think) : in_think(starts_in_think) {}

    bool is_reasoning_now() const { return in_think; }

    template <typename EmitFn>
    void push_token(int32_t tid, const BpeDetokenizer* tbl, EmitFn&& emit_fn) {
        if (tid == TOK_THINK_OPEN) {
            std::string tail = detok.flush();
            if (!tail.empty()) emit_fn(tail, in_think);
            detok.clear();
            in_think = true;
            return;
        }
        if (tid == TOK_THINK_CLOSE) {
            std::string tail = detok.flush();
            if (!tail.empty()) emit_fn(tail, in_think);
            detok.clear();
            in_think = false;
            return;
        }
        if (tid < 0) return;
        if (tid >= TOK_SPECIAL_MIN) {
            if (tid != TOK_TOOL_CALL_OPEN && tid != TOK_TOOL_CALL_CLOSE &&
                tid != TOK_ARG_KEY_OPEN   && tid != TOK_ARG_KEY_CLOSE &&
                tid != TOK_ARG_VAL_OPEN   && tid != TOK_ARG_VAL_CLOSE) {
                return;
            }
        }
        std::string d = detok.push_bytes(tbl->bytes_of(tid));
        if (!d.empty()) emit_fn(d, in_think);
    }

    template <typename EmitFn>
    void flush_all(EmitFn&& emit_fn) {
        std::string tail = detok.flush();
        if (!tail.empty()) emit_fn(tail, in_think);
    }
};

// ============================================================================
// Request / Event Queue & Dedicated QOS_CLASS_USER_INTERACTIVE C++ GPU Worker
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    int32_t toks[128] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<int32_t> prompt_ids;
    std::vector<VisImageData> vis_images;
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42ull;
    bool starts_in_think = true;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }
};

static bool load_and_unlink_vis_file(const std::string& path, std::vector<uint16_t>& out) {
    if (path.empty()) return false;
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    bool ok = false;
    if (ifs) {
        std::streamsize sz = ifs.tellg();
        if (sz > 0 && (sz % 2) == 0) {
            out.resize((size_t)sz / 2);
            ifs.seekg(0);
            ok = (bool)ifs.read((char*)out.data(), sz);
        }
    }
    ::unlink(path.c_str());
    return ok;
}

struct WorkerSlot {
    uint32_t slot = 0;
    int32_t anchor = -1;
    std::shared_ptr<GenRequest> req;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
};

class NativeEngineWorker {
public:
    Glm53Engine* eng = nullptr;
    uint32_t max_slots = Glm53Engine::MAX_SLOTS;
    int mtp_depth = 4;
    bool use_q4_head = true;
    bool enable_pld = true;
    int batch_k = 2;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<bool> stop_flag{false};

    std::map<uint32_t, WorkerSlot> active;
    std::vector<uint32_t> free_slots;
    std::thread worker_thread;

    std::atomic<uint64_t> st_cycles{0}, st_proposed{0}, st_accepted{0}, st_emitted{0}, st_pld_hits{0};
    std::atomic<uint32_t> inflight_tok{0};
    std::atomic<uint32_t> open_conns{0};

    void start(Glm53Engine* e, uint32_t slots, int depth, bool q4_head, bool pld, int bk) {
        eng = e;
        max_slots = std::min(slots, (uint32_t)Glm53Engine::MAX_SLOTS);
        mtp_depth = depth;
        use_q4_head = q4_head;
        enable_pld = pld;
        batch_k = bk;
        free_slots.clear();
        for (int i = (int)max_slots - 1; i >= 0; --i) free_slots.push_back((uint32_t)i);
        worker_thread = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void sync_stats() {
        const auto& st = eng->mtp_stats();
        st_cycles.store(st.cycles, std::memory_order_relaxed);
        st_proposed.store(st.proposed, std::memory_order_relaxed);
        st_accepted.store(st.accepted, std::memory_order_relaxed);
        st_emitted.store(st.emitted, std::memory_order_relaxed);
        st_pld_hits.store(st.pld_hits, std::memory_order_relaxed);
    }

    bool handle_tokens(WorkerSlot& ws, const int32_t* toks, int n) {
        if (ws.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = ws.prompt_tokens;
            done.cached_tokens = ws.cached_tokens;
            done.gen_tokens = ws.gen_tokens;
            done.finish_length = false;
            ws.req->push_event(done);
            return true;
        }
        StreamEvent ev;
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = ws.prompt_tokens;
        ev.cached_tokens = ws.cached_tokens;
        bool finished = false;
        bool fin_len = false;
        for (int i = 0; i < n; ++i) {
            int32_t t = toks[i];
            if (is_stop_id(t)) {
                finished = true;
                fin_len = false;
                break;
            }
            ws.gen_tokens++;
            ev.toks[ev.n_toks++] = t;
            if ((int)ws.gen_tokens >= ws.req->max_tokens) {
                finished = true;
                fin_len = true;
                break;
            }
        }
        ev.gen_tokens = ws.gen_tokens;
        if (ev.n_toks > 0) ws.req->push_event(ev);
        if (finished) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = ws.prompt_tokens;
            done.cached_tokens = ws.cached_tokens;
            done.gen_tokens = ws.gen_tokens;
            done.finish_length = fin_len || ((int)ws.gen_tokens >= ws.req->max_tokens);
            ws.req->push_event(done);
            return true;
        }
        return false;
    }

    void release_slot_id(uint32_t sid) {
        active.erase(sid);
        eng->release_slot_kv_if_oversized(sid);
        free_slots.push_back(sid);
    }

    int pick_free_slot(uint32_t need_ctx) {
        int best_idx = -1;
        uint32_t best_sid = UINT32_MAX;
        for (int i = 0; i < (int)free_slots.size(); ++i) {
            uint32_t sid = free_slots[i];
            if (eng->slot_max_ctx(sid) >= need_ctx && sid < best_sid) {
                best_sid = sid;
                best_idx = i;
            }
        }
        if (best_idx < 0) return -1;
        uint32_t sid = free_slots[best_idx];
        free_slots.erase(free_slots.begin() + best_idx);
        return (int)sid;
    }

    void admit_pending() {
        while (!free_slots.empty()) {
            std::vector<std::shared_ptr<GenRequest>> to_admit;
            {
                std::unique_lock<std::mutex> lk(pend_mu);
                if (active.empty()) {
                    if (pending.empty() && !stop_flag.load()) {
                        // M0 15ms spin-then-wait for sub-millisecond c1 TTFT!
                        lk.unlock();
                        auto t_spin = std::chrono::steady_clock::now();
                        bool got = false;
                        while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_spin).count() < 15.0) {
                            {
                                std::lock_guard<std::mutex> slk(pend_mu);
                                if (!pending.empty() || stop_flag.load()) { got = true; break; }
                            }
                            std::this_thread::yield();
                        }
                        lk.lock();
                        if (!got && pending.empty() && !stop_flag.load()) {
                            pend_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                                return !pending.empty() || stop_flag.load();
                            });
                        }
                    }
                }
                if (stop_flag.load()) return;
                if (pending.empty()) break;

                // Zero-penalty TokGuard burst coalescing: 0.00ms on c1, packs c2..c16 bursts cleanly!
                uint32_t oc = open_conns.load(std::memory_order_acquire);
                uint32_t target_bat = std::min((uint32_t)free_slots.size(), std::max(oc, 1u));
                if (pending.size() < free_slots.size() &&
                    (inflight_tok.load(std::memory_order_acquire) > 0u || (active.empty() && pending.size() < target_bat))) {
                    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
                        inflight_tok.load(std::memory_order_acquire) > 0u ? 150 : 4);
                    while (!stop_flag.load() && pending.size() < free_slots.size()) {
                        uint32_t itok = inflight_tok.load(std::memory_order_acquire);
                        uint32_t cur_oc = open_conns.load(std::memory_order_acquire);
                        uint32_t cur_tgt = std::min((uint32_t)free_slots.size(), std::max(cur_oc, 1u));
                        if (itok == 0u && pending.size() >= cur_tgt) break;
                        if (pend_cv.wait_until(lk, deadline) == std::cv_status::timeout) break;
                    }
                }
                if (stop_flag.load()) return;
                while (!pending.empty() && to_admit.size() < free_slots.size()) {
                    auto req = pending.front();
                    pending.pop_front();
                    if (!req->cancelled.load(std::memory_order_relaxed)) to_admit.push_back(std::move(req));
                }
            }
            if (to_admit.empty()) break;

            // Partition into short uncached text prompts (<=256 tok -> ONE prefill_batch_cold!) vs vision/long prompts
            std::vector<std::shared_ptr<GenRequest>> bat_reqs;
            std::vector<std::shared_ptr<GenRequest>> single_reqs;
            uint32_t bat_toks = 0u;
            for (auto& req : to_admit) {
                uint32_t plen = (uint32_t)req->prompt_ids.size();
                size_t exp_plen = plen;
                if (!req->vis_images.empty()) {
                    for (const auto& im : req->vis_images) {
                        uint32_t nm = (im.gh * im.gw) >> 2;
                        if (nm > 0u) exp_plen += (size_t)(nm - 1u);
                    }
                }
                if (plen == 0 || exp_plen >= eng->max_ctx()) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = (uint32_t)exp_plen;
                    req->push_event(done);
                    continue;
                }
                if (req->vis_images.empty() && plen < 256u && bat_toks + plen <= 4096u && bat_reqs.size() < max_slots) {
                    bat_reqs.push_back(std::move(req));
                    bat_toks += plen;
                } else {
                    single_reqs.push_back(std::move(req));
                }
            }
            if (bat_reqs.size() == 1u) {
                single_reqs.insert(single_reqs.begin(), std::move(bat_reqs[0]));
                bat_reqs.clear();
            }

            if (bat_reqs.size() >= 2u) {
                uint32_t B = (uint32_t)bat_reqs.size();
                uint32_t sids[Glm53Engine::MAX_SLOTS];
                const int32_t* ptrs[Glm53Engine::MAX_SLOTS];
                uint32_t lens[Glm53Engine::MAX_SLOTS];
                SampleParams sps[Glm53Engine::MAX_SLOTS];
                int32_t first_toks[Glm53Engine::MAX_SLOTS] = {};

                for (uint32_t i = 0; i < B; ++i) {
                    uint32_t need = (uint32_t)bat_reqs[i]->prompt_ids.size() + 64u;
                    int ps = pick_free_slot(need);
                    if (ps < 0) {
                        ps = (int)free_slots.back();
                        free_slots.pop_back();
                    }
                    uint32_t sid = (uint32_t)ps;
                    sids[i] = sid;
                    ptrs[i] = bat_reqs[i]->prompt_ids.data();
                    lens[i] = (uint32_t)bat_reqs[i]->prompt_ids.size();
                    sps[i].temperature = bat_reqs[i]->temperature;
                    sps[i].top_p = bat_reqs[i]->top_p;
                    sps[i].top_k = bat_reqs[i]->top_k;
                    sps[i].seed = bat_reqs[i]->seed;
                }

                bool ok = eng->prefill_batch_cold(sids, ptrs, lens, B, sps, eng->has_mtp(), first_toks);
                if (ok) {
                    for (uint32_t i = 0; i < B; ++i) {
                        uint32_t sid = sids[i];
                        WorkerSlot ws;
                        ws.slot = sid;
                        ws.anchor = first_toks[i];
                        ws.req = bat_reqs[i];
                        ws.prompt_tokens = lens[i];
                        ws.cached_tokens = 0;
                        ws.gen_tokens = 0;
                        if (handle_tokens(ws, &first_toks[i], 1)) {
                            free_slots.push_back(sid);
                        } else {
                            active.emplace(sid, std::move(ws));
                        }
                    }
                } else {
                    for (uint32_t i = 0; i < B; ++i) {
                        free_slots.push_back(sids[i]);
                        single_reqs.push_back(std::move(bat_reqs[i]));
                    }
                }
            }

            for (auto& req : single_reqs) {
                size_t exp_plen = req->prompt_ids.size();
                for (const auto& im : req->vis_images) {
                    uint32_t nm = (im.gh * im.gw) >> 2;
                    if (nm > 0u) exp_plen += (size_t)(nm - 1u);
                }
                uint32_t need = (uint32_t)std::min<size_t>(exp_plen + 256u, eng->max_ctx());
                int ps = pick_free_slot(need);
                if (ps < 0) {
                    std::lock_guard<std::mutex> lk(pend_mu);
                    pending.push_front(req);
                    continue;
                }
                uint32_t sid = (uint32_t)ps;
                std::vector<int32_t> prompt_ids = req->prompt_ids;
                bool has_vis = false;
                if (!req->vis_images.empty() && eng->has_vision()) {
                    std::vector<Glm53Engine::VisionImageInput> vinputs;
                    vinputs.reserve(req->vis_images.size());
                    for (const auto& im : req->vis_images) {
                        vinputs.push_back({im.patches.data(), im.gh, im.gw});
                    }
                    std::vector<uint32_t> merged_counts;
                    uint32_t total_merged = eng->encode_vision_images(vinputs, merged_counts);
                    if (total_merged > 0u && !merged_counts.empty()) {
                        std::vector<int32_t> expanded;
                        expanded.reserve(prompt_ids.size() + total_merged);
                        size_t img_k = 0;
                        for (int32_t tid : prompt_ids) {
                            if (tid == TOK_IMAGE_ID && img_k < merged_counts.size()) {
                                uint32_t nm = merged_counts[img_k++];
                                if (nm > 0u) expanded.insert(expanded.end(), nm, TOK_IMAGE_ID);
                                else expanded.push_back(tid);
                            } else {
                                expanded.push_back(tid);
                            }
                        }
                        prompt_ids = std::move(expanded);
                        has_vis = true;
                    }
                }
                req->vis_images.clear();

                if (prompt_ids.empty() || prompt_ids.size() >= eng->max_ctx()) {
                    if (has_vis) eng->release_vis_multi_if_large();
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = (uint32_t)prompt_ids.size();
                    req->push_event(done);
                    eng->release_slot_kv_if_oversized(sid);
                    free_slots.push_back(sid);
                    continue;
                }

                SampleParams sp;
                sp.temperature = req->temperature;
                sp.top_p = req->top_p;
                sp.top_k = req->top_k;
                sp.seed = req->seed;

                auto pr = eng->prefill_slot(sid, prompt_ids, sp, eng->has_mtp(), true, has_vis);
                if (has_vis) eng->release_vis_multi_if_large();
                WorkerSlot ws;
                ws.slot = sid;
                ws.anchor = pr.first_token;
                ws.req = req;
                ws.prompt_tokens = (uint32_t)prompt_ids.size();
                ws.cached_tokens = pr.cached_tokens;
                ws.gen_tokens = 0;

                if (pr.first_token < 0) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = ws.prompt_tokens;
                    req->push_event(done);
                    eng->release_slot_kv_if_oversized(sid);
                    free_slots.push_back(sid);
                } else {
                    bool fin = handle_tokens(ws, &pr.first_token, 1);
                    // Move 37 Deferred Post-TTFT Exact-Repeat Cache Save (0.00 ms cold TTFT cost!)
                    if (!has_vis && sp.temperature <= 1e-6f && prompt_ids.size() >= 256u && pr.cached_tokens < prompt_ids.size()) {
                        eng->save_exact_prefix_cache(sid, prompt_ids, pr.first_token);
                    }
                    if (fin) {
                        eng->release_slot_kv_if_oversized(sid);
                        free_slots.push_back(sid);
                    } else {
                        active.emplace(sid, std::move(ws));
                    }
                }
            }
        }
    }

    void run() {
        mm_set_qos_interactive();
        std::vector<int32_t> em1;
        em1.reserve(128);

        while (!stop_flag.load()) {
            admit_pending();
            if (stop_flag.load()) break;
            if (active.empty()) continue;

            std::vector<uint32_t> drop;
            for (auto& kv : active) {
                if (kv.second.req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                }
            }
            for (uint32_t sid : drop) release_slot_id(sid);
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                uint32_t sid = it->first;
                WorkerSlot& ws = it->second;
                int rem = std::max(0, ws.req->max_tokens - (int)ws.gen_tokens);
                uint32_t sl = eng->seq_len(sid);
                uint32_t sctx = eng->slot_max_ctx(sid);
                uint32_t room = (sl + 1u < sctx) ? (sctx - sl - 1u) : 0u;
                if (rem <= 0 || room == 0u) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = ws.prompt_tokens;
                    done.cached_tokens = ws.cached_tokens;
                    done.gen_tokens = ws.gen_tokens;
                    done.finish_length = true;
                    ws.req->push_event(done);
                    release_slot_id(sid);
                    continue;
                }
                em1.clear();
                if (eng->has_mtp() && rem >= 2 && room >= 8u) {
                    int32_t last = eng->step_c1_spec(sid, ws.anchor, mtp_depth, use_q4_head, em1, enable_pld);
                    ws.anchor = last;
                } else {
                    int32_t t0 = -1, t1 = -1, cnt = 0;
                    eng->step_batch_ar(&sid, &ws.anchor, 1u, &t0, &t1, &cnt);
                    ws.anchor = t0;
                    em1.push_back(t0);
                }
                sync_stats();
                if (handle_tokens(ws, em1.data(), (int)em1.size())) {
                    release_slot_id(sid);
                }
            } else {
                uint32_t B = 0;
                uint32_t sids[Glm53Engine::MAX_SLOTS];
                int32_t anchors[Glm53Engine::MAX_SLOTS];
                int32_t rems[Glm53Engine::MAX_SLOTS];
                bool can_mtp = eng->has_mtp() && (batch_k > 0);

                std::vector<uint32_t> oom_drop;
                for (auto& kv : active) {
                    uint32_t sid = kv.first;
                    auto& ws = kv.second;
                    uint32_t sl = eng->seq_len(sid);
                    uint32_t sctx = eng->slot_max_ctx(sid);
                    if (sl + 1u >= sctx) {
                        oom_drop.push_back(sid);
                        continue;
                    }
                    if (sl + 6u >= sctx) can_mtp = false;
                    sids[B] = sid;
                    anchors[B] = ws.anchor;
                    rems[B] = std::max(1, ws.req->max_tokens - (int)ws.gen_tokens);
                    B++;
                }
                for (uint32_t sid : oom_drop) {
                    auto it = active.find(sid);
                    if (it != active.end()) {
                        StreamEvent done;
                        done.type = StreamEvent::DONE;
                        done.prompt_tokens = it->second.prompt_tokens;
                        done.cached_tokens = it->second.cached_tokens;
                        done.gen_tokens = it->second.gen_tokens;
                        done.finish_length = true;
                        it->second.req->push_event(done);
                        release_slot_id(sid);
                    }
                }
                if (B == 0) continue;

                if (can_mtp && batch_k >= 2) {
                    int32_t tflat[Glm53Engine::MAX_SLOTS * 4] = {};
                    int32_t cnts[Glm53Engine::MAX_SLOTS] = {};
                    eng->step_batch_k2_mtp(sids, anchors, B, use_q4_head, tflat, cnts, rems);
                    sync_stats();
                    for (uint32_t i = 0; i < B; ++i) {
                        uint32_t sid = sids[i];
                        auto it = active.find(sid);
                        if (it == active.end()) continue;
                        int c = cnts[i];
                        if (c > 0) it->second.anchor = tflat[4u * i + (uint32_t)(c - 1)];
                        if (handle_tokens(it->second, tflat + 4u * i, c)) {
                            release_slot_id(sid);
                        }
                    }
                } else if (can_mtp && batch_k == 1) {
                    int32_t t0[Glm53Engine::MAX_SLOTS] = {};
                    int32_t t1[Glm53Engine::MAX_SLOTS] = {};
                    int32_t cnts[Glm53Engine::MAX_SLOTS] = {};
                    eng->step_batch_k1_mtp(sids, anchors, B, use_q4_head, t0, t1, cnts);
                    sync_stats();
                    for (uint32_t i = 0; i < B; ++i) {
                        uint32_t sid = sids[i];
                        auto it = active.find(sid);
                        if (it == active.end()) continue;
                        int32_t pair[2] = {t0[i], t1[i]};
                        int c = std::min(cnts[i], 2);
                        if (c > 0) it->second.anchor = pair[c - 1];
                        if (handle_tokens(it->second, pair, c)) {
                            release_slot_id(sid);
                        }
                    }
                } else {
                    int32_t t0[Glm53Engine::MAX_SLOTS] = {};
                    int32_t t1[Glm53Engine::MAX_SLOTS] = {};
                    int32_t cnts[Glm53Engine::MAX_SLOTS] = {};
                    eng->step_batch_ar(sids, anchors, B, t0, t1, cnts);
                    sync_stats();
                    for (uint32_t i = 0; i < B; ++i) {
                        uint32_t sid = sids[i];
                        auto it = active.find(sid);
                        if (it == active.end()) continue;
                        it->second.anchor = t0[i];
                        if (handle_tokens(it->second, &t0[i], 1)) {
                            release_slot_id(sid);
                        }
                    }
                }
            }
        }
    }
};

// ============================================================================
// High-Performance HTTP/1.1 Keep-Alive + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    Glm53Engine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    BpeDetokenizer* detok = nullptr;
    TokenizerClient* tok_client = nullptr;
    std::string model_name = "GLM-5.3-Flash-MLX-oQ4-MTP";
    std::string api_key;
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    std::string auth_hdr;
    std::string x_api_key;
    bool keep_alive = true;
};

static bool check_auth(const ServerCtx* sc, const HttpRequest& req) {
    if (sc->api_key.empty()) return true;
    if (req.x_api_key == sc->api_key) return true;
    if (req.auth_hdr == ("Bearer " + sc->api_key)) return true;
    return false;
}

static bool read_http_request(int fd, std::string& buf, HttpRequest& req) {
    constexpr size_t MAX_BODY_BYTES = 256ull * 1024ull * 1024ull; // 256 MiB (1M text prompts + 10+ base64 images!)
    size_t hdr_end = std::string::npos;
    std::vector<char> tmp(65536);
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
        if (r <= 0) return false;
        buf.append(tmp.data(), (size_t)r);
        if (buf.size() > MAX_BODY_BYTES) return false;
    }
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;
    req.auth_hdr.clear();
    req.x_api_key.clear();

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.pop_back();
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "authorization") {
                req.auth_hdr = std::move(v);
            } else if (k == "x-api-key") {
                req.x_api_key = std::move(v);
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                if (r <= 0) return false;
                buf.append(tmp.data(), (size_t)r);
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                    if (r <= 0) return false;
                    buf.append(tmp.data(), (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            if (req.body.size() + csz > MAX_BODY_BYTES) return false;
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                if (r <= 0) return false;
                buf.append(tmp.data(), (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        if (content_length > MAX_BODY_BYTES) return false;
        if (buf.capacity() < content_length) buf.reserve(content_length);
        while (buf.size() < content_length) {
            ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
            if (r <= 0) return false;
            buf.append(tmp.data(), (size_t)r);
        }
        req.body.assign(buf, 0, content_length);
        buf.erase(0, content_length);
    }
    return true;
}

static std::string make_health_json(ServerCtx* sc) {
    uint64_t cyc  = sc->worker->st_cycles.load(std::memory_order_relaxed);
    uint64_t prop = sc->worker->st_proposed.load(std::memory_order_relaxed);
    uint64_t acc  = sc->worker->st_accepted.load(std::memory_order_relaxed);
    uint64_t emit = sc->worker->st_emitted.load(std::memory_order_relaxed);
    uint64_t pld  = sc->worker->st_pld_hits.load(std::memory_order_relaxed);
    double mean_em = cyc ? ((double)emit / (double)cyc) : 1.0;
    double acc_pct = prop ? (100.0 * (double)acc / (double)prop) : 0.0;
    char buf[768];
    snprintf(buf, sizeof(buf),
        "{\"status\":\"ok\",\"model\":\"%s\",\"engine\":\"glm53-flash-metal\","
        "\"native_http\":true,\"slots\":%u,\"max_ctx\":%u,\"has_mtp\":%s,\"has_vision\":%s,"
        "\"mtp_cycles\":%llu,\"mtp_accept_pct\":%.1f,\"mtp_mean_emit\":%.2f,\"pld_hits\":%llu}",
        json_escape(sc->model_name).c_str(), sc->worker->max_slots, sc->eng->max_ctx(),
        sc->eng->has_mtp() ? "true" : "false", sc->eng->has_vision() ? "true" : "false",
        (unsigned long long)cyc, acc_pct, mean_em, (unsigned long long)pld);
    return std::string(buf);
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    char buf[512];
    snprintf(buf, sizeof(buf),
        "{\"object\":\"list\",\"data\":["
        "{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"glm53-flash-metal\"}"
        "]}",
        json_escape(sc->model_name).c_str(), now);
    return std::string(buf);
}

struct TokGuard {
    std::atomic<uint32_t>& cnt;
    explicit TokGuard(std::atomic<uint32_t>& c) : cnt(c) { cnt.fetch_add(1u, std::memory_order_acq_rel); }
    ~TokGuard() { cnt.fetch_sub(1u, std::memory_order_acq_rel); }
};

// ============================================================================
// GLM-5.3 XML (<tool_call>FUNC<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>)
// + JSON fallback -> OpenAI structured tool_calls parser (zero-exception C++20)
// ============================================================================
struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

static inline bool is_ascii_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static std::string trim_ascii_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_ascii_ws(s[a])) ++a;
    while (b > a && is_ascii_ws(s[b - 1])) --b;
    return s.substr(a, b - a);
}

static bool validate_json_value(const std::string& s, size_t& pos, int depth);

static bool validate_json_string(const std::string& s, size_t& pos) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    while (pos < s.size()) {
        unsigned char c = (unsigned char)s[pos++];
        if (c == '"') return true;
        if (c < 0x20u) return false;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char e = s[pos++];
            if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't') continue;
            if (e == 'u') {
                if (pos + 4 > s.size()) return false;
                for (int k = 0; k < 4; ++k) {
                    char h = s[pos++];
                    bool ok = (h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F');
                    if (!ok) return false;
                }
                continue;
            }
            return false;
        }
    }
    return false;
}

static bool validate_json_value(const std::string& s, size_t& pos, int depth) {
    if (depth > 64) return false;
    while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
    if (pos >= s.size()) return false;
    char c = s[pos];
    if (c == '"') return validate_json_string(s, pos);
    if (c == 't') {
        if (s.compare(pos, 4, "true") == 0) { pos += 4; return true; }
        return false;
    }
    if (c == 'f') {
        if (s.compare(pos, 5, "false") == 0) { pos += 5; return true; }
        return false;
    }
    if (c == 'n') {
        if (s.compare(pos, 4, "null") == 0) { pos += 4; return true; }
        return false;
    }
    if (c == '[') {
        ++pos;
        while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
        while (pos < s.size()) {
            if (!validate_json_value(s, pos, depth + 1)) return false;
            while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
            if (pos >= s.size()) return false;
            if (s[pos] == ']') { ++pos; return true; }
            if (s[pos] != ',') return false;
            ++pos;
        }
        return false;
    }
    if (c == '{') {
        ++pos;
        while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
        if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
        while (pos < s.size()) {
            while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
            if (!validate_json_string(s, pos)) return false;
            while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
            if (pos >= s.size() || s[pos] != ':') return false;
            ++pos;
            if (!validate_json_value(s, pos, depth + 1)) return false;
            while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
            if (pos >= s.size()) return false;
            if (s[pos] == '}') { ++pos; return true; }
            if (s[pos] != ',') return false;
            ++pos;
        }
        return false;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (s[pos] == '-') ++pos;
        if (pos >= s.size()) return false;
        if (s[pos] == '0') {
            ++pos;
        } else if (s[pos] >= '1' && s[pos] <= '9') {
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        } else {
            return false;
        }
        if (pos < s.size() && s[pos] == '.') {
            ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        return true;
    }
    return false;
}

static bool is_valid_json_nonstring(const std::string& trimmed) {
    if (trimmed.empty() || trimmed[0] == '"') return false;
    size_t pos = 0;
    if (!validate_json_value(trimmed, pos, 0)) return false;
    while (pos < trimmed.size() && is_ascii_ws(trimmed[pos])) ++pos;
    return pos == trimmed.size();
}

static std::string format_arg_value_json(const std::string& raw_val) {
    std::string trimmed = trim_ascii_ws(raw_val);
    if (is_valid_json_nonstring(trimmed)) return trimmed;
    return "\"" + json_escape(raw_val) + "\"";
}

static bool parse_glm_tool_call_inner(const std::string& inner, ParsedToolCall& out) {
    std::string t = trim_ascii_ws(inner);
    if (t.empty()) return false;
    if (t[0] == '{') {
        std::string name;
        std::string args = "{}";
        size_t np = t.find("\"name\"");
        if (np != std::string::npos) {
            size_t col = t.find(':', np + 6);
            if (col != std::string::npos) {
                size_t p = col + 1;
                BpeDetokenizer::skip_ws(t, p);
                BpeDetokenizer::parse_json_string(t, p, name);
            }
        }
        if (name.empty()) return false;
        size_t ap = t.find("\"arguments\"");
        if (ap == std::string::npos) ap = t.find("\"args\"");
        if (ap != std::string::npos) {
            size_t col = t.find(':', ap);
            if (col != std::string::npos) {
                size_t p = col + 1;
                BpeDetokenizer::skip_ws(t, p);
                if (p < t.size() && t[p] == '{') {
                    int depth = 0;
                    bool in_s = false;
                    size_t end = p;
                    while (end < t.size()) {
                        char c = t[end++];
                        if (in_s) {
                            if (c == '\\' && end < t.size()) ++end;
                            else if (c == '"') in_s = false;
                        } else {
                            if (c == '"') in_s = true;
                            else if (c == '{') ++depth;
                            else if (c == '}' && --depth == 0) break;
                        }
                    }
                    args = t.substr(p, end - p);
                } else if (p < t.size() && t[p] == '"') {
                    std::string s_args;
                    if (BpeDetokenizer::parse_json_string(t, p, s_args) && !s_args.empty()) {
                        args = std::move(s_args);
                    }
                }
            }
        }
        out = {gen_hex_id("call_", 12), std::move(name), std::move(args)};
        return true;
    }

    static const std::string kArgK0 = "<arg_key>";
    static const std::string kArgK1 = "</arg_key>";
    static const std::string kArgV0 = "<arg_value>";
    static const std::string kArgV1 = "</arg_value>";
    size_t first_k = t.find(kArgK0);
    std::string fn_name = trim_ascii_ws(first_k == std::string::npos ? t : t.substr(0, first_k));
    if (fn_name.empty() || fn_name.find('<') != std::string::npos || fn_name.find('>') != std::string::npos) {
        return false;
    }
    std::string args = "{";
    bool first = true;
    size_t pos = (first_k == std::string::npos) ? t.size() : first_k;
    while (pos < t.size()) {
        size_t ks = t.find(kArgK0, pos);
        if (ks == std::string::npos) break;
        size_t ke = t.find(kArgK1, ks + kArgK0.size());
        if (ke == std::string::npos) break;
        std::string key = trim_ascii_ws(t.substr(ks + kArgK0.size(), ke - (ks + kArgK0.size())));
        size_t vs = t.find(kArgV0, ke + kArgK1.size());
        if (vs == std::string::npos) break;
        size_t ve = t.find(kArgV1, vs + kArgV0.size());
        if (ve == std::string::npos) break;
        std::string val = t.substr(vs + kArgV0.size(), ve - (vs + kArgV0.size()));
        if (!key.empty()) {
            if (!first) args.push_back(',');
            first = false;
            args.push_back('"');
            args.append(json_escape(key));
            args.append("\":");
            args.append(format_arg_value_json(val));
        }
        pos = ve + kArgV1.size();
    }
    args.push_back('}');
    out = {gen_hex_id("call_", 12), std::move(fn_name), std::move(args)};
    return true;
}

static void extract_glm_tool_calls(const std::string& raw, std::string& cleaned, std::vector<ParsedToolCall>& out) {
    cleaned.clear();
    out.clear();
    static const std::string kOpen = "<tool_call>";
    static const std::string kClose = "</tool_call>";
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t s = raw.find(kOpen, pos);
        if (s == std::string::npos) {
            cleaned.append(raw, pos, raw.size() - pos);
            break;
        }
        cleaned.append(raw, pos, s - pos);
        size_t body_s = s + kOpen.size();
        size_t e = raw.find(kClose, body_s);
        size_t body_e = (e == std::string::npos) ? raw.size() : e;
        size_t npos = (e == std::string::npos) ? raw.size() : (e + kClose.size());
        ParsedToolCall tc;
        if (parse_glm_tool_call_inner(raw.substr(body_s, body_e - body_s), tc)) {
            out.push_back(std::move(tc));
        } else {
            cleaned.append(raw, s, npos - s);
        }
        pos = npos;
    }
    if (!out.empty()) {
        while (!cleaned.empty() && is_ascii_ws(cleaned.back())) cleaned.pop_back();
    }
}

static std::string format_tool_calls_json(const std::vector<ParsedToolCall>& calls, bool with_index) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('{');
        if (with_index) {
            out.append("\"index\":").append(std::to_string(i)).append(",");
        }
        out.append("\"id\":\"").append(json_escape(calls[i].id))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(calls[i].name)).append("\",\"arguments\":\"")
           .append(json_escape(calls[i].arguments)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

struct GlmToolStreamFilter {
    std::string pend;
    std::string tc_buf;
    bool in_tc = false;
    std::vector<ParsedToolCall> calls;

    void feed(const std::string& in_c, std::string& emit_c) {
        static const std::string kOpen = "<tool_call>";
        static const std::string kClose = "</tool_call>";
        emit_c.clear();
        if (in_c.empty()) return;
        if (in_tc) tc_buf.append(in_c);
        else pend.append(in_c);
        while (true) {
            if (!in_tc) {
                size_t pos = pend.find(kOpen);
                if (pos != std::string::npos) {
                    emit_c.append(pend, 0, pos);
                    tc_buf.assign(pend, pos + kOpen.size(), pend.size() - (pos + kOpen.size()));
                    pend.clear();
                    in_tc = true;
                    continue;
                }
                size_t keep = 0;
                size_t maxk = std::min(pend.size(), kOpen.size() - 1);
                for (size_t k = maxk; k > 0; --k) {
                    if (pend.compare(pend.size() - k, k, kOpen, 0, k) == 0) {
                        keep = k;
                        break;
                    }
                }
                if (pend.size() > keep) {
                    emit_c.append(pend, 0, pend.size() - keep);
                    pend.erase(0, pend.size() - keep);
                }
                break;
            } else {
                size_t e = tc_buf.find(kClose);
                if (e != std::string::npos) {
                    ParsedToolCall tc;
                    if (parse_glm_tool_call_inner(tc_buf.substr(0, e), tc)) {
                        calls.push_back(std::move(tc));
                    } else {
                        emit_c.append(kOpen);
                        emit_c.append(tc_buf, 0, e + kClose.size());
                    }
                    pend.assign(tc_buf, e + kClose.size(), tc_buf.size() - (e + kClose.size()));
                    tc_buf.clear();
                    in_tc = false;
                    continue;
                }
                break;
            }
        }
    }

    void finish(std::string& emit_c) {
        emit_c.clear();
        if (!pend.empty()) { emit_c.append(pend); pend.clear(); }
        if (in_tc) {
            ParsedToolCall tc;
            if (parse_glm_tool_call_inner(tc_buf, tc)) {
                calls.push_back(std::move(tc));
            } else {
                emit_c.append("<tool_call>");
                emit_c.append(tc_buf);
            }
            tc_buf.clear();
            in_tc = false;
        }
    }
};

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    { TokGuard tg(sc->worker->inflight_tok); pp = sc->tok_client->parse_and_tokenize(req.body, "openai"); }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    size_t exp_plen = greq->prompt_ids.size();
    for (const auto& vs : pp.vis_images) {
        VisImageData vd;
        if (load_and_unlink_vis_file(vs.file, vd.patches)) {
            vd.gh = vs.gh;
            vd.gw = vs.gw;
            uint32_t nm = (vd.gh * vd.gw) >> 2;
            if (nm > 0u) exp_plen += (size_t)(nm - 1u);
            greq->vis_images.push_back(std::move(vd));
        }
    }
    if (exp_plen >= sc->eng->max_ctx()) {
        return send_http_json(fd, 400, "Bad Request",
            "{\"error\":\"prompt length (" + std::to_string(exp_plen) + ") exceeds max_ctx (" + std::to_string(sc->eng->max_ctx()) + ")\"}",
            req.keep_alive);
    }
    greq->max_tokens = pp.max_tokens;
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->starts_in_think = pp.starts_in_think;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string req_id = gen_hex_id("chatcmpl-", 12);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);

    Glm53ChannelState cs(greq->starts_in_think);
    std::string content_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        bool first_delta = true;
        GlmToolStreamFilter tc_filter;
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                bool cur_is_reason = cs.is_reasoning_now();
                auto emit_sse = [&](const std::string& txt, bool is_r) {
                    if (txt.empty()) return;
                    std::string esc = json_escape(txt);
                    sse_batch.append("data: {\"id\":\"");
                    sse_batch.append(req_id);
                    sse_batch.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
                    sse_batch.append(std::to_string(created));
                    sse_batch.append(",\"model\":\"");
                    sse_batch.append(esc_model);
                    sse_batch.append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) {
                        sse_batch.append("\"role\":\"assistant\",");
                        first_delta = false;
                    }
                    sse_batch.append(is_r ? "\"reasoning_content\":\"" : "\"content\":\"");
                    sse_batch.append(esc);
                    sse_batch.append("\"},\"finish_reason\":null}]}\n\n");
                };
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    if (cur_is_reason) {
                        emit_sse(cur_delta, true);
                    } else {
                        std::string filtered;
                        tc_filter.feed(cur_delta, filtered);
                        emit_sse(filtered, false);
                    }
                    cur_delta.clear();
                };
                bool hit_stop = false;
                auto on_text = [&](const std::string& d, bool is_r) {
                    if (hit_stop || d.empty()) return;
                    if (!cur_delta.empty() && is_r != cur_is_reason) flush_delta();
                    cur_is_reason = is_r;
                    cur_delta.append(d);
                    if (!is_r && !greq->stop_strings.empty()) {
                        content_tail.append(d);
                        if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                        for (const auto& st : greq->stop_strings) {
                            if (content_tail.size() >= st.size() &&
                                content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                };
                for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                    cs.push_token(ev.toks[i], sc->detok, on_text);
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string sse_tail;
                cs.flush_all([&](const std::string& tail, bool is_r) {
                    std::string out_txt = tail;
                    if (!is_r) {
                        std::string filtered;
                        tc_filter.feed(tail, filtered);
                        out_txt = std::move(filtered);
                    }
                    if (out_txt.empty()) return;
                    sse_tail.append("data: {\"id\":\"").append(req_id)
                        .append("\",\"object\":\"chat.completion.chunk\",\"created\":").append(std::to_string(created))
                        .append(",\"model\":\"").append(esc_model)
                        .append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) { sse_tail.append("\"role\":\"assistant\","); first_delta = false; }
                    sse_tail.append(is_r ? "\"reasoning_content\":\"" : "\"content\":\"")
                        .append(json_escape(out_txt)).append("\"},\"finish_reason\":null}]}\n\n");
                });
                if (!sse_tail.empty() && !send_chunk(fd, sse_tail)) return false;
                break;
            }
        }
        std::string rem_c;
        tc_filter.finish(rem_c);
        if (!rem_c.empty()) {
            std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{" +
                std::string(first_delta ? "\"role\":\"assistant\"," : "") +
                "\"content\":\"" + json_escape(rem_c) +
                "\"},\"finish_reason\":null}]}\n\n";
            first_delta = false;
            if (!send_chunk(fd, f)) return false;
        }
        if (!tc_filter.calls.empty()) {
            finish_reason = "tool_calls";
            std::string tc_chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{" +
                std::string(first_delta ? "\"role\":\"assistant\"," : "") +
                "\"tool_calls\":" + format_tool_calls_json(tc_filter.calls, true) +
                "},\"finish_reason\":null}]}\n\n";
            first_delta = false;
            if (!send_chunk(fd, tc_chunk)) return false;
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            auto on_text = [&](const std::string& d, bool is_r) {
                if (hit_stop || d.empty()) return;
                if (is_r) {
                    reasoning_acc.append(d);
                } else {
                    content_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (content_acc.size() >= st.size() &&
                            content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                }
            };
            for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                cs.push_token(ev.toks[i], sc->detok, on_text);
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            cs.flush_all([&](const std::string& tail, bool is_r) {
                (is_r ? reasoning_acc : content_acc).append(tail);
            });
            break;
        }
    }
    std::string cleaned_content;
    std::vector<ParsedToolCall> tool_calls;
    extract_glm_tool_calls(content_acc, cleaned_content, tool_calls);
    if (!tool_calls.empty()) {
        content_acc = std::move(cleaned_content);
        finish_reason = "tool_calls";
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(content_acc)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning_content\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    if (!tool_calls.empty()) {
        body.append(",\"tool_calls\":").append(format_tool_calls_json(tool_calls, false));
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    { TokGuard tg(sc->worker->inflight_tok); pp = sc->tok_client->parse_and_tokenize(req.body, "completions"); }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    if (greq->prompt_ids.size() >= sc->eng->max_ctx()) {
        return send_http_json(fd, 400, "Bad Request",
            "{\"error\":\"prompt length (" + std::to_string(greq->prompt_ids.size()) + ") exceeds max_ctx (" + std::to_string(sc->eng->max_ctx()) + ")\"}",
            req.keep_alive);
    }
    greq->max_tokens = pp.max_tokens;
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->starts_in_think = false;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string req_id = gen_hex_id("cmpl-", 16);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);
    StreamDetok detok;
    std::string text_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string delta;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    if (ev.toks[i] < 0 || ev.toks[i] >= TOK_SPECIAL_MIN) continue;
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        delta.append(d);
                        if (!greq->stop_strings.empty()) {
                            text_tail.append(d);
                            if (text_tail.size() > 256) text_tail.erase(0, text_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (text_tail.size() >= st.size() &&
                                    text_tail.compare(text_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                if (!delta.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(delta) + "\",\"logprobs\":null,\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(tail) + "\",\"logprobs\":null,\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) return false;
                }
                break;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string text_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                if (ev.toks[i] < 0 || ev.toks[i] >= TOK_SPECIAL_MIN) continue;
                std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                if (!d.empty()) {
                    text_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (text_acc.size() >= st.size() &&
                            text_acc.compare(text_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                    if (hit_stop) break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            text_acc.append(detok.flush());
            break;
        }
    }
    std::string body;
    body.reserve(text_acc.size() + 320);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"text_completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"text\":\"").append(json_escape(text_acc))
        .append("\",\"logprobs\":null,\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    { TokGuard tg(sc->worker->inflight_tok); pp = sc->tok_client->parse_and_tokenize(req.body, "anthropic"); }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    size_t exp_plen = greq->prompt_ids.size();
    for (const auto& vs : pp.vis_images) {
        VisImageData vd;
        if (load_and_unlink_vis_file(vs.file, vd.patches)) {
            vd.gh = vs.gh;
            vd.gw = vs.gw;
            uint32_t nm = (vd.gh * vd.gw) >> 2;
            if (nm > 0u) exp_plen += (size_t)(nm - 1u);
            greq->vis_images.push_back(std::move(vd));
        }
    }
    if (exp_plen >= sc->eng->max_ctx()) {
        return send_http_json(fd, 400, "Bad Request",
            "{\"error\":\"prompt length (" + std::to_string(exp_plen) + ") exceeds max_ctx (" + std::to_string(sc->eng->max_ctx()) + ")\"}",
            req.keep_alive);
    }
    greq->max_tokens = pp.max_tokens;
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->starts_in_think = pp.starts_in_think;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string msg_id = gen_hex_id("msg_", 16);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);
    Glm53ChannelState cs(greq->starts_in_think);
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* stop_reason = "max_tokens";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[],\"usage\":{\"input_tokens\":" + std::to_string((uint32_t)greq->prompt_ids.size()) +
            ",\"output_tokens\":0}}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1;
        std::string content_tail;
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                int delta_btype = cs.is_reasoning_now() ? 0 : 1;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    if (delta_btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = delta_btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(cur_delta)).append("\"}}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                auto on_text = [&](const std::string& d, bool is_r) {
                    if (hit_stop || d.empty()) return;
                    int bt = is_r ? 0 : 1;
                    if (!cur_delta.empty() && bt != delta_btype) flush_delta();
                    delta_btype = bt;
                    cur_delta.append(d);
                    if (!is_r && !greq->stop_strings.empty()) {
                        content_tail.append(d);
                        if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                        for (const auto& st : greq->stop_strings) {
                            if (content_tail.size() >= st.size() &&
                                content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                };
                for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                    cs.push_token(ev.toks[i], sc->detok, on_text);
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                std::string sse_tail;
                cs.flush_all([&](const std::string& tail, bool is_r) {
                    int bt = is_r ? 0 : 1;
                    if (bt != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_tail.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                    .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx; cur_btype = bt;
                        const char* bts = (cur_btype == 0) ? "thinking" : "text";
                        sse_tail.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                .append(std::to_string(blk_idx))
                                .append(",\"content_block\":{\"type\":\"").append(bts).append("\",\"")
                                .append(bts).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_tail.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                            .append(std::to_string(blk_idx))
                            .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                            .append(dk).append("\":\"").append(json_escape(tail)).append("\"}}\n\n");
                });
                if (!sse_tail.empty() && !send_chunk(fd, sse_tail)) return false;
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\"},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            auto on_text = [&](const std::string& d, bool is_r) {
                if (hit_stop || d.empty()) return;
                if (is_r) {
                    reasoning_acc.append(d);
                } else {
                    content_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (content_acc.size() >= st.size() &&
                            content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                }
            };
            for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                cs.push_token(ev.toks[i], sc->detok, on_text);
            }
            if (hit_stop) { stop_reason = "end_turn"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            cs.flush_all([&](const std::string& tail, bool is_r) {
                (is_r ? reasoning_acc : content_acc).append(tail);
            });
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc) {
    TokGuard conn_guard(sc->worker->open_conns);
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        if (!read_http_request(fd, rbuf, req)) break;
        bool ok = false;
        if (req.method == "GET" && (req.path == "/health" || req.path == "/stats")) {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc), req.keep_alive);
        } else if (!check_auth(sc, req)) {
            ok = send_http_json(fd, 401, "Unauthorized", "{\"error\":\"Invalid API key\"}", req.keep_alive);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            ok = handle_openai_chat(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            ok = handle_openai_completions(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            ok = handle_anthropic_messages(fd, sc, req);
        } else {
            ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
        }
        if (!ok || !req.keep_alive) break;
    }
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);

    const char* home_env   = getenv("HOME");
    std::string default_model = std::string(home_env ? home_env : ".") + "/models/TensorFold/GLM-5.3-Flash-MLX-oQ4-MTP";
    std::string model_dir  = getenv("GLM53_FLASH_MODEL") ? getenv("GLM53_FLASH_MODEL") : (getenv("MODEL_DIR") ? getenv("MODEL_DIR") : default_model);
    std::string model_name = getenv("GLM53_MODEL_NAME")  ? getenv("GLM53_MODEL_NAME")  : "GLM-5.3-Flash-MLX-oQ4-MTP";
    std::string host       = getenv("GLM53_FLASH_HOST")  ? getenv("GLM53_FLASH_HOST")  : "0.0.0.0";
    int port               = getenv("GLM53_FLASH_PORT")  ? atoi(getenv("GLM53_FLASH_PORT")) : 8126;
    uint32_t max_ctx       = getenv("GLM53_MAX_CTX")     ? (uint32_t)atoi(getenv("GLM53_MAX_CTX")) : 524288u;
    uint32_t slots         = getenv("GLM53_SLOTS")       ? (uint32_t)atoi(getenv("GLM53_SLOTS"))   : (uint32_t)Glm53Engine::MAX_SLOTS;
    int mtp_depth          = getenv("GLM53_MTP_DEPTH")   ? atoi(getenv("GLM53_MTP_DEPTH")) : 4;
    int batch_k            = getenv("GLM53_BATCH_K")     ? atoi(getenv("GLM53_BATCH_K"))   : 2;
    bool load_mtp          = getenv("GLM53_NO_MTP")      ? (atoi(getenv("GLM53_NO_MTP")) == 0) : true;
    bool load_vision       = getenv("GLM53_NO_VISION")   ? (atoi(getenv("GLM53_NO_VISION")) == 0) : true;
    bool enable_pld        = getenv("GLM53_NO_PLD")      ? (atoi(getenv("GLM53_NO_PLD")) == 0) : true;
    std::string api_key    = getenv("OMLX_API_KEY")      ? getenv("OMLX_API_KEY") : (getenv("API_KEY") ? getenv("API_KEY") : "");
    std::string metallib;
    std::string repo_dir = ".";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--model-name") model_name = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--max-ctx") max_ctx = (uint32_t)atoi(next().c_str());
        else if (a == "--slots") slots = (uint32_t)atoi(next().c_str());
        else if (a == "--mtp-depth") mtp_depth = atoi(next().c_str());
        else if (a == "--batch-k") batch_k = atoi(next().c_str());
        else if (a == "--no-mtp") load_mtp = false;
        else if (a == "--no-vision") load_vision = false;
        else if (a == "--no-pld") enable_pld = false;
        else if (a == "--api-key") api_key = next();
        else if (a == "--metallib") metallib = next();
        else if (a == "--repo-dir") repo_dir = next();
    }

    if (metallib.empty()) metallib = repo_dir + "/build/glm53_flash.metallib";

    auto t0 = std::chrono::steady_clock::now();

    BpeDetokenizer detok;
    TokenizerClient tok_client;
    std::atomic<bool> detok_ok{false}, tok_ok{false};
    std::string py_bin = getenv("GLM53_PYTHON") ? getenv("GLM53_PYTHON") : (repo_dir + "/.venv/bin/python");
    if (access(py_bin.c_str(), X_OK) != 0) py_bin = "/usr/bin/python3";
    std::string helper_py = repo_dir + "/tokenizer_helper.py";

    std::thread detok_thr([&]() { detok_ok.store(detok.load(model_dir + "/tokenizer.json", 154880u)); });
    std::thread tok_thr([&]() { tok_ok.store(tok_client.start(py_bin, helper_py, model_dir)); });

    Glm53Engine eng;
    bool eng_ok = eng.init(model_dir, metallib, max_ctx, load_mtp, load_vision, slots);
    detok_thr.join();
    tok_thr.join();

    if (!eng_ok) {
        fprintf(stderr, "[glm53-flash-http] FATAL: engine init failed\n");
        tok_client.stop();
        return 1;
    }
    if (!detok_ok.load() || !tok_ok.load()) {
        fprintf(stderr, "[glm53-flash-http] FATAL: tokenizer init failed (detok=%d, helper=%d, model_dir=%s)\n",
                (int)detok_ok.load(), (int)tok_ok.load(), model_dir.c_str());
        tok_client.stop();
        return 1;
    }

    NativeEngineWorker worker;
    worker.start(&eng, slots, mtp_depth, true, enable_pld, batch_k);

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    sc.model_name = model_name;
    sc.api_key = api_key;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 256) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[glm53-flash-http] Ready on http://%s:%d in %.2fs (slots=%u [lazy], max_ctx=%u, mtp=%d, vision=%d)\n",
            host.c_str(), port, ready_s, worker.max_slots, max_ctx, eng.has_mtp() ? 1 : 0, eng.has_vision() ? 1 : 0);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        std::thread(handle_client, cfd, &sc).detach();
    }

    worker.shutdown();
    tok_client.stop();
    return 0;
}
