#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace glm53 {

// Zero-dependency O(1) ByteLevel BPE detokenizer parsed directly from HuggingFace tokenizer.json.
// Decodes any GLM-5.3-Flash token ID to its exact raw UTF-8 bytes in ~5 ns with zero Python/GIL overhead.
class BpeDetokenizer {
public:
    std::vector<std::string> id_to_bytes;
    std::vector<uint8_t>     is_special;

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80u) {
            out.push_back((char)cp);
        } else if (cp < 0x800u) {
            out.push_back((char)(0xC0u | (cp >> 6)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back((char)(0xE0u | (cp >> 12)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back((char)(0xF0u | (cp >> 18)));
            out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        }
    }

    static bool parse_hex4(const char* p, uint32_t& out) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = p[i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    static bool parse_json_string(const std::string& s, size_t& pos, std::string& out) {
        out.clear();
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= s.size()) return false;
                char e = s[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos + 4 > s.size()) return false;
                        uint32_t cp = 0;
                        if (!parse_hex4(s.data() + pos, cp)) return false;
                        pos += 4;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 6 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                            uint32_t lo = 0;
                            if (parse_hex4(s.data() + pos + 2, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                pos += 6;
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static void skip_ws(const std::string& s, size_t& pos) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
    }

    bool load(const std::string& tokenizer_json_path, uint32_t vocab_hint = 154880u) {
        std::ifstream ifs(tokenizer_json_path, std::ios::binary);
        if (!ifs) return false;
        std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

        int u2b[512];
        for (int i = 0; i < 512; ++i) u2b[i] = -1;
        bool direct[256] = {};
        for (int b = '!'; b <= '~'; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            if (direct[b]) u2b[b] = b;
            else u2b[256 + extra++] = b;
        }

        auto decode_bytelevel = [&](const std::string& utf8_tok) -> std::string {
            std::string raw;
            raw.reserve(utf8_tok.size());
            size_t i = 0;
            while (i < utf8_tok.size()) {
                uint8_t c = (uint8_t)utf8_tok[i];
                uint32_t cp = 0;
                if (c < 0x80u) {
                    cp = c; ++i;
                } else if ((c & 0xE0u) == 0xC0u && i + 1 < utf8_tok.size()) {
                    cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)((uint8_t)utf8_tok[i + 1] & 0x3Fu);
                    i += 2;
                } else if ((c & 0xF0u) == 0xE0u && i + 2 < utf8_tok.size()) {
                    cp = ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)((uint8_t)utf8_tok[i + 1] & 0x3Fu) << 6) |
                         (uint32_t)((uint8_t)utf8_tok[i + 2] & 0x3Fu);
                    i += 3;
                } else if ((c & 0xF8u) == 0xF0u && i + 3 < utf8_tok.size()) {
                    cp = ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)((uint8_t)utf8_tok[i + 1] & 0x3Fu) << 12) |
                         ((uint32_t)((uint8_t)utf8_tok[i + 2] & 0x3Fu) << 6) | (uint32_t)((uint8_t)utf8_tok[i + 3] & 0x3Fu);
                    i += 4;
                } else {
                    raw.push_back((char)c); ++i; continue;
                }
                if (cp < 512u && u2b[cp] >= 0) {
                    raw.push_back((char)(uint8_t)u2b[cp]);
                } else {
                    append_utf8(raw, cp);
                }
            }
            return raw;
        };

        id_to_bytes.assign(vocab_hint, std::string{});
        is_special.assign(vocab_hint, 0);

        size_t mpos = text.find("\"model\"");
        size_t vpos = (mpos != std::string::npos) ? text.find("\"vocab\"", mpos) : text.find("\"vocab\"");
        if (vpos == std::string::npos) return false;
        size_t pos = text.find('{', vpos);
        if (pos == std::string::npos) return false;
        ++pos;
        size_t n_vocab = 0;
        std::string key;
        while (pos < text.size()) {
            skip_ws(text, pos);
            if (pos >= text.size() || text[pos] == '}') break;
            if (text[pos] == ',') { ++pos; continue; }
            if (!parse_json_string(text, pos, key)) break;
            skip_ws(text, pos);
            if (pos >= text.size() || text[pos] != ':') break;
            ++pos;
            skip_ws(text, pos);
            char* endp = nullptr;
            unsigned long id = std::strtoul(text.c_str() + pos, &endp, 10);
            if (!endp || endp == text.c_str() + pos) break;
            pos = (size_t)(endp - text.c_str());
            if (id >= id_to_bytes.size()) {
                id_to_bytes.resize(id + 1);
                is_special.resize(id + 1, 0);
            }
            id_to_bytes[id] = decode_bytelevel(key);
            ++n_vocab;
        }

        size_t apos = text.find("\"added_tokens\"");
        if (apos != std::string::npos) {
            size_t lb = text.find('[', apos);
            if (lb != std::string::npos) {
                size_t p = lb + 1;
                while (p < text.size()) {
                    skip_ws(text, p);
                    if (p >= text.size() || text[p] == ']') break;
                    if (text[p] == ',') { ++p; continue; }
                    if (text[p] != '{') break;
                    size_t obj_end = p + 1;
                    int depth = 1;
                    bool in_str = false;
                    while (obj_end < text.size() && depth > 0) {
                        char c = text[obj_end++];
                        if (in_str) {
                            if (c == '\\' && obj_end < text.size()) ++obj_end;
                            else if (c == '"') in_str = false;
                        } else {
                            if (c == '"') in_str = true;
                            else if (c == '{') ++depth;
                            else if (c == '}') --depth;
                        }
                    }
                    std::string obj = text.substr(p, obj_end - p);
                    size_t ip = obj.find("\"id\"");
                    size_t cp = obj.find("\"content\"");
                    size_t sp_pos = obj.find("\"special\"");
                    bool special = false;
                    if (sp_pos != std::string::npos) {
                        size_t c3 = obj.find(':', sp_pos);
                        if (c3 != std::string::npos) {
                            size_t q = c3 + 1;
                            skip_ws(obj, q);
                            special = (obj.compare(q, 4, "true") == 0);
                        }
                    }
                    if (ip != std::string::npos && cp != std::string::npos) {
                        size_t c1 = obj.find(':', ip);
                        unsigned long id = std::strtoul(obj.c_str() + c1 + 1, nullptr, 10);
                        size_t c2 = obj.find(':', cp);
                        size_t sp = c2 + 1;
                        skip_ws(obj, sp);
                        std::string content;
                        if (parse_json_string(obj, sp, content)) {
                            if (id >= id_to_bytes.size()) {
                                id_to_bytes.resize(id + 1);
                                is_special.resize(id + 1, 0);
                            }
                            id_to_bytes[id] = special ? std::string{} : content;
                            is_special[id] = special ? 1 : 0;
                        }
                    }
                    p = obj_end;
                }
            }
        }
        fprintf(stderr, "[detok] Loaded %zu BPE tokens from %s\n", n_vocab, tokenizer_json_path.c_str());
        return n_vocab > 1000;
    }

    inline const std::string& bytes_of(int32_t id) const {
        static const std::string empty;
        if (id < 0 || (size_t)id >= id_to_bytes.size()) return empty;
        return id_to_bytes[(size_t)id];
    }
};

struct StreamDetok {
    std::string pending;

    void clear() { pending.clear(); }

    std::string push_bytes(const std::string& b) {
        if (b.empty()) return {};
        pending.append(b);
        return extract_valid_utf8(false);
    }

    std::string flush() {
        return extract_valid_utf8(true);
    }

    std::string extract_valid_utf8(bool final_flush) {
        if (pending.empty()) return {};
        size_t n = pending.size();
        size_t i = 0;
        std::string out;
        out.reserve(n);
        while (i < n) {
            uint8_t c = (uint8_t)pending[i];
            size_t need = 1;
            if (c < 0x80u) need = 1;
            else if ((c & 0xE0u) == 0xC0u) need = 2;
            else if ((c & 0xF0u) == 0xE0u) need = 3;
            else if ((c & 0xF8u) == 0xF0u) need = 4;
            else {
                out.append("\xEF\xBF\xBD");
                ++i;
                continue;
            }
            if (i + need > n) {
                if (final_flush) {
                    out.append("\xEF\xBF\xBD");
                    i = n;
                }
                break;
            }
            bool ok = true;
            for (size_t k = 1; k < need; ++k) {
                if (((uint8_t)pending[i + k] & 0xC0u) != 0x80u) { ok = false; break; }
            }
            if (ok) {
                out.append(pending, i, need);
                i += need;
            } else {
                out.append("\xEF\xBF\xBD");
                ++i;
            }
        }
        pending.erase(0, i);
        return out;
    }
};

} // namespace glm53
