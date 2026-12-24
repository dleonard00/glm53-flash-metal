#pragma once
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unordered_map>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace ergo {

struct TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_offset_start = 0; // relative to data section start
    uint64_t data_offset_end = 0;
    uint64_t file_offset = 0;       // absolute offset in file
    uint64_t nbytes = 0;
    std::string file_path;
};

// Minimal, zero-dependency JSON parser helpers specifically for safetensors headers & config.json.
namespace mini_json {

inline void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}

inline std::string parse_string(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return "";
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            ++i;
            char c = s[i++];
            if (c == 'n') out.push_back('\n');
            else if (c == 't') out.push_back('\t');
            else if (c == 'r') out.push_back('\r');
            else if (c == '"' || c == '\\' || c == '/') out.push_back(c);
            else if (c == 'u' && i + 4 <= s.size()) {
                uint32_t cp = std::strtoul(s.substr(i, 4).c_str(), nullptr, 16);
                i += 4;
                if (cp < 0x80) out.push_back((char)cp);
                else if (cp < 0x800) {
                    out.push_back((char)(0xC0 | (cp >> 6)));
                    out.push_back((char)(0x80 | (cp & 0x3F)));
                } else {
                    out.push_back((char)(0xE0 | (cp >> 12)));
                    out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                    out.push_back((char)(0x80 | (cp & 0x3F)));
                }
            } else {
                out.push_back(c);
            }
        } else {
            out.push_back(s[i++]);
        }
    }
    if (i < s.size() && s[i] == '"') ++i;
    return out;
}

inline void skip_value(const std::string& s, size_t& i);

inline int64_t parse_int(const std::string& s, size_t& i) {
    skip_ws(s, i);
    size_t start = i;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    return std::stoll(s.substr(start, i - start));
}

inline double parse_double(const std::string& s, size_t& i) {
    skip_ws(s, i);
    size_t start = i;
    while (i < s.size() && (std::isdigit((unsigned char)s[i]) || s[i] == '-' || s[i] == '+' || s[i] == '.' || s[i] == 'e' || s[i] == 'E')) ++i;
    return std::stod(s.substr(start, i - start));
}

inline void skip_value(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') { parse_string(s, i); return; }
    if (s[i] == '{') {
        ++i;
        skip_ws(s, i);
        while (i < s.size() && s[i] != '}') {
            parse_string(s, i);
            skip_ws(s, i);
            if (i < s.size() && s[i] == ':') ++i;
            skip_value(s, i);
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
            skip_ws(s, i);
        }
        if (i < s.size() && s[i] == '}') ++i;
        return;
    }
    if (s[i] == '[') {
        ++i;
        skip_ws(s, i);
        while (i < s.size() && s[i] != ']') {
            skip_value(s, i);
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
            skip_ws(s, i);
        }
        if (i < s.size() && s[i] == ']') ++i;
        return;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r' && s[i] != '\t') ++i;
}

} // namespace mini_json

class SafetensorsIndex {
public:
    std::unordered_map<std::string, TensorInfo> tensors;
    std::vector<std::string> shard_files;

    bool parse_shard_header(const std::string& file_path, std::unordered_map<std::string, TensorInfo>* dst_map = nullptr) {
        auto& out_map = dst_map ? *dst_map : tensors;
        int fd = ::open(file_path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "[safetensors] Cannot open %s\n", file_path.c_str());
            return false;
        }
        uint64_t hdr_len = 0;
        if (::pread(fd, &hdr_len, 8, 0) != 8) {
            ::close(fd);
            return false;
        }
        std::string hdr(hdr_len, '\0');
        ssize_t got = ::pread(fd, hdr.data(), hdr_len, 8);
        ::close(fd);
        if (got != (ssize_t)hdr_len) return false;

        uint64_t data_base = 8ull + hdr_len;
        size_t i = 0;
        mini_json::skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != '{') return false;
        ++i;
        while (i < hdr.size()) {
            mini_json::skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] == '}') break;
            std::string key = mini_json::parse_string(hdr, i);
            mini_json::skip_ws(hdr, i);
            if (i < hdr.size() && hdr[i] == ':') ++i;
            if (key == "__metadata__") {
                mini_json::skip_value(hdr, i);
            } else {
                TensorInfo info;
                info.file_path = file_path;
                mini_json::skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == '{') {
                    ++i;
                    while (i < hdr.size()) {
                        mini_json::skip_ws(hdr, i);
                        if (hdr[i] == '}') { ++i; break; }
                        std::string fk = mini_json::parse_string(hdr, i);
                        mini_json::skip_ws(hdr, i);
                        if (hdr[i] == ':') ++i;
                        mini_json::skip_ws(hdr, i);
                        if (fk == "dtype") {
                            info.dtype = mini_json::parse_string(hdr, i);
                        } else if (fk == "shape") {
                            if (hdr[i] == '[') ++i;
                            while (i < hdr.size()) {
                                mini_json::skip_ws(hdr, i);
                                if (hdr[i] == ']') { ++i; break; }
                                info.shape.push_back(mini_json::parse_int(hdr, i));
                                mini_json::skip_ws(hdr, i);
                                if (hdr[i] == ',') ++i;
                            }
                        } else if (fk == "data_offsets") {
                            if (hdr[i] == '[') ++i;
                            info.data_offset_start = (uint64_t)mini_json::parse_int(hdr, i);
                            mini_json::skip_ws(hdr, i);
                            if (hdr[i] == ',') ++i;
                            info.data_offset_end = (uint64_t)mini_json::parse_int(hdr, i);
                            mini_json::skip_ws(hdr, i);
                            if (hdr[i] == ']') ++i;
                        } else {
                            mini_json::skip_value(hdr, i);
                        }
                        mini_json::skip_ws(hdr, i);
                        if (i < hdr.size() && hdr[i] == ',') ++i;
                    }
                }
                info.file_offset = data_base + info.data_offset_start;
                info.nbytes = info.data_offset_end - info.data_offset_start;
                out_map[key] = std::move(info);
            }
            mini_json::skip_ws(hdr, i);
            if (i < hdr.size() && hdr[i] == ',') ++i;
        }
        return true;
    }

    bool load_directory(const std::string& model_dir) {
        std::string idx_path = model_dir + "/model.safetensors.index.json";
        FILE* fp = std::fopen(idx_path.c_str(), "rb");
        if (!fp) {
            // Single-shard model.safetensors
            std::string single = model_dir + "/model.safetensors";
            shard_files.push_back(single);
            return parse_shard_header(single);
        }
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        std::string txt((size_t)sz, '\0');
        std::fread(txt.data(), 1, (size_t)sz, fp);
        std::fclose(fp);

        // Extract unique shard filenames from weight_map
        size_t pos = txt.find("\"weight_map\"");
        if (pos == std::string::npos) return false;
        pos = txt.find('{', pos);
        if (pos == std::string::npos) return false;
        ++pos;
        std::unordered_map<std::string, bool> seen;
        while (pos < txt.size()) {
            mini_json::skip_ws(txt, pos);
            if (txt[pos] == '}') break;
            (void)mini_json::parse_string(txt, pos);
            mini_json::skip_ws(txt, pos);
            if (txt[pos] == ':') ++pos;
            std::string fn = mini_json::parse_string(txt, pos);
            if (!fn.empty() && !seen[fn]) {
                seen[fn] = true;
                shard_files.push_back(model_dir + "/" + fn);
            }
            mini_json::skip_ws(txt, pos);
            if (pos < txt.size() && txt[pos] == ',') ++pos;
        }
        const size_t n_shards = shard_files.size();
        if (n_shards <= 1u) {
            for (const auto& sf : shard_files) {
                if (!parse_shard_header(sf)) return false;
            }
            return true;
        }
        std::vector<std::unordered_map<std::string, TensorInfo>> local_maps(n_shards);
        std::atomic<size_t> next_i{0};
        std::atomic<bool> failed{false};
        const size_t n_th = std::min<size_t>(n_shards, 16u);
        std::vector<std::thread> ths;
        ths.reserve(n_th);
        for (size_t t = 0; t < n_th; ++t) {
            ths.emplace_back([&]() {
                while (!failed.load(std::memory_order_relaxed)) {
                    size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_shards) break;
                    if (!parse_shard_header(shard_files[i], &local_maps[i])) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
        if (failed.load()) return false;
        size_t total = 0;
        for (const auto& m : local_maps) total += m.size();
        tensors.reserve(total);
        for (auto& m : local_maps) {
            for (auto& kv : m) tensors.emplace(std::move(kv.first), std::move(kv.second));
        }
        return true;
    }

    // 16 KiB page-aligned bounce buffer for true 0-UBC macOS Direct-DMA (F_NOCACHE + F_RDAHEAD=0).
    struct AlignedBounce {
        uint8_t* ptr = nullptr;
        size_t cap = 0;
        explicit AlignedBounce(size_t bytes = 4u * 1024u * 1024u) {
            size_t sz = (bytes + 16383ull) & ~16383ull;
            void* p = nullptr;
            if (::posix_memalign(&p, 16384u, sz) == 0) {
                ptr = static_cast<uint8_t*>(p);
                cap = sz;
            }
        }
        ~AlignedBounce() { std::free(ptr); }
        AlignedBounce(const AlignedBounce&) = delete;
        AlignedBounce& operator=(const AlignedBounce&) = delete;
    };

    // Configure an open shard fd for zero-UBC Direct-DMA reads (eliminates macOS UBC file-cache bloat!).
    static void configure_direct_io(int fd) {
#ifdef F_NOCACHE
        ::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
        ::fcntl(fd, F_RDAHEAD, 0);
#endif
    }

    // 16 KiB-aligned Direct-DMA pread into dst (zero UBC page cache pollution!).
    static bool pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset, AlignedBounce& bounce, uint64_t known_file_size = 0) {
        if (nbytes == 0) return true;
        if (!bounce.ptr || bounce.cap < 32768u) return false;
        uint64_t file_size = known_file_size;
        if (file_size == 0) {
            struct stat st{};
            if (::fstat(fd, &st) == 0 && st.st_size > 0) file_size = (uint64_t)st.st_size;
        }
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            uint64_t cur_off = offset + done;
            uint64_t al_off = cur_off & ~16383ull;
            size_t lead = (size_t)(cur_off - al_off);
            size_t want_rem = nbytes - done;
            size_t need_end = (lead + want_rem + 16383ull) & ~16383ull;
            size_t rd_len = std::min(need_end, bounce.cap);
            if (file_size > 0 && al_off + rd_len > file_size) {
                rd_len = (size_t)(file_size - al_off);
            }
            ssize_t r = ::pread(fd, bounce.ptr, rd_len, (off_t)al_off);
            if (r <= (ssize_t)lead) return false;
            size_t avail = (size_t)r - lead;
            size_t take = std::min(avail, want_rem);
            std::memcpy(out + done, bounce.ptr + lead, take);
            done += take;
        }
        return true;
    }

    // Legacy overload for callers still passing std::vector<uint8_t>
    static bool pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset, std::vector<uint8_t>& bounce) {
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            size_t chunk = std::min(nbytes - done, bounce.size());
            ssize_t r = ::pread(fd, bounce.data(), chunk, (off_t)(offset + done));
            if (r <= 0) return false;
            std::memcpy(out + done, bounce.data(), (size_t)r);
            done += (size_t)r;
        }
        return true;
    }
};

} // namespace ergo
