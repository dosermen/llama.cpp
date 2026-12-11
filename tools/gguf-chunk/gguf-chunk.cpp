// gguf-chunk: split a GGUF into tiered chunks + manifest.json (stage G splitter)
// Tiers: hot/ and cold/ hold chunked tensors, raw/ holds one file per tensor that
// must keep its row layout (mapped on demand by the loader).
// Roundtrip check: per-tensor sha256 from chunks must match the source GGUF (design 5).

#include "ggml.h"
#include "gguf.h"

#include "chunk_io.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cinttypes>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <system_error>
#include <vector>

extern "C" {
#include "hash/sha256/sha256.h"
}

namespace fs = std::filesystem;
using json = nlohmann::json;

static constexpr uint64_t DEFAULT_CHUNK_SIZE = 4194304; // 4 MiB, 4096 aligned: fewer files to open on load
static constexpr uint64_t MAX_CHUNK_SIZE     = 1ull << 30;
static constexpr int64_t  DEFAULT_HOT_LAYERS  = 0; // 0: all expert tensors cold, rest hot

struct sha256_hex {
    sha256_t ctx;

    sha256_hex() { sha256_init(&ctx); }

    void update(const void * data, size_t n) {
        sha256_update(&ctx, (const unsigned char *) data, n);
    }

    std::string hex() {
        unsigned char d[SHA256_DIGEST_SIZE];
        sha256_final(&ctx, d);
        static const char * digits = "0123456789abcdef";
        std::string out(2 * SHA256_DIGEST_SIZE, 0);
        for (int i = 0; i < SHA256_DIGEST_SIZE; ++i) {
            out[2*i]   = digits[d[i] >> 4];
            out[2*i+1] = digits[d[i] & 0xf];
        }
        return out;
    }
};

static std::string hash_file(const std::string & path) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        return "";
    }
    sha256_hex h;
    std::vector<char> buf(4 << 20);
    for (;;) {
        fin.read(buf.data(), buf.size());
        const std::streamsize n = fin.gcount();
        if (n > 0) {
            h.update(buf.data(), (size_t) n);
        }
        if (!fin) {
            break;
        }
    }
    return h.hex();
}

// tensor name -> layer index, "blk.12." -> 12
static bool blk_index(const std::string & name, int64_t & il) {
    if (name.compare(0, 4, "blk.") != 0) {
        return false;
    }
    const char * s = name.c_str() + 4;
    char * end = nullptr;
    const long long v = strtoll(s, &end, 10);
    if (end == s || *end != '.') {
        return false;
    }
    il = v;
    return true;
}

// design 4.1: cold = expert FFN (blk.N.ffn_*_exps) of layers >= hot_layers; all else hot
static std::string tier_of(const std::string & name, int64_t hot_layers) {
    int64_t il = 0;
    if (blk_index(name, il) && il >= hot_layers &&
        name.find(".ffn_") != std::string::npos && name.find("_exps") != std::string::npos) {
        return "cold";
    }
    return "hot";
}

static std::string default_out_dir(const std::string & input) {
    std::string out = input;
    if (out.size() > 5 && out.compare(out.size() - 5, 5, ".gguf") == 0) {
        out.resize(out.size() - 5);
    }
    return out + ".chunks";
}

static bool write_index(const std::string & dir, uint64_t chunk_size, const json & manifest);

// A model is read as a list of source files: one plain GGUF, or the shards of a
// split GGUF. Every shard has its own header, so tensor data is addressed by
// (shard, offset inside that shard).
struct src_shard {
    std::string   path;
    std::ifstream f;
    uint64_t      data_off = 0;
};

struct src_tensor {
    std::string               name;
    uint64_t                  size      = 0;
    size_t                    shard     = 0;
    uint64_t                  shard_off = 0; // absolute offset in the shard file
    uint64_t                  v_off     = 0; // offset in the merged layout of meta.bin
    const struct ggml_tensor * t        = nullptr;
};

struct src_model {
    std::vector<src_shard>             shards;
    std::vector<src_tensor>            tensors;
    std::vector<struct gguf_context *> gctx;
    std::vector<struct ggml_context *> mctx;
    uint64_t                           total = 0;
};

// a gather table with small rows is read row by row, so it must keep its layout:
// chunking it would turn every row fetch into a multi-megabyte read
static bool raw_candidate(const src_tensor & st) {
    if (st.t == nullptr || st.size < (1ull << 30) || st.t->ne[1] < (1ll << 20)) {
        return false;
    }
    const size_t row = ggml_row_size(st.t->type, st.t->ne[0]);
    return row > 0 && row <= 1024;
}

// "<stem>-00001-of-00003.gguf" -> the full shard list, index digits kept as is
static bool shard_names(const std::string & first, uint32_t count, std::vector<std::string> & out) {
    const size_t pos_of = first.rfind("-of-");
    if (pos_of == std::string::npos || pos_of == 0) {
        return false;
    }
    const size_t pos_dash = first.rfind('-', pos_of - 1);
    if (pos_dash == std::string::npos || pos_dash + 1 >= pos_of) {
        return false;
    }
    const std::string digits = first.substr(pos_dash + 1, pos_of - pos_dash - 1);
    if (digits.empty() || digits.size() > 6) {
        return false;
    }
    for (char c : digits) {
        if (c < '0' || c > '9') {
            return false;
        }
    }
    out.clear();
    for (uint32_t i = 1; i <= count; ++i) {
        char num[16];
        snprintf(num, sizeof(num), "%0*u", (int) digits.size(), i);
        out.push_back(first.substr(0, pos_dash + 1) + num + first.substr(pos_of));
    }
    return true;
}

static void src_close(src_model & m) {
    for (struct gguf_context * g : m.gctx) {
        gguf_free(g);
    }
    for (struct ggml_context * c : m.mctx) {
        ggml_free(c);
    }
    m.gctx.clear();
    m.mctx.clear();
    m.shards.clear();
    m.tensors.clear();
}

static bool src_open(const std::string & input, src_model & m) {
    struct ggml_context * ctx0 = nullptr;
    struct gguf_init_params p0 = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx0,
    };
    struct gguf_context * g0 = gguf_init_from_file(input.c_str(), p0);
    if (!g0) {
        fprintf(stderr, "error: failed to read %s\n", input.c_str());
        return false;
    }

    uint32_t n_shards = 1;
    const int64_t k_count = gguf_find_key(g0, "split.count");
    if (k_count >= 0) {
        n_shards = gguf_get_kv_type(g0, k_count) == GGUF_TYPE_UINT32
            ? gguf_get_val_u32(g0, k_count)
            : gguf_get_val_u16(g0, k_count);
    }
    const int64_t k_no = gguf_find_key(g0, "split.no");
    if (k_no >= 0) {
        const uint32_t no = gguf_get_kv_type(g0, k_no) == GGUF_TYPE_UINT32
            ? gguf_get_val_u32(g0, k_no)
            : gguf_get_val_u16(g0, k_no);
        if (no != 0) {
            fprintf(stderr, "error: %s is shard %u, pass the first shard\n", input.c_str(), no + 1);
            gguf_free(g0);
            ggml_free(ctx0);
            return false;
        }
    }

    std::vector<std::string> paths;
    paths.push_back(input);
    if (n_shards > 1 && !shard_names(input, n_shards, paths)) {
        fprintf(stderr, "error: %s declares %u shards but the name has no -NNNNN-of-NNNNN suffix\n",
                input.c_str(), n_shards);
        gguf_free(g0);
        ggml_free(ctx0);
        return false;
    }

    for (size_t i = 0; i < paths.size(); ++i) {
        src_shard sh;
        sh.path = paths[i];
        if (i == 0) {
            sh.data_off = gguf_get_data_offset(g0);
            m.gctx.push_back(g0);
            m.mctx.push_back(ctx0);
            g0   = nullptr;
            ctx0 = nullptr;
        } else {
            struct ggml_context * c = nullptr;
            struct gguf_init_params p = {
                /*.no_alloc = */ true,
                /*.ctx      = */ &c,
            };
            struct gguf_context * g = gguf_init_from_file(paths[i].c_str(), p);
            if (!g) {
                fprintf(stderr, "error: failed to read shard %s\n", paths[i].c_str());
                src_close(m);
                return false;
            }
            sh.data_off = gguf_get_data_offset(g);
            m.gctx.push_back(g);
            m.mctx.push_back(c);
        }
        sh.f.open(paths[i], std::ios::binary);
        if (!sh.f) {
            fprintf(stderr, "error: cannot open %s\n", paths[i].c_str());
            src_close(m);
            return false;
        }
        std::error_code sec;
        m.total += (uint64_t) fs::file_size(paths[i], sec);
        m.shards.push_back(std::move(sh));
    }

    for (size_t i = 0; i < m.shards.size(); ++i) {
        struct gguf_context * g = m.gctx[i];
        struct ggml_context * c = m.mctx[i];
        const int64_t n = gguf_get_n_tensors(g);
        for (int64_t k = 0; k < n; ++k) {
            const char * name = gguf_get_tensor_name(g, k);
            struct ggml_tensor * t = ggml_get_tensor(c, name);
            if (!t) {
                fprintf(stderr, "error: no metadata for tensor %s in %s\n", name, m.shards[i].path.c_str());
                src_close(m);
                return false;
            }
            src_tensor st;
            st.name      = name;
            st.size      = ggml_nbytes(t);
            st.shard     = i;
            st.shard_off = m.shards[i].data_off + (uint64_t) gguf_get_tensor_offset(g, k);
            st.t         = t;
            m.tensors.push_back(std::move(st));
        }
    }
    if (m.tensors.empty()) {
        fprintf(stderr, "error: no tensor data in %s\n", input.c_str());
        src_close(m);
        return false;
    }
    return true;
}

// copy all KV pairs, so the merged header keeps the model metadata
static void copy_kv(struct gguf_context * dst, const struct gguf_context * src) {
    const int64_t n = gguf_get_n_kv(src);
    for (int64_t i = 0; i < n; ++i) {
        const char * key = gguf_get_key(src, i);
        // the folder is one model; split numbering would make the loader look
        // for meta-00002-of-00003.bin next to meta.bin
        if (strncmp(key, "split.", 6) == 0) {
            continue;
        }
        const enum gguf_type type = gguf_get_kv_type(src, i);
        if (type == GGUF_TYPE_ARRAY) {
            const enum gguf_type at = gguf_get_arr_type(src, i);
            const size_t an = gguf_get_arr_n(src, i);
            if (at == GGUF_TYPE_STRING) {
                std::vector<const char *> vs(an);
                for (size_t k = 0; k < an; ++k) {
                    vs[k] = gguf_get_arr_str(src, i, k);
                }
                gguf_set_arr_str(dst, key, vs.data(), an);
            } else if (an > 0) {
                gguf_set_arr_data(dst, key, at, gguf_get_arr_data(src, i), an);
            }
            continue;
        }
        switch (type) {
            case GGUF_TYPE_UINT8:   gguf_set_val_u8  (dst, key, gguf_get_val_u8  (src, i)); break;
            case GGUF_TYPE_INT8:    gguf_set_val_i8  (dst, key, gguf_get_val_i8  (src, i)); break;
            case GGUF_TYPE_UINT16:  gguf_set_val_u16 (dst, key, gguf_get_val_u16 (src, i)); break;
            case GGUF_TYPE_INT16:   gguf_set_val_i16 (dst, key, gguf_get_val_i16 (src, i)); break;
            case GGUF_TYPE_UINT32:  gguf_set_val_u32 (dst, key, gguf_get_val_u32 (src, i)); break;
            case GGUF_TYPE_INT32:   gguf_set_val_i32 (dst, key, gguf_get_val_i32 (src, i)); break;
            case GGUF_TYPE_FLOAT32: gguf_set_val_f32 (dst, key, gguf_get_val_f32 (src, i)); break;
            case GGUF_TYPE_BOOL:    gguf_set_val_bool(dst, key, gguf_get_val_bool(src, i)); break;
            case GGUF_TYPE_STRING:  gguf_set_val_str (dst, key, gguf_get_val_str (src, i)); break;
            case GGUF_TYPE_UINT64:  gguf_set_val_u64 (dst, key, gguf_get_val_u64 (src, i)); break;
            case GGUF_TYPE_INT64:   gguf_set_val_i64 (dst, key, gguf_get_val_i64 (src, i)); break;
            case GGUF_TYPE_FLOAT64: gguf_set_val_f64 (dst, key, gguf_get_val_f64 (src, i)); break;
            default:
                fprintf(stderr, "warning: skipping KV %s of unsupported type %d\n", key, (int) type);
                break;
        }
    }
}

// write meta.bin: KV of the first shard plus every tensor info in the merged
// order, which is what the loader expects (offsets are computed by gguf)
static bool meta_build(src_model & m, const std::string & path, uint64_t & data_off_out) {
    struct gguf_context * out = gguf_init_empty();
    copy_kv(out, m.gctx[0]);
    for (const src_tensor & t : m.tensors) {
        gguf_add_tensor(out, t.t);
    }
    bool ok = gguf_write_to_file(out, path.c_str(), /*only_meta = */ true);
    if (ok) {
        std::error_code ec;
        data_off_out = (uint64_t) fs::file_size(path, ec);
        if (ec || data_off_out == 0) {
            ok = false;
        }
        for (size_t i = 0; ok && i < m.tensors.size(); ++i) {
            m.tensors[i].v_off = data_off_out + (uint64_t) gguf_get_tensor_offset(out, (int64_t) i);
        }
    }
    gguf_free(out);
    return ok;
}

// manifest version 1 = single file, 2 = one or more source files with per-tensor shard info
static int manifest_version(const json & m) {
    const int v = m.value("version", 0);
    return (v == 1 || v == 2) ? v : 0;
}

static int cmd_split(const std::string & input, std::string out_dir, uint64_t chunk_size, int64_t hot_layers,
                     bool raw_auto, const std::vector<std::string> & raw_names) {
    if (chunk_size == 0 || chunk_size > MAX_CHUNK_SIZE || chunk_size % 4096 != 0) {
        fprintf(stderr, "error: chunk size must be a positive multiple of 4096 (<= 1 GiB)\n");
        return 1;
    }
    if (out_dir.empty()) {
        out_dir = default_out_dir(input);
    }

    src_model m;
    if (!src_open(input, m)) {
        return 1;
    }

    std::error_code ec;
    fs::create_directories(out_dir + "/hot", ec);
    fs::create_directories(out_dir + "/cold", ec);
    if (raw_auto || !raw_names.empty()) {
        fs::create_directories(out_dir + "/raw", ec);
    }
    if (ec) {
        fprintf(stderr, "error: cannot create %s: %s\n", out_dir.c_str(), ec.message().c_str());
        src_close(m);
        return 1;
    }

    // meta.bin holds the merged header, so the folder is self-contained
    uint64_t data_off = 0;
    if (!meta_build(m, out_dir + "/meta.bin", data_off)) {
        fprintf(stderr, "error: cannot write %s/meta.bin\n", out_dir.c_str());
        src_close(m);
        return 1;
    }

    const auto t0 = std::chrono::steady_clock::now();

    printf("hashing %zu source file(s)...\n", m.shards.size());
    fflush(stdout);

    json manifest;
    manifest["version"]     = 2;
    manifest["source"]      = "";
    manifest["sources"]     = json::array();
    manifest["source_size"] = m.total;
    manifest["chunk_size"]  = chunk_size;
    manifest["data_off"]    = data_off;
    manifest["hot_layers"]  = hot_layers;
    manifest["tiers"]       = {{"hot", "hot/"}, {"cold", "cold/"}, {"raw", "raw/"}};
    manifest["tensors"]     = json::array();
    manifest["layer_order"] = json::array();

    for (const src_shard & sh : m.shards) {
        const std::string sha = hash_file(sh.path);
        if (sha.empty()) {
            fprintf(stderr, "error: cannot hash %s\n", sh.path.c_str());
            src_close(m);
            return 1;
        }
        std::error_code sec;
        const fs::path ap = fs::absolute(sh.path, sec);
        const std::string apath = (sec ? fs::path(sh.path) : ap).string();
        if (manifest["source"] == "") {
            manifest["source"] = apath;
        }
        manifest["sources"].push_back({
            {"path", apath},
            {"size", (uint64_t) fs::file_size(sh.path, sec)},
            {"sha256", sha},
        });
    }

    const size_t    n_tensors = m.tensors.size();
    std::vector<char> buf(chunk_size);
    std::map<std::string, uint64_t> tier_bytes;
    std::map<int64_t, std::vector<std::string>> layers;
    uint64_t next_id = 0;

    for (size_t i = 0; i < n_tensors; ++i) {
        const src_tensor & st = m.tensors[i];
        src_shard & sh = m.shards[st.shard];
        const bool named = std::find(raw_names.begin(), raw_names.end(), st.name) != raw_names.end();
        const bool raw = named || (raw_auto && raw_candidate(st));
        const std::string tier = raw ? "raw" : tier_of(st.name, hot_layers);

        json tj;
        tj["name"]   = st.name;
        tj["off"]    = st.v_off;
        tj["size"]   = st.size;
        tj["src"]    = st.shard;
        tj["soff"]   = st.shard_off;
        tj["chunks"] = json::array();

        sha256_hex h;
        sh.f.clear();
        sh.f.seekg((std::streamoff) st.shard_off, std::ios::beg);
        if (!sh.f) {
            fprintf(stderr, "error: seek failed at tensor %s in %s\n", st.name.c_str(), sh.path.c_str());
            src_close(m);
            return 1;
        }

        if (raw) {
            // one file per tensor keeps the rows where a lazy reader expects them
            const std::string rel  = "raw/" + std::to_string(i) + ".bin";
            const std::string path = out_dir + "/" + rel;
            std::ofstream fout(path, std::ios::binary | std::ios::trunc);
            if (!fout) {
                fprintf(stderr, "error: cannot create %s\n", path.c_str());
                src_close(m);
                return 1;
            }
            for (uint64_t pos = 0; pos < st.size; ) {
                const uint64_t len = std::min(chunk_size, st.size - pos);
                sh.f.read(buf.data(), (std::streamsize) len);
                if ((uint64_t) sh.f.gcount() != len) {
                    fprintf(stderr, "error: short read on tensor %s at %" PRIu64 "\n", st.name.c_str(), pos);
                    src_close(m);
                    return 1;
                }
                h.update(buf.data(), (size_t) len);
                fout.write(buf.data(), (std::streamsize) len);
                pos += len;
            }
            fout.close();
            if (!fout) {
                fprintf(stderr, "error: write failed: %s\n", path.c_str());
                src_close(m);
                return 1;
            }
            tj["raw"] = rel;
            tier_bytes["raw"] += st.size;
        } else {
            for (uint64_t pos = 0; pos < st.size; ) {
                const uint64_t len = std::min(chunk_size, st.size - pos);
                sh.f.read(buf.data(), (std::streamsize) len);
                if ((uint64_t) sh.f.gcount() != len) {
                    fprintf(stderr, "error: short read on tensor %s at chunk offset %" PRIu64 "\n", st.name.c_str(), pos);
                    src_close(m);
                    return 1;
                }
                h.update(buf.data(), (size_t) len);

                const std::string chunk_path = out_dir + "/" + tier + "/" + std::to_string(next_id) + ".bin";
                {
                    std::ofstream fout(chunk_path, std::ios::binary | std::ios::trunc);
                    fout.write(buf.data(), (std::streamsize) len);
                    fout.close();
                    if (!fout) {
                        fprintf(stderr, "error: write failed: %s\n", chunk_path.c_str());
                        src_close(m);
                        return 1;
                    }
                }

                json cj;
                cj["tier"]      = tier;
                cj["id"]        = next_id;
                cj["chunk_off"] = pos;
                cj["len"]       = len;
                tj["chunks"].push_back(std::move(cj));

                tier_bytes[tier] += len;
                next_id++;
                pos += len;
            }
        }
        tj["sha256"] = h.hex();

        int64_t il = 0;
        if (blk_index(st.name, il)) {
            layers[il].push_back(st.name);
        }
        manifest["tensors"].push_back(std::move(tj));

        if ((i + 1) % 64 == 0 || i + 1 == n_tensors) {
            printf("  tensors %zu/%zu, chunks %" PRIu64 ", %.1f GiB written\n",
                   i + 1, n_tensors, next_id,
                   (double) (tier_bytes["hot"] + tier_bytes["cold"]) / (1024.0 * 1024.0 * 1024.0));
            fflush(stdout);
        }
    }

    for (const auto & kv : layers) {
        manifest["layer_order"].push_back({{"il", kv.first}, {"tensors", kv.second}});
    }

    const std::string man_path = out_dir + "/manifest.json";
    {
        std::ofstream fm(man_path, std::ios::binary | std::ios::trunc);
        fm << manifest.dump(2) << "\n";
        if (!fm) {
            fprintf(stderr, "error: cannot write %s\n", man_path.c_str());
            src_close(m);
            return 1;
        }
    }
    if (!write_index(out_dir, chunk_size, manifest)) {
        fprintf(stderr, "error: cannot write %s/index.bin\n", out_dir.c_str());
        src_close(m);
        return 1;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("done: %zu tensors, %" PRIu64 " chunks, hot %.1f GiB / cold %.1f GiB / raw %.1f GiB, %.1f s\n",
           n_tensors, next_id,
           (double) tier_bytes["hot"] / (1024.0 * 1024.0 * 1024.0),
           (double) tier_bytes["cold"] / (1024.0 * 1024.0 * 1024.0),
           (double) tier_bytes["raw"] / (1024.0 * 1024.0 * 1024.0),
           secs);
    printf("manifest: %s\n", man_path.c_str());

    src_close(m);
    return 0;
}

static int cmd_verify(const std::string & chunks_dir, std::string input) {
    const std::string man_path = chunks_dir + "/manifest.json";
    std::ifstream fm(man_path, std::ios::binary);
    if (!fm) {
        fprintf(stderr, "error: cannot open %s\n", man_path.c_str());
        return 1;
    }
    json manifest;
    try {
        fm >> manifest;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: bad manifest: %s\n", e.what());
        return 1;
    }
    const int ver = manifest_version(manifest);
    if (ver == 0) {
        fprintf(stderr, "error: unsupported manifest version\n");
        return 1;
    }

    std::vector<std::string> src_paths;
    if (ver == 1) {
        src_paths.push_back(input.empty() ? manifest.value("source", std::string()) : input);
        if (src_paths[0].empty()) {
            fprintf(stderr, "error: source GGUF not given and manifest has no source\n");
            return 1;
        }
    } else {
        for (const auto & s : manifest.at("sources")) {
            src_paths.push_back(s.at("path").get<std::string>());
        }
        if (src_paths.empty()) {
            fprintf(stderr, "error: manifest lists no source files\n");
            return 1;
        }
        if (!input.empty()) {
            if (src_paths.size() > 1) {
                if (!shard_names(input, (uint32_t) src_paths.size(), src_paths)) {
                    fprintf(stderr, "error: cannot derive %zu shard names from %s\n",
                            src_paths.size(), input.c_str());
                    return 1;
                }
            } else {
                src_paths[0] = input;
            }
        }
    }

    std::vector<std::ifstream> srcs(src_paths.size());
    for (size_t i = 0; i < src_paths.size(); ++i) {
        srcs[i].open(src_paths[i], std::ios::binary);
        if (!srcs[i]) {
            fprintf(stderr, "error: cannot open source %s\n", src_paths[i].c_str());
            return 1;
        }
    }

    const uint64_t chunk_size = manifest.value("chunk_size", DEFAULT_CHUNK_SIZE);
    if (chunk_size == 0) {
        fprintf(stderr, "error: bad chunk_size in manifest\n");
        return 1;
    }

    const auto & tensors = manifest["tensors"];
    std::vector<char> buf(chunk_size);
    size_t n_ok = 0, n_fail = 0;

    for (size_t ti = 0; ti < tensors.size(); ++ti) {
        const auto & tj    = tensors[ti];
        const std::string name   = tj.at("name").get<std::string>();
        const uint64_t    off    = tj.contains("soff") ? tj.at("soff").get<uint64_t>()
                                                       : tj.at("off").get<uint64_t>();
        const uint64_t    size   = tj.at("size").get<uint64_t>();
        const std::string expect = tj.at("sha256").get<std::string>();
        const size_t      src_i  = tj.value("src", (size_t) 0);

        if (src_i >= srcs.size()) {
            fprintf(stderr, "FAIL %s: source index %zu out of range\n", name.c_str(), src_i);
            n_fail++;
            continue;
        }

        // hash the tensor range in the source file
        std::string h_src;
        bool src_ok = true;
        std::ifstream & fin = srcs[src_i];
        fin.clear();
        fin.seekg((std::streamoff) off, std::ios::beg);
        if (!fin) {
            src_ok = false;
        } else {
            sha256_hex hs;
            for (uint64_t pos = 0; pos < size && src_ok; ) {
                const uint64_t len = std::min(chunk_size, size - pos);
                fin.read(buf.data(), (std::streamsize) len);
                if ((uint64_t) fin.gcount() != len) {
                    src_ok = false;
                    break;
                }
                hs.update(buf.data(), (size_t) len);
                pos += len;
            }
            if (src_ok) {
                h_src = hs.hex();
            }
        }

        // hash the concatenation of the chunk files, or the raw file alone
        std::string h_chk;
        uint64_t covered = 0;
        bool chk_ok = true;
        if (tj.contains("raw")) {
            const std::string path = chunks_dir + "/" + tj.at("raw").get<std::string>();
            std::ifstream fc(path, std::ios::binary);
            if (!fc) {
                fprintf(stderr, "FAIL %s: missing raw file %s\n", name.c_str(), path.c_str());
                chk_ok = false;
            } else {
                sha256_hex hc;
                for (;;) {
                    fc.read(buf.data(), (std::streamsize) buf.size());
                    const std::streamsize n = fc.gcount();
                    if (n <= 0) {
                        break;
                    }
                    hc.update(buf.data(), (size_t) n);
                    covered += (uint64_t) n;
                }
                if (fc.bad()) {
                    fprintf(stderr, "FAIL %s: read error %s\n", name.c_str(), path.c_str());
                    chk_ok = false;
                }
                h_chk = hc.hex();
            }
        } else {
            sha256_hex hc;
            for (const auto & cj : tj.at("chunks")) {
                const std::string tier = cj.at("tier").get<std::string>();
                const uint64_t    id   = cj.at("id").get<uint64_t>();
                const uint64_t    len  = cj.at("len").get<uint64_t>();
                if (len == 0 || len > chunk_size) {
                    chk_ok = false;
                    break;
                }
                const std::string path = chunks_dir + "/" + tier + "/" + std::to_string(id) + ".bin";
                std::ifstream fc(path, std::ios::binary);
                if (!fc) {
                    fprintf(stderr, "FAIL %s: missing chunk %s\n", name.c_str(), path.c_str());
                    chk_ok = false;
                    break;
                }
                fc.read(buf.data(), (std::streamsize) len);
                if ((uint64_t) fc.gcount() != len) {
                    fprintf(stderr, "FAIL %s: short chunk %s\n", name.c_str(), path.c_str());
                    chk_ok = false;
                    break;
                }
                hc.update(buf.data(), (size_t) len);
                covered += len;
            }
            if (chk_ok) {
                h_chk = hc.hex();
            }
        }

        const bool ok = src_ok && chk_ok && covered == size && h_src == expect && h_chk == expect;
        if (ok) {
            n_ok++;
        } else {
            n_fail++;
            fprintf(stderr, "FAIL %s: size=%" PRIu64 " covered=%" PRIu64 "\n", name.c_str(), size, covered);
            fprintf(stderr, "  manifest=%s\n", expect.c_str());
            if (src_ok) fprintf(stderr, "  source  =%s\n", h_src.c_str());
            if (chk_ok) fprintf(stderr, "  chunks  =%s\n", h_chk.c_str());
        }

        if ((ti + 1) % 64 == 0 || ti + 1 == tensors.size()) {
            printf("  checked %zu/%zu\n", ti + 1, tensors.size());
            fflush(stdout);
        }
    }

    printf("verify: %zu ok, %zu failed (of %zu tensors)\n", n_ok, n_fail, tensors.size());
    return n_fail == 0 ? 0 : 1;
}

// rebuild a loadable GGUF from the chunk folder: header from meta.bin + tensor
// data from chunk files; gaps (alignment padding) are zero-filled
static int cmd_reasm(const std::string & chunks_dir, const std::string & out_path) {
    const std::string man_path = chunks_dir + "/manifest.json";
    std::ifstream fm(man_path, std::ios::binary);
    if (!fm) {
        fprintf(stderr, "error: cannot open %s\n", man_path.c_str());
        return 1;
    }
    json manifest;
    try {
        fm >> manifest;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: bad manifest: %s\n", e.what());
        return 1;
    }
    if (manifest_version(manifest) == 0) {
        fprintf(stderr, "error: unsupported manifest version\n");
        return 1;
    }

    const uint64_t chunk_size = manifest.value("chunk_size", DEFAULT_CHUNK_SIZE);
    if (chunk_size == 0) {
        fprintf(stderr, "error: bad chunk_size in manifest\n");
        return 1;
    }

    std::ifstream fmeta(chunks_dir + "/meta.bin", std::ios::binary);
    if (!fmeta) {
        fprintf(stderr, "error: missing %s/meta.bin (re-run split)\n", chunks_dir.c_str());
        return 1;
    }
    std::vector<char> header((std::istreambuf_iterator<char>(fmeta)), std::istreambuf_iterator<char>());
    if (header.empty()) {
        fprintf(stderr, "error: empty meta.bin\n");
        return 1;
    }

    std::ofstream fout(out_path, std::ios::binary | std::ios::trunc);
    if (!fout) {
        fprintf(stderr, "error: cannot create %s\n", out_path.c_str());
        return 1;
    }
    fout.write(header.data(), (std::streamsize) header.size());

    const auto & tensors = manifest["tensors"];
    std::vector<char> buf(chunk_size);
    std::vector<char> pad(4096, 0);
    uint64_t pos = header.size();
    size_t n_ok = 0, n_fail = 0;

    for (size_t ti = 0; ti < tensors.size(); ++ti) {
        const auto & tj        = tensors[ti];
        const std::string name = tj.at("name").get<std::string>();
        const uint64_t    off  = tj.at("off").get<uint64_t>();
        const std::string expect = tj.at("sha256").get<std::string>();

        if (off < pos) {
            fprintf(stderr, "FAIL %s: off %" PRIu64 " overlaps written data\n", name.c_str(), off);
            n_fail++;
            continue;
        }
        while (pos < off) {
            const uint64_t n = std::min<uint64_t>(pad.size(), off - pos);
            fout.write(pad.data(), (std::streamsize) n);
            pos += n;
        }

        sha256_hex h;
        bool ok = true;
        if (tj.contains("raw")) {
            const std::string path = chunks_dir + "/" + tj.at("raw").get<std::string>();
            std::ifstream fc(path, std::ios::binary);
            if (!fc) {
                fprintf(stderr, "FAIL %s: missing raw file %s\n", name.c_str(), path.c_str());
                ok = false;
            } else {
                for (;;) {
                    fc.read(buf.data(), (std::streamsize) buf.size());
                    const std::streamsize n = fc.gcount();
                    if (n <= 0) {
                        break;
                    }
                    h.update(buf.data(), (size_t) n);
                    fout.write(buf.data(), n);
                    pos += (uint64_t) n;
                }
                if (fc.bad()) {
                    fprintf(stderr, "FAIL %s: read error %s\n", name.c_str(), path.c_str());
                    ok = false;
                }
            }
        } else {
            for (const auto & cj : tj.at("chunks")) {
                const std::string tier = cj.at("tier").get<std::string>();
                const uint64_t    id   = cj.at("id").get<uint64_t>();
                const uint64_t    len  = cj.at("len").get<uint64_t>();
                const std::string path = chunks_dir + "/" + tier + "/" + std::to_string(id) + ".bin";
                std::ifstream fc(path, std::ios::binary);
                if (!fc) {
                    fprintf(stderr, "FAIL %s: missing chunk %s\n", name.c_str(), path.c_str());
                    ok = false;
                    break;
                }
                fc.read(buf.data(), (std::streamsize) len);
                if ((uint64_t) fc.gcount() != len) {
                    fprintf(stderr, "FAIL %s: short chunk %s\n", name.c_str(), path.c_str());
                    ok = false;
                    break;
                }
                h.update(buf.data(), (size_t) len);
                fout.write(buf.data(), (std::streamsize) len);
                pos += len;
            }
        }
        if (!ok) {
            n_fail++;
            continue;
        }
        if (h.hex() != expect) {
            fprintf(stderr, "FAIL %s: sha256 mismatch while writing\n", name.c_str());
            n_fail++;
            continue;
        }
        n_ok++;

        if ((ti + 1) % 64 == 0 || ti + 1 == tensors.size()) {
            printf("  wrote %zu/%zu, %.1f GiB\n", ti + 1, tensors.size(),
                   (double) pos / (1024.0 * 1024.0 * 1024.0));
            fflush(stdout);
        }
    }

    // original file may have alignment padding after the last tensor
    // (a split source has a different layout: meta.bin is a merged header)
    const uint64_t src_size = manifest.value("version", 0) == 1
        ? manifest.value("source_size", (uint64_t) 0)
        : (uint64_t) 0;
    if (src_size > pos) {
        while (pos < src_size) {
            const uint64_t n = std::min<uint64_t>(pad.size(), src_size - pos);
            fout.write(pad.data(), (std::streamsize) n);
            pos += n;
        }
    }

    fout.close();
    if (!fout) {
        fprintf(stderr, "error: write failed on %s\n", out_path.c_str());
        return 1;
    }

    printf("reasm: %zu ok, %zu failed -> %s (%.1f GiB)\n",
           n_ok, n_fail, out_path.c_str(),
           (double) pos / (1024.0 * 1024.0 * 1024.0));
    if (n_fail > 0) {
        return 1;
    }

    // full-file proof: reassembled sha256 must equal the original source
    printf("hashing reassembled file...\n");
    fflush(stdout);
    const std::string got = hash_file(out_path);
    const std::string exp = manifest.value("source_sha256", "");
    if (exp.empty()) {
        printf("manifest has no source_sha256, file sha256 = %s\n", got.c_str());
        return 0;
    }
    if (got == exp) {
        printf("file sha256 MATCHES source\n");
        return 0;
    }
    printf("file sha256 differs from source:\n  source = %s\n  file   = %s\n", exp.c_str(), got.c_str());
    return 1;
}

// binary twin of manifest.json so the core loader needs no json parser
// (little endian; magic, version, n_tensors, chunk_size, then records)
static bool write_index(const std::string & dir, uint64_t chunk_size, const json & manifest) {
    const auto & tensors = manifest["tensors"];
    std::ofstream f(dir + "/index.bin", std::ios::binary | std::ios::trunc);
    if (!f) {
        return false;
    }
    const char magic[8] = {'G', 'G', 'U', 'F', 'C', 'H', 'K', 0};
    const uint32_t version = 2;
    const uint32_t n = (uint32_t) tensors.size();
    const uint64_t source_size = manifest.value("source_size", (uint64_t) 0);
    f.write(magic, 8);
    f.write((const char *) &version, 4);
    f.write((const char *) &n, 4);
    f.write((const char *) &chunk_size, 8);
    f.write((const char *) &source_size, 8);
    for (const auto & j : tensors) {
        const std::string name  = j.at("name").get<std::string>();
        const uint32_t    nlen  = (uint32_t) name.size();
        const uint64_t    size  = j.at("size").get<uint64_t>();
        const std::string raw   = j.value("raw", std::string());
        const uint32_t    rlen  = (uint32_t) raw.size();
        uint64_t c0   = 0;
        uint32_t tier = 0;
        if (raw.empty()) {
            c0   = j.at("chunks").at(0).at("id").get<uint64_t>();
            tier = j.at("chunks").at(0).at("tier").get<std::string>() == "cold" ? 1 : 0;
        }
        f.write((const char *) &nlen, 4);
        f.write(name.data(), name.size());
        f.write((const char *) &size, 8);
        f.write((const char *) &c0, 8);
        f.write((const char *) &tier, 4);
        f.write((const char *) &rlen, 4);
        if (rlen > 0) {
            f.write(raw.data(), raw.size());
        }
    }
    return (bool) f;
}

static int cmd_readbench(const std::string & chunks_dir, bool verify, bool use_index, bool use_range) {
    uint64_t chunk_size = DEFAULT_CHUNK_SIZE;
    std::vector<chunk_io_tensor> ts;
    json manifest;

    if (!use_index || verify) {
        std::ifstream fm(chunks_dir + "/manifest.json", std::ios::binary);
        if (!fm) {
            fprintf(stderr, "error: cannot open %s/manifest.json\n", chunks_dir.c_str());
            return 1;
        }
        try {
            fm >> manifest;
        } catch (const std::exception & e) {
            fprintf(stderr, "error: bad manifest: %s\n", e.what());
            return 1;
        }
        if (manifest_version(manifest) == 0) {
            fprintf(stderr, "error: unsupported manifest version\n");
            return 1;
        }
    }

    if (use_index) {
        uint64_t source_size = 0;
        if (!chunk_load_index(chunks_dir, chunk_size, source_size, ts)) {
            return 1;
        }
        if (verify && ts.size() != manifest["tensors"].size()) {
            fprintf(stderr, "error: index has %zu tensors, manifest %zu\n",
                    ts.size(), manifest["tensors"].size());
            return 1;
        }
    } else {
        chunk_size = manifest.value("chunk_size", DEFAULT_CHUNK_SIZE);
        for (const auto & j : manifest["tensors"]) {
            chunk_io_tensor t;
            t.name  = j.at("name").get<std::string>();
            t.off   = j.at("off").get<uint64_t>();
            t.size  = j.at("size").get<uint64_t>();
            if (j.contains("raw")) {
                t.raw = j.at("raw").get<std::string>();
            } else {
                const auto & c0 = j.at("chunks").at(0);
                t.tier   = c0.at("tier").get<std::string>() == "cold" ? 1 : 0;
                t.chunk0 = c0.at("id").get<uint64_t>();
            }
            ts.push_back(std::move(t));
        }
    }

    uint64_t max_size = 0;
    uint64_t total = 0;
    size_t   n_raw = 0;
    for (const auto & t : ts) {
        if (!t.raw.empty()) {
            n_raw++; // raw tensors are mapped, not read in chunks
            continue;
        }
        max_size = std::max(max_size, t.size);
        total   += t.size;
    }

    chunk_reader rd;
    rd.set_index(chunk_size, ts);
    if (!rd.open(chunks_dir)) {
        return 1;
    }

    std::vector<char> buf(max_size);
    size_t n_ok = 0, n_fail = 0;
    const auto t0 = std::chrono::steady_clock::now();

    for (size_t i = 0; i < ts.size(); ++i) {
        if (!ts[i].raw.empty()) {
            continue;
        }
        const bool ok_read = use_range
            ? rd.read_range(i, 0, ts[i].size, buf.data())
            : rd.read_tensor(i, buf.data());
        if (!ok_read) {
            fprintf(stderr, "FAIL read %s\n", ts[i].name.c_str());
            n_fail++;
            continue;
        }
        if (verify) {
            sha256_hex h;
            h.update(buf.data(), (size_t) ts[i].size);
            if (h.hex() != manifest["tensors"][i].at("sha256").get<std::string>()) {
                fprintf(stderr, "FAIL sha256 %s\n", ts[i].name.c_str());
                n_fail++;
                continue;
            }
        }
        n_ok++;
        if ((i + 1) % 64 == 0 || i + 1 == ts.size()) {
            printf("  read %zu/%zu, %.1f GiB\n", i + 1, ts.size(),
                   (double) rd.bytes_read() / (1024.0 * 1024.0 * 1024.0));
            fflush(stdout);
        }
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double mbs  = secs > 0 ? (double) rd.bytes_read() / (1024.0 * 1024.0) / secs : 0.0;
    printf("read-bench: %zu tensors, %.2f GiB, %.1f s -> %.1f MB/s (direct io, %s, %s, %s, %zu raw skipped)\n",
           ts.size(), (double) total / (1024.0 * 1024.0 * 1024.0), secs, mbs,
           use_index ? "index.bin" : "manifest",
           use_range ? "read_range" : "read_tensor",
           verify ? "sha256 ok" : "no verify", n_raw);
    printf("  opens: %" PRIu64 ", read: %" PRIu64 " bytes, ok %zu, fail %zu\n",
           rd.files_opened(), rd.bytes_read(), n_ok, n_fail);
    return n_fail == 0 ? 0 : 1;
}

// write index.bin for an existing folder that only has manifest.json
static int cmd_reindex(const std::string & chunks_dir) {
    std::ifstream fm(chunks_dir + "/manifest.json", std::ios::binary);
    if (!fm) {
        fprintf(stderr, "error: cannot open %s/manifest.json\n", chunks_dir.c_str());
        return 1;
    }
    json manifest;
    try {
        fm >> manifest;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: bad manifest: %s\n", e.what());
        return 1;
    }
    if (manifest_version(manifest) == 0) {
        fprintf(stderr, "error: unsupported manifest version\n");
        return 1;
    }
    const uint64_t chunk_size = manifest.value("chunk_size", DEFAULT_CHUNK_SIZE);
    if (!write_index(chunks_dir, chunk_size, manifest)) {
        fprintf(stderr, "error: cannot write %s/index.bin\n", chunks_dir.c_str());
        return 1;
    }
    printf("index: %zu tensors -> %s/index.bin\n", manifest["tensors"].size(), chunks_dir.c_str());
    return 0;
}

static void usage(const char * argv0) {
    printf("usage:\n");
    printf("  %s split <input.gguf> [-o <dir>] [-c <chunk_size>] [-l <hot_layers>] [-r none|auto]\n", argv0);
    printf("  %s verify <chunks_dir> [input.gguf]\n", argv0);
    printf("  %s reasm <chunks_dir> <out.gguf>\n", argv0);
    printf("  %s read-bench <chunks_dir> [--no-verify]\n", argv0);
    printf("  %s reindex <chunks_dir>\n", argv0);
    printf("\n");
    printf("  -o  output dir (default: <input>.chunks)\n");
    printf("  -c  chunk size in bytes, multiple of 4096 (default 4194304)\n");
    printf("  -l  expert tensors (ffn_*_exps) of blk.N with N >= <hot_layers> go to cold tier\n");
    printf("      (default 0 = all experts cold; all other tensors are hot)\n");
    printf("  -r  auto (default) keeps a gather table with rows <= 1 KiB and >= 1 GiB as one\n");
    printf("      file in raw/, which the loader maps row by row; none chunks every tensor;\n");
    printf("      or a comma separated tensor list that must go to raw/\n");
    printf("  verify: per-tensor sha256 of source vs chunk files (design 5 criterion)\n");
    printf("  reasm: rebuild a GGUF from the folder and check the full-file sha256\n");
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }
    const std::string cmd = argv[1];

    if (cmd == "split") {
        if (argc < 3) {
            usage(argv[0]);
            return 1;
        }
        const std::string input = argv[2];
        std::string out_dir;
        uint64_t chunk_size = DEFAULT_CHUNK_SIZE;
        int64_t  hot_layers = DEFAULT_HOT_LAYERS;
        bool     raw_auto   = true;
        std::vector<std::string> raw_names;
        for (int i = 3; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> const char * {
                if (i + 1 >= argc) {
                    fprintf(stderr, "error: %s needs a value\n", a.c_str());
                    exit(1);
                }
                return argv[++i];
            };
            if (a == "-o") {
                out_dir = next();
            } else if (a == "-c") {
                chunk_size = strtoull(next(), nullptr, 0);
            } else if (a == "-l") {
                hot_layers = strtoll(next(), nullptr, 0);
            } else if (a == "-r") {
                const std::string v = next();
                if (v == "none") {
                    raw_auto = false;
                } else if (v != "auto") {
                    raw_auto = false;
                    size_t pos = 0;
                    while (pos <= v.size()) {
                        const size_t comma = v.find(',', pos);
                        const std::string name = v.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                        if (name.empty()) {
                            fprintf(stderr, "error: -r takes auto, none, or a comma separated tensor list\n");
                            return 1;
                        }
                        raw_names.push_back(name);
                        if (comma == std::string::npos) {
                            break;
                        }
                        pos = comma + 1;
                    }
                }
            } else {
                fprintf(stderr, "error: unknown argument %s\n", a.c_str());
                return 1;
            }
        }
        return cmd_split(input, out_dir, chunk_size, hot_layers, raw_auto, raw_names);
    }

    if (cmd == "verify") {
        if (argc < 3) {
            usage(argv[0]);
            return 1;
        }
        const std::string chunks_dir = argv[2];
        const std::string input = argc > 3 ? argv[3] : "";
        return cmd_verify(chunks_dir, input);
    }

    if (cmd == "reasm") {
        if (argc < 4) {
            usage(argv[0]);
            return 1;
        }
        return cmd_reasm(argv[2], argv[3]);
    }

    if (cmd == "read-bench") {
        if (argc < 3) {
            usage(argv[0]);
            return 1;
        }
        bool verify = true;
        bool use_index = false;
        bool use_range = false;
        for (int i = 3; i < argc; ++i) {
            if (std::string(argv[i]) == "--no-verify") {
                verify = false;
            } else if (std::string(argv[i]) == "--index") {
                use_index = true;
            } else if (std::string(argv[i]) == "--range") {
                use_range = true;
            } else {
                fprintf(stderr, "error: unknown argument %s\n", argv[i]);
                return 1;
            }
        }
        return cmd_readbench(argv[2], verify, use_index, use_range);
    }

    if (cmd == "reindex") {
        if (argc < 3) {
            usage(argv[0]);
            return 1;
        }
        return cmd_reindex(argv[2]);
    }

    usage(argv[0]);
    return 1;
}
