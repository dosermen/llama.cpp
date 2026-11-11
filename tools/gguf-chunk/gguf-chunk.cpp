// gguf-chunk: split a GGUF into tiered 1 MiB chunks + manifest.json (stage G splitter)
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

static constexpr uint64_t DEFAULT_CHUNK_SIZE = 1048576; // design 4.4: 1 MiB, 4096 aligned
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

static int cmd_split(const std::string & input, std::string out_dir, uint64_t chunk_size, int64_t hot_layers) {
    if (chunk_size == 0 || chunk_size > MAX_CHUNK_SIZE || chunk_size % 4096 != 0) {
        fprintf(stderr, "error: chunk size must be a positive multiple of 4096 (<= 1 GiB)\n");
        return 1;
    }
    if (out_dir.empty()) {
        out_dir = default_out_dir(input);
    }

    struct ggml_context * ctx_meta = nullptr;
    struct gguf_init_params params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx_meta,
    };
    struct gguf_context * ctx_gguf = gguf_init_from_file(input.c_str(), params);
    if (!ctx_gguf) {
        fprintf(stderr, "error: failed to read %s\n", input.c_str());
        return 1;
    }

    std::error_code ec;
    fs::create_directories(out_dir + "/hot", ec);
    fs::create_directories(out_dir + "/cold", ec);
    if (ec) {
        fprintf(stderr, "error: cannot create %s: %s\n", out_dir.c_str(), ec.message().c_str());
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        return 1;
    }

    const size_t data_off = gguf_get_data_offset(ctx_gguf);
    if (data_off == 0) {
        fprintf(stderr, "error: no tensor data in %s\n", input.c_str());
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        return 1;
    }

    // header (magic + KV + tensor infos) so the folder is self-contained
    {
        std::vector<char> header(data_off);
        std::ifstream fsrc(input, std::ios::binary);
        fsrc.read(header.data(), (std::streamsize) data_off);
        if (!fsrc || (size_t) fsrc.gcount() != data_off) {
            fprintf(stderr, "error: cannot read GGUF header of %s\n", input.c_str());
            gguf_free(ctx_gguf);
            ggml_free(ctx_meta);
            return 1;
        }
        std::ofstream fmh(out_dir + "/meta.bin", std::ios::binary | std::ios::trunc);
        fmh.write(header.data(), (std::streamsize) data_off);
        if (!fmh) {
            fprintf(stderr, "error: cannot write %s/meta.bin\n", out_dir.c_str());
            gguf_free(ctx_gguf);
            ggml_free(ctx_meta);
            return 1;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();

    printf("hashing source...\n");
    fflush(stdout);
    const std::string src_sha = hash_file(input);
    if (src_sha.empty()) {
        fprintf(stderr, "error: cannot hash %s\n", input.c_str());
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        return 1;
    }

    std::ifstream fin(input, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "error: cannot open %s\n", input.c_str());
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        return 1;
    }

    std::error_code aec;
    const fs::path src_abs = fs::absolute(input, aec);

    json manifest;
    manifest["version"]       = 1;
    manifest["source"]        = (aec ? fs::path(input) : src_abs).string();
    manifest["source_sha256"] = src_sha;
    manifest["source_size"]   = (uint64_t) fs::file_size(src_abs, aec);
    manifest["chunk_size"]    = chunk_size;
    manifest["data_off"]      = (uint64_t) data_off;
    manifest["hot_layers"]    = hot_layers;
    manifest["tiers"]         = {{"hot", "hot/"}, {"cold", "cold/"}};
    manifest["tensors"]       = json::array();
    manifest["layer_order"]   = json::array();

    const int64_t   n_tensors = gguf_get_n_tensors(ctx_gguf);
    std::vector<char> buf(chunk_size);
    std::map<std::string, uint64_t> tier_bytes;
    std::map<int64_t, std::vector<std::string>> layers;
    uint64_t next_id = 0;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        struct ggml_tensor * t = ggml_get_tensor(ctx_meta, name);
        if (!t) {
            fprintf(stderr, "error: no metadata for tensor %s\n", name);
            gguf_free(ctx_gguf);
            ggml_free(ctx_meta);
            return 1;
        }
        const uint64_t size = ggml_nbytes(t);
        const uint64_t off  = (uint64_t) data_off + gguf_get_tensor_offset(ctx_gguf, i);
        const std::string tier = tier_of(name, hot_layers);

        json tj;
        tj["name"]   = name;
        tj["off"]    = off;
        tj["size"]   = size;
        tj["chunks"] = json::array();

        sha256_hex h;
        fin.clear();
        fin.seekg((std::streamoff) off, std::ios::beg);
        if (!fin) {
            fprintf(stderr, "error: seek failed at tensor %s\n", name);
            gguf_free(ctx_gguf);
            ggml_free(ctx_meta);
            return 1;
        }

        for (uint64_t pos = 0; pos < size; ) {
            const uint64_t len = std::min(chunk_size, size - pos);
            fin.read(buf.data(), (std::streamsize) len);
            if ((uint64_t) fin.gcount() != len) {
                fprintf(stderr, "error: short read on tensor %s at chunk offset %" PRIu64 "\n", name, pos);
                gguf_free(ctx_gguf);
                ggml_free(ctx_meta);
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
                    gguf_free(ctx_gguf);
                    ggml_free(ctx_meta);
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
        tj["sha256"] = h.hex();

        int64_t il = 0;
        if (blk_index(name, il)) {
            layers[il].push_back(name);
        }
        manifest["tensors"].push_back(std::move(tj));

        if ((i + 1) % 64 == 0 || i + 1 == n_tensors) {
            printf("  tensors %" PRIi64 "/%" PRIi64 ", chunks %" PRIu64 ", %.1f GiB written\n",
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
            gguf_free(ctx_gguf);
            ggml_free(ctx_meta);
            return 1;
        }
    }
    if (!write_index(out_dir, chunk_size, manifest)) {
        fprintf(stderr, "error: cannot write %s/index.bin\n", out_dir.c_str());
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        return 1;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("done: %" PRIi64 " tensors, %" PRIu64 " chunks, hot %.1f GiB / cold %.1f GiB, %.1f s\n",
           n_tensors, next_id,
           (double) tier_bytes["hot"] / (1024.0 * 1024.0 * 1024.0),
           (double) tier_bytes["cold"] / (1024.0 * 1024.0 * 1024.0),
           secs);
    printf("manifest: %s\n", man_path.c_str());

    gguf_free(ctx_gguf);
    ggml_free(ctx_meta);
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
    if (manifest.value("version", 0) != 1) {
        fprintf(stderr, "error: unsupported manifest version\n");
        return 1;
    }

    if (input.empty()) {
        input = manifest.value("source", "");
    }
    if (input.empty()) {
        fprintf(stderr, "error: source GGUF not given and manifest has no source\n");
        return 1;
    }

    std::ifstream fin(input, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "error: cannot open source %s\n", input.c_str());
        return 1;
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
        const uint64_t    off    = tj.at("off").get<uint64_t>();
        const uint64_t    size   = tj.at("size").get<uint64_t>();
        const std::string expect = tj.at("sha256").get<std::string>();

        // hash the tensor range in the source file
        std::string h_src;
        bool src_ok = true;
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

        // hash the concatenation of the chunk files
        std::string h_chk;
        uint64_t covered = 0;
        bool chk_ok = true;
        {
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
    if (manifest.value("version", 0) != 1) {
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
    const uint64_t src_size = manifest.value("source_size", (uint64_t) 0);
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
    const uint32_t version = 1;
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
        const uint64_t    c0    = j.at("chunks").at(0).at("id").get<uint64_t>();
        const uint32_t    tier  = j.at("chunks").at(0).at("tier").get<std::string>() == "cold" ? 1 : 0;
        f.write((const char *) &nlen, 4);
        f.write(name.data(), name.size());
        f.write((const char *) &size, 8);
        f.write((const char *) &c0, 8);
        f.write((const char *) &tier, 4);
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
        if (manifest.value("version", 0) != 1) {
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
            const auto & c0 = j.at("chunks").at(0);
            t.tier   = c0.at("tier").get<std::string>() == "cold" ? 1 : 0;
            t.chunk0 = c0.at("id").get<uint64_t>();
            ts.push_back(std::move(t));
        }
    }

    uint64_t max_size = 0;
    uint64_t total = 0;
    for (const auto & t : ts) {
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
    printf("read-bench: %zu tensors, %.2f GiB, %.1f s -> %.1f MB/s (direct io, %s, %s, %s)\n",
           ts.size(), (double) total / (1024.0 * 1024.0 * 1024.0), secs, mbs,
           use_index ? "index.bin" : "manifest",
           use_range ? "read_range" : "read_tensor",
           verify ? "sha256 ok" : "no verify");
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
    if (manifest.value("version", 0) != 1) {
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
    printf("  %s split <input.gguf> [-o <dir>] [-c <chunk_size>] [-l <hot_layers>]\n", argv0);
    printf("  %s verify <chunks_dir> [input.gguf]\n", argv0);
    printf("  %s reasm <chunks_dir> <out.gguf>\n", argv0);
    printf("  %s read-bench <chunks_dir> [--no-verify]\n", argv0);
    printf("  %s reindex <chunks_dir>\n", argv0);
    printf("\n");
    printf("  -o  output dir (default: <input>.chunks)\n");
    printf("  -c  chunk size in bytes, multiple of 4096 (default 1048576)\n");
    printf("  -l  expert tensors (ffn_*_exps) of blk.N with N >= <hot_layers> go to cold tier\n");
    printf("      (default 0 = all experts cold; all other tensors are hot)\n");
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
            } else {
                fprintf(stderr, "error: unknown argument %s\n", a.c_str());
                return 1;
            }
        }
        return cmd_split(input, out_dir, chunk_size, hot_layers);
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
