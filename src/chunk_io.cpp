// chunk_io: direct io reader for chunk folders (stage G-1)
// Windows: FILE_FLAG_NO_BUFFERING; other: O_DIRECT. Both require sector
// aligned buffer + length, reads past eof return a short count (design 4.4).
//
// Pipeline (design 4.4): a small pool of worker threads issues direct reads
// with queue depth QD, prefetch() stages the first X chunks of the next
// tensor into a cache while the current one is consumed. readahead 0 + qd 1
// keeps the plain single thread path.

#include "chunk_io.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <unordered_map>

namespace fs = std::filesystem;

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define IO_INVALID_HANDLE ((void *) (intptr_t) -1)
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#define IO_INVALID_HANDLE ((void *) (intptr_t) -1)
#endif

static void * io_alloc(size_t alignment, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    return std::aligned_alloc(alignment, size);
#endif
}

void chunk_reader::io_free(void * p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

chunk_reader::pf_entry::~pf_entry() {
    io_free(buf);
}

chunk_reader::~chunk_reader() {
    {
        std::lock_guard<std::mutex> lk(job_mu);
        stopping = true;
    }
    job_cv.notify_all();
    for (auto & w : workers) {
        if (w.joinable()) {
            w.join();
        }
    }
    workers.clear();
    {
        std::lock_guard<std::mutex> lk(pf_mu);
        pf.clear();
    }
    close_all();
    io_free(aligned_buf);
    aligned_buf = nullptr;
}

bool chunk_load_index(const std::string & dir, uint64_t & chunk_size, uint64_t & source_size, std::vector<chunk_io_tensor> & out) {
    const std::string path = dir + "/index.bin";
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "chunk_io: missing %s (run reindex)\n", path.c_str());
        return false;
    }

    auto rd = [&](void * p, size_t n) -> bool { return fread(p, 1, n, f) == n; };
    auto rd_u32 = [&](uint32_t & v) { return rd(&v, 4); };
    auto rd_u64 = [&](uint64_t & v) { return rd(&v, 8); };

    char magic[8] = {};
    uint32_t version = 0, n_tensors = 0;
    bool ok = rd(magic, 8) && std::memcmp(magic, "GGUFCHK", 7) == 0 &&
              rd_u32(version) && (version == 1 || version == 2) &&
              rd_u32(n_tensors) &&
              rd_u64(chunk_size) &&
              rd_u64(source_size);
    if (ok) {
        out.clear();
        out.reserve(n_tensors);
        for (uint32_t i = 0; i < n_tensors && ok; ++i) {
            uint32_t name_len = 0;
            chunk_io_tensor t;
            uint32_t tier = 0;
            ok = rd_u32(name_len) && name_len > 0 && name_len < 4096;
            if (ok) {
                t.name.resize(name_len);
                ok = rd(&t.name[0], name_len);
            }
            ok = ok && rd_u64(t.size) && rd_u64(t.chunk0) && rd_u32(tier);
            t.tier = tier == 0 ? 0 : 1;
            if (ok && version >= 2) {
                uint32_t raw_len = 0;
                ok = rd_u32(raw_len) && raw_len < 4096;
                if (ok && raw_len > 0) {
                    t.raw.resize(raw_len);
                    ok = rd(&t.raw[0], raw_len);
                }
            }
            if (ok) {
                out.push_back(std::move(t));
            }
        }
    }
    fclose(f);
    if (!ok) {
        fprintf(stderr, "chunk_io: bad index %s\n", path.c_str());
        return false;
    }
    return true;
}

void chunk_reader::set_index(uint64_t cs, std::vector<chunk_io_tensor> ts) {
    chunk_size = cs;
    tensors    = std::move(ts);
    by_name.clear();
    by_name.reserve(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        by_name.emplace(tensors[i].name, i);
    }
}

size_t chunk_reader::find_tensor(const std::string & name) const {
    auto it = by_name.find(name);
    return it == by_name.end() ? npos : it->second;
}

bool chunk_reader::open(const std::string & dir_in) {
    dir = dir_in;
    if (chunk_size == 0 || tensors.empty()) {
        fprintf(stderr, "chunk_io: index not set\n");
        return false;
    }

    // sector size of the target volume (no buffering requires this alignment)
    sector = 4096;
#ifdef _WIN32
    {
        std::wstring root = fs::path(dir).root_name().wstring();
        if (!root.empty()) {
            DWORD spc = 0, bps = 0, fc = 0, nc = 0;
            if (GetDiskFreeSpaceW(root.c_str(), &spc, &bps, &fc, &nc) && bps > 0) {
                sector = (size_t) bps;
            }
        }
    }
#endif
    if (sector < 512) {
        sector = 512;
    }

    aligned_size = std::max<uint64_t>(chunk_size, sector);
    aligned_size = (aligned_size + sector - 1) / sector * sector;
    aligned_buf  = io_alloc(sector, aligned_size);
    if (!aligned_buf) {
        fprintf(stderr, "chunk_io: alloc failed\n");
        return false;
    }
    return true;
}

void chunk_reader::set_readahead(int readahead, int qd) {
    ra_depth  = std::max(0, std::min(readahead, 4096));
    ra_qd     = std::max(1, std::min(qd, 64));
    pipeline  = ra_depth > 0 || ra_qd > 1;
}

void * chunk_reader::acquire_fd(const std::string & path) {
    std::lock_guard<std::mutex> lk(fd_mu);

    auto it = fd_map.find(path);
    if (it != fd_map.end()) {
        fd_busy.insert(it->second);
        return it->second;
    }

    if (fd_lru.size() >= max_open_fds) {
        // close the oldest idle handle, busy ones are skipped
        for (auto vit = fd_lru.begin(); vit != fd_lru.end(); ++vit) {
            if (fd_busy.count(vit->second) != 0) {
                continue;
            }
#ifdef _WIN32
            CloseHandle((HANDLE) vit->second);
#else
            close((int) (intptr_t) vit->second);
#endif
            fd_map.erase(vit->first);
            fd_lru.erase(vit);
            break;
        }
    }

    void * h = IO_INVALID_HANDLE;
#ifdef _WIN32
    h = CreateFileW(fs::path(path).c_str(), GENERIC_READ, FILE_SHARE_READ,
                    nullptr, OPEN_EXISTING,
                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == IO_INVALID_HANDLE) {
        fprintf(stderr, "chunk_io: open failed %s (err %lu)\n", path.c_str(), GetLastError());
        return nullptr;
    }
#else
    int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
        fd = open(path.c_str(), O_RDONLY); // fallback if the fs rejects o_direct
        if (fd < 0) {
            fprintf(stderr, "chunk_io: open failed %s\n", path.c_str());
            return nullptr;
        }
    }
    h = (void *) (intptr_t) fd;
#endif
    stats_opens++;
    fd_map.emplace(path, h);
    fd_lru.emplace_back(path, h);
    fd_busy.insert(h);
    return h;
}

void chunk_reader::release_fd(void * h) {
    std::lock_guard<std::mutex> lk(fd_mu);
    fd_busy.erase(h);
}

void chunk_reader::close_all() {
    for (auto & e : fd_lru) {
        void * h = e.second;
        if (h == IO_INVALID_HANDLE) {
            continue;
        }
#ifdef _WIN32
        CloseHandle((HANDLE) h);
#else
        close((int) (intptr_t) h);
#endif
        e.second = IO_INVALID_HANDLE;
    }
    fd_lru.clear();
    fd_map.clear();
    fd_busy.clear();
}

bool chunk_reader::read_chunk_raw(uint64_t id, const std::string & tier, uint64_t len, void * buf) {
    if (!buf) {
        return false;
    }
    const std::string path = dir + "/" + tier + "/" + std::to_string(id) + ".bin";

    void * h = acquire_fd(path);
    if (!h) {
        return false;
    }
    // hold the handle busy slot until the read is done (eviction skips busy)
    struct fd_guard {
        chunk_reader * r;
        void * h;
        ~fd_guard() { r->release_fd(h); }
    } guard{this, h};

    // no buffering: round the length up to the sector, short read at eof is ok
    const uint64_t len_round = (len + sector - 1) / sector * sector;
    if (len_round > aligned_size) {
        fprintf(stderr, "chunk_io: chunk too big %" PRIu64 " > %" PRIu64 "\n", len_round, aligned_size);
        return false;
    }

#ifdef _WIN32
    // lru handles keep their file position, always read from the start
    LARGE_INTEGER zero;
    zero.QuadPart = 0;
    if (!SetFilePointerEx((HANDLE) h, zero, nullptr, FILE_BEGIN)) {
        fprintf(stderr, "chunk_io: seek failed %s (err %lu)\n", path.c_str(), GetLastError());
        return false;
    }
    DWORD n = 0;
    if (!ReadFile((HANDLE) h, buf, (DWORD) len_round, &n, nullptr)) {
        fprintf(stderr, "chunk_io: read failed %s (err %lu)\n", path.c_str(), GetLastError());
        return false;
    }
    if ((uint64_t) n < len) {
        LARGE_INTEGER fsz;
        GetFileSizeEx((HANDLE) h, &fsz);
        fprintf(stderr, "chunk_io: short read %s: %lu < %" PRIu64 " (size %lld, err %lu)\n",
                path.c_str(), n, len, (long long) fsz.QuadPart, GetLastError());
        return false;
    }
#else
    const ssize_t n = pread((int) (intptr_t) h, buf, (size_t) len_round, 0);
    if (n < 0 || (uint64_t) n < len) {
        fprintf(stderr, "chunk_io: short read %s\n", path.c_str());
        return false;
    }
#endif

    stats_bytes += len;
    return true;
}

// raw tier: one file holds the whole tensor, so no alignment or chunk math applies
bool chunk_reader::read_raw(const chunk_io_tensor & t, uint64_t offs, uint64_t len, void * dst) {
    const std::string path = dir + "/" + t.raw;

    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "chunk_io: open failed %s\n", path.c_str());
        return false;
    }
#ifdef _WIN32
    const bool seek_ok = _fseeki64(f, (__int64) offs, SEEK_SET) == 0;
#else
    const bool seek_ok = fseeko(f, (off_t) offs, SEEK_SET) == 0;
#endif
    const bool ok = seek_ok && fread(dst, 1, (size_t) len, f) == (size_t) len;
    fclose(f);
    if (!ok) {
        fprintf(stderr, "chunk_io: raw read failed %s at %" PRIu64 "\n", path.c_str(), offs);
        return false;
    }

    stats_bytes += len;
    return true;
}

void chunk_reader::ensure_pool() {
    std::lock_guard<std::mutex> lk(job_mu);
    if (!workers.empty() || stopping) {
        return;
    }
    for (int i = 0; i < ra_qd; ++i) {
        workers.emplace_back(&chunk_reader::worker_loop, this);
    }
}

void chunk_reader::worker_loop() {
    void * wbuf = io_alloc(sector, aligned_size);
    if (!wbuf) {
        fprintf(stderr, "chunk_io: worker scratch alloc failed\n");
    }
    for (;;) {
        std::function<void(void *)> job;
        {
            std::unique_lock<std::mutex> lk(job_mu);
            job_cv.wait(lk, [this] { return stopping || !jobs.empty(); });
            if (jobs.empty()) {
                break; // stopping and drained
            }
            job = std::move(jobs.front());
            jobs.pop_front();
        }
        job(wbuf); // null wbuf: the job reports failure itself
    }
    io_free(wbuf);
}

void chunk_reader::prefetch(const std::string & name) {
    if (!pipeline || ra_depth <= 0) {
        return;
    }
    const size_t ti = find_tensor(name);
    if (ti == npos) {
        return;
    }
    const auto & t = tensors[ti];
    if (!t.raw.empty()) {
        return; // raw tensors are mapped, not staged
    }
    const std::string tier = t.tier == 0 ? "hot" : "cold";

    ensure_pool();

    // stage up to ra_depth chunks of this tensor, cache slots are limited
    struct fill_t { uint64_t id; uint64_t clen; };
    std::vector<fill_t> fills;
    {
        std::lock_guard<std::mutex> lk(pf_mu);
        uint64_t id   = t.chunk0;
        uint64_t pos  = 0;
        while (pos < t.size && (int) pf.size() < ra_depth) {
            const uint64_t clen = std::min<uint64_t>(chunk_size, t.size - pos);
            if (pf.find(id) == pf.end()) {
                pf_entry & e = pf[id];
                e.buf = io_alloc(sector, aligned_size);
                if (!e.buf) {
                    pf.erase(id);
                    break;
                }
                e.len = clen;
                fills.push_back({id, clen});
            }
            pos += clen;
            id++;
        }
    }
    if (fills.empty()) {
        return;
    }

    {
        std::lock_guard<std::mutex> lk(job_mu);
        for (const auto & f : fills) {
            jobs.push_back([this, f, tier](void *) {
                void * buf = nullptr;
                {
                    std::lock_guard<std::mutex> lk(pf_mu);
                    auto it = pf.find(f.id);
                    if (it != pf.end() && !it->second.done) {
                        buf = it->second.buf;
                    }
                }
                const bool ok = buf && read_chunk_raw(f.id, tier, f.clen, buf);
                {
                    std::lock_guard<std::mutex> lk(pf_mu);
                    auto it = pf.find(f.id);
                    if (it != pf.end()) {
                        it->second.failed = !ok;
                        it->second.done   = true;
                    }
                    pf_cv.notify_all();
                }
            });
        }
    }
    job_cv.notify_all();
}

bool chunk_reader::read_range_async(size_t tensor_idx, uint64_t offs, uint64_t len, void * dst) {
    const auto & t = tensors[tensor_idx];
    const std::string tier = t.tier == 0 ? "hot" : "cold";
    char * out = (char *) dst;
    const uint64_t end = offs + len;
    const uint64_t n_chunks = (t.size + chunk_size - 1) / chunk_size;

    // plan: one item per chunk that overlaps [offs, end)
    struct plan_t { uint64_t id, clen, from, to, chunk_off; };
    std::vector<plan_t> plans;
    {
        uint64_t id  = t.chunk0 + offs / chunk_size;
        uint64_t pos = (offs / chunk_size) * chunk_size;
        while (pos < end) {
            plan_t p;
            p.id        = id;
            p.clen      = std::min<uint64_t>(chunk_size, t.size - pos);
            p.from      = pos > offs ? pos - offs : 0;
            p.to        = std::min(pos + p.clen, end) - offs;
            p.chunk_off = pos > offs ? 0 : offs - pos;
            plans.push_back(p);
            pos += p.clen;
            id++;
        }
    }

    // serve from the readahead cache; drop finished entries of other tensors
    std::vector<plan_t> misses;
    misses.reserve(plans.size());
    {
        std::unique_lock<std::mutex> lk(pf_mu);
        for (auto it = pf.begin(); it != pf.end(); ) {
            if (it->second.done && (it->first < t.chunk0 || it->first >= t.chunk0 + n_chunks)) {
                it = pf.erase(it);
            } else {
                ++it;
            }
        }
        for (const auto & p : plans) {
            auto it = pf.find(p.id);
            if (it == pf.end()) {
                misses.push_back(p);
                continue;
            }
            pf_entry * e = &it->second;
            pf_cv.wait(lk, [e] { return e->done; });
            if (e->failed) {
                pf.erase(it); // fall through to a direct read
                misses.push_back(p);
                continue;
            }
            if (p.to > p.from) {
                std::memcpy(out + p.from, (const char *) e->buf + p.chunk_off, p.to - p.from);
            }
            pf.erase(it);
        }
    }

    if (misses.empty()) {
        return true;
    }

    ensure_pool();

    // completion box for the direct reads of this call
    struct completion {
        std::mutex mu;
        std::condition_variable cv;
        int pending = 0;
        bool ok = true;
    };
    auto done = std::make_shared<completion>();
    done->pending = (int) misses.size();

    {
        std::lock_guard<std::mutex> lk(job_mu);
        for (const auto & p : misses) {
            jobs.push_back([this, done, p, out, tier](void * wbuf) {
                bool ok = false;
                if (wbuf) {
                    ok = read_chunk_raw(p.id, tier, p.clen, wbuf);
                    if (ok && p.to > p.from) {
                        std::memcpy(out + p.from, (const char *) wbuf + p.chunk_off, p.to - p.from);
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(done->mu);
                    done->ok = done->ok && ok;
                    done->pending--;
                }
                done->cv.notify_one();
            });
        }
    }
    job_cv.notify_all();

    std::unique_lock<std::mutex> lk(done->mu);
    done->cv.wait(lk, [done] { return done->pending == 0; });
    return done->ok;
}

bool chunk_reader::read_tensor(size_t tensor_idx, void * dst) {
    if (tensor_idx >= tensors.size() || !dst) {
        return false;
    }
    if (tensors[tensor_idx].size == 0) {
        return true;
    }
    return read_range(tensor_idx, 0, tensors[tensor_idx].size, dst);
}

bool chunk_reader::read_range(size_t tensor_idx, uint64_t offs, uint64_t len, void * dst) {
    if (tensor_idx >= tensors.size() || !dst) {
        return false;
    }
    const auto & t = tensors[tensor_idx];
    if (len == 0 || offs > t.size || offs + len > t.size) {
        return false;
    }
    if (!t.raw.empty()) {
        return read_raw(t, offs, len, dst);
    }
    if (pipeline) {
        return read_range_async(tensor_idx, offs, len, dst);
    }

    const std::string tier = t.tier == 0 ? "hot" : "cold";

    uint64_t id  = t.chunk0 + offs / chunk_size;
    uint64_t pos = (offs / chunk_size) * chunk_size; // tensor-relative offset of this chunk
    char * out = (char *) dst;
    const uint64_t end = offs + len;
    while (pos < end) {
        const uint64_t clen = std::min<uint64_t>(chunk_size, t.size - pos);
        if (!read_chunk_raw(id, tier, clen, aligned_buf)) {
            return false;
        }
        const uint64_t from = pos > offs ? pos - offs : 0;
        const uint64_t to   = std::min(pos + clen, end) - offs;
        if (to > from) {
            std::memcpy(out + from, (const char *) aligned_buf + (pos > offs ? 0 : offs - pos), to - from);
        }
        pos += clen;
        id++;
    }
    return true;
}
