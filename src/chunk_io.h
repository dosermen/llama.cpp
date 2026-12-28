// chunk_io: read tensor data from a folder of chunk files with direct I/O
// (stage G-1 loader core; design 4.4: sector-aligned reads, 4096 tail rule)

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct chunk_io_tensor {
    std::string name;
    uint64_t    off  = 0; // offset in source gguf (data_off + tensor offset)
    uint64_t    size = 0; // tensor size in bytes
    uint64_t    chunk0 = 0; // global id of first chunk file
    int         tier = 0;   // 0 = hot/, 1 = cold/
    std::string raw;        // non-empty: the whole tensor is this file, read it as is
};

// read <dir>/index.bin (binary twin of manifest.json, no json dependency)
bool chunk_load_index(const std::string & dir, uint64_t & chunk_size, uint64_t & source_size, std::vector<chunk_io_tensor> & out);

class chunk_reader {
public:
    chunk_reader() = default;
    ~chunk_reader();

    // index is filled by the caller (manifest.json in tools, index.bin in core)
    void set_index(uint64_t chunk_size, std::vector<chunk_io_tensor> tensors);

    // dir: folder that contains meta.bin, hot/, cold/
    bool open(const std::string & dir);

    // design 4.4 pipeline: readahead = chunks staged ahead of the consumer,
    // qd = parallel direct reads. readahead 0 + qd 1 keeps the plain path.
    void set_readahead(int readahead, int qd);

    // stage the first chunks of a tensor into the readahead cache (async)
    void prefetch(const std::string & name);

    // read a whole tensor into dst (must hold tensor size bytes)
    bool read_tensor(size_t tensor_idx, void * dst);

    // read len bytes of tensor data starting at tensor-relative offs
    bool read_range(size_t tensor_idx, uint64_t offs, uint64_t len, void * dst);

    size_t find_tensor(const std::string & name) const; // npos if missing

    size_t n_tensors() const { return tensors.size(); }

    uint64_t bytes_read() const { return stats_bytes.load(); }
    uint64_t files_opened() const { return stats_opens.load(); }

    static constexpr size_t npos = (size_t) -1;

private:
    static void io_free(void * p);

    // one staged chunk in the readahead cache (buf is sector aligned)
    struct pf_entry {
        void *   buf    = nullptr;
        uint64_t len    = 0;
        bool     done   = false;
        bool     failed = false;
        pf_entry() = default;
        pf_entry(const pf_entry &) = delete;
        pf_entry & operator=(const pf_entry &) = delete;
        pf_entry(pf_entry && o) noexcept : buf(o.buf), len(o.len), done(o.done), failed(o.failed) { o.buf = nullptr; }
        pf_entry & operator=(pf_entry && o) noexcept {
            if (this != &o) {
                io_free(buf);
                buf = o.buf; o.buf = nullptr;
                len = o.len; done = o.done; failed = o.failed;
            }
            return *this;
        }
        ~pf_entry();
    };

    bool read_chunk_raw(uint64_t id, const std::string & tier, uint64_t len, void * buf);
    bool read_raw(const chunk_io_tensor & t, uint64_t offs, uint64_t len, void * dst);
    void * acquire_fd(const std::string & path);
    void release_fd(void * h);
    void close_all();

    void ensure_pool();
    void worker_loop();
    bool read_range_async(size_t tensor_idx, uint64_t offs, uint64_t len, void * dst);

    std::string dir;
    uint64_t    chunk_size = 0;
    size_t      sector     = 4096;

    std::vector<chunk_io_tensor> tensors;
    std::unordered_map<std::string, size_t> by_name; // name -> index in tensors

    // lru of open chunk file handles (design: keep descriptors open)
    static constexpr size_t max_open_fds = 4096;
    std::mutex                               fd_mu;
    std::vector<std::pair<std::string, void *>> fd_lru; // insertion order, front = oldest
    std::unordered_map<std::string, void *>      fd_map; // path -> handle
    std::unordered_set<void *>                   fd_busy; // handles with a reader inside
    void * aligned_buf    = nullptr; // sector aligned scratch for direct io
    uint64_t aligned_size = 0;

    // readahead / qd pipeline (design 4.4)
    int  ra_depth  = 0; // X
    int  ra_qd     = 1; // QD
    bool pipeline  = false; // ra_depth > 0 || ra_qd > 1

    std::mutex                              pf_mu;
    std::condition_variable                 pf_cv;
    std::unordered_map<uint64_t, pf_entry>  pf; // staged chunks by id

    std::mutex                       job_mu;
    std::condition_variable          job_cv;
    std::deque<std::function<void(void *)>> jobs; // arg: worker scratch buf
    std::vector<std::thread>         workers;
    bool                             stopping = false;

    std::atomic<uint64_t> stats_bytes{0};
    std::atomic<uint64_t> stats_opens{0};
};
