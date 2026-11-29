// include/basalt/core/file_reads.hpp - expert blobs read from the pack into RAM places, off the caller's thread.
//
// A lookup that routes to experts only the file holds reads each one whole into a place of the RAM tier. The reads go
// around the OS file cache (platform::DirectFile) in aligned pieces staged through a few buffers, so the CPU never
// faults the file in a page at a time and the file cache does not compete with the RAM tier for memory. A file system
// that refuses unbuffered reads is read through the file cache instead.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

class FileReads {
public:
    /// `bytes` of the file at `off` go to `dst`.
    struct Blob {
        uint64_t off = 0, bytes = 0;
        uint8_t* dst = nullptr;
    };

    FileReads() = default;
    ~FileReads();
    FileReads(const FileReads&) = delete;
    FileReads& operator=(const FileReads&) = delete;

    /// `path` is the file, `fd` a descriptor of it that reads through the file cache.
    bool open(const std::string& path, int fd, std::string& err);
    bool is_open() const { return thread_.joinable(); }
    /// Whether the reads go around the file cache: not on Windows, where the file is also mapped, so its reads are cached
    /// there too (the reads are asynchronous either way); a file that refused the direct open reads through `fd`.
    bool unbuffered() const { return unbuffered_.load(std::memory_order_relaxed); }

    /// Starts reading `blobs` (blocks once kQueue batches are out). Their destinations stay untouched by the caller until `wait`.
    void start(const std::vector<Blob>& blobs);
    /// A start the caller has not yet acknowledged with wait, even if the bytes have landed.
    bool busy() const { return started_.load(std::memory_order_acquire); }
    /// Everything handed to `start` has landed; false (with `err`) when a blob could not be read.
    bool wait(std::string& err);

private:
    static constexpr size_t kQueue = 4;
    struct Batch {
        std::vector<Blob> blobs;
        size_t next = 0;          ///< next blob and the bytes of it already issued
        uint64_t offset = 0;
        int in_flight = 0;
        bool ok = true, occupied = false;
    };
    struct Piece {
        Batch* batch = nullptr;   ///< null in a free I/O slot
        uint64_t at = 0;          ///< aligned file offset of the read
        uint32_t length = 0;      ///< aligned length of the read
        uint32_t skip = 0;        ///< bytes of the read before the wanted ones
        uint32_t copy = 0;        ///< wanted bytes
        uint8_t* dst = nullptr;
        bool direct = false;      ///< lands in dst without a staging copy (the io gates)
    };
    void run();
    Batch* take(bool wait_for_work);
    void complete(Batch& batch);
    bool next_piece(Batch& batch, Piece& piece) const;

    platform::DirectFile direct_;
    int fd_ = -1;
    uint8_t* stage_ = nullptr;    ///< depth_ aligned buffers of one piece each
    int depth_ = 16;              ///< pieces in flight (32 under the io gates)
    std::array<Batch, kQueue> batches_;    ///< a place stays occupied from start until all its pieces land
    std::array<Batch*, kQueue> queue_{};
    size_t head_ = 0, queued_ = 0, outstanding_ = 0;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool ok_ = true, quit_ = false, waiting_for_io_ = false;
    std::atomic<bool> started_{false}, unbuffered_{false};
};

}  // namespace basalt::core
