// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
//
// start() hands a batch over and returns; wait() reports everything handed over so far has landed. Without the
// io_overlap gate the caller awaits each batch before handing the next (ExpertTier::read_misses); with it the
// batches queue (up to kQueue) and the io thread keeps the pieces of consecutive batches submitted behind each
// other, so the disk never drains between two layers.

#include "basalt/core/file_reads.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core {
namespace {

constexpr uint32_t kPiece = 1u << 20;    // one unbuffered read
constexpr int kDepth = 16;               // pieces in flight without the io gates
constexpr int kDepthDirect = 32;         // pieces in flight when dst holds them directly (no staging copy to wait behind)
constexpr int kReaders = 8;              // threads issuing the reads
constexpr size_t kQueue = 4;             // batches ahead of the consumer start() accepts before blocking
constexpr uint64_t kAlign = platform::DirectFile::alignment();
constexpr size_t kStage = kPiece + kAlign;   // a piece and the alignment its ends round out to

}  // namespace

FileReads::~FileReads() {
    if (thread_.joinable()) {
        std::string e;
        wait(e);
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
            cv_.notify_all();
        }
        thread_.join();
    }
    platform::free_aligned(stage_);
}

bool FileReads::open(const std::string& path, int fd, std::string& err) {
    depth_ = (exp_flag("io_direct_slot") || exp_flag("io_overlap")) ? kDepthDirect : kDepth;
    fd_ = fd;
    std::string why = "expert reads";
    if (direct_.open(path, why, kReaders, /*mapped_elsewhere=*/true))
        stage_ = (uint8_t*) platform::alloc_aligned(kStage * (size_t) depth_, kAlign);
    // else: the reads go through the file cache on fd_ (Windows maps the file anyway)
    try {
        thread_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {
        err = std::string("cannot start the file read thread: ") + e.what();
        return false;
    }
    return true;
}

void FileReads::start(const std::vector<Blob>& blobs) {
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return queue_.size() < kQueue; });   // the io thread frees slots as it takes batches
        queue_.push_back(blobs);
        ++submitted_;
    }
    cv_.notify_all();
}

bool FileReads::wait(std::string& err) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return completed_ == submitted_; });
    if (ok_) return true;
    ok_ = true;
    err = "an expert read failed";
    return false;
}

void FileReads::run() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || !queue_.empty(); });
        if (quit_) return;
        lk.unlock();
        const bool ok = pump();
        lk.lock();
        ok_ = ok_ && ok;
    }
}

// The oldest queued batch becomes pieces appended to the stream (one entry in remaining_ per batch).
void FileReads::build(const std::vector<Blob>& blobs) {
    const int seq = (int) remaining_.size();
    const size_t n0 = pieces_.size();
    for (const Blob& b : blobs) {
        const uint64_t end = b.off + b.bytes;
        for (uint64_t at = b.off / kAlign * kAlign; at < end; at += kPiece) {
            const uint64_t lo = std::max(at, b.off), hi = std::min(at + kPiece, end);
            const uint64_t stop = (hi + kAlign - 1) / kAlign * kAlign;
            uint8_t* dst = b.dst + (lo - b.off);
            // the O_DIRECT contract holds: land the piece in its slot, no staging copy
            const bool direct = depth_ == kDepthDirect && at == lo && stop == hi &&
                                (reinterpret_cast<uintptr_t>(dst) % kAlign) == 0;
            pieces_.push_back({at, (uint32_t) (stop - at), (uint32_t) (lo - at), (uint32_t) (hi - lo), dst, direct, seq});
        }
    }
    remaining_.push_back((int) (pieces_.size() - n0));
}

bool FileReads::read_buffered(const std::vector<Blob>& blobs) {
    bool ok = true;
    for (const Blob& b : blobs) ok = platform::pread_all(fd_, b.dst, b.bytes, b.off) && ok;
    return ok;
}

bool FileReads::pump() {
    pieces_.clear();
    remaining_.clear();
    if (!direct_.is_open()) {   // the file refused unbuffered reads: everything through the cache
        bool ok = true;
        for (;;) {
            std::vector<Blob> b;
            {
                std::lock_guard<std::mutex> g(mu_);
                if (queue_.empty()) break;
                b = queue_.front();
                queue_.pop_front();
            }
            ok = read_buffered(b) && ok;
            {
                std::lock_guard<std::mutex> g(mu_);
                ++completed_;
            }
            cv_.notify_all();
        }
        return ok;
    }
    size_t next = 0;
    std::vector<int> piece_of((size_t) depth_, -1);
    std::vector<platform::Completion> done((size_t) depth_);
    int in_flight = 0;
    bool ok = true;
    std::string err;
    const auto build_next = [&]() -> bool {   // the oldest queued batch into the piece stream
        std::lock_guard<std::mutex> g(mu_);
        if (queue_.empty()) return false;
        build(queue_.front());
        queue_.pop_front();
        cv_.notify_all();
        return true;
    };
    const auto batch_done = [&](int seq) {
        if (--remaining_[(size_t) seq] == 0) {
            {
                std::lock_guard<std::mutex> g(mu_);
                ++completed_;
            }
            cv_.notify_all();
        }
    };
    const auto submit_one = [&](int buf) -> bool {   // a piece into the slot; false: the stream is drained
        for (;;) {
            while (next < pieces_.size()) {
                const size_t i = next++;
                const Piece& pc = pieces_[i];
                uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) buf * kStage;
                if (direct_.submit(pc.at, into, pc.length, (uint64_t) buf, err)) {
                    piece_of[(size_t) buf] = (int) i;
                    ++in_flight;
                    return true;
                }
                ok = platform::pread_all(fd_, pc.dst, pc.copy, pc.at + pc.skip) && ok;
                batch_done(pc.seq);
            }
            if (!build_next()) return false;
        }
    };
    for (int buf = 0; buf < depth_; ++buf)
        if (!submit_one(buf)) break;
    while (in_flight > 0) {
        const int n = direct_.wait(done.data(), (int) done.size(), -1);
        if (n <= 0) {
            direct_.close();
            for (int buf = 0; buf < depth_; ++buf) {   // what was out lands through the file cache
                const int i = piece_of[(size_t) buf];
                if (i < 0) continue;
                const Piece& pc = pieces_[(size_t) i];
                ok = platform::pread_all(fd_, pc.dst, pc.copy, pc.at + pc.skip) && ok;
                batch_done(pc.seq);
            }
            for (;;) {   // and the rest of the stream
                while (next < pieces_.size()) {
                    const Piece& pc = pieces_[next++];
                    ok = platform::pread_all(fd_, pc.dst, pc.copy, pc.at + pc.skip) && ok;
                    batch_done(pc.seq);
                }
                if (!build_next()) break;
            }
            break;
        }
        for (int c = 0; c < n; ++c) {
            const auto& d = done[(size_t) c];
            if (d.tag == platform::DirectFile::WAKE_TAG || d.tag >= (uint64_t) depth_) continue;
            const int buf = (int) d.tag;
            if (piece_of[(size_t) buf] < 0) continue;
            const Piece& pc = pieces_[(size_t) piece_of[(size_t) buf]];
            piece_of[(size_t) buf] = -1;
            --in_flight;
            if (d.ok && pc.direct && d.bytes == pc.length) { /* landed in the slot */ }
            else if (d.ok && d.bytes >= pc.skip + pc.copy)
                std::memcpy(pc.dst, stage_ + (size_t) buf * kStage + pc.skip, pc.copy);
            else ok = platform::pread_all(fd_, pc.dst, pc.copy, pc.at + pc.skip) && ok;
            batch_done(pc.seq);
            submit_one(buf);
        }
    }
    return ok;
}

}  // namespace basalt::core
