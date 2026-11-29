// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core {
namespace {

constexpr uint32_t kPiece = 1u << 20;
constexpr int kDepth = 16, kDepthDirect = 32;
constexpr int kReaders = 8;
constexpr uint64_t kAlign = platform::DirectFile::alignment();

}  // namespace

FileReads::~FileReads() {
    if (thread_.joinable()) {
        std::string err;
        wait(err);
        {
            std::lock_guard<std::mutex> lock(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    direct_.close();
    platform::free_aligned(stage_);
}

bool FileReads::open(const std::string& path, int fd, std::string& err) {
    depth_ = (exp_flag("io_direct_slot") || exp_flag("io_overlap")) ? kDepthDirect : kDepth;
    fd_ = fd;
    std::string why;
    if (direct_.open(path, why, kReaders, /*mapped_elsewhere=*/true)) {
        stage_ = (uint8_t*) platform::alloc_aligned((size_t) kPiece * depth_, kAlign);
        if (!stage_) {
            direct_.close();
            err = "cannot allocate the file read buffers";
            return false;
        }
    } else {
        basalt::log::warn("basalt", "file experts read through the file cache: %s", why.c_str());
    }
    unbuffered_.store(direct_.bypasses_cache(), std::memory_order_relaxed);
    try {
        thread_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {
        direct_.close();
        unbuffered_.store(false, std::memory_order_relaxed);
        platform::free_aligned(stage_);
        stage_ = nullptr;
        err = std::string("cannot start the file read thread: ") + e.what();
        return false;
    }
    return true;
}

void FileReads::start(const std::vector<Blob>& blobs) {
    {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return outstanding_ < batches_.size(); });
        Batch& b = *std::find_if(batches_.begin(), batches_.end(), [](const Batch& batch) { return !batch.occupied; });
        b.blobs = blobs;
        b.next = 0;
        b.offset = 0;
        b.in_flight = 0;
        b.ok = b.occupied = true;
        queue_[(head_ + queued_) % kQueue] = &b;
        ++queued_;
        ++outstanding_;
        started_.store(true, std::memory_order_release);
        if (waiting_for_io_) {
            waiting_for_io_ = false;
            direct_.wake();   // idle I/O slots can take this batch before the previous one completes
        }
    }
    cv_.notify_all();
}

bool FileReads::wait(std::string& err) {
    if (!busy()) return true;
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&] { return outstanding_ == 0; });
    started_.store(false, std::memory_order_release);
    if (ok_) return true;
    ok_ = true;
    err = "cannot read an expert from the pack";
    return false;
}

FileReads::Batch* FileReads::take(bool wait_for_work) {
    std::unique_lock<std::mutex> lock(mu_);
    if (wait_for_work) cv_.wait(lock, [&] { return queued_ || quit_; });
    if (!queued_) return nullptr;
    Batch* batch = queue_[head_];
    head_ = (head_ + 1) % kQueue;
    --queued_;
    return batch;
}

void FileReads::complete(Batch& batch) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        ok_ = ok_ && batch.ok;
        batch.occupied = false;
        --outstanding_;
    }
    cv_.notify_all();
}

// Split only the piece which can be issued now. The rounded read fits one aligned staging slot.
bool FileReads::next_piece(Batch& batch, Piece& p) const {
    while (batch.next < batch.blobs.size()) {
        const Blob& b = batch.blobs[batch.next];
        if (batch.offset == b.bytes) {
            ++batch.next;
            batch.offset = 0;
            continue;
        }
        const uint64_t at = b.off + batch.offset;
        p.batch = &batch;
        p.skip = (uint32_t) (at % kAlign);
        p.at = at - p.skip;
        p.copy = (uint32_t) std::min<uint64_t>(kPiece - p.skip, b.bytes - batch.offset);
        p.length = (uint32_t) ((p.skip + p.copy + kAlign - 1) / kAlign * kAlign);
        p.dst = b.dst + batch.offset;
        p.direct = depth_ == kDepthDirect && p.length == p.copy && (uintptr_t) p.dst % kAlign == 0;
        batch.offset += p.copy;
        return true;
    }
    return false;
}

void FileReads::run() {
    std::array<Piece, kDepthDirect> slots;
    std::array<platform::Completion, kDepthDirect> done;
    std::string err;
    Batch* source = nullptr;   // the batch still issuing pieces; earlier ones may still be landing
    int in_flight = 0;
    const auto by_cache = [&](Piece& p) {
        if (!platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip)) p.batch->ok = false;
    };
    const auto landed = [&](Piece& p) {
        Batch* b = p.batch;
        p.batch = nullptr;
        --in_flight;
        if (--b->in_flight == 0 && b != source) complete(*b);
    };
    const auto finish_issuing = [&] {
        Batch* b = source;
        source = nullptr;
        if (b->in_flight == 0) complete(*b);  // includes an empty batch
    };
    for (;;) {
        if (in_flight == 0 && !source) {
            source = take(true);
            if (!source) return;
        }
        if (!direct_.is_open()) {
            // After an I/O-queue failure the current blob may already have issued some pieces.
            for (; source->next < source->blobs.size(); ++source->next) {
                const Blob& b = source->blobs[source->next];
                const uint64_t off = source->offset;
                if (off < b.bytes && !platform::pread_all(fd_, b.dst + off, b.bytes - off, b.off + off)) source->ok = false;
                source->offset = 0;
            }
            finish_issuing();
            continue;
        }
        for (int i = 0; i < depth_; ++i) {
            Piece& p = slots[(size_t) i];
            if (p.batch) continue;
            for (;;) {
                if (!source) source = take(false);
                if (!source) break;
                if (!next_piece(*source, p)) {
                    finish_issuing();
                    continue;
                }
                uint8_t* dst = p.direct ? p.dst : stage_ + (size_t) i * kPiece;
                if (direct_.submit(p.at, dst, p.length, (uint64_t) i, err)) {
                    ++in_flight;
                    ++source->in_flight;
                    break;
                }
                by_cache(p);
                p.batch = nullptr;
            }
            if (!p.batch) break;   // the queue is empty
        }
        if (!in_flight) continue;
        const bool room = in_flight < depth_;
        if (room) {
            std::lock_guard<std::mutex> lock(mu_);
            if (queued_) continue;   // a batch arrived between take(false) and this wait
            waiting_for_io_ = true;
        }
        const int n = direct_.wait(done.data(), depth_, -1);
        if (room) {
            std::lock_guard<std::mutex> lock(mu_);
            waiting_for_io_ = false;
        }
        if (n <= 0) {
            direct_.close();   // drains outstanding writes before retrying into the same destinations
            unbuffered_.store(false, std::memory_order_relaxed);
            basalt::log::warn("basalt", "expert read queue failed; continuing through the file cache");
            for (Piece& p : slots) {
                if (!p.batch) continue;
                by_cache(p);
                landed(p);
            }
            continue;
        }
        for (int i = 0; i < n; ++i) {
            const platform::Completion& c = done[(size_t) i];
            if (c.tag >= (uint64_t) depth_) continue;   // includes a wake for a newly queued batch
            Piece& p = slots[(size_t) c.tag];
            if (!p.batch) continue;
            if (!c.ok || c.bytes < p.skip + p.copy) by_cache(p);
            else if (!p.direct) std::memcpy(p.dst, stage_ + (size_t) c.tag * kPiece + p.skip, p.copy);
            landed(p);
        }
    }
}

}  // namespace basalt::core
