// The experimental window-start file-cache hints. Only the decode thread reads tier placements and route history.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/pack.hpp"
#include "models/deepseek41/token_route_history.hpp"

#include <condition_variable>
#include <mutex>
#include <thread>

namespace basalt::models::deepseek41 {

class SsdPrefetch {
public:
    SsdPrefetch(const Pack& pack, const core::ExpertTier& tier)
        : pack_(pack), tier_(tier), history_(pack.geo.n_layers, pack.geo.n_expert, pack.geo.n_used),
          choice_(pack.geo.n_layers, -1), issued_(pack.geo.n_layers, 0), worker_([this] { run(); }) {
        basalt::log::info("basalt deepseek41", "SSD expert prefetch using same-token route agreement");
    }
    ~SsdPrefetch() {
        {
            std::lock_guard<std::mutex> guard(mu_);
            stop_ = true;
        }
        ready_.notify_one();
        worker_.join();
        basalt::log::info("basalt deepseek41",
            "SSD expert prefetch: %lld offered, %lld hints started (%llu bytes), %lld expired, %lld started before matching demand",
            (long long) offered_, (long long) started_, (unsigned long long) bytes_, (long long) (offered_ - started_), (long long) matched_);
    }

    void reset() { history_.clear(); }

    void window(const int32_t* tokens, int n) {
        history_.begin(tokens, n);
        batch_.clear();
        for (int l = 0; l < (int) choice_.size(); ++l) {
            const auto eligible = [&](int e) {
                const auto src = tier_.locate(l, e);
                return !src.dev && !src.peer && !src.pinned;
            };
            const int e = history_.choose(l, eligible);
            choice_[l] = e;
            if (e >= 0) batch_.push_back({l, tier_.host_blob(l, e), pack_.experts[(size_t) l].blob_bytes});
        }
        {
            std::lock_guard<std::mutex> guard(mu_);
            std::fill(issued_.begin(), issued_.end(), 0);
            offered_ += batch_.size();
            queue_.swap(batch_);
            next_ = 0;
        }
        ready_.notify_one();
    }

    // Expire unsent hints up to the layer entering lookup. The OS call itself runs without the queue lock.
    void before_lookup(int layer) {
        if (choice_[layer] < 0) return;
        std::lock_guard<std::mutex> guard(mu_);
        while (next_ < queue_.size() && queue_[next_].layer <= layer) ++next_;
    }

    void observe(int layer, const int32_t* ids, const core::ExpertTier::Lookup& lk) {
        if (choice_[layer] >= 0) {
            // before_lookup synchronized with any worker starting this layer and expired it otherwise.
            for (int i = 0; i < lk.k; ++i)
                if (lk.reading[i] && lk.experts[i] == choice_[layer]) {
                    matched_ += issued_[layer];
                    break;
                }
        }
        history_.observe(layer, ids);
    }

private:
    struct Hint { int layer; const void* blob; uint64_t bytes; };
    void run() {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            ready_.wait(lock, [&] { return stop_ || next_ < queue_.size(); });
            if (stop_) return;
            const Hint h = queue_[next_++];
            issued_[h.layer] = 1;
            ++started_;
            bytes_ += h.bytes;
            lock.unlock();
            platform::advise_willneed(h.blob, h.bytes);
            lock.lock();
        }
    }

    const Pack& pack_;
    const core::ExpertTier& tier_;
    TokenRouteHistory history_;
    std::vector<int> choice_;
    std::vector<uint8_t> issued_;
    std::vector<Hint> batch_, queue_;
    size_t next_ = 0;
    int64_t offered_ = 0, started_ = 0, matched_ = 0;
    uint64_t bytes_ = 0;
    std::mutex mu_;
    std::condition_variable ready_;
    bool stop_ = false;
    std::thread worker_;
};

}  // namespace basalt::models::deepseek41
