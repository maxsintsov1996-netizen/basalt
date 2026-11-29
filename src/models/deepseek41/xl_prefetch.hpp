// src/models/deepseek41/xl_prefetch.hpp - the MoE expert-activation predictor behind --exp xl_prefetch=1: a blend of
// per-layer history probes and learned same-window cross-layer transitions, read from a pack (--xl-model FILE).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core { class ExpertTier; }

namespace basalt::models::deepseek41 {

class XlPrefetch {
public:
    static constexpr int kDelta = 2;    // a routed layer's prediction targets the layer this many ahead
    static constexpr int kReads = 2;    // experts prefetched per layer per window
    static constexpr int kScan = 32;    // score-ranked candidates looked at for the reads

    bool load(const std::string& path, bool do_reads, std::string& err);
    bool active() const { return active_; }
    int n_layers() const { return L_; }

    // A decode window starts: the history features absorb the previous window's activations.
    void window_start();
    // `layer`'s routing of this window is known (ids[k]): record it and prefetch the prediction for layer+kDelta.
    void layer_routed(int layer, const int32_t* ids, int k, core::ExpertTier& tier);

private:
    int L_ = 0, E_ = 0;
    bool active_ = false;
    bool do_reads_ = true;   // false under --exp xl_evict=1 alone: score only, no reads
    std::vector<float> w3_;                              // history-probe weights, feature-major [6 * (1 + L)]
    std::vector<float> wx_;                              // transition-probe weights, block-per-layer [10 * (1 + L) + 3]
    std::vector<std::vector<std::vector<float>>> tr_;    // [distance slot][layer]: [src][dst] matrices (empty if none)
    std::vector<std::vector<float>> ew4_, ew16_, ew64_, gap_, lfu_, prev_;   // per-layer history features
    std::vector<std::vector<uint8_t>> hot_;              // this window's routed experts per layer so far
    std::vector<float> sc_;                              // score scratch
    std::vector<int32_t> order_;                         // rank scratch
};

}  // namespace basalt::models::deepseek41
