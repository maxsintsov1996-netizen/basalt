// src/models/deepseek41/xl_prefetch.cpp - XlPrefetch: pack loading and the per-layer scoring/prefetch step.
#include "models/deepseek41/xl_prefetch.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace basalt::models::deepseek41 {
namespace {

inline float sig(float x) { return 1.0f / (1.0f + expf(-x)); }

template <typename T>
bool read_vec(std::FILE* f, std::vector<T>& v, size_t n) {
    v.resize(n);
    return std::fread(v.data(), sizeof(T), n, f) == n;
}

}  // namespace

bool XlPrefetch::load(const std::string& path, bool do_reads, std::string& err) {
    do_reads_ = do_reads;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "xl_prefetch: cannot open " + path;
        return false;
    }
    char magic[4];
    if (std::fread(magic, 1, 4, f) != 4 || memcmp(magic, "XLP1", 4) != 0) {
        err = "xl_prefetch: bad pack magic";
        std::fclose(f);
        return false;
    }
    int32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3) {
        err = "xl_prefetch: truncated header";
        std::fclose(f);
        return false;
    }
    L_ = hdr[0];
    E_ = hdr[1];
    const int n_ds = hdr[2];
    std::vector<int32_t> ds((size_t) n_ds);   // the transition distances (2, 3, 4)
    if (std::fread(ds.data(), 4, (size_t) n_ds, f) != (size_t) n_ds) {
        err = "xl_prefetch: truncated distances";
        std::fclose(f);
        return false;
    }
    int32_t n3 = 0, nx = 0;
    if (std::fread(&n3, 4, 1, f) != 1 || !read_vec(f, w3_, (size_t) n3) ||
        std::fread(&nx, 4, 1, f) != 1 || !read_vec(f, wx_, (size_t) nx)) {
        err = "xl_prefetch: truncated weights";
        std::fclose(f);
        return false;
    }
    if (n3 != 6 * (1 + L_) || nx != 10 * (1 + L_) + 3) {
        err = "xl_prefetch: weight sizes do not match the layer count";
        std::fclose(f);
        return false;
    }
    tr_.assign((size_t) n_ds, std::vector<std::vector<float>>((size_t) L_));
    for (int i = 0; i < n_ds; ++i) {
        for (int l = ds[(size_t) i]; l < L_; ++l) {   // the pack holds layers d..L-1 per distance
            int32_t tag[2];
            if (std::fread(tag, 4, 2, f) != 2 || tag[0] != ds[(size_t) i] || tag[1] != l ||
                !read_vec(f, tr_[i][l], (size_t) E_ * E_)) {
                err = "xl_prefetch: truncated transitions";
                std::fclose(f);
                return false;
            }
        }
    }
    std::fclose(f);
    ew4_.assign(L_, std::vector<float>(E_, 0.0f));
    ew16_ = ew64_ = lfu_ = ew4_;
    gap_.assign(L_, std::vector<float>(E_, 32.0f));
    prev_ = ew4_;
    hot_.assign(L_, std::vector<uint8_t>(E_, 0));
    sc_.resize(E_);
    order_.resize(E_);
    active_ = true;
    basalt::log::info("basalt deepseek41", "xl_prefetch: pack %s (%d layers, %d experts, %d transition distances)",
                      path.c_str(), L_, E_, n_ds);
    return true;
}

void XlPrefetch::window_start() {
    constexpr float d4 = 0.8408964f, d16 = 0.9576033f, d64 = 0.9892265f;   // 0.5 ** (1/hl)
    for (int l = 0; l < L_; ++l) {
        const auto& h = hot_[l];
        for (int e = 0; e < E_; ++e) {
            ew4_[l][e] = ew4_[l][e] * d4 + h[e];
            ew16_[l][e] = ew16_[l][e] * d16 + h[e];
            ew64_[l][e] = ew64_[l][e] * d64 + h[e];
            gap_[l][e] = h[e] ? 0.0f : std::min(gap_[l][e] + 1.0f, 32.0f);
            lfu_[l][e] += h[e];
            prev_[l][e] = (float) h[e];
        }
    }
    for (auto& h : hot_) std::fill(h.begin(), h.end(), (uint8_t) 0);
}

void XlPrefetch::layer_routed(int layer, const int32_t* ids, int k, core::ExpertTier& tier) {
    if (layer < 0 || layer >= L_) return;
    auto& h = hot_[(size_t) layer];
    for (int i = 0; i < k; ++i)
        if (ids[i] >= 0 && ids[i] < E_) h[ids[i]] = 1;
    const int t = layer + kDelta;
    if (t >= L_) return;

    // the history probe's logit for the target layer
    for (int e = 0; e < E_; ++e) {
        const float f3[6] = {ew4_[t][e], ew16_[t][e], ew64_[t][e], gap_[t][e] / 32.0f,
                             log1pf(lfu_[t][e]) / 5.0f, prev_[t][e]};
        float h3 = 0.0f;
        for (int fi = 0; fi < 6; ++fi)
            h3 += (w3_[(size_t) fi * (L_ + 1)] + w3_[(size_t) fi * (L_ + 1) + 1 + t]) * f3[fi];
        sc_[e] = 0.5f * sig(h3);
    }
    // the cross-layer probe: this window's layers t-2, t-3, t-4 through their transition matrices
    std::vector<float> xl((size_t) E_, 0.0f);
    for (int i = 0; i < (int) tr_.size(); ++i) {
        const int d = i + 2;
        if (t - d < 0 || tr_[i][t].empty()) continue;
        const auto& M = tr_[i][t];
        const auto& hs = hot_[(size_t) (t - d)];
        const float wb = wx_[6 + i] + wx_[(size_t) 10 * (1 + t) + 6 + i];
        for (int es = 0; es < E_; ++es) {
            if (!hs[es]) continue;
            const float* row = M.data() + (size_t) es * E_;
            for (int e = 0; e < E_; ++e) xl[(size_t) e] += wb * row[e];
        }
    }
    for (int e = 0; e < E_; ++e) sc_[e] += 0.5f * sig(xl[(size_t) e]);
    tier.set_scores(t, sc_.data());
    if (!do_reads_) return;
    std::iota(order_.begin(), order_.end(), 0);
    std::partial_sort(order_.begin(), order_.begin() + kScan, order_.end(),
                      [&](int32_t a, int32_t b) { return sc_[a] > sc_[b]; });
    int32_t pick[kReads];
    int n = 0;
    for (int i = 0; i < kScan && n < kReads; ++i) {
        const int32_t e = order_[i];
        const core::ExpertTier::Source src = tier.locate(t, e);
        if (src.dev || src.peer || src.pinned) continue;   // already resident: nothing to prefetch
        pick[n++] = e;
    }
    if (n > 0) {
        std::string err;
        if (!tier.prefetch(t, pick, n, err)) {
            basalt::log::warn("basalt deepseek41", "xl_prefetch off: %s", err.c_str());
            active_ = false;
        }
    }
}

}  // namespace basalt::models::deepseek41