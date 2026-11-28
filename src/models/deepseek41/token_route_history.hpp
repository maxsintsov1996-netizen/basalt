// Agreement of each input token's routes in its two most recent completed windows.
#pragma once

#include <algorithm>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

namespace basalt::models::deepseek41 {

class TokenRouteHistory {
public:
    TokenRouteHistory(int layers, int experts, int used) : layers_(layers), used_(used), scores_(experts) {}

    void begin(const int32_t* tokens, int n) {
        tokens_.assign(tokens, tokens + n);
        current_.resize((size_t) layers_ * n * used_);
    }

    template<class Eligible> int choose(int layer, Eligible eligible) {
        std::fill(scores_.begin(), scores_.end(), Score{});
        int best = -1;
        for (int32_t tok : tokens_) {
            const auto it = history_.find(tok);
            if (it == history_.end() || it->second.previous.empty()) continue;
            const Rows& r = it->second;
            const int32_t* previous = r.previous.data() + layer * used_;
            for (int rank = 0; rank < used_; ++rank) {
                const int32_t e = r.latest[(size_t) layer * used_ + rank];
                if (e < 0 || e >= (int) scores_.size() || std::find(previous, previous + used_, e) == previous + used_ ||
                    !eligible(e)) continue;
                Score& score = scores_[(size_t) e];
                ++score.votes;
                score.rank += rank;
            }
        }
        for (int e = 0; e < (int) scores_.size(); ++e) {
            const Score& s = scores_[(size_t) e];
            if (s.votes && (best < 0 || s.votes > scores_[best].votes ||
                (s.votes == scores_[best].votes && s.rank < scores_[best].rank))) best = e;
        }
        return best;
    }

    void observe(int layer, const int32_t* ids) {
        const size_t stride = tokens_.size() * used_;
        std::copy_n(ids, stride, current_.data() + (size_t) layer * stride);
        if (layer + 1 != layers_) return;
        for (size_t t = 0; t < tokens_.size(); ++t) {
            const int32_t token = tokens_[t];
            if (std::find(tokens_.begin() + t + 1, tokens_.end(), token) != tokens_.end()) continue;
            auto found = history_.find(token);
            if (found == history_.end()) {
                if (history_.size() == kHistory) {
                    history_.erase(lru_.back());
                    lru_.pop_back();
                }
                lru_.push_front(token);
                found = history_.try_emplace(token).first;
                found->second.place = lru_.begin();
            } else lru_.splice(lru_.begin(), lru_, found->second.place);
            Rows& r = found->second;
            r.previous.swap(r.latest);
            r.latest.resize((size_t) layers_ * used_);
            for (int l = 0; l < layers_; ++l)
                std::copy_n(current_.data() + (size_t) l * stride + t * used_, used_, r.latest.data() + (size_t) l * used_);
        }
    }

    void clear() { history_.clear(); lru_.clear(); }

private:
    static constexpr size_t kHistory = 4096;
    struct Score { int votes = 0, rank = 0; };
    struct Rows {
        std::vector<int32_t> previous, latest;
        std::list<int32_t>::iterator place;
    };
    int layers_, used_;
    std::vector<Score> scores_;
    std::vector<int32_t> tokens_, current_;
    std::list<int32_t> lru_;
    std::unordered_map<int32_t, Rows> history_;
};

}  // namespace basalt::models::deepseek41
