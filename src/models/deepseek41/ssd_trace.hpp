// Optional file-to-RAM demand trace. Publish complete windows so a failed step leaves the next window readable.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace basalt::models::deepseek41 {

class TraceFile {
public:
    bool open(const std::string& path, const char* mode, std::string& err) {
        path_ = path;
        file_.reset(platform::open_file_utf8(path, mode));
        if (file_) return true;
        err = "deepseek41: cannot open trace " + path;
        return false;
    }

    bool is_open() const { return file_ != nullptr; }
    void discard() { record_.clear(); }

    template<class T> void append(const T* src, size_t n) {
        const auto* bytes = reinterpret_cast<const uint8_t*>(src);
        record_.insert(record_.end(), bytes, bytes + sizeof(T) * n);
    }

    bool flush(std::string& err) {
        if (std::fwrite(record_.data(), 1, record_.size(), file_.get()) != record_.size() || std::fflush(file_.get()) != 0) {
            err = "deepseek41: cannot write trace " + path_;
            return false;
        }
        record_.clear();
        return true;
    }

private:
    std::string path_;
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file_{nullptr, &std::fclose};
    std::vector<uint8_t> record_;
};

class SsdTrace {
public:
    bool open(const std::string& path, uint32_t layers, uint32_t experts, std::string& err) {
        if (!out_.open(path, "wb", err)) return false;
        layers_ = layers;
        out_.append("BSSD0002", 8);
        out_.append(&layers, 1);
        out_.append(&experts, 1);
        return out_.flush(err);
    }

    void window(int64_t pos, const int32_t* tokens, int32_t n, const core::ExpertTier& tier) {
        out_.discard();
        out_.append(&pos, 1);
        out_.append(&n, 1);
        const uint64_t start_ns = now_ns();
        out_.append(&start_ns, 1);
        out_.append(tokens, n);
        for (uint32_t layer = 0; layer < layers_; ++layer) {
            tier.file_only_mask((int) layer, file_only);
            out_.append(file_only.data(), file_only.size());
        }
    }

    static uint64_t now_ns() {
        using namespace std::chrono;
        return (uint64_t) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
    }

    std::vector<uint8_t> file_only;
    uint64_t lookup_ns = 0;
    uint64_t wait_ns = 0;

    bool layer(int32_t il, const core::ExpertTier::Lookup& lk, bool last, std::string& err) {
        int32_t ids[core::ExpertTier::kMaxK];
        uint32_t count = 0;
        // A repeated route to the same in-flight blob carries the same reading flag.
        for (int i = 0; i < lk.k; ++i)
            if (lk.reading[i] && std::find(ids, ids + count, lk.experts[i]) == ids + count) ids[count++] = lk.experts[i];
        out_.append(&il, 1);
        out_.append(&count, 1);
        out_.append(&lookup_ns, 1);
        out_.append(&wait_ns, 1);
        out_.append(file_only.data(), file_only.size());
        out_.append(ids, count);
        return !last || out_.flush(err);
    }

private:
    uint32_t layers_ = 0;
    TraceFile out_;
};

}  // namespace basalt::models::deepseek41
