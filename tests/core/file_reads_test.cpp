// tests/core/file_reads_test.cpp - FileReads lands every blob byte for byte, whatever its alignment (no GPU).
#include "basalt/core/diag.hpp"
#include "basalt/core/file_reads.hpp"

#include "basalt/platform/file.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

static int g_fail = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                  \
        }                                                              \
    } while (0)

using basalt::core::FileReads;
using basalt::platform::DirectFile;

static void check_reads(const std::string& path, int fd, const std::vector<uint8_t>& data, const char* gate) {
    basalt::core::diagnostics().exp.clear();
    if (gate) basalt::core::diagnostics().exp[gate] = 1;
    FileReads reads;
    std::string err;
    const bool opened = reads.open(path, fd, err);
    CHECK(opened);
    if (!opened) return;
    CHECK(!reads.busy());
    std::printf("file_reads_test: %s, %s\n", gate ? gate : "default", reads.unbuffered() ? "unbuffered" : "through the file cache");

    const size_t align = DirectFile::alignment(), piece = 1u << 20;
    const size_t bytes = 3 * piece + 2 * align;
    auto* arena = static_cast<uint8_t*>(DirectFile::alloc_aligned(bytes));
    CHECK(arena != nullptr);
    if (!arena) return;
    const uint8_t guard = 0xa5;
    std::memset(arena, guard, bytes);
    uint8_t* aligned = arena + align;
    uint8_t* unaligned = aligned + 2 * piece + 1;
    // Two complete pieces can land in the aligned destination. Only the destination of the next blob is misaligned.
    reads.start({{align, 2 * piece, aligned}, {3 * piece, piece, unaligned}});

    // More batches than the queue depth, with partial pages, multi-piece blobs and a short final page.
    const uint64_t offs[] = {0, 4096, 1, 4095, 123457, (3u << 20) - 7, data.size() - 2500000, data.size() - 777};
    const uint64_t lens[] = {4096, 1u << 20, 2500001, 10, (1u << 20) + 1, 3333333, 2500000, 777};
    std::vector<std::vector<uint8_t>> dst;
    for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) dst.emplace_back(lens[i] + 2, guard);
    for (size_t i = 0; i < dst.size(); ++i) reads.start({{offs[i], lens[i], dst[i].data() + 1}});
    CHECK(reads.busy());
    CHECK(reads.wait(err));
    CHECK(!reads.busy());
    CHECK(std::memcmp(aligned, data.data() + align, 2 * piece) == 0);
    CHECK(std::memcmp(unaligned, data.data() + 3 * piece, piece) == 0);
    CHECK(aligned[-1] == guard && unaligned[-1] == guard && unaligned[piece] == guard);
    for (size_t i = 0; i < dst.size(); ++i) {
        CHECK(std::memcmp(dst[i].data() + 1, data.data() + offs[i], lens[i]) == 0);
        CHECK(dst[i].front() == guard && dst[i].back() == guard);
    }

    // Empty submissions still participate in wait. Zero-length blobs at either alignment leave the buffer alone.
    reads.start({});
    CHECK(reads.busy());
    CHECK(reads.wait(err));
    reads.start({{align, 0, arena}, {1, 0, arena}});
    CHECK(reads.wait(err));
    CHECK(*arena == guard && !reads.busy());

    // A short read fails the group even when followed by a successful batch. The next group starts clean.
    std::vector<uint8_t> past(100), again(5000);
    const FileReads::Blob short_reads[] = {{data.size() / align * align, align, aligned},
                                           {data.size() - 50, past.size(), past.data()}};
    for (int round = 0; round < 16; ++round) {
        reads.start({short_reads[round % 2]});
        reads.start({{10, again.size(), again.data()}});
        CHECK(reads.busy());
        err.clear();
        CHECK(!reads.wait(err));
        CHECK(!err.empty() && !reads.busy());
        CHECK(std::memcmp(again.data(), data.data() + 10, again.size()) == 0);
        CHECK(reads.wait(err));
        reads.start({{20, again.size(), again.data()}});
        CHECK(reads.wait(err));
        CHECK(std::memcmp(again.data(), data.data() + 20, again.size()) == 0);
    }
    DirectFile::free_aligned(arena);
}

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test.bin";
    std::vector<uint8_t> data((9u << 20) + 12345);
    std::mt19937 rng(7);
    for (uint8_t& b : data) b = (uint8_t) rng();
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f && std::fwrite(data.data(), 1, data.size(), f) == data.size());
        if (f) std::fclose(f);
    }
    const int fd = basalt::platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;
    check_reads(path, fd, data, nullptr);
    check_reads(path, fd, data, "io_direct_slot");
    check_reads(path, fd, data, "io_overlap");
    // A refused second open keeps the supplied descriptor usable.
    check_reads(path + ".absent", fd, data, "io_overlap");
    basalt::platform::close_fd(fd);
    std::remove(path.c_str());
    if (g_fail) return 1;
    std::printf("file_reads_test: ok\n");
    return 0;
}
