#pragma once

#include <cstddef>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>

namespace cyntc::test {

// Directory of its own for the files of one test, removed at the end.
struct ScratchDir {
    std::filesystem::path path;

    ScratchDir() {
        std::random_device random;
        do {
            path = std::filesystem::temp_directory_path() / ("cyntc_test_" + std::to_string(random()));
        } while (!std::filesystem::create_directory(path));
    }
    ~ScratchDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    ScratchDir(const ScratchDir&) = delete;
    ScratchDir& operator=(const ScratchDir&) = delete;

    [[nodiscard]] size_t entryCount() const {
        size_t n = 0;
        for ([[maybe_unused]] const auto& entry : std::filesystem::directory_iterator(path)) ++n;
        return n;
    }
};

} // namespace cyntc::test
