#pragma once

#include "assets/CompressedImage.h"

#include <atomic>
#include <filesystem>
#include <span>

namespace skele {

// Compresses textures the first time they are used and keeps the results in a
// folder, because decoding and compressing is slow. The folder may be deleted
// at any time. Can be used from several threads.
class TextureCache {
public:
    explicit TextureCache(std::filesystem::path directory);

    // `encoded` is the contents of an image file (PNG, JPEG...). Returns an
    // empty image if it cannot be decoded.
    CompressedImage load(std::span<const unsigned char> encoded);

    // How many textures were not in the folder yet.
    int compressedCount() const { return m_compressedCount; }

private:
    std::filesystem::path m_directory;
    std::atomic<int> m_compressedCount = 0;
};

} // namespace skele
