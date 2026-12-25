#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace skele {

class Image;

// An image and its mipmaps in the BC7 format, which the GPU reads directly.
// Every block of 4x4 pixels takes 16 bytes, a quarter of the RGBA size.
struct CompressedImage {
    static constexpr uint32_t kBlockSize = 4;
    static constexpr std::size_t kBytesPerBlock = 16;

    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<unsigned char> blocks; // all mip levels, largest first

    explicit operator bool() const { return !blocks.empty(); }

    uint32_t mipLevels() const;
    // The size of one level in pixels, and in bytes.
    uint32_t levelWidth(uint32_t level) const;
    uint32_t levelHeight(uint32_t level) const;
    std::size_t levelBytes(uint32_t level) const;
    std::size_t totalBytes() const; // what `blocks` should hold
};

// Generates the mipmaps and compresses them. Can run on any thread.
CompressedImage compress(const Image& image);

} // namespace skele
