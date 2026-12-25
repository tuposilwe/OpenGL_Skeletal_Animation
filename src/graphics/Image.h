#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>

namespace skele {

// Decoded 8-bit-per-channel pixels in main memory. Needs no OpenGL context,
// so images can be decoded on any thread.
class Image {
public:
    // Both return an empty image if the data cannot be read or decoded.
    static Image fromFile(const std::filesystem::path& path);
    static Image fromEncodedMemory(const unsigned char* data, std::size_t size);

    explicit operator bool() const { return m_pixels != nullptr; }

    int width() const { return m_width; }
    int height() const { return m_height; }
    int channels() const { return m_channels; }
    const unsigned char* pixels() const { return m_pixels.get(); }

private:
    struct Deleter {
        void operator()(unsigned char* pixels) const;
    };

    int m_width = 0;
    int m_height = 0;
    int m_channels = 0;
    std::unique_ptr<unsigned char, Deleter> m_pixels;
};

} // namespace skele
