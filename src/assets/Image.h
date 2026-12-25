#pragma once

#include <cstddef>
#include <memory>

namespace skele {

// RGBA pixels in main memory, 8 bits per channel. Images can be decoded on any thread.
class Image {
public:
    static constexpr int kBytesPerPixel = 4;

    // Returns an empty image if the data cannot be decoded.
    static Image fromEncodedMemory(const unsigned char* data, std::size_t size);
    static Image fromPixels(int width, int height, const unsigned char* rgba);

    explicit operator bool() const { return m_pixels != nullptr; }

    int width() const { return m_width; }
    int height() const { return m_height; }
    const unsigned char* pixels() const { return m_pixels.get(); }
    std::size_t sizeInBytes() const {
        return static_cast<std::size_t>(m_width) * static_cast<std::size_t>(m_height) * kBytesPerPixel;
    }

private:
    struct Deleter {
        void operator()(unsigned char* pixels) const;
    };

    int m_width = 0;
    int m_height = 0;
    std::unique_ptr<unsigned char, Deleter> m_pixels;
};

} // namespace skele
