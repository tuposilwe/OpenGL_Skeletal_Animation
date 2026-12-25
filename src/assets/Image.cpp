#include "assets/Image.h"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <cstdlib>
#include <cstring>
#include <new>

namespace skele {

// stb_image allocates with malloc, and so does fromPixels.
void Image::Deleter::operator()(unsigned char* pixels) const {
    std::free(pixels);
}

Image Image::fromEncodedMemory(const unsigned char* data, std::size_t size) {
    Image image;
    int fileChannels = 0;
    image.m_pixels.reset(stbi_load_from_memory(data, static_cast<int>(size), &image.m_width, &image.m_height,
                                               &fileChannels, kBytesPerPixel));
    return image;
}

Image Image::fromPixels(int width, int height, const unsigned char* rgba) {
    Image image;
    image.m_width = width;
    image.m_height = height;
    image.m_pixels.reset(static_cast<unsigned char*>(std::malloc(image.sizeInBytes())));
    if (!image.m_pixels) throw std::bad_alloc();
    std::memcpy(image.m_pixels.get(), rgba, image.sizeInBytes());
    return image;
}

} // namespace skele
