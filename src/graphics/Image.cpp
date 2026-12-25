#include "graphics/Image.h"

#define STB_IMAGE_IMPLEMENTATION
#include <stb/stb_image.h>

namespace skele {

void Image::Deleter::operator()(unsigned char* pixels) const {
    stbi_image_free(pixels);
}

Image Image::fromFile(const std::filesystem::path& path) {
    Image image;
    image.m_pixels.reset(stbi_load(path.string().c_str(), &image.m_width, &image.m_height, &image.m_channels, 0));
    return image;
}

Image Image::fromEncodedMemory(const unsigned char* data, std::size_t size) {
    Image image;
    image.m_pixels.reset(stbi_load_from_memory(data, static_cast<int>(size), &image.m_width, &image.m_height,
                                               &image.m_channels, 0));
    return image;
}

} // namespace skele
