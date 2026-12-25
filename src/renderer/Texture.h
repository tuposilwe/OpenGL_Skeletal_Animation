#pragma once

#include "renderer/GpuImage.h"

namespace skele {

class Image;
struct CompressedImage;

// Uploads an image and generates its mipmaps; afterwards shaders can sample it.
GpuImage createTexture(const VulkanContext& context, const Image& image);

// The same for a BC7 image, which brings its own mipmaps.
GpuImage createTexture(const VulkanContext& context, const CompressedImage& image);

} // namespace skele
