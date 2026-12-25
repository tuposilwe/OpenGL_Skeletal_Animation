#include "renderer/Texture.h"

#include "assets/CompressedImage.h"
#include "assets/Image.h"
#include "renderer/Buffer.h"
#include "renderer/VulkanContext.h"

#include <algorithm>
#include <bit>
#include <vector>

namespace skele {

namespace {

// Values are used as stored, without sRGB conversion, here and in the
// swapchain. Vulkan guarantees linear blits for this format.
constexpr vk::Format kFormat = vk::Format::eR8G8B8A8Unorm;
constexpr vk::Format kCompressedFormat = vk::Format::eBc7UnormBlock;

vk::ImageSubresourceRange mipRange(uint32_t first, uint32_t count) {
    return {vk::ImageAspectFlagBits::eColor, first, count, 0, 1};
}

// Shrinks every level into the next one and leaves all of them ready for sampling.
void generateMipmaps(vk::CommandBuffer commands, vk::Image image, vk::Extent2D extent, uint32_t mipLevels) {
    using Layout = vk::ImageLayout;
    using Stage = vk::PipelineStageFlagBits2;
    using Access = vk::AccessFlagBits2;

    vk::Offset3D size(static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1);
    for (uint32_t level = 1; level < mipLevels; ++level) {
        transitionImage(commands, image,
                        {Layout::eTransferDstOptimal, Layout::eTransferSrcOptimal, Stage::eTransfer,
                         Access::eTransferWrite, Stage::eTransfer, Access::eTransferRead},
                        mipRange(level - 1, 1));

        const vk::Offset3D nextSize(std::max(size.x / 2, 1), std::max(size.y / 2, 1), 1);
        const vk::ImageBlit blit({vk::ImageAspectFlagBits::eColor, level - 1, 0, 1}, {vk::Offset3D(), size},
                                 {vk::ImageAspectFlagBits::eColor, level, 0, 1}, {vk::Offset3D(), nextSize});
        commands.blitImage(image, Layout::eTransferSrcOptimal, image, Layout::eTransferDstOptimal, blit,
                           vk::Filter::eLinear);
        size = nextSize;
    }

    if (mipLevels > 1) {
        transitionImage(commands, image,
                        {Layout::eTransferSrcOptimal, Layout::eShaderReadOnlyOptimal, Stage::eTransfer,
                         Access::eTransferRead, Stage::eFragmentShader, Access::eShaderSampledRead},
                        mipRange(0, mipLevels - 1));
    }
    // The last level was only written, never read.
    transitionImage(commands, image,
                    {Layout::eTransferDstOptimal, Layout::eShaderReadOnlyOptimal, Stage::eTransfer,
                     Access::eTransferWrite, Stage::eFragmentShader, Access::eShaderSampledRead},
                    mipRange(mipLevels - 1, 1));
}

} // namespace

GpuImage createTexture(const VulkanContext& context, const Image& image) {
    const vk::Extent2D extent(static_cast<uint32_t>(image.width()), static_cast<uint32_t>(image.height()));
    const uint32_t mipLevels = static_cast<uint32_t>(std::bit_width(std::max(extent.width, extent.height)));

    Buffer staging(context, image.sizeInBytes(), vk::BufferUsageFlagBits::eTransferSrc, Buffer::Memory::CpuToGpu);
    staging.write(image.pixels(), image.sizeInBytes());

    GpuImage::Settings settings;
    settings.extent = extent;
    settings.format = kFormat;
    settings.usage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eTransferSrc |
                     vk::ImageUsageFlagBits::eSampled;
    settings.mipLevels = mipLevels;
    GpuImage texture(context, settings);

    context.submitAndWait([&](vk::CommandBuffer commands) {
        transitionImage(commands, texture.handle(),
                        {vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
                         vk::PipelineStageFlagBits2::eNone, {}, vk::PipelineStageFlagBits2::eTransfer,
                         vk::AccessFlagBits2::eTransferWrite},
                        mipRange(0, mipLevels));
        commands.copyBufferToImage(staging.handle(), texture.handle(), vk::ImageLayout::eTransferDstOptimal,
                                   vk::BufferImageCopy(0, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, 1}, {},
                                                       {extent.width, extent.height, 1}));
        generateMipmaps(commands, texture.handle(), extent, mipLevels);
    });
    return texture;
}

GpuImage createTexture(const VulkanContext& context, const CompressedImage& image) {
    const uint32_t mipLevels = image.mipLevels();

    Buffer staging(context, image.blocks.size(), vk::BufferUsageFlagBits::eTransferSrc, Buffer::Memory::CpuToGpu);
    staging.write(image.blocks.data(), image.blocks.size());

    std::vector<vk::BufferImageCopy> copies;
    vk::DeviceSize offset = 0;
    for (uint32_t level = 0; level < mipLevels; ++level) {
        copies.push_back({offset, 0, 0, {vk::ImageAspectFlagBits::eColor, level, 0, 1}, {},
                          {image.levelWidth(level), image.levelHeight(level), 1}});
        offset += image.levelBytes(level);
    }

    GpuImage::Settings settings;
    settings.extent = vk::Extent2D(image.width, image.height);
    settings.format = kCompressedFormat;
    settings.usage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled;
    settings.mipLevels = mipLevels;
    GpuImage texture(context, settings);

    context.submitAndWait([&](vk::CommandBuffer commands) {
        transitionImage(commands, texture.handle(),
                        {vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
                         vk::PipelineStageFlagBits2::eNone, {}, vk::PipelineStageFlagBits2::eTransfer,
                         vk::AccessFlagBits2::eTransferWrite},
                        mipRange(0, mipLevels));
        commands.copyBufferToImage(staging.handle(), texture.handle(), vk::ImageLayout::eTransferDstOptimal, copies);
        transitionImage(commands, texture.handle(),
                        {vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eShaderReadOnlyOptimal,
                         vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
                         vk::PipelineStageFlagBits2::eFragmentShader, vk::AccessFlagBits2::eShaderSampledRead},
                        mipRange(0, mipLevels));
    });
    return texture;
}

} // namespace skele
