#include "renderer/GpuImage.h"

#include "renderer/VulkanContext.h"

#include <stdexcept>
#include <utility>

namespace skele {

GpuImage::GpuImage(const VulkanContext& context, const Settings& settings)
    : m_allocator(context.allocator()), m_device(context.device()) {
    const VkImageCreateInfo imageInfo = vk::ImageCreateInfo()
                                            .setImageType(vk::ImageType::e2D)
                                            .setFormat(settings.format)
                                            .setExtent({settings.extent.width, settings.extent.height, 1})
                                            .setMipLevels(settings.mipLevels)
                                            .setArrayLayers(1)
                                            .setSamples(settings.samples)
                                            .setUsage(settings.usage);
    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
    if (vmaCreateImage(m_allocator, &imageInfo, &allocationInfo, &m_image, &m_allocation, nullptr) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create a GPU image");
    }

    m_view = m_device.createImageView(vk::ImageViewCreateInfo()
                                          .setImage(m_image)
                                          .setViewType(vk::ImageViewType::e2D)
                                          .setFormat(settings.format)
                                          .setSubresourceRange({settings.aspect, 0, settings.mipLevels, 0, 1}));
}

GpuImage::~GpuImage() {
    if (!m_image) return;
    m_device.destroyImageView(m_view);
    vmaDestroyImage(m_allocator, m_image, m_allocation);
}

GpuImage::GpuImage(GpuImage&& other) noexcept
    : m_allocator(other.m_allocator),
      m_device(other.m_device),
      m_image(std::exchange(other.m_image, VK_NULL_HANDLE)),
      m_allocation(std::exchange(other.m_allocation, VK_NULL_HANDLE)),
      m_view(std::exchange(other.m_view, nullptr)) {}

void transitionImage(vk::CommandBuffer commands, vk::Image image, const ImageTransition& transition,
                     vk::ImageSubresourceRange range) {
    const auto barrier = vk::ImageMemoryBarrier2()
                             .setOldLayout(transition.from)
                             .setNewLayout(transition.to)
                             .setSrcStageMask(transition.waitStage)
                             .setSrcAccessMask(transition.waitAccess)
                             .setDstStageMask(transition.blockStage)
                             .setDstAccessMask(transition.blockAccess)
                             .setSrcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                             .setDstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                             .setImage(image)
                             .setSubresourceRange(range);
    commands.pipelineBarrier2(vk::DependencyInfo().setImageMemoryBarriers(barrier));
}

} // namespace skele
