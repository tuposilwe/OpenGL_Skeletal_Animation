#pragma once

#include "renderer/VulkanCommon.h"

namespace skele {

class VulkanContext;

// A 2D Vulkan image with its memory and a view of all its mip levels.
class GpuImage {
public:
    struct Settings {
        vk::Extent2D extent;
        vk::Format format = vk::Format::eUndefined;
        vk::ImageUsageFlags usage;
        vk::ImageAspectFlags aspect = vk::ImageAspectFlagBits::eColor;
        vk::SampleCountFlagBits samples = vk::SampleCountFlagBits::e1;
        uint32_t mipLevels = 1;
    };

    GpuImage(const VulkanContext& context, const Settings& settings);
    ~GpuImage();

    GpuImage(GpuImage&& other) noexcept;
    GpuImage& operator=(GpuImage&&) = delete;
    GpuImage(const GpuImage&) = delete;
    GpuImage& operator=(const GpuImage&) = delete;

    vk::Image handle() const { return m_image; }
    vk::ImageView view() const { return m_view; }

private:
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    vk::Device m_device;
    VkImage m_image = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    vk::ImageView m_view;
};

// One layout change together with the accesses it has to wait for and block.
struct ImageTransition {
    vk::ImageLayout from;
    vk::ImageLayout to;
    vk::PipelineStageFlags2 waitStage;
    vk::AccessFlags2 waitAccess;
    vk::PipelineStageFlags2 blockStage;
    vk::AccessFlags2 blockAccess;
};

void transitionImage(vk::CommandBuffer commands, vk::Image image, const ImageTransition& transition,
                     vk::ImageSubresourceRange range = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1});

} // namespace skele
