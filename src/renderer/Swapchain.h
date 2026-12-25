#pragma once

#include "renderer/GpuImage.h"
#include "renderer/VulkanCommon.h"

#include <VkBootstrap.h>

#include <optional>
#include <vector>

namespace skele {

class VulkanContext;

// The images shown in the window, plus the multisampled color and depth images
// that share their size.
class Swapchain {
public:
    explicit Swapchain(const VulkanContext& context);
    ~Swapchain();

    Swapchain(const Swapchain&) = delete;
    Swapchain& operator=(const Swapchain&) = delete;

    // Adapts to the current window size. The GPU must be idle.
    void recreate();

    vk::SwapchainKHR handle() const { return m_swapchain.swapchain; }
    vk::Extent2D extent() const { return m_swapchain.extent; }
    vk::Image image(uint32_t index) const { return m_images[index]; }
    vk::ImageView view(uint32_t index) const { return m_views[index]; }
    // Signaled when image `index` is rendered and may be shown.
    vk::Semaphore renderFinished(uint32_t index) const { return m_renderFinished[index]; }

    vk::Format colorFormat() const { return static_cast<vk::Format>(m_swapchain.image_format); }
    vk::Format depthFormat() const { return vk::Format::eD32Sfloat; } // supported by every Vulkan GPU
    vk::SampleCountFlagBits samples() const { return m_samples; }

    // Rendering goes here and is resolved into the swapchain image.
    const GpuImage& multisampledColor() const { return *m_color; }
    const GpuImage& depth() const { return *m_depth; }

private:
    void create();
    void destroyImages();

    const VulkanContext& m_context;
    vk::SampleCountFlagBits m_samples;
    vkb::Swapchain m_swapchain;
    std::vector<vk::Image> m_images; // owned by the swapchain
    std::vector<vk::ImageView> m_views;
    std::vector<vk::Semaphore> m_renderFinished;
    std::optional<GpuImage> m_color;
    std::optional<GpuImage> m_depth;
};

} // namespace skele
