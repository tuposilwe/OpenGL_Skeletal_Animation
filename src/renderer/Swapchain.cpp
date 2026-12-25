#include "renderer/Swapchain.h"

#include "renderer/VulkanContext.h"

#include <stdexcept>

namespace skele {

Swapchain::Swapchain(const VulkanContext& context)
    : m_context(context),
      m_samples(vk::SampleCountFlagBits::e4) { // every Vulkan GPU supports 4x for these formats
    create();
}

Swapchain::~Swapchain() {
    destroyImages();
    vkb::destroy_swapchain(m_swapchain);
}

void Swapchain::recreate() {
    destroyImages();
    create();
}

void Swapchain::create() {
    const vkb::Swapchain old = m_swapchain;
    // UNORM shows colors exactly as the shaders write them; FIFO is vsync.
    auto result = vkb::SwapchainBuilder(m_context.vkbDevice())
                      .set_old_swapchain(old)
                      .set_desired_format({VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
                      .add_fallback_format({VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
                      .set_desired_present_mode(VK_PRESENT_MODE_FIFO_KHR)
                      .build();
    if (!result) throw std::runtime_error("Failed to create the swapchain: " + result.error().message());
    m_swapchain = result.value();
    if (old.swapchain) vkb::destroy_swapchain(old);

    const vk::Device device = m_context.device();
    for (const vk::Image image : device.getSwapchainImagesKHR(handle())) {
        m_images.push_back(image);
        m_views.push_back(device.createImageView(vk::ImageViewCreateInfo()
                                                     .setImage(image)
                                                     .setViewType(vk::ImageViewType::e2D)
                                                     .setFormat(colorFormat())
                                                     .setSubresourceRange({vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1})));
        m_renderFinished.push_back(device.createSemaphore({}));
    }

    GpuImage::Settings color;
    color.extent = extent();
    color.format = colorFormat();
    color.usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransientAttachment;
    color.samples = m_samples;
    m_color.emplace(m_context, color);

    GpuImage::Settings depth = color;
    depth.format = depthFormat();
    depth.usage = vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eTransientAttachment;
    depth.aspect = vk::ImageAspectFlagBits::eDepth;
    m_depth.emplace(m_context, depth);
}

void Swapchain::destroyImages() {
    m_color.reset();
    m_depth.reset();
    for (const vk::ImageView view : m_views) m_context.device().destroyImageView(view);
    for (const vk::Semaphore semaphore : m_renderFinished) m_context.device().destroySemaphore(semaphore);
    m_views.clear();
    m_renderFinished.clear();
    m_images.clear();
}

} // namespace skele
