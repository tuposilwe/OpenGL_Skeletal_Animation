#pragma once

#include "renderer/VulkanCommon.h"

#include <VkBootstrap.h>

#include <functional>

namespace skele {

class Window;

// The Vulkan objects that live for the whole program: instance, surface, GPU,
// device, queue and memory allocator.
class VulkanContext {
public:
    explicit VulkanContext(const Window& window);
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    vk::PhysicalDevice physicalDevice() const { return m_vkbDevice.physical_device.physical_device; }
    vk::Device device() const { return m_vkbDevice.device; }
    vk::Queue queue() const { return m_queue; } // graphics and present
    uint32_t queueFamily() const { return m_queueFamily; }
    VmaAllocator allocator() const { return m_allocator; }
    const vkb::Device& vkbDevice() const { return m_vkbDevice; }

    // Records commands, submits them and waits until the GPU has run them.
    void submitAndWait(const std::function<void(vk::CommandBuffer)>& record) const;

private:
    void destroy();

    vkb::Instance m_vkbInstance;
    VkSurfaceKHR m_surface = VK_NULL_HANDLE;
    vkb::Device m_vkbDevice;
    vk::Queue m_queue;
    uint32_t m_queueFamily = 0;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
};

} // namespace skele
