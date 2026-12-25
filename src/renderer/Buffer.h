#pragma once

#include "renderer/VulkanCommon.h"

namespace skele {

class VulkanContext;

// A Vulkan buffer together with its memory.
class Buffer {
public:
    enum class Memory {
        Gpu,        // fast for the GPU, filled with fromData()
        CpuToGpu    // stays mapped, filled with write()
    };

    Buffer(const VulkanContext& context, vk::DeviceSize size, vk::BufferUsageFlags usage, Memory memory);
    ~Buffer();

    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&&) = delete;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    // Creates GPU memory and fills it through a temporary staging buffer.
    static Buffer fromData(const VulkanContext& context, const void* data, vk::DeviceSize size,
                           vk::BufferUsageFlags usage);

    // Only for CpuToGpu buffers.
    void write(const void* data, vk::DeviceSize size, vk::DeviceSize offset = 0);

    vk::Buffer handle() const { return m_buffer; }

private:
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkBuffer m_buffer = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    vk::DeviceSize m_size = 0;
    void* m_mapped = nullptr;
};

} // namespace skele
