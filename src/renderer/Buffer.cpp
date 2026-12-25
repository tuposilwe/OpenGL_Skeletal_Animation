#include "renderer/Buffer.h"

#include "renderer/VulkanContext.h"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace skele {

Buffer::Buffer(const VulkanContext& context, vk::DeviceSize size, vk::BufferUsageFlags usage, Memory memory)
    : m_allocator(context.allocator()), m_size(size) {
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = static_cast<VkBufferUsageFlags>(usage);

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
    if (memory == Memory::CpuToGpu) {
        // The mapping is coherent, so writes need no explicit flush.
        allocationInfo.flags =
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        allocationInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    }

    VmaAllocationInfo result{};
    if (vmaCreateBuffer(m_allocator, &bufferInfo, &allocationInfo, &m_buffer, &m_allocation, &result) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create a GPU buffer");
    }
    m_mapped = result.pMappedData;
}

Buffer::~Buffer() {
    if (m_buffer) vmaDestroyBuffer(m_allocator, m_buffer, m_allocation);
}

Buffer::Buffer(Buffer&& other) noexcept
    : m_allocator(other.m_allocator),
      m_buffer(std::exchange(other.m_buffer, VK_NULL_HANDLE)),
      m_allocation(std::exchange(other.m_allocation, VK_NULL_HANDLE)),
      m_size(std::exchange(other.m_size, 0)),
      m_mapped(std::exchange(other.m_mapped, nullptr)) {}

Buffer Buffer::fromData(const VulkanContext& context, const void* data, vk::DeviceSize size,
                        vk::BufferUsageFlags usage) {
    Buffer staging(context, size, vk::BufferUsageFlagBits::eTransferSrc, Memory::CpuToGpu);
    staging.write(data, size);

    Buffer buffer(context, size, usage | vk::BufferUsageFlagBits::eTransferDst, Memory::Gpu);
    context.submitAndWait([&](vk::CommandBuffer commands) {
        commands.copyBuffer(staging.handle(), buffer.handle(), vk::BufferCopy(0, 0, size));
    });
    return buffer;
}

void Buffer::write(const void* data, vk::DeviceSize size, vk::DeviceSize offset) {
    if (!m_mapped || offset + size > m_size) throw std::logic_error("Invalid buffer write");
    std::memcpy(static_cast<char*>(m_mapped) + offset, data, size);
}

} // namespace skele
