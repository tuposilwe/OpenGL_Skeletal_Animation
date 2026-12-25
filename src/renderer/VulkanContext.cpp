#include "renderer/VulkanContext.h"

#include "app/Window.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace skele {

namespace {

// Validation layers report incorrect Vulkan calls but slow every call down, so
// they are on only in Debug builds. SKELE_VALIDATION=1 or 0 overrides that.
bool validationWanted() {
    if (const char* value = std::getenv("SKELE_VALIDATION")) return std::string_view(value) != "0";
#ifdef NDEBUG
    return false;
#else
    return true;
#endif
}

template <typename T>
T unwrap(vkb::Result<T> result, const char* action) {
    if (!result) throw std::runtime_error(std::string("Failed to ") + action + ": " + result.error().message());
    return std::move(result.value());
}

} // namespace

VulkanContext::VulkanContext(const Window& window) {
    try {
        const bool validation = validationWanted();
        vkb::InstanceBuilder instanceBuilder;
        instanceBuilder.set_app_name("Skeletal Animation").require_api_version(1, 3, 0);
        if (validation) instanceBuilder.request_validation_layers().use_default_debug_messenger();
        m_vkbInstance = unwrap(instanceBuilder.build(), "create a Vulkan 1.3 instance");

        m_surface = window.createSurface(m_vkbInstance.instance);

        VkPhysicalDeviceVulkan13Features features13{};
        features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        features13.dynamicRendering = VK_TRUE;
        features13.synchronization2 = VK_TRUE;
        features13.shaderDemoteToHelperInvocation = VK_TRUE; // what "discard" compiles to
        VkPhysicalDeviceFeatures features{};
        features.textureCompressionBC = VK_TRUE; // every desktop GPU has it
        vkb::PhysicalDevice gpu = unwrap(vkb::PhysicalDeviceSelector(m_vkbInstance)
                                             .set_surface(m_surface)
                                             .set_minimum_version(1, 3)
                                             .set_required_features(features)
                                             .set_required_features_13(features13)
                                             .select(),
                                         "find a GPU with Vulkan 1.3 and BC7 textures");
        VkPhysicalDeviceFeatures anisotropy{};
        anisotropy.samplerAnisotropy = VK_TRUE;
        gpu.enable_features_if_present(anisotropy);

        m_vkbDevice = unwrap(vkb::DeviceBuilder(gpu).build(), "create the Vulkan device");
        m_queue = unwrap(m_vkbDevice.get_queue(vkb::QueueType::graphics), "get the graphics queue");
        m_queueFamily = unwrap(m_vkbDevice.get_queue_index(vkb::QueueType::graphics), "get the graphics queue");

        VmaAllocatorCreateInfo allocatorInfo{};
        allocatorInfo.vulkanApiVersion = VK_API_VERSION_1_3;
        allocatorInfo.instance = m_vkbInstance.instance;
        allocatorInfo.physicalDevice = gpu.physical_device;
        allocatorInfo.device = m_vkbDevice.device;
        if (vmaCreateAllocator(&allocatorInfo, &m_allocator) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create the Vulkan memory allocator");
        }

        std::cout << "GPU: " << gpu.name << " (Vulkan, validation " << (validation ? "on" : "off") << ")" << std::endl;
    }
    catch (...) {
        destroy(); // a throwing constructor does not run the destructor
        throw;
    }
}

VulkanContext::~VulkanContext() {
    destroy();
}

void VulkanContext::destroy() {
    if (m_allocator) vmaDestroyAllocator(m_allocator);
    if (m_vkbDevice.device) vkb::destroy_device(m_vkbDevice);
    if (m_surface) vkb::destroy_surface(m_vkbInstance, m_surface);
    if (m_vkbInstance.instance) vkb::destroy_instance(m_vkbInstance);
}

void VulkanContext::submitAndWait(const std::function<void(vk::CommandBuffer)>& record) const {
    const vk::UniqueCommandPool pool =
        device().createCommandPoolUnique({vk::CommandPoolCreateFlagBits::eTransient, m_queueFamily});
    const vk::CommandBuffer commands =
        device().allocateCommandBuffers({*pool, vk::CommandBufferLevel::ePrimary, 1}).front();

    commands.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
    record(commands);
    commands.end();

    const vk::UniqueFence done = device().createFenceUnique({});
    m_queue.submit(vk::SubmitInfo().setCommandBuffers(commands), *done);
    if (device().waitForFences(*done, VK_TRUE, UINT64_MAX) != vk::Result::eSuccess) {
        throw std::runtime_error("Failed to wait for a GPU upload");
    }
}

} // namespace skele
