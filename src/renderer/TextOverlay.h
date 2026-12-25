#pragma once

#include "renderer/Buffer.h"
#include "renderer/Font.h"
#include "renderer/GpuImage.h"
#include "renderer/VulkanCommon.h"

#include <filesystem>
#include <string_view>
#include <vector>

namespace skele {

class Swapchain;
class VulkanContext;

// Draws text on top of the scene, in the top left corner of the window.
class TextOverlay {
public:
    TextOverlay(const VulkanContext& context, const Swapchain& swapchain,
                const std::filesystem::path& shaderDirectory, const std::filesystem::path& fontPath,
                std::size_t framesInFlight);

    // Call while rendering, after the scene. The GPU must be done with the
    // previous use of `frameIndex`.
    void record(vk::CommandBuffer commands, std::size_t frameIndex, std::string_view text, vk::Extent2D windowSize);

private:
    Font m_font;
    GpuImage m_atlas;
    vk::UniqueSampler m_sampler;
    vk::UniqueDescriptorSetLayout m_setLayout;
    vk::UniqueDescriptorPool m_pool;
    vk::DescriptorSet m_set;
    vk::UniquePipelineLayout m_pipelineLayout;
    vk::UniquePipeline m_pipeline;
    std::vector<Buffer> m_vertices; // one per frame in flight
};

} // namespace skele
