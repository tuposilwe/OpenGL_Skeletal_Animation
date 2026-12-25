#pragma once

#include "renderer/VulkanCommon.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace skele {

class Swapchain;

struct PipelineSettings {
    std::filesystem::path vertexShader; // both are SPIR-V files
    std::filesystem::path fragmentShader;
    uint32_t vertexSize = 0; // in bytes
    std::vector<vk::VertexInputAttributeDescription> attributes;
    bool depthTest = true;
    bool alphaBlend = false;
};

// Builds a pipeline that draws triangles into the swapchain's images.
vk::UniquePipeline createPipeline(vk::Device device, vk::PipelineLayout layout, const Swapchain& swapchain,
                                  const PipelineSettings& settings);

} // namespace skele
