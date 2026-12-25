#pragma once

#include "renderer/Buffer.h"
#include "renderer/GpuImage.h"
#include "renderer/Swapchain.h"
#include "renderer/TextOverlay.h"
#include "renderer/VulkanCommon.h"
#include "renderer/VulkanContext.h"

#include <glm/glm.hpp>

#include <array>
#include <filesystem>
#include <optional>
#include <string_view>
#include <vector>

namespace skele {

class Window;
struct Geometry;

// Everything that changes from frame to frame.
struct FrameData {
    glm::mat4 view{1.0f};
    glm::mat4 projection{1.0f}; // Y up, depth from 0 to 1
    glm::vec3 viewPosition{0.0f};
    glm::mat4 modelTransform{1.0f};
    const std::vector<glm::mat4>& boneMatrices;
    std::string_view text; // shown in the top left corner
};

// Draws the animated model and text with Vulkan.
class Renderer {
public:
    // `shaderDirectory` holds the compiled .spv files.
    Renderer(Window& window, const std::filesystem::path& shaderDirectory, const std::filesystem::path& fontPath);
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    // Copies the model to the GPU. Call once, before the first frame; the
    // geometry is not needed afterwards.
    void upload(const Geometry& geometry);

    void draw(const FrameData& frame);

private:
    // The CPU prepares one frame while the GPU draws the previous one.
    static constexpr std::size_t kFramesInFlight = 2;

    struct Mesh {
        Buffer vertices;
        Buffer indices;
        uint32_t indexCount;
        vk::DescriptorSet material; // owned by m_materialPool
    };

    struct Frame {
        vk::UniqueCommandPool commandPool;
        vk::CommandBuffer commands;
        vk::UniqueSemaphore imageAvailable;
        vk::UniqueFence finished;
        std::optional<Buffer> uniforms;
        vk::DescriptorSet uniformSet;
    };

    void createLayouts();
    void createFrames();
    void recreateSwapchain();
    void writeUniforms(Frame& frame, const FrameData& data);
    void record(vk::CommandBuffer commands, uint32_t imageIndex, std::size_t frameIndex, const FrameData& data);

    // Destroyed in reverse order, so the context has to come first.
    Window& m_window;
    VulkanContext m_context;
    Swapchain m_swapchain;

    vk::UniqueSampler m_sampler;
    vk::UniqueDescriptorSetLayout m_uniformLayout;
    vk::UniqueDescriptorSetLayout m_materialLayout;
    vk::UniquePipelineLayout m_pipelineLayout;
    vk::UniquePipeline m_pipeline;
    TextOverlay m_text;

    std::vector<GpuImage> m_textures;
    vk::UniqueDescriptorPool m_materialPool;
    std::vector<Mesh> m_meshes;

    vk::UniqueDescriptorPool m_uniformPool;
    std::array<Frame, kFramesInFlight> m_frames;
    std::size_t m_nextFrame = 0;
};

} // namespace skele
