#include "renderer/Renderer.h"

#include "animation/Skeleton.h"
#include "app/Window.h"
#include "assets/Geometry.h"
#include "assets/Image.h"
#include "renderer/Pipeline.h"
#include "renderer/Texture.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace skele {

namespace {

// Matches the Frame block in the vertex and fragment shaders (std140 layout).
struct Uniforms {
    glm::mat4 viewProjection;
    glm::vec4 viewPosition;
    glm::mat4 bones[kMaxBones];
};

constexpr std::array<float, 4> kBackgroundColor{0.2f, 0.3f, 0.3f, 1.0f};
constexpr float kMaxAnisotropy = 8.0f;

// Diffuse, normal and specular, in the order of the shader bindings.
constexpr uint32_t kTexturesPerMaterial = 3;

// Used where a material has no texture: tan color, flat surface, half shiny.
constexpr unsigned char kDefaultPixels[kTexturesPerMaterial][4] = {
    {179, 128, 77, 255},
    {128, 128, 255, 255},
    {128, 128, 128, 255},
};

} // namespace

Renderer::Renderer(Window& window, const std::filesystem::path& shaderDirectory,
                   const std::filesystem::path& fontPath)
    : m_window(window),
      m_context(window),
      m_swapchain(m_context),
      m_text(m_context, m_swapchain, shaderDirectory, fontPath, kFramesInFlight) {
    createLayouts();
    createFrames();

    PipelineSettings settings;
    settings.vertexShader = shaderDirectory / "skinned.vert.spv";
    settings.fragmentShader = shaderDirectory / "skinned.frag.spv";
    settings.vertexSize = sizeof(Vertex);
    settings.attributes = {
        {0, 0, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, position)},
        {1, 0, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, normal)},
        {2, 0, vk::Format::eR32G32Sfloat, offsetof(Vertex, texCoords)},
        {3, 0, vk::Format::eR32G32B32A32Sint, offsetof(Vertex, bones)},
        {4, 0, vk::Format::eR32G32B32A32Sfloat, offsetof(Vertex, weights)},
        {5, 0, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, tangent)},
        {6, 0, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, bitangent)},
    };
    m_pipeline = createPipeline(m_context.device(), *m_pipelineLayout, m_swapchain, settings);
}

Renderer::~Renderer() {
    // Nothing may be destroyed while the GPU still uses it.
    static_cast<void>(vkDeviceWaitIdle(m_context.device()));
}

void Renderer::createLayouts() {
    const vk::Device device = m_context.device();

    auto samplerInfo = vk::SamplerCreateInfo()
                           .setMagFilter(vk::Filter::eLinear)
                           .setMinFilter(vk::Filter::eLinear)
                           .setMipmapMode(vk::SamplerMipmapMode::eLinear)
                           .setMaxLod(VK_LOD_CLAMP_NONE);
    if (m_context.vkbDevice().physical_device.features.samplerAnisotropy) {
        const float limit = m_context.physicalDevice().getProperties().limits.maxSamplerAnisotropy;
        samplerInfo.setAnisotropyEnable(true).setMaxAnisotropy(std::min(kMaxAnisotropy, limit));
    }
    m_sampler = device.createSamplerUnique(samplerInfo);

    // Set 0: per-frame values.
    const vk::DescriptorSetLayoutBinding uniforms(
        0, vk::DescriptorType::eUniformBuffer, 1,
        vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment);
    m_uniformLayout =
        device.createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo().setBindings(uniforms));

    // Set 1: the material's textures.
    std::array<vk::DescriptorSetLayoutBinding, kTexturesPerMaterial> textures;
    for (uint32_t i = 0; i < kTexturesPerMaterial; ++i) {
        textures[i] = {i, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment};
    }
    m_materialLayout =
        device.createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo().setBindings(textures));

    // Push constant: the model's transform.
    const vk::PushConstantRange transform(vk::ShaderStageFlagBits::eVertex, 0, sizeof(glm::mat4));
    const std::array layouts{*m_uniformLayout, *m_materialLayout};
    m_pipelineLayout = device.createPipelineLayoutUnique(
        vk::PipelineLayoutCreateInfo().setSetLayouts(layouts).setPushConstantRanges(transform));
}

void Renderer::createFrames() {
    const vk::Device device = m_context.device();
    const vk::DescriptorPoolSize poolSize(vk::DescriptorType::eUniformBuffer, kFramesInFlight);
    m_uniformPool = device.createDescriptorPoolUnique(
        vk::DescriptorPoolCreateInfo().setMaxSets(kFramesInFlight).setPoolSizes(poolSize));

    for (Frame& frame : m_frames) {
        frame.commandPool =
            device.createCommandPoolUnique({vk::CommandPoolCreateFlagBits::eTransient, m_context.queueFamily()});
        frame.commands =
            device.allocateCommandBuffers({*frame.commandPool, vk::CommandBufferLevel::ePrimary, 1}).front();
        frame.imageAvailable = device.createSemaphoreUnique({});
        // Signaled, because the first frame has nothing to wait for.
        frame.finished = device.createFenceUnique({vk::FenceCreateFlagBits::eSignaled});

        frame.uniforms.emplace(m_context, sizeof(Uniforms), vk::BufferUsageFlagBits::eUniformBuffer,
                               Buffer::Memory::CpuToGpu);
        frame.uniformSet = device
                               .allocateDescriptorSets(vk::DescriptorSetAllocateInfo()
                                                           .setDescriptorPool(*m_uniformPool)
                                                           .setSetLayouts(*m_uniformLayout))
                               .front();
        const vk::DescriptorBufferInfo bufferInfo(frame.uniforms->handle(), 0, sizeof(Uniforms));
        device.updateDescriptorSets(vk::WriteDescriptorSet()
                                        .setDstSet(frame.uniformSet)
                                        .setDescriptorType(vk::DescriptorType::eUniformBuffer)
                                        .setBufferInfo(bufferInfo),
                                    {});
    }
}

void Renderer::upload(const Geometry& geometry) {
    const vk::Device device = m_context.device();

    // The defaults come first, so texture `i` of the geometry ends up at
    // kTexturesPerMaterial + i.
    m_textures.reserve(kTexturesPerMaterial + geometry.images.size());
    for (const auto& pixels : kDefaultPixels) {
        m_textures.push_back(createTexture(m_context, Image::fromPixels(1, 1, pixels)));
    }
    for (const CompressedImage& image : geometry.images) m_textures.push_back(createTexture(m_context, image));

    const uint32_t meshCount = static_cast<uint32_t>(geometry.meshes.size());
    const vk::DescriptorPoolSize poolSize(vk::DescriptorType::eCombinedImageSampler,
                                          meshCount * kTexturesPerMaterial);
    m_materialPool = device.createDescriptorPoolUnique(
        vk::DescriptorPoolCreateInfo().setMaxSets(meshCount).setPoolSizes(poolSize));

    m_meshes.reserve(meshCount);
    for (const MeshData& mesh : geometry.meshes) {
        if (mesh.indices.empty()) continue;

        const vk::DescriptorSet material = device
                                               .allocateDescriptorSets(vk::DescriptorSetAllocateInfo()
                                                                           .setDescriptorPool(*m_materialPool)
                                                                           .setSetLayouts(*m_materialLayout))
                                               .front();
        const int images[] = {mesh.material.diffuse, mesh.material.normal, mesh.material.specular};
        std::array<vk::DescriptorImageInfo, kTexturesPerMaterial> imageInfos;
        for (uint32_t i = 0; i < kTexturesPerMaterial; ++i) {
            const std::size_t texture = images[i] >= 0 ? kTexturesPerMaterial + images[i] : i;
            imageInfos[i] = {*m_sampler, m_textures[texture].view(), vk::ImageLayout::eShaderReadOnlyOptimal};
        }
        std::array<vk::WriteDescriptorSet, kTexturesPerMaterial> writes;
        for (uint32_t i = 0; i < kTexturesPerMaterial; ++i) {
            writes[i]
                .setDstSet(material)
                .setDstBinding(i)
                .setDescriptorType(vk::DescriptorType::eCombinedImageSampler)
                .setImageInfo(imageInfos[i]);
        }
        device.updateDescriptorSets(writes, {});

        m_meshes.push_back({Buffer::fromData(m_context, mesh.vertices.data(),
                                                 mesh.vertices.size() * sizeof(Vertex),
                                                 vk::BufferUsageFlagBits::eVertexBuffer),
                                Buffer::fromData(m_context, mesh.indices.data(),
                                                 mesh.indices.size() * sizeof(uint32_t),
                                                 vk::BufferUsageFlagBits::eIndexBuffer),
                                static_cast<uint32_t>(mesh.indices.size()), material});
    }
}

void Renderer::recreateSwapchain() {
    m_context.device().waitIdle();
    m_swapchain.recreate();
}

void Renderer::draw(const FrameData& data) {
    if (m_window.isMinimized()) return; // there is no image to draw into
    if (m_window.consumeResized()) recreateSwapchain();

    const vk::Device device = m_context.device();
    Frame& frame = m_frames[m_nextFrame];
    if (device.waitForFences(*frame.finished, VK_TRUE, UINT64_MAX) != vk::Result::eSuccess) {
        throw std::runtime_error("Failed to wait for the GPU");
    }

    // The pointer versions of acquire and present return "out of date", which is
    // normal while resizing, instead of throwing it.
    uint32_t imageIndex = 0;
    const vk::Result acquired =
        device.acquireNextImageKHR(m_swapchain.handle(), UINT64_MAX, *frame.imageAvailable, nullptr, &imageIndex);
    if (acquired == vk::Result::eErrorOutOfDateKHR) {
        recreateSwapchain();
        return;
    }
    if (acquired != vk::Result::eSuccess && acquired != vk::Result::eSuboptimalKHR) {
        throw std::runtime_error("Failed to get a window image: " + vk::to_string(acquired));
    }

    // Reset only now: returning earlier must leave the fence signaled.
    device.resetFences(*frame.finished);
    writeUniforms(frame, data);

    device.resetCommandPool(*frame.commandPool);
    frame.commands.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
    record(frame.commands, imageIndex, m_nextFrame, data);
    frame.commands.end();

    const vk::Semaphore renderFinished = m_swapchain.renderFinished(imageIndex);
    const auto wait = vk::SemaphoreSubmitInfo()
                          .setSemaphore(*frame.imageAvailable)
                          .setStageMask(vk::PipelineStageFlagBits2::eColorAttachmentOutput);
    const auto signal = vk::SemaphoreSubmitInfo()
                            .setSemaphore(renderFinished)
                            .setStageMask(vk::PipelineStageFlagBits2::eAllCommands);
    const auto commands = vk::CommandBufferSubmitInfo().setCommandBuffer(frame.commands);
    m_context.queue().submit2(vk::SubmitInfo2()
                                  .setWaitSemaphoreInfos(wait)
                                  .setCommandBufferInfos(commands)
                                  .setSignalSemaphoreInfos(signal),
                              *frame.finished);
    m_nextFrame = (m_nextFrame + 1) % kFramesInFlight;

    const vk::SwapchainKHR swapchain = m_swapchain.handle();
    const auto presentInfo = vk::PresentInfoKHR()
                                 .setWaitSemaphores(renderFinished)
                                 .setSwapchains(swapchain)
                                 .setImageIndices(imageIndex);
    const vk::Result presented = m_context.queue().presentKHR(&presentInfo);
    if (presented == vk::Result::eErrorOutOfDateKHR || presented == vk::Result::eSuboptimalKHR) {
        // While minimizing, the window has no size and no swapchain can be made.
        if (!m_window.isMinimized()) recreateSwapchain();
    }
    else if (presented != vk::Result::eSuccess) {
        throw std::runtime_error("Failed to show a frame: " + vk::to_string(presented));
    }
}

void Renderer::writeUniforms(Frame& frame, const FrameData& data) {
    const glm::mat4 viewProjection = data.projection * data.view;
    const glm::vec4 viewPosition(data.viewPosition, 1.0f);
    frame.uniforms->write(&viewProjection, sizeof(viewProjection), offsetof(Uniforms, viewProjection));
    frame.uniforms->write(&viewPosition, sizeof(viewPosition), offsetof(Uniforms, viewPosition));
    frame.uniforms->write(data.boneMatrices.data(), data.boneMatrices.size() * sizeof(glm::mat4),
                          offsetof(Uniforms, bones));
}

void Renderer::record(vk::CommandBuffer commands, uint32_t imageIndex, std::size_t frameIndex,
                      const FrameData& data) {
    using Layout = vk::ImageLayout;
    using Stage = vk::PipelineStageFlagBits2;
    using Access = vk::AccessFlagBits2;

    // The old contents are not needed, so every image starts as "undefined". The
    // color and depth images are shared by all frames; waiting for the writes of
    // the previous frame keeps the two apart.
    const ImageTransition startColor{Layout::eUndefined, Layout::eColorAttachmentOptimal,
                                     Stage::eColorAttachmentOutput, Access::eColorAttachmentWrite,
                                     Stage::eColorAttachmentOutput,
                                     Access::eColorAttachmentWrite | Access::eColorAttachmentRead};
    const vk::PipelineStageFlags2 depthStages = Stage::eEarlyFragmentTests | Stage::eLateFragmentTests;
    const ImageTransition startDepth{Layout::eUndefined, Layout::eDepthAttachmentOptimal, depthStages,
                                     Access::eDepthStencilAttachmentWrite, depthStages,
                                     Access::eDepthStencilAttachmentWrite | Access::eDepthStencilAttachmentRead};
    transitionImage(commands, m_swapchain.image(imageIndex), startColor);
    transitionImage(commands, m_swapchain.multisampledColor().handle(), startColor);
    transitionImage(commands, m_swapchain.depth().handle(), startDepth, {vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1});

    const auto color = vk::RenderingAttachmentInfo()
                           .setImageView(m_swapchain.multisampledColor().view())
                           .setImageLayout(Layout::eColorAttachmentOptimal)
                           .setLoadOp(vk::AttachmentLoadOp::eClear)
                           .setStoreOp(vk::AttachmentStoreOp::eDontCare) // only the resolved image is kept
                           .setClearValue(vk::ClearColorValue(kBackgroundColor))
                           .setResolveMode(vk::ResolveModeFlagBits::eAverage)
                           .setResolveImageView(m_swapchain.view(imageIndex))
                           .setResolveImageLayout(Layout::eColorAttachmentOptimal);
    const auto depth = vk::RenderingAttachmentInfo()
                           .setImageView(m_swapchain.depth().view())
                           .setImageLayout(Layout::eDepthAttachmentOptimal)
                           .setLoadOp(vk::AttachmentLoadOp::eClear)
                           .setStoreOp(vk::AttachmentStoreOp::eDontCare)
                           .setClearValue(vk::ClearDepthStencilValue(1.0f, 0));

    const vk::Extent2D extent = m_swapchain.extent();
    const vk::Rect2D area({0, 0}, extent);
    commands.beginRendering(vk::RenderingInfo()
                                .setRenderArea(area)
                                .setLayerCount(1)
                                .setColorAttachments(color)
                                .setPDepthAttachment(&depth));

    // The negative height turns Vulkan's downward Y axis back up.
    const float width = static_cast<float>(extent.width);
    const float height = static_cast<float>(extent.height);
    commands.setViewport(0, vk::Viewport(0.0f, height, width, -height, 0.0f, 1.0f));
    commands.setScissor(0, area);
    commands.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *m_pipelineLayout, 0,
                                m_frames[frameIndex].uniformSet, {});
    commands.pushConstants<glm::mat4>(*m_pipelineLayout, vk::ShaderStageFlagBits::eVertex, 0,
                                      data.modelTransform);

    commands.bindPipeline(vk::PipelineBindPoint::eGraphics, *m_pipeline);
    for (const Mesh& mesh : m_meshes) {
        commands.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *m_pipelineLayout, 1, mesh.material, {});
        commands.bindVertexBuffers(0, mesh.vertices.handle(), vk::DeviceSize(0));
        commands.bindIndexBuffer(mesh.indices.handle(), 0, vk::IndexType::eUint32);
        commands.drawIndexed(mesh.indexCount, 1, 0, 0, 0);
    }

    m_text.record(commands, frameIndex, data.text, extent);

    commands.endRendering();

    transitionImage(commands, m_swapchain.image(imageIndex),
                    {Layout::eColorAttachmentOptimal, Layout::ePresentSrcKHR, Stage::eColorAttachmentOutput,
                     Access::eColorAttachmentWrite, Stage::eNone, {}});
}

} // namespace skele
