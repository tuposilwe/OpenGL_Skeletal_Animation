#include "renderer/TextOverlay.h"

#include "renderer/Pipeline.h"
#include "renderer/Texture.h"
#include "renderer/VulkanContext.h"

#include <cstddef>

namespace skele {

namespace {

constexpr float kFontPixelHeight = 26.0f;
constexpr glm::vec2 kMargin(12.0f, 8.0f);
constexpr std::size_t kMaxLetters = 512;

// A dark copy behind the text keeps it readable on any background.
constexpr glm::vec2 kShadowOffset(2.0f, 2.0f);
constexpr glm::vec4 kShadowColor(0.0f, 0.0f, 0.0f, 0.7f);
constexpr glm::vec4 kTextColor(1.0f);

// Matches the push constants in shaders/text.vert and text.frag.
struct TextConstants {
    glm::vec4 color;
    glm::vec2 offset;
    glm::vec2 windowSize;
};

constexpr vk::ShaderStageFlags kConstantStages =
    vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment;

} // namespace

TextOverlay::TextOverlay(const VulkanContext& context, const Swapchain& swapchain,
                         const std::filesystem::path& shaderDirectory, const std::filesystem::path& fontPath,
                         std::size_t framesInFlight)
    : m_font(fontPath, kFontPixelHeight), m_atlas(createTexture(context, m_font.atlas())) {
    const vk::Device device = context.device();

    m_sampler = device.createSamplerUnique(
        vk::SamplerCreateInfo().setMagFilter(vk::Filter::eLinear).setMinFilter(vk::Filter::eLinear));

    const vk::DescriptorSetLayoutBinding binding(0, vk::DescriptorType::eCombinedImageSampler, 1,
                                                 vk::ShaderStageFlagBits::eFragment);
    m_setLayout = device.createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo().setBindings(binding));

    const vk::DescriptorPoolSize poolSize(vk::DescriptorType::eCombinedImageSampler, 1);
    m_pool = device.createDescriptorPoolUnique(vk::DescriptorPoolCreateInfo().setMaxSets(1).setPoolSizes(poolSize));
    m_set = device
                .allocateDescriptorSets(
                    vk::DescriptorSetAllocateInfo().setDescriptorPool(*m_pool).setSetLayouts(*m_setLayout))
                .front();
    const vk::DescriptorImageInfo image(*m_sampler, m_atlas.view(), vk::ImageLayout::eShaderReadOnlyOptimal);
    device.updateDescriptorSets(vk::WriteDescriptorSet()
                                    .setDstSet(m_set)
                                    .setDescriptorType(vk::DescriptorType::eCombinedImageSampler)
                                    .setImageInfo(image),
                                {});

    const vk::PushConstantRange constants(kConstantStages, 0, sizeof(TextConstants));
    m_pipelineLayout = device.createPipelineLayoutUnique(
        vk::PipelineLayoutCreateInfo().setSetLayouts(*m_setLayout).setPushConstantRanges(constants));

    PipelineSettings settings;
    settings.vertexShader = shaderDirectory / "text.vert.spv";
    settings.fragmentShader = shaderDirectory / "text.frag.spv";
    settings.vertexSize = sizeof(GlyphVertex);
    settings.attributes = {
        {0, 0, vk::Format::eR32G32Sfloat, offsetof(GlyphVertex, position)},
        {1, 0, vk::Format::eR32G32Sfloat, offsetof(GlyphVertex, texCoords)},
    };
    settings.depthTest = false;
    settings.alphaBlend = true;
    m_pipeline = createPipeline(device, *m_pipelineLayout, swapchain, settings);

    m_vertices.reserve(framesInFlight);
    for (std::size_t i = 0; i < framesInFlight; ++i) {
        m_vertices.emplace_back(context, kMaxLetters * 6 * sizeof(GlyphVertex),
                                vk::BufferUsageFlagBits::eVertexBuffer, Buffer::Memory::CpuToGpu);
    }
}

void TextOverlay::record(vk::CommandBuffer commands, std::size_t frameIndex, std::string_view text,
                         vk::Extent2D windowSize) {
    const std::vector<GlyphVertex> letters = m_font.layout(text.substr(0, kMaxLetters), kMargin);
    if (letters.empty()) return;

    Buffer& vertices = m_vertices[frameIndex];
    vertices.write(letters.data(), letters.size() * sizeof(GlyphVertex));

    commands.bindPipeline(vk::PipelineBindPoint::eGraphics, *m_pipeline);
    commands.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *m_pipelineLayout, 0, m_set, {});
    commands.bindVertexBuffers(0, vertices.handle(), vk::DeviceSize(0));

    TextConstants constants;
    constants.windowSize = {static_cast<float>(windowSize.width), static_cast<float>(windowSize.height)};
    const auto drawLetters = [&](glm::vec2 offset, const glm::vec4& color) {
        constants.offset = offset;
        constants.color = color;
        commands.pushConstants<TextConstants>(*m_pipelineLayout, kConstantStages, 0, constants);
        commands.draw(static_cast<uint32_t>(letters.size()), 1, 0, 0);
    };
    drawLetters(kShadowOffset, kShadowColor);
    drawLetters(glm::vec2(0.0f), kTextColor);
}

} // namespace skele
