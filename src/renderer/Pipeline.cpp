#include "renderer/Pipeline.h"

#include "renderer/Swapchain.h"

#include <array>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace skele {

namespace {

vk::UniqueShaderModule loadShader(vk::Device device, const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open shader " + path.string());
    std::vector<uint32_t> code(static_cast<std::size_t>(file.tellg()) / sizeof(uint32_t));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(code.size() * sizeof(uint32_t)));
    return device.createShaderModuleUnique(vk::ShaderModuleCreateInfo().setCode(code));
}

} // namespace

vk::UniquePipeline createPipeline(vk::Device device, vk::PipelineLayout layout, const Swapchain& swapchain,
                                  const PipelineSettings& settings) {
    const vk::UniqueShaderModule vertexModule = loadShader(device, settings.vertexShader);
    const vk::UniqueShaderModule fragmentModule = loadShader(device, settings.fragmentShader);
    const std::array stages{
        vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eVertex, *vertexModule, "main"),
        vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eFragment, *fragmentModule, "main"),
    };

    const vk::VertexInputBindingDescription binding(0, settings.vertexSize, vk::VertexInputRate::eVertex);
    const auto vertexInput =
        vk::PipelineVertexInputStateCreateInfo().setVertexBindingDescriptions(binding).setVertexAttributeDescriptions(
            settings.attributes);
    const vk::PipelineInputAssemblyStateCreateInfo inputAssembly({}, vk::PrimitiveTopology::eTriangleList);

    // Viewport and scissor are set every frame, so resizing needs no new pipeline.
    const auto viewport = vk::PipelineViewportStateCreateInfo().setViewportCount(1).setScissorCount(1);
    const std::array dynamicStates{vk::DynamicState::eViewport, vk::DynamicState::eScissor};
    const auto dynamicState = vk::PipelineDynamicStateCreateInfo().setDynamicStates(dynamicStates);

    // Both sides are drawn: hair and clothes are often single-sided surfaces.
    const auto rasterization =
        vk::PipelineRasterizationStateCreateInfo().setCullMode(vk::CullModeFlagBits::eNone).setLineWidth(1.0f);
    const vk::PipelineMultisampleStateCreateInfo multisample({}, swapchain.samples());
    const auto depth = vk::PipelineDepthStencilStateCreateInfo()
                           .setDepthTestEnable(settings.depthTest)
                           .setDepthWriteEnable(settings.depthTest)
                           .setDepthCompareOp(vk::CompareOp::eLess);

    using Component = vk::ColorComponentFlagBits;
    const auto attachment = vk::PipelineColorBlendAttachmentState()
                                .setBlendEnable(settings.alphaBlend)
                                .setSrcColorBlendFactor(vk::BlendFactor::eSrcAlpha)
                                .setDstColorBlendFactor(vk::BlendFactor::eOneMinusSrcAlpha)
                                .setSrcAlphaBlendFactor(vk::BlendFactor::eOne)
                                .setDstAlphaBlendFactor(vk::BlendFactor::eOneMinusSrcAlpha)
                                .setColorWriteMask(Component::eR | Component::eG | Component::eB | Component::eA);
    const auto blending = vk::PipelineColorBlendStateCreateInfo().setAttachments(attachment);

    const vk::Format colorFormat = swapchain.colorFormat();
    const auto rendering = vk::PipelineRenderingCreateInfo()
                               .setColorAttachmentFormats(colorFormat)
                               .setDepthAttachmentFormat(swapchain.depthFormat());

    return device
        .createGraphicsPipelineUnique({}, vk::GraphicsPipelineCreateInfo()
                                              .setPNext(&rendering)
                                              .setStages(stages)
                                              .setPVertexInputState(&vertexInput)
                                              .setPInputAssemblyState(&inputAssembly)
                                              .setPViewportState(&viewport)
                                              .setPRasterizationState(&rasterization)
                                              .setPMultisampleState(&multisample)
                                              .setPDepthStencilState(&depth)
                                              .setPColorBlendState(&blending)
                                              .setPDynamicState(&dynamicState)
                                              .setLayout(layout))
        .value;
}

} // namespace skele
