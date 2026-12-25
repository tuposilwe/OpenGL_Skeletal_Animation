#version 460

layout (location = 0) in vec2 vTexCoords;

layout (location = 0) out vec4 FragColor;

layout (push_constant) uniform Text {
    vec4 color;
} uText;

layout (set = 0, binding = 0) uniform sampler2D uAtlas;

void main()
{
    FragColor = uText.color * texture(uAtlas, vTexCoords);
}
