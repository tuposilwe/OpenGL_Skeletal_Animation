#version 460

layout (location = 0) in vec2 aPosition; // in pixels from the top left
layout (location = 1) in vec2 aTexCoords;

layout (push_constant) uniform Text {
    vec4 color;
    vec2 offset;
    vec2 windowSize;
} uText;

layout (location = 0) out vec2 vTexCoords;

void main()
{
    vec2 position = (aPosition + uText.offset) / uText.windowSize * 2.0 - 1.0;
    // The renderer's viewport has Y pointing up.
    gl_Position = vec4(position.x, -position.y, 0.0, 1.0);
    vTexCoords = aTexCoords;
}
