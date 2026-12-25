#version 460

layout (location = 0) in vec3 vWorldPos;
layout (location = 1) in vec2 vTexCoords;
layout (location = 2) in mat3 vTangentToWorld;

layout (location = 0) out vec4 FragColor;

layout (set = 0, binding = 0) uniform Frame {
    mat4 viewProjection;
    vec4 viewPosition;
} uFrame;

// The renderer binds neutral textures where a material has none.
layout (set = 1, binding = 0) uniform sampler2D uDiffuseMap;
layout (set = 1, binding = 1) uniform sampler2D uNormalMap;
layout (set = 1, binding = 2) uniform sampler2D uSpecularMap;

const vec3 LIGHT_POS = vec3(0.0, 5.0, 0.0);
const vec3 LIGHT_COLOR = vec3(1.0);
const float AMBIENT = 0.3;
const float SHININESS = 32.0;

void main()
{
    vec4 color = texture(uDiffuseMap, vTexCoords);
    if (color.a < 0.1) discard;

    vec3 normal = normalize(vTangentToWorld * (texture(uNormalMap, vTexCoords).rgb * 2.0 - 1.0));
    float specularStrength = texture(uSpecularMap, vTexCoords).r;

    vec3 toLight = normalize(LIGHT_POS - vWorldPos);
    vec3 toViewer = normalize(uFrame.viewPosition.xyz - vWorldPos);

    float diffuse = max(dot(normal, toLight), 0.0);
    float specular = specularStrength * pow(max(dot(toViewer, reflect(-toLight, normal)), 0.0), SHININESS);

    FragColor = vec4((AMBIENT + diffuse + specular) * LIGHT_COLOR * color.rgb, 1.0);
}
