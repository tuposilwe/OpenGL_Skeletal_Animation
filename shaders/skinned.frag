#version 330 core

in vec3 vWorldPos;
in vec2 vTexCoords;
in mat3 vTangentToWorld;

out vec4 FragColor;

uniform sampler2D uDiffuseMap;
uniform sampler2D uNormalMap;
uniform sampler2D uSpecularMap;
uniform bool uHasDiffuseMap;
uniform bool uHasNormalMap;
uniform bool uHasSpecularMap;

uniform vec3 uViewPos;

const vec3 LIGHT_POS = vec3(0.0, 5.0, 0.0);
const vec3 LIGHT_COLOR = vec3(1.0);
const float AMBIENT = 0.3;
const float SHININESS = 32.0;

// Used when the material has no texture for them.
const vec4 DEFAULT_COLOR = vec4(0.7, 0.5, 0.3, 1.0);
const float DEFAULT_SPECULAR = 0.5;

void main()
{
    vec4 color = uHasDiffuseMap ? texture(uDiffuseMap, vTexCoords) : DEFAULT_COLOR;
    if (color.a < 0.1) discard;

    vec3 normal = uHasNormalMap
        ? normalize(vTangentToWorld * (texture(uNormalMap, vTexCoords).rgb * 2.0 - 1.0))
        : normalize(vTangentToWorld[2]);
    float specularStrength = uHasSpecularMap ? texture(uSpecularMap, vTexCoords).r : DEFAULT_SPECULAR;

    vec3 toLight = normalize(LIGHT_POS - vWorldPos);
    vec3 toViewer = normalize(uViewPos - vWorldPos);

    float diffuse = max(dot(normal, toLight), 0.0);
    float specular = specularStrength * pow(max(dot(toViewer, reflect(-toLight, normal)), 0.0), SHININESS);

    FragColor = vec4((AMBIENT + diffuse + specular) * LIGHT_COLOR * color.rgb, color.a);
}
