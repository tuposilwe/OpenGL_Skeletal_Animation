#pragma once

#include "assets/CompressedImage.h"

#include <glm/glm.hpp>

#include <cstdint>
#include <vector>

namespace skele {

// The attributes are described to the GPU in src/renderer/Renderer.cpp.
struct Vertex {
    glm::vec3 position{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    glm::vec2 texCoords{0.0f};
    glm::ivec4 bones{-1}; // -1 marks an unused slot
    glm::vec4 weights{0.0f};
    glm::vec3 tangent{1.0f, 0.0f, 0.0f};
    glm::vec3 bitangent{0.0f, 0.0f, 1.0f};
};

// Indices into Geometry::images; -1 means the material has no such texture.
struct Material {
    int diffuse = -1;
    int normal = -1;
    int specular = -1;
};

struct MeshData {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices; // three per triangle
    Material material;
};

// Meshes and their textures in main memory, ready to be uploaded.
struct Geometry {
    std::vector<MeshData> meshes;
    std::vector<CompressedImage> images;
};

} // namespace skele
