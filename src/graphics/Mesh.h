#pragma once

#include "graphics/Texture.h"

#include <glad/glad.h>
#include <glm/glm.hpp>

#include <memory>
#include <vector>

namespace skele {

class Shader;

// Layout must match the attributes in shaders/skinned.vert.
struct Vertex {
    glm::vec3 position{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    glm::vec2 texCoords{0.0f};
    glm::ivec4 bones{-1}; // -1 marks an unused slot
    glm::vec4 weights{0.0f};
    glm::vec3 tangent{1.0f, 0.0f, 0.0f};
    glm::vec3 bitangent{0.0f, 0.0f, 1.0f};
};

// Any texture may be null; the shader then uses a constant instead.
struct Material {
    std::shared_ptr<Texture> diffuse;
    std::shared_ptr<Texture> normal;
    std::shared_ptr<Texture> specular;
};

// Triangles on the GPU together with their material.
class Mesh {
public:
    Mesh(const std::vector<Vertex>& vertices, const std::vector<GLuint>& indices, Material material);
    ~Mesh();

    Mesh(Mesh&& other) noexcept;
    Mesh& operator=(Mesh&&) = delete;
    Mesh(const Mesh&) = delete;
    Mesh& operator=(const Mesh&) = delete;

    // The shader must be in use.
    void draw(const Shader& shader) const;

private:
    GLuint m_vertexArray = 0;
    GLuint m_vertexBuffer = 0;
    GLuint m_indexBuffer = 0;
    GLsizei m_indexCount = 0;
    Material m_material;
};

} // namespace skele
