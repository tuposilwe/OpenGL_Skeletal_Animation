#include "graphics/Mesh.h"

#include "graphics/Shader.h"

#include <cstddef>
#include <utility>

namespace skele {

namespace {

const void* bufferOffset(std::size_t bytes) {
    return reinterpret_cast<const void*>(bytes);
}

void floatAttribute(GLuint index, GLint components, std::size_t offset) {
    glEnableVertexAttribArray(index);
    glVertexAttribPointer(index, components, GL_FLOAT, GL_FALSE, sizeof(Vertex), bufferOffset(offset));
}

void intAttribute(GLuint index, GLint components, std::size_t offset) {
    glEnableVertexAttribArray(index);
    glVertexAttribIPointer(index, components, GL_INT, sizeof(Vertex), bufferOffset(offset));
}

void bindTexture(const Shader& shader, const std::shared_ptr<Texture>& texture, GLuint unit,
                 const char* sampler, const char* enabledFlag) {
    shader.set(sampler, static_cast<int>(unit));
    shader.set(enabledFlag, texture ? 1 : 0);
    if (texture) texture->bind(unit);
}

} // namespace

Mesh::Mesh(const std::vector<Vertex>& vertices, const std::vector<GLuint>& indices, Material material)
    : m_indexCount(static_cast<GLsizei>(indices.size())), m_material(std::move(material)) {
    glGenVertexArrays(1, &m_vertexArray);
    glGenBuffers(1, &m_vertexBuffer);
    glGenBuffers(1, &m_indexBuffer);

    glBindVertexArray(m_vertexArray);

    glBindBuffer(GL_ARRAY_BUFFER, m_vertexBuffer);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vertices.size() * sizeof(Vertex)), vertices.data(),
                 GL_STATIC_DRAW);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m_indexBuffer);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(indices.size() * sizeof(GLuint)), indices.data(),
                 GL_STATIC_DRAW);

    floatAttribute(0, 3, offsetof(Vertex, position));
    floatAttribute(1, 3, offsetof(Vertex, normal));
    floatAttribute(2, 2, offsetof(Vertex, texCoords));
    intAttribute(3, 4, offsetof(Vertex, bones));
    floatAttribute(4, 4, offsetof(Vertex, weights));
    floatAttribute(5, 3, offsetof(Vertex, tangent));
    floatAttribute(6, 3, offsetof(Vertex, bitangent));

    glBindVertexArray(0);
}

Mesh::~Mesh() {
    // OpenGL ignores the zero names left behind by a move.
    glDeleteVertexArrays(1, &m_vertexArray);
    glDeleteBuffers(1, &m_vertexBuffer);
    glDeleteBuffers(1, &m_indexBuffer);
}

Mesh::Mesh(Mesh&& other) noexcept
    : m_vertexArray(std::exchange(other.m_vertexArray, 0)),
      m_vertexBuffer(std::exchange(other.m_vertexBuffer, 0)),
      m_indexBuffer(std::exchange(other.m_indexBuffer, 0)),
      m_indexCount(std::exchange(other.m_indexCount, 0)),
      m_material(std::move(other.m_material)) {}

void Mesh::draw(const Shader& shader) const {
    bindTexture(shader, m_material.diffuse, 0, "uDiffuseMap", "uHasDiffuseMap");
    bindTexture(shader, m_material.normal, 1, "uNormalMap", "uHasNormalMap");
    bindTexture(shader, m_material.specular, 2, "uSpecularMap", "uHasSpecularMap");

    glBindVertexArray(m_vertexArray);
    glDrawElements(GL_TRIANGLES, m_indexCount, GL_UNSIGNED_INT, nullptr);
    glBindVertexArray(0);
}

} // namespace skele
