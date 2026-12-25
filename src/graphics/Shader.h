#pragma once

#include <glad/glad.h>
#include <glm/glm.hpp>

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace skele {

// A linked vertex + fragment shader program.
class Shader {
public:
    // Throws std::runtime_error with the compiler log if a stage fails.
    Shader(const std::filesystem::path& vertexPath, const std::filesystem::path& fragmentPath);
    ~Shader();

    Shader(const Shader&) = delete;
    Shader& operator=(const Shader&) = delete;

    void use() const { glUseProgram(m_program); }

    // The program must be in use.
    void set(const std::string& name, int value) const;
    void set(const std::string& name, const glm::vec3& value) const;
    void set(const std::string& name, const glm::mat4& value) const;
    void set(const std::string& name, const std::vector<glm::mat4>& values) const;

private:
    GLint location(const std::string& name) const;

    GLuint m_program = 0;
    mutable std::unordered_map<std::string, GLint> m_locations;
};

} // namespace skele
