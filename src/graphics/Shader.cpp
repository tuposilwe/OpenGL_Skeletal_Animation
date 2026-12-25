#include "graphics/Shader.h"

#include <glm/gtc/type_ptr.hpp>

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace skele {

namespace {

std::string readFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open shader " + path.string());
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

GLuint compile(GLenum stage, const std::filesystem::path& path) {
    const std::string source = readFile(path);
    const char* text = source.c_str();

    const GLuint shader = glCreateShader(stage);
    glShaderSource(shader, 1, &text, nullptr);
    glCompileShader(shader);

    GLint succeeded = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &succeeded);
    if (!succeeded) {
        char log[1024] = {};
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        glDeleteShader(shader);
        throw std::runtime_error("Cannot compile " + path.string() + ":\n" + log);
    }
    return shader;
}

} // namespace

Shader::Shader(const std::filesystem::path& vertexPath, const std::filesystem::path& fragmentPath) {
    const GLuint vertex = compile(GL_VERTEX_SHADER, vertexPath);
    GLuint fragment = 0;
    try {
        fragment = compile(GL_FRAGMENT_SHADER, fragmentPath);
    }
    catch (...) {
        glDeleteShader(vertex);
        throw;
    }

    m_program = glCreateProgram();
    glAttachShader(m_program, vertex);
    glAttachShader(m_program, fragment);
    glLinkProgram(m_program);
    glDeleteShader(vertex);
    glDeleteShader(fragment);

    GLint succeeded = GL_FALSE;
    glGetProgramiv(m_program, GL_LINK_STATUS, &succeeded);
    if (!succeeded) {
        char log[1024] = {};
        glGetProgramInfoLog(m_program, sizeof(log), nullptr, log);
        glDeleteProgram(m_program);
        throw std::runtime_error(std::string("Cannot link shader program:\n") + log);
    }
}

Shader::~Shader() {
    glDeleteProgram(m_program);
}

void Shader::set(const std::string& name, int value) const {
    glUniform1i(location(name), value);
}

void Shader::set(const std::string& name, const glm::vec3& value) const {
    glUniform3fv(location(name), 1, glm::value_ptr(value));
}

void Shader::set(const std::string& name, const glm::mat4& value) const {
    glUniformMatrix4fv(location(name), 1, GL_FALSE, glm::value_ptr(value));
}

void Shader::set(const std::string& name, const std::vector<glm::mat4>& values) const {
    if (values.empty()) return;
    glUniformMatrix4fv(location(name), static_cast<GLsizei>(values.size()), GL_FALSE, glm::value_ptr(values.front()));
}

GLint Shader::location(const std::string& name) const {
    const auto found = m_locations.find(name);
    if (found != m_locations.end()) return found->second;
    return m_locations[name] = glGetUniformLocation(m_program, name.c_str());
}

} // namespace skele
