#include "app/Window.h"

#include <stdexcept>

namespace skele {

Window::Window(int width, int height, const std::string& title)
    : m_aspectRatio(static_cast<float>(width) / static_cast<float>(height)) {
    if (!glfwInit()) throw std::runtime_error("Failed to initialize GLFW");

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    m_handle = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);
    if (!m_handle) {
        glfwTerminate();
        throw std::runtime_error("Failed to create a window with an OpenGL 3.3 context");
    }

    glfwMakeContextCurrent(m_handle);
    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) {
        glfwDestroyWindow(m_handle);
        glfwTerminate();
        throw std::runtime_error("Failed to load the OpenGL functions");
    }

    glfwSwapInterval(1);
    glfwSetFramebufferSizeCallback(m_handle, [](GLFWwindow*, int w, int h) { glViewport(0, 0, w, h); });
}

Window::~Window() {
    glfwDestroyWindow(m_handle);
    glfwTerminate();
}

float Window::aspectRatio() {
    int width = 0;
    int height = 0;
    glfwGetFramebufferSize(m_handle, &width, &height);
    // The size is 0 while minimized; keep the last usable value.
    if (width > 0 && height > 0) {
        m_aspectRatio = static_cast<float>(width) / static_cast<float>(height);
    }
    return m_aspectRatio;
}

} // namespace skele
