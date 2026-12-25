#include "app/Window.h"

#include <stdexcept>

namespace skele {

Window::Window(int width, int height, const std::string& title)
    : m_aspectRatio(static_cast<float>(width) / static_cast<float>(height)) {
    if (!glfwInit()) throw std::runtime_error("Failed to initialize GLFW");

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API); // Vulkan does the rendering
    m_handle = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);
    if (!m_handle) {
        glfwTerminate();
        throw std::runtime_error("Failed to create the window");
    }
    glfwGetFramebufferSize(m_handle, &m_width, &m_height);
}

Window::~Window() {
    glfwDestroyWindow(m_handle);
    glfwTerminate();
}

bool Window::isMinimized() const {
    int width = 0;
    int height = 0;
    glfwGetFramebufferSize(m_handle, &width, &height);
    return width == 0 || height == 0;
}

float Window::aspectRatio() {
    int width = 0;
    int height = 0;
    glfwGetFramebufferSize(m_handle, &width, &height);
    // Keep the last usable value while minimized.
    if (width > 0 && height > 0) {
        m_aspectRatio = static_cast<float>(width) / static_cast<float>(height);
    }
    return m_aspectRatio;
}

bool Window::consumeResized() {
    int width = 0;
    int height = 0;
    glfwGetFramebufferSize(m_handle, &width, &height);
    if (width == m_width && height == m_height) return false;
    m_width = width;
    m_height = height;
    return true;
}

VkSurfaceKHR Window::createSurface(VkInstance instance) const {
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (glfwCreateWindowSurface(instance, m_handle, nullptr, &surface) != VK_SUCCESS) {
        throw std::runtime_error("Failed to connect Vulkan to the window");
    }
    return surface;
}

} // namespace skele
