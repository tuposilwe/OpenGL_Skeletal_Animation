#pragma once

#include <vulkan/vulkan.h>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <string>

namespace skele {

// Owns the GLFW library and the window. Rendering is done by Renderer.
class Window {
public:
    Window(int width, int height, const std::string& title);
    ~Window();

    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    GLFWwindow* handle() const { return m_handle; }

    bool shouldClose() const { return glfwWindowShouldClose(m_handle) != 0; }
    void requestClose() { glfwSetWindowShouldClose(m_handle, GLFW_TRUE); }
    bool isKeyDown(int key) const { return glfwGetKey(m_handle, key) == GLFW_PRESS; }

    // True while the drawable area is empty, which is the case when minimized.
    bool isMinimized() const;

    // Width / height of the drawable area; stays valid while minimized.
    float aspectRatio();

    // True once after the drawable area changed size.
    bool consumeResized();

    // The connection between Vulkan and this window.
    VkSurfaceKHR createSurface(VkInstance instance) const;

private:
    GLFWwindow* m_handle = nullptr;
    int m_width = 0;
    int m_height = 0;
    float m_aspectRatio;
};

} // namespace skele
