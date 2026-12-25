#pragma once

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <string>

namespace skele {

// Owns the GLFW library, the window and its OpenGL context.
class Window {
public:
    Window(int width, int height, const std::string& title);
    ~Window();

    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    GLFWwindow* handle() const { return m_handle; }

    bool shouldClose() const { return glfwWindowShouldClose(m_handle) != 0; }
    bool isMinimized() const { return glfwGetWindowAttrib(m_handle, GLFW_ICONIFIED) != 0; }
    void requestClose() { glfwSetWindowShouldClose(m_handle, GLFW_TRUE); }
    bool isKeyDown(int key) const { return glfwGetKey(m_handle, key) == GLFW_PRESS; }

    // Width / height of the drawable area; stays valid while minimized.
    float aspectRatio();

    void swapBuffers() { glfwSwapBuffers(m_handle); }

private:
    GLFWwindow* m_handle = nullptr;
    float m_aspectRatio;
};

} // namespace skele
