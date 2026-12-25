#include "app/Application.h"

#include "assets/ModelLoader.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <iostream>

namespace skele {

namespace {

constexpr int kWindowWidth = 800;
constexpr int kWindowHeight = 600;
constexpr const char* kWindowTitle = "OpenGL Skeletal Animation";

constexpr float kFieldOfViewDegrees = 45.0f;
constexpr float kNearPlane = 0.1f;
constexpr float kFarPlane = 100.0f;

// Used as the idle clip when the model has it; otherwise clip 0 is the default.
constexpr int kDefaultClip = 5;

// Dragging the window stalls the loop; limit the jump that follows.
constexpr float kMaxDeltaTime = 0.1f;

} // namespace

Application::Application(const std::filesystem::path& assetRoot, const std::filesystem::path& modelPath)
    : m_window(kWindowWidth, kWindowHeight, kWindowTitle),
      m_shader(assetRoot / "shaders/skinned.vert", assetRoot / "shaders/skinned.frag"),
      m_model(loadModel(modelPath)),
      m_animator(m_model.skeleton, m_model.clips) {
    m_animator.setDefault(kDefaultClip);

    glEnable(GL_DEPTH_TEST);
    glClearColor(0.2f, 0.3f, 0.3f, 1.0f);

    installCallbacks();
}

void Application::run() {
    printControls();

    double previousTime = glfwGetTime();
    while (!m_window.shouldClose()) {
        const double now = glfwGetTime();
        const float deltaTime = std::min(static_cast<float>(now - previousTime), kMaxDeltaTime);
        previousTime = now;

        glfwPollEvents();
        if (m_window.isMinimized()) {
            glfwWaitEvents(); // nothing to show, so sleep until something happens
            continue;
        }
        handleHeldKeys(deltaTime);
        m_animator.update(deltaTime);
        reportAnimationChange();

        render();
        m_window.swapBuffers();
    }
}

void Application::installCallbacks() {
    glfwSetWindowUserPointer(m_window.handle(), this);

    glfwSetKeyCallback(m_window.handle(), [](GLFWwindow* window, int key, int, int action, int) {
        if (action == GLFW_PRESS) {
            static_cast<Application*>(glfwGetWindowUserPointer(window))->onKeyPressed(key);
        }
    });
}

void Application::onKeyPressed(int key) {
    if (key >= GLFW_KEY_1 && key <= GLFW_KEY_9) {
        m_animator.playOnce(key - GLFW_KEY_1);
        return;
    }

    switch (key) {
    case GLFW_KEY_0: m_animator.setDefault(m_animator.currentClip()); break;
    case GLFW_KEY_N: m_animator.playNext(); break;
    case GLFW_KEY_P: m_animator.playPrevious(); break;
    case GLFW_KEY_R: m_animator.returnToDefault(); break;
    case GLFW_KEY_ESCAPE: m_window.requestClose(); break;
    default: break;
    }
}

void Application::handleHeldKeys(float deltaTime) {
    // +1, -1, or 0 when neither or both keys are held.
    const auto axis = [this](int positiveKey, int negativeKey) {
        return static_cast<float>(m_window.isKeyDown(positiveKey)) -
               static_cast<float>(m_window.isKeyDown(negativeKey));
    };

    m_character.turn(axis(GLFW_KEY_A, GLFW_KEY_D), deltaTime);
    m_character.walk(axis(GLFW_KEY_W, GLFW_KEY_S), deltaTime);
    m_camera.move(axis(GLFW_KEY_UP, GLFW_KEY_DOWN), axis(GLFW_KEY_RIGHT, GLFW_KEY_LEFT), deltaTime);
}

void Application::render() {
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    // Center the model on the character's position at a predictable size.
    glm::mat4 modelMatrix = m_character.transform();
    modelMatrix = glm::scale(modelMatrix, glm::vec3(m_model.normalizedScale()));
    modelMatrix = glm::translate(modelMatrix, -m_model.bounds.center());

    m_shader.use();
    m_shader.set("uProjection", glm::perspective(glm::radians(kFieldOfViewDegrees),
                                                 m_window.aspectRatio(), kNearPlane, kFarPlane));
    m_shader.set("uView", m_camera.viewMatrix());
    m_shader.set("uModel", modelMatrix);
    m_shader.set("uViewPos", m_camera.position());
    m_shader.set("uBones", m_animator.boneMatrices());

    for (const Mesh& mesh : m_model.meshes) {
        mesh.draw(m_shader);
    }
}

void Application::printControls() const {
    std::cout << "\nAnimations:\n";
    for (std::size_t i = 0; i < m_model.clips.size(); ++i) {
        std::cout << "  " << i + 1 << ": " << m_model.clips[i].name << '\n';
    }
    std::cout << "\nControls:\n"
                 "  W/S, A/D    Move and turn the character\n"
                 "  Arrow keys  Move the camera\n"
                 "  1-9         Play an animation once\n"
                 "  N / P       Play the next / previous animation once\n"
                 "  0           Make the current animation the default\n"
                 "  R           Return to the default animation\n"
                 "  Esc         Quit\n"
              << std::endl;
}

void Application::reportAnimationChange() {
    const int clip = m_animator.currentClip();
    const bool playingOnce = m_animator.isPlayingOnce();
    if (m_model.clips.empty() || (clip == m_reportedClip && playingOnce == m_reportedPlayingOnce)) return;

    m_reportedClip = clip;
    m_reportedPlayingOnce = playingOnce;
    std::cout << "Current animation: " << m_model.clips[clip].name
              << (playingOnce ? " (once)" : " (default)") << std::endl;
}

} // namespace skele
