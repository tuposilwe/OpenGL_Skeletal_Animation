#include "app/Application.h"

#include "animation/InPlaceTurn.h"
#include "assets/AssetPaths.h"
#include "assets/ModelLoader.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>

namespace skele {

namespace {

constexpr int kWindowWidth = 800;
constexpr int kWindowHeight = 600;
constexpr const char* kWindowTitle = "Vulkan Skeletal Animation";

constexpr float kFieldOfViewDegrees = 45.0f;
constexpr float kNearPlane = 0.1f;
constexpr float kFarPlane = 100.0f;

constexpr double kFpsUpdateSeconds = 0.5;

// Dragging the window stalls the loop; limit the jump that follows.
constexpr float kMaxDeltaTime = 0.1f;

// Loads a model whose turn animations leave the turning to Character.
Model loadCharacterModel(const std::filesystem::path& path) {
    Model model = loadModel(path);
    const MovementClips movement = MovementClips::find(model.clips);
    for (const int clip : {movement.turnLeft, movement.turnRight}) {
        if (clip >= 0) makeTurnInPlace(model.clips[clip], model.skeleton, Character::kTurnSpeed);
    }
    return model;
}

} // namespace

Application::Application(const std::filesystem::path& modelPath)
    : m_window(kWindowWidth, kWindowHeight, kWindowTitle),
      m_renderer(m_window, shaderDirectory(), fontPath()),
      m_model(loadCharacterModel(modelPath)),
      m_animator(m_model.skeleton, m_model.clips),
      m_movementAnimation(MovementClips::find(m_model.clips), m_animator) {
    m_renderer.upload(m_model.geometry);
    m_model.geometry = {}; // the GPU has its own copy now

    installCallbacks();
}

void Application::run() {
    printControls();

    double previousTime = glfwGetTime();
    m_countStart = previousTime;
    while (!m_window.shouldClose()) {
        const double now = glfwGetTime();
        const float deltaTime = std::min(static_cast<float>(now - previousTime), kMaxDeltaTime);
        previousTime = now;

        glfwPollEvents();
        if (m_window.isMinimized()) {
            glfwWaitEvents(); // nothing to show, so sleep until something happens
            m_countedFrames = 0;
            m_countStart = glfwGetTime();
            continue;
        }
        handleHeldKeys(deltaTime);
        m_animator.update(deltaTime);
        reportAnimationChange();

        render();
        countFrame(glfwGetTime());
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
    if (key >= GLFW_KEY_KP_1 && key <= GLFW_KEY_KP_9) {
        m_animator.playOnce(key - GLFW_KEY_KP_1);
        return;
    }

    switch (key) {
    case GLFW_KEY_0:
    case GLFW_KEY_KP_0: m_animator.setDefault(m_animator.currentClip()); break;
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

    const float forward = axis(GLFW_KEY_W, GLFW_KEY_S);
    const float left = axis(GLFW_KEY_A, GLFW_KEY_D);
    m_character.update(forward, left, deltaTime);
    m_movementAnimation.update(forward, left);
    m_camera.move(axis(GLFW_KEY_UP, GLFW_KEY_DOWN), axis(GLFW_KEY_RIGHT, GLFW_KEY_LEFT), deltaTime);
}

void Application::render() {
    // Center the model on the character's position at a predictable size.
    glm::mat4 modelMatrix = m_character.transform();
    modelMatrix = glm::scale(modelMatrix, glm::vec3(m_model.normalizedScale()));
    modelMatrix = glm::translate(modelMatrix, -m_model.bounds.center());

    m_renderer.draw({
        m_camera.viewMatrix(),
        glm::perspective(glm::radians(kFieldOfViewDegrees), m_window.aspectRatio(), kNearPlane, kFarPlane),
        m_camera.position(),
        modelMatrix,
        m_animator.boneMatrices(),
        m_fpsText,
    });
}

// Updates the average frame rate that is shown on screen.
void Application::countFrame(double now) {
    ++m_countedFrames;
    const double elapsed = now - m_countStart;
    if (elapsed < kFpsUpdateSeconds) return;

    m_fpsText = std::to_string(std::lround(m_countedFrames / elapsed)) + " FPS";
    m_countedFrames = 0;
    m_countStart = now;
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
