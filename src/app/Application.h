#pragma once

#include "animation/Animator.h"
#include "animation/MovementAnimation.h"
#include "app/Window.h"
#include "assets/Model.h"
#include "renderer/Renderer.h"
#include "scene/Camera.h"
#include "scene/Character.h"

#include <filesystem>
#include <string>

namespace skele {

// Ties window, input, animation and rendering together.
class Application {
public:
    explicit Application(const std::filesystem::path& modelPath);

    // Runs until the window is closed.
    void run();

private:
    void installCallbacks();
    void onKeyPressed(int key);

    void handleHeldKeys(float deltaTime);
    void render();

    void printControls() const;
    void reportAnimationChange();
    void countFrame(double now);

    // The window must come first, because the renderer draws into it.
    Window m_window;
    Renderer m_renderer;
    Model m_model;
    Animator m_animator;
    MovementAnimation m_movementAnimation;
    Camera m_camera;
    Character m_character;

    int m_countedFrames = 0;
    double m_countStart = 0.0;
    std::string m_fpsText;

    int m_reportedClip = -1;
    bool m_reportedPlayingOnce = false;
};

} // namespace skele
