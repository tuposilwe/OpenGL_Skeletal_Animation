#pragma once

#include "animation/Animator.h"
#include "app/Window.h"
#include "assets/Model.h"
#include "graphics/Shader.h"
#include "scene/Camera.h"
#include "scene/Character.h"

#include <filesystem>

namespace skele {

// Ties window, input, animation and rendering together.
class Application {
public:
    Application(const std::filesystem::path& assetRoot, const std::filesystem::path& modelPath);

    // Runs until the window is closed.
    void run();

private:
    void installCallbacks();
    void onKeyPressed(int key);

    void handleHeldKeys(float deltaTime);
    void render();

    void printControls() const;
    void reportAnimationChange();

    // The window must come first: it owns the OpenGL context, so it has to
    // outlive every GL resource declared after it.
    Window m_window;
    Shader m_shader;
    Model m_model;
    Animator m_animator;
    Camera m_camera;
    Character m_character;

    int m_reportedClip = -1;
    bool m_reportedPlayingOnce = false;
};

} // namespace skele
