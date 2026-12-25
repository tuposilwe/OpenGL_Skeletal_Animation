#pragma once

#include <glm/glm.hpp>

namespace skele {

// Camera with a fixed viewing direction that can be moved around.
class Camera {
public:
    // Inputs are in [-1, 1].
    void move(float forward, float right, float deltaTime);

    glm::mat4 viewMatrix() const;
    const glm::vec3& position() const { return m_position; }

private:
    glm::vec3 m_position{0.0f, 1.0f, 5.0f};
};

} // namespace skele
