#include "scene/Camera.h"

#include <glm/gtc/matrix_transform.hpp>

namespace skele {

namespace {

constexpr float kMoveSpeed = 5.0f; // units per second
constexpr glm::vec3 kForward(0.0f, 0.0f, -1.0f);
constexpr glm::vec3 kRight(1.0f, 0.0f, 0.0f);
constexpr glm::vec3 kUp(0.0f, 1.0f, 0.0f);

} // namespace

void Camera::move(float forward, float right, float deltaTime) {
    m_position += (kForward * forward + kRight * right) * kMoveSpeed * deltaTime;
}

glm::mat4 Camera::viewMatrix() const {
    return glm::lookAt(m_position, m_position + kForward, kUp);
}

} // namespace skele
