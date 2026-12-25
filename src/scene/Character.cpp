#include "scene/Character.h"

#include <glm/gtc/matrix_transform.hpp>

#include <cmath>

namespace skele {

namespace {

constexpr float kWalkSpeed = 3.0f;  // units per second
constexpr float kTurnSpeed = 60.0f; // degrees per second

} // namespace

void Character::walk(float forward, float deltaTime) {
    const float heading = glm::radians(m_headingDegrees);
    m_position += glm::vec3(std::sin(heading), 0.0f, std::cos(heading)) * forward * kWalkSpeed * deltaTime;
}

void Character::turn(float left, float deltaTime) {
    m_headingDegrees = std::fmod(m_headingDegrees + left * kTurnSpeed * deltaTime, 360.0f);
}

glm::mat4 Character::transform() const {
    const glm::mat4 translation = glm::translate(glm::mat4(1.0f), m_position);
    return glm::rotate(translation, glm::radians(m_headingDegrees), glm::vec3(0.0f, 1.0f, 0.0f));
}

} // namespace skele
