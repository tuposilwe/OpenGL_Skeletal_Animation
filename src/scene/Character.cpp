#include "scene/Character.h"

#include <glm/gtc/matrix_transform.hpp>

#include <cmath>

namespace skele {

namespace {

constexpr float kWalkSpeed = 3.0f;     // units per second
constexpr float kTurnResponse = 12.0f; // higher reaches the full turn speed sooner

} // namespace

void Character::update(float forward, float left, float deltaTime) {
    // Ease in and out of turning; exp() makes it independent of the frame rate.
    m_turnSpeed += (left * kTurnSpeed - m_turnSpeed) * (1.0f - std::exp(-kTurnResponse * deltaTime));
    m_headingDegrees = std::fmod(m_headingDegrees + m_turnSpeed * deltaTime, 360.0f);

    const float heading = glm::radians(m_headingDegrees);
    m_position += glm::vec3(std::sin(heading), 0.0f, std::cos(heading)) * forward * kWalkSpeed * deltaTime;
}

glm::mat4 Character::transform() const {
    const glm::mat4 translation = glm::translate(glm::mat4(1.0f), m_position);
    return glm::rotate(translation, glm::radians(m_headingDegrees), glm::vec3(0.0f, 1.0f, 0.0f));
}

} // namespace skele
