#pragma once

#include <glm/glm.hpp>

namespace skele {

// Position and heading of the player-controlled character.
class Character {
public:
    static constexpr float kTurnSpeed = 110.0f; // degrees per second

    // `forward` and `left` are the movement inputs in [-1, 1].
    void update(float forward, float left, float deltaTime);

    float headingDegrees() const { return m_headingDegrees; }

    glm::mat4 transform() const;

private:
    glm::vec3 m_position{0.0f};
    float m_headingDegrees = 0.0f; // 0 faces +Z, towards the starting camera
    float m_turnSpeed = 0.0f;      // current degrees per second
};

} // namespace skele
