#pragma once

#include <glm/glm.hpp>

namespace skele {

// Position and heading of the player-controlled character.
class Character {
public:
    // Inputs are in [-1, 1].
    void walk(float forward, float deltaTime);
    void turn(float left, float deltaTime);

    glm::mat4 transform() const;

private:
    glm::vec3 m_position{0.0f};
    float m_headingDegrees = 0.0f; // 0 faces +Z, towards the starting camera
};

} // namespace skele
