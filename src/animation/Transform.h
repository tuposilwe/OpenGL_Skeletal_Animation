#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

namespace skele {

// Position, rotation and scale kept apart, so that poses can be blended.
struct Transform {
    glm::vec3 position{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 scale{1.0f};

    glm::mat4 matrix() const {
        // Same as translate * rotate * scale, without the two matrix products.
        glm::mat4 result = glm::mat4_cast(rotation);
        result[0] *= scale.x;
        result[1] *= scale.y;
        result[2] *= scale.z;
        result[3] = glm::vec4(position, 1.0f);
        return result;
    }
};

// Goes from `a` to `b` as `t` goes from 0 to 1.
inline Transform blend(const Transform& a, const Transform& b, float t) {
    return {glm::mix(a.position, b.position, t), glm::normalize(glm::slerp(a.rotation, b.rotation, t)),
            glm::mix(a.scale, b.scale, t)};
}

} // namespace skele
