#pragma once

#include "animation/AnimationClip.h"
#include "animation/Skeleton.h"
#include "graphics/Mesh.h"

#include <glm/glm.hpp>

#include <limits>
#include <vector>

namespace skele {

struct Bounds {
    glm::vec3 min{std::numeric_limits<float>::max()};
    glm::vec3 max{std::numeric_limits<float>::lowest()};

    void include(const glm::vec3& point) {
        min = glm::min(min, point);
        max = glm::max(max, point);
    }
    glm::vec3 center() const { return (min + max) * 0.5f; }
    glm::vec3 size() const { return max - min; }
};

// Everything loaded from one model file.
struct Model {
    std::vector<Mesh> meshes;
    Skeleton skeleton;
    std::vector<AnimationClip> clips;
    Bounds bounds; // of the unposed vertices

    // Scale that makes the largest dimension 2 units.
    float normalizedScale() const {
        const glm::vec3 size = bounds.size();
        const float largest = glm::max(size.x, glm::max(size.y, size.z));
        return largest > 0.0f ? 2.0f / largest : 1.0f;
    }
};

} // namespace skele
