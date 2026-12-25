#pragma once

#include "animation/Transform.h"

#include <glm/glm.hpp>

#include <string>
#include <vector>

namespace skele {

// Must match MAX_BONES in shaders/skinned.vert.
inline constexpr int kMaxBones = 100;

struct SkeletonNode {
    std::string name;
    int parent = -1;                // index into Skeleton::nodes, -1 for the root
    int bone = -1;                  // index into Skeleton::boneOffsets, -1 if no vertex uses it
    Transform localTransform; // used when a clip does not animate the node
};

struct Skeleton {
    std::vector<SkeletonNode> nodes;    // every parent comes before its children
    std::vector<glm::mat4> boneOffsets; // mesh space -> bone space
};

} // namespace skele
