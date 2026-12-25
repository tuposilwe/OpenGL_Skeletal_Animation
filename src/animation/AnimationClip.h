#pragma once

#include "animation/Transform.h"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <string>
#include <vector>

namespace skele {

template <typename T>
struct Keyframe {
    float time; // in ticks
    T value;
};

// Keyframes for one skeleton node, each list sorted by time.
struct AnimationChannel {
    std::vector<Keyframe<glm::vec3>> positions;
    std::vector<Keyframe<glm::quat>> rotations;
    std::vector<Keyframe<glm::vec3>> scales;

    // Local transform at a time in ticks; holds the first / last key outside their range.
    Transform sample(float time) const;
};

struct AnimationClip {
    std::string name;
    float durationTicks = 0.0f;
    float ticksPerSecond = 25.0f;
    std::vector<AnimationChannel> channels;
    std::vector<int> channelOfNode; // per skeleton node: index into channels, or -1

    float durationSeconds() const { return durationTicks / ticksPerSecond; }
};

} // namespace skele
