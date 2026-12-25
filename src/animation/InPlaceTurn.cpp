#include "animation/InPlaceTurn.h"

#include <cmath>
#include <vector>

namespace skele {

namespace {

constexpr float kMinTurnDegrees = 5.0f;

Transform localTransform(const AnimationClip& clip, const Skeleton& skeleton, int node, float time) {
    const int channel = clip.channelOfNode[node];
    return channel >= 0 ? clip.channels[channel].sample(time) : skeleton.nodes[node].localTransform;
}

glm::quat globalRotation(const AnimationClip& clip, const Skeleton& skeleton, int node, float time) {
    glm::quat rotation(1.0f, 0.0f, 0.0f, 0.0f);
    for (; node >= 0; node = skeleton.nodes[node].parent) {
        rotation = localTransform(clip, skeleton, node, time).rotation * rotation;
    }
    return rotation;
}

// Rotation around the vertical axis between two orientations, in radians.
float yawBetween(const glm::quat& from, const glm::quat& to) {
    const glm::quat change = to * glm::inverse(from);
    return std::remainder(2.0f * std::atan2(change.y, change.w), glm::radians(360.0f));
}

} // namespace

void makeTurnInPlace(AnimationClip& clip, const Skeleton& skeleton, float degreesPerSecond) {
    // The topmost bone carries the whole body.
    int root = 0;
    const int nodeCount = static_cast<int>(skeleton.nodes.size());
    while (root < nodeCount && skeleton.nodes[root].bone < 0) ++root;
    if (root == nodeCount || clip.channelOfNode[root] < 0 || clip.durationTicks <= 0.0f) return;

    auto& keys = clip.channels[clip.channelOfNode[root]].rotations;
    if (keys.size() < 2) return;

    // Added up in small steps, because a single comparison cannot tell 200 from -160 degrees.
    float totalYaw = 0.0f;
    glm::quat previous = globalRotation(clip, skeleton, root, keys.front().time);
    for (const auto& key : keys) {
        const glm::quat current = globalRotation(clip, skeleton, root, key.time);
        totalYaw += yawBetween(previous, current);
        previous = current;
    }
    const float totalDegrees = std::abs(glm::degrees(totalYaw));
    if (totalDegrees < kMinTurnDegrees) return;

    // Undo an even share per key. What remains is the sway of the hips, and the
    // clip ends facing the way it started, so it can loop.
    const glm::vec3 up(0.0f, 1.0f, 0.0f);
    const float duration = keys.back().time - keys.front().time;
    const float firstTime = keys.front().time;
    const int parent = skeleton.nodes[root].parent;
    for (auto& key : keys) {
        const glm::quat undo = glm::angleAxis(-totalYaw * (key.time - firstTime) / duration, up);
        const glm::quat parentRotation = globalRotation(clip, skeleton, parent, key.time);
        key.value = glm::normalize(glm::inverse(parentRotation) * undo * parentRotation * key.value);
    }

    clip.ticksPerSecond *= degreesPerSecond / (totalDegrees / clip.durationSeconds());
}

} // namespace skele
