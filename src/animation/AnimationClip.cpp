#include "animation/AnimationClip.h"

#include <algorithm>

namespace skele {

namespace {

template <typename T, typename Interpolate>
T sampleKeys(const std::vector<Keyframe<T>>& keys, float time, const T& fallback, Interpolate interpolate) {
    if (keys.empty()) return fallback;

    const auto next = std::upper_bound(keys.begin(), keys.end(), time,
                                       [](float t, const Keyframe<T>& key) { return t < key.time; });
    if (next == keys.begin()) return keys.front().value;
    if (next == keys.end()) return keys.back().value;

    const auto previous = next - 1;
    const float factor = (time - previous->time) / (next->time - previous->time);
    return interpolate(previous->value, next->value, factor);
}

} // namespace

Transform AnimationChannel::sample(float time) const {
    const auto lerp = [](const glm::vec3& a, const glm::vec3& b, float t) { return glm::mix(a, b, t); };
    const auto slerp = [](const glm::quat& a, const glm::quat& b, float t) { return glm::slerp(a, b, t); };

    const Transform identity;
    return {sampleKeys(positions, time, identity.position, lerp),
            glm::normalize(sampleKeys(rotations, time, identity.rotation, slerp)),
            sampleKeys(scales, time, identity.scale, lerp)};
}

} // namespace skele
