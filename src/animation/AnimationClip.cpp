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

glm::mat4 AnimationChannel::sample(float time) const {
    const auto lerp = [](const glm::vec3& a, const glm::vec3& b, float t) { return glm::mix(a, b, t); };
    const auto slerp = [](const glm::quat& a, const glm::quat& b, float t) { return glm::slerp(a, b, t); };

    const glm::vec3 position = sampleKeys(positions, time, glm::vec3(0.0f), lerp);
    const glm::quat rotation = sampleKeys(rotations, time, glm::quat(1.0f, 0.0f, 0.0f, 0.0f), slerp);
    const glm::vec3 scale = sampleKeys(scales, time, glm::vec3(1.0f), lerp);

    // Same as translate * rotate * scale, without the two matrix products.
    glm::mat4 transform = glm::mat4_cast(glm::normalize(rotation));
    transform[0] *= scale.x;
    transform[1] *= scale.y;
    transform[2] *= scale.z;
    transform[3] = glm::vec4(position, 1.0f);
    return transform;
}

} // namespace skele
