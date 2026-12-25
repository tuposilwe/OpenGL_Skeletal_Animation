#include "animation/Animator.h"

#include <cmath>

namespace skele {

Animator::Animator(const Skeleton& skeleton, const std::vector<AnimationClip>& clips)
    : m_skeleton(skeleton),
      m_clips(clips),
      m_globalTransforms(skeleton.nodes.size(), glm::mat4(1.0f)),
      m_boneMatrices(skeleton.boneOffsets.size(), glm::mat4(1.0f)) {
    updatePose();
}

void Animator::update(float deltaSeconds) {
    if (!m_clips.empty()) advance(deltaSeconds);
    updatePose();
}

void Animator::playOnce(int clip) {
    if (isValid(clip) && clip != m_currentClip) start(clip, true);
}

void Animator::playNext() {
    if (!m_clips.empty()) playOnce((m_currentClip + 1) % clipCount());
}

void Animator::playPrevious() {
    if (!m_clips.empty()) playOnce((m_currentClip + clipCount() - 1) % clipCount());
}

void Animator::setDefault(int clip) {
    if (!isValid(clip)) return;
    m_defaultClip = clip;
    start(clip, false);
}

void Animator::returnToDefault() {
    if (m_currentClip != m_defaultClip) start(m_defaultClip, false);
}

void Animator::start(int clip, bool once) {
    m_currentClip = clip;
    m_playingOnce = once;
    m_timeTicks = 0.0f;
}

void Animator::advance(float deltaSeconds) {
    const AnimationClip& clip = m_clips[m_currentClip];
    m_timeTicks += clip.ticksPerSecond * deltaSeconds;
    if (m_timeTicks < clip.durationTicks) return;

    if (m_playingOnce) {
        start(m_defaultClip, false);
    }
    else {
        m_timeTicks = clip.durationTicks > 0.0f ? std::fmod(m_timeTicks, clip.durationTicks) : 0.0f;
    }
}

void Animator::updatePose() {
    const AnimationClip* clip = m_clips.empty() ? nullptr : &m_clips[m_currentClip];

    // Parents come first, so one pass is enough.
    for (std::size_t i = 0; i < m_skeleton.nodes.size(); ++i) {
        const SkeletonNode& node = m_skeleton.nodes[i];
        const int channel = clip ? clip->channelOfNode[i] : -1;
        const glm::mat4 local = channel >= 0 ? clip->channels[channel].sample(m_timeTicks) : node.localTransform;

        m_globalTransforms[i] = node.parent >= 0 ? m_globalTransforms[node.parent] * local : local;
        if (node.bone >= 0) {
            m_boneMatrices[node.bone] = m_globalTransforms[i] * m_skeleton.boneOffsets[node.bone];
        }
    }
}

} // namespace skele
