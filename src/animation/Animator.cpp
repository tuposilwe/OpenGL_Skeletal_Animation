#include "animation/Animator.h"

#include <algorithm>
#include <cmath>

namespace skele {

namespace {

constexpr float kBlendSeconds = 0.2f;

} // namespace

Animator::Animator(const Skeleton& skeleton, const std::vector<AnimationClip>& clips)
    : m_skeleton(skeleton),
      m_clips(clips),
      m_pose(skeleton.nodes.size()),
      m_globalTransforms(skeleton.nodes.size(), glm::mat4(1.0f)),
      m_boneMatrices(skeleton.boneOffsets.size(), glm::mat4(1.0f)) {
    updatePose();
}

void Animator::update(float deltaSeconds) {
    if (!m_clips.empty()) advance(deltaSeconds);
    m_blendSeconds = std::max(m_blendSeconds - deltaSeconds, 0.0f);
    updatePose();
    m_hasUpdated = true;
}

void Animator::playOnce(int clip) {
    if (!isValid(clip) || clip == m_currentClip) return;
    m_lastPlayedOnce = clip;
    start(clip, true);
}

void Animator::playNeighbor(int step) {
    if (clipCount() < 2) return;
    int clip = m_lastPlayedOnce;
    do {
        clip = (clip + step + clipCount()) % clipCount();
    } while (clip == m_currentClip); // already visible, so go one further
    playOnce(clip);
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
    m_playingOnce = once;
    if (clip == m_currentClip) return; // keeps playing without a jump

    m_currentClip = clip;
    m_timeTicks = 0.0f;
    if (m_hasUpdated) { // before that, no pose has been shown yet
        m_blendStart = m_pose;
        m_blendSeconds = kBlendSeconds;
    }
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

    // Smoothstep: starts and ends gently.
    const float progress = 1.0f - m_blendSeconds / kBlendSeconds;
    const float weight = progress * progress * (3.0f - 2.0f * progress);

    // Parents come first, so one pass is enough.
    for (std::size_t i = 0; i < m_skeleton.nodes.size(); ++i) {
        const SkeletonNode& node = m_skeleton.nodes[i];
        const int channel = clip ? clip->channelOfNode[i] : -1;
        m_pose[i] = channel >= 0 ? clip->channels[channel].sample(m_timeTicks) : node.localTransform;
        if (m_blendSeconds > 0.0f) m_pose[i] = blend(m_blendStart[i], m_pose[i], weight);

        const glm::mat4 local = m_pose[i].matrix();
        m_globalTransforms[i] = node.parent >= 0 ? m_globalTransforms[node.parent] * local : local;
        if (node.bone >= 0) {
            m_boneMatrices[node.bone] = m_globalTransforms[i] * m_skeleton.boneOffsets[node.bone];
        }
    }
}

} // namespace skele
