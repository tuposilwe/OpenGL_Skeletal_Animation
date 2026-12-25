#pragma once

#include "animation/AnimationClip.h"
#include "animation/Skeleton.h"

#include <glm/glm.hpp>

#include <vector>

namespace skele {

// Loops a default clip, can play others once on top of it, and computes the
// bone matrices for the current pose. Changing clips blends smoothly. The skeleton and clips must outlive it.
class Animator {
public:
    Animator(const Skeleton& skeleton, const std::vector<AnimationClip>& clips);

    void update(float deltaSeconds);

    // Plays a clip for one cycle, then returns to the default. Ignored if the
    // index is out of range or the clip is already playing.
    void playOnce(int clip);
    // Step through all clips, continuing from the last one played once.
    void playNext() { playNeighbor(1); }
    void playPrevious() { playNeighbor(-1); }

    // Loops a clip as the new default. Ignored if out of range.
    void setDefault(int clip);
    void returnToDefault();

    int currentClip() const { return m_currentClip; }
    int defaultClip() const { return m_defaultClip; }
    bool isPlayingOnce() const { return m_playingOnce; }

    const std::vector<glm::mat4>& boneMatrices() const { return m_boneMatrices; }

private:
    bool isValid(int clip) const { return clip >= 0 && clip < clipCount(); }
    int clipCount() const { return static_cast<int>(m_clips.size()); }
    void start(int clip, bool once);
    void playNeighbor(int step);
    void advance(float deltaSeconds);
    void updatePose();

    const Skeleton& m_skeleton;
    const std::vector<AnimationClip>& m_clips;

    int m_currentClip = 0;
    int m_defaultClip = 0;
    bool m_playingOnce = false;
    int m_lastPlayedOnce = 0;
    float m_timeTicks = 0.0f;

    // While blending, the pose moves from m_blendStart to the current clip.
    bool m_hasUpdated = false;
    float m_blendSeconds = 0.0f; // left to go
    std::vector<Transform> m_blendStart;
    std::vector<Transform> m_pose; // local, per skeleton node

    std::vector<glm::mat4> m_globalTransforms; // per skeleton node, reused every frame
    std::vector<glm::mat4> m_boneMatrices;
};

} // namespace skele
