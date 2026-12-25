#include "animation/MovementAnimation.h"

#include "animation/Animator.h"

#include <algorithm>
#include <cctype>
#include <initializer_list>
#include <string>

namespace skele {

namespace {

// "Armature|Walk" -> "walk"
std::string baseName(const std::string& clipName) {
    std::string name = clipName.substr(clipName.find_last_of('|') + 1);
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return name;
}

// Index of the first clip with one of the names, in order of preference, or -1.
int findClip(const std::vector<AnimationClip>& clips, std::initializer_list<const char*> names) {
    for (const char* name : names) {
        for (std::size_t i = 0; i < clips.size(); ++i) {
            if (baseName(clips[i].name) == name) return static_cast<int>(i);
        }
    }
    return -1;
}

} // namespace

MovementClips MovementClips::find(const std::vector<AnimationClip>& clips) {
    MovementClips found;
    found.idle = findClip(clips, {"idle"});
    found.forward = findClip(clips, {"walk", "run"});
    found.backward = findClip(clips, {"walk backwards", "walk", "run"});
    found.turnLeft = findClip(clips, {"left turn"});
    found.turnRight = findClip(clips, {"right turn"});
    return found;
}

MovementAnimation::MovementAnimation(const MovementClips& clips, Animator& animator)
    : m_clips(clips), m_animator(animator) {
    // Without an idle clip, stay on whatever the animator loops by default, and
    // use that for every other missing clip too.
    if (m_clips.idle < 0) m_clips.idle = animator.defaultClip();
    for (int* clip : {&m_clips.forward, &m_clips.backward, &m_clips.turnLeft, &m_clips.turnRight}) {
        if (*clip < 0) *clip = m_clips.idle;
    }
    m_activeClip = m_clips.idle;
    m_animator.setDefault(m_activeClip);
}

void MovementAnimation::update(float forward, float left) {
    // The turn clips step on the spot, so walking comes first.
    int clip = m_clips.idle;
    if (forward > 0.0f) clip = m_clips.forward;
    else if (forward < 0.0f) clip = m_clips.backward;
    else if (left > 0.0f) clip = m_clips.turnLeft;
    else if (left < 0.0f) clip = m_clips.turnRight;

    if (clip != m_activeClip) {
        m_activeClip = clip;
        m_animator.setDefault(clip);
    }
}

} // namespace skele
