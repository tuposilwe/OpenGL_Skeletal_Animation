#pragma once

#include "animation/AnimationClip.h"

#include <vector>

namespace skele {

class Animator;

// Clip indices for each kind of movement; -1 if the model has none.
struct MovementClips {
    int idle = -1;
    int forward = -1;
    int backward = -1;
    int turnLeft = -1;
    int turnRight = -1;

    // Looks clips up by name, e.g. "walk" or "Armature|walk".
    static MovementClips find(const std::vector<AnimationClip>& clips);
};

// Loops the animation that matches how the character moves.
class MovementAnimation {
public:
    MovementAnimation(const MovementClips& clips, Animator& animator);

    // `forward` and `left` are the movement inputs in [-1, 1].
    void update(float forward, float left);

private:
    MovementClips m_clips;
    Animator& m_animator;
    int m_activeClip;
};

} // namespace skele
