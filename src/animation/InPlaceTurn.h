#pragma once

#include "animation/AnimationClip.h"
#include "animation/Skeleton.h"

namespace skele {

// Removes the steady rotation from a clip in which the character turns around,
// so that game code can do the turning. The playback speed is adjusted so the
// footsteps match a character turning at `degreesPerSecond`. Clips that do not
// turn are left alone.
void makeTurnInPlace(AnimationClip& clip, const Skeleton& skeleton, float degreesPerSecond);

} // namespace skele
