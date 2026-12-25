// Tests for the animation code, which needs neither a window nor a model file.

#include "animation/Animator.h"

#include <glm/gtc/matrix_transform.hpp>

#include <cmath>
#include <iostream>

using namespace skele;

namespace {

int failures = 0;

#define CHECK(condition)                                                              \
    do {                                                                              \
        if (!(condition)) {                                                           \
            std::cerr << __FILE__ << ':' << __LINE__ << ": " << #condition << '\n';   \
            ++failures;                                                               \
        }                                                                             \
    } while (false)

bool near(float a, float b) { return std::abs(a - b) < 1e-4f; }

// Root -> child; the child is the only bone and sits 1 unit above the root.
Skeleton makeSkeleton() {
    Skeleton skeleton;
    skeleton.nodes.push_back({"root", -1, -1, glm::mat4(1.0f)});
    skeleton.nodes.push_back({"child", 0, 0, glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 1.0f, 0.0f))});
    skeleton.boneOffsets.push_back(glm::mat4(1.0f));
    return skeleton;
}

// Moves the root along X from 0 to `distance` in one second (10 ticks).
AnimationClip makeClip(const char* name, float distance) {
    AnimationClip clip;
    clip.name = name;
    clip.durationTicks = 10.0f;
    clip.ticksPerSecond = 10.0f;
    AnimationChannel channel;
    channel.positions = {{0.0f, glm::vec3(0.0f)}, {10.0f, glm::vec3(distance, 0.0f, 0.0f)}};
    clip.channels.push_back(channel);
    clip.channelOfNode = {0, -1};
    return clip;
}

void samplingInterpolatesAndClamps() {
    AnimationChannel channel;
    channel.positions = {{2.0f, glm::vec3(1.0f)}, {4.0f, glm::vec3(3.0f)}};
    CHECK(near(channel.sample(3.0f)[3].x, 2.0f));
    CHECK(near(channel.sample(0.0f)[3].x, 1.0f)); // before the first key
    CHECK(near(channel.sample(9.0f)[3].x, 3.0f)); // after the last key
}

void samplingInterpolatesRotation() {
    AnimationChannel channel;
    const glm::vec3 up(0.0f, 1.0f, 0.0f);
    channel.rotations = {{0.0f, glm::angleAxis(0.0f, up)}, {1.0f, glm::angleAxis(glm::radians(90.0f), up)}};
    const glm::vec4 turned = channel.sample(0.5f) * glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
    CHECK(near(turned.x, std::cos(glm::radians(45.0f))));
    CHECK(near(turned.z, -std::sin(glm::radians(45.0f))));
}

void samplingAppliesScaleThenRotationThenTranslation() {
    const glm::vec3 position(1.0f, 2.0f, 3.0f), scale(2.0f, 3.0f, 4.0f);
    const glm::quat rotation = glm::angleAxis(0.7f, glm::normalize(glm::vec3(1.0f, 2.0f, 3.0f)));
    AnimationChannel channel;
    channel.positions = {{0.0f, position}};
    channel.rotations = {{0.0f, rotation}};
    channel.scales = {{0.0f, scale}};

    const glm::mat4 expected = glm::translate(glm::mat4(1.0f), position) * glm::mat4_cast(rotation) *
                               glm::scale(glm::mat4(1.0f), scale);
    const glm::mat4 actual = channel.sample(0.0f);
    for (int column = 0; column < 4; ++column) {
        for (int row = 0; row < 4; ++row) CHECK(near(actual[column][row], expected[column][row]));
    }
}

void poseCombinesParentAndChild() {
    const Skeleton skeleton = makeSkeleton();
    const std::vector<AnimationClip> clips = {makeClip("a", 10.0f)};
    Animator animator(skeleton, clips);
    animator.update(0.5f);
    const glm::vec4 position = animator.boneMatrices()[0][3];
    CHECK(near(position.x, 5.0f)); // from the animated root
    CHECK(near(position.y, 1.0f)); // from the child's own offset
}

void defaultClipLoops() {
    const Skeleton skeleton = makeSkeleton();
    const std::vector<AnimationClip> clips = {makeClip("a", 10.0f)};
    Animator animator(skeleton, clips);
    animator.update(1.25f);
    CHECK(near(animator.boneMatrices()[0][3].x, 2.5f));
}

void playOnceReturnsToDefault() {
    const Skeleton skeleton = makeSkeleton();
    const std::vector<AnimationClip> clips = {makeClip("a", 10.0f), makeClip("b", 20.0f), makeClip("c", 30.0f)};
    Animator animator(skeleton, clips);

    animator.playOnce(1);
    CHECK(animator.currentClip() == 1 && animator.isPlayingOnce());
    animator.update(0.5f);
    CHECK(near(animator.boneMatrices()[0][3].x, 10.0f));
    animator.update(0.6f);
    CHECK(animator.currentClip() == 0 && !animator.isPlayingOnce());

    animator.playPrevious(); // wraps around
    CHECK(animator.currentClip() == 2);
    animator.playNext();
    CHECK(animator.currentClip() == 0);

    animator.playOnce(2);
    animator.setDefault(animator.currentClip());
    CHECK(animator.defaultClip() == 2 && !animator.isPlayingOnce());
}

void invalidClipsAreIgnored() {
    const Skeleton skeleton = makeSkeleton();
    const std::vector<AnimationClip> clips = {makeClip("a", 10.0f)};
    Animator animator(skeleton, clips);
    animator.playOnce(7);
    animator.setDefault(-1);
    CHECK(animator.currentClip() == 0 && animator.defaultClip() == 0);
}

void modelWithoutClipsUsesBindPose() {
    const Skeleton skeleton = makeSkeleton();
    const std::vector<AnimationClip> clips;
    Animator animator(skeleton, clips);
    animator.playNext();
    animator.playPrevious();
    animator.update(0.1f);
    CHECK(near(animator.boneMatrices()[0][3].y, 1.0f));
}

} // namespace

int main() {
    samplingInterpolatesAndClamps();
    samplingInterpolatesRotation();
    samplingAppliesScaleThenRotationThenTranslation();
    poseCombinesParentAndChild();
    defaultClipLoops();
    playOnceReturnsToDefault();
    invalidClipsAreIgnored();
    modelWithoutClipsUsesBindPose();

    if (failures == 0) std::cout << "All animation tests passed\n";
    return failures == 0 ? 0 : 1;
}
