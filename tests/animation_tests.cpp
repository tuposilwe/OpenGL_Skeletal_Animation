// Tests for the animation code, which needs neither a window nor a model file.

#include "animation/Animator.h"
#include "animation/InPlaceTurn.h"
#include "animation/MovementAnimation.h"
#include "scene/Character.h"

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
    skeleton.nodes.push_back({"root", -1, -1, Transform()});
    skeleton.nodes.push_back({"child", 0, 0, Transform{glm::vec3(0.0f, 1.0f, 0.0f)}});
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
    CHECK(near(channel.sample(3.0f).position.x, 2.0f));
    CHECK(near(channel.sample(0.0f).position.x, 1.0f)); // before the first key
    CHECK(near(channel.sample(9.0f).position.x, 3.0f)); // after the last key
}

void samplingInterpolatesRotation() {
    AnimationChannel channel;
    const glm::vec3 up(0.0f, 1.0f, 0.0f);
    channel.rotations = {{0.0f, glm::angleAxis(0.0f, up)}, {1.0f, glm::angleAxis(glm::radians(90.0f), up)}};
    const glm::vec4 turned = channel.sample(0.5f).matrix() * glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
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
    const glm::mat4 actual = channel.sample(0.0f).matrix();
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

void nextReachesEveryClip() {
    const Skeleton skeleton = makeSkeleton();
    const std::vector<AnimationClip> clips = {makeClip("a", 1.0f), makeClip("b", 1.0f), makeClip("c", 1.0f),
                                              makeClip("d", 1.0f)};
    Animator animator(skeleton, clips);
    for (const int expected : {1, 2, 3, 1}) { // 0 is the default, so it is skipped
        animator.playNext();
        CHECK(animator.currentClip() == expected);
        animator.update(1.1f); // finishes and returns to the default
        CHECK(animator.currentClip() == 0);
    }
}

void movementPicksMatchingClips() {
    const Skeleton skeleton = makeSkeleton();
    const std::vector<AnimationClip> clips = {makeClip("Run", 1.0f), makeClip("Armature|Walk", 1.0f),
                                              makeClip("walk backwards", 1.0f), makeClip("left turn", 1.0f),
                                              makeClip("right turn", 1.0f), makeClip("idle", 1.0f)};
    Animator animator(skeleton, clips);
    MovementAnimation movement(MovementClips::find(clips), animator);
    CHECK(animator.currentClip() == 5);

    movement.update(1.0f, 0.0f);
    CHECK(animator.currentClip() == 1);
    movement.update(-1.0f, 0.0f);
    CHECK(animator.currentClip() == 2);

    movement.update(1.0f, 1.0f); // walking in a curve still walks
    CHECK(animator.currentClip() == 1);
    movement.update(0.0f, 1.0f);
    CHECK(animator.currentClip() == 3 && !animator.isPlayingOnce());
    movement.update(0.0f, -1.0f);
    CHECK(animator.currentClip() == 4);

    movement.update(0.0f, 0.0f);
    CHECK(animator.currentClip() == 5);

    animator.playOnce(0); // standing still must not cancel a chosen animation
    movement.update(0.0f, 0.0f);
    CHECK(animator.currentClip() == 0);
}

void movementWorksWithoutMatchingClips() {
    const Skeleton skeleton = makeSkeleton();
    const std::vector<AnimationClip> clips = {makeClip("dance", 1.0f)};
    Animator animator(skeleton, clips);
    MovementAnimation movement(MovementClips::find(clips), animator);
    movement.update(1.0f, 1.0f);
    movement.update(0.0f, 0.0f);
    CHECK(animator.currentClip() == 0);
}

void changingClipsBlends() {
    const Skeleton skeleton = makeSkeleton();
    AnimationClip still = makeClip("still", 0.0f);
    still.channels[0].positions = {{0.0f, glm::vec3(8.0f, 0.0f, 0.0f)}};
    const std::vector<AnimationClip> clips = {makeClip("a", 0.0f), still};
    Animator animator(skeleton, clips);
    animator.update(0.1f);

    animator.setDefault(1);
    float previous = 0.0f;
    for (int i = 0; i < 25; ++i) { // no visible jump at 100 frames per second
        animator.update(0.01f);
        const float x = animator.boneMatrices()[0][3].x;
        CHECK(x >= previous - 1e-4f && x - previous < 1.0f);
        previous = x;
    }
    CHECK(near(previous, 8.0f));
}

void turnClipsAreMadeInPlace() {
    // The root is tilted like many exported armatures; the child turns 200 degrees.
    const glm::vec3 up(0.0f, 1.0f, 0.0f);
    const glm::quat tilt = glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f));
    Skeleton skeleton = makeSkeleton();
    skeleton.nodes[0].localTransform.rotation = tilt;

    AnimationClip clip;
    clip.durationTicks = 20.0f;
    clip.ticksPerSecond = 10.0f; // 2 seconds, so 100 degrees per second
    clip.channelOfNode = {-1, 0};
    clip.channels.resize(1);
    for (int i = 0; i <= 20; ++i) {
        const glm::quat world = glm::angleAxis(glm::radians(10.0f * i), up);
        clip.channels[0].rotations.push_back({static_cast<float>(i), glm::inverse(tilt) * world});
    }

    makeTurnInPlace(clip, skeleton, 50.0f);
    CHECK(near(clip.durationSeconds(), 4.0f)); // half the speed takes twice as long
    for (const float time : {0.0f, 7.0f, 20.0f}) {
        const glm::vec3 facing = tilt * clip.channels[0].sample(time).rotation * glm::vec3(0.0f, 0.0f, 1.0f);
        CHECK(glm::length(facing - glm::vec3(0.0f, 0.0f, 1.0f)) < 1e-3f);
    }
}

void characterEasesIntoTurns() {
    Character character;
    character.update(0.0f, 1.0f, 0.01f);
    CHECK(character.headingDegrees() > 0.0f && character.headingDegrees() < Character::kTurnSpeed * 0.01f);
    for (int i = 0; i < 100; ++i) character.update(0.0f, 1.0f, 0.01f);
    for (int i = 0; i < 100; ++i) character.update(0.0f, 0.0f, 0.01f);
    const float stopped = character.headingDegrees();
    CHECK(stopped > 90.0f);
    character.update(0.0f, 0.0f, 0.01f);
    CHECK(near(character.headingDegrees(), stopped)); // no drift and no snapping back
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
    nextReachesEveryClip();
    movementPicksMatchingClips();
    movementWorksWithoutMatchingClips();
    changingClipsBlends();
    turnClipsAreMadeInPlace();
    characterEasesIntoTurns();

    if (failures == 0) std::cout << "All animation tests passed\n";
    return failures == 0 ? 0 : 1;
}
