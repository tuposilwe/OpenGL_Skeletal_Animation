# Documentation

How the program works, from starting it to the pixels on the screen, and how to change it. To build and run it, and for the list of keys, see the [README](../README.md).

You need to know basic C++. Ideas from animation and Vulkan are explained where they first appear.

## Contents

1. [Overview](#1-overview)
2. [What happens in one run](#2-what-happens-in-one-run)
3. [Loading a model](#3-loading-a-model)
4. [Textures](#4-textures)
5. [Skeletal animation](#5-skeletal-animation)
6. [Choosing the animation](#6-choosing-the-animation)
7. [Character and camera](#7-character-and-camera)
8. [Rendering with Vulkan](#8-rendering-with-vulkan)
9. [Text and the FPS counter](#9-text-and-the-fps-counter)
10. [Memory and ownership](#10-memory-and-ownership)
11. [Build system](#11-build-system)
12. [Tests](#12-tests)
13. [How to change things](#13-how-to-change-things)
14. [Limits and troubleshooting](#14-limits-and-troubleshooting)
15. [Glossary](#15-glossary)

## 1. Overview

The program loads a character from an FBX file, plays its animations, and lets you walk it around with the keyboard. All code is in the `skele` namespace and split into folders by task:

| Folder | Task | Main types |
|---|---|---|
| [src/app](../src/app) | Window, keyboard, main loop | `Application`, `Window` |
| [src/assets](../src/assets) | Reading files into the program's own data types | `loadModel`, `Model`, `TextureCache` |
| [src/animation](../src/animation) | Calculating the character's pose | `Animator`, `AnimationClip`, `MovementAnimation` |
| [src/scene](../src/scene) | Where the character and the camera are | `Character`, `Camera` |
| [src/renderer](../src/renderer) | Drawing with Vulkan | `Renderer`, `VulkanContext`, `Swapchain` |
| [shaders](../shaders) | Programs that run on the GPU | `skinned.*`, `text.*` |

`Application` connects the parts. The others know as little about each other as possible: the animation code knows nothing about Vulkan or FBX files, and only [ModelLoader.cpp](../src/assets/ModelLoader.cpp) uses Assimp.

Libraries:

| Library | Used for |
|---|---|
| GLFW | Window and keyboard |
| Assimp | Reading FBX files |
| glm | Vectors, matrices and quaternions |
| vk-bootstrap | Setting up Vulkan |
| VMA (Vulkan Memory Allocator) | GPU memory |
| stb_image, stb_truetype | Decoding images, drawing letters |

## 2. What happens in one run

### Starting

1. [main.cpp](../src/main.cpp) chooses the model: the path given on the command line, or the first default model that exists in `models/`.
2. `Application` creates the window, then the `Renderer`, which sets up Vulkan.
3. `loadModel` reads the meshes, textures, skeleton and animations.
4. The turn animations are changed so that they can be steered ([section 6](#turning)).
5. `Renderer::upload` copies meshes and textures to the GPU. The copies in main memory are then released.

Any error is thrown as an exception. `main` prints it and exits with code 1.

### Every frame

`Application::run` in [Application.cpp](../src/app/Application.cpp) repeats this until the window closes:

1. Measure the time since the last frame, `deltaTime`. All movement is multiplied by it, so speed does not depend on the frame rate. It is limited to 0.1 s, because dragging the window pauses the loop and would otherwise cause a jump.
2. Handle keyboard events.
3. If the window is minimized, sleep until something happens. This uses no CPU time.
4. Move the character and camera, and choose the matching animation.
5. `Animator::update` calculates the new pose.
6. `Renderer::draw` draws the frame.
7. Count the frame for the FPS display.

Keys are read in two ways. `onKeyPressed` reacts once per press (play an animation, quit). `handleHeldKeys` checks every frame whether a key is down (walk, turn, move the camera).

## 3. Loading a model

[ModelLoader.cpp](../src/assets/ModelLoader.cpp) lets Assimp read the file, then converts the result into a `Model` ([Model.h](../src/assets/Model.h)):

| Part | Contents |
|---|---|
| `geometry` | Meshes (vertices, triangles, material) and textures |
| `skeleton` | The bones and how they are connected |
| `clips` | The animations |
| `bounds` | The size of the character, used to scale the largest side to 2 units |

Assimp also prepares the data. It splits all faces into triangles, flips the texture coordinates, creates missing normals, calculates tangents for normal mapping, keeps the 4 strongest bones per vertex, shares identical vertices, and orders triangles so the GPU can reuse vertices.

Details worth knowing:

- **Textures** may be inside the FBX file or separate. Separate files are searched at the given path, next to the model, and in `../textures`.
- **Animation names** lose everything up to the last dot: `Track.Run` becomes `Run`.
- **Missing textures** produce a warning, and a neutral default is used.

## 4. Textures

Uncompressed, a 4096 x 4096 texture takes 64 MB, or 85 MB with mipmaps. The program therefore converts textures to **BC7**, a format the GPU reads directly and that takes a quarter of the space.

### Compression

[CompressedImage.cpp](../src/assets/CompressedImage.cpp) does the following:

1. Make the **mipmaps**: copies at half, quarter, eighth size and so on, down to 1 x 1. The GPU uses the smaller ones for distant surfaces, which prevents flickering.
2. Split every level into blocks of 4 x 4 pixels.
3. For each block, find two colors so that all 16 pixels lie close to the line between them. The first guess is the direction in which the colors vary most. It is then improved with least squares.
4. Store the two colors, and for each pixel one of 16 steps between them. This takes 16 bytes instead of 64.

BC7 has eight kinds of blocks. Only "mode 6" is used, which keeps the encoder short. Blocks with several very different colors lose a little more detail than they would with a complete encoder.

### Cache

Compressing takes several seconds, so [TextureCache.cpp](../src/assets/TextureCache.cpp) saves the results in `texture_cache/` next to the executable. A file is named after a hash (a kind of fingerprint) of the original image. That has useful effects:

- A changed texture gets a new name and is compressed again.
- Two models with the same texture share one file.
- Deleting the folder is always safe.

Files are written under a temporary name and then renamed, so an interrupted write never leaves half a file behind. Damaged files are detected by their size and replaced.

If you change how `compress` works, raise the version number in `kSignature`. Otherwise old results stay in use.

## 5. Skeletal animation

A character is one surface (the **mesh**) attached to an invisible **skeleton**. An animation moves only the bones, and each vertex follows up to four of them.

### Skeleton

[Skeleton.h](../src/animation/Skeleton.h) stores a list of nodes. Each has a parent and a position, rotation and scale *relative to that parent*, so moving the shoulder also moves the hand. Parents always come before their children in the list, which means one pass from start to end is enough to calculate everything.

### Clips

An `AnimationClip` ([AnimationClip.h](../src/animation/AnimationClip.h)) has a channel for each node it moves. A channel holds **keyframes**: values at certain times. `AnimationChannel::sample` finds the two keyframes around the current time and mixes them:

- positions and scales with *lerp* (a straight line)
- rotations with *slerp* (an even turn along the shortest way)

Time in clips is measured in *ticks*. `ticksPerSecond` converts them to seconds.

### From clip to vertices

`Animator::updatePose` in [Animator.cpp](../src/animation/Animator.cpp) does this for every node:

```text
local  = sample of the clip at the current time
global = parent's global * local
bone   = global * offset
```

The *offset* matrix comes from the model file. It moves a vertex from the mesh into the space of the bone, as it was when the character was attached to its skeleton. After that, `global` takes it to where the bone is now.

The vertex shader [skinned.vert](../shaders/skinned.vert) then mixes the matrices of up to four bones by weight:

```text
skin     = bone[a] * weightA + bone[b] * weightB + ...
position = viewProjection * model * skin * vertex
```

This is called *skinning*. It runs on the GPU, because it is the same small calculation for thousands of vertices.

### Blending

Switching clips at once would make the body jump. `Animator::start` therefore remembers the current pose, and for the next 0.2 seconds the result is a mix that moves from that pose to the new clip. The mix starts and ends gently (*smoothstep*).

### Playback

There is always a **default** clip, which loops. Another clip can be **played once** on top, after which the default returns.

| Function | Effect | Keys |
|---|---|---|
| `playOnce` | Play a clip once | 1–9 |
| `playNext`, `playPrevious` | Step through all clips | N, P |
| `setDefault` | Loop a clip from now on | 0 |
| `returnToDefault` | Stop the clip that plays once | R |

## 6. Choosing the animation

[MovementAnimation.cpp](../src/animation/MovementAnimation.cpp) finds the clips for standing, walking and turning by name; the README lists the [names](../README.md#models). Missing clips are replaced by the idle clip, or by the first clip if there is no idle one.

Each frame it picks the clip for the pressed keys. Walking goes before turning, because the turn clips step on the spot. It changes the default clip only when the movement changes. A clip started with 1–9 can therefore finish while you stand still.

### Turning

Mixamo's turn clips rotate the whole body, by 90 degrees for example, and then end. If they were simply looped, the character would snap back each time, and it would turn twice, because `Character` turns it as well.

`makeTurnInPlace` ([InPlaceTurn.cpp](../src/animation/InPlaceTurn.cpp)) solves this once, after loading:

1. Measure how far the hips turn in total.
2. Take an equal share of that turn out of every keyframe. The steps and the sway of the hips remain, and the clip ends facing the way it started.
3. Change the playback speed so that the footsteps match the speed at which `Character` turns.

## 7. Character and camera

[Character.cpp](../src/scene/Character.cpp) stores a position and a heading. It walks at 3 units per second in the direction it faces, and turns at up to 110 degrees per second. The turning speed changes gradually, so turns start and stop softly.

[Camera.cpp](../src/scene/Camera.cpp) always looks in the same direction. The arrow keys only move it.

The coordinate system has X to the right, Y up, and Z towards the starting camera.

## 8. Rendering with Vulkan

Vulkan is a detailed way of talking to the GPU: the program manages memory, waiting and image states itself. The code splits this into small classes:

| File | Task |
|---|---|
| [VulkanContext](../src/renderer/VulkanContext.h) | Connects to Vulkan, chooses the GPU, owns the memory allocator |
| [Swapchain](../src/renderer/Swapchain.h) | The images shown in the window, plus the color and depth images used for drawing |
| [Buffer](../src/renderer/Buffer.h), [GpuImage](../src/renderer/GpuImage.h) | A piece of GPU memory that frees itself |
| [Texture](../src/renderer/Texture.h) | Uploads images |
| [Pipeline](../src/renderer/Pipeline.h) | All settings for drawing: shaders, vertex layout, depth test, blending |
| [TextOverlay](../src/renderer/TextOverlay.h), [Font](../src/renderer/Font.h) | On-screen text |
| [Renderer](../src/renderer/Renderer.h) | Puts it all together and draws a frame |

### One frame

`Renderer::draw`:

1. If the window changed size, create the swapchain again.
2. Wait until the GPU has finished the frame that last used these resources (a **fence**).
3. Ask the swapchain for an image to draw into.
4. Write the camera and bone matrices into the uniform buffer.
5. Record the commands: clear, draw every mesh, draw the text.
6. Submit the commands, then show the image. **Semaphores** make the GPU wait for the image before drawing, and for the drawing before showing it.

There are two **frames in flight**: the CPU prepares one while the GPU draws the other. Everything the CPU writes each frame therefore exists twice.

### Data for the shaders

| Data | Where | Changes |
|---|---|---|
| Camera and bone matrices | Set 0, uniform buffer | Every frame |
| Diffuse, normal and specular texture | Set 1 | Per mesh |
| Position and heading of the character | Push constant | Every frame |

The structures in C++ and in the shaders must match exactly. Comments mark these places.

### Lighting

[skinned.frag](../shaders/skinned.frag) uses one fixed light above the starting point and adds three parts (Phong lighting): a constant *ambient* part, a *diffuse* part for surfaces facing the light, and a *specular* highlight. The normal map adds small details to the direction of the surface. Pixels that are almost transparent are skipped.

### Choices

- **Vsync:** the swapchain uses FIFO mode, so the frame rate is limited to that of the monitor and the image does not tear.
- **Anti-aliasing:** drawing uses 4 samples per pixel (MSAA), which are averaged into the window image.
- **Colors:** textures and window use UNORM formats, so colors appear exactly as the shaders write them.
- **Direction of Y:** Vulkan's Y axis points down. A viewport with negative height turns it back up.
- **Depth:** Vulkan expects depth from 0 to 1. `GLM_FORCE_DEPTH_ZERO_TO_ONE` tells glm.
- **Both sides are drawn**, because hair and clothes are often a single layer.

## 9. Text and the FPS counter

[Font.cpp](../src/renderer/Font.cpp) draws all printable ASCII letters of Fira Sans into one image, the **atlas**. `Font::layout` turns a text into two triangles per letter, each showing its part of the atlas. [TextOverlay.cpp](../src/renderer/TextOverlay.cpp) draws them after the character, with transparency and without a depth test, so text is always on top. It is drawn twice: first a dark shadow, then the white letters.

Text positions are in pixels, so its size stays the same when the window changes.

`Application::countFrame` counts the frames that were drawn and twice a second divides them by the time that passed. The result is a measured average. With vsync it normally equals the refresh rate of the monitor.

## 10. Memory and ownership

Every resource belongs to one object, whose destructor frees it. There is no `new` or `delete` in the code. Vulkan objects use `vk::Unique...` handles or small classes such as `Buffer`.

Two rules matter when you change the code:

- **Members are destroyed in reverse order.** In `Renderer`, the context comes first because everything else needs it. In `Application`, the window comes before the renderer.
- **The GPU must have finished** with a resource before it is destroyed. `~Renderer` and `recreateSwapchain` wait for that.

## 11. Build system

[CMakeLists.txt](../CMakeLists.txt) does the following:

- downloads and builds vk-bootstrap and Assimp, with fixed versions
- compiles each shader to SPIR-V in `build/shaders/`
- copies the font to `build/assets/fonts/`
- builds `Skele` and the tests
- writes `build/compile_commands.json`, from which VS Code learns the include paths

The build type is Release unless you choose another. New `.cpp` files must be added to the `Skele` list, and new shaders to the `foreach(shader ...)` line.

The Visual Studio files (`Skele.sln`, `Skele.vcxproj`) are from the earlier OpenGL version and no longer match the code. Use CMake.

## 12. Tests

| File | Covers |
|---|---|
| [animation_tests.cpp](../tests/animation_tests.cpp) | Sampling, playback, blending, choice of clips, turning |
| [texture_tests.cpp](../tests/texture_tests.cpp) | Compression quality, sizes, mipmaps, cache |

They need no window, GPU or model file:

```sh
ctest --test-dir build --output-on-failure
```

Rendering has no automatic tests. Check it by running the program with [validation](../README.md#validation) turned on. No messages should appear.

## 13. How to change things

| Goal | Where |
|---|---|
| Default model | `kDefaultModels` in [main.cpp](../src/main.cpp) |
| Walking speed, softness of turns | Constants at the top of [Character.cpp](../src/scene/Character.cpp) |
| Turning speed | `kTurnSpeed` in [Character.h](../src/scene/Character.h) |
| Camera start position | `m_position` in [Camera.h](../src/scene/Camera.h) |
| Camera speed | `kMoveSpeed` in [Camera.cpp](../src/scene/Camera.cpp) |
| Length of the blend between animations | `kBlendSeconds` in [Animator.cpp](../src/animation/Animator.cpp) |
| Names of the movement clips | `MovementClips::find` in [MovementAnimation.cpp](../src/animation/MovementAnimation.cpp) |
| Light | Constants at the top of [skinned.frag](../shaders/skinned.frag) |
| Background color | `kBackgroundColor` in [Renderer.cpp](../src/renderer/Renderer.cpp) |
| Text size, position and color | Constants at the top of [TextOverlay.cpp](../src/renderer/TextOverlay.cpp) |
| Vsync | `set_desired_present_mode` in [Swapchain.cpp](../src/renderer/Swapchain.cpp) |

**Add a key:** add a `case` to `Application::onKeyPressed`, or for a key that is held, use `axis` in `handleHeldKeys`. Then add it to `printControls` and the README.

**Show more text:** extend the text passed to `m_renderer.draw` in `Application::render`. `\n` starts a new line. At most 512 characters are drawn.

**Allow more bones:** change `kMaxBones` in [Skeleton.h](../src/animation/Skeleton.h) and `MAX_BONES` in [skinned.vert](../shaders/skinned.vert) to the same number. The uniform buffer holds 64 bytes per bone, and Vulkan guarantees only 16 KB, which is enough for about 250 bones.

## 14. Limits and troubleshooting

Limits:

- One character, one light, and no ground or collisions.
- Only FBX files. For other formats, turn on their importers in `CMakeLists.txt`.
- At most 100 bones, and 4 bones per vertex.
- On-screen text supports ASCII only.
- Graphics memory grows by about 5 MB each time the window is resized (measured on a Quadro K620) and is released on exit. The program frees its old window images; the graphics driver or Windows appears to keep them.

| Problem | Cause and solution |
|---|---|
| CMake finds the wrong compiler, or linking fails with missing Visual Studio libraries | Name `gcc` and `g++` as in the README, and delete `build/` first |
| `Permission denied` when linking `Skele.exe` | The program is still running. Close it. |
| "Cannot find the models folder" | Run from the project folder, or pass the path of a model |
| "Failed to find a GPU with Vulkan 1.3 and BC7 textures" | Update the graphics driver |
| The first start takes several seconds | Textures are being compressed. Later starts are faster. |
| The character always runs | The model has no idle clip. `super_boy.fbx` is an example. |
| "Warning: cannot load texture" | Put the image next to the model |
| VS Code cannot find an include file | Configure with CMake once, so that `build/compile_commands.json` exists |

## 15. Glossary

| Term | Meaning |
|---|---|
| Bone | A part of the skeleton that moves vertices |
| Clip | One animation, such as "walk" |
| Descriptor set | A group of buffers and textures given to a shader |
| Fence | Lets the CPU wait for the GPU |
| Keyframe | A value at a certain time |
| Mesh | A surface made of triangles |
| Mipmap | A smaller copy of a texture |
| Normal map | A texture with surface directions, for small details in the lighting |
| Pipeline | All fixed settings for drawing |
| Pose | The positions of all bones at one moment |
| Push constant | A small value sent directly with the drawing commands |
| Quaternion | Four numbers that describe a rotation and can be mixed smoothly |
| Semaphore | Makes one GPU operation wait for another |
| SPIR-V | The compiled form of a shader |
| Swapchain | The images that take turns being shown in the window |
| Uniform buffer | Data that is the same for all vertices of a frame |
| Vsync | Showing new images only when the monitor refreshes |
