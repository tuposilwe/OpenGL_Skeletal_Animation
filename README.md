# Vulkan Skeletal Animation

A C++20 / Vulkan 1.3 demo that loads a rigged Mixamo character from an FBX file and plays its skeletal animations, with keyboard control of the character and camera.

[docs/documentation.md](docs/documentation.md) explains how it works and how to change it.

## Requirements

- Windows, with a GPU and driver that support Vulkan 1.3
- CMake 3.20 or newer, and Git
- MinGW-w64 (GCC)
- The [Vulkan SDK](https://vulkan.lunarg.com/), which also provides glm, VMA, glslc and the validation layers
- The GLFW 3.4 Windows binary package, by default in `C:/GL/glfw-3.4.bin.WIN64`. If yours is elsewhere, add `-DGLFW_ROOT=...` to the configure command.

CMake downloads vk-bootstrap and Assimp, and builds Assimp with only its FBX importer. The first configure therefore needs an internet connection and can take several minutes. stb_image and stb_truetype are included in `third_party/`.

## Build and run

From the repository root:

```sh
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
cmake --build build -j3
cmake --build build --target run
```

Name the compilers explicitly as shown: if LLVM is also installed, CMake may pick its `clang`, which needs the Visual Studio libraries.

To start the program directly, use PowerShell from the repository root:

```powershell
.\build\Skele.exe
```

It looks for `models/` in the current folder and its parents, then in the folders above the executable. The build puts the compiled shaders next to the executable. To open another model, pass its path:

```powershell
.\build\Skele.exe models\run.fbx
```

After changing the code, close the program, then rebuild and run:

```powershell
cmake --build build -j3; if ($?) { .\build\Skele.exe }
```

Run the unit tests, which cover animation playback and texture compression:

```sh
ctest --test-dir build --output-on-failure
```

### Validation

The Vulkan validation layers report incorrect use of the API. They are on in Debug builds and off in Release builds, which are the default. To turn them on for one PowerShell session:

```powershell
$env:SKELE_VALIDATION = "1"
.\build\Skele.exe
```

## Controls

| Key | Action |
|---|---|
| W / S | Move the character forward / backward |
| A / D | Turn the character left / right |
| Up / Down | Move the camera forward / backward |
| Left / Right | Move the camera left / right |
| 1–9 | Play that animation once, then return to the default |
| N / P | Play the next / previous animation once |
| 0 | Make the current animation the default |
| R | Return to the default animation immediately |
| Esc | Quit |

The frame rate is shown in the top left corner. It is limited to the refresh rate of the monitor (vsync).

## Models

The app loads the first of these that exists in `models/`: `fun_boy3.fbx`, `fun_boy.fbx`, `super_boy.fbx`. Only `super_boy.fbx` is in the repository. It has no idle, walk or turn animations, so it always runs.

The movement animations are found by name. Upper and lower case do not matter, and a prefix such as `Armature|` is ignored:

| Movement | Clip name |
|---|---|
| Standing | `idle` |
| W | `walk`, otherwise `run` |
| S | `walk backwards`, otherwise `walk` or `run` |
| A / D while standing | `left turn` / `right turn` |

The names and numbers of a model's animations are printed to the console at startup. A model can use up to 100 bones.

### Textures

Textures are compressed to BC7, which takes a quarter of the graphics memory. This happens the first time a model is loaded, so that start takes longer. The results are kept in `texture_cache/` next to the executable, and later starts read them from there. The folder can be deleted at any time.

## Project structure

| Path | Contents |
|---|---|
| `src/main.cpp` | Chooses the model, starts the application, reports errors |
| `src/app/` | Window, input handling, main loop |
| `src/scene/` | Camera and character movement |
| `src/animation/` | Skeleton, animation clips, playback and pose calculation |
| `src/renderer/` | All Vulkan code: device, swapchain, buffers, textures, pipelines, text, frames |
| `src/assets/` | Asset lookup, texture compression and the Assimp model loader |
| `shaders/` | GLSL shaders for the character and for text |
| `tests/` | Unit tests |
| `docs/` | Documentation |
| `assets/fonts/` | Fira Sans, under the SIL Open Font License |
| `third_party/` | stb_image and stb_truetype |

Assimp is used only in `src/assets/ModelLoader.cpp`, which converts files into the project's own types. The loader and the animation code do not depend on the renderer, so the animation tests need no window.
