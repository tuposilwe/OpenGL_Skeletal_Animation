# OpenGL Skeletal Animation

A C++17 / OpenGL 3.3 demo that loads a rigged Mixamo character from an FBX file and plays its skeletal animations, with keyboard control of the character and camera.

## Requirements

- Windows, with a GPU that supports OpenGL 3.3
- CMake 3.20 or newer, and Git
- MinGW-w64 (GCC)
- GLAD, with the glm and stb headers in the same include folder
- The GLFW 3.4 Windows binary package

Assimp is downloaded and built by CMake with only its FBX importer, so the first configure needs an internet connection and can take several minutes.

GLAD and GLFW are looked up here by default:

| CMake variable | Default |
|---|---|
| `GLAD_ROOT` | `C:/GL/GLAD` |
| `GLFW_ROOT` | `C:/GL/glfw-3.4.bin.WIN64` |

If yours are elsewhere, add `-DGLAD_ROOT=...` and `-DGLFW_ROOT=...` to the configure command.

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

It looks for `shaders/` and `models/` in the current folder and its parents, then in the folders above the executable. To open another model, pass its path:

```powershell
.\build\Skele.exe models\run.fbx
```

After changing the code, close the program, then rebuild and run:

```powershell
cmake --build build -j3; if ($?) { .\build\Skele.exe }
```

Run the unit tests, which cover animation sampling and playback:

```sh
ctest --test-dir build --output-on-failure
```

The original Visual Studio solution, `Skele.sln`, is also included. Its library paths are set for the Debug x64 configuration only.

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

## Models

The app loads `models/fun_boy.fbx` if it exists. That file is not in the repository, so by default it uses `models/super_boy.fbx`, which has these animations:

| Key | Animation |
|---|---|
| 1 | Run (default) |
| 2 | Transition |
| 3 | jump over |
| 4 | Armature\|jump over |
| 5 | Armature\|Run |

The names and numbers of a model's animations are printed to the console at startup. A model can use up to 100 bones.

## Project structure

| Path | Contents |
|---|---|
| `src/main.cpp` | Chooses the model, starts the application, reports errors |
| `src/app/` | Window and OpenGL context, input handling, main loop |
| `src/scene/` | Camera and character movement |
| `src/animation/` | Skeleton, animation clips, playback and pose calculation |
| `src/graphics/` | OpenGL wrappers: shader, texture, mesh |
| `src/assets/` | Asset lookup and the Assimp model loader |
| `shaders/` | GLSL vertex skinning and lighting |
| `tests/` | Unit tests |

Assimp is used only in `src/assets/ModelLoader.cpp`, which converts files into the project's own types. The animation code does not depend on OpenGL or Assimp, so it can be tested without a window.
