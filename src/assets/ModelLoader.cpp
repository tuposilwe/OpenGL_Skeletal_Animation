#include "assets/ModelLoader.h"

#include "assets/AssetPaths.h"
#include "assets/Image.h"
#include "assets/TextureCache.h"

#include <assimp/Importer.hpp>
#include <assimp/postprocess.h>
#include <assimp/scene.h>

#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>

namespace skele {

namespace fs = std::filesystem;

namespace {

constexpr float kFallbackTicksPerSecond = 25.0f;
constexpr int kBonesPerVertex = 4;

glm::vec3 toGlm(const aiVector3D& v) { return {v.x, v.y, v.z}; }
glm::quat toGlm(const aiQuaternion& q) { return {q.w, q.x, q.y, q.z}; }

// Assimp matrices are row-major, glm's are column-major.
glm::mat4 toGlm(const aiMatrix4x4& m) { return glm::transpose(glm::make_mat4(&m.a1)); }

Transform toTransform(const aiMatrix4x4& matrix) {
    aiVector3D scale, position;
    aiQuaternion rotation;
    matrix.Decompose(scale, rotation, position);
    return {toGlm(position), toGlm(rotation), toGlm(scale)};
}

// "folder\Skin_Diffuse.PNG" -> "skin_diffuse"; FBX files may use either separator.
std::string textureKey(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
    name = name.substr(0, name.find_last_of('.'));
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return name;
}

// Exporters may prefix clip names with a track name: "Track.Run" -> "Run".
std::string clipName(const aiAnimation& animation, unsigned int index) {
    const std::string name = animation.mName.C_Str();
    if (name.empty()) return "Animation " + std::to_string(index + 1);
    const std::size_t dot = name.find_last_of('.');
    return dot == std::string::npos ? name : name.substr(dot + 1);
}

// Converts one imported scene into a Model.
class SceneConverter {
public:
    SceneConverter(const aiScene& scene, fs::path directory, TextureCache& textureCache)
        : m_scene(scene), m_directory(std::move(directory)), m_textureCache(textureCache) {}

    Model convert() {
        loadImages();
        addNode(*m_scene.mRootNode, -1);
        addMeshes(*m_scene.mRootNode);
        for (unsigned int i = 0; i < m_scene.mNumAnimations; ++i) {
            m_model.clips.push_back(convertClip(*m_scene.mAnimations[i], i));
        }
        return std::move(m_model);
    }

private:
    void addNode(const aiNode& node, int parent) {
        const int index = static_cast<int>(m_model.skeleton.nodes.size());
        SkeletonNode converted;
        converted.name = node.mName.C_Str();
        converted.parent = parent;
        converted.localTransform = toTransform(node.mTransformation);
        m_nodeByName.emplace(converted.name, index);
        m_model.skeleton.nodes.push_back(std::move(converted));

        for (unsigned int i = 0; i < node.mNumChildren; ++i) {
            addNode(*node.mChildren[i], index);
        }
    }

    void addMeshes(const aiNode& node) {
        for (unsigned int i = 0; i < node.mNumMeshes; ++i) {
            addMesh(*m_scene.mMeshes[node.mMeshes[i]]);
        }
        for (unsigned int i = 0; i < node.mNumChildren; ++i) {
            addMeshes(*node.mChildren[i]);
        }
    }

    void addMesh(const aiMesh& mesh) {
        MeshData converted;
        converted.vertices = convertVertices(mesh);
        applyBoneWeights(mesh, converted.vertices);
        converted.material = convertMaterial(*m_scene.mMaterials[mesh.mMaterialIndex]);

        converted.indices.reserve(mesh.mNumFaces * 3);
        for (unsigned int i = 0; i < mesh.mNumFaces; ++i) {
            const aiFace& face = mesh.mFaces[i];
            if (face.mNumIndices != 3) continue; // stray points and lines
            converted.indices.insert(converted.indices.end(), face.mIndices, face.mIndices + 3);
        }

        m_model.geometry.meshes.push_back(std::move(converted));
    }

    std::vector<Vertex> convertVertices(const aiMesh& mesh) {
        std::vector<Vertex> vertices(mesh.mNumVertices);
        for (unsigned int i = 0; i < mesh.mNumVertices; ++i) {
            Vertex& vertex = vertices[i];
            vertex.position = toGlm(mesh.mVertices[i]);
            if (mesh.HasNormals()) vertex.normal = toGlm(mesh.mNormals[i]);
            if (mesh.HasTextureCoords(0)) vertex.texCoords = glm::vec2(toGlm(mesh.mTextureCoords[0][i]));
            if (mesh.HasTangentsAndBitangents()) {
                vertex.tangent = toGlm(mesh.mTangents[i]);
                vertex.bitangent = toGlm(mesh.mBitangents[i]);
            }
            m_model.bounds.include(vertex.position);
        }
        return vertices;
    }

    void applyBoneWeights(const aiMesh& mesh, std::vector<Vertex>& vertices) {
        for (unsigned int i = 0; i < mesh.mNumBones; ++i) {
            const aiBone& bone = *mesh.mBones[i];
            const int boneIndex = findOrAddBone(bone);
            if (boneIndex < 0) continue;

            for (unsigned int j = 0; j < bone.mNumWeights; ++j) {
                const aiVertexWeight& weight = bone.mWeights[j];
                if (weight.mWeight <= 0.0f) continue;

                Vertex& vertex = vertices[weight.mVertexId];
                for (int slot = 0; slot < kBonesPerVertex; ++slot) {
                    if (vertex.bones[slot] >= 0) continue;
                    vertex.bones[slot] = boneIndex;
                    vertex.weights[slot] = weight.mWeight;
                    break;
                }
            }
        }

        for (Vertex& vertex : vertices) {
            const float total = vertex.weights.x + vertex.weights.y + vertex.weights.z + vertex.weights.w;
            if (total > 0.0f) vertex.weights /= total;
        }
    }

    // Returns -1 if the bone cannot be animated.
    int findOrAddBone(const aiBone& bone) {
        const auto found = m_nodeByName.find(bone.mName.C_Str());
        if (found == m_nodeByName.end()) return -1;

        SkeletonNode& node = m_model.skeleton.nodes[found->second];
        if (node.bone < 0) {
            auto& offsets = m_model.skeleton.boneOffsets;
            if (static_cast<int>(offsets.size()) >= kMaxBones) {
                std::cerr << "Warning: ignoring bone " << node.name << ", the limit is " << kMaxBones << '\n';
                return -1;
            }
            node.bone = static_cast<int>(offsets.size());
            offsets.push_back(toGlm(bone.mOffsetMatrix));
        }
        return node.bone;
    }

    static std::string texturePath(const aiMaterial& material, aiTextureType type) {
        aiString path;
        return material.GetTexture(type, 0, &path) == AI_SUCCESS ? path.C_Str() : "";
    }

    // Decoding and compressing are slow, so they run on all cores, in batches
    // that limit the number of threads.
    void loadImages() {
        std::vector<std::string> paths;
        for (unsigned int i = 0; i < m_scene.mNumMaterials; ++i) {
            for (const aiTextureType type : {aiTextureType_DIFFUSE, aiTextureType_NORMALS, aiTextureType_HEIGHT,
                                             aiTextureType_SPECULAR}) {
                const std::string path = texturePath(*m_scene.mMaterials[i], type);
                if (!path.empty() && m_imageByPath.emplace(path, -1).second) paths.push_back(path);
            }
        }

        const std::size_t batchSize = std::max(1u, std::thread::hardware_concurrency());
        auto& images = m_model.geometry.images;
        for (std::size_t first = 0; first < paths.size(); first += batchSize) {
            const std::size_t last = std::min(first + batchSize, paths.size());

            std::vector<std::future<CompressedImage>> batch;
            for (std::size_t i = first; i < last; ++i) {
                batch.push_back(std::async(std::launch::async, [this, &path = paths[i]] { return loadImage(path); }));
            }
            for (std::size_t i = first; i < last; ++i) {
                CompressedImage image = batch[i - first].get();
                if (!image) {
                    std::cerr << "Warning: cannot load texture " << paths[i] << '\n';
                    continue;
                }
                m_imageByPath[paths[i]] = static_cast<int>(images.size());
                images.push_back(std::move(image));
            }
        }
    }

    Material convertMaterial(const aiMaterial& source) const {
        Material material;
        material.diffuse = findImage(source, aiTextureType_DIFFUSE);
        material.normal = findImage(source, aiTextureType_NORMALS);
        // Some exporters store normal maps in the height slot.
        if (material.normal < 0) material.normal = findImage(source, aiTextureType_HEIGHT);
        material.specular = findImage(source, aiTextureType_SPECULAR);
        return material;
    }

    int findImage(const aiMaterial& material, aiTextureType type) const {
        const auto found = m_imageByPath.find(texturePath(material, type));
        return found == m_imageByPath.end() ? -1 : found->second;
    }

    CompressedImage loadImage(const std::string& path) const {
        const aiTexture* embedded = findEmbeddedTexture(path);
        return embedded ? loadEmbedded(*embedded) : loadExternal(path);
    }

    const aiTexture* findEmbeddedTexture(const std::string& name) const {
        if (const aiTexture* exact = m_scene.GetEmbeddedTexture(name.c_str())) return exact;

        // The folder or extension can differ between the material and the embedded file.
        const std::string key = textureKey(name);
        for (unsigned int i = 0; i < m_scene.mNumTextures; ++i) {
            if (textureKey(m_scene.mTextures[i]->mFilename.C_Str()) == key) return m_scene.mTextures[i];
        }
        return nullptr;
    }

    CompressedImage loadEmbedded(const aiTexture& texture) const {
        // A height of 0 means an encoded file (PNG, JPEG...) of mWidth bytes.
        if (texture.mHeight == 0) {
            return m_textureCache.load({reinterpret_cast<const unsigned char*>(texture.pcData), texture.mWidth});
        }

        const std::size_t pixelCount = static_cast<std::size_t>(texture.mWidth) * texture.mHeight;
        std::vector<unsigned char> rgba;
        rgba.reserve(pixelCount * Image::kBytesPerPixel);
        for (std::size_t i = 0; i < pixelCount; ++i) {
            const aiTexel& texel = texture.pcData[i];
            rgba.insert(rgba.end(), {texel.r, texel.g, texel.b, texel.a});
        }
        return compress(
            Image::fromPixels(static_cast<int>(texture.mWidth), static_cast<int>(texture.mHeight), rgba.data()));
    }

    CompressedImage loadExternal(std::string name) const {
        std::replace(name.begin(), name.end(), '\\', '/');
        const fs::path path(name);
        const fs::path candidates[] = {
            m_directory / path,
            m_directory / path.filename(),
            m_directory / ".." / "textures" / path.filename(),
        };
        for (const fs::path& candidate : candidates) {
            std::ifstream file(candidate, std::ios::binary);
            const std::vector<unsigned char> contents((std::istreambuf_iterator<char>(file)),
                                                      std::istreambuf_iterator<char>());
            if (contents.empty()) continue;
            if (CompressedImage image = m_textureCache.load(contents)) return image;
        }
        return {};
    }

    AnimationClip convertClip(const aiAnimation& animation, unsigned int index) const {
        AnimationClip clip;
        clip.name = clipName(animation, index);
        clip.durationTicks = static_cast<float>(animation.mDuration);
        clip.ticksPerSecond =
            animation.mTicksPerSecond > 0.0 ? static_cast<float>(animation.mTicksPerSecond) : kFallbackTicksPerSecond;
        clip.channelOfNode.assign(m_model.skeleton.nodes.size(), -1);

        for (unsigned int i = 0; i < animation.mNumChannels; ++i) {
            const aiNodeAnim& source = *animation.mChannels[i];
            const auto node = m_nodeByName.find(source.mNodeName.C_Str());
            if (node == m_nodeByName.end()) continue;

            clip.channelOfNode[node->second] = static_cast<int>(clip.channels.size());
            clip.channels.push_back(convertChannel(source));
        }
        return clip;
    }

    static AnimationChannel convertChannel(const aiNodeAnim& source) {
        AnimationChannel channel;
        channel.positions = convertKeys<glm::vec3>(source.mPositionKeys, source.mNumPositionKeys);
        channel.rotations = convertKeys<glm::quat>(source.mRotationKeys, source.mNumRotationKeys);
        channel.scales = convertKeys<glm::vec3>(source.mScalingKeys, source.mNumScalingKeys);
        return channel;
    }

    template <typename T, typename AssimpKey>
    static std::vector<Keyframe<T>> convertKeys(const AssimpKey* keys, unsigned int count) {
        std::vector<Keyframe<T>> converted;
        converted.reserve(count);
        for (unsigned int i = 0; i < count; ++i) {
            converted.push_back({static_cast<float>(keys[i].mTime), toGlm(keys[i].mValue)});
        }
        return converted;
    }

    const aiScene& m_scene;
    fs::path m_directory;
    TextureCache& m_textureCache;
    Model m_model;
    std::unordered_map<std::string, int> m_nodeByName;
    std::unordered_map<std::string, int> m_imageByPath; // -1 if it could not be loaded
};

} // namespace

Model loadModel(const fs::path& path) {
    std::cout << "Loading " << path.string() << "..." << std::endl;

    Assimp::Importer importer;
    const aiScene* scene = importer.ReadFile(path.string(),
        aiProcess_Triangulate |
        aiProcess_FlipUVs |
        aiProcess_GenSmoothNormals |
        aiProcess_CalcTangentSpace |
        aiProcess_LimitBoneWeights |      // keeps the 4 strongest bones per vertex
        aiProcess_JoinIdenticalVertices | // share vertices between triangles...
        aiProcess_ImproveCacheLocality);  // ...and order them for the GPU's vertex cache

    if (!scene || !scene->mRootNode) {
        throw std::runtime_error("Cannot load model " + path.string() + ": " + importer.GetErrorString());
    }
    if (!scene->HasMeshes()) {
        throw std::runtime_error("Model " + path.string() + " contains no meshes");
    }

    TextureCache textureCache(textureCacheDirectory());
    Model model = SceneConverter(*scene, path.parent_path(), textureCache).convert();
    if (textureCache.compressedCount() > 0) {
        std::cout << "Compressed " << textureCache.compressedCount() << " textures for faster loading next time"
                  << std::endl;
    }
    std::cout << "Loaded " << model.geometry.meshes.size() << " meshes, " << model.skeleton.boneOffsets.size()
              << " bones and " << model.clips.size() << " animations" << std::endl;
    return model;
}

} // namespace skele
