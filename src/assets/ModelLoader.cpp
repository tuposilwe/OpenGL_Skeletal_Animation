#include "assets/ModelLoader.h"

#include <assimp/Importer.hpp>
#include <assimp/postprocess.h>
#include <assimp/scene.h>

#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cctype>
#include <future>
#include <iostream>
#include <memory>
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
    SceneConverter(const aiScene& scene, fs::path directory)
        : m_scene(scene), m_directory(std::move(directory)) {}

    Model convert() {
        loadTextures();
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
        converted.localTransform = toGlm(node.mTransformation);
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
        std::vector<Vertex> vertices = convertVertices(mesh);
        applyBoneWeights(mesh, vertices);

        std::vector<GLuint> indices;
        indices.reserve(mesh.mNumFaces * 3);
        for (unsigned int i = 0; i < mesh.mNumFaces; ++i) {
            const aiFace& face = mesh.mFaces[i];
            if (face.mNumIndices != 3) continue; // stray points and lines
            indices.insert(indices.end(), face.mIndices, face.mIndices + 3);
        }

        m_model.meshes.emplace_back(vertices, indices, convertMaterial(*m_scene.mMaterials[mesh.mMaterialIndex]));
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

    // Decoding dominates loading time, so it runs on all cores. Uploads stay on
    // this thread, which owns the OpenGL context. Working in batches limits both
    // the number of threads and the decoded pixels held in memory.
    void loadTextures() {
        for (unsigned int i = 0; i < m_scene.mNumMaterials; ++i) {
            for (const aiTextureType type : {aiTextureType_DIFFUSE, aiTextureType_NORMALS, aiTextureType_HEIGHT,
                                             aiTextureType_SPECULAR}) {
                const std::string path = texturePath(*m_scene.mMaterials[i], type);
                if (!path.empty()) m_textures.emplace(path, nullptr);
            }
        }

        const std::size_t batchSize = std::max(1u, std::thread::hardware_concurrency());
        for (auto next = m_textures.begin(); next != m_textures.end();) {
            std::vector<std::pair<std::shared_ptr<Texture>*, std::future<Image>>> batch;
            for (; next != m_textures.end() && batch.size() < batchSize; ++next) {
                const std::string& path = next->first;
                const aiTexture* embedded = findEmbeddedTexture(path);
                if (embedded && embedded->mHeight > 0) {
                    // Stored as raw pixels, nothing to decode.
                    next->second = std::make_shared<Texture>(static_cast<int>(embedded->mWidth),
                                                             static_cast<int>(embedded->mHeight), GL_BGRA,
                                                             embedded->pcData);
                    continue;
                }
                batch.emplace_back(&next->second, std::async(std::launch::async, [this, embedded, &path] {
                    return embedded ? decodeEmbedded(*embedded) : loadExternal(path);
                }));
            }
            for (auto& [texture, pending] : batch) {
                if (const Image image = pending.get()) *texture = std::make_shared<Texture>(image);
            }
        }

        for (const auto& [path, texture] : m_textures) {
            if (!texture) std::cerr << "Warning: cannot load texture " << path << '\n';
        }
    }

    Material convertMaterial(const aiMaterial& source) const {
        Material material;
        material.diffuse = findTexture(source, aiTextureType_DIFFUSE);
        material.normal = findTexture(source, aiTextureType_NORMALS);
        // Some exporters store normal maps in the height slot.
        if (!material.normal) material.normal = findTexture(source, aiTextureType_HEIGHT);
        material.specular = findTexture(source, aiTextureType_SPECULAR);
        return material;
    }

    std::shared_ptr<Texture> findTexture(const aiMaterial& material, aiTextureType type) const {
        const auto found = m_textures.find(texturePath(material, type));
        return found == m_textures.end() ? nullptr : found->second;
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

    // For encoded files (PNG, JPEG...), mWidth is the size in bytes.
    static Image decodeEmbedded(const aiTexture& texture) {
        return Image::fromEncodedMemory(reinterpret_cast<const unsigned char*>(texture.pcData), texture.mWidth);
    }

    Image loadExternal(std::string name) const {
        std::replace(name.begin(), name.end(), '\\', '/');
        const fs::path path(name);
        const fs::path candidates[] = {
            m_directory / path,
            m_directory / path.filename(),
            m_directory / ".." / "textures" / path.filename(),
        };
        for (const fs::path& candidate : candidates) {
            if (Image image = Image::fromFile(candidate)) return image;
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
    Model m_model;
    std::unordered_map<std::string, int> m_nodeByName;
    std::unordered_map<std::string, std::shared_ptr<Texture>> m_textures;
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

    Model model = SceneConverter(*scene, path.parent_path()).convert();
    std::cout << "Loaded " << model.meshes.size() << " meshes, " << model.skeleton.boneOffsets.size()
              << " bones and " << model.clips.size() << " animations" << std::endl;
    return model;
}

} // namespace skele
