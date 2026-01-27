//
//  Model.swift
//  MetalRaytracing
//
//  Created by Jaap Wijnen on 21/11/2021.
//

import MetalKit
import ModelIO

class Model {
    var meshes: [Mesh]
    var skeleton: Skeleton?
    var animation: AnimationClip?
    
    // Animation state
    var currentTime: TimeInterval = 0
    var worldTransform: matrix_float4x4 = matrix_identity_float4x4
    
    // Skinning state
    var jointMatrices: [matrix_float4x4] = []
    
    init(name: String, position: SIMD3<Float>, rotation: SIMD3<Float> = [0, 0, 0], scale: Float, on device: MTLDevice) {
        let rotationMatrix = matrix_float4x4.rotate(rotation)
        let scaleMatrix = matrix_float4x4.scale(scale)
        let translationMatrix = matrix_float4x4.translate(position)
        self.worldTransform = translationMatrix * rotationMatrix * scaleMatrix
        
        let allocator = MTKMeshBufferAllocator(device: device)
        
        // Try loading USDZ first, then OBJ
        var assetURL = Bundle.main.url(forResource: "AssetResources/\(name)", withExtension: "usdz")
        let isUSDZ = assetURL != nil
        if assetURL == nil {
            assetURL = Bundle.main.url(forResource: "AssetResources/\(name)", withExtension: "obj")
        }
        guard let url = assetURL else {
            fatalError("Model \(name) not found")
        }
        
        // For OBJ files, use the vertex descriptor at load time (original behavior)
        // For USDZ files, load without descriptor first, then apply later
        let asset: MDLAsset
        if isUSDZ {
            asset = MDLAsset(url: url, vertexDescriptor: nil, bufferAllocator: allocator)
        } else {
            // OBJ: Use original loading method with vertex descriptor
            asset = MDLAsset(url: url, vertexDescriptor: Model.vertexDescriptor, bufferAllocator: allocator)
        }
        asset.loadTextures()
        
        // Initialize properties
        self.meshes = []
        self.jointMatrices = []
        
        if isUSDZ {
            // USDZ: Complex loading with skeleton/animation support
            let descriptor = Model.vertexDescriptor
            
            // Traverse to find skeleton and animation
            var foundSkeleton: MDLSkeleton?
            var foundAnimation: MDLPackedJointAnimation?
            
            func traverseAndFind(_ object: MDLObject) {
                if let skeleton = object as? MDLSkeleton {
                    foundSkeleton = skeleton
                }
                if let animation = object as? MDLPackedJointAnimation {
                    foundAnimation = animation
                }
                if let mesh = object as? MDLMesh {
                    if let bind = mesh.components.first(where: { $0 is MDLAnimationBindComponent }) as? MDLAnimationBindComponent {
                        if foundSkeleton == nil { foundSkeleton = bind.skeleton }
                        if foundAnimation == nil { foundAnimation = bind.jointAnimation as? MDLPackedJointAnimation }
                    }
                }
                for child in object.children.objects {
                    traverseAndFind(child)
                }
            }
            for i in 0..<asset.count {
                traverseAndFind(asset.object(at: i))
            }
            if foundAnimation == nil {
                for obj in asset.animations.objects {
                    if let anim = obj as? MDLPackedJointAnimation {
                        foundAnimation = anim
                        break
                    }
                }
            }
            
            // Initialize Skeleton
            if let mdlSkeleton = foundSkeleton {
                self.skeleton = Skeleton(from: mdlSkeleton)
            }
            
            // Initialize Animation
            if let mdlAnim = foundAnimation {
                self.animation = AnimationClip(from: mdlAnim)
            }
            
            // Helper to collect meshes (USDZ)
            func traverseAndCreateMesh(_ object: MDLObject) {
                if let mdlMesh = object as? MDLMesh {
                    if mdlMesh.vertexAttributeData(forAttributeNamed: MDLVertexAttributeNormal) == nil {
                        mdlMesh.addNormals(withAttributeNamed: MDLVertexAttributeNormal, creaseThreshold: 0.0)
                    }
                    if mdlMesh.vertexAttributeData(forAttributeNamed: MDLVertexAttributeTangent) == nil &&
                       mdlMesh.vertexAttributeData(forAttributeNamed: MDLVertexAttributeTextureCoordinate) != nil {
                        mdlMesh.addTangentBasis(forTextureCoordinateAttributeNamed: MDLVertexAttributeTextureCoordinate,
                                                normalAttributeNamed: MDLVertexAttributeNormal,
                                                tangentAttributeNamed: MDLVertexAttributeTangent)
                    }
                    
                    mdlMesh.vertexDescriptor = descriptor
                    
                    let mtkMesh = try! MTKMesh(mesh: mdlMesh, device: device)
                    
                    var meshSkeletonIdentifier: String? = nil
                    if let _ = mdlMesh.components.first(where: { $0 is MDLAnimationBindComponent }) as? MDLAnimationBindComponent {
                        meshSkeletonIdentifier = foundSkeleton?.name
                    }
                    
                    let mesh = Mesh(modelName: name, mdlMesh: mdlMesh, mtkMesh: mtkMesh, transform: self.worldTransform, hasSkinning: meshSkeletonIdentifier != nil, on: device)
                    self.meshes.append(mesh)
                }
                for child in object.children.objects {
                    traverseAndCreateMesh(child)
                }
            }
            for i in 0..<asset.count {
                traverseAndCreateMesh(asset.object(at: i))
            }
            
            update(deltaTime: 0)
        } else {
            // OBJ: Simple loading (original behavior)
            let mdlMeshes = asset.childObjects(of: MDLMesh.self) as! [MDLMesh]
            
            self.meshes = mdlMeshes.map { mdlMesh -> Mesh in
                let mtkMesh = try! MTKMesh(mesh: mdlMesh, device: device)
                return Mesh(modelName: name, mdlMesh: mdlMesh, mtkMesh: mtkMesh, position: position, rotation: rotation, scale: scale, on: device)
            }
        }
    }
    
    func update(deltaTime: TimeInterval) {
        // Update animation time
        if let animation = animation {
            let duration = animation.duration
            if duration > 0 {
                currentTime += deltaTime
                currentTime = fmod(currentTime, duration)
            }
        }
        
        guard let skeleton = skeleton else { return }
        
        // Compute local transforms
        var localTransforms = skeleton.restTransforms
        
        if let animation = animation {
            let (translations, rotations, scales) = animation.sample(at: currentTime)
            
            for i in 0..<min(localTransforms.count, translations.count) {
                 localTransforms[i] = matrix4x4_trs(translation: translations[i], rotation: rotations[i], scale: scales[i])
            }
        }
        
        // Compute global transforms
        let globalTransforms = skeleton.computeGlobalTransforms(localTransforms: localTransforms)
        
        // Compute skinning matrices (Global * InverseBind)
        jointMatrices = zip(globalTransforms, skeleton.inverseBindTransforms).map { $0 * $1 }
    }
    
    static var vertexDescriptor: MDLVertexDescriptor = {
        let vertexDescriptor = MDLVertexDescriptor()
        vertexDescriptor.attributes[0] =
        MDLVertexAttribute(name: MDLVertexAttributePosition,
                           format: .float3,
                           offset: 0, bufferIndex: 0)
        vertexDescriptor.attributes[1] =
        MDLVertexAttribute(name: MDLVertexAttributeNormal,
                           format: .float3,
                           offset: 0, bufferIndex: 1)
        
        // Add Skinning Attributes
        vertexDescriptor.attributes[2] =
        MDLVertexAttribute(name: MDLVertexAttributeJointIndices,
                           format: .uShort4,
                           offset: 0, bufferIndex: 2)
        vertexDescriptor.attributes[3] =
        MDLVertexAttribute(name: MDLVertexAttributeJointWeights,
                           format: .float4,
                           offset: 0, bufferIndex: 3)
        
        vertexDescriptor.layouts[0] = MDLVertexBufferLayout(stride: MemoryLayout<SIMD3<Float>>.stride)
        vertexDescriptor.layouts[1] = MDLVertexBufferLayout(stride: MemoryLayout<SIMD3<Float>>.stride)
        vertexDescriptor.layouts[2] = MDLVertexBufferLayout(stride: MemoryLayout<UInt16>.stride * 4)
        vertexDescriptor.layouts[3] = MDLVertexBufferLayout(stride: MemoryLayout<Float>.stride * 4)
        return vertexDescriptor
    }()
}

// MARK: - Helper Classes

class Skeleton {
    let jointPaths: [String]
    let parentIndices: [Int]
    let restTransforms: [matrix_float4x4]
    let inverseBindTransforms: [matrix_float4x4]
    
    init(from mdlSkeleton: MDLSkeleton) {
        // Build parent indices from paths
        let paths = mdlSkeleton.jointPaths
        self.jointPaths = paths
        
        self.parentIndices = paths.map { path in
            let components = path.split(separator: "/")
            if components.count > 1 {
                let parentPath = components.dropLast().joined(separator: "/")
                return paths.firstIndex(where: { $0.hasSuffix(parentPath) }) ?? -1 // Simplified matching
            }
            return -1
        }
        
        if let binds = mdlSkeleton.jointBindTransforms.float4x4Array as? [matrix_float4x4] {
             self.inverseBindTransforms = binds.map { $0.inverse }
        } else {
             self.inverseBindTransforms = Array(repeating: matrix_identity_float4x4, count: jointPaths.count)
        }
        
        if let rests = mdlSkeleton.jointRestTransforms.float4x4Array as? [matrix_float4x4] { // Cast to ensure type match
            self.restTransforms = rests
        } else {
            self.restTransforms = Array(repeating: matrix_identity_float4x4, count: jointPaths.count)
        }
    }
    
    func computeGlobalTransforms(localTransforms: [matrix_float4x4]) -> [matrix_float4x4] {
        var globals = localTransforms
        for (i, parentIndex) in parentIndices.enumerated() {
            if parentIndex >= 0 && parentIndex < i { // Assumption: parents always come before children
                globals[i] = globals[parentIndex] * localTransforms[i]
            }
        }
        return globals
    }
}

class AnimationClip {
    let duration: TimeInterval
    let translations: MDLAnimatedVector3Array
    let rotations: MDLAnimatedQuaternionArray
    let scales: MDLAnimatedVector3Array
    
    init(from packed: MDLPackedJointAnimation) {
        self.translations = packed.translations
        self.rotations = packed.rotations
        self.scales = packed.scales
        
        let maxTime = max(translations.maximumTime, max(rotations.maximumTime, scales.maximumTime))
        let minTime = min(translations.minimumTime, min(rotations.minimumTime, scales.minimumTime))
        self.duration = maxTime - minTime
    }
    
    func sample(at time: TimeInterval) -> ([SIMD3<Float>], [simd_quatf], [SIMD3<Float>]) {
        let t = translations.float3Array(atTime: time)
        let r = rotations.floatQuaternionArray(atTime: time)
        let s = scales.float3Array(atTime: time)
        return (t, r, s)
    }
}

// MARK: - Math Helpers

func matrix4x4_trs(translation: SIMD3<Float>, rotation: simd_quatf, scale: SIMD3<Float>) -> matrix_float4x4 {
    let translationMatrix = matrix_float4x4.translate(translation)
    let rotationMatrix = matrix_float4x4(rotation)
    let scaleMatrix = matrix_float4x4.scale(scale)
    return translationMatrix * rotationMatrix * scaleMatrix
}

// Extensions moved to Utilities.swift or use existing ones
