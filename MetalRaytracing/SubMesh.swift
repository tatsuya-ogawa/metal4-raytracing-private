//
//  SubMesh.swift
//  MetalRaytracing
//
//  Created by Jaap Wijnen on 21/11/2021.
//

import MetalKit

class Submesh {
    let mtkSubmesh: MTKSubmesh
    var material: Material
    
    let normalBuffer: MTLBuffer
    let indexBuffer: MTLBuffer
    let materialBuffer: MTLBuffer
    let mask: Int32
    
    var resources: [MTLResource] {
        [normalBuffer, indexBuffer, materialBuffer]
    }
    
    init(modelName: String, mdlSubmesh: MDLSubmesh, mtkSubmesh: MTKSubmesh, normalBuffer: MTLBuffer, mask: Int32, on device: MTLDevice) {
        self.mtkSubmesh = mtkSubmesh
        self.material = Material(material: mdlSubmesh.material)
        self.normalBuffer = normalBuffer
        self.normalBuffer.label = "\(modelName) Normals"
        
        // Fix: Convert 16-bit indices to 32-bit to match Shader's `int* indices`
        let originalIndexBuffer = mtkSubmesh.indexBuffer.buffer
        let indexCount = mtkSubmesh.indexCount
        
        if mtkSubmesh.indexType == .uint16 {
            let indexLength = indexCount * MemoryLayout<UInt32>.stride
            guard let newIndexBuffer = device.makeBuffer(length: indexLength, options: .storageModeShared) else {
                fatalError("Failed to allocate 32-bit index buffer")
            }
            newIndexBuffer.label = "\(modelName) Indices (Converted 32-bit)"
            
            let sourcePtr = originalIndexBuffer.contents().advanced(by: mtkSubmesh.indexBuffer.offset).bindMemory(to: UInt16.self, capacity: indexCount)
            let destPtr = newIndexBuffer.contents().bindMemory(to: UInt32.self, capacity: indexCount)
            
            for i in 0..<indexCount {
                destPtr[i] = UInt32(sourcePtr[i])
            }
            
            self.indexBuffer = newIndexBuffer
        } else {
            self.indexBuffer = originalIndexBuffer
            self.indexBuffer.label = "\(modelName) Indices"
        }
        
        self.materialBuffer = device.makeBuffer(bytes: &self.material, length: MemoryLayout<Material>.stride, options: CommonStorageMode.options)!
        self.materialBuffer.label = "\(modelName) Material"
        self.mask = mask
    }
}

private extension Material {
    init(material: MDLMaterial?) {
        self.init()
        // Default to white so missing/texture-only materials don't render black.
        self.baseColor = SIMD3<Float>(repeating: 1.0)

        if let baseColor = material?.property(with: .baseColor),
           let color = baseColor.asFloat3() {
            self.baseColor = color
        } else if let baseColor = material?.property(with: .baseColor),
                  baseColor.type == .texture {
            self.baseColor = SIMD3<Float>(repeating: 1.0)
        }

        if let emission = material?.property(with: .emission),
           let color = emission.asFloat3() {
            self.emission = color
        }

        if let specular = material?.property(with: .specular),
           let color = specular.asFloat3() {
            self.specular = color
        }

        if let specularExponent = material?.property(with: .specularExponent),
           specularExponent.type == .float {
            self.specularExponent = specularExponent.floatValue
        }

        if let refractionIndex = material?.property(with: .materialIndexOfRefraction),
           refractionIndex.type == .float {
            self.refractionIndex = refractionIndex.floatValue
        }
    }
}

private extension MDLMaterialProperty {
    func asFloat3() -> SIMD3<Float>? {
        switch type {
        case .float3:
            return float3Value
        case .float4:
            let v = float4Value
            return SIMD3<Float>(v.x, v.y, v.z)
        case .float:
            let v = floatValue
            return SIMD3<Float>(repeating: v)
        case .color:
            guard let cgColor = color,
                  let components = cgColor.components,
                  !components.isEmpty else {
                return nil
            }
            let count = components.count
            if count >= 3 {
                return SIMD3<Float>(Float(components[0]),
                                    Float(components[1]),
                                    Float(components[2]))
            } else {
                let v = Float(components[0])
                return SIMD3<Float>(repeating: v)
            }
        default:
            return nil
        }
    }
}
