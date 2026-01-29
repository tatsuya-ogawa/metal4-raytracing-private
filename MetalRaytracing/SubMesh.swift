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
    let uvBuffer: MTLBuffer?
    let baseColorTexture: MTLTexture
    
    let mask: Int32
    
    var resources: [MTLResource] {
        var res: [MTLResource] = [normalBuffer, indexBuffer, materialBuffer]
        if let uvBuffer = uvBuffer {
            res.append(uvBuffer)
        } else {
            // Fill the slot with a dummy buffer (reuse normalBuffer) to maintain index alignment for shader
            res.append(normalBuffer)
        }
        res.append(baseColorTexture)
        return res
    }
    
    init(modelName: String, mdlSubmesh: MDLSubmesh, mtkSubmesh: MTKSubmesh, normalBuffer: MTLBuffer, uvBuffer: MTLBuffer?, mask: Int32, on device: MTLDevice) {
        self.mtkSubmesh = mtkSubmesh
        self.material = Material(material: mdlSubmesh.material)
        self.normalBuffer = normalBuffer
        self.uvBuffer = uvBuffer
        self.normalBuffer.label = "\(modelName) Normals"
        if let uvBuffer = uvBuffer {
            uvBuffer.label = "\(modelName) UVs"
        }
        
        // Load Texture
        let textureLoader = MTKTextureLoader(device: device)
        var texture: MTLTexture? = nil
        if let material = mdlSubmesh.material,
           let baseColorProperty = material.property(with: .baseColor) {
            let options: [MTKTextureLoader.Option : Any] = [
                .generateMipmaps: true,
                .textureUsage: MTLTextureUsage.shaderRead.rawValue,
                .textureStorageMode: MTLStorageMode.private.rawValue
            ]

            if baseColorProperty.type == .string || baseColorProperty.type == .URL,
               let source = baseColorProperty.urlValue ?? (baseColorProperty.stringValue != nil ? URL(string: baseColorProperty.stringValue!) : nil) {
                do {
                    texture = try textureLoader.newTexture(URL: source, options: options)
                    self.material.hasTexture = true
                    self.material.baseColor = SIMD3<Float>(repeating: 1.0)
                } catch {
                    print("Failed to load texture for \(modelName): \(error)")
                    // Fallback attempt: check bundle resources if the URL seems relative
                    let filename = source.lastPathComponent
                    if let bundleURL = Bundle.main.url(forResource: "AssetResources/\(filename)", withExtension: nil) {
                        if let loadedTex = try? textureLoader.newTexture(URL: bundleURL, options: options) {
                            texture = loadedTex
                            self.material.hasTexture = true
                            self.material.baseColor = SIMD3<Float>(repeating: 1.0)
                        }
                    }
                }
            } else if baseColorProperty.type == .texture,
                      let sampler = baseColorProperty.textureSamplerValue,
                      let mdlTexture = sampler.texture {
                do {
                    texture = try textureLoader.newTexture(texture: mdlTexture, options: options)
                    self.material.hasTexture = true
                    self.material.baseColor = SIMD3<Float>(repeating: 1.0)
                } catch {
                    print("Failed to load MDL texture for \(modelName): \(error)")
                }
            }
        }
        
        // Fallback to white texture if no texture found or loading failed
        if texture == nil {
             let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false)
             descriptor.usage = .shaderRead
             if let whiteTex = device.makeTexture(descriptor: descriptor) {
                 var white: UInt32 = 0xFFFFFFFF
                 whiteTex.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &white, bytesPerRow: 4)
                 texture = whiteTex
             } else {
                 fatalError("Failed to create dummy white texture")
             }
        }
        
        self.baseColorTexture = texture!
        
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
        self.hasTexture = false
        if let baseColor = material?.property(with: .baseColor), baseColor.type == .float3 {
            self.baseColor = baseColor.float3Value
        }else if let baseColor = material?.property(with: .baseColor), baseColor.type == .texture {
            // fallback
            self.baseColor = SIMD3<Float>(repeating:1.0)
        }
        if let emission = material?.property(with: .emission), emission.type == .float3 {
            self.emission = emission.float3Value
        }
        if let specular = material?.property(with: .specular), specular.type == .float3 {
            self.specular = specular.float3Value
        }
        if let specularExponent = material?.property(with: .specularExponent), specularExponent.type == .float3 {
            self.specularExponent = specularExponent.floatValue
        }
        if let refractionIndex = material?.property(with: .materialIndexOfRefraction), refractionIndex.type == .float {
            self.refractionIndex = refractionIndex.floatValue
        }
    }
}
