# Current normal-handling state (verified from repo)

## Where checked
- `MetalRaytracing/Raytracing.metal`
- `MetalRaytracing/Renderer.swift`

## Facts (current behavior)
- Surface normal is read from vertex normals via `interpolateVertexAttribute(...)`.
- The normal transform uses **transpose(objectToWorld3x3)**, not inverse-transpose.
- If the transformed normal length is near zero (`< 1e-4`), it falls back to `-ray.direction`.
- If `dot(worldNormal, ray.direction) > 0`, the normal is flipped to face the camera/ray.
- Debug toggles exist (`debugForceUnlit`, `debugShowBaseColor`) but are **both false** in `Renderer.swift` right now.

## Implication
- Any "forced normal correction" currently consists of **transpose-only transform + normalization + view-facing flip + zero-length fallback**.
