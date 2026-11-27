# Origin Prompt

This is the original prompt that started the `video2world` project, preserved verbatim.

---

# **A Universal Video-to-Geometry Pipeline: Reconstructing Reality as Procedural 3D**

I think there's a genuinely interesting engineering concept here, particularly if we frame it as more than a video-to-mesh converter.

**What if we could ingest any conventional video and reconstruct its observable world as a procedurally generated, temporally coherent 3D polygon environment, rendered in Three.js?**

Essentially, we're building a translation pipeline:

**1. Source video**

MP4 · MOV · WebM · image sequences

**2. Visual perception**

Objects · depth · segmentation · motion · camera

**3. Spatial and temporal representation**

Scene graph · geometry · trajectories · object identity

**4. Procedural reconstruction**

Meshes · primitives · materials · textures · animation

**5. Three.js environment**

Interactive, navigable, editable 3D scene

The important distinction is that we're not simply converting pixels into polygons.

We're attempting to infer the underlying spatial structure that could have generated those pixels.

That changes the engineering problem considerably.

## **1. The central engineering challenge: pixels are not geometry**

A video contains several different types of information that must be disentangled.

| Information | What we need to infer                                        |
| ----------- | ------------------------------------------------------------ |
| Appearance  | Color, texture, lighting, materials                          |
| Geometry    | Shape, dimensions, surfaces, topology                        |
| Depth       | Distance from camera                                         |
| Motion      | Object movement and deformation                              |
| Identity    | Whether an object in frame 1 is the same object in frame 100 |
| Environment | Spatial relationships between objects                        |
| Camera      | Position, rotation, focal length, movement                   |

A single frame gives us appearance, but not necessarily depth or physical structure.

For example, consider a video of someone walking through a room.

A successful reconstruction should ideally identify:

- The room as a persistent spatial environment.
- The floor, walls, doors and furniture as separate geometric entities.
- The person as an independently tracked object.
- The person's body movement as a temporal sequence.
- The camera's movement independently of the person's movement.

The output should not be a collection of disconnected frame reconstructions. It should be a coherent world that persists across time.

This is where the project becomes considerably more interesting.

## **2. Proposed architecture: perception → world representation → procedural rendering**

I would separate the pipeline into six independent subsystems.

### **Layer A — Video ingestion and sampling**

Input:

- MP4, MOV, WebM.
- Arbitrary frame rates and resolutions.
- Single-camera or multi-camera footage.

Operations:

1. Decode video using FFmpeg.
2. Extract frames at adaptive intervals.
3. Detect scene cuts.
4. Estimate camera movement.
5. Identify keyframes.
6. Preserve timestamps.

An important optimization: don't reconstruct every frame independently.

Use keyframes for expensive geometric inference and intermediate frames for motion interpolation.

### **Layer B — Visual perception**

This is where computer vision models become the sensory system.

| Function               | Candidate technology     |
| ---------------------- | ------------------------ |
| Object segmentation    | SAM 2                    |
| Monocular depth        | Depth Anything           |
| Camera and 3D motion   | MonST3R                  |
| Point tracking         | TAPNext / TAPIR          |
| Feature extraction     | DINOv2                   |
| Optical flow           | RAFT                     |
| Camera pose estimation | COLMAP / visual odometry |

The goal is to produce structured observations rather than immediately generating meshes.

For each frame, we want something resembling:

```
FrameObservation(    timestamp=2.4,    camera_pose=...,    depth_map=...,    objects=[        {            "track_id": "object_001",            "class": "chair",            "mask": ...,            "depth": ...,            "motion": ...        }    ])
```

This intermediate representation is critical.

It allows us to replace individual models without redesigning the entire system.

### **Layer C — Spatial reconstruction**

Now we start converting observations into a persistent 3D world.

There are several complementary reconstruction approaches.

**1. Point clouds**

Represent observed surfaces as spatial samples. Excellent intermediate representation for geometry, but not directly suitable as a clean polygon environment.

**2. Gaussian splatting**

Reconstruct appearance and spatial structure using Gaussian primitives. Excellent for visual fidelity, but not equivalent to a conventional editable polygon mesh.

**3. Polygon meshes**

Reconstruct surfaces as vertices, edges and faces. Best suited for conventional Three.js environments, collision detection and editing.

**4. Procedural geometry**

Infer object categories and reconstruct them from parameterized geometry. A chair becomes a seat, backrest and legs rather than an arbitrary cloud of triangles.

My preference would be a hybrid.

Use point clouds and Gaussian representations as evidence-bearing intermediate structures, then create procedural meshes wherever the geometry can be inferred with sufficient confidence.

For example:

- A table becomes a procedural table.
- A wall becomes a plane or polygon surface.
- A tree becomes a trunk and branching structure.
- A human becomes a rigged articulated model.
- Uncertain foliage or complex surfaces can remain mesh approximations.

This is a much more powerful approach than forcing every pixel into a triangle.

### **Layer D — Temporal reconstruction**

This is arguably the most important subsystem.

A static 3D reconstruction is relatively straightforward compared with reconstructing a world that changes over time.

Consider a moving vehicle.

We need to distinguish:

1. The vehicle's persistent geometry.
2. Its position at time \\(t\\).
3. Its orientation at time \\(t\\).
4. Its internal articulation or deformation.
5. The camera's movement relative to the vehicle.

I would introduce a temporal scene graph:

```
WORLD
 ├── ENVIRONMENT
 │    ├── Ground
 │    ├── Buildings
 │    └── Vegetation
 │
 ├── OBJECTS
 │    ├── Vehicle_001
 │    ├── Person_001
 │    └── Person_002
 │
 └── TIMELINE
      ├── t0
      ├── t1
      ├── t2
      └── tn
```

Each object maintains a persistent identity, geometry reference and time-indexed state.

Mathematically, an object's transformation can be represented as:

\\[ T_i(t)= \begin{bmatrix} R_i(t)&p_i(t)\\\ 0&1 \end{bmatrix} \\]

Where:

- \\(R_i(t)\\) is its rotation.
- \\(p_i(t)\\) is its position.
- \\(T_i(t)\\) is its transformation matrix.

Three.js can interpolate these transformations to produce continuous animation.

For deformable objects, we need additional mechanisms such as skeletal animation, blend shapes or time-dependent vertex positions.

### **Layer E — Procedural mesh generation**

This is where the project gets its distinctive character.

Rather than generating a generic mesh, we generate geometry according to inferred object structure.

For example:

```
function createProceduralChair({
    width,
    height,
    depth,
    legThickness,
    material
}) {
    const group = new THREE.Group();

    // Seat
    const seat = new THREE.Mesh(
        new THREE.BoxGeometry(width, 0.12, depth),
        material
    );

    group.add(seat);

    // Backrest and legs generated parametrically.
    // Dimensions and positions inferred from reconstruction.

    return group;
}
```

The same principle applies to buildings, vehicles, furniture, vegetation and other recognizable objects.

The procedural generator should support several levels of reconstruction:

| Quality level | Representation                             |
| ------------- | ------------------------------------------ |
| L0            | Bounding boxes                             |
| L1            | Primitive geometry                         |
| L2            | Category-specific procedural meshes        |
| L3            | Detailed reconstructed meshes              |
| L4            | Textured, animated, high-fidelity geometry |

This gives us an adjustable fidelity-versus-computation tradeoff.

### **Layer F — Three.js renderer**

Three.js becomes the presentation and interaction layer.

It should expose:

- Orbit and free-camera navigation.
- Timeline scrubbing.
- Object selection.
- Wireframe and solid rendering.
- Geometry inspection.
- Material editing.
- Scene graph inspection.
- Export to GLTF/GLB.
- Optional physics and collision.

I'd also preserve the original video alongside the reconstruction.

That gives us a synchronized comparison mechanism: original pixels on one side, reconstructed geometry on the other.

## **3. The underlying data architecture**

I would avoid coupling the AI models directly to Three.js.

Instead, introduce a canonical intermediate representation: a **Scene Reconstruction Manifest**.

Something like:

```
{
  "scene_id": "scene_001",
  "coordinate_system": "world",
  "duration": 12.5,
  "objects": [
    {
      "id": "object_001",
      "type": "chair",
      "geometry": {
        "generator": "procedural_chair",
        "parameters": {
          "width": 0.5,
          "height": 0.9,
          "depth": 0.5
        }
      },
      "confidence": 0.87,
      "transform_track": [
        {
          "time": 0.0,
          "position": [1, 0, 2]
        },
        {
          "time": 1.0,
          "position": [1, 0, 2]
        }
      ]
    }
  ]
}
```

This becomes the contract between perception, reconstruction and rendering.

It also makes the architecture extensible:

- Replace SAM 2 without rewriting the renderer.
- Replace the mesh generator without changing video ingestion.
- Introduce a new depth model without rebuilding the temporal system.
- Render the same reconstruction in Three.js, Blender or a game engine.

In other words, the renderer is a consumer of the reconstructed world, not the authority on what the world contains.

That distinction is important.

## **4. The deeper opportunity: reconstruction as an epistemic problem**

I think there's an interesting connection here to your existing work on 4D video reconstruction and Knowledge Crystals.

The pipeline shouldn't simply produce a visually convincing scene. It should preserve the distinction between:

- What was directly observed.
- What was inferred.
- What was procedurally approximated.
- What remains unknown.

For example, suppose a person walks behind a building.

The system observes the person, loses visibility, and later observes them again.

It should not automatically assume that the person maintained a particular trajectory during the occlusion.

It should preserve the uncertainty.

I'd actually introduce an evidence layer into every reconstructed object:

```
ReconstructedEntity(    id="person_001",    observed_geometry=...,    inferred_geometry=...,    procedural_geometry=...,    temporal_observations=...,    confidence=...,    uncertainty_regions=...,    provenance=...)
```

This provides a way to distinguish visual plausibility from reconstruction accuracy.

**A beautiful rendering is not necessarily an accurate reconstruction.**

That principle could become one of the architectural foundations.

It also makes your existing MonST3R, SAM2, TAPNext++ and Gaussian-cache experiments directly relevant. Those components could form the initial perception and temporal reconstruction stack rather than requiring an entirely new research direction.

## **5. What I would actually build first**

I wouldn't attempt universal reconstruction immediately. I'd build a constrained pipeline that demonstrates the entire concept.



Recommended MVP

**Video → Low-poly 3D environment → Animated Three.js scene**



**MVP input:** A 10–20 second video of a relatively static environment with a moving subject.

**MVP output:** An interactive low-poly reconstruction with a synchronized timeline.

Suggested implementation:

| Component             | Technology                     |
| --------------------- | ------------------------------ |
| Video decoding        | FFmpeg                         |
| Frame sampling        | OpenCV                         |
| Segmentation          | SAM 2                          |
| Depth                 | Depth Anything                 |
| Camera reconstruction | MonST3R                        |
| Point tracking        | TAPNext++                      |
| Geometry processing   | Open3D                         |
| Mesh generation       | Python + procedural generators |
| Scene serialization   | JSON + GLTF                    |
| Browser rendering     | Three.js                       |
| Timeline              | Three.js animation system      |

### **Development milestones**

1. **M1 — Static scene reconstruction**

   Ingest a video and reconstruct one representative frame as a polygon environment.
2. **M2 — Object decomposition**

   Separate the environment into independently editable objects with persistent IDs.
3. **M3 — Temporal reconstruction**

   Track objects and reconstruct their motion across the video.
4. **M4 — Procedural abstraction**

   Replace suitable raw geometry with parameterized object generators.
5. **M5 — Interactive environment**

   Implement Three.js navigation, timeline scrubbing, object inspection and GLB export.
6. **M6 — Reconstruction validation**

   Compare rendered projections against original frames, measure geometric consistency and expose uncertainty.

## **6. Three possible product directions**

This architecture could support three different applications.

**A. Video-to-game-world**

Convert real-world footage into explorable low-poly environments. Useful for indie game development, level prototyping and environmental asset creation.

**B. Video-to-digital-twin**

Reconstruct physical environments for robotics, simulation, infrastructure inspection and spatial analysis.

**C. Video-to-procedural-art**

Turn ordinary video into stylized, configurable polygon art. Users could control polygon density, geometry abstraction, colors and animation.

## **7. My larger architectural hypothesis**

I'd go one step further.

Rather than thinking about this as a video conversion application, consider it a **Universal Visual-to-World Compiler**.

A compiler translates one representation into another while preserving meaningful structure.

Here:

\\[ \text{Pixels} \rightarrow \text{Observations} \rightarrow \text{Spatial Graph} \rightarrow \text{Geometry} \rightarrow \text{Simulation} \\]

The critical intermediate representation is the spatial-temporal scene graph.

It could eventually ingest more than video:

- Photographs.
- Live camera feeds.
- Drone footage.
- Multi-camera recordings.
- Screen recordings.
- Synthetic imagery.
- Sensor observations.

And it could output more than Three.js:

- GLTF/GLB assets.
- Blender scenes.
- Unity/Unreal environments.
- Robotics simulation environments.
- Spatial knowledge graphs.

The Three.js renderer would simply be the first target.

**One particularly interesting extension:** allow the user to change the abstraction level without reconstructing the source video.

For example, take the same reconstructed scene and render it as:

1. A point cloud.
2. A dense polygon mesh.
3. A low-poly environment.
4. A primitive-based scene.
5. A stylized game world.

The underlying spatial representation remains consistent.

That is a much more interesting capability than a one-off video-to-3D converter.

**My recommendation:** Build the Scene Reconstruction Manifest first, then the Three.js viewer, and finally connect the perception models.

That gives us a testable engineering foundation instead of a collection of AI models glued together.

The central research question becomes:

*Can we recover a persistent, editable, temporally coherent world representation from ordinary visual observations, while preserving the distinction between observed reality and inferred geometry?*

That's the part I'd be most interested in pursuing.
