# Research illustration: model sources

These adapted models are a decorative human–robot illustration, not a recording
of an experiment or a claim that the depicted robot was used in the publications.
The texture-free GLB files retain the human skeleton and the robot’s rigid-link
joint hierarchy. Each has a six-second loop containing three continuous, gentle
hand waves without a resting interval. Browser interaction
rotates the complete 3D composition while the joints animate.

## Human — Quaternius

- Model: `Superhero_Male_FullBody`, Universal Base Characters **Standard**.
- Creator: Quaternius.
- [Official pack](https://quaternius.com/packs/universalbasecharacters.html)
  and [creator's download page](https://quaternius.itch.io/universal-base-characters).
- Exact archive: `Universal Base Characters[Standard].zip`, version 2025-12-16,
  downloaded from the creator on 2026-12-09.
- This release includes **CC0 1.0 Universal**. Its original notice is retained in
  [model-licenses/QUATERNIUS-HUMAN.txt](model-licenses/QUATERNIUS-HUMAN.txt).
  This is the selected release's license, not an assumption about other packs.
- Archive SHA-256: `fdbf1804c90dfc1ea03e992bff7da2dfd1a79318e13270a660180f9308455f40`.
- Adaptation: retain the 65-bone skin, merge the body/eyes/brows, remove textures,
  UVs and vertex colors, and author a right-hand wave with gentle torso/head motion.
  Exported with Blender 5.3.1. The hand stays beside the head; loop endpoints match.
- `human.glb`: 532,120 bytes; 14,318 triangles; one skinned mesh and 65 bones.
  `HumanWave` is a six-second clip with nine rotation tracks.
- SHA-256: `0b9d6bc8742dd5ff9b8372fe038ff849ba47aaa598194c7e713eee8b1f14c33c`.

## Robot — Unitree G1 / MuJoCo Menagerie

- [Pinned source model](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/unitree_g1).
- The [model-specific README](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/unitree_g1/README.md#license)
  and license identify this model as **BSD-3-Clause**, copyright Unitree Robotics.
- The complete required copyright, terms and disclaimer are retained in
  [model-licenses/UNITREE-G1.txt](model-licenses/UNITREE-G1.txt).
- Adaptation: retain the MJCF link hierarchy and joint pivots, omit the wordmark,
  simplify visual meshes, repair normals and author a left-arm greeting. The hand
  stays beside the head and the six-second loop endpoints match. This is a visual
  animation, not a simulated or physically validated robot trajectory.
- `unitree-g1.glb`: 376,064 bytes; 18,581 triangles; 34 rigid meshes, 65 nodes.
  `Greeting` has six rotation tracks; there are no textures or external resources.
- `mesh.extras.exteriorTriangles[primitive]` stores a base64, LSB-first eligibility
  bitmask for surface-point sampling (1 = keep). Per-link visibility rays exclude
  buried CAD faces while preserving surfaces exposed by joint movement. 16,261 of
  18,581 triangles remain eligible. The mask leaves geometry and rig data
  unchanged; a 50,000-sample audit retained all observed visible probes.
- SHA-256: `eacdc7c129d6176117fb9f9938f8ec6cfa786ebfd5f514ad003a214b25d16b75`.

Both meshes use Y-up, face +Z, and have their feet at Y=0. Relative sizes are
adjusted for the illustration; they are not physical measurements.

The continuous-wave update replaces only the waving-arm rotation samples with an
ungated two-second sinusoidal motion. It preserves the initial poses, slow body
motion, mesh geometry, skin bindings and G1 exterior masks.

Visible geometry consists only of round surface points, sampled by area with a
shared minimum spacing to reduce clumping. Both figures use 2,900 samples per
normalized unit of eligible surface area, so G1’s larger surface receives more
points rather than becoming sparser than the human. Skin weights are interpolated at the
human’s sample positions; rigid points inherit the robot links’ transforms. An
invisible depth pass hides far-side points. Reduced motion freezes the greeting;
offscreen or hidden pages stop rendering. The canvas uses native display density
up to 4× with crisp one-CSS-pixel dots. Hover displacement operates after skinning
in view space and relaxes when the cursor leaves; it does not alter the joint clips.

The renderer uses Three.js 0.180.0 under the MIT license, retained at
`/assets/js/three.LICENSE.txt`.
