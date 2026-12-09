# Research illustration: model sources

These adapted models are a decorative human–robot illustration, not a recording
of an experiment or a claim that the depicted robot was used in the publications.
Both poses are baked into compact, texture-free GLB meshes. Original rigs are used
only during preparation; browser interaction rotates the complete 3D composition.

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
- Adaptation: pose the 65-bone rig, turn the head toward the robot, raise one
  forearm, bake transforms and skinning, remove textures, UVs and vertex colors,
  and merge the body/eyes/brows. Exported with Blender 5.3.1.
- `human.glb`: 290,676 bytes; 14,318 triangles; one mesh, positions and normals.

## Robot — Unitree G1 / MuJoCo Menagerie

- [Pinned source model](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/unitree_g1).
- The [model-specific README](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/unitree_g1/README.md#license)
  and license identify this model as **BSD-3-Clause**, copyright Unitree Robotics.
- The complete required copyright, terms and disclaimer are retained in
  [model-licenses/UNITREE-G1.txt](model-licenses/UNITREE-G1.txt).
- Adaptation: apply the supplied standing pose and MJCF body transforms, omit
  the wordmark, simplify visual meshes, repair degenerate faces/normals and merge
  into `body` and `joints` material groups. No physics or animation is run on the site.
- `unitree-g1.glb`: 340,940 bytes; 19,025 triangles; two meshes, no textures.

Both meshes use Y-up, face +Z, and have their feet at Y=0. Relative sizes are
adjusted for the illustration; they are not physical measurements.

The renderer uses Three.js 0.180.0 under the MIT license, retained at
`/assets/js/three.LICENSE.txt`.
