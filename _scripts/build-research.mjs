import { readFile, writeFile } from 'node:fs/promises';
import { build } from 'esbuild';
import { AnimationMixer, Box3, Group, Matrix3, Vector3 } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { gzipSync } from 'three/addons/libs/fflate.module.js';
import { sequence, vertexIds, barycentric, differences, magic, maxJoints, fps } from '../assets/js/_surface.mjs';

const random = sequence(8217);
async function sampleModel(name, x, height, turn) {
  const file = await readFile('files/research/' + name + '.glb');
  const { scene, parser, animations } = await new GLTFLoader().parseAsync(file.buffer.slice(file.byteOffset, file.byteOffset + file.length), '');
  scene.updateMatrixWorld(true);
  const bounds = new Box3().setFromObject(scene);
  const scale = height / (bounds.max.y - bounds.min.y);
  scene.position.set(0, -bounds.min.y, -bounds.getCenter(new Vector3()).z);
  const root = new Group();
  root.position.set(x, -.98, 0);
  root.rotation.y = turn;
  root.scale.setScalar(scale);
  root.add(scene);
  root.updateMatrixWorld(true);

  // The shared grid keeps points on adjacent links from clustering.
  const faces = [], records = [];
  const a = new Vector3(), b = new Vector3(), c = new Vector3();
  let area = 0;
  scene.traverse(mesh => {
    if (!mesh.isMesh) return;
    const samples = [];
    records.push(samples);
    const { index, attributes: { position } } = mesh.geometry;
    const source = parser.associations.get(mesh);
    const mask = parser.json.meshes[source.meshes].extras?.exteriorTriangles?.[source.primitives || 0];
    const exterior = mask && Buffer.from(mask, 'base64');
    const size = (index?.count || position.count) / 3;
    if (size > 65536) throw new Error(name + ' needs wider triangle indices');
    for (let face = 0; face < size; face++) {
      if (exterior && !(exterior[face >> 3] & (1 << (face & 7)))) continue;
      const ids = vertexIds(mesh.geometry, face);
      a.fromBufferAttribute(position, ids[0]).applyMatrix4(mesh.matrixWorld);
      b.fromBufferAttribute(position, ids[1]).applyMatrix4(mesh.matrixWorld);
      c.fromBufferAttribute(position, ids[2]).applyMatrix4(mesh.matrixWorld);
      const weight = b.sub(a).cross(c.sub(a)).length() * .5;
      if (weight <= 1e-12) continue;
      area += weight;
      faces.push({ samples, mesh, face, ids, end: area });
    }
  });

  const target = Math.round(area * 2900);
  const spacing = Math.sqrt(area / target) * .67;
  const grid = new Map(), point = new Vector3();
  let count = 0;
  for (let attempt = 0; count < target && attempt < target * 35; attempt++) {
    const value = random() * area;
    let low = 0, high = faces.length - 1;
    while (low < high) {
      const mid = (low + high) >>> 1;
      if (faces[mid].end < value) low = mid + 1;
      else high = mid;
    }
    const { samples, mesh, face, ids } = faces[low];
    const weights = barycentric(random);
    point.set(0, 0, 0);
    for (let j = 0; j < 3; j++) point.addScaledVector(a.fromBufferAttribute(mesh.geometry.attributes.position, ids[j]), weights[j]);
    point.applyMatrix4(mesh.matrixWorld);
    const cell = point.toArray().map(value => Math.floor(value / spacing));
    let close = false;
    for (let x = -1; x <= 1 && !close; x++) for (let y = -1; y <= 1 && !close; y++) for (let z = -1; z <= 1 && !close; z++) {
      const bucket = grid.get([cell[0] + x, cell[1] + y, cell[2] + z].join());
      close = !!bucket?.some(other => other.distanceToSquared(point) < spacing * spacing);
    }
    if (close) continue;
    const key = cell.join();
    if (!grid.has(key)) grid.set(key, []);
    grid.get(key).push(point.clone());
    samples.push({ mesh, face, weights });
    count++;
  }

  // Center the artwork on its own axis. The browser controls the distance
  // between the actors as they approach each other.
  root.position.x = 0;
  root.updateMatrixWorld(true);
  return { name, scene, points: records.flat(), animation: animations[0] };
}

// Bake each joint relative to its rest pose at the greeting's 30 Hz rate.
// Links with the same motion share a matrix, even across separate meshes.
function bakeMotion(scene, animation) {
  const parts = new Map(), joints = [];
  scene.traverse(mesh => {
    if (!mesh.isMesh) return;
    const rest = mesh.matrixWorld.clone();
    const inverse = rest.clone().invert();
    const bones = mesh.isSkinnedMesh ? mesh.skeleton.bones : [mesh];
    const ids = bones.map((node, i) => {
      const local = mesh.isSkinnedMesh
        ? mesh.skeleton.boneInverses[i].clone().multiply(mesh.bindMatrix).multiply(inverse)
        : inverse;
      return joints.push({ node, local, data: [] }) - 1;
    });
    parts.set(mesh, { rest, normals: new Matrix3().getNormalMatrix(rest), ids });
  });
  const frames = Math.round(animation.duration * fps);
  const mixer = new AnimationMixer(scene);
  mixer.clipAction(animation).play();
  for (let frame = 0; frame < frames; frame++) {
    mixer.setTime(frame * animation.duration / frames);
    scene.updateMatrixWorld(true);
    for (const { node, local, data } of joints) {
      const values = node.matrixWorld.clone().multiply(local).elements;
      for (let i = 0; i < 16; i++) if (i % 4 !== 3) data.push(Math.round(values[i] * 8192));
    }
  }
  const tracks = new Map();
  const remap = joints.map(({ data }) => {
    const key = data.join(',');
    if (!tracks.has(key)) tracks.set(key, tracks.size);
    return tracks.get(key);
  });
  if (tracks.size > maxJoints) throw new Error('Too many joint matrices');
  const poses = new Int16Array(frames * tracks.size * 12);
  for (const [i, { data }] of joints.entries()) {
    for (let j = 0; j < data.length; j++) {
      if (Math.abs(data[j]) > 32767) throw new Error('Joint transform out of range');
      poses[(Math.floor(j / 12) * tracks.size + remap[i]) * 12 + j % 12] = data[j];
    }
  }
  for (const part of parts.values()) part.ids = part.ids.map(id => remap[id]);
  return { parts, poses, frames, joints: tracks.size };
}

async function pack({ name, scene, animation, points }, samples) {
  const { parts, poses, frames, joints } = bakeMotion(scene, animation);
  const count = points.length;
  let vertices = count;
  for (const mesh of parts.keys()) vertices += mesh.geometry.attributes.position.count;
  if (vertices > 65535) throw new Error('Vertex index overflow');

  // Points first, then the occluding triangle mesh. All attributes are
  // contiguous so WebGL can bind the decompressed buffer without unpacking.
  const position = new Int16Array(vertices * 3), normal = new Int8Array(count * 3);
  const bones = new Uint8Array(vertices * 4), weights = new Uint8Array(vertices * 4);
  const ids = new Uint16Array(count), triangles = [];
  const p = new Vector3(), n = new Vector3(), tmp = new Vector3();
  let vertex = 0;
  function add(mesh, indices, bary) {
    const { rest, normals, ids: jointIds } = parts.get(mesh);
    const attr = mesh.geometry.attributes;
    const influences = new Map();
    p.setScalar(0); n.setScalar(0);
    for (const [j, index] of indices.entries()) {
      p.addScaledVector(tmp.fromBufferAttribute(attr.position, index), bary[j]);
      if (vertex < count) n.addScaledVector(tmp.fromBufferAttribute(attr.normal, index), bary[j]);
      if (mesh.isSkinnedMesh) {
        for (let k = 0; k < 4; k++) {
          const joint = jointIds[attr.skinIndex.getComponent(index, k)];
          const weight = attr.skinWeight.getComponent(index, k) * bary[j];
          if (weight) influences.set(joint, (influences.get(joint) || 0) + weight);
        }
      } else influences.set(jointIds[0], 1);
    }
    p.applyMatrix4(rest);
    n.applyNormalMatrix(normals);
    for (let k = 0; k < 3; k++) {
      if (Math.abs(p.getComponent(k)) >= 2) throw new Error('Position out of range');
      position[vertex * 3 + k] = Math.round(p.getComponent(k) * 16384);
      if (vertex < count) normal[vertex * 3 + k] = Math.round(n.getComponent(k) * 127);
    }
    const top = [...influences].sort((a, b) => b[1] - a[1]).slice(0, 4);
    const total = top.reduce((sum, pair) => sum + pair[1], 0);
    let sum = 0;
    for (const [k, [id, weight]] of top.entries()) {
      bones[vertex * 4 + k] = id;
      sum += weights[vertex * 4 + k] = Math.round(255 * weight / total);
    }
    weights[vertex * 4] += 255 - sum;
    vertex++;
  }

  // Prefixes of the sorted samples give the exact phone and desktop grids.
  // In the steady state the GPU need not visit points outside that prefix.
  const order = Array.from(points.keys()).sort((a, b) => samples[a] - samples[b]);
  for (const i of order) {
    const { mesh, face, weights } = points[i];
    ids[vertex] = samples[i];
    add(mesh, vertexIds(mesh.geometry, face), weights);
  }
  for (const mesh of parts.keys()) {
    const { attributes, index } = mesh.geometry;
    const start = vertex;
    for (let i = 0; i < attributes.position.count; i++) add(mesh, [i], [1]);
    for (const i of index.array) triangles.push(start + i);
  }
  const header = new Uint32Array([magic, count, vertices, triangles.length, joints, frames]);
  const raw = Buffer.concat([header, differences(poses, joints * 12), position, bones, weights,
    differences(ids), differences(new Uint16Array(triangles)), normal]
    .map(array => Buffer.from(array.buffer)));
  const packed = gzipSync(raw, { level: 9, mtime: 0 });
  await writeFile('files/research/' + name + '.points.gz', packed);
  console.log(name, { count, vertices, joints, frames, bytes: packed.length });
}

const human = await sampleModel('human', -.51, 1.96, .08);
const robot = await sampleModel('unitree-g1', .53, 1.80, -.1);
const ids = Array.from({ length: human.points.length + robot.points.length }, (_, i) => i);
for (let i = ids.length - 1; i > 0; i--) {
  const j = Math.floor(random() * (i + 1));
  [ids[i], ids[j]] = [ids[j], ids[i]];
}
await pack(human, ids.slice(0, human.points.length));
await pack(robot, ids.slice(human.points.length));
const [, initials] = (await readFile('images/kw.svg', 'utf8')).match(/<path [^>]*\bd="([^"]+)"/);
await build({
  entryPoints: ['assets/js/research-atmosphere.js'], outfile: 'assets/js/research-atmosphere.min.js',
  bundle: true, minify: true, format: 'iife', target: 'es2020'
});
await build({
  entryPoints: ['assets/js/research-3d.js'], outfile: 'assets/js/research-3d.min.js',
  bundle: true, minify: true, format: 'esm', target: 'es2020', legalComments: 'linked',
  define: { __SURFACES__: JSON.stringify({ initials, seed: random.state() }) }
});
