import { readFile } from 'node:fs/promises';
import { build } from 'esbuild';
import { Box3, Group, Vector3 } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { sequence, vertexIds, barycentric } from '../assets/js/_surface.mjs';

const random = sequence(8217);
async function sampleModel(name, x, height, turn) {
  const file = await readFile('files/research/' + name + '.glb');
  const { scene, parser } = await new GLTFLoader().parseAsync(file.buffer.slice(file.byteOffset, file.byteOffset + file.length), '');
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
    const seed = random.state(), weights = barycentric(random);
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
    samples.push({ face, seed });
    count++;
  }

  // Store one uint16 face and one int32 seed per point in mesh order.
  const samples = records.map(points => {
    const bytes = Buffer.alloc(points.length * 6);
    points.forEach(({ face, seed }, i) => {
      bytes.writeUInt16LE(face, 6 * i);
      bytes.writeInt32LE(seed, 6 * i + 2);
    });
    return bytes.toString('base64');
  });
  console.log(name, count, 'surface points');
  return { x, turn, scale, offset: scene.position.toArray(), samples };
}

const human = await sampleModel('human', -.51, 1.96, .08);
const robot = await sampleModel('unitree-g1', .53, 1.80, -.1);
const [, initials] = (await readFile('images/kw.svg', 'utf8')).match(/<path [^>]*\bd="([^"]+)"/);
await build({
  entryPoints: ['assets/js/research-3d.js'], outfile: 'assets/js/research-3d.min.js',
  bundle: true, minify: true, format: 'esm', target: 'es2020', legalComments: 'linked',
  define: { __SURFACES__: JSON.stringify({ human, robot, globeSeed: random.state(), initials }) }
});
