/* Animated surface points. The parent owns visibility and the single animation clock. */
import {
  WebGLRenderer, Scene, Group, OrthographicCamera, Box3, Vector3,
  MeshBasicMaterial, ShaderMaterial, Points, BufferGeometry, Color, AnimationMixer,
  Float32BufferAttribute, SRGBColorSpace
} from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export async function mountResearchScene(wrapper, { requestRender, isReduced }) {
  const host = wrapper.querySelector('.research-figures');
  const controls = wrapper.querySelector('.research-scene-controls');
  const orbit = wrapper.querySelector('.research-orbit');
  const reset = wrapper.querySelector('.research-reset');
  const canvas = document.createElement('canvas');
  const context = canvas.getContext('webgl2', { alpha: true, antialias: true, powerPreference: 'low-power' });
  if (!context) throw new Error('WebGL2 unavailable');
  const renderer = new WebGLRenderer({ canvas, context, alpha: true, antialias: true });
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = SRGBColorSpace;
  canvas.setAttribute('aria-hidden', 'true');
  host.append(canvas);

  const scene = new Scene(), figures = new Group();
  scene.add(figures);
  const camera = new OrthographicCamera(-1.1, 1.1, 1.4, -1.4, .1, 20);
  camera.position.set(0, .05, 5);
  camera.lookAt(0, .05, 0);
  const clouds = [], mixers = [], skeletons = new Set();
  let seed = 8217;
  const random = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return (seed >>> 0) / 4294967296; };

  // Area sampling with a shared minimum distance avoids clusters, even on small links.
  function surfacePoints(meshes, target = 6800) {
    const a = new Vector3(), b = new Vector3(), c = new Vector3();
    const faces = [], groups = meshes.map(mesh => ({ mesh, positions: [], normals: [], indices: [], weights: [] }));
    let area = 0;
    for (const group of groups) {
      const { mesh } = group, { position } = mesh.geometry.attributes, index = mesh.geometry.index;
      for (let i = 0; i < (index?.count || position.count); i += 3) {
        const ids = [0, 1, 2].map(j => index ? index.getX(i + j) : i + j);
        a.fromBufferAttribute(position, ids[0]).applyMatrix4(mesh.matrixWorld);
        b.fromBufferAttribute(position, ids[1]).applyMatrix4(mesh.matrixWorld);
        c.fromBufferAttribute(position, ids[2]).applyMatrix4(mesh.matrixWorld);
        const faceArea = b.sub(a).cross(c.sub(a)).length() * .5;
        if (faceArea > 1e-12) { area += faceArea; faces.push({ group, ids, end: area }); }
      }
    }
    const spacing = Math.sqrt(area / target) * .67, spacing2 = spacing * spacing;
    const grid = new Map(), point = new Vector3(), normal = new Vector3(), world = new Vector3();
    let count = 0;
    for (let attempt = 0; count < target && attempt < target * 35; attempt++) {
      const value = random() * area;
      let low = 0, high = faces.length - 1;
      while (low < high) { const middle = (low + high) >>> 1; if (faces[middle].end < value) low = middle + 1; else high = middle; }
      const { group, ids } = faces[low], { mesh } = group, attributes = mesh.geometry.attributes;
      const u = Math.sqrt(random()), v = random(), bary = [1 - u, u * (1 - v), u * v];
      point.set(0, 0, 0); normal.set(0, 0, 0);
      for (let j = 0; j < 3; j++) {
        point.addScaledVector(a.fromBufferAttribute(attributes.position, ids[j]), bary[j]);
        normal.addScaledVector(a.fromBufferAttribute(attributes.normal, ids[j]), bary[j]);
      }
      world.copy(point).applyMatrix4(mesh.matrixWorld);
      const cell = [world.x, world.y, world.z].map(value => Math.floor(value / spacing));
      let close = false;
      for (let x = -1; x <= 1 && !close; x++) for (let y = -1; y <= 1 && !close; y++) for (let z = -1; z <= 1 && !close; z++) {
        const bucket = grid.get(`${cell[0] + x},${cell[1] + y},${cell[2] + z}`);
        close = !!bucket?.some(other => other.distanceToSquared(world) < spacing2);
      }
      if (close) continue;
      const key = cell.join(',');
      if (!grid.has(key)) grid.set(key, []);
      grid.get(key).push(world.clone());
      normal.normalize();
      group.positions.push(point.x, point.y, point.z); group.normals.push(normal.x, normal.y, normal.z);
      if (mesh.isSkinnedMesh) {
        const influences = new Map();
        for (let j = 0; j < 3; j++) for (let k = 0; k < 4; k++) {
          const bone = attributes.skinIndex.getComponent(ids[j], k);
          const weight = attributes.skinWeight.getComponent(ids[j], k) * bary[j];
          influences.set(bone, (influences.get(bone) || 0) + weight);
        }
        const strongest = [...influences].sort((a, b) => b[1] - a[1]).slice(0, 4);
        const total = strongest.reduce((sum, [, weight]) => sum + weight, 0);
        for (let k = 0; k < 4; k++) {
          group.indices.push(strongest[k]?.[0] || 0); group.weights.push((strongest[k]?.[1] || 0) / total);
        }
      }
      count++;
    }
    return groups;
  }

  function pointMaterial(mesh, kind) {
    const uniforms = { pointColor: { value: new Color() }, opacity: { value: 1 }, pointSize: { value: 1.2 }, pixelRatio: { value: renderer.getPixelRatio() } };
    if (mesh.isSkinnedMesh) {
      const skeleton = mesh.skeleton;
      if (!skeleton.boneTexture) skeleton.computeBoneTexture();
      skeletons.add(skeleton);
      Object.assign(uniforms, { jointTexture: { value: skeleton.boneTexture }, jointBind: { value: mesh.bindMatrix }, jointInverse: { value: mesh.bindMatrixInverse } });
    }
    const material = new ShaderMaterial({
      uniforms, defines: mesh.isSkinnedMesh ? { SKINNED_POINTS: 1 } : {}, transparent: true, depthWrite: false,
      vertexShader: `
        uniform float pointSize;
        uniform float pixelRatio;
        varying float facing;
        #ifdef SKINNED_POINTS
          attribute vec4 skinIndex;
          attribute vec4 skinWeight;
          uniform sampler2D jointTexture;
          uniform mat4 jointBind;
          uniform mat4 jointInverse;
          mat4 bone(float index) {
            int width = textureSize(jointTexture, 0).x;
            int offset = int(index) * 4;
            ivec2 p = ivec2(offset % width, offset / width);
            return mat4(texelFetch(jointTexture, p, 0), texelFetch(jointTexture, p + ivec2(1, 0), 0),
                        texelFetch(jointTexture, p + ivec2(2, 0), 0), texelFetch(jointTexture, p + ivec2(3, 0), 0));
          }
        #endif
        void main() {
          vec3 p = position, n = normal;
          #ifdef SKINNED_POINTS
            mat4 skin = skinWeight.x * bone(skinIndex.x) + skinWeight.y * bone(skinIndex.y)
                      + skinWeight.z * bone(skinIndex.z) + skinWeight.w * bone(skinIndex.w);
            mat4 transform = jointInverse * skin * jointBind;
            p = (transform * vec4(p, 1.0)).xyz;
            n = mat3(transform) * n;
          #endif
          facing = normalize(normalMatrix * n).z;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(p + normalize(n) * .0015, 1.0);
          gl_PointSize = pointSize * pixelRatio;
        }`,
      fragmentShader: `
        uniform vec3 pointColor;
        uniform float opacity;
        varying float facing;
        void main() {
          float radius = length(gl_PointCoord - vec2(.5));
          if (radius > .5 || facing < -.08) discard;
          float edge = 1.0 - smoothstep(.32, .5, radius);
          float shade = .68 + .32 * sqrt(max(facing, 0.0));
          gl_FragColor = vec4(pointColor, opacity * edge * shade);
          #include <colorspace_fragment>
        }`
    });
    clouds.push({ material, kind }); return material;
  }

  function actor(gltf, x, height, turn, kind) {
    const root = gltf.scene;
    root.updateMatrixWorld(true);
    const bounds = new Box3().setFromObject(root), center = bounds.getCenter(new Vector3());
    const centered = new Group(), normalized = new Group();
    centered.add(root); centered.position.set(0, -bounds.min.y, -center.z);
    normalized.add(centered); normalized.scale.setScalar(height / (bounds.max.y - bounds.min.y));
    normalized.position.set(x, -.98, 0); normalized.rotation.y = turn;
    figures.add(normalized); figures.updateMatrixWorld(true);
    const meshes = [];
    root.traverse(object => { if (object.isMesh) meshes.push(object); });
    for (const group of surfacePoints(meshes)) {
      const { mesh, positions, normals, indices, weights } = group;
      const old = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      old.forEach(material => material.dispose());
      // Invisible depth hides far-side points; the visible artwork is entirely dots.
      mesh.material = new MeshBasicMaterial({ colorWrite: false, polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 3 });
      mesh.frustumCulled = false;
      if (!positions.length) continue;
      const geometry = new BufferGeometry();
      geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
      geometry.setAttribute('normal', new Float32BufferAttribute(normals, 3));
      if (mesh.isSkinnedMesh) {
        geometry.setAttribute('skinIndex', new Float32BufferAttribute(indices, 4));
        geometry.setAttribute('skinWeight', new Float32BufferAttribute(weights, 4));
      }
      const particles = new Points(geometry, pointMaterial(mesh, kind));
      particles.renderOrder = 1; particles.frustumCulled = false; mesh.add(particles);
    }
    if (gltf.animations.length) {
      const mixer = new AnimationMixer(root);
      mixer.clipAction(gltf.animations[0]).play(); mixers.push(mixer);
    }
  }

  try {
    const loader = new GLTFLoader();
    const [human, robot] = await Promise.all([loader.loadAsync(wrapper.dataset.humanModel), loader.loadAsync(wrapper.dataset.robotModel)]);
    actor(human, -.51, 1.96, .08, 'human');
    actor(robot, .53, 1.80, -.1, 'robot');
    if (context.isContextLost()) throw new Error('WebGL context lost while loading');
  } catch (error) {
    scene.traverse(object => {
      object.geometry?.dispose();
      (Array.isArray(object.material) ? object.material : [object.material]).forEach(material => material?.dispose());
    });
    renderer.dispose(); canvas.remove(); throw error;
  }

  const initial = { yaw: -.3, pitch: -.04 };
  let { yaw, pitch } = initial;
  let drag = null, lost = false;
  let lastTime = 0, lastReduced = isReduced();
  const degrees = radians => Math.round(radians * 180 / Math.PI);
  const wrap = value => ((value + Math.PI) % (Math.PI * 2) + Math.PI * 2) % (Math.PI * 2) - Math.PI;
  const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

  function announce() {
    host.dataset.yaw = String(degrees(yaw)); host.dataset.pitch = String(degrees(pitch));
    orbit.setAttribute('aria-valuenow', String(degrees(yaw)));
    orbit.setAttribute('aria-valuetext', `${degrees(yaw)} degrees rotation, ${degrees(pitch)} degrees tilt`);
  }
  function render(time = lastTime, reduced = lastReduced) {
    if (lost) return;
    lastTime = time; lastReduced = reduced;
    figures.rotation.set(pitch, yaw, 0);
    for (const mixer of mixers) mixer.setTime(reduced ? 0 : time / 1000);
    scene.updateMatrixWorld(true);
    for (const skeleton of skeletons) skeleton.update();
    renderer.render(scene, camera);
    canvas.dataset.ready = 'true';
  }
  function resize() {
    const { width, height } = host.getBoundingClientRect();
    if (!width || !height) return;
    renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
    renderer.setSize(width, height, false);
    for (const { material } of clouds) material.uniforms.pixelRatio.value = renderer.getPixelRatio();
    const halfWidth = 1.2, halfHeight = halfWidth * height / width;
    camera.left = -halfWidth; camera.right = halfWidth; camera.top = halfHeight; camera.bottom = -halfHeight;
    camera.updateProjectionMatrix(); render();
  }
  function setTheme() {
    const style = getComputedStyle(wrapper);
    const dark = document.documentElement.dataset.theme === 'dark';
    for (const { material, kind } of clouds) {
      material.uniforms.pointColor.value.set(style.getPropertyValue(`--kw-${kind}`).trim());
      material.uniforms.opacity.value = dark ? .98 : .92;
    }
    render();
  }
  function cancelDrag() {
    const previous = drag;
    drag = null; wrapper.classList.remove('is-orbiting');
    if (previous?.element.hasPointerCapture(previous.id)) previous.element.releasePointerCapture(previous.id);
  }
  function resetView() { cancelDrag(); ({ yaw, pitch } = initial); announce(); requestRender(); }
  function pointerDown(event) {
    if (event.button !== 0 || !event.isPrimary || lost) return;
    drag = { element: event.currentTarget, id: event.pointerId, x: event.clientX, y: event.clientY, yaw, pitch, touch: event.pointerType === 'touch', active: event.pointerType !== 'touch' };
    if (drag.active) { drag.element.setPointerCapture(drag.id); wrapper.classList.add('is-orbiting'); }
  }
  function pointerMove(event) {
    if (!drag || event.pointerId !== drag.id) return;
    const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
    if (!drag.active) {
      if (Math.abs(dy) > Math.abs(dx) && Math.abs(dy) > 6) { cancelDrag(); return; }
      if (Math.abs(dx) < 6) return;
      drag.active = true; drag.element.setPointerCapture(drag.id); wrapper.classList.add('is-orbiting');
    }
    yaw = wrap(drag.yaw + dx * .012);
    pitch = clamp(drag.pitch + (drag.touch ? 0 : dy * .007), -.4, .4);
    announce(); requestRender();
  }
  for (const element of [host, orbit]) {
    element.addEventListener('pointerdown', pointerDown);
    element.addEventListener('pointermove', pointerMove);
    element.addEventListener('pointerup', cancelDrag);
    element.addEventListener('pointercancel', cancelDrag);
    element.addEventListener('lostpointercapture', cancelDrag);
  }
  orbit.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'Escape'].includes(event.key)) return;
    event.preventDefault();
    if (event.key === 'Home') { resetView(); return; }
    if (event.key === 'Escape') { cancelDrag(); return; }
    yaw = wrap(yaw + (event.key === 'ArrowLeft' ? -.12 : event.key === 'ArrowRight' ? .12 : 0));
    pitch = clamp(pitch + (event.key === 'ArrowUp' ? -.07 : event.key === 'ArrowDown' ? .07 : 0), -.4, .4);
    announce(); requestRender();
  });
  orbit.addEventListener('blur', cancelDrag);
  document.addEventListener('keydown', event => {
    if (drag && event.key === 'Escape') { event.preventDefault(); cancelDrag(); requestRender(); }
  });
  reset.addEventListener('click', resetView);
  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault(); lost = true; cancelDrag(); controls.hidden = true;
    wrapper.dataset.scene = 'fallback'; requestRender();
  });
  canvas.addEventListener('webglcontextrestored', () => {
    lost = false; resize(); setTheme(); controls.hidden = false;
    wrapper.dataset.scene = 'ready'; requestRender();
  });
  setTheme(); resize(); announce();
  controls.hidden = false;
  return { render, resize, setTheme, cancelDrag };
}
