/* Transparent mesh + surface particles. The parent owns visibility and animation. */
import {
  WebGLRenderer, Scene, Group, OrthographicCamera, Box3, Vector3,
  MeshStandardMaterial, PointsMaterial, Points, BufferGeometry,
  Float32BufferAttribute, HemisphereLight, DirectionalLight, SRGBColorSpace
} from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshSurfaceSampler } from 'three/addons/math/MeshSurfaceSampler.js';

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
  scene.add(new HemisphereLight(0xffffff, 0x667080, 1.2));
  const key = new DirectionalLight(0xffffff, 2.6);
  key.position.set(-3, 4, 5); scene.add(key);
  const rim = new DirectionalLight(0xffffff, 1.5);
  rim.position.set(3, 1, -2); scene.add(rim);

  let seed = 8217;
  const random = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return (seed >>> 0) / 4294967296; };
  const materials = [], particleMaterials = [];
  const a = new Vector3(), b = new Vector3(), c = new Vector3();
  function surfaceArea(geometry) {
    const vertices = geometry.attributes.position, indices = geometry.index;
    let area = 0;
    for (let i = 0; i < (indices?.count || vertices.count); i += 3) {
      a.fromBufferAttribute(vertices, indices ? indices.getX(i) : i);
      b.fromBufferAttribute(vertices, indices ? indices.getX(i + 1) : i + 1);
      c.fromBufferAttribute(vertices, indices ? indices.getX(i + 2) : i + 2);
      area += b.sub(a).cross(c.sub(a)).length() * .5;
    }
    return area;
  }
  function actor(root, x, height, turn, kind) {
    root.updateMatrixWorld(true);
    const bounds = new Box3().setFromObject(root), center = bounds.getCenter(new Vector3());
    const centered = new Group(), normalized = new Group();
    centered.add(root); centered.position.set(-center.x, -bounds.min.y, -center.z);
    normalized.add(centered); normalized.scale.setScalar(height / (bounds.max.y - bounds.min.y));
    normalized.position.set(x, -.98, 0); normalized.rotation.y = turn;
    figures.add(normalized);
    const meshes = [];
    root.traverse(object => { if (object.isMesh) meshes.push({ mesh: object, area: surfaceArea(object.geometry) }); });
    const total = meshes.reduce((sum, item) => sum + item.area, 0);
    for (const { mesh, area } of meshes) {
      const joint = /joint|dark/i.test(mesh.material?.name || mesh.name);
      const old = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      old.forEach(material => material.dispose());
      mesh.material = new MeshStandardMaterial({ roughness: .65, metalness: .08, transparent: true, depthWrite: true, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
      materials.push({ material: mesh.material, kind, joint });
      const count = Math.max(40, Math.round(5200 * area / total));
      const positions = new Float32Array(count * 3);
      const sampler = new MeshSurfaceSampler(mesh).setRandomGenerator(random).build();
      const position = new Vector3(), normal = new Vector3();
      for (let i = 0; i < count; i++) {
        sampler.sample(position, normal); position.addScaledVector(normal, .001);
        position.toArray(positions, i * 3);
      }
      const geometry = new BufferGeometry();
      geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
      const material = new PointsMaterial({ size: .9, sizeAttenuation: false, transparent: true, depthWrite: false });
      material.onBeforeCompile = shader => {
        shader.fragmentShader = shader.fragmentShader.replace('#include <clipping_planes_fragment>', '#include <clipping_planes_fragment>\nif (length(gl_PointCoord - vec2(.5)) > .5) discard;');
      };
      particleMaterials.push({ material, kind });
      const particles = new Points(geometry, material); particles.renderOrder = 1;
      mesh.add(particles);
    }
  }

  try {
    const loader = new GLTFLoader();
    const [human, robot] = await Promise.all([loader.loadAsync(wrapper.dataset.humanModel), loader.loadAsync(wrapper.dataset.robotModel)]);
    actor(human.scene, -.52, 1.96, .08, 'human');
    actor(robot.scene, .54, 1.80, -.1, 'robot');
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
    figures.rotation.set(pitch, yaw + (reduced || drag ? 0 : Math.sin(time * .00022) * .045), 0);
    renderer.render(scene, camera);
    canvas.dataset.ready = 'true';
  }
  function resize() {
    const { width, height } = host.getBoundingClientRect();
    if (!width || !height) return;
    renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
    renderer.setSize(width, height, false);
    const halfWidth = 1.12, halfHeight = halfWidth * height / width;
    camera.left = -halfWidth; camera.right = halfWidth; camera.top = halfHeight; camera.bottom = -halfHeight;
    camera.updateProjectionMatrix(); render();
  }
  function setTheme() {
    const style = getComputedStyle(wrapper);
    const dark = document.documentElement.dataset.theme === 'dark';
    for (const { material, kind, joint } of materials) {
      material.color.set(joint ? (dark ? '#738092' : '#526175') : style.getPropertyValue(`--kw-${kind}`).trim());
      material.opacity = dark ? .42 : .30;
    }
    for (const { material, kind } of particleMaterials) {
      material.color.set(style.getPropertyValue(`--kw-${kind}`).trim());
      material.opacity = dark ? .58 : .50;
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
