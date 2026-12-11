/* Animated surface points. The parent owns visibility and the single animation clock. */
import {
  WebGLRenderer, Scene, Group, OrthographicCamera, Box3, Vector2, Vector3,
  MeshBasicMaterial, ShaderMaterial, Points, BufferGeometry, Color, AnimationMixer,
  Float32BufferAttribute, SRGBColorSpace
} from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export async function mountResearchScene(wrapper, { requestRender, isReduced }) {
  const host = wrapper.querySelector('.research-figures');
  const interactive = matchMedia('(min-width: 1101px)');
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
  const actors = [], depthPasses = [];
  const pointer = { active: false, strength: 0 };
  const hoverUniforms = { mousePosition: { value: new Vector2() }, mouseRadius: { value: .3 }, pointPush: { value: 0 } };
  const backdrop = { value: 0 };
  const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
  const fusionUniforms = {
    fusion: { value: 0 }, globeAngle: { value: 0 }, formationMatrix: { value: figures.matrixWorld }
  };
  let seed = 8217;
  const random = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return (seed >>> 0) / 4294967296; };

  // Area sampling with a shared minimum distance avoids clusters, even on small links.
  function surfacePoints(meshes, eligibility) {
    const a = new Vector3(), b = new Vector3(), c = new Vector3();
    const faces = [], groups = meshes.map(mesh => ({ mesh, positions: [], normals: [], indices: [], weights: [] }));
    let area = 0;
    for (const group of groups) {
      const { mesh } = group, { position } = mesh.geometry.attributes, index = mesh.geometry.index;
      const eligible = eligibility.get(mesh);
      for (let i = 0; i < (index?.count || position.count); i += 3) {
        const triangle = i / 3;
        if (eligible && !(eligible[triangle >> 3] & (1 << (triangle & 7)))) continue;
        const ids = [0, 1, 2].map(j => index ? index.getX(i + j) : i + j);
        a.fromBufferAttribute(position, ids[0]).applyMatrix4(mesh.matrixWorld);
        b.fromBufferAttribute(position, ids[1]).applyMatrix4(mesh.matrixWorld);
        c.fromBufferAttribute(position, ids[2]).applyMatrix4(mesh.matrixWorld);
        const faceArea = b.sub(a).cross(c.sub(a)).length() * .5;
        if (faceArea > 1e-12) { area += faceArea; faces.push({ group, ids, end: area }); }
      }
    }
    // Both figures get the same number of points per unit of exposed surface.
    const target = Math.round(area * 2900);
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
    const uniforms = {
      ...hoverUniforms, ...fusionUniforms, backdrop,
      flowDirection: { value: kind === 'human' ? -1 : 1 }, pointColor: { value: new Color() },
      opacity: { value: 1 }, pointSize: { value: 1 }, pixelRatio: { value: renderer.getPixelRatio() }
    };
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
        uniform vec2 mousePosition;
        uniform float mouseRadius;
        uniform float pointPush;
        uniform float backdrop;
        uniform float fusion;
        uniform float globeAngle;
        uniform float flowDirection;
        uniform mat4 formationMatrix;
        attribute vec4 globePoint;
        varying float facing;
        varying float edgeFade;
        varying float merge;
        varying float globeLight;
        vec2 turn(vec2 p, float a) {
          float c = cos(a), s = sin(a);
          return vec2(c * p.x - s * p.y, s * p.x + c * p.y);
        }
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
          vec4 viewPosition = modelViewMatrix * vec4(p + normalize(n) * .0015, 1.0);
          merge = 0.0;
          globeLight = 1.0;
          if (fusion > 0.0) {
            // A staggered spiral joins the figures to their positions on one sphere.
            float delay = .22 * fract(dot(globePoint.xyz, vec3(23.7, 13.1, 43.5)));
            merge = smoothstep(delay, .85 + delay * .65, fusion);
            vec3 target = globePoint.xyz;
            target.xz = turn(target.xz, globeAngle);
            target = mat3(viewMatrix * formationMatrix) * target;
            float front = normalize(target).z;
            float rimFade = mix(.44, 1.0, smoothstep(0.0, .46, abs(front)));
            globeLight = mix(.18, .92, smoothstep(-.48, .68, front)) * globePoint.w * rimFade;
            vec3 center = (viewMatrix * vec4(0.0, .05, 0.0, 1.0)).xyz;
            float arc = sin(3.14159265 * merge);
            vec3 offset = mix(viewPosition.xyz - center, target, merge);
            offset.xy = turn(offset.xy, flowDirection * arc * (1.12 + delay));
            offset.xy *= 1.0 + .17 * arc;
            offset.z += flowDirection * .24 * arc;
            viewPosition.xyz = center + offset;
          }
          vec2 away = viewPosition.xy - mousePosition;
          float distance = length(away);
          float influence = pow(1.0 - smoothstep(0.0, mouseRadius, distance), 2.0) * pointPush;
          viewPosition.xy += away * influence * 1.35;
          viewPosition.z += influence * mouseRadius * .25;
          vec4 projected = projectionMatrix * viewPosition;
          vec2 screen = projected.xy / projected.w;
          float extent = mix(max(abs(screen.x), abs(screen.y)), length(screen * vec2(1.0, .88)), backdrop);
          float spread = smoothstep(mix(.65, .62, backdrop), 1.0, extent) * mix(1.0, .8, backdrop) * (1.0 - merge);
          vec2 grain = fract(sin(vec2(dot(position, vec3(12.9898, 78.233, 37.719)),
                                      dot(position, vec3(39.3468, 11.135, 83.155)))) * 43758.5453) * 2.0 - 1.0;
          viewPosition.xy += (normalize(screen + vec2(.0001)) * .035 + grain * .09) * spread;
          viewPosition.z += spread * .08;
          gl_Position = projectionMatrix * viewPosition;
          vec2 edge = abs(gl_Position.xy / gl_Position.w);
          float fadeExtent = mix(max(edge.x, edge.y), length(edge * vec2(1.0, .88)), backdrop);
          edgeFade = 1.0 - smoothstep(mix(mix(.72, .45, backdrop), .92, merge), .99, fadeExtent);
          gl_PointSize = pointSize * pixelRatio * (1.0 + .18 * merge + .25 * sin(3.14159265 * merge));
        }`,
      fragmentShader: `
        uniform vec3 pointColor;
        uniform float opacity;
        varying float facing;
        varying float edgeFade;
        varying float merge;
        varying float globeLight;
        void main() {
          float radius = length(gl_PointCoord - vec2(.5));
          float surface = facing < -.08 ? 0.0 : .68 + .32 * sqrt(max(facing, 0.0));
          float shade = mix(surface, globeLight, merge);
          if (radius > .5 || shade < .01 || edgeFade < .01) discard;
          float edge = 1.0 - smoothstep(.40, .5, radius);
          vec3 color = pointColor * (1.0 + .18 * merge);
          gl_FragColor = vec4(color, opacity * edge * shade * edgeFade);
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
    const pointGeometries = [];
    actors.push({ root: normalized, x, pointGeometries });
    const meshes = [], eligibility = new Map();
    root.traverse(object => {
      if (!object.isMesh) return;
      meshes.push(object);
      const association = gltf.parser.associations.get(object);
      const encoded = gltf.parser.json.meshes[association?.meshes]?.extras?.exteriorTriangles?.[association?.primitives || 0];
      if (encoded) eligibility.set(object, Uint8Array.from(atob(encoded), character => character.charCodeAt(0)));
    });
    for (const group of surfacePoints(meshes, eligibility)) {
      const { mesh, positions, normals, indices, weights } = group;
      const old = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      old.forEach(material => material.dispose());
      // Invisible depth hides far-side points; the visible artwork is entirely dots.
      mesh.material = new MeshBasicMaterial({ colorWrite: false, polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 3 });
      depthPasses.push(mesh.material);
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
      pointGeometries.push(geometry);
    }
    if (gltf.animations.length) {
      const mixer = new AnimationMixer(root);
      mixer.clipAction(gltf.animations[0]).play(); mixers.push(mixer);
    }
  }

  function assignGlobePoints() {
    const sizes = actors.map(actor => actor.pointGeometries.reduce((sum, geometry) => sum + geometry.attributes.position.count, 0));
    const total = sizes[0] + sizes[1];
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    const targets = actors.map(actor => {
      const points = [];
      let index = 0;
      for (const geometry of actor.pointGeometries) {
        const count = geometry.attributes.position.count;
        const values = new Float32Array(count * 4);
        geometry.setAttribute('globePoint', new Float32BufferAttribute(values, 4));
        points.push({ attribute: geometry.attributes.globePoint, start: index, end: index + count });
        index += count;
      }
      return { points, index: 0, group: 0 };
    });
    // Share one equal-area sequence. Interleave colors in proportion to the point counts.
    for (let slot = 0; slot < total; slot++) {
      const side = Math.floor((slot + 1) * sizes[0] / total) > Math.floor(slot * sizes[0] / total) ? 0 : 1;
      const target = targets[side];
      if (target.index === target.points[target.group].end) target.group++;
      const { attribute, start } = target.points[target.group];
      const band = 1 - 2 * (slot + .5) / total;
      const latitude = clamp(band + (random() - .5) * .019 * Math.sqrt(1 - band * band), -1, 1);
      const radial = Math.sqrt(1 - latitude * latitude);
      const longitude = slot * goldenAngle + (random() - .5) * .023 / Math.max(.12, radial);
      const drift = random() < .16 ? random() : 0;
      // Break up the silhouette with a textured shell and a fainter outer halo.
      const radius = .373 + (random() - .5) * .023 + .07 * drift;
      attribute.setXYZW(target.index++ - start, radius * radial * Math.cos(longitude), radius * latitude,
        radius * radial * Math.sin(longitude), 1 - .88 * Math.sqrt(drift));
    }
  }

  try {
    const loader = new GLTFLoader();
    const [human, robot] = await Promise.all([loader.loadAsync(wrapper.dataset.humanModel), loader.loadAsync(wrapper.dataset.robotModel)]);
    actor(human, -.51, 1.96, .08, 'human');
    actor(robot, .53, 1.80, -.1, 'robot');
    assignGlobePoints();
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
  const minZoom = .75, maxZoom = 2.8;
  let zoom = 1, displayedZoom = 1;
  let drag = null, lost = false;
  let lastTime = 0, lastReduced = isReduced();
  const degrees = radians => Math.round(radians * 180 / Math.PI);
  const wrap = value => ((value + Math.PI) % (Math.PI * 2) + Math.PI * 2) % (Math.PI * 2) - Math.PI;
  function ease(start, end, value) {
    const x = clamp((value - start) / (end - start), 0, 1);
    return x * x * (3 - 2 * x);
  }

  function frameZoom(delta, time, reduced) {
    const desired = interactive.matches ? zoom : 1;
    displayedZoom = reduced || !interactive.matches || Math.abs(desired - displayedZoom) < .002
      ? desired : displayedZoom + (desired - displayedZoom) * (1 - Math.exp(-delta * 15));
    const approach = ease(1, 1.90, displayedZoom);
    const fusion = clamp((displayedZoom - 1.32) / (maxZoom - 1.32), 0, 1);
    for (const actor of actors) actor.root.position.x = actor.x * (1 - .82 * approach);
    for (const depth of depthPasses) depth.visible = fusion === 0;
    fusionUniforms.fusion.value = fusion;
    fusionUniforms.globeAngle.value = time * .00019;
    // Keep the approaching figures in frame, then give the sphere room to grow.
    const opticalZoom = displayedZoom <= 1 ? displayedZoom
      : 1 + .34 * ease(1, 1.65, displayedZoom) + 1.46 * ease(1.48, maxZoom, displayedZoom);
    if (camera.zoom !== opticalZoom) {
      camera.zoom = opticalZoom;
      camera.updateProjectionMatrix();
      updateRadius();
    }
  }

  function announce() {
    host.dataset.yaw = String(degrees(yaw)); host.dataset.pitch = String(degrees(pitch));
    host.dataset.zoom = zoom.toFixed(3);
    if (interactive.matches && !lost) {
      host.setAttribute('aria-valuenow', String(degrees(yaw)));
      const shape = zoom >= 2.65 ? ', merged sphere' : zoom > 1.32 ? ', converging particles' : '';
      host.setAttribute('aria-valuetext', `${degrees(yaw)} degrees rotation, ${degrees(pitch)} degrees tilt, ${Math.round(zoom * 100)} percent zoom${shape}`);
    }
  }
  function render(time = lastTime, reduced = lastReduced) {
    if (lost) return;
    const delta = Math.min(Math.max((time - lastTime) / 1000, 0), .08);
    lastTime = time; lastReduced = reduced;
    frameZoom(delta, reduced ? 0 : time, reduced);
    const target = pointer.active && !drag ? 1 : 0;
    pointer.strength = reduced ? target : pointer.strength + (target - pointer.strength) * (1 - Math.exp(-delta * 16));
    if (!target && pointer.strength < .002) pointer.strength = 0;
    hoverUniforms.pointPush.value = pointer.strength;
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
    // Match dense displays and browser zoom; a 2× cap visibly upscales at 2.5×/3×.
    renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 4));
    renderer.setSize(width, height, false);
    for (const { material } of clouds) material.uniforms.pixelRatio.value = renderer.getPixelRatio();
    // A larger, softly dissolved backdrop when the figures sit behind the prose.
    backdrop.value = interactive.matches ? 0 : 1;
    const framing = interactive.matches ? 1.3 : 1.12;
    const halfWidth = Math.max(framing, framing * width / height), halfHeight = halfWidth * height / width;
    camera.left = -halfWidth; camera.right = halfWidth; camera.top = halfHeight; camera.bottom = -halfHeight;
    camera.updateProjectionMatrix(); updateRadius(); updateAccess(); render();
  }
  function updateAccess() {
    const enabled = interactive.matches && !lost;
    host.tabIndex = enabled ? 0 : -1;
    if (enabled) {
      host.removeAttribute('aria-hidden'); host.setAttribute('role', 'slider');
      host.setAttribute('aria-label', 'Human and robot point clouds. Zoom in to merge them into a sphere. Drag or use arrow keys to rotate, scroll or use plus and minus to zoom, Home resets.');
      host.setAttribute('aria-valuemin', '-180'); host.setAttribute('aria-valuemax', '180');
      announce();
    } else {
      host.setAttribute('aria-hidden', 'true');
      for (const attribute of ['role', 'aria-label', 'aria-valuemin', 'aria-valuemax', 'aria-valuenow', 'aria-valuetext']) host.removeAttribute(attribute);
      clearPointer(true); cancelDrag();
    }
  }
  function updateRadius() {
    const width = host.getBoundingClientRect().width;
    hoverUniforms.mouseRadius.value = clamp(width * .065, 14, 24) * (camera.right - camera.left) / (width * camera.zoom);
  }
  function setZoom(value) {
    zoom = clamp(value, minZoom, maxZoom);
    clearPointer(true); announce(); requestRender();
  }
  function clearPointer(immediate = false) {
    pointer.active = false;
    if (immediate) pointer.strength = hoverUniforms.pointPush.value = 0;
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
  function resetView() { cancelDrag(); ({ yaw, pitch } = initial); displayedZoom = 1; setZoom(1); }
  function pointerDown(event) {
    if (event.button !== 0 || !event.isPrimary || lost) return;
    clearPointer(true);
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
  {
    const element = host;
    element.addEventListener('pointerdown', pointerDown);
    element.addEventListener('pointermove', pointerMove);
    element.addEventListener('pointerup', cancelDrag);
    element.addEventListener('pointercancel', cancelDrag);
    element.addEventListener('lostpointercapture', cancelDrag);
  }
  host.addEventListener('pointermove', event => {
    if (drag || event.buttons || event.pointerType === 'touch' || lost) return;
    const box = host.getBoundingClientRect();
    hoverUniforms.mousePosition.value.set(
      (camera.left + (event.clientX - box.left) / box.width * (camera.right - camera.left)) / camera.zoom,
      (camera.top - (event.clientY - box.top) / box.height * (camera.top - camera.bottom)) / camera.zoom
    );
    pointer.active = true; requestRender();
  });
  host.addEventListener('pointerleave', () => { clearPointer(); requestRender(); });
  host.addEventListener('wheel', event => {
    if (event.ctrlKey || lost) return;
    event.preventDefault();
    const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? host.clientHeight : 1);
    setZoom(zoom * Math.exp(-clamp(delta, -180, 180) * .0025));
  }, { passive: false });
  host.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'Escape', '+', '=', '-', '_'].includes(event.key)) return;
    event.preventDefault();
    if (event.key === 'Home') { resetView(); return; }
    if (event.key === 'Escape') { cancelDrag(); return; }
    if (['+', '=', '-', '_'].includes(event.key)) { setZoom(zoom * (['+', '='].includes(event.key) ? 1.2 : 1 / 1.2)); return; }
    yaw = wrap(yaw + (event.key === 'ArrowLeft' ? -.12 : event.key === 'ArrowRight' ? .12 : 0));
    pitch = clamp(pitch + (event.key === 'ArrowUp' ? -.07 : event.key === 'ArrowDown' ? .07 : 0), -.4, .4);
    announce(); requestRender();
  });
  host.addEventListener('blur', cancelDrag);
  document.addEventListener('keydown', event => {
    if (drag && event.key === 'Escape') { event.preventDefault(); cancelDrag(); requestRender(); }
  });
  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault(); lost = true; cancelDrag(); clearPointer(true); updateAccess();
    wrapper.dataset.scene = 'fallback'; requestRender();
  });
  if ('ResizeObserver' in window) new ResizeObserver(resize).observe(host);
  window.addEventListener('resize', resize, { passive: true });
  interactive.addEventListener('change', updateAccess);
  canvas.addEventListener('webglcontextrestored', () => {
    lost = false; resize(); setTheme();
    wrapper.dataset.scene = 'ready'; requestRender();
  });
  setTheme(); resize(); announce();
  return { render, resize, setTheme, cancelDrag };
}
