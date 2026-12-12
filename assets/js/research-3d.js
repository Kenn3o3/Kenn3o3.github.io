/* Animated surface points. The parent owns visibility and the single animation clock. */
import {
  WebGLRenderer, Scene, Group, OrthographicCamera, Vector2, Vector3,
  MeshBasicMaterial, ShaderMaterial, Points, BufferGeometry, Color, AnimationMixer,
  Float32BufferAttribute, SRGBColorSpace
} from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { sequence, vertexIds, barycentric } from './_surface.mjs';

const surfaces = __SURFACES__;
const yieldToBrowser = () => globalThis.scheduler?.yield?.() ?? new Promise(resolve => setTimeout(resolve, 0));

// Rasterize just the letter path from the site's 64-unit KW icon once, offscreen.
function sampleInitials() {
  const mask = document.createElement('canvas');
  mask.width = mask.height = 256;
  const ctx = mask.getContext('2d');
  ctx.scale(4, 4);
  ctx.fill(new Path2D(surfaces.initials));
  const pixels = ctx.getImageData(0, 0, mask.width, mask.height).data;
  const inside = [];
  for (let i = 0; i < pixels.length; i += 4) if (pixels[i + 3] >= 128) inside.push(i / 4);
  return inside;
}

export async function mountResearchScene(wrapper, { context, models, requestRender, isReduced, seekProgress }) {
  const host = wrapper.querySelector('.research-figures');
  const interactive = matchMedia('(min-width: 1101px)');
  const { canvas } = context;
  const renderer = new WebGLRenderer({ canvas, context, alpha: true, antialias: true });
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = SRGBColorSpace;
  canvas.setAttribute('aria-hidden', 'true');
  host.append(canvas);

  const scene = new Scene(), figures = new Group(), sphere = new Group();
  scene.add(figures, sphere);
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
    fusion: { value: 0 }, globeAngle: { value: 0 }, viewTilt: { value: 0 },
    initials: { value: 0 }, unfold: { value: 0 }, fold: { value: 0 }, travel: { value: 0 },
    scales: { value: new Vector3(1, 1, 1) }, viewportRatio: { value: new Vector2(1, 1) }
  };
  const random = sequence(surfaces.globeSeed);

  async function surfacePoints(mesh, samples) {
    const bytes = Uint8Array.from(atob(samples), char => char.charCodeAt(0));
    const data = new DataView(bytes.buffer);
    const { attributes } = mesh.geometry;
    const count = data.byteLength / 6;
    const geometry = new BufferGeometry();
    function allocate(name, size) {
      const attribute = new Float32BufferAttribute(count * size, size);
      geometry.setAttribute(name, attribute);
      return attribute;
    }
    const positions = allocate('position', 3), normals = allocate('normal', 3);
    const indices = mesh.isSkinnedMesh && allocate('skinIndex', 4);
    const weights = mesh.isSkinnedMesh && allocate('skinWeight', 4);
    const point = new Vector3(), normal = new Vector3(), a = new Vector3();
    let start = performance.now();
    for (let i = 0; i < count; i++) {
      // Yield on slower devices so scrolling and video playback can continue.
      if (i % 256 === 0 && performance.now() - start > 8) {
        await yieldToBrowser();
        start = performance.now();
      }
      const ids = vertexIds(mesh.geometry, data.getUint16(i * 6, true));
      const bary = barycentric(sequence(data.getInt32(i * 6 + 2, true)));
      point.set(0, 0, 0); normal.set(0, 0, 0);
      for (let j = 0; j < 3; j++) {
        point.addScaledVector(a.fromBufferAttribute(attributes.position, ids[j]), bary[j]);
        normal.addScaledVector(a.fromBufferAttribute(attributes.normal, ids[j]), bary[j]);
      }
      normal.normalize();
      positions.setXYZ(i, point.x, point.y, point.z);
      normals.setXYZ(i, normal.x, normal.y, normal.z);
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
          if (!strongest[k]) break;
          indices.setComponent(i, k, strongest[k][0]);
          weights.setComponent(i, k, strongest[k][1] / total);
        }
      }
    }
    return geometry;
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
        uniform float initials;
        uniform float unfold;
        uniform float fold;
        uniform float viewTilt;
        uniform vec3 scales;
        uniform vec2 viewportRatio;
        uniform float travel;
        uniform float flowDirection;
        attribute float sampleId;
        varying float facing;
        varying float edgeFade;
        varying float merge;
        varying float globeLight;
        vec2 turn(vec2 p, float a) {
          float c = cos(a), s = sin(a);
          return vec2(c * p.x - s * p.y, s * p.x + c * p.y);
        }
        // One sample keeps its grid coordinates from the sphere through the
        // contact surface. Project the square onto a disk, then onto the sphere.
        vec3 contactSurface(float side, out float light, out float pressure) {
          float id = mod(sampleId, side * side);
          vec2 cell = vec2(mod(id, side), floor(id / side));
          vec2 uv = (cell + .5) * (2.0 / side) - 1.0;
          vec2 disk = uv * sqrt(1.0 - .5 * uv.yx * uv.yx);
          float r2 = dot(disk, disk);
          vec2 radial = 2.0 * disk * sqrt(max(0.0, 1.0 - r2));
          vec3 ball = vec3(radial.x, 1.0 - 2.0 * r2, radial.y);

          // A moving indentation with a raised rim suggests a tactile pad.
          float flatten = smoothstep(0.0, .86, unfold);
          float path = travel * 3.14159265;
          vec2 contact = vec2(-.31 * cos(path), .22 * sin(2.0 * path + .52));
          float d = length(uv - contact);
          float indentation = exp(-6.8 * d * d);
          float ridge = exp(-24.0 * (d - .58) * (d - .58));
          pressure = flatten * (.86 * indentation + .53 * ridge);
          float force = .30 + .23 * fold + .16 * sin(path);
          float height = force * (.30 * ridge - indentation + .22);
          height += .07 * fold * sin(path * 2.0 + uv.y * 2.1) * cos(uv.x * 2.2);
          vec2 sheet = mix(disk, uv, .86);
          vec3 q = mix(ball, vec3(sheet.x, height, sheet.y) * .84, flatten);
          float tilt = viewTilt + mix(.05, mix(.24, .69 + .15 * sin(2.0 * path), fold), flatten);
          q.xz = turn(q.xz, globeAngle);
          q.yz = turn(q.yz, tilt);

          float shade = .08 + .92 * smoothstep(-.1, .52, q.z);
          float rim = smoothstep(.95, 1.0, max(abs(uv.x), abs(uv.y)));
          float major = 1.0 - step(1.0, mod(cell.y, 4.0));
          light = mix(shade, .36 + .10 * q.z + .67 * pressure + .25 * rim + .38 * major, flatten);
          float stretch = mix(1.0, .95 * scales.x, smoothstep(.35, 1.0, unfold));
          q.x *= mix(stretch, scales.y, fold);
          q.yz *= mix(1.0, scales.y, fold);
          return q * .373;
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
          float side = backdrop > .5 ? 45.0 : 73.0;
          bool onGrid = sampleId < side * side;
          if (!onGrid && fusion >= 1.0 && initials == 0.0) {
            gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
            gl_PointSize = 1.0;
            return;
          }
          vec4 viewPosition = vec4(0.0, 0.0, 0.0, 1.0);
          facing = 1.0;
          if (fusion < 1.0) {
            vec3 p = position, n = normal;
            #ifdef SKINNED_POINTS
              mat4 skin = skinWeight.x * bone(skinIndex.x) + skinWeight.y * bone(skinIndex.y)
                        + skinWeight.z * bone(skinIndex.z) + skinWeight.w * bone(skinIndex.w);
              mat4 transform = jointInverse * skin * jointBind;
              p = (transform * vec4(p, 1.0)).xyz;
              n = mat3(transform) * n;
            #endif
            facing = normalize(normalMatrix * n).z;
            viewPosition = modelViewMatrix * vec4(p + normalize(n) * .0015, 1.0);
          }
          merge = 0.0;
          float pressure = 0.0;
          float grid = 0.0;
          globeLight = 1.0;
          if (fusion > 0.0) {
            float delay = .22 * fract(sampleId * .618034);
            merge = smoothstep(delay, .85 + delay * .65, fusion);
            vec3 target = contactSurface(side, globeLight, pressure);
            if (!onGrid) globeLight = 0.0;
            grid = smoothstep(0.0, .95, unfold);
            vec3 center = (viewMatrix * vec4(0.0, .05, 0.0, 1.0)).xyz;
            float arc = sin(3.14159265 * merge);
            vec3 offset = mix(viewPosition.xyz - center, target, merge);
            offset.xy = turn(offset.xy, flowDirection * arc * (1.12 + delay));
            offset.xy *= 1.0 + .17 * arc;
            offset.z += flowDirection * .24 * arc;
            // The two batched clouds store the final letter positions in local space.
            if (initials > 0.0) {
              float t = smoothstep(2.5 * delay, .45 + 2.5 * delay, initials);
              grid *= 1.0 - t;
              float sweep = sin(3.14159265 * t);
              offset.xy = turn(offset.xy, flowDirection * sweep * .85);
              offset.xy = mix(offset.xy, position.xy * scales.z, t);
              globeLight = mix(globeLight, .36 + .62 * position.z, smoothstep(.9, 1.0, t));
            }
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
          gl_Position.xy *= viewportRatio;
          vec2 edge = abs(gl_Position.xy / gl_Position.w);
          float fadeExtent = mix(max(edge.x, edge.y), length(edge * vec2(1.0, .88)), backdrop);
          edgeFade = 1.0 - smoothstep(mix(mix(.72, .45, backdrop), .92, merge), .99, fadeExtent);
          float size = pointSize * mix(1.14, 1.43, merge);
          float sensorSize = mix(1.92, 1.8, backdrop) + .97 * pressure;
          gl_PointSize = pixelRatio * mix(size, sensorSize, grid);
        }`,
      fragmentShader: `
        uniform vec3 pointColor;
        uniform float opacity;
        varying float facing;
        varying float edgeFade;
        varying float merge;
        varying float globeLight;
        void main() {
          float surface = facing < -.08 ? 0.0 : .68 + .32 * sqrt(max(facing, 0.0));
          float shade = mix(surface, globeLight, merge);
          if (shade < .01 || edgeFade < .01) discard;
          float radius = length(2.0 * gl_PointCoord - 1.0);
          float coverage = 1.0 - smoothstep(.74, 1.0, radius);
          gl_FragColor = vec4(pointColor, opacity * coverage * shade * edgeFade);
          #include <colorspace_fragment>
        }`
    });
    clouds.push({ material, kind }); return material;
  }

  async function actor(gltf, kind) {
    const { x, turn, scale, offset, samples } = surfaces[kind];
    const root = gltf.scene, normalized = new Group();
    root.position.fromArray(offset);
    normalized.add(root);
    normalized.scale.setScalar(scale);
    normalized.position.set(x, -.98, 0); normalized.rotation.y = turn;
    figures.add(normalized);
    const pointGeometries = [], meshes = [];
    actors.push({ root: normalized, x, pointGeometries });
    root.traverse(object => { if (object.isMesh) meshes.push(object); });
    if (meshes.length !== samples.length) throw new Error('Incompatible model');
    for (const [id, mesh] of meshes.entries()) {
      const old = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      old.forEach(material => material.dispose());
      // Invisible depth hides far-side points; the visible artwork is entirely dots.
      mesh.material = new MeshBasicMaterial({ colorWrite: false, polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 3 });
      depthPasses.push(mesh.material);
      mesh.frustumCulled = false;
      if (!samples[id]) continue;
      const geometry = await surfacePoints(mesh, samples[id]);
      const particles = new Points(geometry, pointMaterial(mesh, kind));
      particles.renderOrder = 1; particles.frustumCulled = false; mesh.add(particles);
      pointGeometries.push(geometry);
    }
    if (gltf.animations.length) {
      const mixer = new AnimationMixer(root);
      mixer.clipAction(gltf.animations[0]).play(); mixers.push(mixer);
    }
  }

  function assignGridPoints() {
    const sizes = actors.map(actor => actor.pointGeometries.reduce((sum, g) => sum + g.attributes.position.count, 0));
    // Shuffle once so both colors cover the whole grid, including its smaller
    // mobile subset. Keep the same IDs on the model parts and the two batches.
    const ids = Float32Array.from({ length: sizes[0] + sizes[1] }, (_, i) => i);
    for (let i = ids.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [ids[i], ids[j]] = [ids[j], ids[i]];
    }

    const ink = sampleInitials();
    let offset = 0;
    for (const [side, actor] of actors.entries()) {
      const geometry = new BufferGeometry();
      geometry.setAttribute('sampleId', new Float32BufferAttribute(ids.subarray(offset, offset + sizes[side]), 1));
      for (const part of actor.pointGeometries) {
        const end = offset + part.attributes.position.count;
        part.setAttribute('sampleId', new Float32BufferAttribute(ids.subarray(offset, end), 1));
        offset = end;
      }
      const letters = new Float32BufferAttribute(sizes[side] * 3, 3);
      for (let i = 0; i < letters.count; i++) {
        const pixel = ink[Math.floor(random() * ink.length)];
        letters.setXYZ(i, (pixel % 256 - 128 + random()) / 290,
          (128 - Math.floor(pixel / 256) - random()) / 290, random());
      }
      geometry.setAttribute('position', letters);
      const batch = new Points(geometry, pointMaterial({}, side ? 'robot' : 'human'));
      batch.frustumCulled = false;
      sphere.add(batch);
    }
  }

  try {
    const loader = new GLTFLoader();
    await yieldToBrowser();
    const [human, robot] = await Promise.all(models.map(data => loader.parseAsync(data, '')));
    await yieldToBrowser();
    await actor(human, 'human');
    await yieldToBrowser();
    await actor(robot, 'robot');
    await yieldToBrowser();
    assignGridPoints();
    await renderer.compileAsync(scene, camera);
    await yieldToBrowser();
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
  let progress = 0, background = false, frameWidth = 0, frameHeight = 0;
  let drag = null, lost = false;
  let spin = 0, lastTime = 0, viewWidth = 0, viewHeight = 0;
  const degrees = radians => Math.round(radians * 180 / Math.PI);
  const wrap = value => ((value + Math.PI) % (Math.PI * 2) + Math.PI * 2) % (Math.PI * 2) - Math.PI;
  function ease(start, end, value) {
    const x = clamp((value - start) / (end - start), 0, 1);
    return x * x * (3 - 2 * x);
  }

  function updateFraming() {
    if (!viewWidth) return;
    const stage = isReduced() ? Number(progress >= .5) : progress;
    const approach = ease(0, .50, stage);
    const fusion = clamp((stage - .18) / .82, 0, 1);
    for (const actor of actors) actor.root.position.x = actor.x * (1 - .82 * approach);
    for (const depth of depthPasses) depth.visible = fusion === 0;
    fusionUniforms.fusion.value = fusion;
    sphere.visible = stage === 1;
    figures.visible = !sphere.visible;
    // Keep the approaching figures in frame, then give the sphere room to grow.
    const sphereScale = interactive.matches ? 2.8 : 2.4;
    camera.zoom = 1 + .34 * ease(0, .36, stage) + (sphereScale - 1.34) * ease(.27, 1, stage);
    host.dataset.zoom = camera.zoom.toFixed(3);
    camera.updateProjectionMatrix();
    hoverUniforms.mouseRadius.value = clamp(viewWidth * .065, 14, 24) * (camera.right - camera.left) / (viewWidth * camera.zoom);
  }

  function announce() {
    host.dataset.yaw = String(degrees(yaw)); host.dataset.pitch = String(degrees(pitch));
    if (interactive.matches && !lost && !background) {
      host.setAttribute('aria-valuenow', String(degrees(yaw)));
      const shape = isReduced() ? (progress >= .5 ? 'merged sphere' : 'human and robot')
        : progress >= .98 ? 'merged sphere' : progress > .18 ? 'converging particles' : 'human and robot';
      host.setAttribute('aria-valuetext', `${degrees(yaw)} degrees rotation, ${degrees(pitch)} degrees tilt, ${shape}`);
    }
  }
  function render(time, reduced) {
    if (lost) return;
    const delta = Math.min(Math.max((time - lastTime) / 1000, 0), .08);
    lastTime = time;
    // Keep the user's orientation as a separate offset. A full turn takes
    // about 33 seconds on the sphere and 80 seconds behind the text.
    const unfold = fusionUniforms.unfold.value;
    if (reduced) spin = 0;
    else if (!drag?.active) spin = wrap(spin + delta * (.19 + (Math.PI / 40 - .19) * unfold));
    fusionUniforms.globeAngle.value = spin - yaw;
    fusionUniforms.viewTilt.value = pitch * (1 - .58 * unfold);
    const target = pointer.active && !drag ? 1 : 0;
    pointer.strength = reduced ? target : pointer.strength + (target - pointer.strength) * (1 - Math.exp(-delta * 16));
    if (!target && pointer.strength < .002) pointer.strength = 0;
    hoverUniforms.pointPush.value = pointer.strength;
    figures.rotation.set(pitch, yaw, 0);
    if (figures.visible) {
      for (const mixer of mixers) mixer.setTime(reduced ? 0 : time / 1000);
      scene.updateMatrixWorld(true);
      for (const skeleton of skeletons) skeleton.update();
    }
    renderer.render(scene, camera);
    if (!canvas.dataset.ready) canvas.dataset.ready = 'true';
  }
  // Keep the hero's projection in CSS pixels on the wider background canvas.
  // Allocate the new buffer once per handoff, never scale the canvas with CSS.
  const density = () => Math.min(devicePixelRatio || 1, background ? 2 : 4);
  function sizeBuffer(ratio) {
    const width = frameWidth || viewWidth, height = frameHeight || viewHeight;
    renderer.setDrawingBufferSize(width, height, ratio);
    fusionUniforms.viewportRatio.value.set(viewWidth / width, viewHeight / height);
    for (const { material } of clouds) {
      material.uniforms.pixelRatio.value = ratio;
      material.uniforms.pointSize.value = interactive.matches ? 1.62 : 1.13;
    }
  }
  function resize() {
    const { width, height } = host.getBoundingClientRect();
    if (!width || !height) return;
    // Match dense displays and browser zoom; a 2× cap visibly upscales at 2.5×/3×.
    const ratio = density();
    if (width === viewWidth && height === viewHeight && ratio === renderer.getPixelRatio() &&
        backdrop.value === Number(!interactive.matches) && wrapper.dataset.scene === 'ready') return;
    viewWidth = width; viewHeight = height;
    sizeBuffer(ratio);
    // Feather the silhouettes at the edges of the compact hero.
    backdrop.value = interactive.matches ? 0 : 1;
    const framing = interactive.matches ? 1.3 : 1.12;
    const halfWidth = Math.max(framing, framing * width / height), halfHeight = halfWidth * height / width;
    camera.left = -halfWidth; camera.right = halfWidth; camera.top = halfHeight; camera.bottom = -halfHeight;
    updateFraming(); updateAccess(); requestRender();
  }
  function updateAccess() {
    const enabled = interactive.matches && !lost && !background;
    host.tabIndex = enabled ? 0 : -1;
    if (enabled) {
      host.removeAttribute('aria-hidden'); host.setAttribute('role', 'slider');
      host.setAttribute('aria-label', 'Research point clouds. Scroll the page to merge the figures. Drag or use arrow keys to rotate, plus and minus move through the transition, Home resets.');
      host.setAttribute('aria-valuemin', '-180'); host.setAttribute('aria-valuemax', '180');
      announce();
    } else {
      if (document.activeElement === host) host.blur();
      host.setAttribute('aria-hidden', 'true');
      for (const attribute of ['role', 'aria-label', 'aria-valuemin', 'aria-valuemax', 'aria-valuenow', 'aria-valuetext']) host.removeAttribute(attribute);
      clearPointer(true); cancelDrag();
    }
  }
  function setProgress(value) {
    progress = value;
    clearPointer(true);
    updateFraming(); announce();
  }
  function setBackground(pose) {
    const { width = 0, height = 0, finish = 0, unfold = 0, fold = 0, travel = 0,
      waveScale = 1, scale = 1, finalScale = 1 } = pose;
    fusionUniforms.initials.value = finish;
    fusionUniforms.unfold.value = unfold;
    fusionUniforms.fold.value = fold;
    fusionUniforms.travel.value = travel;
    fusionUniforms.scales.value.set(waveScale, scale, finalScale);
    if (frameWidth === width && frameHeight === height) return;
    frameWidth = width; frameHeight = height;
    background = Boolean(pose);
    sizeBuffer(density());
    host.toggleAttribute('data-background', background);
    updateAccess();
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
  }
  function cancelDrag() {
    const previous = drag;
    drag = null; wrapper.classList.remove('is-orbiting');
    if (previous?.element.hasPointerCapture(previous.id)) previous.element.releasePointerCapture(previous.id);
  }
  function resetView() {
    cancelDrag(); clearPointer(true);
    ({ yaw, pitch } = initial);
    spin = 0;
    if (progress > 0) seekProgress(0);
    announce(); requestRender();
  }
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
  host.addEventListener('pointerdown', pointerDown);
  host.addEventListener('pointerup', cancelDrag);
  host.addEventListener('pointercancel', cancelDrag);
  host.addEventListener('lostpointercapture', cancelDrag);
  host.addEventListener('pointermove', event => {
    if (drag) return pointerMove(event);
    if (event.buttons || event.pointerType === 'touch' || lost) return;
    const box = host.getBoundingClientRect();
    hoverUniforms.mousePosition.value.set(
      (camera.left + (event.clientX - box.left) / box.width * (camera.right - camera.left)) / camera.zoom,
      (camera.top - (event.clientY - box.top) / box.height * (camera.top - camera.bottom)) / camera.zoom
    );
    pointer.active = true; requestRender();
  });
  host.addEventListener('pointerleave', () => { clearPointer(); requestRender(); });
  host.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'Escape', '+', '=', '-', '_'].includes(event.key)) return;
    event.preventDefault();
    if (event.key === 'Home') { resetView(); return; }
    if (event.key === 'Escape') { cancelDrag(); return; }
    if (['+', '=', '-', '_'].includes(event.key)) {
      seekProgress(progress + (['+', '='].includes(event.key) ? .22 : -.22));
      requestRender(); return;
    }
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
  return { render, setTheme, cancelDrag, setProgress, setBackground };
}
