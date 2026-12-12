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
    fusion: { value: 0 }, globeAngle: { value: 0 }, formationMatrix: { value: figures.matrixWorld },
    initials: { value: 0 }, unfold: { value: 0 }, fold: { value: 0 }, travel: { value: 0 },
    starTime: { value: 0 }, scales: { value: new Vector3(1, 1, 1) }, viewportRatio: { value: new Vector2(1, 1) }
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

  function pointMaterial(mesh, kind, count = 0) {
    const uniforms = {
      ...hoverUniforms, ...fusionUniforms, backdrop,
      strandCount: { value: kind === 'human' ? 3 : 4 }, pointCount: { value: count },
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
        uniform float starTime;
        uniform vec3 scales;
        uniform vec2 viewportRatio;
        uniform float travel;
        uniform float strandCount;
        uniform float pointCount;
        uniform float flowDirection;
        uniform mat4 formationMatrix;
        attribute vec4 globePoint;
        varying float facing;
        varying float edgeFade;
        varying float merge;
        varying float globeLight;
        varying float sparkle;
        vec2 turn(vec2 p, float a) {
          float c = cos(a), s = sin(a);
          return vec2(c * p.x - s * p.y, s * p.x + c * p.y);
        }
        // Keep each star at the same location along its strand. Gather inside
        // the sphere first, then open the arcs sideways and fold them in depth.
        vec3 ribbon() {
          float index = float(gl_VertexID) * strandCount / pointCount;
          float u = 6.2831853 * fract(index);
          float v = flowDirection * (.14 + .86 * floor(index) / (strandCount - 1.0));
          float phase = 3.14159265 * travel;
          float open = smoothstep(.32, 1.0, unfold);
          float x = mix(.235 + .048 * v, .373 * scales.x, open) * cos(u);
          float y = (.16 * (1.0 - open) * flowDirection + .045 * v) * sin(u) - .084 * open * sin(2.0 * u);
          vec3 wave = vec3(x, y, .19 * sin(u));
          vec2 width = turn(vec2(.074 * v, 0.0), 2.0 * u - 2.0 * phase);
          vec3 p = vec3((.30 + width.x) * vec2(cos(u), sin(u)), .165 * sin(2.0 * u) + width.y);
          p.yz = turn(p.yz, 1.5707963 + phase);
          p.xy = turn(p.xy, .55 * sin(2.0 * phase) - .18);
          return mix(wave, p * scales.y, fold);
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
          bool trailStar = gl_VertexID % (backdrop > .5 ? 16 : 9) == 0;
          if (!trailStar && unfold >= .55 && initials == 0.0) {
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
          float filament = 0.0;
          float seed = fract(dot(globePoint.xyz, vec3(23.7, 13.1, 43.5)));
          float pulse = .5 + .5 * sin(starTime * (1.5 + 1.9 * seed) + 6.2831853 * fract(73.43 * seed));
          sparkle = pow(pulse, 8.0);
          globeLight = 1.0;
          if (fusion > 0.0) {
            // A staggered spiral joins the figures to their positions on one sphere.
            float delay = .22 * seed;
            merge = smoothstep(delay, .85 + delay * .65, fusion);
            vec3 target = globePoint.xyz;
            target.xz = turn(target.xz, globeAngle);
            target = mat3(viewMatrix * formationMatrix) * target;
            float front = normalize(target).z;
            float rimFade = mix(.44, 1.0, smoothstep(0.0, .46, abs(front)));
            globeLight = mix(.18, .92, smoothstep(-.48, .68, front)) * globePoint.w * rimFade;
            if (seed > mix(.58, .34, backdrop)) globeLight *= 1.0 - merge;
            if (unfold > 0.0 && pointCount > 0.0) {
              target *= 1.0 - .46 * unfold;
              if (trailStar) {
                vec3 band = ribbon();
                filament = smoothstep(0.0, .42, unfold);
                target = mix(target, band, filament);
                globeLight = mix(globeLight, .48 + .5 * smoothstep(-.4, .4, band.z), filament);
              } else {
                globeLight *= 1.0 - smoothstep(0.0, .55, unfold);
              }
            }
            vec3 center = (viewMatrix * vec4(0.0, .05, 0.0, 1.0)).xyz;
            float arc = sin(3.14159265 * merge);
            vec3 offset = mix(viewPosition.xyz - center, target, merge);
            offset.xy = turn(offset.xy, flowDirection * arc * (1.12 + delay));
            offset.xy *= 1.0 + .17 * arc;
            offset.z += flowDirection * .24 * arc;
            // The two batched clouds store the final letter positions in local space.
            if (initials > 0.0) {
              float t = smoothstep(2.5 * delay, .45 + 2.5 * delay, initials);
              filament *= 1.0 - t;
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
          float size = pointSize * mix(1.85 + .93 * step(.91, seed), 2.0 + 1.44 * sparkle - .48 * initials, merge);
          gl_PointSize = pixelRatio * mix(size, 3.2 + 5.8 * sparkle, filament);
        }`,
      fragmentShader: `
        uniform vec3 pointColor;
        uniform float opacity;
        varying float facing;
        varying float edgeFade;
        varying float merge;
        varying float globeLight;
        varying float sparkle;
        void main() {
          float surface = facing < -.08 ? 0.0 : .68 + .32 * sqrt(max(facing, 0.0));
          float shade = mix(surface, globeLight, merge);
          if (shade < .01 || edgeFade < .01) discard;
          // Four tapered rays with a solid core and only a narrow antialiased edge.
          vec2 p = abs(2.0 * gl_PointCoord - 1.0);
          float d = p.x + p.y + 3.8 * p.x * p.y;
          float edge = 1.0 - smoothstep(.84, 1.16, d);
          vec3 color = pointColor * (1.0 + .48 * sparkle);
          gl_FragColor = vec4(color, opacity * edge * shade * edgeFade * (.57 + .78 * sparkle));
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

  function assignGlobePoints() {
    const sizes = actors.map(actor => actor.pointGeometries.reduce((sum, geometry) => sum + geometry.attributes.position.count, 0));
    const total = sizes[0] + sizes[1];
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    const targets = actors.map(actor => {
      const points = [];
      let index = 0;
      for (const geometry of actor.pointGeometries) {
        const count = geometry.attributes.position.count;
        geometry.setAttribute('globePoint', new Float32BufferAttribute(count * 4, 4));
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

    // Once fully merged we can draw the same particles in two calls, without bones
    // or individual robot parts. Shuffle the letter samples across the sphere.
    const ink = sampleInitials();
    for (const [side, { points }] of targets.entries()) {
      const geometry = new BufferGeometry();
      const globe = new Float32BufferAttribute(sizes[side] * 4, 4);
      for (const { attribute, start } of points) globe.array.set(attribute.array, start * 4);
      const letters = new Float32BufferAttribute(sizes[side] * 3, 3);
      for (let i = 0; i < letters.count; i++) {
        const pixel = ink[Math.floor(random() * ink.length)];
        letters.setXYZ(i, (pixel % 256 - 128 + random()) / 290,
          (128 - Math.floor(pixel / 256) - random()) / 290, random());
      }
      geometry.setAttribute('globePoint', globe);
      geometry.setAttribute('position', letters);
      const batch = new Points(geometry, pointMaterial({}, side ? 'robot' : 'human', letters.count));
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
    assignGlobePoints();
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
  let lastTime = 0, viewWidth = 0, viewHeight = 0;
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
    fusionUniforms.starTime.value = time / 1000;
    if (reduced) fusionUniforms.globeAngle.value = 0;
    else if (!background) fusionUniforms.globeAngle.value += delta * .19;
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
