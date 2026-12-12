/* Animated surface points. The parent owns visibility and the single animation clock. */
import { sequence, restore, magic, maxJoints, fps } from './_surface.mjs';

const surfaces = __SURFACES__;
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

function readActor(bytes, kind, ink, random) {
  const [version, count, vertices, indices, joints, frames] = new Uint32Array(bytes, 0, 6);
  const stride = joints * 12;
  const offset = 24 + frames * stride * 2;
  if (version !== magic || !count || count > vertices || !frames || !joints || joints > maxJoints ||
      offset + vertices * 14 + count * 5 + indices * 2 !== bytes.byteLength) throw new Error('Invalid point buffer');

  const transforms = new Float32Array(restore(new Int16Array(bytes, 24, frames * stride), stride));
  for (let i = 0; i < transforms.length; i++) transforms[i] /= 8192;
  const ids = restore(new Uint16Array(bytes, offset + vertices * 14, count));
  const triangles = restore(new Uint16Array(bytes, ids.byteOffset + ids.byteLength, indices));
  const letters = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const pixel = ink[Math.floor(random() * ink.length)];
    letters[i * 3] = (pixel % 256 - 128 + random()) / 290;
    letters[i * 3 + 1] = (128 - Math.floor(pixel / 256) - random()) / 290;
    letters[i * 3 + 2] = random();
  }
  const prefix = side => ids.findIndex(id => id >= side * side);
  return {
    kind, count, vertices, triangles, letters, data: new Uint8Array(bytes, offset),
    desktop: prefix(73), compact: prefix(45),
    frames, transforms, pose: new Float32Array(stride)
  };
}

// Blend adjacent poses at display time, including the loop boundary.
function poseAt({ transforms, frames, pose }, time) {
  const frame = time * fps / 1000 % frames;
  const first = Math.floor(frame), fraction = frame - first;
  const a = first * pose.length, b = (first + 1) % frames * pose.length;
  for (let i = 0; i < pose.length; i++) {
    pose[i] = transforms[a + i] + (transforms[b + i] - transforms[a + i]) * fraction;
  }
  return pose;
}

function upload(gl, actor) {
  function buffer(target, data) {
    const handle = gl.createBuffer();
    gl.bindBuffer(target, handle);
    gl.bufferData(target, data, gl.STATIC_DRAW);
    return handle;
  }
  function attribute(location, size, type, offset, normalized = false) {
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location, size, type, normalized, 0, offset);
  }
  const { data, vertices, triangles, letters } = actor;
  const shared = buffer(gl.ARRAY_BUFFER, data);
  // Depth and points share positions, joint indices and weights.
  function geometry() {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, shared);
    attribute(0, 3, gl.SHORT, 0);
    attribute(1, 4, gl.UNSIGNED_BYTE, vertices * 6);
    attribute(2, 4, gl.UNSIGNED_BYTE, vertices * 10, true);
    return vao;
  }
  actor.depth = geometry();
  buffer(gl.ELEMENT_ARRAY_BUFFER, triangles);
  actor.points = geometry();
  attribute(3, 1, gl.UNSIGNED_SHORT, vertices * 14);
  attribute(4, 3, gl.BYTE, triangles.byteOffset + triangles.byteLength - data.byteOffset, true);
  buffer(gl.ARRAY_BUFFER, letters);
  attribute(5, 3, gl.FLOAT, 0);
  gl.bindVertexArray(null);
}

async function createProgram(gl) {
  const parallel = gl.getExtension('KHR_parallel_shader_compile');
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertexShader], [gl.FRAGMENT_SHADER, fragmentShader]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  while (parallel && !gl.isContextLost() && !gl.getProgramParameter(program, parallel.COMPLETION_STATUS_KHR)) {
    await new Promise(resolve => setTimeout(resolve, 8));
  }
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const errors = gl.getAttachedShaders(program).map(shader => gl.getShaderInfoLog(shader));
    gl.deleteProgram(program);
    throw new Error(errors.join('\n'));
  }
  gl.useProgram(program);
  const uniforms = {};
  const count = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < count; i++) {
    const { name } = gl.getActiveUniform(program, i);
    uniforms[name.split('[')[0]] = gl.getUniformLocation(program, name);
  }
  return uniforms;
}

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

const vertexShader = `#version 300 es
precision highp float;
layout(location=0) in vec3 position;
layout(location=1) in vec4 skinIndex;
layout(location=2) in vec4 skinWeight;
layout(location=3) in float sampleId;
layout(location=4) in vec3 normal;
layout(location=5) in vec3 letter;
uniform mat4x3 joints[${maxJoints}];
uniform vec2 projection;
uniform vec2 rotation;
uniform float actorX;
uniform bool depthPass;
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
out float facing;
out float edgeFade;
out float merge;
out float globeLight;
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

vec3 rotateView(vec3 p) {
  p.xz = turn(p.xz, -rotation.x);
  p.yz = turn(p.yz, rotation.y);
  return p;
}
vec4 project(vec3 p) {
  return vec4(p.xy * projection, -.1 * p.z, 1.0);
}
void main() {
  float side = backdrop > .5 ? 45.0 : 73.0;
  vec3 viewPosition = vec3(0.0);
  vec3 rest = position / 16384.0;
  facing = 1.0;
  if (fusion < 1.0) {
    mat4x3 skin = joints[int(skinIndex.x)] * skinWeight.x;
    if (skinWeight.y > 0.0) skin += joints[int(skinIndex.y)] * skinWeight.y;
    if (skinWeight.z > 0.0) skin += joints[int(skinIndex.z)] * skinWeight.z;
    if (skinWeight.w > 0.0) skin += joints[int(skinIndex.w)] * skinWeight.w;
    vec3 p = skin * vec4(rest, 1.0);
    p.x += actorX;
    viewPosition = rotateView(p);
    viewPosition.y -= .05;
    if (depthPass) {
      gl_Position = project(viewPosition);
      return;
    }
    vec3 n = rotateView(normalize(mat3(skin) * normal));
    facing = n.z;
    viewPosition += n * .0015;
  }
  merge = 0.0;
  float pressure = 0.0;
  float grid = 0.0;
  globeLight = 1.0;
  if (fusion > 0.0) {
    float delay = .22 * fract(sampleId * .618034);
    merge = smoothstep(delay, .85 + delay * .65, fusion);
    vec3 target = contactSurface(side, globeLight, pressure);
    if (sampleId >= side * side) globeLight = 0.0;
    grid = smoothstep(0.0, .95, unfold);
    float arc = sin(3.14159265 * merge);
    vec3 offset = mix(viewPosition, target, merge);
    offset.xy = turn(offset.xy, flowDirection * arc * (1.12 + delay));
    offset.xy *= 1.0 + .17 * arc;
    offset.z += flowDirection * .24 * arc;
    if (initials > 0.0) {
      float t = smoothstep(2.5 * delay, .45 + 2.5 * delay, initials);
      grid *= 1.0 - t;
      float sweep = sin(3.14159265 * t);
      offset.xy = turn(offset.xy, flowDirection * sweep * .85);
      offset.xy = mix(offset.xy, letter.xy * scales.z, t);
      globeLight = mix(globeLight, .36 + .62 * letter.z, smoothstep(.9, 1.0, t));
    }
    viewPosition = offset;
  }
  vec2 away = viewPosition.xy - mousePosition;
  float distance = length(away);
  float influence = pow(1.0 - smoothstep(0.0, mouseRadius, distance), 2.0) * pointPush;
  viewPosition.xy += away * influence * 1.35;
  viewPosition.z += influence * mouseRadius * .25;
  if (fusion < 1.0) {
    vec2 screen = viewPosition.xy * projection;
    float extent = mix(max(abs(screen.x), abs(screen.y)), length(screen * vec2(1.0, .88)), backdrop);
    float spread = smoothstep(mix(.65, .62, backdrop), 1.0, extent) * mix(1.0, .8, backdrop) * (1.0 - merge);
    vec2 grain = fract(sin(vec2(dot(rest, vec3(12.9898, 78.233, 37.719)),
                                dot(rest, vec3(39.3468, 11.135, 83.155)))) * 43758.5453) * 2.0 - 1.0;
    viewPosition.xy += (normalize(screen + vec2(.0001)) * .035 + grain * .09) * spread;
    viewPosition.z += spread * .08;
  }
  gl_Position = project(viewPosition);
  gl_Position.xy *= viewportRatio;
  vec2 edge = abs(gl_Position.xy);
  float fadeExtent = mix(max(edge.x, edge.y), length(edge * vec2(1.0, .88)), backdrop);
  edgeFade = 1.0 - smoothstep(mix(mix(.72, .45, backdrop), .92, merge), .99, fadeExtent);
  float size = pointSize * mix(1.14, 1.43, merge);
  float sensorSize = mix(1.92, 1.8, backdrop) + .97 * pressure;
  gl_PointSize = pixelRatio * mix(size, sensorSize, grid);
}`;

const fragmentShader = `#version 300 es
precision highp float;
uniform vec3 pointColor;
uniform float opacity;
in float facing;
in float edgeFade;
in float merge;
in float globeLight;
uniform bool depthPass;
out vec4 color;
void main() {
  if (depthPass) { color = vec4(0.0); return; }
  float surface = facing < -.08 ? 0.0 : .68 + .32 * sqrt(max(facing, 0.0));
  float shade = mix(surface, globeLight, merge);
  if (shade < .01 || edgeFade < .01) discard;
  float radius = length(2.0 * gl_PointCoord - 1.0);
  float coverage = 1.0 - smoothstep(.74, 1.0, radius);
  float alpha = opacity * coverage * shade * edgeFade;
  color = vec4(pointColor * alpha, alpha);
}`;

// Compile shaders while the point buffers are still in flight.
export async function prepareScene(gl) {
  const uniforms = await createProgram(gl);
  const ink = sampleInitials();
  return (wrapper, options) => mount(wrapper, gl, uniforms, ink, options);
}

async function mount(wrapper, gl, u, ink, { models, requestRender, isReduced, seekProgress }) {
  const host = wrapper.querySelector('.research-figures');
  const interactive = matchMedia('(min-width: 1101px)');
  const { canvas } = gl;
  const random = sequence(surfaces.seed);
  const actors = [readActor(models[0], 'human', ink, random)];
  await new Promise(resolve => setTimeout(resolve, 0));
  actors.push(readActor(models[1], 'robot', ink, random));
  const pointer = { active: false, strength: 0, x: 0, y: 0 };
  let compact, density, worldScale, separation, fusion;
  let surface = {};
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


  function initialize() {
    for (const actor of actors) upload(gl, actor);
    gl.enable(gl.CULL_FACE);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.polygonOffset(2, 3);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    if (gl.isContextLost()) throw new Error('WebGL context lost while loading');
  }

  function updateFraming() {
    if (!viewWidth || lost) return;
    const stage = isReduced() ? Number(progress >= .5) : progress;
    separation = 1 - .82 * ease(0, .5, stage);
    fusion = clamp((stage - .18) / .82, 0, 1);
    const sphereScale = compact ? 2.4 : 2.8;
    const zoom = 1 + .34 * ease(0, .36, stage) + (sphereScale - 1.34) * ease(.27, 1, stage);
    host.dataset.zoom = zoom.toFixed(3);
    worldScale = Math.min(viewWidth, viewHeight) * zoom / (compact ? 1.12 : 1.3);
    gl.uniform2f(u.projection, worldScale / viewWidth, worldScale / viewHeight);
    gl.uniform1f(u.fusion, fusion);
    gl.uniform1f(u.mouseRadius, clamp(viewWidth * .065, 14, 24) * 2 / worldScale);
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
    const { unfold = 0, finish = 0, fold = 0, travel = 0, waveScale = 1, scale = 1, finalScale = 1 } = surface;
    if (reduced) spin = 0;
    else if (!drag?.active) spin = wrap(spin + delta * (.19 + (Math.PI / 40 - .19) * unfold));
    const target = pointer.active && !drag ? 1 : 0;
    pointer.strength = reduced ? target : pointer.strength + (target - pointer.strength) * (1 - Math.exp(-delta * 16));
    if (!target && pointer.strength < .002) pointer.strength = 0;
    gl.uniform2f(u.rotation, yaw, pitch);
    gl.uniform2f(u.mousePosition, pointer.x, pointer.y);
    gl.uniform1f(u.pointPush, pointer.strength);
    gl.uniform1f(u.globeAngle, spin - yaw);
    gl.uniform1f(u.viewTilt, pitch * (1 - .58 * unfold));
    gl.uniform1f(u.initials, finish);
    gl.uniform1f(u.unfold, unfold);
    gl.uniform1f(u.fold, fold);
    gl.uniform1f(u.travel, travel);
    gl.uniform3f(u.scales, waveScale, scale, finalScale);

    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (fusion < 1) for (const actor of actors) poseAt(actor, reduced ? 0 : time);
    // Hide far-side points with one depth pass per figure. When merging,
    // the points leave the surfaces, so neither mesh needs to be drawn.
    for (let depth = fusion === 0 ? 1 : 0; depth >= 0; depth--) {
      // Offset the occluders only. Some drivers also bias point depth
      // unpredictably if this remains enabled when drawing the dots.
      if (depth) gl.enable(gl.POLYGON_OFFSET_FILL);
      else gl.disable(gl.POLYGON_OFFSET_FILL);
      gl.uniform1i(u.depthPass, depth);
      gl.depthMask(Boolean(depth));
      gl.colorMask(!depth, !depth, !depth, !depth);
      for (const actor of actors) {
        const human = actor.kind === 'human';
        if (fusion < 1) {
          gl.uniformMatrix4x3fv(u.joints, false, actor.pose);
          gl.uniform1f(u.actorX, separation * (human ? -.51 : .53));
        }
        if (depth) {
          gl.bindVertexArray(actor.depth);
          gl.drawElements(gl.TRIANGLES, actor.triangles.length, gl.UNSIGNED_SHORT, 0);
        } else {
          gl.uniform1f(u.flowDirection, human ? -1 : 1);
          gl.uniform3fv(u.pointColor, actor.color);
          gl.bindVertexArray(actor.points);
          const grid = compact ? actor.compact : actor.desktop;
          gl.drawArrays(gl.POINTS, 0, fusion === 1 && !finish && grid >= 0 ? grid : actor.count);
        }
      }
    }
    if (!canvas.dataset.ready) canvas.dataset.ready = 'true';
  }

  // Use CSS pixels for projection even as the canvas expands behind the text.
  const pixelRatio = () => Math.min(devicePixelRatio || 1, background ? 2 : 4);
  function sizeBuffer() {
    const width = frameWidth || viewWidth, height = frameHeight || viewHeight;
    density = pixelRatio();
    const w = Math.floor(width * density), h = Math.floor(height * density);
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    gl.viewport(0, 0, w, h);
    gl.uniform2f(u.viewportRatio, viewWidth / width, viewHeight / height);
    gl.uniform1f(u.pixelRatio, density);
    gl.uniform1f(u.pointSize, compact ? 1.13 : 1.62);
    gl.uniform1f(u.backdrop, Number(compact));
  }
  function resize() {
    const { width, height } = host.getBoundingClientRect();
    if (!width || !height || lost) return;
    if (width === viewWidth && height === viewHeight && density === pixelRatio() &&
        compact === !interactive.matches && wrapper.dataset.scene === 'ready') return;
    viewWidth = width; viewHeight = height;
    compact = !interactive.matches;
    sizeBuffer(); updateFraming(); updateAccess(); requestRender();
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
    surface = pose || {};
    const { width = 0, height = 0 } = surface;
    if (frameWidth === width && frameHeight === height) return;
    frameWidth = width; frameHeight = height;
    background = Boolean(pose);
    sizeBuffer();
    host.toggleAttribute('data-background', background);
    updateAccess();
  }
  function clearPointer(immediate = false) {
    pointer.active = false;
    if (immediate) pointer.strength = 0;
  }
  function setTheme() {
    if (lost) return;
    const style = getComputedStyle(wrapper);
    const dark = document.documentElement.dataset.theme === 'dark';
    gl.uniform1f(u.opacity, dark ? .98 : .92);
    for (const actor of actors) {
      const hex = style.getPropertyValue(`--kw-${actor.kind}`).trim();
      actor.color = hex.slice(1).match(/../g).map(pair => parseInt(pair, 16) / 255);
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

  initialize();
  canvas.setAttribute('aria-hidden', 'true');
  host.append(canvas);
  host.addEventListener('pointerdown', pointerDown);
  host.addEventListener('pointerup', cancelDrag);
  host.addEventListener('pointercancel', cancelDrag);
  host.addEventListener('lostpointercapture', cancelDrag);
  host.addEventListener('pointermove', event => {
    if (drag) return pointerMove(event);
    if (event.buttons || event.pointerType === 'touch' || lost) return;
    const box = host.getBoundingClientRect();
    pointer.x = (event.clientX - box.left - box.width / 2) * 2 / worldScale;
    pointer.y = (box.top + box.height / 2 - event.clientY) * 2 / worldScale;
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
  canvas.addEventListener('webglcontextrestored', async () => {
    try { u = await createProgram(gl); initialize(); } catch { return; }
    lost = false; resize(); setTheme();
    wrapper.dataset.scene = 'ready'; requestRender();
  });
  setTheme(); resize(); announce();
  return { render, setTheme, cancelDrag, setProgress, setBackground };
}
