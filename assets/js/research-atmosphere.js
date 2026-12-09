/* A decorative point-cloud study. The research remains ordinary, visible text. */
(() => {
  const canvas = document.querySelector('.research-stars');
  const wrapper = canvas?.closest('.research-atmosphere');
  const context = canvas?.getContext('2d');
  if (!wrapper || !context) return;
  const sourceURL = new URL(document.currentScript.src);
  const sceneURL = new URL('research-3d.min.js', sourceURL);
  sceneURL.search = sourceURL.search;
  let scene3d = null;

  async function loadScene() {
    if (wrapper.dataset.scene) return;
    wrapper.dataset.scene = 'loading';
    try {
      const { mountResearchScene } = await import(sceneURL.href);
      scene3d = await mountResearchScene(wrapper, {
        requestRender: () => draw(reduced.matches ? 0 : clock),
        isReduced: () => reduced.matches
      });
      wrapper.dataset.scene = 'ready';
      draw(reduced.matches ? 0 : clock);
    } catch {
      wrapper.dataset.scene = 'fallback';
      draw(reduced.matches ? 0 : clock);
    }
  }

  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const finePointer = matchMedia('(hover: hover) and (pointer: fine)');
  const wideLayout = matchMedia('(min-width: 1101px)');
  const points = [];
  const density = 4.4;
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  let seed = 714203;
  const random = () => {
    seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
    return (seed >>> 0) / 4294967296;
  };
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

  function point(x, y, z, figure, detail = 0, normal = [0, 0, -1]) {
    points.push({ x, y, z, figure, detail, normal, size: .34 + random() * .18 });
  }
  function ellipsoid(center, radius, count, figure, detail = 0) {
    const total = Math.ceil(count * density), phase = random() * Math.PI * 2;
    for (let i = 0; i < total; i++) {
      const latitude = 1 - 2 * (i + .5) / total;
      const longitude = i * goldenAngle + phase;
      const circle = Math.sqrt(1 - latitude * latitude);
      const direction = [circle * Math.cos(longitude), latitude, circle * Math.sin(longitude)];
      const normal = direction.map((value, index) => value / radius[index]);
      const length = Math.hypot(...normal);
      point(...direction.map((value, index) => center[index] + value * radius[index]),
        figure, detail, normal.map(value => value / length));
    }
  }
  function limb(start, end, radius, count, figure) {
    const direction = end.map((value, index) => value - start[index]);
    const length = Math.hypot(...direction);
    const axis = direction.map(value => value / length);
    const normalLength = Math.hypot(axis[0], axis[1]) || 1;
    const normal = [-axis[1] / normalLength, axis[0] / normalLength, 0];
    const side = [-axis[2] * normal[1], axis[2] * normal[0], axis[0] * normal[1] - axis[1] * normal[0]];
    const total = Math.ceil(count * density), phase = random() * Math.PI * 2;
    for (let i = 0; i < total; i++) {
      const along = (i + .5) / total, angle = i * goldenAngle + phase;
      const taper = .73 + .27 * Math.sin(Math.PI * along);
      const radial = radius * taper;
      const surfaceNormal = normal.map((value, index) => value * Math.cos(angle) + side[index] * Math.sin(angle));
      const p = start.map((value, index) => value + direction[index] * along
        + surfaceNormal[index] * radial);
      point(...p, figure, 0, surfaceNormal);
    }
  }
  function edge(start, end, count, figure, detail = 1, normal = [0, 0, -1]) {
    for (let i = 0; i <= count; i++) {
      point(...start.map((value, axis) => value + (end[axis] - value) * i / count), figure, detail, normal);
    }
  }
  function box(center, size, count, figure, detail = 0) {
    for (let i = 0; i < Math.ceil(count * density); i++) {
      const p = [(i * .754877666) % 1 - .5, (i * .569840291) % 1 - .5, (i * .438579021) % 1 - .5];
      const side = i % 3;
      p[side] = i % 6 < 3 ? -.5 : .5;
      const normal = [0, 0, 0]; normal[side] = Math.sign(p[side]);
      point(...p.map((value, index) => center[index] + value * size[index]), figure, detail, normal);
    }
    // Evenly spaced edge particles retain mechanical outlines at small sizes.
    for (let axis = 0; axis < 3; axis++) {
      const other = [0, 1, 2].filter(value => value !== axis);
      for (const a of [-.5, .5]) for (const b of [-.5, .5]) {
        const start = center.slice(), end = center.slice();
        start[axis] -= size[axis] / 2; end[axis] += size[axis] / 2;
        start[other[0]] = end[other[0]] = center[other[0]] + size[other[0]] * a;
        start[other[1]] = end[other[1]] = center[other[1]] + size[other[1]] * b;
        const normal = [0, 0, 0];
        normal[other[0]] = Math.sign(a) / Math.SQRT2; normal[other[1]] = Math.sign(b) / Math.SQRT2;
        edge(start, end, Math.max(5, Math.ceil(size[axis] * 100)), figure, detail || .25, normal);
      }
    }
  }
  function robotSegment(start, end, width, count) {
    const dx = end[0] - start[0], dy = end[1] - start[1];
    const length = Math.hypot(dx, dy), nx = -dy / length, ny = dx / length;
    for (let i = 0; i < Math.ceil(count * density); i++) {
      const along = .08 + random() * .84;
      let across = (random() - .5) * width, depth = (random() - .5) * width * .9;
      let normal;
      if (random() < .5) {
        across = (random() < .5 ? -.5 : .5) * width;
        normal = [nx * Math.sign(across), ny * Math.sign(across), 0];
      } else {
        depth = (random() < .5 ? -.45 : .45) * width;
        normal = [0, 0, Math.sign(depth)];
      }
      point(start[0] + dx * along + nx * across, start[1] + dy * along + ny * across,
        start[2] + (end[2] - start[2]) * along + depth, 1, 0, normal);
    }
  }

  // A person: adult proportions, a tapered jaw and waist, and relaxed asymmetry.
  const h = -.56;
  ellipsoid([h, -.85, 0], [.119, .15, .112], 110, 0);
  ellipsoid([h + .003, -.755, -.008], [.092, .077, .092], 32, 0);
  ellipsoid([h + .008, -.817, -.116], [.023, .036, .024], 12, 0);
  [-1, 1].forEach(side => ellipsoid([h + side * .119, -.823, .012], [.023, .038, .02], 8, 0));
  limb([h, -.702, .012], [h, -.576, .012], .049, 20, 0);
  ellipsoid([h - .008, -.392, .008], [.223, .225, .132], 105, 0);
  ellipsoid([h, -.172, .012], [.143, .194, .113], 48, 0);
  ellipsoid([h + .004, .025, .012], [.172, .126, .128], 52, 0);
  [-1, 1].forEach(side => ellipsoid([h + side * .208, -.48, .006], [.067, .083, .078], 18, 0));

  const humanArms = [
    [[h - .211, -.479, .006], [h - .291, -.142, -.012], [h - .267, .148, -.042]],
    [[h + .211, -.479, .006], [h + .307, -.228, -.045], [-.106, -.292, -.049]]
  ];
  humanArms.forEach(([shoulder, elbow, hand], index) => {
    limb(shoulder, elbow, .064, 42, 0);
    limb(elbow, hand, .046, 36, 0);
    ellipsoid(hand, index ? [.051, .033, .026] : [.036, .066, .027], 20, 0);
  });
  [-.016, 0, .016].forEach(offset => {
    limb([-.083, -.292 + offset, -.05], [-.038, -.292 + offset, -.052], .008, 5, 0);
  });
  limb([-.111, -.268, -.047], [-.088, -.236, -.048], .012, 5, 0);
  [-1, 1].forEach(side => {
    const hip = [h + side * .086, .076, .012];
    const knee = [h + side * .109, .441, -.004];
    const ankle = [h + side * .132, .817, -.013];
    limb(hip, knee, .083, 58, 0);
    limb(knee, ankle, .055, 46, 0);
    ellipsoid([ankle[0] + .017, .875, -.045], [.074, .052, .126], 28, 0);
  });

  // A humanoid machine: a sensor visor, separated structural modules and grippers.
  const r = .535;
  box([r, -.846, .008], [.249, .218, .19], 90, 1);
  box([r, -.724, .001], [.176, .067, .157], 24, 1);
  box([r, -.854, -.097], [.167, .025, .012], 20, 1, .9);
  box([r, -.635, .008], [.077, .076, .085], 14, 1);
  box([r, -.405, .009], [.355, .312, .205], 112, 1);
  box([r, -.174, .005], [.215, .097, .145], 34, 1);
  box([r, -.032, .007], [.267, .126, .177], 43, 1);
  edge([r - .143, -.499, -.098], [r, -.373, -.098], 12, 1, .5);
  edge([r + .143, -.499, -.098], [r, -.373, -.098], 12, 1, .5);
  edge([r, -.373, -.098], [r, -.274, -.098], 10, 1, .5);

  [-1, 1].forEach(side => {
    const shoulder = [r + side * .23, -.473, .009];
    const elbow = [r + side * .307, -.171, -.016];
    const hand = side < 0 ? [.145, -.289, -.046] : [r + .29, .137, -.038];
    ellipsoid(shoulder, [.074, .072, .075], 26, 1);
    robotSegment(shoulder, elbow, .108, 43);
    ellipsoid(elbow, [.063, .063, .071], 23, 1);
    ellipsoid([elbow[0], elbow[1], -.083], [.03, .03, .009], 9, 1, .35);
    robotSegment(elbow, hand, .092, 38);
    box(hand, [.078, .081, .074], 17, 1);
    [-1, 1].forEach(finger => {
      if (side < 0) robotSegment([hand[0] - .031, hand[1] + finger * .028, hand[2]], [hand[0] - .106, hand[1] + finger * .028, hand[2]], .019, 10);
      else robotSegment([hand[0] + finger * .027, hand[1] + .034, hand[2]], [hand[0] + finger * .027, hand[1] + .108, hand[2]], .019, 9);
    });
    const hip = [r + side * .09, .065, .008];
    const knee = [r + side * .115, .427, 0];
    const ankle = [r + side * .139, .806, -.012];
    robotSegment(hip, knee, .137, 62);
    ellipsoid(knee, [.074, .064, .078], 23, 1);
    robotSegment(knee, ankle, .105, 52);
    ellipsoid(ankle, [.046, .043, .051], 12, 1);
    box([ankle[0], .883, -.051], [.169, .104, .239], 34, 1);
  });

  const stars = Array.from({ length: 144 }, (_, i) => ({
    x: random(), y: random(), radius: .45 + random() * .65,
    phase: random() * Math.PI * 2, kind: i % 20 < 5 ? i % 20 + 1 : 0,
    speed: .65 + random() * .95, travel: 1.8 + random() * 2.5
  }));
  let width = 0, height = 0, visible = false, frame = 0, lastFrame = 0;
  let clock = 0, previousTime = 0, pointer = null, yaw = 0, pitch = 0;
  let focus = '', accent = 0;
  let palette;
  function readPalette() {
    const styles = getComputedStyle(wrapper);
    palette = ['star', 'human', 'robot'].map(name => styles.getPropertyValue(`--kw-${name}`).trim());
    scene3d?.setTheme();
    draw(reduced.matches ? 0 : clock);
  }

  function draw(time) {
    if (!width || !height) return;
    context.globalAlpha = 1;
    context.clearRect(0, 0, width, height);
    const compact = !wideLayout.matches;
    const region = Math.min(compact ? 218 : 220, width * (compact ? .68 : .42));
    const scale = Math.min(region / 2.06, height / 2.28);
    const centerX = compact ? width / 2 : width - region * .53 - 7;
    const centerY = height / 2;
    const moving = !reduced.matches;
    const desiredYaw = moving ? Math.sin(time * .00018) * .09 + (pointer ? (pointer.x / width - .5) * .14 : 0) : -.035;
    const desiredPitch = moving && pointer ? (pointer.y / height - .5) * .04 : 0;
    yaw += (desiredYaw - yaw) * .055; pitch += (desiredPitch - pitch) * .055;
    accent += ((focus ? 1 : 0) - accent) * (moving ? .09 : 1);
    const breathing = moving ? 1 + Math.sin(time * .0009) * .004 : 1;

    context.strokeStyle = context.fillStyle = palette[0];
    stars.forEach(star => {
      const drift = moving ? Math.sin(time * .0004 * star.speed + star.phase) : 0;
      const x = star.x * width + drift * star.travel;
      const y = star.y * height + (moving ? Math.cos(time * .00032 * star.speed + star.phase) * star.travel : 0);
      // Keep a clear star field around the prose, with quieter points behind words.
      const outsideProse = compact ? star.x < .055 || star.x > .945 : x > width - 215;
      const edge = star.y < .06 || star.y > .94;
      const feather = clamp(Math.min(x, width - x) / 26, 0, 1) * clamp(Math.min(y, height - y) / 16, 0, 1);
      context.globalAlpha = (outsideProse || edge ? .8 : .28) * feather * (moving ? .82 + Math.sin(time * .001 * star.speed + star.phase) * .18 : 1);
      const radius = 2.2 + star.radius;
      context.lineWidth = .7; context.beginPath();
      if (star.kind === 1) {
        // Four-point glints, with fine tapered tips rather than a fuzzy glow.
        for (let i = 0; i < 8; i++) {
          const angle = i * Math.PI / 4 - Math.PI / 2;
          const length = i % 2 ? radius * .2 : radius;
          const px = x + Math.cos(angle) * length, py = y + Math.sin(angle) * length;
          if (i) context.lineTo(px, py); else context.moveTo(px, py);
        }
        context.closePath(); context.fill();
      } else if (star.kind === 2) {
        context.moveTo(x, y - radius); context.lineTo(x + radius * .65, y);
        context.lineTo(x, y + radius); context.lineTo(x - radius * .65, y);
        context.closePath(); context.stroke();
      } else if (star.kind === 3 || star.kind === 4) {
        const rays = star.kind === 3 ? 2 : 3;
        for (let i = 0; i < rays; i++) {
          const angle = i * Math.PI / rays + (star.kind === 4 ? star.phase : 0);
          const dx = Math.cos(angle) * radius, dy = Math.sin(angle) * radius;
          context.moveTo(x - dx, y - dy); context.lineTo(x + dx, y + dy);
        }
        context.stroke();
      } else {
        context.arc(x, y, star.kind === 5 ? star.radius + .85 : star.radius, 0, Math.PI * 2);
        if (star.kind === 5) context.stroke(); else context.fill();
      }
    });

    if (wrapper.dataset.scene === 'ready' && scene3d) {
      scene3d.render(time, reduced.matches);
      context.globalAlpha = 1; canvas.dataset.ready = 'true';
      return;
    }
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    let activeFigure = -1;
    for (let index = 0; index < points.length; index++) {
      const p = points[index];
      const x = p.x * cy + p.z * sy, depth = p.z * cy - p.x * sy;
      const y = p.y * cp - depth * sp;
      const perspective = 3.8 / (3.8 + depth);
      let px = centerX + x * scale * perspective;
      let py = centerY + y * scale * perspective * breathing;
      if (moving && pointer) {
        const dx = px - pointer.x, dy = py - pointer.y, distance = Math.hypot(dx, dy);
        if (distance > .1 && distance < 45) {
          const push = (1 - distance / 45) ** 2 * 3.5;
          px += dx / distance * push; py += dy / distance * push;
        }
      }
      const normalDepth = (p.normal[2] * cy - p.normal[0] * sy) * cp + p.normal[1] * sp;
      const rim = (1 - Math.abs(normalDepth)) ** 6;
      const light = normalDepth > .15 ? .12 : .4 + Math.max(0, -normalDepth) * .42 + rim * .28;
      context.globalAlpha = clamp(light + accent * .08 + p.detail * .12, 0, .98) * (compact ? .24 : 1);
      if (activeFigure !== p.figure) { activeFigure = p.figure; context.fillStyle = palette[p.figure + 1]; }
      const radius = p.size + rim * .08 + p.detail * .1;
      context.beginPath(); context.arc(px, py, radius, 0, Math.PI * 2); context.fill();
    }
    context.globalAlpha = 1;
    canvas.dataset.ready = 'true';
  }

  const sceneVisible = () => visible || wrapper.dataset.expanded === 'true';
  function tick(now) {
    frame = 0;
    if (reduced.matches || !sceneVisible() || document.hidden) { update(); return; }
    if (now - lastFrame >= 1000 / 30) {
      if (previousTime) clock += Math.min(now - previousTime, 80);
      previousTime = now;
      lastFrame = now - ((now - lastFrame) % (1000 / 30));
      draw(clock);
    }
    if (sceneVisible() && !document.hidden && !reduced.matches) frame = requestAnimationFrame(tick);
  }
  function update() {
    cancelAnimationFrame(frame); frame = 0; previousTime = 0;
    if (reduced.matches) { wrapper.dataset.motion = 'reduced'; draw(0); return; }
    if (!sceneVisible() || document.hidden) { scene3d?.cancelDrag(); wrapper.dataset.motion = 'paused'; return; }
    wrapper.dataset.motion = 'running'; frame = requestAnimationFrame(tick);
  }
  function resize() {
    const bounds = wrapper.getBoundingClientRect();
    width = bounds.width; height = bounds.height;
    // Supersample even ordinary displays so subpixel particles retain crisp edges.
    const ratio = clamp(devicePixelRatio || 1, 2, 3);
    canvas.width = Math.max(1, Math.round(width * ratio));
    canvas.height = Math.max(1, Math.round(height * ratio));
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    scene3d?.resize();
    draw(reduced.matches ? 0 : clock);
  }
  function setFocus(value) {
    focus = value || '';
    if (focus) wrapper.dataset.focus = focus;
    else delete wrapper.dataset.focus;
    if (!frame) draw(reduced.matches ? 0 : clock);
  }
  const emphasis = element => element instanceof Element ? element.closest('.research-emphasis[data-research-focus]') : null;
  wrapper.addEventListener('pointermove', event => {
    if (!finePointer.matches || event.pointerType === 'touch' || reduced.matches) return;
    const bounds = wrapper.getBoundingClientRect();
    pointer = { x: event.clientX - bounds.left, y: event.clientY - bounds.top };
  }, { passive: true });
  wrapper.addEventListener('pointerleave', () => { pointer = null; setFocus(emphasis(document.activeElement)?.dataset.researchFocus); });
  wrapper.addEventListener('pointerover', event => {
    const target = emphasis(event.target);
    if (target) setFocus(target.dataset.researchFocus);
  });
  wrapper.addEventListener('pointerout', event => {
    if (emphasis(event.target) && !emphasis(event.relatedTarget)) setFocus(emphasis(document.activeElement)?.dataset.researchFocus);
  });
  wrapper.addEventListener('focusin', event => setFocus(emphasis(event.target)?.dataset.researchFocus));
  wrapper.addEventListener('focusout', event => setFocus(emphasis(event.relatedTarget)?.dataset.researchFocus));
  reduced.addEventListener('change', () => { pointer = null; update(); });
  wideLayout.addEventListener('change', resize);
  window.addEventListener('themechange', readPalette);
  wrapper.addEventListener('sceneviewchange', update);
  document.addEventListener('visibilitychange', update);
  window.addEventListener('pagehide', () => { visible = false; update(); });
  window.addEventListener('pageshow', () => {
    const bounds = wrapper.getBoundingClientRect();
    visible = bounds.bottom > 0 && bounds.top < innerHeight; update();
  });
  if ('ResizeObserver' in window) new ResizeObserver(resize).observe(wrapper);
  else window.addEventListener('resize', resize);
  if ('IntersectionObserver' in window) new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; update(); }).observe(wrapper);
  else visible = true;
  readPalette(); resize(); update();
  if ('IntersectionObserver' in window) {
    const loader = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) { loader.disconnect(); loadScene(); }
    }, { rootMargin: '160px' });
    loader.observe(wrapper);
  } else loadScene();
})();
