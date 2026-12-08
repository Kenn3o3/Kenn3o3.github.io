/* A decorative point-cloud study. The research remains ordinary, visible text. */
(() => {
  const canvas = document.querySelector('.research-stars');
  const wrapper = canvas?.closest('.research-atmosphere');
  const context = canvas?.getContext('2d');
  if (!wrapper || !context) return;

  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const finePointer = matchMedia('(hover: hover) and (pointer: fine)');
  const wideLayout = matchMedia('(min-width: 1101px)');
  const points = [];
  const density = 2.4;
  let seed = 714203;
  const random = () => {
    seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
    return (seed >>> 0) / 4294967296;
  };
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

  function point(x, y, z, figure, detail = 0) {
    points.push({ x, y, z, figure, detail, phase: random() * Math.PI * 2, size: .30 + random() * .34 });
  }
  function ellipsoid(center, radius, count, figure, detail = 0) {
    for (let i = 0; i < Math.ceil(count * density); i++) {
      const latitude = random() * 2 - 1;
      const longitude = random() * Math.PI * 2;
      const circle = Math.sqrt(1 - latitude * latitude);
      const depth = random() < .78 ? 1 : Math.cbrt(random());
      point(center[0] + radius[0] * circle * Math.cos(longitude) * depth,
        center[1] + radius[1] * latitude * depth,
        center[2] + radius[2] * circle * Math.sin(longitude) * depth, figure, detail);
    }
  }
  function limb(start, end, radius, count, figure) {
    const direction = end.map((value, index) => value - start[index]);
    const length = Math.hypot(...direction);
    const axis = direction.map(value => value / length);
    const normalLength = Math.hypot(axis[0], axis[1]) || 1;
    const normal = [-axis[1] / normalLength, axis[0] / normalLength, 0];
    const side = [-axis[2] * normal[1], axis[2] * normal[0], axis[0] * normal[1] - axis[1] * normal[0]];
    for (let i = 0; i < Math.ceil(count * density); i++) {
      const along = random(), angle = random() * Math.PI * 2;
      const taper = .73 + .27 * Math.sin(Math.PI * along);
      const radial = radius * taper * (random() < .85 ? 1 : Math.sqrt(random()));
      const p = start.map((value, index) => value + direction[index] * along
        + normal[index] * Math.cos(angle) * radial + side[index] * Math.sin(angle) * radial);
      point(...p, figure);
    }
  }
  function box(center, size, count, figure, detail = 0) {
    for (let i = 0; i < Math.ceil(count * density); i++) {
      const p = [random() - .5, random() - .5, random() - .5];
      const side = Math.floor(random() * 3);
      p[side] = random() < .5 ? -.5 : .5;
      point(...p.map((value, index) => center[index] + value * size[index]), figure, detail);
    }
  }
  function robotSegment(start, end, width, count) {
    const dx = end[0] - start[0], dy = end[1] - start[1];
    const length = Math.hypot(dx, dy), nx = -dy / length, ny = dx / length;
    for (let i = 0; i < Math.ceil(count * density); i++) {
      const along = .08 + random() * .84;
      let across = (random() - .5) * width, depth = (random() - .5) * width * .9;
      if (random() < .5) across = (random() < .5 ? -.5 : .5) * width;
      else depth = (random() < .5 ? -.45 : .45) * width;
      point(start[0] + dx * along + nx * across, start[1] + dy * along + ny * across,
        start[2] + (end[2] - start[2]) * along + depth, 1);
    }
  }

  // Rounded, connected volumes give the person a readable silhouette.
  const h = -.57;
  ellipsoid([h, -.81, 0], [.145, .19, .14], 150, 0);
  ellipsoid([h + .12, -.8, -.018], [.045, .055, .055], 22, 0);
  ellipsoid([h, -.62, 0], [.065, .095, .075], 35, 0);
  ellipsoid([h, -.31, 0], [.22, .29, .13], 210, 0);
  ellipsoid([h, -.015, .015], [.165, .15, .125], 85, 0);
  const humanArms = [
    [[h - .19, -.48, 0], [h - .28, -.16, -.025], [h - .28, .13, -.05]],
    [[h + .18, -.47, 0], [h + .31, -.23, -.05], [h + .47, -.31, -.04]]
  ];
  humanArms.forEach(([shoulder, elbow, hand]) => {
    limb(shoulder, elbow, .063, 62, 0); limb(elbow, hand, .05, 55, 0);
    ellipsoid(hand, [.048, .074, .041], 32, 0);
  });
  [-1, 1].forEach(sign => {
    const hip = [h + sign * .09, .05, .015];
    const knee = [h + sign * .105, .43, 0];
    const ankle = [h + sign * .125, .81, -.015];
    limb(hip, knee, .087, 95, 0); limb(knee, ankle, .059, 80, 0);
    ellipsoid([ankle[0] + .025, .87, -.04], [.084, .052, .135], 48, 0);
  });

  // Flat panels, open joint gaps and small face lights distinguish the robot.
  const r = .54;
  box([r, -.8, 0], [.275, .265, .23], 135, 1);
  box([r, -.63, 0], [.08, .07, .085], 20, 1);
  box([r, -.365, 0], [.355, .405, .21], 180, 1);
  box([r, -.065, 0], [.24, .135, .19], 60, 1);
  ellipsoid([r, -.43, -.112], [.048, .048, .012], 24, 1, 1);
  [-1, 1].forEach(sign => {
    ellipsoid([r + sign * .065, -.815, -.122], [.024, .018, .009], 18, 1, 2);
    const shoulder = [r + sign * .235, -.48, 0];
    const elbow = sign < 0 ? [r - .31, -.17, -.04] : [r + .31, -.15, 0];
    const hand = sign < 0 ? [r - .45, -.29, -.04] : [r + .3, .12, -.035];
    robotSegment(shoulder, elbow, .11, 58); robotSegment(elbow, hand, .09, 52);
    [shoulder, elbow].forEach(joint => ellipsoid(joint, [.071, .071, .071], 35, 1));
    box(hand, [.1, .12, .085], 34, 1);
    const hip = [r + sign * .09, .035, 0], knee = [r + sign * .115, .41, 0];
    const ankle = [r + sign * .125, .79, -.01];
    robotSegment(hip, knee, .135, 83); robotSegment(knee, ankle, .11, 73);
    ellipsoid(knee, [.075, .067, .075], 32, 1);
    box([ankle[0], .87, -.055], [.17, .105, .24], 58, 1);
  });

  const stars = Array.from({ length: 130 }, (_, i) => ({
    x: random(), y: random(), radius: .45 + random() * .65,
    phase: random() * Math.PI * 2, cross: i % 13 === 0
  }));
  let width = 0, height = 0, visible = false, frame = 0, lastFrame = 0;
  let clock = 0, previousTime = 0, pointer = null, yaw = 0, pitch = 0;
  let focus = '', accent = 0;
  let palette;
  function readPalette() {
    const styles = getComputedStyle(wrapper);
    palette = ['star', 'human', 'robot'].map(name => styles.getPropertyValue(`--kw-${name}`).trim());
    draw(reduced.matches ? 0 : clock);
  }

  function draw(time) {
    if (!width || !height) return;
    context.globalAlpha = 1;
    context.clearRect(0, 0, width, height);
    const compact = !wideLayout.matches;
    const region = Math.min(compact ? 218 : 220, width * (compact ? .68 : .42));
    const scale = Math.min(region / 2.06, height / 2.28);
    const centerX = compact ? width / 2 : width - region * .49;
    const centerY = height / 2;
    const moving = !reduced.matches;
    const desiredYaw = moving ? Math.sin(time * .00013) * .09 + (pointer ? (pointer.x / width - .5) * .14 : 0) : -.035;
    const desiredPitch = moving && pointer ? (pointer.y / height - .5) * .04 : 0;
    yaw += (desiredYaw - yaw) * .055; pitch += (desiredPitch - pitch) * .055;
    accent += ((focus ? 1 : 0) - accent) * (moving ? .09 : 1);
    const breathing = moving ? 1 + Math.sin(time * .0007) * .006 : 1;

    context.strokeStyle = context.fillStyle = palette[0];
    stars.forEach(star => {
      const drift = moving ? Math.sin(time * .00025 + star.phase) : 0;
      const x = star.x * width + drift * 2;
      const y = star.y * height + (moving ? Math.cos(time * .0002 + star.phase) * 2 : 0);
      // Keep a clear star field around the prose, with quieter points behind words.
      const outsideProse = compact ? star.x < .055 || star.x > .945 : x > width - 215;
      const edge = star.y < .06 || star.y > .94;
      context.globalAlpha = (outsideProse || edge ? .76 : .28) * (moving ? .85 + Math.sin(time * .0008 + star.phase) * .15 : 1);
      if (star.cross) {
        const radius = 2.2 + star.radius;
        context.lineWidth = .8; context.beginPath();
        context.moveTo(x - radius, y); context.lineTo(x + radius, y);
        context.moveTo(x, y - radius); context.lineTo(x, y + radius); context.stroke();
      } else {
        context.beginPath(); context.arc(x, y, star.radius, 0, Math.PI * 2); context.fill();
      }
    });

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
      const front = clamp((.23 - depth) / .46, 0, 1);
      const shimmer = moving ? .94 + Math.sin(time * .001 + p.phase) * .06 : 1;
      context.globalAlpha = clamp((.26 + front * .72 + accent * .10 + p.detail * .11) * shimmer, 0, .98) * (compact ? .22 : 1);
      if (activeFigure !== p.figure) { activeFigure = p.figure; context.fillStyle = palette[p.figure + 1]; }
      const radius = p.size + p.detail * .12;
      context.beginPath(); context.arc(px, py, radius, 0, Math.PI * 2); context.fill();
    }
    context.globalAlpha = 1;
    canvas.dataset.ready = 'true';
  }

  function tick(now) {
    frame = 0;
    if (reduced.matches || !visible || document.hidden) { update(); return; }
    if (now - lastFrame >= 1000 / 30) {
      if (previousTime) clock += Math.min(now - previousTime, 80);
      previousTime = now;
      lastFrame = now - ((now - lastFrame) % (1000 / 30));
      draw(clock);
    }
    if (visible && !document.hidden && !reduced.matches) frame = requestAnimationFrame(tick);
  }
  function update() {
    cancelAnimationFrame(frame); frame = 0; previousTime = 0;
    if (reduced.matches) { wrapper.dataset.motion = 'reduced'; draw(0); return; }
    if (!visible || document.hidden) { wrapper.dataset.motion = 'paused'; return; }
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
})();
