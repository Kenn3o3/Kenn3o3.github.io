/* A six-second illustration. Reading the research never depends on playback. */
(() => {
  const demo = document.querySelector('.learning-demo');
  if (!demo) return;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const button = demo.querySelector('.demo-replay');
  const humanArm = demo.querySelector('.human-arm');
  const robotArm = demo.querySelector('.robot-arm');
  const elbow = demo.querySelector('.robot-elbow');
  const gripper = demo.querySelector('.robot-gripper');
  const humanObject = demo.querySelector('.human-object');
  const robotObject = demo.querySelector('.robot-object');
  const reading = demo.querySelector('.human-reading');
  const placed = demo.querySelector('.robot-placed');
  const transfer = demo.querySelector('.demo-transfer');
  let visible = false, started = false, elapsed = 0, previous = 0, frame = 0;
  const clamp = value => Math.max(0, Math.min(1, value));
  const smooth = value => { const t = clamp(value); return t * t * (3 - 2 * t); };

  function position(progress, offset, lift = 0) {
    const t = smooth(progress);
    return { x: 152 + offset + 69 * t, y: 143 - 42 * Math.sin(Math.PI * t) - lift * t };
  }
  function arm(path, shoulder, target) {
    const x = target.x + 9, y = target.y - 2;
    const dx = x - shoulder, dy = y - 86, distance = Math.hypot(dx, dy);
    const angle = Math.atan2(dy, dx) - Math.acos(Math.max(-1, Math.min(1, (distance * distance + 72 * 72 - 69 * 69) / (2 * distance * 72))));
    const joint = { x: shoulder + 72 * Math.cos(angle), y: 86 + 72 * Math.sin(angle) };
    path.setAttribute('d', `M${shoulder} 86L${joint.x} ${joint.y}L${x} ${y}`);
    return joint;
  }
  function draw(time) {
    const human = position(time / 1900, 0);
    const second = time >= 4100;
    const robot = position((time - (second ? 4300 : 2300)) / 1700, 380, second ? 19 : 0);
    for (const [object, point] of [[humanObject, human], [robotObject, robot]]) {
      object.setAttribute('x', point.x); object.setAttribute('y', point.y);
    }
    arm(humanArm, 98, human);
    const joint = arm(robotArm, 478, robot);
    elbow.setAttribute('cx', joint.x); elbow.setAttribute('cy', joint.y);
    gripper.setAttribute('d', `M${robot.x + 2} ${robot.y - 5}v8M${robot.x + 16} ${robot.y - 5}v8`);
    const rest = smooth((time - 1950) / 350);
    humanArm.style.opacity = 1 - rest;
    reading.style.opacity = rest;
    placed.style.opacity = second ? 1 : 0;
    transfer.style.opacity = time > 1450 && time < 2350 ? Math.sin((time - 1450) / 900 * Math.PI) : 0;
  }
  function stop() { cancelAnimationFrame(frame); frame = 0; previous = 0; }
  function complete() { stop(); elapsed = 6000; demo.dataset.phase = 'complete'; draw(6000); }
  function tick(now) {
    frame = 0;
    if (previous) elapsed += now - previous;
    previous = now;
    draw(Math.min(elapsed, 6000));
    if (elapsed >= 6000) complete();
    else frame = requestAnimationFrame(tick);
  }
  function update() {
    if (reduced.matches) { complete(); return; }
    if (!visible || document.hidden) { stop(); return; }
    if (!started) { started = true; elapsed = 0; demo.dataset.phase = 'playing'; }
    if (demo.dataset.phase === 'playing' && !frame) frame = requestAnimationFrame(tick);
  }
  button.hidden = false;
  button.addEventListener('click', () => {
    if (reduced.matches) { complete(); return; }
    stop(); started = true; elapsed = 0; draw(0); demo.dataset.phase = 'playing'; update();
  });
  reduced.addEventListener('change', update);
  document.addEventListener('visibilitychange', update);
  new IntersectionObserver(entries => { visible = entries[0].isIntersecting; update(); }, { threshold: .3 }).observe(demo);
  if (reduced.matches) complete();
})();
