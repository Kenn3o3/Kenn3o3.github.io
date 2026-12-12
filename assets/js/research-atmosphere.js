/* Stars stay visible while the optional 3D artwork loads. Research text is always readable. */
(() => {
  const canvas = document.querySelector('.research-stars');
  const wrapper = canvas?.closest('.research-atmosphere');
  const context = canvas?.getContext('2d');
  if (!wrapper || !context) return;
  const prose = wrapper.querySelector('.research-prose');
  const [goal, current] = prose.querySelectorAll('.research-topic');
  const sourceURL = new URL(document.currentScript.src);
  const sceneURL = new URL('research-3d.min.js', sourceURL);
  sceneURL.search = sourceURL.search;
  let scene3d = null;

  async function loadScene() {
    if (wrapper.dataset.scene) return;
    wrapper.dataset.scene = 'loading';
    try {
      const canvas = document.createElement('canvas');
      const gl = canvas.getContext('webgl2', { alpha: true, antialias: true, powerPreference: 'low-power' });
      if (!gl) throw new Error('WebGL2 unavailable');
      const model = async url => {
        const response = await fetch(url);
        if (!response.ok) throw new Error('Model unavailable');
        return response.arrayBuffer();
      };
      const [{ mountResearchScene }, human, robot] = await Promise.all([
        import(sceneURL.href), model(wrapper.dataset.humanModel), model(wrapper.dataset.robotModel)
      ]);
      scene3d = await mountResearchScene(wrapper, {
        context: gl, models: [human, robot], requestRender,
        isReduced: () => reduced.matches,
        seekProgress
      });
      scene3d.setProgress(readingProgress);
      wrapper.dataset.scene = 'ready';
      paintScene();
    } catch {
      wrapper.dataset.scene = 'fallback';
    }
  }

  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const wideLayout = matchMedia('(min-width: 1101px)');
  let seed = 714203;
  const random = () => {
    seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
    return (seed >>> 0) / 4294967296;
  };
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

  const stars = Array.from({ length: 144 }, (_, i) => ({
    x: random(), y: random(), radius: .45 + random() * .65,
    phase: random() * Math.PI * 2, kind: i % 20 < 5 ? i % 20 + 1 : 0,
    speed: .65 + random() * .95, travel: 1.8 + random() * 2.5
  }));
  const ambientInterval = 1000 / 30;
  let width = 0, height = 0, visible = false, frame = 0, nextAmbient = 0;
  let clock = 0, previousTime = 0;
  let readingProgress = -1, scrolled = false, sceneDirty = false;
  let starColor;

  function readingWindow() {
    return {
      // Start as Current Research approaches the middle of the viewport.
      start: Math.min(window.innerHeight * .5, 530),
      span: clamp(goal.offsetHeight * .72, 90, 190),
      top: current.getBoundingClientRect().top
    };
  }

  function updateReadingProgress(refresh = false) {
    const { start, span, top } = readingWindow();
    const progress = clamp((start - top) / span, 0, 1);
    if (!refresh && progress === readingProgress) return false;
    readingProgress = progress;
    const markerTop = goal.offsetTop + (current.offsetTop - goal.offsetTop) * progress;
    const markerHeight = goal.offsetHeight + (current.offsetHeight - goal.offsetHeight) * progress;
    const artProgress = reduced.matches ? Number(progress >= .5) : progress;
    const goalCenter = goal.offsetTop + goal.offsetHeight / 2;
    const currentCenter = current.offsetTop + current.offsetHeight / 2;
    const artInset = Math.min(height / 2, .44 * Math.min(width + 40, 500));
    const artCenter = clamp(prose.offsetTop + goalCenter + (currentCenter - goalCenter) * artProgress, artInset, height - artInset);
    wrapper.style.setProperty('--research-focus', `${progress * 100}%`);
    wrapper.style.setProperty('--research-marker-top', `${markerTop}px`);
    wrapper.style.setProperty('--research-marker-height', `${markerHeight}px`);
    wrapper.style.setProperty('--research-art-center', `${artCenter}px`);
    wrapper.dataset.researchProgress = progress.toFixed(3);
    scene3d?.setProgress(progress);
    return true;
  }

  function seekProgress(progress) {
    const { start, span, top } = readingWindow();
    const destination = window.scrollY + top - start + clamp(progress, 0, 1) * span;
    window.scrollTo({ top: progress <= 0 ? Math.floor(destination) : Math.ceil(destination), behavior: 'instant' });
    updateReadingProgress();
  }

  window.addEventListener('scroll', () => {
    scrolled = true;
    schedule();
  }, { passive: true });
  function readPalette() {
    const styles = getComputedStyle(wrapper);
    starColor = styles.getPropertyValue('--kw-star').trim();
    scene3d?.setTheme();
    drawStars(reduced.matches ? 0 : clock);
    paintScene();
  }

  function drawStars(time) {
    if (!width || !height) return;
    context.globalAlpha = 1;
    context.clearRect(0, 0, width, height);
    const compact = !wideLayout.matches;
    const moving = !reduced.matches;

    context.strokeStyle = context.fillStyle = starColor;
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

    context.globalAlpha = 1;
    if (!canvas.dataset.ready) canvas.dataset.ready = 'true';
  }

  // Input and the ambient animation share a frame. Only the latter repaints stars.
  function schedule() {
    if (!frame && visible && !document.hidden) frame = requestAnimationFrame(tick);
  }
  function requestRender() {
    sceneDirty = true;
    schedule();
  }
  function paintScene() {
    sceneDirty = false;
    if (wrapper.dataset.scene === 'ready') scene3d.render(reduced.matches ? 0 : clock, reduced.matches);
  }
  function tick(now) {
    frame = 0;
    if (!visible || document.hidden) return;
    // A pending frame may read the new media preference before its change event.
    if (reduced.matches !== (wrapper.dataset.motion === 'reduced')) {
      updateReadingProgress(true);
      update();
      return;
    }
    if (scrolled && updateReadingProgress()) sceneDirty = true;
    scrolled = false;
    if (!reduced.matches) {
      if (previousTime) clock += Math.min(now - previousTime, 80);
      previousTime = now;
      if (now + .5 >= nextAmbient) {
        nextAmbient = (Math.floor((now + .5) / ambientInterval) + 1) * ambientInterval;
        drawStars(clock);
        sceneDirty = true;
      }
      schedule();
    }
    if (sceneDirty) paintScene();
  }
  function update() {
    cancelAnimationFrame(frame); frame = 0; previousTime = 0;
    const active = visible && !document.hidden;
    wrapper.dataset.motion = reduced.matches ? 'reduced' : active ? 'running' : 'paused';
    if (!active) { scene3d?.cancelDrag(); return; }
    updateReadingProgress();
    if (reduced.matches) drawStars(0);
    requestRender();
  }
  function resize() {
    const bounds = wrapper.getBoundingClientRect();
    width = bounds.width; height = bounds.height;
    // Supersample even ordinary displays so subpixel particles retain crisp edges.
    const ratio = clamp(devicePixelRatio || 1, 2, 3);
    canvas.width = Math.max(1, Math.round(width * ratio));
    canvas.height = Math.max(1, Math.round(height * ratio));
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    updateReadingProgress(true);
    drawStars(reduced.matches ? 0 : clock);
    requestRender();
  }
  reduced.addEventListener('change', () => { updateReadingProgress(true); update(); });
  wideLayout.addEventListener('change', resize);
  window.addEventListener('themechange', readPalette);
  document.addEventListener('visibilitychange', update);
  window.addEventListener('pagehide', () => { visible = false; update(); });
  window.addEventListener('pageshow', () => {
    const bounds = wrapper.getBoundingClientRect();
    updateReadingProgress(true);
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
