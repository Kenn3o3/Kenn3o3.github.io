/* The hero follows native page scrolling. Its CSS grid remains when WebGL is unavailable. */
(() => {
  const wrapper = document.querySelector('.research-atmosphere');
  if (!wrapper) return;

  const sourceURL = new URL(document.currentScript.src);
  const sceneURL = new URL('research-3d.min.js', sourceURL);
  sceneURL.search = sourceURL.search;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const stacked = matchMedia('(max-width: 800px)');
  const ambientInterval = 1000 / 30;
  let scene, visible = false, dirty = false;
  let frame = 0, previousTime = 0, nextAmbient = 0, clock = 0;
  let start = 0, span = 0, target = 0, progress = 0;

  async function loadScene() {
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
      scene = await mountResearchScene(wrapper, {
        context: gl, models: [human, robot], requestRender, seekProgress,
        isReduced: () => reduced.matches
      });
      wrapper.dataset.scene = 'ready';
      update();
    } catch {
      wrapper.dataset.scene = 'fallback';
    }
  }

  function measure() {
    // Short screens should see the pair before it begins to merge.
    const box = wrapper.getBoundingClientRect();
    start = Math.max(0, window.scrollY + box.top + box.height - innerHeight);
    span = stacked.matches ? 145 : 76;
    readScroll();
  }

  function readScroll() {
    const value = Math.max(0, Math.min(1, (window.scrollY - start) / span));
    if (target === value) return;
    target = value;
    requestRender();
  }

  function setProgress(value) {
    progress = value;
    wrapper.dataset.researchProgress = value.toFixed(3);
    scene?.setProgress(value);
  }

  function seekProgress(value) {
    const top = value <= 0 ? 0 : Math.ceil(start + Math.min(value, 1) * span);
    window.scrollTo({ top, behavior: 'instant' });
    readScroll();
    setProgress(target);
  }

  function active() {
    return visible && !document.hidden && wrapper.dataset.scene === 'ready';
  }
  function schedule() {
    if (!frame && active()) frame = requestAnimationFrame(tick);
  }
  function requestRender() {
    dirty = true;
    schedule();
  }
  function paint() {
    dirty = false;
    scene.render(reduced.matches ? 0 : clock, reduced.matches);
  }

  // Batch input into a single frame. Only idle animation is rate limited.
  function tick(now) {
    frame = 0;
    if (!active()) return;
    // A pending frame can see a media change before the change event arrives.
    if (reduced.matches !== (wrapper.dataset.motion === 'reduced')) {
      update();
      return;
    }
    const delta = previousTime ? Math.min(now - previousTime, 80) : 0;
    previousTime = now;
    if (progress !== target) {
      // A mouse wheel can traverse the whole hero in one event. Limit only the
      // model's speed so the intermediate poses still appear, never the scroll.
      const step = reduced.matches ? 1 : delta / 480;
      setProgress(progress < target ? Math.min(progress + step, target) : Math.max(progress - step, target));
      dirty = true;
    }
    if (!reduced.matches) {
      clock += delta;
      if (now + .5 >= nextAmbient) {
        nextAmbient = (Math.floor((now + .5) / ambientInterval) + 1) * ambientInterval;
        dirty = true;
      }
      schedule();
    }
    if (dirty) paint();
  }

  function update() {
    cancelAnimationFrame(frame); frame = 0; previousTime = 0;
    wrapper.dataset.motion = reduced.matches ? 'reduced' : active() ? 'running' : 'paused';
    if (!active()) { scene?.cancelDrag(); return; }
    measure();
    setProgress(target);
    requestRender();
  }

  reduced.addEventListener('change', update);
  window.addEventListener('scroll', readScroll, { passive: true });
  window.addEventListener('resize', measure);
  window.addEventListener('themechange', () => {
    scene?.setTheme();
    if (active()) paint();
  });
  document.addEventListener('visibilitychange', update);
  window.addEventListener('pagehide', () => { visible = false; update(); });
  window.addEventListener('pageshow', () => {
    const bounds = wrapper.getBoundingClientRect();
    visible = bounds.bottom > 0 && bounds.top < innerHeight;
    update();
  });

  measure();
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; update(); }).observe(wrapper);
    const loader = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) { loader.disconnect(); loadScene(); }
    }, { rootMargin: '160px' });
    loader.observe(wrapper);
  } else {
    visible = true;
    loadScene();
  }
})();
