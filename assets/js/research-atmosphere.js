/* The hero follows native page scrolling. Its CSS grid remains when WebGL is unavailable. */
(() => {
  const wrapper = document.querySelector('.research-atmosphere');
  if (!wrapper) return;

  const host = wrapper.querySelector('.research-figures');
  const contact = document.querySelector('#contact');
  const sidebar = document.querySelector('.academic-sidebar');
  const sourceURL = new URL(document.currentScript.src);
  const sceneURL = new URL('research-3d.min.js', sourceURL);
  sceneURL.search = sourceURL.search;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const stacked = matchMedia('(max-width: 800px)');
  const ambientInterval = 1000 / 30;
  let scene, canvas, visible = false, dirty = false, placed = false;
  let layout, distance = 0;
  let frame = 0, previousTime = 0, nextAmbient = 0, clock = 0;
  let start = 0, span = 0, target = 0, progress = 0;

  async function loadScene() {
    wrapper.dataset.scene = 'loading';
    try {
      canvas = document.createElement('canvas');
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

  const unit = x => Math.min(1, Math.max(0, x));
  const smooth = x => unit(x) ** 2 * (3 - 2 * unit(x));
  const mix = (a, b, t) => a + (b - a) * t;

  // Cache document coordinates so scrolling doesn't trigger layout reads.
  function measure() {
    const box = wrapper.getBoundingClientRect();
    const art = host.getBoundingClientRect();
    const right = sidebar.getBoundingClientRect();
    const end = contact.getBoundingClientRect();
    const width = document.documentElement.clientWidth;
    const compact = stacked.matches;
    start = Math.max(0, scrollY + box.bottom - innerHeight);
    span = compact ? 145 : 76;
    const bottom = Math.max(1, document.documentElement.scrollHeight - innerHeight - start - span);
    const diameter = Math.min(art.width, art.height) * .8;
    const radius = compact ? Math.min(width * .52, 240) : Math.min(385, width * .25, innerHeight * .42);
    layout = {
      width: art.width, height: art.height, bottom, compact,
      enterSpan: Math.min(compact ? 345 : 510, bottom * .38),
      exitSpan: Math.min(compact ? 220 : 400, bottom * .36),
      contentEdge: right.right,
      x: art.left + art.width / 2, y: scrollY + art.top + art.height / 2 - start - span,
      edge: Math.min(width + radius * .12, right.right + Math.max(radius * .45, (width - right.right) / 2)),
      radius, scale: radius * 2 / diameter,
      finalX: right.left + right.width / 2,
      finalY: scrollY + end.bottom - (bottom + start + span) - (compact ? 44 : end.height / 2),
      finalScale: (compact ? 120 : Math.min(214, right.width * .72)) / diameter
    };
    readScroll();
    if (placed) requestRender();
  }

  function readScroll() {
    const value = unit((scrollY - start) / span);
    const { bottom, compact, enterSpan, exitSpan } = layout;
    let offset = reduced.matches ? 0 : Math.min(bottom, Math.max(0, scrollY - start - span));
    // Keep the middle of a long mobile page static, even while scrolling.
    if (compact && offset >= enterSpan && offset <= bottom - exitSpan) offset = bottom / 2;
    if (target === value && distance === offset) return;
    target = value;
    distance = offset;
    requestRender();
  }

  function placeCanvas() {
    if (!distance) {
      if (placed) {
        canvas.removeAttribute('style');
        scene.setBackground(false);
        placed = false;
      }
      return;
    }
    const { width, height, bottom, compact, x, y, edge, radius, scale, finalX, finalY, finalScale } = layout;
    const enter = smooth(distance / layout.enterSpan);
    const travel = compact ? .5 : distance / bottom;
    const finish = smooth(1 - (bottom - distance) / layout.exitSpan);
    const cx = mix(mix(x, edge + radius * .08 * Math.sin(travel * 5), enter), finalX, finish);
    const middleY = mix(y, innerHeight * (.46 + .19 * travel), enter);
    // On a phone, approach the signature from below the links as they rise.
    const cy = compact ? mix(middleY, finalY + bottom - distance, smooth(2 * finish)) : mix(middleY, finalY, finish);
    const size = mix(mix(1, scale, enter), finalScale, finish);
    const fade = smooth(enter * 2.75);
    const tint = mix(1, compact ? .18 : .54, fade);
    const boundary = compact ? -.25 : 2 * (layout.contentEdge - cx) / (width * size);
    scene.setBackground(true, compact ? 0 : travel * 2.5, finish, fade * (1 - finish), boundary);
    canvas.style.width = width + 'px';
    canvas.style.height = height + 'px';
    canvas.style.transform = `translate3d(${cx - width / 2}px, ${cy - height / 2}px, 0) scale(${size})`;
    canvas.style.opacity = mix(tint, .92, finish ** (compact ? 5 : 3));
    placed = true;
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
    return !document.hidden && wrapper.dataset.scene === 'ready' && (visible || distance > 0 || placed);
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
    placeCanvas();
    scene.render(reduced.matches ? 0 : clock, reduced.matches);
  }

  // Only the greeting needs an idle loop. In the margin, motion is driven
  // by native scroll events and stops completely while the reader is still.
  function tick(now) {
    frame = 0;
    if (!active()) return;
    // A queued frame can see the new preference before its change event.
    if (reduced.matches !== (wrapper.dataset.motion === 'reduced')) {
      update();
      return;
    }
    const delta = previousTime ? Math.min(now - previousTime, 80) : 0;
    previousTime = now;
    if (progress !== target) {
      // Keep the merge visible even when a mouse wheel crosses it in one event.
      const step = reduced.matches || distance > 360 ? 1 : delta / 480;
      setProgress(progress < target ? Math.min(progress + step, target) : Math.max(progress - step, target));
      dirty = true;
    }
    const ambient = !reduced.matches && !distance && visible;
    if (ambient) {
      clock += delta;
      if (now + .5 >= nextAmbient) {
        nextAmbient = (Math.floor((now + .5) / ambientInterval) + 1) * ambientInterval;
        dirty = true;
      }
    }
    if (dirty) paint();
    if (ambient || progress !== target) schedule();
    else previousTime = 0;
  }

  function update() {
    cancelAnimationFrame(frame); frame = 0; previousTime = 0;
    wrapper.dataset.motion = document.hidden ? 'paused' : reduced.matches ? 'reduced' : visible ? 'running' : 'paused';
    measure();
    if (!active()) { scene?.cancelDrag(); return; }
    setProgress(target);
    requestRender();
  }

  reduced.addEventListener('change', update);
  window.addEventListener('scroll', readScroll, { passive: true });
  window.addEventListener('resize', measure);
  if ('ResizeObserver' in window) new ResizeObserver(measure).observe(document.body);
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
    const loader = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) { loader.disconnect(); loadScene(); }
    }, { rootMargin: '160px' });
    loader.observe(wrapper);
    // Deep links and restored scroll positions can bypass the hero entirely.
    loader.observe(document.querySelector('.academic-columns'));
    loader.observe(contact);
  } else {
    visible = true;
    loadScene();
  }
})();
