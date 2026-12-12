/* The hero follows native page scrolling. Its CSS grid remains when WebGL is unavailable. */
import './research-interests.js';
import { observeFootage } from './research-banner.js';

(() => {
  const wrapper = document.querySelector('.research-atmosphere');
  if (!wrapper) return;

  const host = wrapper.querySelector('.research-figures');
  const banner = document.querySelector('.experiment-banner');
  const contact = document.querySelector('#contact');
  const signature = contact.querySelector('.signature-slot');
  const header = document.querySelector('.research-header');
  const sourceURL = new URL(document.currentScript.src);
  const sceneURL = new URL('research-3d.min.js', sourceURL);
  sceneURL.search = sourceURL.search;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const stacked = matchMedia('(max-width: 800px)');
  const ambientInterval = 1000 / 30;
  let scene, canvas, visible = false, dirty = false, placed = false;
  let layout, position = 0, poseDirty = true;
  let frame = 0, previousTime = 0, nextAmbient = 0, clock = 0;
  let start = 0, span = 0, target = 0, progress = 0;

  // Give the illustration first use of the connection. Keep footage
  // independent if the scene fails or takes a long time to load.
  let updateFootage;
  let footageTimer = setTimeout(startFootage, 2000);
  function startFootage() {
    if (!footageTimer) return;
    clearTimeout(footageTimer);
    footageTimer = 0;
    updateFootage = observeFootage(banner, reduced);
  }

  async function loadScene() {
    wrapper.dataset.scene = 'loading';
    try {
      canvas = document.createElement('canvas');
      const gl = canvas.getContext('webgl2', { alpha: true, antialias: false, powerPreference: 'low-power' });
      if (!gl) throw new Error('WebGL2 unavailable');
      const model = async url => {
        const response = await fetch(url, { priority: 'high' });
        if (!response.ok) throw new Error('Model unavailable');
        // Some hosts already apply Content-Encoding: gzip to .gz files.
        const data = await response.arrayBuffer();
        if (new DataView(data).getUint16(0) !== 0x1f8b) return data;
        const stream = new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'));
        return new Response(stream).arrayBuffer();
      };
      const [mountResearchScene, human, robot] = await Promise.all([
        import(sceneURL.href).then(module => module.prepareScene(gl)),
        model(wrapper.dataset.humanModel), model(wrapper.dataset.robotModel)
      ]);
      scene = await mountResearchScene(wrapper, {
        models: [human, robot], requestRender, seekProgress,
        isReduced: () => reduced.matches
      });
      wrapper.dataset.scene = 'ready';
      update();
    } catch {
      wrapper.dataset.scene = 'fallback';
    } finally {
      startFootage();
    }
  }

  const unit = x => Math.min(1, Math.max(0, x));
  const smooth = x => unit(x) ** 2 * (3 - 2 * unit(x));
  const mix = (a, b, t) => a + (b - a) * t;

  // Cache document coordinates so scrolling doesn't trigger layout reads.
  function measure() {
    const box = wrapper.getBoundingClientRect();
    const art = host.getBoundingClientRect();
    const strip = banner.getBoundingClientRect();
    const mark = signature.getBoundingClientRect();
    const headerHeight = header.offsetHeight;
    const width = document.documentElement.clientWidth;
    const compact = stacked.matches;
    start = Math.max(0, scrollY + box.bottom - innerHeight);
    span = compact ? 145 : 76;
    const bottom = Math.max(1, document.documentElement.scrollHeight - innerHeight - start - span);
    const centerY = (headerHeight + innerHeight) / 2;
    const markY = scrollY + mark.top + mark.height / 2 - start - span;
    // In a short landscape viewport the signature passes the center before
    // the end of the page. Finish the morph there and let it move with Contact.
    const landing = Math.min(bottom, markY - centerY);
    const diameter = Math.min(art.width, art.height) * .8;
    const size = Math.min(700, width * .82, Math.max(1, innerHeight - headerHeight) * .84);
    const enterSpan = Math.min(compact ? 345 : 510, landing * .38);
    const unfoldSpan = enterSpan * .5;
    layout = {
      width: Math.ceil(Math.max(strip.width, size * 1.18, art.width)),
      height: Math.ceil(Math.max(art.height, size * 1.18)),
      bottom, compact, centerY, markY, landing, enterSpan, unfoldSpan,
      exitSpan: Math.min(compact ? 315 : 470, landing * .36, innerHeight * .53),
      startY: scrollY + art.top + art.height / 2 - start - span,
      stripY: scrollY + strip.top - start - span,
      waveScale: .92 * strip.width / diameter,
      loopScale: size / diameter,
      finalScale: mark.width / diameter
    };
    poseDirty = true;
    readScroll();
    if (placed) { updateMotion(); requestRender(); }
  }

  function readScroll() {
    const next = Math.min(span + (reduced.matches ? 0 : layout.bottom), Math.max(0, scrollY - start));
    if (next === target) return;
    target = next;
    requestRender();
  }

  function placeCanvas() {
    const distance = Math.max(0, position - span);
    if (!distance) {
      if (placed) {
        canvas.removeAttribute('style');
        scene.setBackground(false);
        placed = false;
      }
      return;
    }
    const { width, height, compact, landing, enterSpan, unfoldSpan, exitSpan,
      startY, stripY, centerY, markY, waveScale, loopScale, finalScale } = layout;
    // The sphere flattens above the footage. Tilt the surface into view
    // as the strip scrolls past, then land the initials above Contact.
    const unfold = unit(distance / unfoldSpan);
    const fold = smooth((distance - .38 * enterSpan) / (.85 * enterSpan));
    const travel = (distance - .8 * enterSpan) / (landing - .7 * (exitSpan + enterSpan));
    const finish = smooth(1 - (landing - distance) / exitSpan);
    const waveY = stripY - unfoldSpan - (compact ? 52 : 62) + (1 - unfold) * unfoldSpan * .76;
    const pathY = mix(mix(startY, waveY, smooth(unfold)), centerY, fold);
    const cy = mix(pathY, markY - distance, smooth(finish * 1.8));
    const scale = mix(loopScale, finalScale, smooth(finish * 1.33));
    scene.setBackground({ width, height, unfold, fold, travel, finish, scale, finalScale, waveScale });
    if (canvas.style.width !== width + 'px') canvas.style.width = width + 'px';
    if (canvas.style.height !== height + 'px') canvas.style.height = height + 'px';
    canvas.style.transform = `translate3d(-50%, ${Math.round(cy - height / 2)}px, 0)`;
    const ink = mix(1, mix(.61, compact ? .30 : .388, fold), smooth(unfold * 1.32));
    canvas.style.opacity = mix(ink, .94, smooth((finish - .42) / .54));
    placed = true;
  }

  function setPosition(next, force = false) {
    position = next;
    const value = unit(next / span);
    if (force || progress !== value) {
      progress = value;
      wrapper.dataset.researchProgress = value.toFixed(3);
      scene.setProgress(value);
    }
    poseDirty = true;
    updateMotion();
  }

  function seekProgress(value) {
    const top = value <= 0 ? 0 : Math.ceil(start + Math.min(value, 1) * span);
    window.scrollTo({ top, behavior: 'instant' });
    readScroll();
    setPosition(target, true);
  }

  function active() {
    return !document.hidden && wrapper.dataset.scene === 'ready' && (visible || target > span || placed);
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
    if (poseDirty) {
      placeCanvas();
      poseDirty = false;
    }
    scene.render(reduced.matches ? 0 : clock, reduced.matches);
  }

  // Scroll at display speed. The greeting and the rotating surface share
  // one idle clock, which stops when the signature is complete.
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
    if (position !== target) {
      // Ease large wheel ticks through the merge and the unfolding as one
      // sequence. Native scroll controls the rest, including deep links.
      const gap = target - position;
      const ease = !reduced.matches && Math.max(position, target) < span + layout.enterSpan;
      const step = Math.max(delta * span / 210, Math.abs(gap) * (1 - Math.exp(-delta / 78)));
      setPosition(ease && step < Math.abs(gap) ? position + Math.sign(gap) * step : target);
      dirty = true;
    }
    const motion = wrapper.dataset.motion;
    const ambient = motion === 'rotating' || motion === 'running';
    if (ambient) {
      clock += delta;
      if (now + .5 >= nextAmbient) {
        nextAmbient = (Math.floor((now + .5) / ambientInterval) + 1) * ambientInterval;
        dirty = true;
      }
    }
    if (dirty) paint();
    if (ambient || position !== target) schedule();
    else previousTime = 0;
  }

  function updateMotion() {
    const motion = document.hidden ? 'paused' : reduced.matches ? 'reduced'
      : position >= span + layout.landing ? 'still'
      : position > span ? 'rotating' : visible ? 'running' : 'paused';
    if (wrapper.dataset.motion !== motion) wrapper.dataset.motion = motion;
  }
  function update() {
    cancelAnimationFrame(frame); frame = 0; previousTime = 0;
    measure();
    updateMotion();
    updateFootage?.();
    if (!active()) { scene?.cancelDrag(); return; }
    setPosition(target, true);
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
