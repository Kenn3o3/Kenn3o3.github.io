/* Validate the actual Jekyll output. Run after `bundle exec jekyll build`. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const http = require('node:http');
const puppeteer = require('puppeteer');

const root = path.resolve('_site');
const output = '/tmp/kenny-site-browser-results';
const report = { pages: [], layouts: [], interactions: [], errors: [] };
const types = { '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp', '.svg': 'image/svg+xml', '.pdf': 'application/pdf', '.mp4': 'video/mp4', '.glb': 'model/gltf-binary', '.woff2': 'font/woff2' };

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://localhost');
    const requested = path.resolve(root, '.' + decodeURIComponent(url.pathname));
    if (!requested.startsWith(root + path.sep) && requested !== root) throw new Error('Invalid path');
    let file;
    for (const candidate of [requested, path.join(requested, 'index.html'), requested + '.html']) {
      if (await fs.stat(candidate).then(s => s.isFile()).catch(() => false)) { file = candidate; break; }
    }
    if (!file) { res.writeHead(404); res.end('Not found'); return; }
    res.setHeader('Content-Type', types[path.extname(file)] || 'application/octet-stream');
    res.end(await fs.readFile(file));
  } catch { res.writeHead(400); res.end('Bad request'); }
});

async function loadImages(page) {
  await page.evaluate(async () => {
    for (const img of document.images) img.loading = 'eager';
    await Promise.all([...document.images].map(img => img.decode().catch(() => {})));
  });
}

async function checkNoOverflow(page, width, state) {
  const scrollWidth = await page.evaluate(() => document.documentElement.scrollWidth);
  assert.ok(scrollWidth <= width + 2, `${state} causes horizontal overflow at ${width}px (${scrollWidth}px)`);
}

async function checkLayout(page, width) {
  const layout = await page.evaluate(() => ({
    viewport: innerWidth,
    scrollWidth: document.documentElement.scrollWidth,
    brokenImages: [...document.images].filter(img => !img.complete || img.naturalWidth === 0).map(img => img.src),
    overflow: [...document.querySelectorAll('body *')].filter(el => el.getBoundingClientRect().right > innerWidth + 2).map(el => ({ tag: el.tagName, class: el.className })).slice(0, 20)
  }));
  report.layouts.push({ width, ...layout });
  assert.ok(layout.scrollWidth <= width + 2, `Horizontal overflow at ${width}px: ${JSON.stringify(layout.overflow)}`);
  assert.deepEqual(layout.brokenImages, [], `Broken images at ${width}px`);
}

async function checkBannerGrid(page, width) {
  const panels = await page.$$eval('.experiment-banner .banner-panel', elements => elements.map(el => {
    const rect = el.getBoundingClientRect();
    return { left: rect.left, right: rect.right, top: rect.top, bottom: rect.bottom, width: rect.width, label: el.textContent };
  }));
  assert.equal(panels.length, 4, 'Banner should show four robot tasks');
  assert.equal(await page.$('.experiment-banner .banner-task'), null, 'The continuous banner should not display task names');
  assert.equal(await page.$('.experiment-banner .banner-view-labels'), null, 'The continuous banner should not repeat labels per panel');
  const captions = await page.$$eval('.experiment-banner figcaption.banner-caption', elements => elements.map(el => el.textContent));
  assert.equal(captions.length, 1, 'The continuous banner should have one shared caption');
  assert.ok(/vision/i.test(captions[0]) && /tactile/i.test(captions[0]), 'The shared banner caption should identify Vision and Tactile');
  assert.ok(Math.max(...panels.map(panel => panel.width)) - Math.min(...panels.map(panel => panel.width)) <= 1, 'Task panels must have equal widths');
  const columns = width > 760 ? 4 : 2;
  for (let i = 1; i < columns; i++) {
    assert.ok(Math.abs(panels[i - 1].right - panels[i].left) <= 1 && Math.abs(panels[i].top - panels[0].top) <= 1, 'Banner panels should meet without gaps within the first row');
  }
  if (columns === 2) {
    assert.ok(Math.abs(panels[2].top - panels[0].bottom) <= 1 && Math.abs(panels[2].top - panels[3].top) <= 1, 'Mobile banner rows should meet without gaps');
    assert.ok(Math.abs(panels[2].right - panels[3].left) <= 1, 'Mobile banner panels should meet without a gap in the second row');
    assert.ok(Math.abs(panels[0].left - panels[2].left) <= 1 && Math.abs(panels[1].left - panels[3].left) <= 1, 'Mobile banner columns should align');
  }
  return panels;
}

async function checkCanvasResolution(page) {
  await page.waitForSelector('canvas.research-stars[data-ready="true"]');
  const resolution = await page.$eval('canvas.research-stars', canvas => {
    const rect = canvas.getBoundingClientRect();
    return { devicePixelRatio, cssWidth: rect.width, cssHeight: rect.height, backingWidth: canvas.width, backingHeight: canvas.height };
  });
  assert.ok(resolution.cssWidth > 0 && resolution.cssHeight > 0, 'Decorative canvas should occupy its research area');
  assert.ok(resolution.backingWidth >= resolution.cssWidth * 2 - 1 && resolution.backingHeight >= resolution.cssHeight * 2 - 1, 'Research canvas should retain at least 2× backing resolution');
  (report.canvasResolution ||= []).push(resolution);
}

async function checkResearchProse(page, expected) {
  const paragraphs = await page.$$eval('.research-topic > p', elements => elements.map(el => ({
    text: el.textContent.trim(),
    visible: el.getBoundingClientRect().height > 0 && getComputedStyle(el).visibility !== 'hidden' && Number(getComputedStyle(el).opacity) > 0
  })));
  assert.equal(paragraphs.length, 2, 'Both original research paragraphs should be present');
  assert.ok(paragraphs.every(paragraph => paragraph.visible && paragraph.text), 'Both research paragraphs must stay visible');
  const text = paragraphs.map(paragraph => paragraph.text);
  assert.ok(text.every(paragraph => !paragraph.includes('As an MPhil student')), 'Research prose should start directly without repeating the profile introduction');
  if (expected) assert.deepEqual(text, expected, 'Interaction must not replace or hide research prose');
  assert.equal(await page.$('#research-interests [role="tablist"]'), null, 'Research text should not use tabs');
  assert.equal(await page.$('#research-interests .topic-panel'), null, 'Research text should not use hidden panels');
  return text;
}

async function setAppearance(page, scheme) {
  await page.emulateMediaFeatures([
    { name: 'prefers-reduced-motion', value: 'reduce' },
    { name: 'prefers-color-scheme', value: scheme }
  ]);
}

async function checkTheme(page, preference, resolved) {
  await page.waitForFunction((preference, resolved) =>
    document.documentElement.dataset.themePreference === preference && document.documentElement.dataset.theme === resolved,
  { timeout: 5000 }, preference, resolved);
  const controls = await page.$$eval('.research-header > .theme-picker [data-theme-choice]', buttons => buttons.map(button => ({
    choice: button.dataset.themeChoice, pressed: button.getAttribute('aria-pressed'),
    label: button.getAttribute('aria-label'), visible: button.getBoundingClientRect().width > 0 && !button.closest('[hidden]')
  })));
  assert.deepEqual(controls.map(control => control.choice).sort(), ['dark', 'light', 'system'], 'Header should expose Light, Dark and System choices');
  assert.ok(controls.every(control => control.label && control.visible), 'Theme choices must have visible, labeled controls');
  assert.deepEqual(controls.filter(control => control.pressed === 'true').map(control => control.choice), [preference], 'The selected theme preference should be announced');
}

async function checkThemeReadability(page, theme, route, width) {
  await page.evaluate(async () => { if (window.MathJax?.startup?.promise) await window.MathJax.startup.promise; });
  const colors = await page.evaluate(() => {
    const rgba = value => (value.match(/[\d.]+/g) || []).map(Number);
    const luminance = color => color.slice(0, 3).map(value => {
      value /= 255;
      return value <= .04045 ? value / 12.92 : Math.pow((value + .055) / 1.055, 2.4);
    }).reduce((sum, value, index) => sum + value * [.2126, .7152, .0722][index], 0);
    const contrast = (a, b) => (Math.max(luminance(a), luminance(b)) + .05) / (Math.min(luminance(a), luminance(b)) + .05);
    function background(element) {
      for (let node = element; node; node = node.parentElement) {
        const color = rgba(getComputedStyle(node).backgroundColor);
        if (color.length === 3 || color[3] === 1) return color;
      }
      return [255, 255, 255];
    }
    const body = getComputedStyle(document.body);
    const controls = [...document.querySelectorAll('.theme-picker button')].map(button => {
      const rect = button.getBoundingClientRect();
      return { choice: button.dataset.themeChoice, contrast: contrast(rgba(getComputedStyle(button).color), background(button)), left: rect.left, right: rect.right, top: rect.top, bottom: rect.bottom };
    });
    return { foreground: body.color, background: body.backgroundColor, bodyContrast: contrast(rgba(body.color), background(document.body)), controls };
  });
  assert.ok(colors.bodyContrast >= 4.5, `${theme} body text contrast at ${route}: ${colors.bodyContrast.toFixed(2)}`);
  assert.ok(colors.controls.every(control => control.contrast >= 4.5), `${theme} theme-control labels need readable contrast at ${width}px: ${JSON.stringify(colors.controls)}`);
  assert.ok(colors.controls.every(control => control.left >= -1 && control.right <= width + 1), `Theme controls should fit the ${width}px header`);
  for (let i = 1; i < colors.controls.length; i++) {
    assert.ok(colors.controls[i - 1].right <= colors.controls[i].left + 1 || colors.controls[i - 1].bottom <= colors.controls[i].top + 1, 'Theme buttons must not overlap');
  }
  await checkNoOverflow(page, width, `${theme} theme on ${route}`);
  report.themes.pages.push({ theme, route, width, ...colors });
}

async function checkThemeBehavior(browser, origin, researchParagraphs) {
  report.themes = { pages: [] };
  // Isolated storage keeps theme checks independent of the playback checks.
  const context = await browser.createBrowserContext();
  const themed = await context.newPage();
  themed.on('pageerror', error => report.errors.push(error.message));
  await themed.setViewport({ width: 1440, height: 1000 });
  await setAppearance(themed, 'light');
  await themed.goto(origin, { waitUntil: 'load' });
  await checkTheme(themed, 'system', 'light');
  await themed.evaluate(() => { window.themeChanges = 0; addEventListener('themechange', () => window.themeChanges++); });
  await setAppearance(themed, 'dark');
  await checkTheme(themed, 'system', 'dark');
  await setAppearance(themed, 'light');
  await checkTheme(themed, 'system', 'light');
  await themed.click('[data-theme-choice="dark"]');
  await checkTheme(themed, 'dark', 'dark');
  assert.equal(await themed.evaluate(() => localStorage.getItem('kenny-theme')), 'dark', 'Manual theme should be saved');
  assert.ok(await themed.evaluate(() => window.themeChanges > 0), 'Theme changes should notify decorative rendering');
  await setAppearance(themed, 'dark');
  await setAppearance(themed, 'light');
  await checkTheme(themed, 'dark', 'dark');
  await themed.reload({ waitUntil: 'load' });
  await checkTheme(themed, 'dark', 'dark');
  await themed.goto(origin + '/publications/', { waitUntil: 'load' });
  await checkTheme(themed, 'dark', 'dark');

  const other = await context.newPage();
  other.on('pageerror', error => report.errors.push(error.message));
  await setAppearance(other, 'light');
  await other.goto(origin, { waitUntil: 'load' });
  await checkTheme(other, 'dark', 'dark');
  await other.click('[data-theme-choice="light"]');
  await checkTheme(themed, 'light', 'light');
  await other.click('[data-theme-choice="system"]');
  await checkTheme(themed, 'system', 'light');
  await setAppearance(themed, 'dark');
  // Chrome defers a background tab's media-query events until it is visible.
  // Verify that returning to that tab applies the current OS appearance.
  await themed.bringToFront();
  await checkTheme(themed, 'system', 'dark');
  await checkTheme(other, 'system', 'light');
  await other.close();
  report.themes.behavior = { systemFollowsOS: true, manualOverridesOS: true, persistsReloadAndNavigation: true, storageSync: true, themechangeEvent: true };

  const deniedContext = await browser.createBrowserContext();
  const denied = await deniedContext.newPage();
  denied.on('pageerror', error => report.errors.push(error.message));
  await denied.evaluateOnNewDocument(() => {
    for (const method of ['getItem', 'setItem', 'removeItem']) {
      Object.defineProperty(Storage.prototype, method, { configurable: true, value() { throw new DOMException('Storage unavailable', 'SecurityError'); } });
    }
  });
  await setAppearance(denied, 'dark');
  await denied.goto(origin, { waitUntil: 'load' });
  await checkTheme(denied, 'system', 'dark');
  await denied.click('[data-theme-choice="light"]');
  await checkTheme(denied, 'light', 'light');
  await denied.reload({ waitUntil: 'load' });
  await checkTheme(denied, 'system', 'dark');
  report.themes.behavior.deniedStorageGraceful = true;
  await deniedContext.close();

  await setAppearance(themed, 'light');
  await themed.bringToFront();
  const routes = ['/', '/publications/', '/projects/', '/cv/', '/projects/fafm', '/projects/vista', '/projects/eai-survey', '/projects/fyp-navigator', '/blogs/', '/sitemap/', '/teaching/csci1130b/'];
  for (const width of [1440, 390, 320]) {
    await themed.setViewport({ width, height: width === 1440 ? 1000 : 844, deviceScaleFactor: 1 });
    for (const theme of ['light', 'dark']) {
      await themed.click(`[data-theme-choice="${theme}"]`);
      for (const route of width === 390 ? ['/'] : routes) {
        const response = await themed.goto(origin + route, { waitUntil: 'load' });
        assert.equal(response.status(), 200, `${theme} ${route} must load`);
        await checkTheme(themed, theme, theme);
        await checkThemeReadability(themed, theme, route, width);
        if (route !== '/') continue;
        await loadImages(themed);
        await checkResearchProse(themed, researchParagraphs);
        await checkBannerGrid(themed, width);
        await themed.$eval('.research-atmosphere', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
        await themed.waitForSelector('canvas.research-stars[data-ready="true"]');
        await themed.waitForFunction(() => document.querySelector('.research-atmosphere').dataset.motion === 'reduced');
        assert.ok(await themed.$eval('canvas.research-stars', canvas => {
          const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
          return pixels.some((value, index) => index % 4 === 3 && value > 0);
        }), `${theme} research canvas should paint its decorative stars and figures`);
        await themed.$('.research-atmosphere').then(area => area.screenshot({ path: path.join(output, `research-area-${width}-${theme}.png`) }));
        await themed.evaluate(() => { document.activeElement?.blur(); window.scrollTo({ top: 0, behavior: 'instant' }); });
        await themed.screenshot({ path: path.join(output, `home-${width}-${theme}-viewport.png`) });
        await themed.screenshot({ path: path.join(output, `home-${width}-${theme}-full.png`), fullPage: true });
      }
    }
  }
  await context.close();
}

async function sceneAngles(page) {
  return page.$eval('.research-figures', host => ({ yaw: Number(host.dataset.yaw), pitch: Number(host.dataset.pitch) }));
}

async function sceneView(page) {
  return page.$eval('.research-figures', host => ({ yaw: Number(host.dataset.yaw), pitch: Number(host.dataset.pitch), zoom: Number(host.dataset.zoom) }));
}

async function sceneDraws(page) { return page.evaluate(() => window.__sceneDraws); }
async function settleScene(page) { await page.evaluate(() => new Promise(resolve => setTimeout(resolve, 250))); }

async function dragScene(page, selector, dx, dy = 0) {
  await page.$eval(selector, element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
  const box = await page.$eval(selector, element => {
    const rect = element.getBoundingClientRect();
    return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
  });
  await page.mouse.move(box.x, box.y);
  await page.mouse.down();
  await page.mouse.move(box.x + dx, box.y + dy, { steps: 8 });
  await page.mouse.up();
}

async function touchScene(page, dx, dy, selector = '.research-prose p') {
  await page.$eval(selector, element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
  const box = await page.$eval(selector, element => {
    const rect = element.getBoundingClientRect();
    return { x: rect.left + 15, y: rect.top + rect.height / 2 };
  });
  const client = await page.createCDPSession();
  await client.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: box.x, y: box.y, id: 1 }] });
  for (let step = 1; step <= 10; step++) {
    await client.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [{ x: box.x + dx * step / 10, y: box.y + dy * step / 10, id: 1 }] });
  }
  await client.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
  await client.detach();
}

async function checkSceneAffordance(page, interactive) {
  assert.equal(await page.$('.research-scene-tools, .research-scene-controls, .research-orbit, .research-reset, [data-scene-zoom], [data-scene-expand], .research-scene-dialog'), null, 'The scene must not render a toolbar, reserved tool row or expanded dialog');
  await page.waitForFunction(interactive => {
    const host = document.querySelector('.research-figures');
    return interactive ? host.getAttribute('role') === 'slider' : !host.hasAttribute('role');
  }, { polling: 50 }, interactive);
  const host = await page.$eval('.research-figures', element => ({
    role: element.getAttribute('role'), label: element.getAttribute('aria-label'), valueText: element.getAttribute('aria-valuetext'),
    min: Number(element.getAttribute('aria-valuemin')), max: Number(element.getAttribute('aria-valuemax')),
    tabIndex: element.getAttribute('tabindex'), hidden: element.getAttribute('aria-hidden'), pointer: getComputedStyle(element).pointerEvents
  }));
  if (interactive) {
    assert.ok(host.role === 'slider' && host.label && host.valueText && host.min === -180 && host.max === 180 && host.tabIndex === '0' && host.hidden !== 'true', 'The desktop artwork itself must provide labeled keyboard rotation');
  } else {
    assert.ok(host.role === null && (host.tabIndex === null || host.tabIndex === '-1') && host.hidden === 'true', 'Mobile, fallback and no-JavaScript artwork must stay decorative and outside the tab order');
  }
}

async function captureStarFrame(page) {
  return page.$eval('.research-stars', canvas => ({
    key: [canvas.width, canvas.height, document.documentElement.dataset.theme].join(':'),
    pixels: canvas.toDataURL()
  }));
}

async function checkSameStarPixels(page, actual, expected, reason) {
  const difference = await page.evaluate(async ({ actual, expected }) => {
    const decode = async source => {
      const bitmap = await createImageBitmap(await (await fetch(source)).blob());
      const canvas = document.createElement('canvas'); canvas.width = bitmap.width; canvas.height = bitmap.height;
      const context = canvas.getContext('2d'); context.drawImage(bitmap, 0, 0); bitmap.close();
      return context.getImageData(0, 0, canvas.width, canvas.height).data;
    };
    const [a, b] = await Promise.all([decode(actual), decode(expected)]);
    let changedPixels = 0, maxDifference = 0;
    for (let i = 0; i < a.length; i += 4) {
      let delta = Math.abs(a[i + 3] - b[i + 3]);
      for (let channel = 0; channel < 3; channel++) delta = Math.max(delta, Math.abs(a[i + channel] * a[i + 3] - b[i + channel] * b[i + 3]) / 255);
      maxDifference = Math.max(maxDifference, delta);
      // Bound cross-backend antialiasing noise; legacy silhouettes change thousands of pixels.
      if (delta > 2) changedPixels++;
    }
    return { changedPixels, maxDifference, pixelCount: a.length / 4, expectedPixelCount: b.length / 4 };
  }, { actual, expected });
  const allowedPixels = Math.max(8, Math.ceil(difference.pixelCount * .00002));
  assert.ok(difference.pixelCount === difference.expectedPixelCount && difference.changedPixels <= allowedPixels, `${reason}: ${JSON.stringify({ ...difference, allowedPixels })}`);
}

async function checkSceneFallback(page, expectedParagraphs, reason, healthyStarFrames) {
  await page.waitForSelector('.research-atmosphere[data-scene="fallback"]', { timeout: 20000 });
  await checkSceneAffordance(page, false);
  await page.waitForSelector('.research-stars[data-ready="true"]');
  assert.ok(await page.$eval('.research-stars', canvas => canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data.some((value, index) => index % 4 === 3 && value > 0)), `${reason}: the 2D fallback must still render`);
  const stars = await captureStarFrame(page);
  assert.ok(healthyStarFrames.has(stars.key), `${reason}: a healthy stars-only reference must exist at the same size and theme`);
  await checkSameStarPixels(page, stars.pixels, healthyStarFrames.get(stars.key), `${reason}: errors must retain only the same stars, without substitute figure silhouettes (${stars.key})`);
  await checkResearchProse(page, expectedParagraphs);
  await checkNoOverflow(page, page.viewport().width, reason);
}

async function installScenePixelProbe(page) {
  await page.evaluateOnNewDocument(() => {
    const probe = window.__waveProbe = { frames: [], requested: false, pending: false, points: 0, colorSurfaces: 0, depthSurfaces: 0 };
    for (const Context of [window.WebGLRenderingContext, window.WebGL2RenderingContext]) {
      if (!Context) continue;
      for (const method of ['drawArrays', 'drawElements', 'drawArraysInstanced', 'drawElementsInstanced']) {
        const original = Context.prototype[method];
        if (!original) continue;
        Context.prototype[method] = function (...args) {
          const result = original.apply(this, args);
          if (!this.canvas.closest?.('.research-figures')) return result;
          if (args[0] === this.POINTS) probe.points++;
          else if (this.getParameter(this.COLOR_WRITEMASK).some(Boolean)) probe.colorSurfaces++;
          else probe.depthSurfaces++;
          if (probe.requested && !probe.pending) {
            probe.pending = true;
            queueMicrotask(() => {
              const width = this.drawingBufferWidth, height = this.drawingBufferHeight;
              const pixels = new Uint8Array(width * height * 4);
              this.readPixels(0, 0, width, height, this.RGBA, this.UNSIGNED_BYTE, pixels);
              probe.frames.push({ width, height, pixels, premultiplied: this.getContextAttributes().premultipliedAlpha });
              probe.requested = probe.pending = false;
            });
          }
          return result;
        };
      }
    }
  });
}

async function checkWavingScene(browser, origin) {
  const assets = await Promise.all(['human', 'unitree-g1'].map(async name => {
    const buffer = await fs.readFile(path.join(root, 'files/research', name + '.glb'));
    assert.equal(buffer.readUInt32LE(0), 0x46546c67, name + ' must be a GLB');
    const gltf = JSON.parse(buffer.subarray(20, 20 + buffer.readUInt32LE(12)).toString().trim());
    const joints = new Set((gltf.skins || []).flatMap(skin => skin.joints));
    const rotations = (gltf.animations || []).flatMap(animation => animation.channels.filter(channel => channel.target.path === 'rotation'));
    const duration = Math.max(...(gltf.animations || []).flatMap(animation => animation.samplers.map(sampler => gltf.accessors[sampler.input].max?.[0] || 0)));
    assert.ok(rotations.length >= 2 && duration >= 5.9 && duration <= 6.1, name + ' needs a six-second articulated wave clip');
    if (name === 'human') {
      assert.ok(joints.size && rotations.some(channel => joints.has(channel.target.node)), 'The human clip must animate skin joints');
      assert.ok(gltf.nodes.some(node => node.skin !== undefined && gltf.meshes[node.mesh]?.primitives.some(primitive => primitive.attributes.JOINTS_0 !== undefined && primitive.attributes.WEIGHTS_0 !== undefined)), 'The human surface must have joint indices and skin weights');
    } else {
      assert.ok(new Set(rotations.map(channel => channel.target.node)).size >= 2, 'The robot clip must articulate multiple nodes');
    }
    const binaryOffset = 28 + buffer.readUInt32LE(12);
    const accessor = index => {
      const spec = gltf.accessors[index], view = gltf.bufferViews[spec.bufferView];
      assert.equal(spec.componentType, 5126, 'Animation samples must use floating-point values');
      const size = spec.type === 'VEC4' ? 4 : 1, stride = view.byteStride || size * 4;
      const offset = binaryOffset + (view.byteOffset || 0) + (spec.byteOffset || 0);
      return Array.from({ length: spec.count }, (_, sample) => Array.from({ length: size }, (_, channel) => buffer.readFloatLE(offset + sample * stride + channel * 4)));
    };
    const tracks = rotations.map(channel => {
      const sampler = gltf.animations[0].samplers[channel.sampler];
      return { node: gltf.nodes[channel.target.node].name, times: accessor(sampler.input).map(value => value[0]), values: accessor(sampler.output) };
    });
    const normalize = q => { const length = Math.hypot(...q); return q.map(value => value / length); };
    const angle = (a, b) => 2 * Math.acos(Math.min(1, Math.abs(normalize(a).reduce((sum, value, i) => sum + value * normalize(b)[i], 0)))) * 180 / Math.PI;
    const pose = (track, time) => {
      const phase = time % duration;
      let next = track.times.findIndex(value => value >= phase); if (next <= 0) return track.values[0];
      const a = normalize(track.values[next - 1]), b = normalize(track.values[next]);
      const weight = (phase - track.times[next - 1]) / (track.times[next] - track.times[next - 1]);
      let dot = a.reduce((sum, value, i) => sum + value * b[i], 0);
      if (dot < 0) { b.forEach((value, i) => { b[i] = -value; }); dot = -dot; }
      const theta = Math.acos(Math.min(1, dot)), denominator = Math.sin(theta);
      const left = denominator < .0001 ? 1 - weight : Math.sin((1 - weight) * theta) / denominator;
      const right = denominator < .0001 ? weight : Math.sin(weight * theta) / denominator;
      return normalize(a.map((value, i) => value * left + b[i] * right));
    };
    const waving = tracks.filter(track => name === 'human' ? /^(lowerarm_r|hand_r)$/.test(track.node) : /^left_(elbow|wrist)/.test(track.node));
    assert.ok(waving.length >= 2, name + ' needs articulated waving forearm and hand tracks');
    let minimumActivity = Infinity;
    for (let start = 0; start <= duration * 2 + .5; start += .25) {
      const activity = Math.max(...waving.map(track => {
        const first = pose(track, start);
        return Math.max(...Array.from({ length: 10 }, (_, sample) => angle(first, pose(track, start + sample / 12))));
      }));
      minimumActivity = Math.min(minimumActivity, activity);
    }
    assert.ok(minimumActivity > .5, `${name}: waving forearm/hand must keep moving in every 0.75s window over more than two clip cycles (${minimumActivity.toFixed(3)} degrees minimum)`);
    const torso = tracks.filter(track => name === 'human' ? /^spine_/.test(track.node) : /^waist_(yaw|roll|pitch)_link$/.test(track.node));
    assert.ok(torso.length, name + ' must animate anatomical spine or waist joints');
    const torsoRangeDegrees = Math.max(...torso.map(track => {
      const samples = Array.from({ length: 24 }, (_, sample) => pose(track, sample / 4));
      return Math.max(...samples.flatMap(a => samples.map(b => angle(a, b))));
    }));
    assert.ok(torsoRangeDegrees > 2.5, `${name}: body sway must come from visible spine/waist articulation (${torsoRangeDegrees.toFixed(3)} degrees range)`);
    const seamDegrees = Math.max(...tracks.map(track => angle(track.values[0], track.values.at(-1))));
    assert.ok(seamDegrees < .05, `${name}: the clip must meet smoothly at its loop seam (${seamDegrees.toFixed(3)} degrees)`);
    return { name, joints: joints.size, rotationTracks: rotations.length, duration, minimumWavingDegrees: minimumActivity, torsoRangeDegrees, seamDegrees };
  }));
  const page = await browser.newPage();
  page.on('pageerror', error => report.errors.push(error.message));
  await page.setViewport({ width: 1440, height: 1000 });
  await setAppearance(page, 'dark');
  // Capture actual GPU output, excluding the independent star canvas. Recording
  // primitive modes also distinguishes visible dots from solid color surfaces.
  await installScenePixelProbe(page);
  try {
    await page.goto(origin, { waitUntil: 'load' });
    await page.$eval('.research-atmosphere', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await page.waitForSelector('.research-atmosphere[data-scene="ready"]', { timeout: 30000 });
    await page.waitForSelector('.research-figures canvas[data-ready="true"]');
    await page.focus('.research-figures');
    await page.keyboard.press('Home');
    const camera = await sceneAngles(page);
    // Only this isolated page uses a virtual RAF clock. This removes timing and
    // background-throttling noise without adding a production animation API.
    await page.evaluate(() => {
      const probe = window.__waveProbe, callbacks = new Map();
      let id = 1000000, now = performance.now();
      requestAnimationFrame = callback => { callbacks.set(++id, callback); return id; };
      cancelAnimationFrame = key => callbacks.delete(key);
      probe.queued = () => callbacks.size;
      probe.advance = frames => {
        for (let frame = 0; frame < frames; frame++) {
          now += 1000 / 30 + .1;
          const pending = [...callbacks.values()]; callbacks.clear();
          pending.forEach(callback => callback(now));
        }
      };
    });
    await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'no-preference' }, { name: 'prefers-color-scheme', value: 'dark' }]);
    await page.waitForFunction(() => window.__waveProbe.queued() > 0, { polling: 50 });
    const clockStep = 1000 / 30 + .1;
    const quarterTicks = Array.from({ length: 53 }, (_, i) => Math.ceil(i * 250 / clockStep));
    const seams = [6000, 12000].map(time => Math.floor(time / clockStep));
    const ticks = [...new Set([...quarterTicks, ...seams.flatMap(tick => [tick - 1, tick, tick + 1, tick + 2])])].sort((a, b) => a - b);
    let previousTick = -1;
    for (const tick of ticks) {
      const frames = tick - previousTick; previousTick = tick;
      await page.evaluate(frames => {
        window.__waveProbe.requested = true;
        window.__waveProbe.advance(frames);
        return new Promise(resolve => queueMicrotask(resolve));
      }, frames);
      assert.deepEqual(await sceneAngles(page), camera, 'Waving must not be simulated by changing the camera rotation');
    }
    const motion = await page.evaluate(({ ticks, quarterTicks, seams }) => {
      const frames = window.__waveProbe.frames;
      const at = tick => frames[ticks.indexOf(tick)];
      const changed = (a, b, side, armsOnly = false) => {
        let count = 0;
        for (let y = armsOnly ? Math.floor(a.height * .45) : 0; y < a.height; y++) for (let x = side ? a.width / 2 | 0 : 0; x < (side ? a.width : a.width / 2); x++) {
          const index = (y * a.width + x) * 4;
          if (a.pixels[index] !== b.pixels[index] || a.pixels[index + 1] !== b.pixels[index + 1] || a.pixels[index + 2] !== b.pixels[index + 2] || a.pixels[index + 3] !== b.pixels[index + 3]) count++;
        }
        return count;
      };
      const armWindows = [0, 1].map(side => {
        const deltas = quarterTicks.slice(1).map((tick, i) => changed(at(quarterTicks[i]), at(tick), side, true));
        return Math.min(...deltas.slice(2).map((value, i) => value + deltas[i] + deltas[i + 1]));
      });
      const wrap = seams.flatMap(tick => [0, 1].map(side => ({ side, tick,
        before: changed(at(tick - 1), at(tick), side), crossing: changed(at(tick), at(tick + 1), side), after: changed(at(tick + 1), at(tick + 2), side)
      })));
      // Central chest regions exclude the independently waving hands and head.
      const regionChanges = (a, b, x0, x1, y0, y1) => {
        let count = 0;
        for (let y = Math.floor(a.height * y0); y < a.height * y1; y++) for (let x = Math.floor(a.width * x0); x < a.width * x1; x++) {
          const index = (y * a.width + x) * 4;
          if ([0, 1, 2, 3].some(channel => Math.abs(a.pixels[index + channel] - b.pixels[index + channel]) > 2)) count++;
        }
        return count;
      };
      const torsoChanges = [[.235, .335], [.68, .78]].map(([x0, x1]) => Math.max(...frames.slice(1).map(frame => regionChanges(frames[0], frame, x0, x1, .40, .62))));
      const feet = [0, 1].map(side => {
        const x0 = side / 2, x1 = (side + 1) / 2;
        const centers = frames.map(frame => {
          let xSum = 0, ySum = 0, weight = 0;
          for (let y = 0; y < frame.height * .15; y++) for (let x = Math.floor(frame.width * x0); x < frame.width * x1; x++) {
            const alpha = frame.pixels[(y * frame.width + x) * 4 + 3];
            xSum += x * alpha; ySum += y * alpha; weight += alpha;
          }
          return { x: xSum / weight, y: ySum / weight, weight };
        });
        return { painted: centers.every(center => center.weight > 0),
          maxShiftPixels: Math.max(...centers.map(center => Math.hypot(center.x - centers[0].x, center.y - centers[0].y))),
          changedPixels: Math.max(...frames.slice(1).map(frame => regionChanges(frames[0], frame, x0, x1, 0, .15))) };
      });
      return { frames: frames.length, leftChanged: frames.slice(1).map(frame => changed(frames[0], frame, 0)), rightChanged: frames.slice(1).map(frame => changed(frames[0], frame, 1)), armWindows, wrap, torsoChanges, feet };
    }, { ticks, quarterTicks, seams });
    assert.equal(motion.frames, ticks.length, 'Capture more than two full clip cycles');
    assert.ok(motion.armWindows.every(count => count > 10), 'Both waving arms must visibly move during every 0.75s observation window');
    assert.ok(motion.torsoChanges.every(count => count > 10), 'Both chest regions must visibly move independently of the waving hands');
    assert.ok(motion.feet.every(foot => foot.painted && foot.maxShiftPixels < .1 && foot.changedPixels <= 4), `Both figures must keep their feet planted throughout the sway: ${JSON.stringify(motion.feet)}`);
    assert.ok(motion.wrap.every(seam => seam.crossing <= Math.max(seam.before, seam.after) * 2 + 20), 'A loop boundary must not introduce an abrupt visual jump');
    assert.ok(motion.leftChanged.some(count => count > 10) && motion.rightChanged.some(count => count > 10), 'Both human and robot point clouds must visibly articulate at a fixed camera angle');
    await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'reduce' }, { name: 'prefers-color-scheme', value: 'dark' }]);
    await page.waitForFunction(() => document.querySelector('.research-atmosphere').dataset.motion === 'reduced', { polling: 50 });
    for (const frames of [0, 60]) await page.evaluate(frames => {
      const probe = window.__waveProbe; probe.advance(frames); probe.requested = true;
      window.dispatchEvent(new CustomEvent('themechange'));
      return new Promise(resolve => queueMicrotask(resolve));
    }, frames);
    const rendering = await page.evaluate(() => {
      const probe = window.__waveProbe, [a, b] = probe.frames.slice(-2);
      return { frozen: a.pixels.every((value, index) => value === b.pixels[index]), points: probe.points, colorSurfaces: probe.colorSurfaces, depthSurfaces: probe.depthSurfaces };
    });
    assert.ok(rendering.frozen, 'Reduced motion must freeze the articulated pose, including explicit redraws');
    assert.ok(rendering.points > 0 && rendering.colorSurfaces === 0, 'Only point primitives may write visible figure colors; depth-only occlusion surfaces are allowed');
    await page.evaluate(() => {
      window.__waveProbe.requested = true;
      document.querySelector('[data-theme-choice="light"]').click();
      return new Promise(resolve => queueMicrotask(resolve));
    });
    const robotColors = await page.evaluate(() => window.__waveProbe.frames.slice(-2).map(frame => {
      const sum = [0, 0, 0]; let pixels = 0;
      for (let y = 0; y < frame.height; y++) for (let x = frame.width / 2 | 0; x < frame.width; x++) {
        const index = (y * frame.width + x) * 4;
        if (frame.pixels[index + 3] < 8) continue;
        pixels++; for (let channel = 0; channel < 3; channel++) sum[channel] += frame.pixels[index + channel];
      }
      return { pixels, rgb: sum.map(value => value / pixels) };
    }));
    assert.ok(robotColors.every(color => color.pixels > 0 && color.rgb[2] > color.rgb[0] + 8), 'G1 dots should remain visibly blue in dark and light themes');
    report.waving = { assets, camera, sampledSeconds: quarterTicks.at(-1) * clockStep / 1000, ...motion, ...rendering, robotColors };
    // Save the GPU-only frames for visual review of joint movement and dot density.
    const captures = await page.evaluate(indices => indices.map(index => window.__waveProbe.frames[index]).map(frame => {
      const raw = document.createElement('canvas'); raw.width = frame.width; raw.height = frame.height;
      const pixels = new Uint8ClampedArray(frame.pixels.length);
      for (let y = 0; y < frame.height; y++) pixels.set(frame.pixels.subarray(y * frame.width * 4, (y + 1) * frame.width * 4), (frame.height - 1 - y) * frame.width * 4);
      // ImageData expects straight alpha; WebGL's default buffer is premultiplied.
      if (frame.premultiplied) for (let index = 0; index < pixels.length; index += 4) {
        const alpha = pixels[index + 3];
        if (alpha) for (let channel = 0; channel < 3; channel++) pixels[index + channel] = pixels[index + channel] * 255 / alpha;
      }
      raw.getContext('2d').putImageData(new ImageData(pixels, frame.width, frame.height), 0, 0);
      const composite = document.createElement('canvas'); composite.width = frame.width; composite.height = frame.height;
      const context = composite.getContext('2d'); context.fillStyle = '#15171b'; context.fillRect(0, 0, frame.width, frame.height); context.drawImage(raw, 0, 0);
      return composite.toDataURL('image/png').split(',')[1];
    }), [0, 2, 4, 6].map(index => ticks.indexOf(quarterTicks[index])));
    await Promise.all(captures.map((capture, index) => fs.writeFile(path.join(output, `wave-phase-${index}.png`), Buffer.from(capture, 'base64'))));
  } finally { await page.close(); }
}

async function checkResearchScene(browser, origin, expectedParagraphs) {
  const context = await browser.createBrowserContext();
  const scene = await context.newPage();
  scene.on('pageerror', error => report.errors.push(error.message));
  await scene.evaluateOnNewDocument(() => {
    window.__sceneDraws = 0;
    for (const Context of [window.WebGLRenderingContext, window.WebGL2RenderingContext]) {
      if (!Context) continue;
      for (const method of ['drawArrays', 'drawElements']) {
        const original = Context.prototype[method];
        if (!original) continue;
        Context.prototype[method] = function (...args) {
          if (this.canvas.closest?.('.research-figures')) window.__sceneDraws++;
          return original.apply(this, args);
        };
      }
    }
  });
  const isResource = url => /\/research-3d\.min\.js$|\.glb$/.test(new URL(url).pathname);
  const requests = [], responses = [], held = [];
  let releaseScene = false, resourcesHeld = () => {};
  await scene.setRequestInterception(true);
  scene.on('request', request => {
    if (isResource(request.url())) requests.push(request.url());
    if (!releaseScene && isResource(request.url())) { held.push(request); if (held.length === 3) resourcesHeld(); }
    else request.continue();
  });
  scene.on('response', response => {
    if (isResource(response.url())) responses.push(response.buffer().then(buffer => ({ url: response.url(), bytes: buffer.length, status: response.status() })));
  });
  report.scene = { interactions: [], fallbacks: [] };
  const healthyStarFrames = new Map();
  await scene.setViewport({ width: 390, height: 180, deviceScaleFactor: 1, hasTouch: true });
  await setAppearance(scene, 'light');
  await scene.goto(origin + '/publications/', { waitUntil: 'load' });
  assert.equal(requests.length, 0, 'Interior pages must not fetch the 3D module or models');
  await scene.goto(origin, { waitUntil: 'load' });
  await scene.waitForSelector('.research-stars[data-ready="true"]');
  await settleScene(scene);
  assert.equal(requests.length, 0, 'Distant research artwork should load only near the viewport');
  await scene.setViewport({ width: 390, height: 844, deviceScaleFactor: 1, hasTouch: true });
  await loadImages(scene);
  await scene.$eval('.research-atmosphere', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
  await scene.waitForSelector('.research-atmosphere[data-scene="loading"]');
  await new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('The 3D module and both GLBs should load concurrently')), 20000);
    resourcesHeld = () => { clearTimeout(timeout); resolve(); };
    if (held.length === 3) resourcesHeld();
  });
  const positions = () => scene.$$eval('.research-topic > p, .research-contact', elements => elements.map(element => {
    const rect = element.getBoundingClientRect();
    return { top: rect.top + scrollY, height: rect.height };
  }));
  const beforeLoading = await positions();
  // With motion frozen, only the WebGL layer should change when models arrive.
  // Comparing rendered pixels catches any temporary legacy silhouette without
  // depending on the number, geometry or implementation of the stars.
  const loadingStars = await captureStarFrame(scene);
  await scene.$('.research-atmosphere').then(element => element.screenshot({ path: path.join(output, 'scene-models-loading.png') }));
  releaseScene = true;
  await Promise.all(held.map(request => request.continue()));
  await scene.waitForSelector('.research-atmosphere[data-scene="ready"]', { timeout: 30000 });
  await scene.waitForSelector('.research-figures canvas[data-ready="true"]');
  await settleScene(scene);
  const afterLoading = await positions();
  const readyStars = await captureStarFrame(scene);
  assert.equal(readyStars.key, loadingStars.key, 'Loading must preserve the star canvas size and theme');
  await checkSameStarPixels(scene, readyStars.pixels, loadingStars.pixels, 'The 2D layer must remain stars-only before and after the real 3D models arrive');
  healthyStarFrames.set(readyStars.key, readyStars.pixels);
  report.scene.loadingStarsOnly = true;
  assert.ok(beforeLoading.every((position, index) => Math.abs(position.top - afterLoading[index].top) <= 1 && Math.abs(position.height - afterLoading[index].height) <= 1), 'Loading the 3D models must not move research prose or contacts');
  report.scene.layoutStable = true;
  await checkSceneAffordance(scene, false);
  const initial = await sceneAngles(scene);

  for (const width of [1440, 390, 320]) {
    await scene.setViewport({ width, height: width === 1440 ? 1000 : 844, deviceScaleFactor: 1, hasTouch: true });
    await scene.$eval('.research-atmosphere', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await checkSceneAffordance(scene, width === 1440);
    if (width === 1440) {
      await scene.focus('.research-figures');
      await scene.keyboard.press('Home');
      // A burst of pointer input should never render synchronously per event.
      const draws = await scene.$eval('.research-figures', async host => {
        const before = window.__sceneDraws;
        for (let i = 0; i < 8; i++) host.dispatchEvent(new PointerEvent('pointermove', { clientX: i }));
        const queued = window.__sceneDraws;
        await new Promise(requestAnimationFrame);
        return { before, queued, after: window.__sceneDraws };
      });
      assert.equal(draws.before, draws.queued, 'Pointer events should share a scheduled frame');
      assert.ok(draws.after > draws.queued, 'The next frame should show the new pointer position');
      const beforeDrag = await sceneDraws(scene);
      await dragScene(scene, '.research-figures', 45, 10);
      assert.notEqual((await sceneAngles(scene)).yaw, initial.yaw, 'Dragging the artwork must rotate the real 3D scene');
      await scene.waitForFunction(before => window.__sceneDraws > before, { polling: 50 }, beforeDrag);
      await scene.focus('.research-figures');
      const beforeKeys = await sceneAngles(scene);
      await scene.keyboard.press('ArrowRight');
      await scene.keyboard.press('ArrowUp');
      const afterKeys = await sceneAngles(scene);
      assert.ok(afterKeys.yaw !== beforeKeys.yaw && afterKeys.pitch !== beforeKeys.pitch, 'Arrow keys must rotate and tilt the view');
      assert.equal(await scene.$eval('.research-figures', element => Number(element.getAttribute('aria-valuenow'))), afterKeys.yaw, 'The artwork slider must announce its current rotation');
      await scene.keyboard.press('Home');
      assert.deepEqual(await sceneAngles(scene), initial, 'Home must reset the 3D view');
    }

    // Select real paragraph text with the mouse; the artwork must not take it.
    await scene.$eval('.research-prose p', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
    const text = await scene.$eval('.research-prose p', element => {
      const range = document.createRange(); range.setStart(element.firstChild, 1); range.setEnd(element.firstChild, 14);
      const rect = range.getBoundingClientRect(); return { left: rect.left, right: rect.right, y: rect.top + rect.height / 2 };
    });
    await scene.mouse.move(text.left, text.y); await scene.mouse.down();
    await scene.mouse.move(text.right, text.y, { steps: 8 }); await scene.mouse.up();
    assert.ok(await scene.evaluate(() => getSelection().toString().length > 3), 'Prose must remain selectable over the 3D background');
    assert.deepEqual(await sceneAngles(scene), initial, 'Selecting prose must not rotate the artwork');
    await scene.evaluate(() => getSelection().removeAllRanges());

    if (width === 1440) {
      await scene.evaluate(() => document.activeElement?.blur());
      await scene.$eval('.research-figures', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
      const box = await scene.$eval('.research-figures', element => { const r = element.getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; });
      await scene.mouse.move(box.x, box.y); await scene.mouse.down();
      await scene.mouse.move(box.x + 20, box.y, { steps: 4 });
      await scene.keyboard.press('Escape');
      const cancelled = await sceneAngles(scene);
      await scene.mouse.move(box.x + 60, box.y, { steps: 4 }); await scene.mouse.up();
      assert.deepEqual(await sceneAngles(scene), cancelled, 'Escape must cancel an active artwork drag');
    } else {
      assert.equal(await scene.$eval('.research-figures', element => getComputedStyle(element).pointerEvents), 'none', 'Mobile background models must not intercept prose touches');
      await scene.$eval('.research-prose p', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
      const scrollBefore = await scene.evaluate(() => scrollY);
      await touchScene(scene, 0, -130);
      await scene.waitForFunction(before => scrollY > before + 20, { polling: 50, timeout: 5000 }, scrollBefore);
      assert.deepEqual(await sceneAngles(scene), initial, 'Mobile prose scrolling must not rotate the decorative artwork');
    }
    await checkResearchProse(scene, expectedParagraphs);
    await checkNoOverflow(scene, width, 'Interactive 3D scene');
    if (width === 1440) { await scene.focus('.research-figures'); await scene.keyboard.press('Home'); }
    for (const theme of ['light', 'dark']) {
      await scene.click(`[data-theme-choice="${theme}"]`);
      await checkTheme(scene, theme, theme);
      await scene.$eval('.research-atmosphere', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
      const stars = await captureStarFrame(scene);
      healthyStarFrames.set(stars.key, stars.pixels);
      await scene.$('.research-atmosphere').then(element => element.screenshot({ path: path.join(output, `scene-${width}-${theme}.png`) }));
    }
    report.scene.interactions.push({ width, drag: width === 1440, keyboard: width === 1440, textSelection: true, touchScroll: width < 1440 });
  }
  await settleScene(scene);
  const still = await sceneDraws(scene); await settleScene(scene);
  assert.equal(await sceneDraws(scene), still, 'Reduced motion must not run an idle WebGL render loop');
  await scene.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'no-preference' }]);
  await scene.waitForFunction(before => window.__sceneDraws > before, { polling: 50 }, still);
  await scene.$eval('.research-footer', element => element.scrollIntoView({ block: 'end', behavior: 'instant' }));
  await scene.waitForSelector('.research-atmosphere[data-motion="paused"]');
  await settleScene(scene); const paused = await sceneDraws(scene); await settleScene(scene);
  assert.equal(await sceneDraws(scene), paused, 'Offscreen WebGL rendering must pause');
  await scene.$eval('.research-atmosphere', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
  await scene.waitForFunction(before => window.__sceneDraws > before, { polling: 50 }, paused);
  const background = await context.newPage();
  await scene.waitForFunction(() => document.hidden && document.querySelector('.research-atmosphere').dataset.motion === 'paused', { polling: 50 });
  await scene.bringToFront(); await background.close();
  await setAppearance(scene, 'light');
  report.scene.motion = { reducedIdlePaused: true, directInteractionRenders: true, offscreenPaused: true, returnResumes: true, hiddenPaused: true };
  report.scene.resources = await Promise.all(responses);
  assert.equal(report.scene.resources.filter(resource => new URL(resource.url).pathname.endsWith('.glb')).length, 2, 'The scene should load exactly two model files');
  assert.equal(new Set(requests).size, requests.length, 'Scrolling and resizing must not download scene resources again');
  assert.ok(report.scene.resources.every(resource => resource.url.startsWith(origin + '/') && resource.status === 200 && resource.bytes > 0), 'The module and models must be self-hosted, successful resources');
  await scene.setViewport({ width: 1440, height: 1000 });
  await checkSceneAffordance(scene, true);
  await scene.waitForFunction(() => matchMedia('(prefers-reduced-motion: reduce)').matches && document.querySelector('.research-atmosphere').dataset.motion === 'reduced', { polling: 50 });
  await settleScene(scene);
  const contextLossStars = await captureStarFrame(scene);
  healthyStarFrames.set(contextLossStars.key, contextLossStars.pixels);
  const canLoseContext = await scene.$eval('.research-figures canvas', canvas => {
    const extension = canvas.getContext('webgl2').getExtension('WEBGL_lose_context');
    if (!extension) return false;
    window.__restoreSceneContext = () => extension.restoreContext();
    extension.loseContext(); return true;
  });
  assert.ok(canLoseContext, 'Browser QA needs WebGL context-loss support');
  await checkSceneFallback(scene, expectedParagraphs, 'WebGL context loss', healthyStarFrames);
  report.scene.fallbacks.push('context-loss');
  const lostDraws = await sceneDraws(scene);
  await scene.evaluate(() => window.__restoreSceneContext());
  await scene.waitForSelector('.research-atmosphere[data-scene="ready"]', { timeout: 20000 });
  await scene.waitForFunction(before => window.__sceneDraws > before, { polling: 50 }, lostDraws);
  await checkSceneAffordance(scene, true);
  await checkSameStarPixels(scene, (await captureStarFrame(scene)).pixels, contextLossStars.pixels, 'Restoring WebGL must leave the stars-only layer unchanged');
  report.scene.contextRestored = true;
  await context.close();

  for (const failure of ['webgl-unavailable', 'model-error', 'module-error']) {
    const fallback = await browser.newPage();
    fallback.on('pageerror', error => report.errors.push(error.message));
    await fallback.setViewport({ width: 320, height: 844 });
    await setAppearance(fallback, 'light');
    if (failure === 'webgl-unavailable') await fallback.evaluateOnNewDocument(() => {
      const original = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (type, ...args) { return /^(webgl2?|experimental-webgl)$/.test(type) ? null : original.call(this, type, ...args); };
    });
    else {
      await fallback.setRequestInterception(true);
      fallback.on('request', request => {
        const pathname = new URL(request.url()).pathname;
        const blocked = failure === 'model-error' ? pathname.endsWith('.glb') : pathname.endsWith('/research-3d.min.js');
        if (blocked) request.respond({ status: 503, contentType: 'text/plain', body: 'Unavailable for fallback test' });
        else request.continue();
      });
    }
    await fallback.goto(origin, { waitUntil: 'load' });
    await fallback.$eval('.research-atmosphere', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await checkSceneFallback(fallback, expectedParagraphs, failure, healthyStarFrames);
    report.scene.fallbacks.push(failure);
    await fallback.close();
  }
}

async function captureScenePixels(page, action) {
  const index = await page.evaluate(() => { window.__waveProbe.requested = true; return window.__waveProbe.frames.length; });
  await action();
  await page.waitForFunction(index => window.__waveProbe.frames.length > index, { polling: 50 }, index);
  return index;
}

async function checkWebGLResolution(page, state) {
  await page.waitForFunction(() => {
    const canvas = document.querySelector('.research-figures canvas'), rect = canvas.getBoundingClientRect();
    const gl = canvas.getContext('webgl2');
    return Math.abs(gl.drawingBufferWidth - rect.width * devicePixelRatio) <= 1 && Math.abs(gl.drawingBufferHeight - rect.height * devicePixelRatio) <= 1;
  }, { polling: 50, timeout: 5000 });
  const resolution = await page.$eval('.research-figures canvas', canvas => {
    const rect = canvas.getBoundingClientRect(), gl = canvas.getContext('webgl2');
    return { dpr: devicePixelRatio, cssWidth: rect.width, cssHeight: rect.height, pixelsWidth: gl.drawingBufferWidth, pixelsHeight: gl.drawingBufferHeight };
  });
  report.sceneView.resolutions.push({ state, ...resolution });
}

async function checkSceneDirectInteraction(browser, origin, expectedParagraphs) {
  report.sceneView = { resolutions: [], repulsion: [] };
  const context = await browser.createBrowserContext();
  for (const { width, dpr } of [{ width: 1440, dpr: 1 }, { width: 390, dpr: 2.5 }, { width: 320, dpr: 3 }]) {
    const page = await context.newPage();
    page.on('pageerror', error => report.errors.push(error.message));
    await page.setViewport({ width, height: width === 1440 ? 1000 : 844, deviceScaleFactor: dpr, hasTouch: width < 1440 });
    await installScenePixelProbe(page);
    await setAppearance(page, width === 390 ? 'light' : 'dark');
    await page.goto(origin, { waitUntil: 'load' });
    await page.$eval('#research-interests', element => element.scrollIntoView({ block: 'start', behavior: 'instant' }));
    await page.waitForSelector('.research-atmosphere[data-scene="ready"]', { timeout: 30000 });
    await page.waitForSelector('.research-figures canvas[data-ready="true"]');
    await checkWebGLResolution(page, 'inline');
    await checkSceneAffordance(page, width === 1440);
    const progress = () => page.$eval('.research-atmosphere', element => Number(element.dataset.researchProgress));
    const marker = () => page.$eval('.research-prose', element => parseFloat(getComputedStyle(element, '::after').top));
    const initial = await sceneView(page);
    assert.equal(await progress(), 0, 'The Research anchor must open on Research Goal');
    assert.equal(initial.zoom, 1, 'The goal starts with separated figures');
    assert.deepEqual(await page.$$eval('.research-topic h3', elements => elements.map(el => el.textContent)), ['Research Goal', 'Current Research']);
    if (width === 1440) {
      await page.focus('.research-figures');
      await page.keyboard.press('+');
      assert.ok(await progress() > .1 && await progress() < .4, 'Keyboard + must advance the page through the same transition');
      await page.keyboard.press('ArrowRight'); await page.keyboard.press('Home');
      assert.equal(await progress(), 0, 'Home must return to Research Goal');
      assert.deepEqual(await sceneView(page), initial, 'Home must reset the view');
      await page.mouse.move(2, 2);
      const markerStart = await marker();
      const baseline = await captureScenePixels(page, () => page.evaluate(() => window.dispatchEvent(new CustomEvent('themechange'))));
      for (const side of [0, 1]) {
        const point = await page.evaluate(({ baseline, side }) => {
          const frame = window.__waveProbe.frames[baseline], rect = document.querySelector('.research-figures canvas').getBoundingClientRect();
          let xSum = 0, ySum = 0, weight = 0;
          for (let y = Math.floor(frame.height * .3); y < frame.height * .7; y++) for (let x = Math.floor(frame.width * (side ? .6 : .15)); x < frame.width * (side ? .85 : .4); x++) {
            const alpha = frame.pixels[(y * frame.width + x) * 4 + 3];
            xSum += x * alpha; ySum += y * alpha; weight += alpha;
          }
          return { x: rect.left + (xSum / weight + .5) * rect.width / frame.width, y: rect.top + (frame.height - ySum / weight - .5) * rect.height / frame.height };
        }, { baseline, side });
        const hovered = await captureScenePixels(page, () => page.mouse.move(point.x, point.y));
        assert.deepEqual(await sceneView(page), initial, 'Hover repulsion must not rotate or zoom the camera');
        const changed = await page.evaluate(({ baseline, hovered }) => {
          const a = window.__waveProbe.frames[baseline].pixels, b = window.__waveProbe.frames[hovered].pixels;
          let count = 0; for (let i = 0; i < a.length; i += 4) if (a[i] !== b[i] || a[i + 1] !== b[i + 1] || a[i + 2] !== b[i + 2] || a[i + 3] !== b[i + 3]) count++;
          return count;
        }, { baseline, hovered });
        assert.ok(changed > 10, 'Hovering each figure should visibly displace its dots');
        await page.$('.research-figures').then(element => element.screenshot({ path: path.join(output, `scene-repel-${side}.png`) }));
        const restored = await captureScenePixels(page, () => page.mouse.move(2, 2));
        assert.ok(await page.evaluate(({ baseline, restored }) => {
          const a = window.__waveProbe.frames[baseline].pixels, b = window.__waveProbe.frames[restored].pixels;
          return a.every((value, index) => value === b[index]);
        }, { baseline, restored }), 'Leaving the artwork should restore the exact frozen point-cloud pose');
        report.sceneView.repulsion.push({ side, changedPixels: changed, restored: true });
      }
      const box = await page.$eval('.research-figures', el => {
        const rect = el.getBoundingClientRect(); return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
      });
      await page.mouse.move(box.x, box.y);
      const before = await page.evaluate(() => scrollY);
      await page.mouse.wheel({ deltaY: 55 });
      await page.waitForFunction(() => {
        const value = Number(document.querySelector('.research-atmosphere').dataset.researchProgress);
        return value > .15 && value < .85;
      }, { polling: 50 });
      const markerMiddle = await marker();
      assert.ok(markerMiddle > markerStart && await page.evaluate(() => scrollY) > before, 'Wheel over the art must scroll the page and move the marker');
      await page.mouse.wheel({ deltaY: 155 });
      await page.waitForSelector('.research-atmosphere[data-research-progress="1.000"]');
      await page.waitForFunction(() => Number(document.querySelector('.research-figures').dataset.zoom) === 2.8);
      assert.ok(await marker() > markerMiddle, 'The marker must arrive at Current Research');
      await page.mouse.move(2, 2);
      // Inspect the real point colors and the thin, fading halo at Current Research.
      const globe = await captureScenePixels(page, () => page.evaluate(() => window.dispatchEvent(new CustomEvent('themechange'))));
      const globeStats = await page.evaluate(globe => {
        const { width, height, pixels } = window.__waveProbe.frames[globe];
        const quadrants = Array.from({ length: 4 }, () => ({ blue: 0, white: 0 }));
        let coreOpacity = 0, haloOpacity = 0, core = 0, halo = 0;
        for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
          const index = (y * width + x) * 4, alpha = pixels[index + 3];
          if (alpha < 8) continue;
          const radius = Math.hypot(x + .5 - width / 2, y + .5 - height / 2) / width;
          if (radius < .35) {
            const sector = quadrants[Number(x >= width / 2) + 2 * Number(y >= height / 2)];
            if (pixels[index + 2] - pixels[index] > alpha * .18) sector.blue++;
            else sector.white++;
            core++; coreOpacity += alpha;
          } else if (radius > .43) { halo++; haloOpacity += alpha; }
        }
        return { quadrants, core, halo, brighterCore: coreOpacity / core > haloOpacity / halo };
      }, globe);
      assert.ok(globeStats.quadrants.every(sector => sector.blue > 15 && sector.white > 15), 'The merged sphere must interleave white and blue particles in every quadrant');
      assert.ok(globeStats.halo > 8 && globeStats.halo < globeStats.core / 4 && globeStats.brighterCore, 'The globe must have a sparse, softer exterior halo');
      await page.$('.research-figures').then(element => element.screenshot({ path: path.join(output, 'scene-globe.png') }));
      await page.mouse.wheel({ deltaY: -230 });
      await page.waitForSelector('.research-atmosphere[data-research-progress="0.000"]');
      await page.waitForFunction(() => Number(document.querySelector('.research-figures').dataset.zoom) === 1);
      assert.equal(await marker(), markerStart, 'The marker must return to Research Goal on reverse scroll');
      const separated = await captureScenePixels(page, () => page.evaluate(() => window.dispatchEvent(new CustomEvent('themechange'))));
      assert.ok(await page.evaluate(({ baseline, separated }) => {
        const frames = window.__waveProbe.frames;
        return frames[baseline].pixels.every((value, index) => value === frames[separated].pixels[index]);
      }, { baseline, separated }), 'Scrolling back must restore the separated figures exactly with reduced motion');
      report.sceneView.globe = globeStats;
      report.sceneView.scrollTransition = true;
      report.sceneView.keyboardReset = true;
    } else {
      assert.equal(await page.$eval('.research-figures', element => getComputedStyle(element).pointerEvents), 'none', 'Mobile artwork must not intercept prose gestures');
      await page.$eval('#current-research', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
      const before = await page.evaluate(() => scrollY);
      const startProgress = await progress();
      await touchScene(page, 0, -130, '#current-research');
      await page.waitForFunction(before => scrollY > before + 20, { polling: 50 }, before);
      await page.waitForFunction(start => Number(document.querySelector('.research-atmosphere').dataset.researchProgress) > start + .15, { polling: 50 }, startProgress);
      assert.deepEqual(await sceneAngles(page), { yaw: initial.yaw, pitch: initial.pitch }, 'Native mobile scrolling must advance the story without rotating the artwork');
    }
    await checkResearchProse(page, expectedParagraphs);
    await checkNoOverflow(page, width, 'Direct scene interaction');
    await page.$eval('.research-atmosphere', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await page.$('.research-atmosphere').then(element => element.screenshot({ path: path.join(output, `scene-direct-${width}-dpr${dpr}.png`) }));
    await page.close();
  }
  await context.close();
}

async function main() {
  await fs.mkdir(output, { recursive: true });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;
  let browser;
  let page;
  try {
    browser = await puppeteer.launch({ headless: true, args: ['--no-sandbox', '--disable-dev-shm-usage', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
    page = await browser.newPage();
    await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'reduce' }]);
    page.on('pageerror', error => report.errors.push(error.message));
    for (const route of ['/', '/publications/', '/projects/', '/cv/', '/projects/fafm', '/projects/vista']) {
      const response = await page.goto(origin + route, { waitUntil: 'networkidle0' });
      assert.equal(response.status(), 200, route + ' must load');
      const metadata = await page.evaluate(() => ({
        title: document.title,
        description: document.querySelector('meta[name="description"]')?.content,
        canonical: document.querySelector('link[rel="canonical"]')?.href,
        h1: document.querySelectorAll('h1').length,
        json: [...document.querySelectorAll('script[type="application/ld+json"]')].map(el => JSON.parse(el.textContent)),
        citations: [...document.querySelectorAll('meta[name="citation_author"]')].map(el => el.content),
        cards: [...document.querySelectorAll('.project-title a')].map(el => ({ text: el.textContent.trim(), href: el.href }))
      }));
      report.pages.push({ route, ...metadata });
      assert.ok(metadata.title && metadata.description, route + ' needs title and description');
      assert.equal(metadata.canonical, 'https://kenn3o3.github.io' + route, route + ' canonical');
      assert.equal(metadata.h1, 1, route + ' should have one H1');
      assert.ok(metadata.json.length, route + ' needs structured data');
      if (['/', '/publications/', '/projects/'].includes(route)) {
        assert.equal(metadata.cards.length, 4, route + ' must include the four public works');
        assert.ok(metadata.cards.every(card => !card.text.includes('Cooperative Multi-Agent')), 'Unpublished work must stay hidden');
        assert.ok(metadata.cards.every(card => !card.href.startsWith(origin)), 'Card titles should link directly to research resources');
        const fyp = metadata.cards.find(card => card.text.includes('Quadruped'));
        assert.ok(fyp && fyp.href.includes('10.13140/RG.2.2.34375.61601'), 'FYP title should use the correct DOI');
      }
      if (route === '/projects/fafm') assert.equal(metadata.citations.length, 15, 'FAFM citation author list');
    }

    let researchParagraphs;
    let bannerSources;
    for (const width of [1440, 390, 320]) {
      await page.setViewport({ width, height: width === 1440 ? 1000 : 844, deviceScaleFactor: 1 });
      await page.goto(origin, { waitUntil: 'networkidle0' });
      assert.ok(await page.$eval('link[rel="stylesheet"]', el => new URL(el.href).origin === location.origin), 'Preview must use the built stylesheet');
      await loadImages(page);
      await checkLayout(page, width);

      assert.equal(await page.$('.banner-toggle'), null, 'Ambient footage should not have a Play/Pause button');
      const panels = await checkBannerGrid(page, width);
      bannerSources = await page.$$eval('.experiment-banner video', elements => elements.map(el => el.currentSrc || el.src || el.querySelector('source')?.src));
      assert.equal(bannerSources.length, 4, 'Each task needs its own paired video');
      assert.equal(new Set(bannerSources).size, 4, 'Four distinct tasks should be shown');
      assert.ok(bannerSources.every(source => source.startsWith(origin + '/')), 'Banner media should use local site resources');
      await page.$eval('.research-footer', el => el.scrollIntoView({ block: 'end', behavior: 'instant' }));
      await page.waitForFunction(() => document.querySelector('.experiment-banner').getBoundingClientRect().bottom <= 0);
      await page.$eval('.experiment-banner', el => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
      await page.waitForFunction(() => {
        const rect = document.querySelector('.experiment-banner').getBoundingClientRect();
        return rect.top >= 0 && rect.bottom <= innerHeight;
      });
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      assert.ok(await page.$$eval('.experiment-banner video', elements => elements.length === 4 && elements.every(el => el.paused)), 'Reduced motion must prevent every task video from autoplaying');
      assert.ok(await page.$$eval('.experiment-banner video', elements => elements.every(el => el.muted)), 'Every ambient channel must stay muted');
      await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'no-preference' }]);
      await page.waitForFunction(() => {
        const videos = [...document.querySelectorAll('.experiment-banner video')];
        return videos.length === 4 && videos.every(video => !video.paused && video.currentTime > 0.05);
      }, { timeout: 10000 });
      const taskDurations = await page.$$eval('.experiment-banner video', elements => elements.map(video => video.duration));
      assert.ok(taskDurations.every(duration => Number.isFinite(duration) && duration > 0 && duration <= 10.5), 'Task loops must not retain the original montage duration');
      await page.$eval('.research-footer', el => el.scrollIntoView({ block: 'end', behavior: 'instant' }));
      await page.waitForFunction(() => [...document.querySelectorAll('.experiment-banner video')].every(video => video.paused));
      await page.$eval('.experiment-banner', el => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
      await page.waitForFunction(() => [...document.querySelectorAll('.experiment-banner video')].every(video => !video.paused));
      await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'reduce' }]);
      await page.waitForFunction(() => [...document.querySelectorAll('.experiment-banner video')].every(video => video.paused));

      assert.ok(await page.evaluate(() => Boolean(document.querySelector('#research-interests').compareDocumentPosition(document.querySelector('#selected-work')) & Node.DOCUMENT_POSITION_FOLLOWING)), 'Research interests should precede publications');
      researchParagraphs = await checkResearchProse(page, researchParagraphs);
      await checkNoOverflow(page, width, 'Visible research prose');
      assert.equal(await page.$('.learning-demo'), null, 'Standalone demonstration should be removed');
      assert.equal(await page.$('.demo-replay'), null, 'Decorative research background should not have Replay controls');
      await page.$eval('.research-atmosphere', el => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
      await page.waitForSelector('canvas.research-stars[data-ready="true"]');
      assert.equal(await page.$eval('canvas.research-stars', el => el.getAttribute('aria-hidden')), 'true', 'Research canvas must be decorative');
      if (width === 1440) await checkCanvasResolution(page);
      await page.waitForFunction(() => document.querySelector('.research-atmosphere').dataset.motion === 'reduced');
      const pointer = await page.$eval('.research-atmosphere', el => {
        const rect = el.getBoundingClientRect();
        return { x: Math.max(1, Math.min(innerWidth - 1, rect.right - 30)), y: Math.max(1, Math.min(innerHeight - 1, rect.top + rect.height / 2)) };
      });
      await page.mouse.move(pointer.x, pointer.y);
      await checkResearchProse(page, researchParagraphs);
      if (width === 390) {
        await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'no-preference' }]);
        await page.waitForFunction(() => document.querySelector('.research-atmosphere').dataset.motion === 'running');
        await checkResearchProse(page, researchParagraphs);
        await page.$eval('.research-footer', el => el.scrollIntoView({ block: 'end', behavior: 'instant' }));
        await page.waitForFunction(() => document.querySelector('.research-atmosphere').dataset.motion === 'paused');
        await page.$eval('.research-atmosphere', el => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
        await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'reduce' }]);
        await page.waitForFunction(() => document.querySelector('.research-atmosphere').dataset.motion === 'reduced');
      }
      await checkResearchProse(page, researchParagraphs);
      await checkNoOverflow(page, width, 'Decorative research canvas');
      await page.$('.research-atmosphere').then(area => area.screenshot({ path: path.join(output, `research-area-${width}.png`) }));

      const accounts = await page.$$('.contact-account');
      assert.equal(accounts.length, 2, 'WeChat and Discord contact details should be available');
      await accounts[0].$('summary').then(summary => summary.click());
      await page.waitForSelector('.contact-account[open] .contact-qr', { visible: true });
      await page.$eval('.contact-qr', img => img.decode());
      assert.ok(await page.$eval('.contact-qr', img => img.naturalWidth > 0), 'WeChat QR code must load');
      await page.$eval('.contact-account[open] .contact-popover', el => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
      await checkNoOverflow(page, width, 'Open WeChat contact');
      await page.screenshot({ path: path.join(output, `contact-wechat-${width}.png`) });
      await page.keyboard.press('Escape');
      assert.equal(await accounts[0].evaluate(el => el.open), false, 'Escape must close WeChat details');

      await accounts[1].$('summary').then(summary => summary.click());
      await page.waitForSelector('.contact-account[open] .copy-contact', { visible: true });
      const username = await accounts[1].$eval('code', el => el.textContent.trim());
      assert.equal(username, 'wonglikhangkenny', 'Discord contact must show the correct username');
      assert.equal(await accounts[1].$eval('.copy-contact', el => el.dataset.copy), username, 'Copy action must use the displayed username');
      await accounts[1].$('.copy-contact').then(button => button.click());
      await page.waitForFunction(() => document.querySelector('.contact-account[open] .copy-status').textContent.length > 0);
      const copyStatus = await accounts[1].$eval('.copy-status', el => el.textContent);
      assert.ok(['Username copied.', 'Select and copy the username above.'].includes(copyStatus), 'Copy action should give a useful result or fallback');
      await checkNoOverflow(page, width, 'Open Discord contact');
      await page.screenshot({ path: path.join(output, `contact-discord-${width}.png`) });
      await page.keyboard.press('Escape');
      assert.equal(await accounts[1].evaluate(el => el.open), false, 'Escape must close Discord details');
      assert.equal(await page.$('.research-brand'), null, 'No initials logo');
      assert.equal(await page.$('#tactile-study'), null, 'Removed standalone interactive sketch');
      await checkResearchProse(page, researchParagraphs);
      report.interactions.push({ width, autoplay: true, offscreenPause: true, reducedMotionPause: true, bannerColumns: panels, taskDurations, researchProseVisible: true, decorativeCanvasReady: true, canvasMotionChecked: width === 390, wechatQR: true, discordUsername: username, copyStatus, escapeClosesContacts: true });
      // Full-page capture can temporarily resize Chrome's viewport and disturb
      // IntersectionObserver; capture only after playback interactions finish.
      await page.evaluate(() => { document.activeElement?.blur(); window.scrollTo({ top: 0, behavior: 'instant' }); });
      await page.screenshot({ path: path.join(output, `home-${width}-viewport.png`) });
      await page.screenshot({ path: path.join(output, `home-${width}-full.png`), fullPage: true });

    }
    // Check crisp canvas backing at both standard and high-density desktop DPRs.
    await page.setViewport({ width: 1440, height: 1000, deviceScaleFactor: 2 });
    await page.goto(origin, { waitUntil: 'networkidle0' });
    await checkCanvasResolution(page);
    await checkResearchProse(page, researchParagraphs);
    await page.$eval('.research-atmosphere', el => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await page.$('.research-atmosphere').then(area => area.screenshot({ path: path.join(output, 'research-area-1440-dpr2.png') }));
    // Inspect intermediate breakpoints without repeating every interaction.
    for (const width of [1024, 768]) {
      await page.setViewport({ width, height: 1000, deviceScaleFactor: 1 });
      await page.goto(origin, { waitUntil: 'networkidle0' });
      await loadImages(page);
      await checkLayout(page, width);
      await checkBannerGrid(page, width);
      await checkResearchProse(page, researchParagraphs);
      await page.$eval('.research-atmosphere', el => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
      await page.waitForSelector('canvas.research-stars[data-ready="true"]');
      await page.$('.research-atmosphere').then(area => area.screenshot({ path: path.join(output, `research-area-${width}.png`) }));
      await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
      await page.screenshot({ path: path.join(output, `home-${width}-viewport.png`) });
      await page.screenshot({ path: path.join(output, `home-${width}-full.png`), fullPage: true });
    }
    await checkThemeBehavior(browser, origin, researchParagraphs);
    await checkResearchScene(browser, origin, researchParagraphs);
    await checkWavingScene(browser, origin);
    await checkSceneDirectInteraction(browser, origin, researchParagraphs);
    const noScript = await browser.newPage();
    await noScript.setJavaScriptEnabled(false);
    await noScript.setViewport({ width: 390, height: 844 });
    await noScript.goto(origin, { waitUntil: 'networkidle0' });
    await checkResearchProse(noScript, researchParagraphs);
    assert.equal(await noScript.$eval('canvas.research-stars', el => el.getAttribute('aria-hidden')), 'true', 'Non-JavaScript reading should not depend on decorative canvas content');
    assert.equal(await noScript.$eval('.theme-picker', el => getComputedStyle(el).display), 'none', 'JavaScript-disabled reading should not display inactive theme controls');
    await checkSceneAffordance(noScript, false);
    await checkNoOverflow(noScript, 390, 'JavaScript-disabled research content');
    report.noJavaScript = { researchProseVisible: true, canvasDecorative: true };
    await setAppearance(noScript, 'light');
    const lightBackground = await noScript.evaluate(() => getComputedStyle(document.body).backgroundColor);
    await setAppearance(noScript, 'dark');
    const darkBackground = await noScript.evaluate(() => getComputedStyle(document.body).backgroundColor);
    assert.notEqual(darkBackground, lightBackground, 'Without JavaScript, the page should still follow the OS color scheme');
    await checkResearchProse(noScript, researchParagraphs);
    report.noJavaScript.systemTheme = { lightBackground, darkBackground };
    await noScript.close();
    for (const resource of ['/files/vista/vista-corl-2026-poster.pdf', '/files/kenny-wong-cv.pdf', ...bannerSources.map(source => new URL(source).pathname), '/robots.txt', '/sitemap.xml']) {
      const response = await fetch(origin + resource);
      assert.equal(response.status, 200, resource + ' must be available');
      await response.arrayBuffer();
    }
    for (const hidden of ['/files/resume.pdf', '/projects/mavla', '/files/mavla/mavla.bib', '/images/projects/mavla-method.webp', '/ulife/']) {
      const response = await fetch(origin + hidden);
      assert.equal(response.status, 404, hidden + ' must not be published');
    }
    const sitemap = await fetch(origin + '/sitemap.xml').then(response => response.text());
    assert.ok(!sitemap.includes('mavla'), 'Unpublished work must not appear in the sitemap');
    assert.ok(!sitemap.includes('/ulife'), 'Hidden university post must not appear in the sitemap');
    assert.ok(!sitemap.includes('/blogs/'), 'Retired writing index must not appear in the sitemap');
    await page.goto(origin + '/blogs/', { waitUntil: 'networkidle0' });
    assert.ok(await page.$eval('meta[name="robots"]', el => el.content.includes('noindex')), 'Retired writing index must be noindex');
    assert.ok(await page.$('a[href="/#research-interests"]'), 'Retired writing index should point to current research');
    assert.deepEqual(report.errors, [], 'Unexpected browser JavaScript errors');
    report.passed = true;
  } catch (error) {
    report.passed = false;
    report.failure = error.stack;
    if (page) report.media = await page.evaluate(() => {
      return [...document.querySelectorAll('.experiment-banner video')].map(video => {
        const rect = video.getBoundingClientRect();
        return {
        paused: video.paused, currentTime: video.currentTime,
        readyState: video.readyState, networkState: video.networkState,
        currentSrc: video.currentSrc, muted: video.muted,
        error: video.error && { code: video.error.code, message: video.error.message },
        hidden: document.hidden, reducedMotion: matchMedia('(prefers-reduced-motion: reduce)').matches,
        bounds: { top: rect.top, bottom: rect.bottom, viewportHeight: innerHeight }
        };
      });
    }).catch(() => null);
    if (page) report.researchCanvas = await page.evaluate(() => ({
      motion: document.querySelector('.research-atmosphere')?.dataset.motion,
      ready: document.querySelector('.research-stars')?.dataset.ready,
      reducedMotion: matchMedia('(prefers-reduced-motion: reduce)').matches,
      documentHidden: document.hidden
    })).catch(() => null);
    throw error;
  } finally {
    await fs.writeFile(path.join(output, 'report.json'), JSON.stringify(report, null, 2));
    if (browser) await browser.close();
    await new Promise(resolve => server.close(resolve));
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
