/* Validate the actual Jekyll output. Run after `bundle exec jekyll build`. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const http = require('node:http');
const puppeteer = require('puppeteer');

const root = path.resolve('_site');
const output = '/tmp/kenny-site-browser-results';
const report = { pages: [], layouts: [], interactions: [], errors: [] };
const types = { '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp', '.svg': 'image/svg+xml', '.pdf': 'application/pdf', '.mp4': 'video/mp4', '.glb': 'model/gltf-binary', '.gz': 'application/gzip', '.woff2': 'font/woff2' };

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
  const columns = width > 800 ? 4 : 2;
  for (let i = 1; i < panels.length; i++) {
    const panel = panels[i];
    if (i % columns) {
      const previous = panels[i - 1];
      assert.ok(Math.abs(panel.left - previous.right - 2) <= 1 && Math.abs(panel.top - previous.top) <= 1, 'Adjacent tasks should share a thin vertical divider');
    }
    if (i >= columns) {
      const above = panels[i - columns];
      assert.ok(Math.abs(panel.top - above.bottom - 2) <= 1 && Math.abs(panel.left - above.left) <= 1, 'Mobile task columns should align across the horizontal divider');
    }
  }
  return panels;
}

async function checkHeroLayout(page, width) {
  const { profile, summary, art, banner, work, interests } = await page.evaluate(() => {
    const box = selector => document.querySelector(selector).getBoundingClientRect().toJSON();
    return { profile: box('.profile-copy'), summary: box('.profile-summary'), art: box('.research-atmosphere'), banner: box('.experiment-banner'),
      work: box('#selected-work'), interests: box('#research-interests') };
  });
  assert.ok(art.width && art.height && art.bottom <= banner.top && banner.bottom <= work.top, 'The artwork, recordings and selected works should occupy separate areas');
  assert.ok(work.bottom <= interests.top, 'Selected works should precede the longer research description');
  assert.ok(Math.abs(art.left + art.right - width) <= 2, 'The greeting should start on the centerline');
  if (width > 800) {
    assert.ok(profile.right <= art.left && art.right <= summary.left && profile.bottom > art.top && summary.top < art.bottom,
      'Desktop artwork should sit between the identity and research summary');
  } else {
    assert.ok(profile.bottom <= summary.top && summary.bottom <= art.top, 'Mobile artwork should sit below the profile');
  }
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
  const controls = await page.$$eval('.research-header .theme-picker [data-theme-choice]', buttons => buttons.map(button => ({
    choice: button.dataset.themeChoice, pressed: button.getAttribute('aria-pressed'),
    label: button.getAttribute('aria-label') || button.textContent.trim()
  })));
  assert.deepEqual(controls.map(control => control.choice).sort(), ['dark', 'light', 'system'], 'Header should expose Light, Dark and System choices');
  assert.ok(controls.every(control => control.label), 'Theme choices must have labels');
  assert.deepEqual(controls.filter(control => control.pressed === 'true').map(control => control.choice), [preference], 'The selected theme preference should be announced');
}

async function chooseTheme(page, choice) {
  await page.click('.theme-options');
  await page.click(`[data-theme-choice="${choice}"]`);
  await page.waitForSelector('.theme-options[aria-expanded="false"]');
}

async function checkThemeReadability(page, theme, route, width) {
  await page.evaluate(async () => { if (window.MathJax?.startup?.promise) await window.MathJax.startup.promise; });
  await page.click('.theme-options');
  await page.waitForSelector('.theme-options[aria-expanded="true"]');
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
  assert.ok(colors.controls.every(control => control.right > control.left && control.bottom > control.top), 'Opening the theme menu must reveal all choices');
  assert.ok(colors.controls.every(control => control.contrast >= 4.5), `${theme} theme-control labels need readable contrast at ${width}px: ${JSON.stringify(colors.controls)}`);
  assert.ok(colors.controls.every(control => control.left >= -1 && control.right <= width + 1), `Theme controls should fit the ${width}px header`);
  for (let i = 1; i < colors.controls.length; i++) {
    assert.ok(colors.controls[i - 1].right <= colors.controls[i].left + 1 || colors.controls[i - 1].bottom <= colors.controls[i].top + 1, 'Theme buttons must not overlap');
  }
  await checkNoOverflow(page, width, `${theme} theme on ${route}`);
  await page.keyboard.press('Escape');
  await page.waitForSelector('.theme-options[aria-expanded="false"]');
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
  await themed.click('.theme-toggle');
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
  await other.click('.theme-toggle');
  await checkTheme(themed, 'light', 'light');
  await chooseTheme(other, 'system');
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
  await chooseTheme(denied, 'light');
  await checkTheme(denied, 'light', 'light');
  await denied.reload({ waitUntil: 'load' });
  await checkTheme(denied, 'system', 'dark');
  report.themes.behavior.deniedStorageGraceful = true;
  await deniedContext.close();

  await setAppearance(themed, 'light');
  await themed.bringToFront();
  const routes = ['/', '/publications/', '/projects/', '/cv/', '/blogs/', '/sitemap/', '/teaching/csci1130b/'];
  for (const width of [1440, 390, 320]) {
    await themed.setViewport({ width, height: width === 1440 ? 1000 : 844, deviceScaleFactor: 1 });
    for (const theme of ['light', 'dark']) {
      await chooseTheme(themed, theme);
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
        await themed.waitForSelector('.research-figures canvas[data-ready="true"]');
        await themed.waitForFunction(() => document.querySelector('.research-atmosphere').dataset.motion === 'reduced');
        await checkHeroLayout(themed, width);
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

async function checkHeroArtwork(page, fallback) {
  const result = await page.$eval('.research-atmosphere', host => {
    const logo = host.querySelector('.kw-mark');
    return {
      grid: getComputedStyle(host, '::before').backgroundImage,
      logoVisible: logo.checkVisibility({ opacityProperty: true, visibilityProperty: true }),
      canvases: host.querySelectorAll('canvas').length
    };
  });
  assert.match(result.grid, /radial-gradient/, 'The tactile dot grid should be available independently of WebGL');
  assert.equal(result.logoVisible, fallback, 'The static KW mark should give way to the point clouds when ready');
  assert.ok(result.canvases <= 1, 'The decorative grid should not need a second drawing surface');
}

async function checkSceneFallback(page, expectedParagraphs, reason) {
  await page.waitForSelector('.research-atmosphere[data-scene="fallback"]', { timeout: 20000 });
  await checkSceneAffordance(page, false);
  await checkHeroArtwork(page, true);
  await checkResearchProse(page, expectedParagraphs);
  await checkNoOverflow(page, page.viewport().width, reason);
}

async function installScenePixelProbe(page) {
  await page.evaluateOnNewDocument(() => {
    const probe = window.__waveProbe = { frames: [], requested: false, pending: false, points: 0, vertices: 0, colorSurfaces: 0, depthSurfaces: 0 };
    for (const Context of [window.WebGLRenderingContext, window.WebGL2RenderingContext]) {
      if (!Context) continue;
      for (const method of ['drawArrays', 'drawElements', 'drawArraysInstanced', 'drawElementsInstanced']) {
        const original = Context.prototype[method];
        if (!original) continue;
        Context.prototype[method] = function (...args) {
          const result = original.apply(this, args);
          if (!this.canvas.closest?.('.research-figures')) return result;
          if (args[0] === this.POINTS) {
            probe.points++;
            probe.vertices += method.startsWith('drawArrays') ? args[2] : args[1];
          } else if (this.getParameter(this.COLOR_WRITEMASK).some(Boolean)) probe.colorSurfaces++;
          else probe.depthSurfaces++;
          if (probe.requested && !probe.pending) {
            probe.pending = true;
            queueMicrotask(() => {
              const width = this.drawingBufferWidth, height = this.drawingBufferHeight;
              const pixels = new Uint8Array(width * height * 4);
              this.readPixels(0, 0, width, height, this.RGBA, this.UNSIGNED_BYTE, pixels);
              probe.frames.push({ width, height, pixels, premultiplied: this.getContextAttributes().premultipliedAlpha,
                points: probe.points, vertices: probe.vertices, depthSurfaces: probe.depthSurfaces });
              probe.requested = probe.pending = false;
            });
          }
          return result;
        };
      }
    }
  });
}

// Export the WebGL buffers we already measured. An element screenshot can
// alter the viewport and trigger pointerleave before the probe is armed.
async function saveSceneFrames(page, indices, prefix) {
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
    const context = composite.getContext('2d'); context.fillStyle = '#0d1619'; context.fillRect(0, 0, frame.width, frame.height); context.drawImage(raw, 0, 0);
    return composite.toDataURL('image/png').split(',')[1];
  }), indices);
  await Promise.all(captures.map((capture, index) => fs.writeFile(path.join(output, `${prefix}-${index}.png`), Buffer.from(capture, 'base64'))));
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
  // Capture GPU output and distinguish visible dots from solid color surfaces.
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
      // Count movement into and out of transparent pixels at each joint.
      const moved = (a, b, i) => (!a[i] && b[i] > 8) || (!b[i] && a[i] > 8);
      const changed = (a, b, side, armsOnly = false) => {
        let count = 0;
        for (let y = armsOnly ? Math.floor(a.height * .45) : 0; y < a.height; y++) for (let x = side ? a.width / 2 | 0 : 0; x < (side ? a.width : a.width / 2); x++) {
          const index = (y * a.width + x) * 4;
          if (moved(a.pixels, b.pixels, index + 3)) count++;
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
          if (moved(a.pixels, b.pixels, index + 3)) count++;
        }
        return count;
      };
      const torsoChanges = [[.235, .335], [.68, .78]].map(([x0, x1]) => Math.max(...frames.slice(1).map(frame => regionChanges(frames[0], frame, x0, x1, .40, .62))));
      const feet = [0, 1].map(side => {
        const x0 = side / 2, x1 = (side + 1) / 2;
        const centers = frames.map(frame => {
          let xSum = 0, ySum = 0, weight = 0;
          for (let y = 0; y < frame.height * .15; y++) for (let x = Math.floor(frame.width * x0); x < frame.width * x1; x++) {
            if (!frame.pixels[(y * frame.width + x) * 4 + 3]) continue;
            xSum += x; ySum += y; weight++;
          }
          return { x: xSum / weight, y: ySum / weight, weight };
        });
        return { painted: centers.every(center => center.weight > 0),
          maxShiftPixels: Math.max(...centers.map(center => Math.hypot(center.x - centers[0].x, center.y - centers[0].y))) };
      });
      return { frames: frames.length, leftChanged: frames.slice(1).map(frame => changed(frames[0], frame, 0)), rightChanged: frames.slice(1).map(frame => changed(frames[0], frame, 1)), armWindows, wrap, torsoChanges, feet };
    }, { ticks, quarterTicks, seams });
    assert.equal(motion.frames, ticks.length, 'Capture more than two full clip cycles');
    assert.ok(motion.armWindows.every(count => count > 10), 'Both waving arms must visibly move during every 0.75s observation window');
    assert.ok(motion.torsoChanges.every(count => count > 10), 'Both chest regions must visibly move independently of the waving hands');
    assert.ok(motion.feet.every(foot => foot.painted && foot.maxShiftPixels < 1.5), `Both figures must keep their feet planted throughout the sway: ${JSON.stringify(motion.feet)}`);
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
      return { frozen: a.pixels.every((value, index) => value === b.pixels[index]), points: probe.points, colorSurfaces: probe.colorSurfaces, depthSurfaces: probe.depthSurfaces,
        greetingVertices: b.vertices - a.vertices, greetingDraws: { points: b.points - a.points, depth: b.depthSurfaces - a.depthSurfaces } };
    });
    assert.ok(rendering.frozen, 'Reduced motion must freeze the articulated pose, including explicit redraws');
    assert.ok(rendering.points > 0 && rendering.colorSurfaces === 0, 'Only point primitives may write visible figure colors; depth-only occlusion surfaces are allowed');
    assert.equal(rendering.greetingVertices, 17730, 'Batching must preserve the full sampled greeting');
    assert.deepEqual(rendering.greetingDraws, { points: 2, depth: 2 }, 'Each greeting redraw needs one point batch and one depth pass per figure');
    await page.evaluate(() => {
      window.__waveProbe.requested = true;
      document.querySelector('.theme-toggle').click();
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
    assert.ok(robotColors.every(color => color.pixels > 0 && color.rgb[2] > color.rgb[1] + 5 && color.rgb[1] > color.rgb[0] + 8), 'G1 dots should remain visibly blue in dark and light themes');
    report.waving = { assets, camera, sampledSeconds: quarterTicks.at(-1) * clockStep / 1000, ...motion, ...rendering, robotColors };
    await saveSceneFrames(page, [0, 2, 4, 6].map(index => ticks.indexOf(quarterTicks[index])), 'wave-phase');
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
  const isResource = url => /(?:\/research-3d\.min\.js|\.points\.gz|\.glb)$/.test(new URL(url).pathname);
  const requests = [], responses = [], held = [], videos = [];
  let releaseScene = false, resourcesHeld = () => {};
  await scene.setRequestInterception(true);
  scene.on('request', request => {
    if (new URL(request.url()).pathname.endsWith('.mp4')) videos.push(request.url());
    if (isResource(request.url())) {
      requests.push(request.url());
      if (!releaseScene) {
        held.push(request);
        if (held.length === 3) resourcesHeld();
        return;
      }
    }
    request.continue();
  });
  scene.on('response', response => {
    if (isResource(response.url())) responses.push(response.buffer().then(buffer => ({ url: response.url(), bytes: buffer.length, status: response.status() })));
  });
  report.scene = { interactions: [], fallbacks: [] };
  await scene.setViewport({ width: 390, height: 180, deviceScaleFactor: 1, hasTouch: true });
  await setAppearance(scene, 'light');
  await scene.goto(origin + '/publications/', { waitUntil: 'load' });
  assert.equal(requests.length, 0, 'Interior pages must not fetch the 3D module or models');
  await scene.goto(origin, { waitUntil: 'load' });
  const models = await scene.$eval('.research-atmosphere', ({ dataset }) =>
    [dataset.humanModel, dataset.robotModel].map(url => new URL(url, document.baseURI).href));
  assert.deepEqual(models.map(url => new URL(url).pathname), ['/files/research/human.points.gz', '/files/research/unitree-g1.points.gz']);
  await checkHeroArtwork(scene, true);
  await settleScene(scene);
  assert.equal(requests.length, 0, 'Distant research artwork should load only near the viewport');
  await scene.setViewport({ width: 390, height: 844, deviceScaleFactor: 1, hasTouch: true });
  await loadImages(scene);
  await scene.$eval('.research-atmosphere', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
  await scene.waitForSelector('.research-atmosphere[data-scene="loading"]');
  await new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('The 3D module and both point buffers should load concurrently')), 20000);
    resourcesHeld = () => { clearTimeout(timeout); resolve(); };
    if (held.length === 3) resourcesHeld();
  });
  const positions = () => scene.$$eval('.research-atmosphere, .experiment-banner, #selected-work, .research-topic > p, .research-contact', elements => elements.map(element => {
    const rect = element.getBoundingClientRect();
    return { top: rect.top + scrollY, height: rect.height };
  }));
  const beforeLoading = await positions();
  await checkHeroArtwork(scene, true);
  await scene.$('.research-atmosphere').then(element => element.screenshot({ path: path.join(output, 'scene-models-loading.png') }));
  releaseScene = true;
  await Promise.all(held.map(request => request.continue()));
  await scene.waitForSelector('.research-atmosphere[data-scene="ready"]', { timeout: 30000 });
  await scene.waitForSelector('.research-figures canvas[data-ready="true"]');
  await settleScene(scene);
  const afterLoading = await positions();
  await checkHeroArtwork(scene, false);
  assert.ok(beforeLoading.every((position, index) => Math.abs(position.top - afterLoading[index].top) <= 1 && Math.abs(position.height - afterLoading[index].height) <= 1), 'Loading the 3D models must not move the hero, videos or following sections');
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
    assert.ok(await scene.evaluate(() => getSelection().toString().length > 3), 'Research prose must remain selectable');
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
      assert.equal(await scene.$eval('.research-figures', element => getComputedStyle(element).pointerEvents), 'none', 'Mobile artwork must not intercept touch scrolling');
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
      await chooseTheme(scene, theme);
      await checkTheme(scene, theme, theme);
      await scene.$eval('.research-atmosphere', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
      await checkHeroArtwork(scene, false);
      await scene.$('.research-atmosphere').then(element => element.screenshot({ path: path.join(output, `scene-${width}-${theme}.png`) }));
    }
    report.scene.interactions.push({ width, drag: width === 1440, keyboard: width === 1440, textSelection: true, touchScroll: width < 1440 });
  }
  await settleScene(scene);
  const still = await sceneDraws(scene); await settleScene(scene);
  assert.equal(await sceneDraws(scene), still, 'Reduced motion must not run an idle WebGL render loop');
  assert.deepEqual(videos, [], 'Reduced motion should show posters without downloading any video');
  await scene.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'no-preference' }]);
  await scene.waitForFunction(before => window.__sceneDraws > before, { polling: 50 }, still);
  await scene.evaluate(() => scrollTo({ top: 880, behavior: 'instant' }));
  await scene.waitForSelector('.research-atmosphere[data-motion="rotating"]');
  const background = await context.newPage();
  await scene.waitForFunction(() => document.hidden && document.querySelector('.research-atmosphere').dataset.motion === 'paused', { polling: 50 });
  const paused = await sceneDraws(scene);
  await new Promise(resolve => setTimeout(resolve, 250));
  assert.equal(await sceneDraws(scene), paused, 'Hidden tabs must stop drawing the rotating surface');
  await scene.bringToFront(); await background.close();
  await scene.waitForFunction(before => window.__sceneDraws > before, { polling: 50 }, paused);
  await scene.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
  await scene.waitForSelector('.research-atmosphere[data-motion="running"]');
  await setAppearance(scene, 'light');
  report.scene.motion = { reducedIdlePaused: true, directInteractionRenders: true, backgroundRotates: true, returnResumes: true, hiddenPaused: true };
  report.scene.resources = await Promise.all(responses);
  assert.deepEqual(requests.filter(url => !new URL(url).pathname.endsWith('.js')).sort(), models.sort(), 'Only the two declared point buffers may load, never the source GLBs');
  assert.equal(report.scene.resources.length, 3, 'Only the 3D module and two point buffers should load');
  assert.equal(new Set(requests).size, requests.length, 'Scrolling and resizing must not download scene resources again');
  assert.ok(report.scene.resources.every(resource => resource.url.startsWith(origin + '/') && resource.status === 200 && resource.bytes > 0), 'The module and models must be self-hosted, successful resources');
  report.scene.bytes = report.scene.resources.reduce((sum, resource) => sum + resource.bytes, 0);
  assert.ok(report.scene.bytes <= 550000, `The 3D module and point buffers must fit in 550 kB (got ${report.scene.bytes} bytes)`);
  await scene.setViewport({ width: 1440, height: 1000 });
  await checkSceneAffordance(scene, true);
  await scene.waitForFunction(() => matchMedia('(prefers-reduced-motion: reduce)').matches && document.querySelector('.research-atmosphere').dataset.motion === 'reduced', { polling: 50 });
  await settleScene(scene);
  const canLoseContext = await scene.$eval('.research-figures canvas', canvas => {
    const extension = canvas.getContext('webgl2').getExtension('WEBGL_lose_context');
    if (!extension) return false;
    window.__restoreSceneContext = () => extension.restoreContext();
    extension.loseContext(); return true;
  });
  assert.ok(canLoseContext, 'Browser QA needs WebGL context-loss support');
  await checkSceneFallback(scene, expectedParagraphs, 'WebGL context loss');
  report.scene.fallbacks.push('context-loss');
  const lostDraws = await sceneDraws(scene);
  await scene.evaluate(() => window.__restoreSceneContext());
  await scene.waitForSelector('.research-atmosphere[data-scene="ready"]', { timeout: 20000 });
  await scene.waitForFunction(before => window.__sceneDraws > before, { polling: 50 }, lostDraws);
  await checkSceneAffordance(scene, true);
  await checkHeroArtwork(scene, false);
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
        const blocked = failure === 'model-error' ? pathname.endsWith('.points.gz') : pathname.endsWith('/research-3d.min.js');
        if (blocked) request.respond({ status: 503, contentType: 'text/plain', body: 'Unavailable for fallback test' });
        else request.continue();
      });
    }
    await fallback.goto(origin, { waitUntil: 'load' });
    await fallback.$eval('.research-atmosphere', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await checkSceneFallback(fallback, expectedParagraphs, failure);
    report.scene.fallbacks.push(failure);
    await fallback.close();
  }
}

async function captureScenePixels(page, action) {
  const index = await page.evaluate(() => { window.__waveProbe.requested = true; return window.__waveProbe.frames.length; });
  if (action) await action();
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
  (report.canvasResolution ||= []).push({ state, ...resolution });
}

async function checkScrollArtwork(page, width) {
  await page.evaluate(() => { window.__heroCanvas = document.querySelector('.research-figures canvas'); });
  await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'no-preference' }]);
  const scroll = top => page.evaluate(top => scrollTo({ top, behavior: 'instant' }), top);
  // Compare painted radii in CSS pixels across the switch to a fixed canvas.
  async function radius() {
    const frame = await captureScenePixels(page);
    return page.evaluate(index => {
      const { pixels, width, height } = window.__waveProbe.frames[index];
      const box = window.__heroCanvas.getBoundingClientRect();
      let sum = 0, count = 0;
      for (let i = 0; i < width * height; i++) {
        if (pixels[4 * i + 3] < 8) continue;
        sum += ((i % width / width - .5) * box.width) ** 2 + ((Math.floor(i / width) / height - .5) * box.height) ** 2;
        count++;
      }
      return Math.sqrt(sum / count);
    }, frame);
  }
  const handoff = width > 800 ? 76 : 145;
  await scroll(handoff);
  await page.waitForSelector('.research-atmosphere[data-research-progress="1.000"] .research-figures:not([data-background])');
  if (width === 1440) {
    await page.focus('.research-figures');
    await page.keyboard.press('ArrowRight');
    await page.keyboard.press('ArrowUp');
    const box = await page.$eval('.research-figures', element => {
      const rect = element.getBoundingClientRect();
      return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
    });
    await page.mouse.move(box.x, box.y);
    await page.mouse.down();
    await settleScene(page);
    const held = await captureScenePixels(page);
    await settleScene(page);
    const later = await captureScenePixels(page);
    await page.mouse.up();
    assert.ok(await page.evaluate((held, later) => {
      const frames = window.__waveProbe.frames;
      return frames[held].pixels.every((value, i) => value === frames[later].pixels[i]);
    }, held, later), 'Holding the sphere still must freeze every dot without random flashes');
  }
  const angles = await sceneAngles(page);
  const globe = await radius();
  await scroll(handoff + 16);
  await page.waitForSelector('.research-figures[data-background]');
  const scale = await radius() / globe;
  assert.ok(Math.abs(scale - 1) < .2, `The sphere must keep its scale as the grid unfolds (×${scale})`);
  await scroll(880);
  await page.waitForSelector('.research-atmosphere[data-motion="rotating"]');
  await checkSceneAffordance(page, false);
  await settleScene(page);
  const size = await page.evaluate(() => {
    const { width, height } = window.__heroCanvas.getBoundingClientRect();
    return { width, height };
  });
  const centered = () => page.evaluate(size => {
    const c = window.__heroCanvas, rect = c.getBoundingClientRect(), style = getComputedStyle(c);
    const top = document.querySelector('.research-header').offsetHeight;
    return c.isConnected && c.checkVisibility({ opacityProperty: true, visibilityProperty: true }) && document.querySelectorAll('canvas').length === 1 &&
      Math.abs(rect.width - size.width) < 1 && Math.abs(rect.height - size.height) < 1 &&
      style.pointerEvents === 'none' && style.position === 'fixed' &&
      Math.abs(rect.left + rect.right - innerWidth) < 2 && Math.abs(rect.top + rect.bottom - innerHeight - top) < 2;
  }, size);
  await checkNoOverflow(page, width, 'Particle background');
  const first = await captureScenePixels(page);
  const cadence = await page.evaluate(async () => {
    const probe = window.__waveProbe;
    const { colorSurfaces, depthSurfaces, vertices } = probe;
    const start = performance.now(), calls = [];
    let last = probe.points;
    do {
      await new Promise(requestAnimationFrame);
      if (probe.points !== last) calls.push(probe.points - last);
      last = probe.points;
    } while (performance.now() - start < 600);
    return { calls, vertices: probe.vertices - vertices, ms: performance.now() - start, surfaces: probe.colorSurfaces + probe.depthSurfaces - colorSurfaces - depthSurfaces };
  });
  assert.ok(cadence.calls.length >= 2 && cadence.calls.length <= 1 + Math.ceil(cadence.ms * .030), `Idle rotation should render at most 30 times per second: ${JSON.stringify(cadence)}`);
  assert.ok(!cadence.surfaces && cadence.calls.every(calls => calls === 2), 'Each rotation frame should consist of two point batches');
  assert.equal(cadence.vertices, cadence.calls.length * (width >= 1101 ? 73 : 45) ** 2, 'Only draw points visible on the rotating grid');
  const idle = await captureScenePixels(page);
  // Hold the angle fixed for a scroll round trip. This separates the effect
  // of the pressure deformation from the continuous rotation measured above.
  await page.evaluate(() => {
    const raf = requestAnimationFrame, now = performance.now() + 80;
    window.__waveProbe.resume = () => { window.requestAnimationFrame = raf; };
    window.requestAnimationFrame = callback => raf(() => callback(now));
  });
  async function readingFrame(top) {
    await scroll(top);
    await settleScene(page);
    assert.ok(await centered(), 'The original canvas should stay centered and transparent to clicks');
    return captureScenePixels(page, () => page.evaluate(() => window.dispatchEvent(new Event('themechange'))));
  }
  const start = await readingFrame(880);
  const next = await readingFrame(1120);
  const back = await readingFrame(880);
  const motion = await page.evaluate((first, idle, start, next, back) => {
    const probe = window.__waveProbe;
    probe.resume();
    const pixels = index => probe.frames[index].pixels;
    const moved = (a, b) => {
      const from = pixels(a), to = pixels(b);
      let count = 0;
      for (let i = 3; i < from.length; i += 4) if (!from[i] && to[i] > 8) count++;
      return count;
    };
    const returned = pixels(back);
    return { rotated: moved(first, idle), deformed: moved(start, next),
      restored: pixels(start).every((value, index) => value === returned[index]) };
  }, first, idle, start, next, back);
  assert.ok(motion.rotated > 100 && motion.deformed > 100 && motion.restored,
    `The grid must rotate at rest and deform reversibly on scroll: ${JSON.stringify(motion)}`);
  (report.sceneView.rotation ||= []).push({ width, scale, cadence, motion });
  await scroll(await page.evaluate(() => document.documentElement.scrollHeight));
  await page.waitForSelector('.research-atmosphere[data-motion="still"]');
  await settleScene(page);
  const draws = await page.evaluate(() => window.__waveProbe.points);
  await settleScene(page);
  assert.equal(await page.evaluate(() => window.__waveProbe.points), draws, 'The completed KW signature should stop drawing');
  const frame = await captureScenePixels(page, () => page.evaluate(() => window.dispatchEvent(new Event('themechange'))));
  const mark = await page.evaluate(index => {
    const { width, height, pixels } = window.__waveProbe.frames[index];
    let left = 0, right = 0, outside = 0;
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      if (pixels[4 * (y * width + x) + 3] < 12) continue;
      if (Math.abs(y - height / 2) > Math.min(width, height) * .29) outside++;
      else if (x < width / 2) left++;
      else right++;
    }
    const rect = window.__heroCanvas.getBoundingClientRect();
    const slot = document.querySelector('.signature-slot').getBoundingClientRect();
    return { left, right, outside, center: rect.top + rect.height / 2,
      centered: Math.abs(rect.left + rect.right - innerWidth) < 2 && Math.abs(rect.top + rect.bottom - slot.top - slot.bottom) < 2 };
  }, frame);
  assert.ok(mark.centered && mark.left > 500 && mark.right > 500 && !mark.outside && mark.center > 0 && mark.center < page.viewport().height,
    'Both halves of the wide KW mark should replace the round globe at Contact');
  await page.screenshot({ path: path.join(output, `scene-contact-${width}.png`) });
  await scroll(0);
  await page.waitForSelector('.research-atmosphere[data-research-progress="0.000"] .research-figures:not([data-background])');
  await checkSceneAffordance(page, width === 1440);
  assert.deepEqual(await sceneAngles(page), angles, 'A full scroll round trip must preserve manual rotation and tilt');
  await checkWebGLResolution(page, 'returned');
}

async function checkSceneDirectInteraction(browser, origin, expectedParagraphs) {
  report.sceneView = { repulsion: [] };
  const context = await browser.createBrowserContext();
  for (const { width, dpr } of [{ width: 1440, dpr: 1 }, { width: 390, dpr: 2.5 }, { width: 320, dpr: 3 }]) {
    const page = await context.newPage();
    page.on('pageerror', error => report.errors.push(error.message));
    await page.setViewport({ width, height: width === 1440 ? 1000 : 844, deviceScaleFactor: dpr, hasTouch: width < 1440 });
    await installScenePixelProbe(page);
    await setAppearance(page, width === 390 ? 'light' : 'dark');
    await page.goto(origin, { waitUntil: 'load' });
    await page.waitForSelector('.research-atmosphere[data-scene="ready"]', { timeout: 30000 });
    await page.waitForSelector('.research-figures canvas[data-ready="true"]');
    await checkWebGLResolution(page, 'inline');
    await checkSceneAffordance(page, width === 1440);
    const progress = () => page.$eval('.research-atmosphere', element => Number(element.dataset.researchProgress));
    const initial = await sceneView(page);
    assert.equal(await progress(), 0, 'The initial hero must start at zero progress');
    assert.equal(initial.zoom, 1, 'The hero starts with separated figures');
    assert.deepEqual(await page.$$eval('.research-topic h3', elements => elements.map(el => el.textContent)), ['Research Goal', 'Current Research']);
    if (width === 1440) {
      await page.focus('.research-figures');
      await page.keyboard.press('+');
      assert.ok(await progress() > .1 && await progress() < .4, 'Keyboard + must advance the page through the same transition');
      await page.keyboard.press('ArrowRight'); await page.keyboard.press('Home');
      assert.equal(await progress(), 0, 'Home must reset scrolling to the top of the hero');
      assert.deepEqual(await sceneView(page), initial, 'Home must reset the view');
      await page.mouse.move(2, 2);
      const baseline = await captureScenePixels(page, () => page.evaluate(() => window.dispatchEvent(new CustomEvent('themechange'))));
      const repelled = [];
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
        repelled.push(hovered);
        const restored = await captureScenePixels(page, () => page.mouse.move(2, 2));
        assert.ok(await page.evaluate(({ baseline, restored }) => {
          const a = window.__waveProbe.frames[baseline].pixels, b = window.__waveProbe.frames[restored].pixels;
          return a.every((value, index) => value === b[index]);
        }, { baseline, restored }), 'Leaving the artwork should restore the exact frozen point-cloud pose');
        report.sceneView.repulsion.push({ side, changedPixels: changed, restored: true });
      }
      await saveSceneFrames(page, repelled, 'scene-repel');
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
      assert.ok(await page.evaluate(() => scrollY) > before, 'Wheel over the artwork must scroll the page');
      await page.mouse.wheel({ deltaY: 155 });
      await page.waitForSelector('.research-atmosphere[data-research-progress="1.000"]');
      await page.waitForFunction(() => Number(document.querySelector('.research-figures').dataset.zoom) === 2.8);
      await page.mouse.move(2, 2);
      // Check the real point colors and the outer boundary of the merged sphere.
      const globe = await captureScenePixels(page, () => page.evaluate(() => window.dispatchEvent(new CustomEvent('themechange'))));
      const globeStats = await page.evaluate(globe => {
        const { width, height, pixels } = window.__waveProbe.frames[globe];
        const quadrants = Array.from({ length: 4 }, () => ({ blue: 0, white: 0 }));
        let rim = 0, outside = 0;
        for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
          const index = (y * width + x) * 4, alpha = pixels[index + 3];
          if (alpha < 8) continue;
          const radius = Math.hypot(x + .5 - width / 2, y + .5 - height / 2) / Math.min(width, height);
          if (radius < .35) {
            const sector = quadrants[Number(x >= width / 2) + 2 * Number(y >= height / 2)];
            if (pixels[index + 2] - pixels[index] > alpha * .18) sector.blue++;
            else sector.white++;
          } else if (radius > .42) outside++;
          else rim++;
        }
        return { quadrants, rim, outside };
      }, globe);
      assert.ok(globeStats.quadrants.every(sector => sector.blue > 15 && sector.white > 15), 'The merged sphere must interleave white and blue particles in every quadrant');
      assert.ok(globeStats.rim > 100 && !globeStats.outside, 'The sphere should have a crisp rim without a halo');
      await page.$('.research-figures').then(element => element.screenshot({ path: path.join(output, 'scene-globe.png') }));
      await page.mouse.wheel({ deltaY: -230 });
      await page.waitForSelector('.research-atmosphere[data-research-progress="0.000"]');
      await page.waitForFunction(() => Number(document.querySelector('.research-figures').dataset.zoom) === 1);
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
      const before = await page.evaluate(() => scrollY);
      const startProgress = await progress();
      await touchScene(page, 0, -130, '.research-figures');
      await page.waitForFunction(before => scrollY > before + 20, { polling: 50 }, before);
      await page.waitForFunction(start => Number(document.querySelector('.research-atmosphere').dataset.researchProgress) > start + .15, { polling: 50 }, startProgress);
      assert.deepEqual(await sceneAngles(page), { yaw: initial.yaw, pitch: initial.pitch }, 'Native mobile scrolling must advance the merge without rotating the artwork');
    }
    await checkResearchProse(page, expectedParagraphs);
    await checkNoOverflow(page, width, 'Direct scene interaction');
    await page.$eval('.research-atmosphere', element => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await page.$('.research-atmosphere').then(element => element.screenshot({ path: path.join(output, `scene-direct-${width}-dpr${dpr}.png`) }));
    await checkScrollArtwork(page, width);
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
    const destinations = {
      vista: 'https://vista-paper.github.io/',
      fafm: 'https://arxiv.org/abs/2606.20135',
      'eai-survey': 'https://arxiv.org/abs/2505.01458',
      'fyp-navigator': 'https://github.com/Kenn3o3/FYP-Navigator'
    };
    const papers = ['vista', 'fafm', 'eai-survey'];
    const other = ['fyp-navigator'];
    const cardsByPage = { '/': [...papers, ...other], '/publications/': papers, '/projects/': other };
    for (const route of [...Object.keys(cardsByPage), '/cv/', '/sitemap/']) {
      const response = await page.goto(origin + route, { waitUntil: 'networkidle0' });
      assert.equal(response.status(), 200, route + ' must load');
      const metadata = await page.evaluate(() => ({
        title: document.title,
        description: document.querySelector('meta[name="description"]')?.content,
        canonical: document.querySelector('link[rel="canonical"]')?.href,
        h1: document.querySelectorAll('h1').length,
        json: [...document.querySelectorAll('script[type="application/ld+json"]')].map(el => JSON.parse(el.textContent)),
        icon: document.querySelector('link[rel="icon"][type="image/png"]')?.href,
        localDetails: [...document.links].filter(a => a.origin === location.origin && a.pathname.startsWith('/projects/') && a.pathname !== '/projects/').map(a => a.href),
        cards: [...document.querySelectorAll('.project-card')].map(card => {
          const primary = card.querySelector('.project-links a');
          return {
            id: card.id, text: card.querySelector('.project-title').textContent.trim(),
            thumbnail: card.querySelector('.project-thumb img').alt,
            resourcesOnly: !card.querySelector('a:not(.project-links a)'),
            href: primary.href, target: primary.target
          };
        })
      }));
      report.pages.push({ route, ...metadata });
      assert.ok(metadata.title && metadata.description, route + ' needs title and description');
      assert.equal(metadata.canonical, 'https://kenn3o3.github.io' + route, route + ' canonical');
      assert.equal(metadata.h1, 1, route + ' should have one H1');
      assert.ok(metadata.json.length, route + ' needs structured data');
      assert.equal(metadata.icon, origin + '/images/favicon-96x96.png');
      assert.deepEqual(metadata.localDetails, [], 'No link should point to retired detail pages');
      if (cardsByPage[route]) {
        assert.deepEqual(metadata.cards.map(card => card.id), cardsByPage[route], route + ' should list the right works');
        for (const card of metadata.cards) {
          assert.equal(card.href, destinations[card.id]);
          assert.ok(card.text && card.thumbnail, card.id + ' should have a title and an image with alt text');
          assert.ok(card.resourcesOnly, card.id + ' should link only from the resource row');
          assert.equal(card.target, '_blank');
        }
      }
      if (route === '/' || route === '/cv/') {
        const scope = route === '/' ? '.profile-links' : 'main';
        for (const file of ['resume', 'cv']) {
          assert.ok(await page.$(scope + ' a[href="/files/kenny-wong-' + file + '.pdf"]'), 'Both public PDFs should be linked');
        }
      }
      if (route === '/') {
        assert.equal(await page.$eval('#work-title', el => el.textContent.trim()), 'Selected Works');
        assert.equal(await page.$eval('nav a[href="/projects/"]', el => el.textContent.trim()), 'Other Projects');
      }
      if (route === '/projects/') {
        assert.equal(await page.$eval('h1', el => el.textContent.trim()), 'Other Projects');
        assert.ok(await page.$('.project-links a[href="https://doi.org/10.13140/RG.2.2.34375.61601"]'), 'FYP DOI should remain available');
      }
      if (route === '/publications/') {
        const years = await page.$$eval('.publication-year > h2', years => years.map(year => year.textContent.trim()));
        assert.deepEqual(years, ['2026']);
        const articles = metadata.json.flatMap(data => data['@graph'] || []).filter(item => item['@type'] === 'ScholarlyArticle');
        assert.equal(articles.length, papers.length);
        assert.equal(articles.find(item => item.url === destinations.fafm).author.length, 15, 'Retain the full list of FAFM authors');
      }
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

      await checkHeroLayout(page, width);
      researchParagraphs = await checkResearchProse(page, researchParagraphs);
      await checkNoOverflow(page, width, 'Visible research prose');
      assert.equal(await page.$('.learning-demo'), null, 'Standalone demonstration should be removed');
      assert.equal(await page.$('.demo-replay'), null, 'Decorative research background should not have Replay controls');
      await page.$eval('.research-atmosphere', el => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
      await page.waitForSelector('.research-figures canvas[data-ready="true"]');
      assert.equal(await page.$eval('.research-figures canvas', el => el.getAttribute('aria-hidden')), 'true', 'Research canvas must be decorative');
      await checkWebGLResolution(page, 'homepage');
      await page.waitForFunction(() => document.querySelector('.research-atmosphere').dataset.motion === 'reduced');
      const pointer = await page.$eval('.research-atmosphere', el => {
        const rect = el.getBoundingClientRect();
        return { x: Math.max(1, Math.min(innerWidth - 1, rect.right - 30)), y: Math.max(1, Math.min(innerHeight - 1, rect.top + rect.height / 2)) };
      });
      await page.mouse.move(pointer.x, pointer.y);
      await checkResearchProse(page, researchParagraphs);
      if (width === 390) {
        await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
        await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'no-preference' }]);
        await page.waitForFunction(() => document.querySelector('.research-atmosphere').dataset.motion === 'running');
        await checkResearchProse(page, researchParagraphs);
        await page.$eval('.research-footer', el => el.scrollIntoView({ block: 'end', behavior: 'instant' }));
        await page.waitForSelector('.research-atmosphere[data-motion="still"]');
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
      assert.ok(await page.$eval('.site-name .kw-mark', mark => mark.checkVisibility()), 'The header should display the KW mark');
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
    await page.waitForSelector('.research-figures canvas[data-ready="true"]');
    await checkWebGLResolution(page, 'desktop 2x');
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
      await page.waitForSelector('.research-figures canvas[data-ready="true"]');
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
    await checkHeroArtwork(noScript, true);
    assert.equal(await noScript.$eval('.theme-picker', el => getComputedStyle(el).display), 'none', 'JavaScript-disabled reading should not display inactive theme controls');
    await checkSceneAffordance(noScript, false);
    await checkNoOverflow(noScript, 390, 'JavaScript-disabled research content');
    report.noJavaScript = { researchProseVisible: true, staticArtwork: true };
    await setAppearance(noScript, 'light');
    const lightBackground = await noScript.evaluate(() => getComputedStyle(document.body).backgroundColor);
    await setAppearance(noScript, 'dark');
    const darkBackground = await noScript.evaluate(() => getComputedStyle(document.body).backgroundColor);
    assert.notEqual(darkBackground, lightBackground, 'Without JavaScript, the page should still follow the OS color scheme');
    await checkResearchProse(noScript, researchParagraphs);
    report.noJavaScript.systemTheme = { lightBackground, darkBackground };
    await noScript.close();
    for (const resource of ['/images/kw.svg', '/favicon.ico', '/images/favicon-96x96.png', '/files/kenny-wong-resume.pdf', ...Object.keys(destinations).map(id => '/files/' + id + '/' + id + '.bib'), '/files/vista/vista-corl-2026-poster.pdf', '/files/kenny-wong-cv.pdf', ...bannerSources.map(source => new URL(source).pathname), '/robots.txt', '/sitemap.xml']) {
      const response = await fetch(origin + resource);
      assert.equal(response.status, 200, resource + ' must be available');
      await response.arrayBuffer();
    }
    for (const hidden of ['/files/resume.pdf', '/projects/mavla', '/files/mavla/mavla.bib', '/images/projects/mavla-method.webp', '/ulife/']) {
      const response = await fetch(origin + hidden);
      assert.equal(response.status, 404, hidden + ' must not be published');
    }
    const sitemap = await fetch(origin + '/sitemap.xml').then(response => response.text());
    for (const [id, url] of Object.entries(destinations)) {
      const route = '/projects/' + id;
      assert.ok(!sitemap.includes(route), route + ' redirect should not be indexed');
      const response = await fetch(origin + route);
      assert.equal(response.status, 200);
      const redirect = await response.text();
      assert.ok(redirect.includes('content="noindex"') && redirect.includes('content="0; url=' + url + '"'), route + ' should redirect old bookmarks');
    }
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
      state: document.querySelector('.research-atmosphere')?.dataset.scene,
      ready: document.querySelector('.research-figures canvas')?.dataset.ready,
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
