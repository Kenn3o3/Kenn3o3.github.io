/* Validate the actual Jekyll output. Run after `bundle exec jekyll build`. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const http = require('node:http');
const puppeteer = require('puppeteer');

const root = path.resolve('_site');
const output = '/tmp/kenny-site-browser-results';
const report = { pages: [], layouts: [], interactions: [], errors: [] };
const types = { '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp', '.svg': 'image/svg+xml', '.pdf': 'application/pdf', '.mp4': 'video/mp4', '.woff2': 'font/woff2' };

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

async function checkResearchProse(page, expected) {
  const paragraphs = await page.$$eval('.research-prose > p', elements => elements.map(el => ({
    text: el.textContent.trim(),
    visible: el.getBoundingClientRect().height > 0 && getComputedStyle(el).visibility !== 'hidden'
  })));
  assert.equal(paragraphs.length, 2, 'Both original research paragraphs should be present');
  assert.ok(paragraphs.every(paragraph => paragraph.visible && paragraph.text), 'Both research paragraphs must stay visible');
  const text = paragraphs.map(paragraph => paragraph.text);
  if (expected) assert.deepEqual(text, expected, 'Interaction must not replace or hide research prose');
  assert.equal(await page.$('#research-interests [role="tablist"]'), null, 'Research text should not use tabs');
  assert.equal(await page.$('#research-interests .topic-panel'), null, 'Research text should not use hidden panels');
  return text;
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
      const layout = await page.evaluate(() => ({
        viewport: innerWidth,
        scrollWidth: document.documentElement.scrollWidth,
        brokenImages: [...document.images].filter(img => !img.complete || img.naturalWidth === 0).map(img => img.src),
        overflow: [...document.querySelectorAll('body *')].filter(el => el.getBoundingClientRect().right > innerWidth + 2).map(el => ({ tag: el.tagName, class: el.className })).slice(0, 20)
      }));
      report.layouts.push({ width, ...layout });
      assert.ok(layout.scrollWidth <= width + 2, `Horizontal overflow at ${width}px: ${JSON.stringify(layout.overflow)}`);
      assert.deepEqual(layout.brokenImages, [], `Broken images at ${width}px`);

      assert.equal(await page.$('.banner-toggle'), null, 'Ambient footage should not have a Play/Pause button');
      const panels = await page.$$eval('.experiment-banner .banner-panel', elements => elements.map(el => {
        const rect = el.getBoundingClientRect();
        return { left: rect.left, right: rect.right, width: rect.width };
      }));
      assert.equal(panels.length, 3, 'Banner should show three matching experiment channels');
      assert.ok(Math.max(...panels.map(panel => panel.width)) - Math.min(...panels.map(panel => panel.width)) <= 1, 'Banner columns must have equal widths');
      assert.ok(panels[0].right <= panels[1].left + 1 && panels[1].right <= panels[2].left + 1, 'Banner channels must remain side by side');
      bannerSources = await page.$$eval('.experiment-banner video', elements => elements.map(el => el.currentSrc || el.src || el.querySelector('source')?.src));
      assert.equal(bannerSources.length, 3, 'Each experiment channel needs its own video');
      assert.ok(bannerSources.every(source => source.startsWith(origin + '/')), 'Banner media should use local site resources');
      await page.$eval('.research-footer', el => el.scrollIntoView({ block: 'end', behavior: 'instant' }));
      await page.waitForFunction(() => document.querySelector('.experiment-banner').getBoundingClientRect().bottom <= 0);
      await page.$eval('.experiment-banner', el => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
      await page.waitForFunction(() => {
        const rect = document.querySelector('.experiment-banner').getBoundingClientRect();
        return rect.top >= 0 && rect.bottom <= innerHeight;
      });
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      assert.ok(await page.$$eval('.experiment-banner video', elements => elements.length === 3 && elements.every(el => el.paused)), 'Reduced motion must prevent every channel from autoplaying');
      assert.ok(await page.$$eval('.experiment-banner video', elements => elements.every(el => el.muted)), 'Every ambient channel must stay muted');
      await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'no-preference' }]);
      await page.waitForFunction(() => {
        const videos = [...document.querySelectorAll('.experiment-banner video')];
        return videos.length === 3 && videos.every(video => !video.paused && video.currentTime > 0.05);
      }, { timeout: 10000 });
      await page.$eval('.research-footer', el => el.scrollIntoView({ block: 'end', behavior: 'instant' }));
      await page.waitForFunction(() => [...document.querySelectorAll('.experiment-banner video')].every(video => video.paused));
      await page.$eval('.experiment-banner', el => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
      await page.waitForFunction(() => [...document.querySelectorAll('.experiment-banner video')].every(video => !video.paused));
      await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'reduce' }]);
      await page.waitForFunction(() => [...document.querySelectorAll('.experiment-banner video')].every(video => video.paused));

      assert.ok(await page.evaluate(() => Boolean(document.querySelector('#research-interests').compareDocumentPosition(document.querySelector('#selected-work')) & Node.DOCUMENT_POSITION_FOLLOWING)), 'Research interests should precede publications');
      researchParagraphs = await checkResearchProse(page, researchParagraphs);
      await checkNoOverflow(page, width, 'Visible research prose');
      await page.$eval('.learning-demo', el => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
      await page.waitForFunction(() => document.querySelector('.learning-demo').dataset.phase === 'complete');
      assert.ok(await page.$eval('.demo-scene', el => el.getBoundingClientRect().width > 0 && el.getBoundingClientRect().height > 0), 'Human-to-robot demonstration should be visible');
      if (width === 390) {
        await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'no-preference' }]);
        await page.click('.demo-replay');
        await page.waitForFunction(() => document.querySelector('.learning-demo').dataset.phase === 'playing', { timeout: 2000 });
        await checkResearchProse(page, researchParagraphs);
        await page.waitForFunction(() => document.querySelector('.learning-demo').dataset.phase === 'complete', { timeout: 9000 });
        await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'reduce' }]);
      }
      await checkResearchProse(page, researchParagraphs);
      await checkNoOverflow(page, width, 'Human-to-robot demonstration');
      await page.$('.learning-demo').then(demo => demo.screenshot({ path: path.join(output, `learning-demo-${width}.png`) }));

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
      report.interactions.push({ width, autoplay: true, offscreenPause: true, reducedMotionPause: true, bannerColumns: panels, researchProseVisible: true, staticDemoVisible: true, demoReplayChecked: width === 390, wechatQR: true, discordUsername: username, copyStatus, escapeClosesContacts: true });
      // Full-page capture can temporarily resize Chrome's viewport and disturb
      // IntersectionObserver; capture only after playback interactions finish.
      await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
      await page.screenshot({ path: path.join(output, `home-${width}-viewport.png`) });
      await page.screenshot({ path: path.join(output, `home-${width}-full.png`), fullPage: true });

    }
    const noScript = await browser.newPage();
    await noScript.setJavaScriptEnabled(false);
    await noScript.setViewport({ width: 390, height: 844 });
    await noScript.goto(origin, { waitUntil: 'networkidle0' });
    await checkResearchProse(noScript, researchParagraphs);
    assert.ok(await noScript.$eval('.demo-scene', el => el.getBoundingClientRect().width > 0 && el.getBoundingClientRect().height > 0), 'Demonstration must remain visible without JavaScript');
    await checkNoOverflow(noScript, 390, 'JavaScript-disabled research content');
    report.noJavaScript = { researchProseVisible: true, demonstrationVisible: true };
    await noScript.close();
    for (const resource of ['/files/vista/vista-corl-2026-poster.pdf', '/files/kenny-wong-cv.pdf', ...bannerSources.map(source => new URL(source).pathname), '/robots.txt', '/sitemap.xml']) {
      const response = await fetch(origin + resource);
      assert.equal(response.status, 200, resource + ' must be available');
      await response.arrayBuffer();
    }
    for (const hidden of ['/projects/mavla', '/files/mavla/mavla.bib', '/images/projects/mavla-method.webp', '/ulife/']) {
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
    throw error;
  } finally {
    await fs.writeFile(path.join(output, 'report.json'), JSON.stringify(report, null, 2));
    if (browser) await browser.close();
    await new Promise(resolve => server.close(resolve));
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
