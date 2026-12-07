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

async function main() {
  await fs.mkdir(output, { recursive: true });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;
  let browser;
  try {
    browser = await puppeteer.launch({ headless: true, args: ['--no-sandbox', '--disable-dev-shm-usage', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
    const page = await browser.newPage();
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

    for (const width of [1440, 390, 320]) {
      await page.setViewport({ width, height: width === 1440 ? 1000 : 844, deviceScaleFactor: 1 });
      await page.goto(origin, { waitUntil: 'networkidle0' });
      assert.ok(await page.$eval('link[rel="stylesheet"]', el => new URL(el.href).origin === location.origin), 'Preview must use the built stylesheet');
      await loadImages(page);
      await page.screenshot({ path: path.join(output, `home-${width}-viewport.png`) });
      await page.screenshot({ path: path.join(output, `home-${width}-full.png`), fullPage: true });
      const layout = await page.evaluate(() => ({
        viewport: innerWidth,
        scrollWidth: document.documentElement.scrollWidth,
        brokenImages: [...document.images].filter(img => !img.complete || img.naturalWidth === 0).map(img => img.src),
        overflow: [...document.querySelectorAll('body *')].filter(el => el.getBoundingClientRect().right > innerWidth + 2).map(el => ({ tag: el.tagName, class: el.className })).slice(0, 20)
      }));
      report.layouts.push({ width, ...layout });
      assert.ok(layout.scrollWidth <= width + 2, `Horizontal overflow at ${width}px: ${JSON.stringify(layout.overflow)}`);
      assert.deepEqual(layout.brokenImages, [], `Broken images at ${width}px`);

      const banner = await page.$('.experiment-banner');
      await banner.scrollIntoView();
      assert.equal(await page.$eval('.banner-toggle', el => el.getAttribute('aria-pressed')), 'false');
      await page.click('.banner-toggle');
      await page.waitForFunction(() => {
        const video = document.querySelector('.experiment-banner video');
        return !video.paused && video.currentTime > 0;
      });
      await page.click('.banner-toggle');
      assert.equal(await page.$eval('.experiment-banner video', el => el.paused), true);
      assert.equal(await page.$('.research-brand'), null, 'No initials logo');
      assert.equal(await page.$('#tactile-study'), null, 'Removed standalone interactive sketch');
      report.interactions.push({ width, bannerPlay: true, bannerPause: true });

    }
    for (const resource of ['/files/vista/vista-corl-2026-poster.pdf', '/files/kenny-wong-cv.pdf', '/files/research/banner.mp4', '/robots.txt', '/sitemap.xml']) {
      const response = await fetch(origin + resource);
      assert.equal(response.status, 200, resource + ' must be available');
      await response.arrayBuffer();
    }
    for (const hidden of ['/projects/mavla', '/files/mavla/mavla.bib', '/images/projects/mavla-method.webp']) {
      const response = await fetch(origin + hidden);
      assert.equal(response.status, 404, hidden + ' must not be published');
    }
    const sitemap = await fetch(origin + '/sitemap.xml').then(response => response.text());
    assert.ok(!sitemap.includes('mavla'), 'Unpublished work must not appear in the sitemap');
    assert.deepEqual(report.errors, [], 'Unexpected browser JavaScript errors');
    report.passed = true;
  } catch (error) {
    report.passed = false;
    report.failure = error.stack;
    throw error;
  } finally {
    await fs.writeFile(path.join(output, 'report.json'), JSON.stringify(report, null, 2));
    if (browser) await browser.close();
    await new Promise(resolve => server.close(resolve));
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
