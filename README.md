# Kenny Wong — research website

[Kenny Wong (Wong Lik Hang Kenny)](https://kenn3o3.github.io/) is an MPhil student researching robot learning at The Chinese University of Hong Kong. This repository builds his academic homepage with Jekyll on GitHub Pages. The research design builds on Academic Pages / Minimal Mistakes; see `LICENSE`.

## Edit content

- Homepage: `_pages/about.md`; current research prose: `_includes/research-interests.html`; star field and fallback: `assets/js/research-atmosphere.js`; interactive mesh renderer: `assets/js/research-3d.js`.
- Publications and projects: `_projects/*.md`; cards link directly to a project website or paper. `highlight_order` controls ordering. `publication: true` includes a card in the research list.
- Publication links: `project_url`, `paper_url`, `arxiv_url`, `code_url`, `poster_url`, and `bibtex_url`. The listing uses `authors`. Add sibling `-240.webp` and `-480.webp` files for responsive thumbnails. Without both sizes, the listing uses the original image.
- Shared layout and design: `_layouts/research.html`, `_sass/_research.scss`; appearance preferences: `_includes/theme.js`.
- CV: replace `files/kenny-wong-cv.pdf` and keep `_pages/cv.md` / homepage education in sync.
- VISTA conference poster: `files/vista/vista-corl-2026-poster.pdf`; its web preview is `images/vista/poster-preview.webp`.
- Identity, profiles, and search metadata: `_config.yml`, `_includes/seo.html`, `_includes/structured-data.html`.

Private application materials such as statements of purpose are not site assets. The source copy of `files/resume.pdf` is not part of this redesign.

## Preview and check

```sh
bundle install
bundle exec jekyll serve
```

GitHub Pages builds the published site after a push to `main`. The Site checks workflow also builds Jekyll and checks the rendered pages at desktop and phone widths, preserving screenshots as a workflow artifact.

`robots.txt` advertises the generated `sitemap.xml`. Template/demo pages are marked `noindex` and excluded from the sitemap. Search engines decide when to crawl and rank pages; metadata does not guarantee inclusion or a ranking.

The homepage uses compact academic publication rows, an automatically playing muted experiment strip, and a sidebar for news and academic background. Research prose stays fully visible, with a crisp monochrome human-and-robot star field behind the text, and the contact area provides the poster’s WeChat QR code and the configured Discord username. The public poster omits the WhatsApp QR code. Banner media lives in `files/research/` and `images/research/`. Four task clips pair RGB and tactile frames from the same recording, keeping successful completion in view: jar unscrewing, USB insertion, pencil insertion, and erasing. The unlabeled clips form one seamless banner, with four columns on desktop and a two-by-two mosaic on mobile. RGB and tactile synchronization is encoded inside each paired clip; task loops run independently. Each clip holds the completed endpoint for about 1.25 seconds; the jar clip runs at 2× speed, and the others at original speed. This footage is not a labeled VISTA evaluation.

Appearance follows the system by default. The header's Light, Dark, and System controls remember the chosen preference across pages and browser tabs.

The research illustration progressively loads local human and Unitree G1 models as evenly spaced, pure surface points. Both wave continuously with gentle upper-body sway, three hand waves per six-second loop and no rest interval: the human uses its 65-bone skin, while G1 uses its mechanical joint hierarchy. Hover to part the points; they return when the cursor leaves. Research Goal and Current Research stay visible together. Page scrolling moves the left highlight and draws the figures into a sphere with a soft scatter at its edge. Scrolling up reverses the change. On desktop, drag the artwork or use the arrow keys to rotate. Plus and minus move between reading positions, and Home returns to the goal and the initial view. There is no visible toolbar or separate viewer; mobile artwork remains a non-intercepting background. Text selection and vertical scrolling remain native. Reduced motion freezes the greeting; loading or unavailable WebGL keeps only the star field; the current 3D figures fade in once ready, with no substitute characters. The animated models total 910 kB and need no textures or decoders. The larger illustration softly dissolves into dispersed, fading points near its edges instead of clipping at a rectangle. The WebGL buffer follows display density up to 4×, including browser zoom. G1’s sampling skips buried CAD faces; both figures use the same point density per surface area. Sources and licenses are recorded in `files/research/MODEL-SOURCES.md`. The renderer and both models load in parallel near the viewport. Input updates share a single animation frame, with ambient drawing limited to 30 Hz.

## Rebuild research assets

Run `npm install` and `npm run build:research` with Node 18 or later after changing the models, sampling code, or 3D renderer. Commit the regenerated `assets/js/research-3d.min.js` and its license notice. GitHub Pages serves the committed bundle.

The build selects surface points once and stores each point’s triangle and random seed in the bundle. The browser reconstructs normals and skin weights in short batches and uses the original GLBs for animation and depth. Keep the models and generated bundle in sync.

In `_config.yml`, bump the corresponding `research_versions` value when changing styles or scripts. For GLB changes bump both `models` and `scripts`. Content edits need no version changes.

Institution marks identify education and experience; their sources are recorded in `images/institutions/SOURCES.md`. Research-interest text uses the owner's CV and SOP wording. The unpublished MAVLA entry and its assets are excluded from the site build; its entry is also omitted from the public CV copy while the supplied original is preserved.
