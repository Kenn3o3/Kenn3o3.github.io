# Kenny Wong — research website

[Kenny Wong (Wong Lik Hang Kenny)](https://kenn3o3.github.io/) is an MPhil student researching robot learning at The Chinese University of Hong Kong. This repository builds his academic homepage with Jekyll on GitHub Pages. The research design builds on Academic Pages / Minimal Mistakes; see `LICENSE`.

## Edit content

- Edit the homepage in `_pages/about.md` and the research description in `_includes/research-interests.html`. The point clouds use `assets/js/research-atmosphere.js` for scroll and visibility and `assets/js/research-3d.js` for rendering.
- Edit entries in `_projects/*.md`. Selected Works shows all entries with `featured: true` in descending `highlight_order`. Set `publication: true` for Publications (grouped by year) or `publication: false` for Other Projects.
- Titles and thumbnails are static. The resource row starts with `link_label` pointing to `redirect_to`. Keep the existing `permalink` and `sitemap: false` so old bookmarks redirect without listing a separate detail page. Add extra links to the `resources` map using labels as keys and URLs as values. The `BibTeX` link downloads a local `.bib` file.
- Rows use `authors_short` and `venue_short` when supplied. Set `cover` and `cover_alt` to feature a photo on the homepage and Other Projects page. For a thumbnail or cover, add sibling `-240.webp` and `-480.webp` files. Gallery images and covers can also use `-960.webp`. Without the two small sizes, the listing uses the original image.
- Shared layout and design live in `_layouts/research.html` and `_sass/_research*.scss`. Appearance preferences live in `_includes/theme.js`.
- Update the one-page resume in `files/kenny-wong-resume.pdf` and the academic CV in `files/kenny-wong-cv.pdf`. Keep `_pages/cv.md` and the homepage education section in sync.
- VISTA conference poster: `files/vista/vista-corl-2026-poster.pdf`; its web preview is `images/vista/poster-preview.webp`.
- Identity, profiles, and search metadata: `_config.yml`, `_includes/seo.html`, `_includes/structured-data.html`.

Keep private application materials and the source copy of `files/resume.pdf` out of version control. Check embedded links before replacing the public PDFs.

## Preview and check

```sh
bundle install
bundle exec jekyll serve
```

GitHub Pages builds the published site after a push to `main`. The Site checks workflow also builds Jekyll and checks the rendered pages at desktop and phone widths, preserving screenshots as a workflow artifact.

`robots.txt` advertises the generated `sitemap.xml`. Template/demo pages are marked `noindex` and excluded from the sitemap. Search engines decide when to crawl and rank pages; metadata does not guarantee inclusion or a ranking.

The homepage pairs a short introduction with the interactive human and Unitree G1 point clouds. The contact section provides the poster’s WeChat QR code and the configured Discord username. The public poster omits the WhatsApp QR code.

Banner media lives in `files/research/` and `images/research/`. Four task clips pair RGB and tactile frames from the same recording, keeping successful completion in view: jar unscrewing, USB insertion, pencil insertion, and erasing. The unlabeled clips form one seamless banner, with four columns on desktop and a two-by-two mosaic on mobile. RGB and tactile synchronization is encoded inside each paired clip; task loops run independently. Each clip holds the completed endpoint for about 1.25 seconds; the jar clip runs at 2× speed, and the others at original speed. This footage is not a labeled VISTA evaluation.

Appearance follows the system by default. The half-circle button switches between light and dark. Its menu also restores System. The preference persists across pages and browser tabs. Browsers with View Transitions support animate navigation and palette changes when motion is enabled.

The human waves using its 65-bone skin and G1 uses its mechanical joint hierarchy. Scroll to merge the figures into a centered sphere. The same grid of round dots unfolds into a tactile surface above Vision × Touch. Scrolling through Selected Works moves a simulated indentation across the surface. The points settle into the KW initials above Contact. Scrolling back reverses the sequence. At the top of the page on desktop, hover to part the points, drag or use the arrow keys to rotate, and use plus, minus or Home to adjust or reset the transition. Reduced motion freezes the greeting, skips the moving background and pauses the footage. The KW mark in `images/kw.svg` appears while loading or when WebGL is unavailable.

The renderer and two compressed point buffers load in parallel near the viewport. The four videos keep their posters until the scene loads or two seconds have elapsed. Only visible videos play, and reduced motion leaves them unloaded on first visit.

One WebGL2 canvas handles the full sequence. The greeting draws at up to 4× display density, using one depth pass and one point batch per figure. The merged surface uses just two point batches, covering a 73×73 grid on wide screens and 45×45 on compact screens. The background draws at its displayed size with pixel density capped at 2× and ignores pointer input. At rest, the greeting and rotation run at up to 30 Hz. The sphere takes about 33 seconds per turn, slowing to 80 seconds on the reading surface. Holding the sphere pauses rotation. Hidden tabs and the completed signature stop drawing. Model sources and licenses are recorded in `files/research/MODEL-SOURCES.md`.

## Rebuild research assets

Run `npm install` and `npm run build:research` with Node 18 or later after editing any `research-*.js` source, the models, the sampler, or the letter path in `images/kw.svg`. Commit both `assets/js/research-*.min.js` bundles and both `files/research/*.points.gz` files. GitHub Pages serves these files directly. CI rebuilds and compares them.

The build uses Three.js to sample the GLBs, combine the depth meshes, and bake the six-second joint loops at 30 Hz. The KWP1 buffers store transforms, positions, joint indices, weights, sorted sample IDs, triangle indices, and normals. The browser decompresses them using `DecompressionStream`, interpolates poses, and sends the geometry to WebGL. The static KW mark remains visible if the browser cannot load the scene.

In `_config.yml`, bump the corresponding `research_versions` value when changing styles or scripts. When changing the point buffers or their format, bump both `models` and `scripts`. Content edits need no version changes.

Institution marks identify education and experience; their sources are recorded in `images/institutions/SOURCES.md`. Research-interest text uses the owner's CV and SOP wording. The unpublished MAVLA entry and its assets are excluded from the site build; its entry is also omitted from the public CV copy while the supplied original is preserved.
