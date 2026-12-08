# Kenny Wong — research website

[Kenny Wong (Wong Lik Hang Kenny)](https://kenn3o3.github.io/) is an MPhil student researching robot learning at The Chinese University of Hong Kong. This repository builds his academic homepage with Jekyll on GitHub Pages. The research design builds on Academic Pages / Minimal Mistakes; see `LICENSE`.

## Edit content

- Homepage: `_pages/about.md`; current research prose: `_includes/research-interests.html`; short human-to-robot illustration: `_includes/learning-demo.html` and `assets/js/learning-demo.js`.
- Publications and projects: `_projects/*.md`; cards link directly to a project website or paper. `highlight_order` controls ordering. `publication: true` includes a card in the research list.
- Publication links: `project_url`, `paper_url`, `arxiv_url`, `code_url`, `poster_url`, and `bibtex_url`. `authors_short` adds an expandable author list when needed.
- Shared layout and design: `_layouts/research.html`, `_sass/_research.scss`.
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

The homepage uses compact academic publication rows, an automatically playing muted experiment strip, and a sidebar for news and academic background. Research prose stays fully visible, with a six-second human-demonstration / robot-execution illustration, and the contact area provides the poster’s WeChat QR code and the configured Discord username. The public poster omits the WhatsApp QR code. Banner media lives in `files/research/` and `images/research/`. The three 480×360 clips use synchronized third-person, right-wrist, and right-gripper tactile views from episode 0000, seconds 5–13 of `unscrew_coffee_jar.mp4` (12 fps). A three-column layout preserves each view on mobile. This footage is not a labeled VISTA evaluation.

Institution marks identify education and experience; their sources are recorded in `images/institutions/SOURCES.md`. Research-interest text uses the owner's CV and SOP wording. The unpublished MAVLA entry and its assets are excluded from the site build; its entry is also omitted from the public CV copy while the supplied original is preserved.
