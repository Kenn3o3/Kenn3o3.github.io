---
layout: research
custom_heading: true
title: "Equivariant Visual-Tactile Diffusion Policy for Contact-Rich Manipulation"
authors: '<strong>Lik Hang Kenny Wong</strong>, Yiyao Ma, Xiu-Shen Wei, Zelong Tan, Zhuheng Song, Dongsheng Xie, Kai Chen, Qi Dou'
venue: Conference on Robot Learning (CoRL 2026)
venue_short: CoRL
short_label: VISTA
topics: [Visuotactile learning, Equivariance, Manipulation]
highlight_order: 5
featured: true
publication: true
first_author: true
collection: projects
permalink: /projects/vista
excerpt: "VISTA is an equivariant visuotactile diffusion policy for data-efficient and spatially robust contact-rich manipulation."
description: "VISTA by Kenny Wong and collaborators: an equivariant visual-tactile diffusion policy for contact-rich manipulation, presented at CoRL 2026. Paper, code and poster."
date: 2026-09-04
thumbnail: /images/projects/vista-method.webp
thumbnail_alt: "VISTA architecture combining spherical visual and tactile representations with an equivariant diffusion policy."
cover: /images/vista/robot-usb.jpg
cover_alt: "A Franka robot aligning a USB plug with the socket."
project_url: https://vista-paper.github.io/
paper_url: https://arxiv.org/abs/2610.03333
code_url: https://github.com/Kenn3o3/Vista
poster_url: /files/vista/vista-corl-2026-poster.pdf?v=20261208
poster_preview: /images/vista/poster-preview.webp?v=20261208
scholarly: true
citation_authors:
  - Lik Hang Kenny Wong
  - Yiyao Ma
  - Xiu-Shen Wei
  - Zelong Tan
  - Zhuheng Song
  - Dongsheng Xie
  - Kai Chen
  - Qi Dou
citation_publication_date: "2026"
citation_conference_title: Conference on Robot Learning
citation_pdf_url: https://arxiv.org/pdf/2610.03333
citation_doi: 10.48550/arXiv.2610.03333
---

<div class="vista-hero vista-section">
  <div>
    <p class="project-venue"><strong title="{{ page.venue }}">{{ page.venue_short }} {{ page.date | date: '%Y' }}</strong> <span>Robot manipulation</span></p>
    <h1>{{ page.short_label }}</h1>
    <p class="vista-title">{{ page.title }}</p>
    <p class="project-authors">{{ page.authors }}</p>
    <div class="project-links">
      <a href="{{ page.paper_url }}">Paper</a>
      <a href="{{ page.code_url }}">Code</a>
      <a href="https://modelscope.cn/datasets/kenn3o3/MIDFOV_EXPERIMENT">Dataset</a>
      <a href="{{ page.poster_url | relative_url }}">Poster</a>
    </div>
  </div>
  <figure>
    <img src="{{ page.cover | relative_url }}" alt="{{ page.cover_alt }}" width="1280" height="720">
    <figcaption><span>Fig. 01</span> USB insertion with a Franka robot</figcaption>
  </figure>
</div>

<section class="vista-section vista-method">
  <div>
    <h2>How it works</h2>
    <p>When a robot inserts a USB plug, the camera shows where the socket is. Touch tells the robot how the plug meets the socket.</p>
    <p>VISTA maps both signals onto a sphere, preserving the direction of each observation. A diffusion policy uses this shared representation to predict the next movements.</p>
    <div class="project-links">
      <a href="{{ page.project_url }}">Project website</a>
      <a href="https://github.com/Kenn3o3/vt_franka">Robot code</a>
    </div>
  </div>
  <figure>
    <a href="{{ '/images/vista/method.png' | relative_url }}"><img src="{{ page.thumbnail | relative_url }}" alt="{{ page.thumbnail_alt }}" width="1600" height="658" loading="lazy" decoding="async"></a>
    <figcaption><span>Fig. 02</span> Combining vision and touch to predict robot actions</figcaption>
  </figure>
</section>

<div class="document" markdown="1">

## CoRL 2026 poster

Accepted to the **{{ page.venue }}**. The conference poster covers the method, simulation evaluation and real-robot experiments. Read the preprint on [arXiv:2610.03333]({{ page.paper_url }}).

<figure class="poster-preview">
  <a href="{{ page.poster_url | relative_url }}" aria-label="Open VISTA CoRL 2026 poster PDF">
    <img src="{{ page.poster_preview | relative_url }}" alt="VISTA CoRL 2026 poster with spherical visual-tactile fusion, equivariant diffusion policy, and simulation and real-robot results." width="1600" height="767" loading="lazy" decoding="async">
  </a>
  <figcaption><a href="{{ page.poster_url | relative_url }}" download>Download the CoRL 2026 poster (PDF, 1.6 MB)</a></figcaption>
</figure>

## BibTeX Citation

```bibtex
@inproceedings{wong2026vista,
  title={Equivariant Visual-Tactile Diffusion Policy for Contact-Rich Manipulation},
  author={Wong, Lik Hang Kenny and Ma, Yiyao and Wei, Xiu-Shen and Tan, Zelong and Song, Zhuheng and Xie, Dongsheng and Chen, Kai and Dou, Qi},
  booktitle={Conference on Robot Learning},
  year={2026},
  url={https://arxiv.org/abs/2610.03333}
}
```

</div>
