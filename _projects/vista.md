---
layout: research
title: "Equivariant Visual-Tactile Diffusion Policy for Contact-Rich Manipulation"
authors: '<strong>Lik Hang Kenny Wong</strong>, Yiyao Ma, Xiu-Shen Wei, Zelong Tan, Zhuheng Song, Dongsheng Xie, Kai Chen, Qi Dou'
venue: Conference on Robot Learning (CoRL 2026)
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

Accepted to the **Conference on Robot Learning (CoRL 2026)**. Preprint: [arXiv:2610.03333](https://arxiv.org/abs/2610.03333)

{{ page.authors }}

[Paper](https://arxiv.org/abs/2610.03333) · [Project Page](https://vista-paper.github.io/) · [CoRL 2026 Poster (PDF)](/files/vista/vista-corl-2026-poster.pdf?v=20261208) · [Main Code](https://github.com/Kenn3o3/Vista) · [Robot Code](https://github.com/Kenn3o3/vt_franka) · [Dataset](https://modelscope.cn/datasets/kenn3o3/MIDFOV_EXPERIMENT)

![VISTA method overview](/images/vista/method.png)

VISTA projects visual and tactile observations into spherical tokens, fuses contact cues with visual directions while preserving geometric structure, and conditions an equivariant diffusion policy to predict spatially consistent actions.

## CoRL 2026 poster

Explore the method, simulation evaluation, and real-robot experiments in the conference poster. Select the preview to open the full-resolution PDF.

<figure class="poster-preview">
  <a href="{{ '/files/vista/vista-corl-2026-poster.pdf?v=20261208' | relative_url }}" aria-label="Open VISTA CoRL 2026 poster PDF">
    <img src="{{ '/images/vista/poster-preview.webp?v=20261208' | relative_url }}" alt="VISTA CoRL 2026 poster with spherical visual-tactile fusion, equivariant diffusion policy, and simulation and real-robot results." width="1600" height="767" loading="lazy" decoding="async">
  </a>
  <figcaption><a href="{{ '/files/vista/vista-corl-2026-poster.pdf?v=20261208' | relative_url }}" download>Download the CoRL 2026 poster (PDF, 1.6 MB)</a></figcaption>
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
