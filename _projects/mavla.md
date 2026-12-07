---
layout: research
title: "Cooperative Multi-Agent Vision-Language-Action Models via Reinforced Fine Tuning"
authors: 'Ruixiao Xu, <strong>Wong Lik Hang Kenny</strong>, Zhiqian Liu, Jianing Guo, Hanxiao Li, Kejian Shi, Shuning Zhang, Pu Feng, Yongjia Ma, Yuqing Ma, Kai Chen, Qi Dou, Yaodong Yang, Xianglong Liu, Simin Li'
authors_short: 'Ruixiao Xu, <strong>Wong Lik Hang Kenny</strong>, Zhiqian Liu, Jianing Guo, et al.'
venue: Preprint · Under review
short_label: Multi-agent VLA
topics: [Multi-robot cooperation, Reinforcement learning, Vision-language-action]
highlight_order: 2
published: false
featured: false
publication: false
sitemap: false
first_author: false
collection: projects
permalink: /projects/mavla
excerpt: "Adapting vision-language-action models for robot cooperation with selective data collection, agent-wise credit assignment, and latent-space reinforcement learning."
description: "Cooperative multi-agent VLA research co-authored by Kenny Wong. A three-stage reinforced fine-tuning pipeline evaluated in simulation and on two Franka robots."
date: 2026-09-29
thumbnail: /images/projects/mavla-method.webp
thumbnail_alt: "Three-stage multi-agent VLA training: initialization-aware collection, offline credit-filtered tuning, and online latent-space reinforcement learning."
arxiv_url: https://arxiv.org/abs/2609.36588
paper_url: https://arxiv.org/pdf/2609.36588
code_url: https://anonymous.4open.science/r/mavla_rft-2BC0/
bibtex_url: /files/mavla/mavla.bib
scholarly: true
citation_authors:
  - Ruixiao Xu
  - Wong Lik Hang Kenny
  - Zhiqian Liu
  - Jianing Guo
  - Hanxiao Li
  - Kejian Shi
  - Shuning Zhang
  - Pu Feng
  - Yongjia Ma
  - Yuqing Ma
  - Kai Chen
  - Qi Dou
  - Yaodong Yang
  - Xianglong Liu
  - Simin Li
citation_publication_date: "2026-09-29"
citation_pdf_url: https://arxiv.org/pdf/2609.36588
citation_doi: 10.48550/arXiv.2609.36588
---

**Preprint · Under review** · September 2026

{{ page.authors }}

[Paper (PDF)](https://arxiv.org/pdf/2609.36588) · [arXiv](https://arxiv.org/abs/2609.36588) · [Code](https://anonymous.4open.science/r/mavla_rft-2BC0/) · [BibTeX](/files/mavla/mavla.bib)

## Overview

This work adapts vision-language-action models to cooperative robot tasks through three stages. Initialization-aware collection requests demonstrations for configurations where the starting policy fails. Offline tuning assigns credit to individual robots and retains useful actions from their trajectories. Online reinforcement learning then improves coordination by controlling latent noise while keeping the VLA frozen. Evaluation covers RoboTwin, RoboFactory, and physical manipulation with two Franka robots.

<figure>
  <img src="{{ '/images/projects/mavla-method.webp' | relative_url }}" alt="{{ page.thumbnail_alt }}" width="1535" height="757" loading="lazy" decoding="async">
  <figcaption>The three-stage training method. Figure 1 from <a href="https://arxiv.org/html/2609.36588v1#S4">Xu et al., 2026</a>.</figcaption>
</figure>

## Citation

```bibtex
@misc{xu2026cooperative,
  title={Cooperative Multi-Agent Vision-Language-Action Models via Reinforced Fine Tuning},
  author={Xu, Ruixiao and Wong, Lik Hang Kenny and Liu, Zhiqian and Guo, Jianing and Li, Hanxiao and Shi, Kejian and Zhang, Shuning and Feng, Pu and Ma, Yongjia and Ma, Yuqing and Chen, Kai and Dou, Qi and Yang, Yaodong and Liu, Xianglong and Li, Simin},
  year={2026},
  eprint={2609.36588},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2609.36588}
}
```
