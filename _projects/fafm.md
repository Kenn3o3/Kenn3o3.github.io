---
layout: research
title: "Frequency-Aware Flow Matching for Continuous and Consistent Robotic Action Generation"
authors: 'Jianing Guo, Fangzheng Chen, Zihao Mao, <strong>Wong Lik Hang Kenny</strong>, Zhenhong Wu, Yu Li, Yishuai Cai, Yuanpei Chen, Yikun Ban, Kai Chen, Qi Dou, Xianglong Liu, Huijie Zhao, Simin Li, Yaodong Yang'
authors_short: 'Jianing Guo, Fangzheng Chen, Zihao Mao, <strong>Wong Lik Hang Kenny</strong>, et al.'
venue: NeurIPS 2026
short_label: FAFM
topics: [Flow matching, Continuous control, Vision-language-action]
highlight_order: 4
featured: true
publication: true
first_author: false
collection: projects
permalink: /projects/fafm
excerpt: "Learning continuous robot actions in the frequency domain for smoother control across different demonstration rates."
description: "FAFM, a NeurIPS 2026 paper co-authored by Kenny Wong, learns continuous and temporally consistent robot actions with frequency-domain flow matching."
date: 2026-11-09
thumbnail: /images/projects/fafm-method.webp
thumbnail_alt: "FAFM method diagram showing frequency-domain flow matching and temporal derivative supervision for continuous robot actions."
arxiv_url: https://arxiv.org/abs/2606.20135
paper_url: https://arxiv.org/pdf/2606.20135
code_url: https://github.com/gakakulicc/FAFM
bibtex_url: /files/fafm/fafm.bib
scholarly: true
citation_authors:
  - Jianing Guo
  - Fangzheng Chen
  - Zihao Mao
  - Wong Lik Hang Kenny
  - Zhenhong Wu
  - Yu Li
  - Yishuai Cai
  - Yuanpei Chen
  - Yikun Ban
  - Kai Chen
  - Qi Dou
  - Xianglong Liu
  - Huijie Zhao
  - Simin Li
  - Yaodong Yang
citation_publication_date: "2026"
citation_conference_title: Advances in Neural Information Processing Systems
citation_pdf_url: https://arxiv.org/pdf/2606.20135
citation_doi: 10.48550/arXiv.2606.20135
---

**NeurIPS 2026** · Frequency-Aware Flow Matching (FAFM)

{{ page.authors }}

[Paper (PDF)](https://arxiv.org/pdf/2606.20135) · [arXiv](https://arxiv.org/abs/2606.20135) · [Code & demos](https://github.com/gakakulicc/FAFM) · [BibTeX](/files/fafm/fafm.bib)

## Overview

Robot demonstrations often arrive at different control rates, while fixed action chunks can produce abrupt motion. FAFM represents trajectories with discrete cosine coefficients, learns their distribution through flow matching, and decodes actions at arbitrary times. Derivative supervision encourages smooth execution without adding network parameters. The method works with standalone policies and vision-language-action models, with evaluations spanning synthetic trajectories, obstacle avoidance, LapGym, LIBERO, and a physical Franka robot.

<figure>
  <img src="{{ '/images/projects/fafm-method.webp' | relative_url }}" alt="FAFM method: transform demonstrated trajectories into DCT coefficients, learn a flow in coefficient space, then reconstruct continuous actions with temporal derivative supervision." width="1600" height="737" loading="lazy" decoding="async">
  <figcaption>FAFM method overview. Figure 2 from <a href="https://arxiv.org/html/2606.20135v2#S3">Guo et al., NeurIPS 2026</a>.</figcaption>
</figure>

## Citation

Author order follows the [November 2026 revision on arXiv](https://arxiv.org/abs/2606.20135v2).

```bibtex
@inproceedings{guo2026frequency,
  title={Frequency-Aware Flow Matching for Continuous and Consistent Robotic Action Generation},
  author={Guo, Jianing and Chen, Fangzheng and Mao, Zihao and Wong, Lik Hang Kenny and Wu, Zhenhong and Li, Yu and Cai, Yishuai and Chen, Yuanpei and Ban, Yikun and Chen, Kai and Dou, Qi and Liu, Xianglong and Zhao, Huijie and Li, Simin and Yang, Yaodong},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026},
  url={https://arxiv.org/abs/2606.20135}
}
```
