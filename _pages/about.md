---
layout: research
permalink: /
title: "Kenny Wong | Robot Learning & Embodied AI at CUHK"
description: "Kenny Wong, MPhil researcher at CUHK with Qi Dou. Robot learning, visual-tactile perception, and data-efficient manipulation. CoRL, NeurIPS and CSUR research."
author_profile: false
redirect_from:
  - /about/
  - /about.html
---

<section class="research-hero" aria-labelledby="home-title">
  <div class="hero-copy">
    <p class="section-kicker"><span class="status-dot" aria-hidden="true"></span>MPhil · The Chinese University of Hong Kong</p>
    <div class="hero-identity"><img src="{{ '/images/profile_pic.jpg' | relative_url }}" width="72" height="72" alt="Kenny Wong"><div><h1 id="home-title">Kenny Wong</h1><p>Wong Lik Hang Kenny <span lang="zh">· 王力恒</span></p></div></div>
    <h2 class="hero-statement">Generalist robots.<br>Grounded in <em>touch.</em></h2>
    <p class="hero-description">I study how robots can learn reliable physical skills from fewer demonstrations—combining vision, touch, and data-efficient policy learning.</p>
    <p class="hero-affiliation">At CUHK, I work with <a href="https://www.cse.cuhk.edu.hk/~qdou/">Prof. Qi Dou</a>. My long-term goal is robots that adapt to unfamiliar tasks through real-world interaction.</p>
    <div class="hero-actions"><a class="research-button research-button--primary" href="#selected-work">Explore my research <span aria-hidden="true">↓</span></a><a class="research-button" href="{{ '/files/kenny-wong-cv.pdf' | relative_url }}">Download CV <span aria-hidden="true">↗</span></a></div>
    <div class="hero-links"><a href="{{ site.author.googlescholar }}">Google Scholar</a><a href="https://github.com/Kenn3o3">GitHub</a><a href="mailto:klhwong3@outlook.com">Email</a></div>
  </div>
  <figure class="hero-film">
    <div class="film-topline"><span>Learning through contact</span><span>VISTA / CoRL 2026</span></div>
    <video controls muted playsinline preload="none" poster="{{ '/images/vista/robot-usb.jpg' | relative_url }}" aria-label="VISTA real-robot USB insertion demonstration"><source src="{{ '/files/vista/usb-insertion.mp4' | relative_url }}" type="video/mp4">Watch the <a href="https://vista-paper.github.io/">VISTA robot demonstrations</a>.</video>
    <figcaption><span class="film-caption-title">From sensing to doing.</span><span>Visual-tactile control on a real Franka robot.<br><a href="https://vista-paper.github.io/">Explore VISTA <span aria-hidden="true">↗</span></a></span></figcaption>
  </figure>
</section>

<div class="research-strip" aria-label="Research areas"><span>Robot learning</span><span>Visuotactile perception</span><span>Contact-rich manipulation</span><span>Embodied AI</span></div>

<section id="selected-work" class="research-section" aria-labelledby="work-title">
  <div class="section-heading"><div><p class="section-kicker">01 / Selected work</p><h2 id="work-title">Learning for the<br><em>physical world.</em></h2></div><div class="section-heading-note"><p>From spatially robust manipulation to smooth action generation and generalist policies.</p><a href="{{ '/publications/' | relative_url }}">All publications <span aria-hidden="true">↗</span></a></div></div>
  {% include project-list.html publications_only=true %}
</section>

<aside class="poster-feature" aria-labelledby="poster-title">
  <a class="poster-feature__preview" href="{{ '/files/vista/vista-corl-2026-poster.pdf' | relative_url }}" aria-label="Open the VISTA CoRL 2026 poster PDF"><img src="{{ '/images/vista/poster-preview.webp' | relative_url }}" alt="VISTA poster: spherical visual-tactile fusion, equivariant policy, and simulation and real-robot results" width="1600" height="767" loading="lazy" decoding="async"></a>
  <div><p class="section-kicker">On the conference floor / CoRL 2026</p><h2 id="poster-title">The whole story.<br>One poster.</h2><p>VISTA's method, experiments, and results, ready to explore.</p><div class="poster-stats"><div><strong>80.9%</strong><span>Mean success · 8 simulated tasks</span></div><div><strong>73.3%</strong><span>Mean success · 3 real-robot tasks</span></div></div><div class="hero-actions"><a class="research-button research-button--primary" href="{{ '/files/vista/vista-corl-2026-poster.pdf' | relative_url }}">View poster <span aria-hidden="true">↗</span></a><a class="text-link" href="https://vista-paper.github.io/">Project website ↗</a></div></div>
</aside>

<section class="research-section" aria-labelledby="direction-title">
  <div class="section-heading"><div><p class="section-kicker">02 / Research direction</p><h2 id="direction-title">Think broadly.<br><em>Respond precisely.</em></h2></div><p class="section-heading-note">I am exploring how high-level agents and fast feedback policies can work together, using touch and force to adapt during contact.</p></div>
  <div class="direction-grid"><article><span class="direction-number">01</span><h3>Perceive contact.</h3><p>Combine visual context with tactile feedback to understand the physical interaction that images alone can miss.</p></article><article><span class="direction-number">02</span><h3>Learn useful structure.</h3><p>Use spatial symmetry and continuous action representations to learn reliable robot policies from limited data.</p></article><article><span class="direction-number">03</span><h3>Adapt through experience.</h3><p>Study how skills from related interactions can help a robot learn unfamiliar contact-rich tasks with fewer demonstrations.</p></article></div>
</section>

<section class="touch-lab" aria-labelledby="touch-lab-title">
  <div><p class="section-kicker">An interactive sketch</p><h2 id="touch-lab-title">What does a<br>robot <em>feel?</em></h2><p>Choose a shape, close the gripper, and change the force to explore how contact changes a tactile image.</p><p class="touch-lab-note">A simplified contact model for intuition, not measured sensor data.</p><button class="research-button tactile-toggle" type="button" aria-expanded="false" aria-controls="tactile-study" hidden>Try the interaction <span aria-hidden="true">+</span></button></div>
  {% include tactile-study.html %}
</section>

<section class="research-section" id="background" aria-labelledby="background-title">
  <div class="section-heading"><div><p class="section-kicker">03 / Background</p><h2 id="background-title">Built through<br><em>research & practice.</em></h2></div><a class="text-link" href="{{ '/files/kenny-wong-cv.pdf' | relative_url }}">Full academic CV ↗</a></div>
  <div class="background-columns"><div><h3 class="column-heading">Education</h3><ol class="career-list"><li><time>2026 — Present</time><div><h4>The Chinese University of Hong Kong</h4><p>MPhil · Computer Science and Engineering</p><span>Supervisor: Prof. Qi Dou</span></div></li><li><time>2025 — 2026</time><div><h4>The Chinese University of Hong Kong</h4><p>MSc · Computer Science</p><span>Dean's List · GPA 3.75 / 4.00</span></div></li><li><time>2021 — 2025</time><div><h4>City University of Hong Kong</h4><p>BSc · Computer Science</p><span>Cum laude · Top 15% · Dean's List</span></div></li></ol></div>
  <div><h3 class="column-heading">Research & engineering</h3><ol class="career-list"><li><time>2025 — Present</time><div><h4>Robot learning · CUHK</h4><p>Visuotactile policies, dual-Franka data collection, VR teleoperation, and policy deployment.</p></div></li><li><time>Summer 2024</time><div><h4>University of Tennessee, Knoxville</h4><p>REU / RECSEM · Topological and image-goal navigation for legged robots.</p></div></li><li><time>2023 — 2024</time><div><h4>The Bank of East Asia</h4><p>Student Programmer · Java / SQL automation and testing tools.</p></div></li></ol></div></div>
  <div class="recognition-strip"><p class="section-kicker">A few milestones</p><p><strong>2nd / 23 teams</strong><span>WACV 2025 challenge</span></p><p><strong>Top 5.4%</strong><span>IEEEXtreme 18.0 worldwide</span></p><p><strong>Teaching assistant</strong><span>CUHK Java programming · Fall 2026</span></p></div>
</section>

<section class="updates-section" aria-labelledby="news-title"><div><p class="section-kicker">04 / Updates</p><h2 id="news-title">Recently.</h2></div><ul class="updates-list"><li><time datetime="2026-12">Dec 2026</time><p>The <a href="{{ '/files/vista/vista-corl-2026-poster.pdf' | relative_url }}">VISTA CoRL 2026 poster</a> is now available.</p></li><li><time datetime="2026-11">Nov 2026</time><p><a href="https://arxiv.org/abs/2606.20135">Frequency-Aware Flow Matching</a> at NeurIPS 2026. Updated paper and code are available.</p></li><li><time datetime="2026-09">Sep 2026</time><p><a href="https://vista-paper.github.io/">VISTA</a> accepted to CoRL 2026, and our <a href="https://arxiv.org/abs/2505.01458">embodied AI survey</a> accepted to ACM Computing Surveys.</p></li><li><time datetime="2026-08">Aug 2026</time><p>Started my MPhil in Computer Science and Engineering at CUHK with Prof. Qi Dou.</p></li></ul></section>
