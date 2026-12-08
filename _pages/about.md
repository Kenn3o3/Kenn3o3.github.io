---
layout: research
permalink: /
title: "Kenny Wong (Wong Lik Hang Kenny) – Robot Learning at CUHK"
description: "Kenny Wong (Wong Lik Hang Kenny) studies robot learning at The Chinese University of Hong Kong. Find his publications, code, and CV."
author_profile: false
redirect_from:
  - /about/
  - /about.html
---

<section class="academic-profile" aria-labelledby="home-title">
  <div class="profile-copy">
    <h1 id="home-title">Kenny Wong <span lang="zh">王力恒</span></h1>
    <p class="profile-role">MPhil in Computer Science and Engineering · The Chinese University of Hong Kong</p>
    <p>I’m Kenny Wong (Wong Lik Hang Kenny), an MPhil student at CUHK, supervised by <a href="https://www.cse.cuhk.edu.hk/~qdou/">Prof. Qi Dou</a>. My research focuses on <strong>visuotactile robot learning</strong> and <strong>data-efficient manipulation</strong>, with an interest in how robots can adapt physical skills across tasks through interaction.</p>
    <p>I received my MSc in Computer Science from CUHK in 2026 and my BSc in Computer Science from City University of Hong Kong in 2025.</p>
    <div class="profile-links"><a href="mailto:klhwong3@outlook.com">Email</a><a href="{{ site.author.googlescholar }}">Google Scholar</a><a href="https://github.com/Kenn3o3">GitHub</a><a href="https://x.com/kennywonglh">X / Twitter</a><a href="https://orcid.org/0009-0004-3599-1649">ORCID</a><a href="https://www.linkedin.com/in/kennywlh">LinkedIn</a><a href="{{ '/files/kenny-wong-cv.pdf' | relative_url }}">CV [PDF]</a></div>
  </div>
  <figure class="profile-photo"><img src="{{ '/images/profile_pic.jpg' | relative_url }}" width="150" height="170" alt="Kenny Wong"></figure>
</section>

<figure class="experiment-banner" aria-label="Four robot manipulation tasks, each with synchronized RGB and tactile views">
  <div class="banner-panel"><video muted loop playsinline preload="metadata" poster="{{ '/images/research/task-jar.webp' | relative_url }}" aria-hidden="true" tabindex="-1"><source src="{{ '/files/research/task-jar.mp4' | relative_url }}" type="video/mp4"></video><div class="banner-view-labels" aria-hidden="true"><span>RGB</span><span>Tactile</span></div><span class="banner-task">Unscrew jar <small>2×</small></span></div>
  <div class="banner-panel"><video muted loop playsinline preload="metadata" poster="{{ '/images/research/task-usb.webp' | relative_url }}" aria-hidden="true" tabindex="-1"><source src="{{ '/files/research/task-usb.mp4' | relative_url }}" type="video/mp4"></video><div class="banner-view-labels" aria-hidden="true"><span>RGB</span><span>Tactile</span></div><span class="banner-task">Insert USB</span></div>
  <div class="banner-panel"><video muted loop playsinline preload="metadata" poster="{{ '/images/research/task-pencil.webp' | relative_url }}" aria-hidden="true" tabindex="-1"><source src="{{ '/files/research/task-pencil.mp4' | relative_url }}" type="video/mp4"></video><div class="banner-view-labels" aria-hidden="true"><span>RGB</span><span>Tactile</span></div><span class="banner-task">Insert pencil</span></div>
  <div class="banner-panel"><video muted loop playsinline preload="metadata" poster="{{ '/images/research/task-erasing.webp' | relative_url }}" aria-hidden="true" tabindex="-1"><source src="{{ '/files/research/task-erasing.mp4' | relative_url }}" type="video/mp4"></video><div class="banner-view-labels" aria-hidden="true"><span>RGB</span><span>Tactile</span></div><span class="banner-task">Erase drawing</span></div>
</figure>

<div class="academic-columns">
  <div class="academic-primary">
    {% include research-interests.html %}
    <section id="selected-work" class="academic-section" aria-labelledby="work-title">
      <div class="academic-section-heading"><h2 id="work-title">Publications &amp; projects</h2><a href="{{ site.author.googlescholar }}">Google Scholar ↗</a></div>

      {% include project-list.html publications_only=true %}
    </section>
    <section id="experience" class="academic-section experience-section" aria-labelledby="experience-title">
      <div class="academic-section-heading"><h2 id="experience-title">Research &amp; experience</h2><a href="{{ '/files/kenny-wong-cv.pdf' | relative_url }}">Full CV ↗</a></div>
      <dl class="experience-list">
        <div><dt><span>2025–present</span>{% include institution-mark.html institution='cuhk' %}</dt><dd><strong>Visuotactile robot learning · CUHK</strong><p>Visual-tactile policies, dual-Franka demonstration collection, VR teleoperation, synchronized sensing, and policy deployment. Supervised by Prof. Qi Dou.</p></dd></div>
        <div><dt><span>Summer 2024</span>{% include institution-mark.html institution='utk' %}</dt><dd><strong>Undergraduate researcher · University of Tennessee, Knoxville</strong><p>REU / RECSEM. Topological and image-goal navigation for legged robots using Habitat-Sim and Isaac Sim.</p></dd></div>
        <div><dt><span>2023–2024</span>{% include institution-mark.html institution='bea' %}</dt><dd><strong>Student Programmer · The Bank of East Asia</strong><p>Java / SQL automation and testing tools for banking operations.</p></dd></div>
      </dl>
    </section>
  </div>
  <aside class="academic-sidebar" aria-label="News and academic background">
    <section id="news"><h2>News</h2><ul class="compact-news">
      <li><time datetime="2026-12">12 / 2026</time><p><a href="{{ '/files/vista/vista-corl-2026-poster.pdf?v=20261208' | relative_url }}">VISTA poster</a> available for CoRL 2026.</p></li>
      <li><time datetime="2026-11">11 / 2026</time><p><a href="https://arxiv.org/abs/2606.20135">FAFM</a> at NeurIPS 2026; updated paper and code released.</p></li>
      <li><time datetime="2026-09">09 / 2026</time><p><a href="https://vista-paper.github.io/">VISTA</a> accepted to CoRL; our <a href="https://doi.org/10.1145/3856802">simulator survey</a> accepted to ACM CSUR.</p></li>
      <li><time datetime="2026-08">08 / 2026</time><p>Started my MPhil at CUHK with Prof. Qi Dou.</p></li>
    </ul></section>
    <section id="education"><h2>Education</h2><ul class="compact-records">
      <li><div class="institution-heading">{% include institution-mark.html institution='cuhk' %}<div><span class="record-date">2026–present</span><strong>CUHK</strong><p>MPhil, Computer Science &amp; Engineering<br>Supervisor: Qi Dou</p></div></div></li>
      <li><div class="institution-heading">{% include institution-mark.html institution='cuhk' %}<div><span class="record-date">2025–2026</span><strong>CUHK</strong><p>MSc, Computer Science<br>GPA 3.75/4.00 · Dean's List</p></div></div></li>
      <li><div class="institution-heading">{% include institution-mark.html institution='cityu' %}<div><span class="record-date">2021–2025</span><strong>City University of Hong Kong</strong><p>BSc, Computer Science<br>Cum laude · Top 15% · Dean's List</p></div></div></li>
    </ul></section>
    <section><h2>Teaching</h2><p><strong>CSCI1130 A &amp; B</strong><br>Java Programming · CUHK<br>Teaching Assistant, Fall 2026</p></section>
    <section><h2>Honors</h2><ul class="honors-list"><li><strong>2nd / 23 teams</strong><br>WACV 2025 Elderly Action Recognition Challenge</li><li><strong>Top 5.4% worldwide</strong><br>IEEEXtreme 18.0, 2024</li><li>Shanghai Commercial Bank Scholarship, 2024–25</li><li>InfoTech Job Market Driven Scholarship, 2024–25</li></ul></section>
  </aside>
</div>
