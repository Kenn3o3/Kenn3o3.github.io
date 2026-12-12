---
layout: research
permalink: /
title: "Kenny Wong (Wong Lik Hang Kenny) – Robot Learning at CUHK"
description: "Kenny Wong (Wong Lik Hang Kenny) studies energy- and data-efficient robot learning for dexterous, contact-rich manipulation at CUHK. Publications, projects, and CV."
author_profile: false
redirect_from:
  - /about/
  - /about.html
---

<section class="academic-profile" aria-labelledby="home-title">
  <div class="profile-copy">
    <h1 id="home-title"><span class="given-name">Kenny</span> Wong <span lang="zh">王力恒</span></h1>
    <div class="profile-role">
      <img src="{{ '/images/profile_pic-336.webp' | relative_url }}" width="56" height="56" alt="Kenny Wong">
      <p><span>MPhil in Computer Science &amp; Engineering</span> The Chinese University of Hong Kong</p>
    </div>
  </div>
  <div class="profile-summary">
    <p class="profile-focus">I study energy- and data-efficient robot learning for <em>contact-rich manipulation</em>, with a focus on safety, robustness, and dexterity.</p>
    <p class="advisor">I’m advised by <a href="https://www.cse.cuhk.edu.hk/~qdou/">Prof. Qi Dou</a> at CUHK.</p>
    <div class="profile-links">
      <a href="mailto:klhwong3@outlook.com">Email</a>
      <a href="{{ site.author.googlescholar }}">Google Scholar</a>
      <a href="https://github.com/Kenn3o3">GitHub</a>
      <a href="https://orcid.org/0009-0004-3599-1649">ORCID</a>
      <a href="{{ site.author.resume | relative_url }}" title="One-page resume (PDF)">Resume</a>
      <a href="{{ site.author.cv | relative_url }}" title="Academic CV (PDF)">CV</a>
    </div>
  </div>
  <div class="research-atmosphere" data-human-model="{{ '/files/research/human.glb' | relative_url }}?v={{ site.research_versions.models }}" data-robot-model="{{ '/files/research/unitree-g1.glb' | relative_url }}?v={{ site.research_versions.models }}">
    <span class="kw-mark" aria-hidden="true"></span>
    <div class="research-figures" aria-hidden="true"></div>
    <span class="ticks" aria-hidden="true"></span><span class="ticks bottom" aria-hidden="true"></span>
  </div>
</section>

<figure class="experiment-banner" aria-label="Vision and tactile sensing across robot manipulation demonstrations">
  <figcaption class="banner-caption"><b>Vision × Touch</b><span></span>Camera and tactile sensor recordings</figcaption>
  {% assign tasks = 'jar,usb,pencil,erasing' | split: ',' %}
  {% for task in tasks %}
  <div class="banner-panel"><video muted loop playsinline preload="metadata" poster="{{ '/images/research/task-' | append: task | append: '.webp' | relative_url }}" aria-hidden="true" tabindex="-1"><source src="{{ '/files/research/task-' | append: task | append: '.mp4' | relative_url }}" type="video/mp4"></video></div>
  {% endfor %}
</figure>

<div class="academic-columns">
  <div class="academic-primary">
    <section id="selected-work" class="academic-section" aria-labelledby="work-title">
      <div class="academic-section-heading"><h2 id="work-title">Selected Works</h2><a href="{{ '/publications/' | relative_url }}">All publications ↗</a></div>

      {% assign selected = site.projects | where: 'featured', true %}
      {% include project-list.html projects=selected %}
    </section>
    {% include research-interests.html %}
  </div>
  <aside class="academic-sidebar" aria-label="News and academic background">
    <section id="news"><h2>News</h2><ul class="compact-news">
      <li><time datetime="2026-11">Nov 2026</time><p><a href="https://arxiv.org/abs/2606.20135">FAFM</a> at NeurIPS 2026.</p></li>
      <li><time datetime="2026-09">Sep 2026</time><p>Our <a href="https://doi.org/10.1145/3856802">simulator survey</a> was accepted to ACM Computing Surveys.</p></li>
      <li><time datetime="2026-09">Sep 2026</time><p><a href="https://vista-paper.github.io/">VISTA</a> was accepted to CoRL 2026.</p></li>
    </ul>
    <details class="older-news"><summary>Earlier news</summary><ul class="compact-news">
      <li><time datetime="2026">2026</time><p>Admitted to the MPhil in Computer Science and Engineering at CUHK, supervised by Prof. Qi Dou.</p></li>
      <li><time datetime="2026-07">Jul 2026</time><p>Graduated from CUHK with an MSc in Computer Science.</p></li>
      <li><time datetime="2025">2025</time><p>Admitted to the MSc in Computer Science at CUHK.</p></li>
      <li><time datetime="2025-06">Jun 2025</time><p>Graduated from CityU with a BSc in Computer Science.</p></li>
    </ul></details></section>
    <section id="education"><h2>Education</h2><ul class="compact-records">
      <li><div class="institution-heading">{% include institution-mark.html institution='cuhk' %}<div><span class="record-date">2026–present</span><strong>CUHK</strong><p>MPhil, Computer Science &amp; Engineering<br>Supervisor: Qi Dou</p></div></div></li>
      <li><div class="institution-heading">{% include institution-mark.html institution='cuhk' %}<div><span class="record-date">2025–2026</span><strong>CUHK</strong><p>MSc, Computer Science<br>GPA 3.75/4.00 · Dean's List</p></div></div></li>
      <li><div class="institution-heading">{% include institution-mark.html institution='cityu' %}<div><span class="record-date">2021–2025</span><strong>City University of Hong Kong</strong><p>BSc, Computer Science<br>Cum laude · Top 15% · Dean's List</p></div></div></li>
    </ul></section>
    <section><h2>Teaching</h2><p><strong>CSCI1130 A &amp; B</strong><br>Java Programming · CUHK<br>Teaching Assistant, Fall 2026</p></section>
    <section><h2>Honors</h2><ul class="honors-list"><li><strong>2nd / 23 teams</strong><br>WACV 2025 Elderly Action Recognition Challenge</li><li><strong>Top 5.4% worldwide</strong><br>IEEEXtreme 18.0, 2024</li><li>Shanghai Commercial Bank Scholarship, 2024–25</li><li>InfoTech Job Market Driven Scholarship, 2024–25</li></ul></section>
  </aside>
</div>

<section id="experience" class="academic-section experience-section" aria-labelledby="experience-title">
  <div class="academic-section-heading"><h2 id="experience-title">Research &amp; experience</h2><a href="{{ site.author.cv | relative_url }}">Full CV ↗</a></div>
  <dl class="experience-list">
    <div><dt><span>2025–present</span>{% include institution-mark.html institution='cuhk' %}</dt><dd><strong>Visuotactile robot learning · CUHK</strong><p>Visual-tactile policies, dual-Franka demonstration collection, VR teleoperation, synchronized sensing, and policy deployment. Supervised by Prof. Qi Dou.</p></dd></div>
    <div><dt><span>Summer 2024</span>{% include institution-mark.html institution='utk' %}</dt><dd><strong>Undergraduate researcher · University of Tennessee, Knoxville</strong><p>REU / RECSEM. Topological and image-goal navigation for legged robots using Habitat-Sim and Isaac Sim.</p></dd></div>
    <div><dt><span>2023–2024</span>{% include institution-mark.html institution='bea' %}</dt><dd><strong>Student Programmer · The Bank of East Asia</strong><p>Java / SQL automation and testing tools for banking operations.</p></dd></div>
  </dl>
</section>

{% include contact-links.html %}
