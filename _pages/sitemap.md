---
layout: research
title: "Sitemap"
description: "Browse Kenny Wong's research publications, robotics projects, and writing."
permalink: /sitemap/
author_profile: false
---

Browse my research, other projects, and CV.

## Main pages

<ul>
{% assign main_paths = '/,/publications/,/projects/,/cv/,/blogs/' | split: ',' %}
{% for path in main_paths %}
  {% for entry in site.pages %}
    {% if entry.url == path %}
      {% unless entry.noindex or entry.sitemap == false %}
      <li><a href="{{ entry.url | relative_url }}">{% if entry.url == '/' %}Home — Kenny Wong{% else %}{{ entry.title }}{% endif %}</a></li>
      {% endunless %}
    {% endif %}
  {% endfor %}
{% endfor %}
</ul>

{% if site.blogs.size > 0 or site.posts.size > 0 %}
<h2>Writing</h2>
<ul>
{% assign writing = site.blogs | concat: site.posts | sort: 'date' | reverse %}
{% for entry in writing %}
  {% unless entry.noindex or entry.sitemap == false %}
  <li><a href="{{ entry.url | relative_url }}">{{ entry.title }}</a></li>
  {% endunless %}
{% endfor %}
</ul>
{% endif %}
