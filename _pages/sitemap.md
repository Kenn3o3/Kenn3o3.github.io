---
layout: research
title: "Sitemap"
description: "Browse Kenny Wong's research publications, robotics projects, and writing."
permalink: /sitemap/
author_profile: false
---

Browse my research, projects, and writing.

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

## Research publications

<ul>
{% assign projects = site.projects | sort: 'highlight_order' | reverse %}
{% for project in projects %}
  {% if project.scholarly %}
    {% unless project.noindex or project.sitemap == false %}
    <li><a href="{{ project.url | relative_url }}">{{ project.title }}</a>{% if project.venue %} — {{ project.venue }}{% endif %}</li>
    {% endunless %}
  {% endif %}
{% endfor %}
</ul>

## Other projects

<ul>
{% for project in projects %}
  {% unless project.scholarly or project.noindex or project.sitemap == false %}
  <li><a href="{{ project.url | relative_url }}">{{ project.title }}</a></li>
  {% endunless %}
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
