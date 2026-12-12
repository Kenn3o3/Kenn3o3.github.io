---
layout: research
title: "Other Projects"
description: "Kenny Wong’s projects in embodied AI, including vision-language navigation with quadruped robots."
permalink: /projects/
---

{% assign other_projects = site.projects | where: 'publication', false %}
{% include project-list.html projects=other_projects gallery=true %}
