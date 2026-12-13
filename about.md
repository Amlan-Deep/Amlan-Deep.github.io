---
layout: default
title: About
permalink: /about/
---
<header class="page-header">
  <h1>About</h1>
  <p class="subtitle">{{ site.description }}</p>
</header>

<div class="prose">
  <p>
    I'm <strong>{{ site.author.name }}</strong>. This site is my public workspace:
    long-form posts when I want to explain an idea, shorter notes when I'm still figuring
    things out, and project pages that link to code and write-ups.
  </p>

  <h2>Focus areas</h2>
  <p>
    Edit this section to match your interests — for example machine learning,
    systems, HCI, or whatever you're currently investigating.
  </p>

  <h2>Elsewhere</h2>
  <ul>
    {% if site.author.github %}
      <li><a href="https://github.com/{{ site.author.github }}">GitHub</a></li>
    {% endif %}
    {% if site.author.scholar %}
      <li><a href="{{ site.author.scholar }}">Google Scholar</a></li>
    {% endif %}
    {% if site.author.linkedin %}
      <li><a href="{{ site.author.linkedin }}">LinkedIn</a></li>
    {% endif %}
    {% if site.author.orcid %}
      <li><a href="https://orcid.org/{{ site.author.orcid }}">ORCID</a></li>
    {% endif %}
    {% if site.author.email != "" %}
      <li><a href="mailto:{{ site.author.email }}">Email</a></li>
    {% endif %}
  </ul>
</div>