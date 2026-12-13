---
title: This GitHub Pages site
description: Jekyll-based personal site with blog and project collections.
status: completed
tech: Jekyll, GitHub Pages, SCSS
repo: https://github.com/Amlan-Deep/Amlan-Deep.github.io
order: 1
---

## Overview

This repository powers a static site deployed via **GitHub Pages**. Content lives in Markdown; layouts and styling are customized for a research-oriented, dark blue theme.

## Structure

| Path | Purpose |
|------|---------|
| `_posts/` | Blog articles |
| `_projects/` | Project detail pages |
| `_layouts/` | HTML templates |
| `assets/css/main.scss` | Theme styles |

## Local development

```bash
bundle install
bundle exec jekyll serve --livereload
```

Open `http://127.0.0.1:4000/` when `baseurl` is empty in `_config.yml`.