# Amlan Deep — GitHub Pages site

Personal site for [blogs](https://amlan-deep.github.io/blog/) and [projects](https://amlan-deep.github.io/projects/), built with **Jekyll** and hosted on **GitHub Pages**.

**Live URL (after setup):** <https://amlan-deep.github.io/>

## Quick start (local)

```bash
ruby --version   # 3.x recommended
bundle install
bundle exec jekyll serve --livereload
```

Visit <http://127.0.0.1:4000/>.

## Deploy on GitHub Pages

1. **Push** this repository to `main` on GitHub as **`Amlan-Deep/Amlan-Deep.github.io`** (rename `amlan-github-page` under **Settings → General → Repository name**, or create that repo and push here).
2. Open the repo **Settings → Pages**.
3. Under **Build and deployment**:
   - **Source:** Deploy from a branch
   - **Branch:** `main`
   - **Folder:** `/ (root)`
4. Save. The first build may take 1–3 minutes. Refresh the Pages settings page for the live URL.
5. Optional: set **Custom domain** if you use your own DNS (then update `url` and `baseurl` in `_config.yml`).

GitHub builds with the [github-pages gem](https://pages.github.com/versions/) — no separate CI required for standard Jekyll sites.

### If the build fails

- Check **Actions** or the email from GitHub Pages for Jekyll build errors.
- Run `bundle exec jekyll build` locally and fix any warnings/errors.
- For a **user site**, the GitHub repo name must be `Amlan-Deep.github.io` and `_config.yml` must keep `baseurl: ""`.

## Adding content

### Blog post

Create `_posts/YYYY-MM-DD-slug.md`:

```yaml
---
title: "Your title"
date: 2026-01-15
tags: [tag1, tag2]
---
Your markdown here.
```

### Project

Create `_projects/my-project.md`:

```yaml
---
title: My project
description: One-line summary
status: active   # active | completed | archived
tech: Rust, WASM
repo: https://github.com/you/repo
demo: https://...
paper: https://...
order: 10        # higher = listed first on Projects page
---
```

## Customization

Edit `_config.yml` for site title, author links (GitHub, Scholar, ORCID), and `baseurl`.

Theme colors and typography live in `assets/css/main.scss`.

## License

Add a `LICENSE` file if you want to specify terms for site content and code.