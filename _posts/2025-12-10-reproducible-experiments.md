---
title: "A minimal checklist for reproducible experiments"
date: 2025-12-10
tags: [research, reproducibility]
author: Amlan Deep
---

Reproducibility is less about perfect notebooks and more about **decisions you can replay**.

## Checklist

1. **Pin environments** — lock files for Python (`requirements.txt` / `uv.lock`) or record Docker image digests.
2. **Version data** — checksums or DVC-style hashes for training splits.
3. **Log configs** — one YAML or JSON file committed with the run, not only wandb metadata.
4. **Seed everything** — document seeds even when results still vary.

> A one-paragraph “threats to validity” section at the end of a post ages well; future you will thank present you.

Delete or rewrite this sample once you have your own content.