---
title: "Learning Seizure Dynamics with Neural ODEs on Scalp EEG"
date: 2026-12-13
tags: [eeg, neural-ode, chb-mit, seizures, deep-learning]
author: Amlan Deep Mohapatra
excerpt: "What Neural ODEs are, why they might fit seizure EEG, and what I learned training one on CHB-MIT—with honest numbers and explainability plots."
---

## What is a Neural ODE—and why try it on seizures?

Most deep networks move data through a stack of layers: input → layer 1 → layer 2 → … → output. Each step is a separate transformation.

A **Neural Ordinary Differential Equation (Neural ODE)** takes a different view. After you compress the input into a small **latent state** (a short vector that summarizes “what the brain trace looks like right now”), you imagine that state **evolving smoothly over time**, like a point moving along a path in abstract space. A neural network learns the **rule for that motion**—how the latent state should change from one instant to the next. You “run” that rule with a numerical integrator (similar in spirit to simulating physics) and read the **endpoint** of the path to make a decision.

**Seizures are temporal events.** On scalp EEG they are not a single spike at one sample; rhythm and synchrony build, spread across channels, and change within seconds. A model that only snapshots the window once might miss that **evolution**. The hope behind a latent Neural ODE here is:

- The encoder says: “here is a compact description of this 2-second clip.”
- The ODE block says: “if this were brain **mode** in latent space, this is how it would **flow** over a normalized time interval.”
- The classifier compares **where you started** and **where you ended** on that path—seizure vs non-seizure might correspond to different trajectories, not just different static fingerprints.

This post is about testing that idea on the public **CHB-MIT** pediatric scalp EEG dataset: patient-held-out evaluation, millions of training windows, a simple latent ODE classifier, tuning, and visual explanations. I keep the math light and focus on what the data looks like, what the model does in plain language, and how to read the results without letting headline accuracy mislead you.

---

## The problem in simple terms

**Goal:** Look at a short piece of multichannel scalp EEG and say whether it overlaps a seizure that clinicians marked in the record.

**What goes in:** Two seconds of EEG from 23 bipolar scalp channels, sampled at 256 Hz. Each channel is normalized within the window so amplitudes are comparable.

**What comes out:** A score—seizure-like or not—for that 2 s snippet.

**Why this is genuinely hard:**

1. **Rare positives** — Seizure windows are a tiny fraction of all windows. A model that almost always says “normal” can look very accurate while catching **no** seizures.
2. **New patients** — I train on some children and test on **others** never seen during training. Real monitoring must generalize across people, not memorize one child’s quirks.
3. **Window vs alarm** — Scoring every 2 s independently creates huge false-alarm counts. Clinical monitoring cares about **events** and how often you cry wolf, not raw accuracy alone.

If seizures have a recognizable “story” in a compressed representation, an ODE that models **how that representation moves** might help. That was the motivation; the results section shows where the idea helps and where it still falls short.

---

## Data: CHB-MIT and how I split it

**CHB-MIT** (PhysioNet) is a classic public corpus: long scalp EEG from 24 pediatric cases, with seizure intervals listed in summary files.

| Item | What I did |
|------|------------|
| Windows | Slide a grid along the recordings; each model example uses **2 seconds** of context |
| Channels | Up to **23** EEG derivations; non-EEG channels removed |
| Split | **By patient:** 17 train, 4 validation, 3 test |
| Scale | Roughly 1.1M train, 278k validation, 413k test windows; only a few hundred seizure windows per split |

**The test set is three entire patients.** Metrics there are the honest read on “a new child,” not a random clip from someone already in training.

### What the windows look like

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/eeg_seizure_vs_normal.png" alt="Channel by time heatmaps for non-seizure and seizure windows" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Two-second examples from held-out test patients. Each row is a scalp channel, each column is time. Values are z-scored per channel. Seizure snippets often show stronger, more coordinated patterns across channels in parts of the window.</p>

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/scalp_activity.png" alt="Scalp maps of mean absolute z-score for normal vs seizure" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Same windows viewed on a standard 10–20 head map (nose up): average energy per channel. This shows **where** activity is stronger—it is not what the classifier predicted.</p>

---

## How the classifier works (without heavy math)

Think of the pipeline in four steps:

1. **Flatten and encode** — The 23-channel trace is turned into one long vector, then passed through a neural network that outputs a small latent vector: a compressed “summary” of the window.
2. **Latent flow (Neural ODE)** — Starting from that summary, a second network defines how the latent state should change smoothly over a fixed internal time span. An integrator walks the state forward; you keep the **starting** and **ending** summaries.
3. **Decide** — A simple linear layer looks at both endpoints together and produces a single logit (raw score) for seizure vs non-seizure.
4. **Train with balance in mind** — Training batches oversample seizure windows so the model actually sees positives often enough. Validation and test use the **real** tiny seizure rate. I pick checkpoints by **balanced accuracy** on validation (treating both classes fairly) rather than raw accuracy alone.

**Honest caveat:** In this setup the EEG window is fully observed before the ODE runs, and the ODE only evolves in a short **abstract** time—not second-by-second through the 512 samples. So the ODE is best read as a **dynamics-flavored** way to transform the latent summary, not as a full continuous-time model of every EEG sample. A deeper plain network might do something similar; I still found the ODE useful as a research framing and for the trajectory start/end readout.

---

## Tuning: baseline settings vs a searched configuration

I trained two versions: **default hyperparameters** (baseline) and a **tuned** setup from a short random search (12 trials, each trial seeing only part of an epoch for speed—not a guarantee of the global best settings).

| | Baseline | Tuned |
|---|----------|-------|
| Latent size / network widths | Moderate defaults | Slightly smaller latent, wider encoder, narrower ODE block |
| Learning rate & batch size | Conservative | Higher learning rate, larger batches, light weight decay |
| Training length | Up to 30 epochs (stopped early around epoch 14) | 10 epochs (best around epoch 8) |

The tuned run is not “more training”—it is a **different tradeoff** between catching seizures and firing false alarms, as the test numbers show below.

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/tuned_val_curves.png" alt="Validation accuracy and balanced accuracy across epochs for tuned run" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Tuned model during training: validation accuracy and balanced accuracy by epoch. I saved the checkpoint at epoch 8, where balanced accuracy was best on validation patients.</p>

---

## Results on held-out patients

All numbers below are on the **same three test patients** (~413k windows, only **313** of them seizure).

### Baseline (default settings)

| Metric | Value |
|--------|-------|
| Accuracy | 80.8% |
| Balanced accuracy | 62.0% |
| Recall (seizures caught) | 43.1% — 135 of 313 |
| Precision | 0.17% |

At the default decision threshold, the baseline is cautious: relatively fewer false alarms, but it **misses most** seizures.

### Tuned settings

| Metric | Value |
|--------|-------|
| Accuracy | 65.9% |
| Balanced accuracy | 67.5% |
| Recall | 69.0% — 216 of 313 |
| Precision | 0.15% |

Tuning pushes the model to flag more seizures (+81 catches vs baseline) but at the cost of **many more** false positives and lower overall accuracy.

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/test_metrics_comparison.png" alt="Bar chart comparing baseline and tuned test metrics" class="img-wide" loading="lazy">
</p>

<p class="figure-caption">Side-by-side test metrics. Tuned wins on balanced accuracy and recall; baseline wins on raw accuracy. Precision stays near zero for both at threshold 0.5 because seizures are so rare in the stream.</p>

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/confusion_comparison.png" alt="Confusion matrix counts baseline vs tuned" class="img-wide" loading="lazy">
</p>

<p class="figure-caption">Confusion counts (log scale). Tuned finds more true seizures but also triggers vastly more false alarms—tens of thousands of extra “seizure” calls on normal brain background.</p>

### How to read this without fooling yourself

- A model that **always** says “normal” gets ~99.9% accuracy and **zero** recall. Accuracy alone is misleading here.
- **Baseline** = fewer alarms, more missed seizures.
- **Tuned** = more seizures caught, alarm flood.
- For a monitoring story you would sweep thresholds, count **alarms per hour**, and score **events** (did we detect the seizure period?), not isolated 2 s windows only.

The classifier **does learn something** above chance on unseen children (balanced accuracy well above 50%, recall not zero), but it is **research-grade screening**, not something I would ship bedside as-is.

---

## Explainability: what drove the score?

To debug predictions I plotted:

- **Heatmaps** of the input (channel vs time).
- **Saliency** — which samples and channels most increased the seizure score (via input gradients).
- **Scalp maps** that place those saliency patterns on a standard head layout.

These plots help build intuition and study mistakes; they are **not** by themselves proof of where seizures start in the brain.

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/scalp_saliency_tp.png" alt="Saliency heatmap and scalp projection for a true positive" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">**True positive** on test data: the model correctly flagged a seizure window. Brighter saliency shows where the score was most sensitive; the head map summarizes that pattern in space.</p>

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/saliency_tp.png" alt="Full saliency heatmap for true positive" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Same correct detection: saliency over channels and time, with the peak moment marked.</p>

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/saliency_fn.png" alt="Saliency for false negative" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">**False negative:** a labeled seizure the model missed—useful for asking what looked “normal” to the network.</p>

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/scalp_saliency_fn.png" alt="Scalp saliency for false negative" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Missed seizure with scalp view of saliency—compare with the true positive case to see different sensitivity patterns.</p>

---

## Why the method only partly “works”

1. **Wrong headline metric** — Window accuracy with almost no positives is a trap; recall, precision, and alarm rate matter more for seizures.
2. **Shallow use of the ODE** — One latent journey after seeing the whole window limits how “continuous” the story really is.
3. **No explicit spatial structure** — The trunk treats EEG as one long vector; dedicated time–space models (convolutional or graph-based) might capture scalp layout better.
4. **Quick tuning** — Short search moves the sensitivity knob but does not fix rare-event precision at scale.

---

## What I would try next

- **Better evaluation:** recall at a fixed false-alarm rate per hour, precision–recall curves, and patient-level “did we detect the event?” scoring.
- **Temporal decoding:** smooth scores over time before alarming instead of independent 2 s decisions.
- **Strong baselines:** plain MLP on the same windows, encoder-only vs encoder-plus-ODE-endpoint, and modern sequence models on the same splits.
- **Richer dynamics:** longer latent integration, forecasting heads, or pre-ictal prediction if labels allow.
- **Training at scale:** full-epoch hyperparameter search, focal or reweighted losses, and per-patient normalization.

---

## Closing thought

I trained a **patient-disjoint** seizure screen on CHB-MIT using a **latent Neural ODE** as the core idea: compress EEG, let a learned flow move the summary in abstract time, and classify from the start and end of that path. Baseline hit about **81%** accuracy but missed most seizures at the default threshold; tuning traded accuracy for **more catches** and **more false alarms**—exactly the tension you expect when positives are one in thousands of windows.

Neural ODEs are a compelling language for **evolving** brain states. On this setup they are a promising research direction, not a finished clinical detector. The figures and saliency views are the parts I would iterate on next—making the temporal story real before chasing another point of accuracy.