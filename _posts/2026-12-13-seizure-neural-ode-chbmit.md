---
title: "Learning Seizure Dynamics with Neural ODEs on Scalp EEG"
date: 2026-12-13
tags: [eeg, neural-ode, chb-mit, seizures, deep-learning]
author: Amlan Deep Mohapatra
excerpt: "Seizures on scalp EEG unfold over time—rhythms and cross-channel synchrony shift within a short window. I used a latent Neural ODE because it encodes the clip, evolves that summary along a learned flow, and classifies from how the state starts and finishes, instead of one static fingerprint. I report CHB-MIT results on held-out patients (~81% baseline window accuracy) and what that score actually means."
---

## What is a Neural ODE—and why try it on seizures?

### Standard layers: discrete steps

A familiar feed-forward network applies one layer after another. If \\(h_\ell\\) is the hidden vector at layer \\(\ell\\), a typical block looks like

<div class="math-display">
\[
h_{\ell+1} = \sigma\bigl(W_\ell h_\ell + b_\ell\bigr)
\]
</div>

You choose a **fixed depth** (how many \\(\ell\\) steps) and map input → output through that chain. Each layer is a separate jump in representation space.

### Neural ODE block: one learned “velocity” instead of many jumps

A **Neural Ordinary Differential Equation (Neural ODE)** [1](#ref-1) replaces a *stack* of similar transformations with a **continuous path**. You still start from an input, but first an **encoder** maps your data to a small latent vector \\(z_0\\) (a compressed summary). Then you define how that summary should **change smoothly** with a neural network \\(f_\theta\\) that plays the role of a velocity field:

<div class="math-display">
\[
\frac{dz}{dt} = f_\theta(z), \qquad z(0) = z_0
\]
</div>

Read this as: at each instant, the network says which direction and how fast \\(z\\) should move in latent space. You do not hand-design that motion; \\(f_\theta\\) is trained like any other layer. A numerical integrator (e.g. Runge–Kutta) **rolls the state forward** from \\(t = 0\\) to a chosen end time \\(t = T\\) and gives you \\(z_T = z(T)\\). That endpoint is the latent state **after** the learned flow—similar in spirit to “what you get after many hidden layers,” but defined as one ODE instead of a fixed layer count.

So inside a full classifier, the pattern is:

<div class="math-display">
\[
z_0 = \phi_{\mathrm{enc}}(x), \quad z_1 = z(1)\ \text{from}\ \frac{dz}{dt}=f_\theta(z),\quad p = \sigma\!\left(w^\top [z_0;\, z_1] + b\right)
\]
</div>

Here \\(x\\) is the EEG window, \\([z_0;\, z_1]\\) concatenates the start and end of the trajectory, and \\(p\\) is the seizure probability. The ODE is **one block in the middle** of an otherwise ordinary network: encoder → flow → readout. Gradients back-propagate through the integrator during training (adjoint methods [1](#ref-1) make that practical).

### Why I chose Neural ODEs to map seizures on EEG

**Seizures are temporal events.** On scalp EEG they are not one spike at a single sample; rhythms change, energy builds, and channels often become more coupled over hundreds of milliseconds to seconds—closer to a **trajectory** than a postcard image.

| Typical window classifier | Latent Neural ODE in this post |
|---------------------------|--------------------------------|
| Encode window → one vector → score | Encode → **flow** in latent space → score from **start and end** of the flow |
| “What does this snippet look like?” | “Where does the summary **start**, and where does the learned dynamics **take** it?” |
| Depth = count of discrete layers | Depth = integration of \\(dz/dt = f_\theta(z)\\) over an internal time span |

I did not pick an ODE for novelty alone. Epilepsy monitoring cares about **when** brain activity departs from baseline and **how** that departure evolves across the montage. A latent ODE is a deliberate middle ground: still trainable end-to-end like any network, but the readout sees a **path** \\(z_0 \rightarrow z_1\\) induced by \\(f_\theta\\), so seizure vs non-seizure can differ in **dynamics of the summary**, not only in its initial coordinates. That is the mapping I wanted to test—brain seizure behavior as motion in a compressed state space—before trusting headline accuracy on CHB-MIT [2](#ref-2).

The math above shows **where** that block sits inside a normal classifier (encoder → ODE → readout). The rest of the post covers data, the ~**81%** baseline on held-out patients, tuning (which did not improve the practical test picture), and explainability plots from the default model.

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

**CHB-MIT** [2](#ref-2), [3](#ref-3), [7](#ref-7) (PhysioNet) is a classic public corpus: long scalp EEG from pediatric cases with intractable seizures, with seizure intervals listed in summary files.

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
2. **Latent flow (Neural ODE)** [1](#ref-1) — Starting from that summary, a second network defines how the latent state should change smoothly over a fixed internal time span. An integrator (I used `torchdiffeq` [4](#ref-4)) walks the state forward; you keep the **starting** and **ending** summaries.
3. **Decide** — A simple linear layer looks at both endpoints together and produces a single logit (raw score) for seizure vs non-seizure.
4. **Train with balance in mind** — Training batches oversample seizure windows so the model actually sees positives often enough. Validation and test use the **real** tiny seizure rate. I pick checkpoints by **balanced accuracy** on validation (treating both classes fairly) rather than raw accuracy alone.

**Honest caveat:** In this setup the EEG window is fully observed before the ODE runs, and the ODE only evolves in a short **abstract** time—not second-by-second through the 512 samples. So the ODE is best read as a **dynamics-flavored** way to transform the latent summary, not as a full continuous-time model of every EEG sample. A deeper plain network might do something similar; I still found the ODE useful as a research framing and for the trajectory start/end readout.

---

## Results: ~81% on patients the model never saw

The headline number I care about is the **baseline** model trained with default settings and early stopping on validation balanced accuracy. Test evaluation uses **three held-out children** the network never trained on: about **413k** two-second windows, only **313** labeled seizure.

### Baseline test metrics (main result)

| Metric | Value |
|--------|-------|
| **Accuracy** | **80.8%** |
| Balanced accuracy | 62.0% |
| Recall (seizures caught) | 43.1% — 135 of 313 |
| Precision | 0.17% |

Window-level confusion at threshold 0.5: true negatives 333,360; false positives 79,211; false negatives 178; true positives 135.

**What ~81% means here.** Most windows are normal, so a high accuracy score is easy to achieve and hard to interpret. This model is **not** “81% good at finding seizures.” It is roughly **81% good at not mislabeling random background** while still catching **less than half** of seizure windows at the default threshold. Balanced accuracy (62%) is the fairer single number for the two classes; recall and the confusion counts tell you the clinical gap: many missed seizures and tens of thousands of false alarms if you scored every 2 s independently.

Still, on **new pediatric patients**, the latent ODE classifier beats chance (balanced accuracy well above 50%, non-zero recall) without memorizing training subjects—that is the substantive takeaway from the default run.

### How to read the baseline without fooling yourself

- A model that **always** says “normal” gets ~99.9% accuracy and **0%** recall. The **80.8%** headline must be read next to recall and false positives.
- At 0.5 threshold, **precision is essentially zero** because seizures are one in thousands of windows—not because the network never fires, but because almost every positive call is wrong.
- A real monitoring story needs threshold sweeps, **alarms per hour**, and **event-level** detection (did we catch the seizure period?), not window accuracy alone.

The baseline is **research-grade screening**, not something I would ship bedside as-is—but it is the configuration I would cite when discussing what this architecture learned on CHB-MIT.

### Hyperparameter tuning (secondary)

I also ran a **12-trial random search** (short screens per trial, not full passes over the million-window train set) and retrained with the best validation config. On **validation**, balanced accuracy looked better for that tuned run—see the curve below.

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/tuned_val_curves.png" alt="Validation accuracy and balanced accuracy across epochs for tuned run" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Tuned configuration during training on validation patients only. Balanced accuracy peaks around epoch 8—the checkpoint I would have picked from validation alone.</p>

On the **same held-out test patients**, tuning did **not** deliver a clearly better model in the metrics that matter alongside headline accuracy:

| Metric | Baseline (focus) | After tuning |
|--------|------------------|--------------|
| Accuracy | **80.8%** | 65.9% ↓ |
| Balanced accuracy | 62.0% | 67.5% ↑ |
| Recall | 43.1% | 69.0% ↑ |
| Precision | 0.17% | 0.15% ↓ |

Tuning **raised balanced accuracy** and recall by pushing the model to call more windows “seizure,” but **overall accuracy fell sharply**, **precision did not improve**, and false positives jumped from ~79k to ~141k on the same test split. So validation balanced accuracy was a misleading guide: it suggested progress, yet the tuned checkpoint is **worse** if you care about the usual accuracy figure and no better on precision for this rare-event setup.

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/test_metrics_comparison.png" alt="Bar chart comparing baseline and tuned test metrics" class="img-wide" loading="lazy">
</p>

<p class="figure-caption">Test patients only. The baseline (default) run is the one that reaches ~81% accuracy; tuning trades that away for higher balanced accuracy and recall without fixing precision.</p>

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/confusion_comparison.png" alt="Confusion matrix counts baseline vs tuned" class="img-wide" loading="lazy">
</p>

<p class="figure-caption">Same test split: tuning finds more true seizures but floods the stream with false alarms. That is why the rest of this post—including explainability—stays anchored on the **baseline** model.</p>

---

## Explainability: what drove the score? (baseline model)

To debug **baseline** predictions I plotted:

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
4. **Quick tuning** — It lifted validation balanced accuracy but **did not** improve test accuracy or precision; it mostly shifted the FP/FN tradeoff in a harsher direction.

---

## What I would try next

- **Better evaluation:** recall at a fixed false-alarm rate per hour, precision–recall curves, and patient-level “did we detect the event?” scoring.
- **Temporal decoding:** smooth scores over time before alarming instead of independent 2 s decisions.
- **Strong baselines:** plain MLP on the same windows, encoder-only vs encoder-plus-ODE-endpoint, and modern sequence models on the same splits.
- **Richer dynamics:** longer latent integration, forecasting heads, or pre-ictal prediction if labels allow.
- **Training at scale:** full-epoch hyperparameter search, focal or reweighted losses, and per-patient normalization.

---

## Closing thought

The result I would lead with is the **baseline latent Neural ODE** on **patient-disjoint CHB-MIT** test data: about **81% window accuracy** on three unseen children, **62% balanced accuracy**, and **43% recall** at threshold 0.5—with the caveat that accuracy is inflated by rarity and precision is still effectively zero at that threshold. I did hyperparameter tuning; it **improved balanced accuracy on validation and test** but **did not** give a better practical profile on test (lower accuracy, similar or worse precision, far more false positives). For this project, the default-trained model is the honest reference point.

Neural ODEs are a compelling language for **evolving** brain states. On this setup they are a promising research direction, not a finished clinical detector. The saliency figures above are from that baseline run—the place I would keep iterating before chasing another tuning pass. My earlier biosignal work on time–frequency deep learning for EMG [5](#ref-5), [6](#ref-6) informed how I think about multichannel physiology data, even though this EEG experiment is a separate codebase and evaluation.

## References

<ol class="references">
  <li id="ref-1">R. T. Q. Chen, Y. Rubanova, J. Bettencourt, and D. K. Duvenaud, “Neural Ordinary Differential Equations,” in <em>Advances in Neural Information Processing Systems</em> (NeurIPS), vol. 31, 2018. <a href="https://papers.nips.cc/paper/7892-neural-ordinary-differential-equations">https://papers.nips.cc/paper/7892-neural-ordinary-differential-equations</a></li>
  <li id="ref-2">J. Guttag, “CHB-MIT Scalp EEG Database,” version 1.0.0, PhysioNet, 2010. <a href="https://doi.org/10.13026/C2K01R">https://doi.org/10.13026/C2K01R</a></li>
  <li id="ref-3">A. Shoeb, <em>Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment</em>, Ph.D. dissertation, Massachusetts Institute of Technology, 2009. <a href="https://hdl.handle.net/1721.1/54669">https://hdl.handle.net/1721.1/54669</a></li>
  <li id="ref-4">Y. Rubanova, R. T. Q. Chen, and D. K. Duvenaud, “torchdiffeq,” 2018–2024. <a href="https://github.com/rtqichen/torchdiffeq">https://github.com/rtqichen/torchdiffeq</a></li>
  <li id="ref-5">A. D. Mohapatra, A. Aggarwal, and R. K. Tripathy, “Automated Recognition of Hand Gestures From Multichannel EMG Sensor Data Using Time-Frequency Domain Deep Learning for IoT Applications,” <em>IEEE Sensors Letters</em>, 2024. <a href="https://www.researchgate.net/publication/380465829_Automated_Recognition_of_Hand_Gestures_From_Multichannel_EMG_Sensor_Data_Using_Time-Frequency_Domain_Deep_Learning_for_IoT_Applications">ResearchGate</a></li>
  <li id="ref-6">A. D. Mohapatra, A. Aggarwal, and R. K. Tripathy, “An IoT-enabled Time Frequency Domain Deep Representation Learning Method for Detection of ALS using EMG Sensor Data,” in <em>Proc. 23rd IEEE India Council Int. Conf. (INDICON)</em>, 2026.</li>
  <li id="ref-7">A. Shoeb and J. Guttag, “Application of Machine Learning To Epileptic Seizure Detection,” in <em>Proc. 27th Int. Conf. Machine Learning (ICML)</em>, Haifa, Israel, 2010.</li>
</ol>