---
title: "Learning Seizure Dynamics with Neural ODEs on Scalp EEG"
date: 2026-12-13
tags: [eeg, neural-ode, chb-mit, seizures, deep-learning]
author: Amlan Deep Mohapatra
excerpt: "Seizures on scalp EEG unfold over time; rhythms and cross-channel synchrony shift within a short window. I used a latent Neural ODE because it encodes the clip, evolves that summary along a learned flow, and classifies from how the state starts and finishes, instead of one static fingerprint. I report CHB-MIT results on held-out patients (~92% baseline window accuracy with 256 hidden units) and what that score actually means."
---

## What is a Neural ODE, and why try it on seizures?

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

Read this as: at each instant, the network says which direction and how fast \\(z\\) should move in latent space. You do not hand-design that motion; \\(f_\theta\\) is trained like any other layer. A numerical integrator (e.g. Runge–Kutta) **rolls the state forward** from \\(t = 0\\) to a chosen end time \\(t = T\\) and gives you \\(z_T = z(T)\\). That endpoint is the latent state **after** the learned flow, similar in spirit to “what you get after many hidden layers,” but defined as one ODE instead of a fixed layer count.

So inside a full classifier, the pattern is:

<div class="math-display">
\[
z_0 = \phi_{\mathrm{enc}}(x), \quad z_1 = z(1)\ \text{from}\ \frac{dz}{dt}=f_\theta(z),\quad p = \sigma\!\left(w^\top [z_0;\, z_1] + b\right)
\]
</div>

Here \\(x\\) is the EEG window, \\([z_0;\, z_1]\\) concatenates the start and end of the trajectory, and \\(p\\) is the seizure probability. The ODE is **one block in the middle** of an otherwise ordinary network: encoder → flow → readout. Gradients back-propagate through the integrator during training (adjoint methods [1](#ref-1) make that practical).

### Why I chose Neural ODEs to map seizures on EEG

**Seizures are temporal events.** On scalp EEG they are not one spike at a single sample; rhythms change, energy builds, and channels often become more coupled over hundreds of milliseconds to seconds, closer to a **trajectory** than a postcard image.

| Typical window classifier | Latent Neural ODE in this post |
|---------------------------|--------------------------------|
| Encode window → one vector → score | Encode → **flow** in latent space → score from **start and end** of the flow |
| “What does this snippet look like?” | “Where does the summary **start**, and where does the learned dynamics **take** it?” |
| Depth = count of discrete layers | Depth = integration of \\(dz/dt = f_\theta(z)\\) over an internal time span |

I did not pick an ODE for novelty alone. Epilepsy monitoring cares about **when** brain activity departs from baseline and **how** that departure evolves across the montage. A latent ODE is a deliberate middle ground: still trainable end-to-end like any network, but the readout sees a **path** \\(z_0 \rightarrow z_1\\) induced by \\(f_\theta\\), so seizure vs non-seizure can differ in **dynamics of the summary**, not only in its initial coordinates. That is the mapping I wanted to test (brain seizure behavior as motion in a compressed state space) before trusting headline accuracy on CHB-MIT [2](#ref-2).

The math above shows **where** that block sits inside a normal classifier (encoder → ODE → readout). The rest of the post covers data, the ~**92%** baseline on held-out patients (256 hidden units in the encoder/ODE stack), tuning (which did not beat that baseline on the metrics I care about), and explainability plots from that run.

---

## The problem in simple terms

**Goal:** Look at a short piece of multichannel scalp EEG and say whether it overlaps a seizure that clinicians marked in the record.

**What goes in:** Two seconds of EEG from 23 bipolar scalp channels, sampled at 256 Hz. Each channel is normalized within the window so amplitudes are comparable.

**What comes out:** A score (seizure-like or not) for that 2 s snippet.

**Why this is genuinely hard:**

1. **Rare positives:** Seizure windows are a tiny fraction of all windows. A model that almost always says “normal” can look very accurate while catching **no** seizures.
2. **New patients:** I train on some children and test on **others** never seen during training. Real monitoring must generalize across people, not memorize one child’s quirks.
3. **Window vs alarm:** Scoring every 2 s independently creates huge false-alarm counts. Clinical monitoring cares about **events** and how often you cry wolf, not raw accuracy alone.

If seizures have a recognizable “story” in a compressed representation, an ODE that models **how that representation moves** might help. That was the motivation; the results section shows where the idea helps and where it still falls short.

### What seizure and normal windows look like

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/eeg_seizure_vs_normal.png" alt="Channel by time heatmaps for non-seizure and seizure windows" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Two-second examples from held-out test patients. Each row is a scalp channel, each column is time. Values are z-scored per channel. Seizure snippets often show stronger, more coordinated patterns across channels in parts of the window.</p>

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/scalp_activity.png" alt="Scalp maps of mean absolute z-score for normal vs seizure" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Same windows viewed on a standard 10–20 head map (nose up): average energy per channel. This shows **where** activity is stronger (not what the classifier predicted).</p>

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

---

## How the classifier works (without heavy math)

Think of the pipeline in four steps:

1. **Flatten and encode:** The 23-channel trace is turned into one long vector, then passed through a neural network that outputs a small latent vector: a compressed “summary” of the window.
2. **Latent flow (Neural ODE)** [1](#ref-1): Starting from that summary, a second network defines how the latent state should change smoothly over a fixed internal time span. An integrator (I used `torchdiffeq` [4](#ref-4)) walks the state forward; you keep the **starting** and **ending** summaries.
3. **Decide:** A simple linear layer looks at both endpoints together and produces a single logit (raw score) for seizure vs non-seizure.
4. **Train with balance in mind:** Training batches oversample seizure windows so the model actually sees positives often enough. Validation and test use the **real** tiny seizure rate. I pick checkpoints by **balanced accuracy** on validation (treating both classes fairly) rather than raw accuracy alone.

The **baseline results below** use **256 hidden units** in the encoder and ODE MLP blocks (wider than my first default run). That width is the configuration I treat as the reference checkpoint unless noted otherwise.

**Honest caveat:** In this setup the EEG window is fully observed before the ODE runs, and the ODE only evolves in a short **abstract** time (not second-by-second through the 512 samples). So the ODE is best read as a **dynamics-flavored** way to transform the latent summary, not as a full continuous-time model of every EEG sample. A deeper plain network might do something similar; I still found the ODE useful as a research framing and for the trajectory start/end readout.

---

## Results: ~92% on patients the model never saw

The headline number I care about is the **baseline** model with **256 hidden units** in the encoder/ODE blocks, trained with early stopping on validation balanced accuracy. Test evaluation uses **three held-out children** the network never trained on: about **413k** two-second windows, only **313** labeled seizure.

### Baseline test metrics (main result)

| Metric | Value |
|--------|-------|
| **Accuracy** | **92.32%** |
| Balanced accuracy | 64.71% |
| Recall (seizures caught) | 44.37% (~139 of 313) |
| Precision | 0.22% |

All values at decision threshold **0.5** on the same patient-disjoint test split.

**What ~92% means here.** Accuracy jumped versus a narrower default run, but most windows are still normal, so the headline rate is **not** “92% seizure detection.” Balanced accuracy (**64.71%**) stays only modestly above chance when both classes are weighted fairly. **Recall (44.37%)** still means **more than half** of seizure windows are missed at 0.5. **Precision (0.22%)** is slightly better than before yet still tiny: almost every positive alarm is background. The useful read is the pair **(recall, precision / alarm load)**, not accuracy alone.

Still, on **new pediatric patients**, the wider latent ODE classifier beats chance without memorizing training subjects. That is the substantive takeaway from this baseline.

### How to read the baseline without fooling yourself

- A model that **always** says “normal” gets ~99.9% accuracy and **0%** recall. The **92.32%** headline must be read next to recall, balanced accuracy, and precision.
- At 0.5 threshold, **precision is essentially zero** because seizures are one in thousands of windows (not because the network never fires, but because almost every positive call is wrong).
- A real monitoring story needs threshold sweeps, **alarms per hour**, and **event-level** detection (did we catch the seizure period?), not window accuracy alone.

The baseline is **research-grade screening**, not something I would ship bedside as-is, but it is the configuration I would cite when discussing what this architecture learned on CHB-MIT.

### Hyperparameter tuning (secondary)

I also ran a **12-trial random search** (short screens per trial, not full passes over the million-window train set) and retrained with the best validation config. On **validation**, balanced accuracy looked better for that tuned run (see the curve below).

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/tuned_val_curves.png" alt="Validation accuracy and balanced accuracy across epochs for tuned run" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Tuned configuration during training on validation patients only. Balanced accuracy peaks around epoch 8 (the checkpoint I would have picked from validation alone).</p>

On the **same held-out test patients**, tuning did **not** deliver a clearly better model in the metrics that matter alongside headline accuracy:

| Metric | Baseline (256 hidden) | After tuning |
|--------|----------------------|--------------|
| Accuracy | **92.32%** | 65.9% ↓ |
| Balanced accuracy | 64.71% | 67.5% ↑ |
| Recall | 44.37% | 69.0% ↑ |
| Precision | 0.22% | 0.15% ↓ |

Compared with this **256-wide baseline**, the older **tuned-search checkpoint** still **wins on balanced accuracy and recall** but **loses badly on accuracy and precision**. Tuning pushes the model to call more windows “seizure”; that pattern helped sensitivity in the earlier narrow-default setup and still does relative to accuracy, but it does **not** beat the wider baseline on the headline accuracy figure or on precision. Validation balanced accuracy alone remains a misleading guide for picking a rare-event model.

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/test_metrics_comparison.png" alt="Bar chart comparing baseline and tuned test metrics" class="img-wide" loading="lazy">
</p>

<p class="figure-caption">Test patients only. **256-hidden baseline** reaches ~92% accuracy; the separate tuned-search run trades accuracy and precision for higher balanced accuracy and recall.</p>

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/confusion_comparison.png" alt="Confusion matrix counts baseline vs tuned" class="img-wide" loading="lazy">
</p>

<p class="figure-caption">Same test split: tuning finds more true seizures but floods the stream with false alarms. That is why the rest of this post, including explainability, stays anchored on the **baseline** model.</p>

---

## Explainability: what drove the score? (baseline model)

To debug **baseline** predictions I plotted:

- **Heatmaps** of the input (channel vs time).
- **Saliency:** which samples and channels most increased the seizure score (via input gradients).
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

<p class="figure-caption">**False negative:** a labeled seizure the model missed (useful for asking what looked “normal” to the network).</p>

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/scalp_saliency_fn.png" alt="Scalp saliency for false negative" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Missed seizure with scalp view of saliency; compare with the true positive case to see different sensitivity patterns.</p>

---

## Why the method only partly “works”

1. **Wrong headline metric:** Window accuracy with almost no positives is a trap; recall, precision, and alarm rate matter more for seizures.
2. **Shallow use of the ODE:** One latent journey after seeing the whole window limits how “continuous” the story really is.
3. **No explicit spatial structure:** The trunk treats EEG as one long vector; dedicated time–space models (convolutional or graph-based) might capture scalp layout better.
4. **Quick tuning:** It lifted validation balanced accuracy but **did not** improve test accuracy or precision; it mostly shifted the FP/FN tradeoff in a harsher direction.

---

## What I would try next

- **Better evaluation:** recall at a fixed false-alarm rate per hour, precision–recall curves, and patient-level “did we detect the event?” scoring.
- **Temporal decoding:** smooth scores over time before alarming instead of independent 2 s decisions.
- **Strong baselines:** plain MLP on the same windows, encoder-only vs encoder-plus-ODE-endpoint, and modern sequence models on the same splits.
- **Richer dynamics:** longer latent integration, forecasting heads, or pre-ictal prediction if labels allow.
- **Training at scale:** full-epoch hyperparameter search, focal or reweighted losses, and per-patient normalization.

---

## Closing thought

The result I would lead with is the **256-hidden baseline latent Neural ODE** on **patient-disjoint CHB-MIT** test data: **92.32% window accuracy** on three unseen children, **64.71% balanced accuracy**, **44.37% recall**, and **0.22% precision** at threshold 0.5 (with the caveat that accuracy is inflated by rarity and precision is still effectively zero for deployment). A separate hyperparameter-tuning run **edges balanced accuracy and recall** but **does not** beat this baseline on accuracy or precision. For this project, the **256-wide** checkpoint is the honest reference point.

Neural ODEs are a compelling language for **evolving** brain states. On this setup they are a promising research direction, not a finished clinical detector. The saliency figures above are from that baseline run, the place I would keep iterating before chasing another tuning pass. My earlier biosignal work on time–frequency deep learning for EMG [5](#ref-5), [6](#ref-6) informed how I think about multichannel physiology data, even though this EEG experiment is a separate codebase and evaluation.

## References

<ol class="references">
  <li id="ref-1">R. T. Q. Chen, Y. Rubanova, J. Bettencourt, and D. K. Duvenaud, “Neural Ordinary Differential Equations,” in <em>Advances in Neural Information Processing Systems</em> (NeurIPS), vol. 31, 2018. <a href="https://papers.nips.cc/paper/7892-neural-ordinary-differential-equations">https://papers.nips.cc/paper/7892-neural-ordinary-differential-equations</a></li>
  <li id="ref-2">J. Guttag, “CHB-MIT Scalp EEG Database,” version 1.0.0, PhysioNet, 2010. <a href="https://doi.org/10.13026/C2K01R">https://doi.org/10.13026/C2K01R</a></li>
  <li id="ref-3">A. Shoeb, <em>Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment</em>, Ph.D. dissertation, Massachusetts Institute of Technology, 2009. <a href="https://hdl.handle.net/1721.1/54669">https://hdl.handle.net/1721.1/54669</a></li>
  <li id="ref-4">Y. Rubanova, R. T. Q. Chen, and D. K. Duvenaud, “torchdiffeq,” 2018 to 2024. <a href="https://github.com/rtqichen/torchdiffeq">https://github.com/rtqichen/torchdiffeq</a></li>
  <li id="ref-5">A. D. Mohapatra, A. Aggarwal, and R. K. Tripathy, “Automated Recognition of Hand Gestures From Multichannel EMG Sensor Data Using Time-Frequency Domain Deep Learning for IoT Applications,” <em>IEEE Sensors Letters</em>, 2024. <a href="https://www.researchgate.net/publication/380465829_Automated_Recognition_of_Hand_Gestures_From_Multichannel_EMG_Sensor_Data_Using_Time-Frequency_Domain_Deep_Learning_for_IoT_Applications">ResearchGate</a></li>
  <li id="ref-6">A. D. Mohapatra, A. Aggarwal, and R. K. Tripathy, “An IoT-enabled Time Frequency Domain Deep Representation Learning Method for Detection of ALS using EMG Sensor Data,” in <em>Proc. 23rd IEEE India Council Int. Conf. (INDICON)</em>, 2026.</li>
  <li id="ref-7">A. Shoeb and J. Guttag, “Application of Machine Learning To Epileptic Seizure Detection,” in <em>Proc. 27th Int. Conf. Machine Learning (ICML)</em>, Haifa, Israel, 2010.</li>
</ol>