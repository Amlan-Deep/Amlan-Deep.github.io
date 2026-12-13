---
title: "Learning Seizure Dynamics with Neural ODEs on Scalp EEG"
date: 2026-12-13
tags: [eeg, neural-ode, chb-mit, seizures, deep-learning]
author: Amlan Deep Mohapatra
excerpt: "A full CHB-MIT pipeline, what a latent Neural ODE does in this setup, and why 81% test accuracy is not the headline."
---

Epileptic seizures are not just “a shape on a trace”—they are events that unfold over time. That makes them a natural fit for **Neural Ordinary Differential Equations (Neural ODEs)**: models that treat hidden state as something that **flows** continuously rather than jumping through discrete layers only.

We built an end-to-end research pipeline on the public **CHB-MIT** pediatric scalp EEG corpus: patient-disjoint splits, memmap-scale training on ~1.77M windows, a latent ODE classifier, hyperparameter search, and explainability plots (heatmaps, gradient saliency, scalp topomaps). This post walks through the problem, the math, the engineering path, the results (baseline and tuned), and what we would do next—including when the ODE is doing real work versus acting like an extra MLP.

## The problem, plainly

**Goal:** Given a short multichannel EEG segment, predict whether it overlaps an expert-annotated seizure.

- **Input:** 2 seconds of 23 bipolar scalp channels at 256 Hz (512 samples per channel). Each channel is z-scored within the window.  
- **Label:** \\(y \in \{0,1\}\\) (non-seizure / seizure) if the window intersects a marked seizure interval.

**Why it is hard:**

1. **Extreme imbalance** — Seizure windows are far below 1% of all windows. Majority-class accuracy can look excellent while catching no seizures.  
2. **Patient shift** — We hold out entire children, not random clips from the same child. Generalization is across **subjects**.  
3. **Evaluation semantics** — Independent 2 s decisions inflate false-alarm counts; monitoring cares about **events** and alarm rates, not raw accuracy alone.

If seizures correspond to characteristic latent trajectories, an ODE on a compressed state might encode “how brain mode evolves” inside the snippet better than a single static embedding—that was the scientific hook.

## Data: CHB-MIT and our split

We use **CHB-MIT Scalp EEG** (PhysioNet): long recordings from 24 pediatric cases, seizure times from summary files.

| Item | Choice |
|------|--------|
| Windowing | 4 s annotation grid, 2 s stride; model uses 2 s context |
| Channels | Up to 23 EEG derivations (non-EEG dropped) |
| Split | By patient: **17 train / 4 val / 3 test** |
| Scale | ~1.08M train, 278k val, 413k test windows; ~500–600 seizure windows per train/val, ~313 in test |

All metrics on the held-out three patients are what matter for “new child” generalization.

### What the windows look like

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/eeg_seizure_vs_normal.png" alt="Channel by time heatmaps for non-seizure and seizure windows" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Two-second windows from the held-out test set, z-scored per channel (bipolar 10–20 montage). Rows are channels, columns are time. Seizure windows often show stronger, more synchronized structure across channels in parts of the snippet. (Pipeline-style visualization; replace with your checkpoint exports when hosting from <code>visualize_seizure_explain.py</code>.)</p>

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/scalp_activity.png" alt="Scalp maps of mean absolute z-score for normal vs seizure" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Mean |z-score| per channel interpolated on a top-down 10–20 head (nose up). Illustrates spatial spread of energy in the same windows—not model predictions.</p>

## Model: latent Neural ODE classifier

**High-level map:**

```
EEG x (23 × 512) → flatten + encoder → z₀ ∈ R^d
  → ODE: dz/dt = f_θ(z) on t ∈ [0,1] → z₁
  → concat [z₀; z₁] → logit → σ(logit)
```

### Encoder

\\(u = \mathrm{vec}(\tilde{x}) \in \mathbb{R}^{23 \times 512}\\). An MLP gives \\(z_0 = \phi_{\mathrm{enc}}(u) \in \mathbb{R}^d\\) (e.g. \\(d=48\\) or \\(64\\)).

### Neural ODE (autonomous field)

<div class="math-display">
\[
\frac{dz}{dt} = f_\theta(z), \quad z(0) = z_0
\]
</div>

\\(f_\theta\\) is a small MLP. We integrate with **RK4** (`torchdiffeq`) from \\(t=0\\) to \\(t=1\\) and take \\(z_1 = z(1)\\). Note: this \\(t\\) is **normalized** over a single latent evolution block—not literal seconds of EEG sample index.

### Classifier head

<div class="math-display">
\[
\ell = w^\top [z_0; z_1] + b, \quad p = \sigma(\ell)
\]
</div>

Training uses **weighted random sampling** (~50/50 seizure/non-seizure batches) and `BCEWithLogitsLoss` with positive weight \\(n_{\mathrm{neg}}/n_{\mathrm{pos}}\\). Validation and test keep **natural prevalence**. Checkpoints are chosen by validation **balanced accuracy** with early stopping.

**A question readers should ask:** why integrate? \\(z_1\\) is an endpoint of a **flow**, not an arbitrary \\(g(z_0)\\) unless the flow collapses. In this project, with one interval \\([0,1]\\) after encoding the full window, the ODE block is close to one nonlinear hop \\(z_0 \mapsto z_1\\). A deeper MLP on \\(z_0\\) could approximate something similar. We report results as a **dynamics-flavored latent classifier**, not as proof that continuous-time modeling is strictly necessary at this scale.

## Pipeline engineering

| Script | Role |
|--------|------|
| `build_chbmit_splits.py` | Parse seizures, slide windows, assign patients to train/val/test |
| `materialize_seizure_windows.py` | Read each EDF once; write float16 contexts and uint8 labels to **memmaps** |
| `tune_seizure_ode.py` | Random search (optional); writes `best_hparams.json` |
| `train_seizure_classifier_full.py` | Full train/val/test, checkpoint, `metrics.json` |
| `visualize_seizure_explain.py` | Heatmaps, input-gradient saliency, 10–20 scalp topomaps |

Reproducible systems work: the ODE is a small fraction of compute; **I/O and split discipline** dominate whether you can train at full scale.

## Hyperparameters: baseline vs tuned

| | Baseline | Tuned |
|---|----------|-------|
| Selection | Defaults | 12-trial screen → full train |
| \\(d\\) / encoder / ODE width | 64 / 128 / 128 | 48 / 256 / 64 |
| lr, batch | 1e-3, 64 | 3e-3, 128 (+ weight decay 1e-4) |
| Train budget | Up to 30 epochs (stopped 19, best 14) | 10 epochs, best 8 |

Tuning used a **fast screen** (400 batches per trial), not a full epoch over 1M windows—good for ranking configs, not a guarantee of global optimum.

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/tuned_val_curves.png" alt="Validation accuracy and balanced accuracy across epochs for tuned run" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Tuned run: validation accuracy and balanced accuracy per epoch; checkpoint at epoch 8 (best val balanced accuracy).</p>

## Results

### Baseline (default hyperparameters)

Test (413k windows, 313 seizures, prevalence ≈ 0.076%):

| Metric | Value |
|--------|-------|
| Accuracy | 80.8% |
| Balanced accuracy | 62.0% |
| Recall | 43.1% (135 / 313) |
| Precision | 0.17% |

Confusion (TN, FP, FN, TP): (333360, 79211, 178, 135).

### Tuned hyperparameters

| Metric | Value |
|--------|-------|
| Accuracy | 65.9% |
| Balanced accuracy | 67.5% |
| Recall | 69.0% (216 / 313) |
| Precision | 0.15% |

Confusion: (271891, 140680, 97, 216).

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/test_metrics_comparison.png" alt="Bar chart comparing baseline and tuned test metrics" class="img-wide" loading="lazy">
</p>

<p class="figure-caption">Held-out test on three patients. Tuned hyperparameters raise balanced accuracy and recall at the cost of lower raw accuracy and many more false positives. Precision and F1 are tiny at threshold 0.5 because positives are extremely rare.</p>

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/confusion_comparison.png" alt="Confusion matrix counts baseline vs tuned" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Window-level confusion on the same test split (log scale for counts). Tuned detects more seizures (TP 216 vs 135) but triggers far more false alarms (FP 140,680 vs 79,211).</p>

### How to read this without fooling yourself

- Always predict non-seizure → ~99.9% accuracy and **0% recall**.  
- Baseline trades sensitivity for fewer false positives.  
- Tuned pushes toward catching seizures (+57 TP, −81 FN) at the cost of accuracy and alarm floods.  
- Precision is tiny for both at threshold 0.5. You need **threshold sweeps**, alarms per hour, or **event-level** detection for a monitoring story.

The ODE classifier **learns signal** (balanced accuracy above chance, recall above zero on unseen patients) but is **not deployment-ready**—this is rare-event screening with a dynamics-shaped latent head.

## Explainability

We visualize:

- Channel×time **heatmaps** (z-scored bipolar montage).  
- **Saliency** \\(\lvert \partial \ell / \partial x \rvert\\) over channels and time—what pushed the logit (not classic Grad-CAM on conv maps).  
- **Scalp topomaps** by placing bipolar pairs on a 10–20 layout.

These are hypothesis and debugging tools, not clinical localization without external validation.

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/scalp_saliency_tp.png" alt="Saliency heatmap and scalp projection for a true positive" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Baseline Neural ODE, **true positive** test window: input-gradient saliency over channel×time (cyan = peak time), with scalp projection at peak and window average.</p>

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/saliency_tp.png" alt="Full saliency heatmap for true positive" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Same TP: saliency heatmap with peak time marked.</p>

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/saliency_fn.png" alt="Saliency for false negative" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">**False negative:** annotated seizure but score below threshold—useful for error analysis.</p>

<p class="figure-wrap">
  <img src="/assets/images/seizure-ode-blog/scalp_saliency_fn.png" alt="Scalp saliency for false negative" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">FN with scalp projection of saliency—contrast with the TP case when discussing missed detections.</p>

## Why this method is only partially “working”

1. **Objective mismatch** — Window accuracy under natural prevalence ≠ detect seizures on new patients without crying wolf.  
2. **Thin ODE** — One latent step after a massive linear encoder limits the continuous-time story.  
3. **Flat spatial treatment** — EEG is a long vector; explicit spatial/temporal CNN or graph structure is unused in the trunk.  
4. **Quick tuning** — Short-epoch search shifts FP/FN tradeoff without fixing precision at scale.

## Directions we would pursue next

- **Evaluation:** operational targets (recall at X false alarms per hour), PR-AUC, patient-level event detection, threshold curves on validation only.  
- **Decoding over time:** temporal smoothing before alarming; scores per minute.  
- **Baselines:** MLP on flattened EEG; \\(z_0\\) only vs \\([z_0; z_1]\\); CNN-LSTM/Transformer on the same memmaps.  
- **Richer ODE use:** longer latent integration; optional forecast head; pre-ictal prediction.  
- **Training:** full-epoch tuning, focal losses, GPU scale, per-patient normalization.

## Conclusion

We combined **patient-disjoint CHB-MIT** evaluation, **memmap-scale** training, and a **latent Neural ODE** seizure classifier with interpretability overlays. Mathematically: encode → flow in \\(\mathbb{R}^d\\) → linear readout on \\((z_0, z_1)\\). Engineering-wise: the pipeline is the reusable artifact.

Baseline reaches ~**81%** test accuracy but misses most seizures at 0.5 threshold; tuned improves **balanced accuracy** and **recall** under a false-alarm-heavy regime. That is the expected face of rare-event EEG screening—not a contradiction.

**Artifacts:** checkpoints and `metrics.json` under `seizure-clf-full/` (baseline) and `seizure-clf-full-tuned/` (tuned); code in the project repo (`chbmit/model.py`, `train_seizure_classifier_full.py`, `tune_seizure_ode.py`). Swap the figures above for PNGs from `visualize_seizure_explain.py` when you host from your machine.