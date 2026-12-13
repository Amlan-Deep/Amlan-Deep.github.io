---
title: "ALS detection from EMG (IEEE INDICON 2026)"
description: IoT-ready TFDDRL—wavelet synchrosqueezing time–frequency images and deep transfer learning for ALS vs healthy EMG (EMGLAB).
status: completed
tech: EMG, WSST, XceptionNet, IoT, Streamlit
order: 20
---

## What this is

**Amyotrophic lateral sclerosis (ALS)** is a neurodegenerative disease that damages motor neurons, which leads to progressive muscle weakness and paralysis. Clinicians often use **EMG (electromyography)**—recordings of electrical muscle activity—to spot abnormal firing patterns that differ between healthy people and people with ALS.

This work, accepted at **IEEE INDICON 2026** [1](#ref-1), asks: **can we automatically flag ALS from a short EMG segment by turning it into a sharp time–frequency image and classifying that image with deep learning?** We built **TFDDRL** (time–frequency domain deep representation learning): **wavelet synchrosqueezing (WSST)** [3](#ref-3) for the image, plus a **transfer-learning CNN** (best: frozen **XceptionNet** + dense head). We also deployed the model in a **Streamlit web app** for IoT-style upload-and-diagnose with about **0.73 s end-to-end latency** per 1 s EMG segment.

**Authors:** Archith Casheekar, Amlan Deep Mohapatra, Amit Kumar Panda, and Rajesh Kumar Tripathy (BITS Pilani Hyderabad and GCE Keonjhar).

## What the EMG looks like in ALS

Healthy muscle EMG often looks more regular. ALS-related EMG can show **irregular, fragmented bursts** and **polyphasic motor unit potentials**—brief, spiky events that are hard to catch if you only stare at the raw waveform. The paper uses the public **EMGLAB** dataset [2](#ref-2) (healthy vs ALS, 24 kHz sampling, 11 s recordings), split into **1 s segments** for training and testing with **subject-independent** splits so the model is evaluated on people it did not train on.

## What is WSST? (why not plain CWT or STFT)

**STFT** and **CWT** spread energy across many frequency bins, which can blur narrow, short-lived EMG features. **Wavelet synchrosqueezing** starts from a CWT, estimates a local instantaneous frequency, then **reassigns** energy to sharpen ridges in the time–frequency plane—useful for non-stationary EMG.

**Step 1 — CWT** of EMG segment \\(s(t)\\) with generalized Morse wavelet \\(\psi\\):

<div class="math-display">
\[
W_s(a,b)=\int_{-\infty}^{\infty} s(t)\, a^{-1/2}\,\psi\!\left(\frac{t-b}{a}\right)\,dt
\]
</div>

**Step 2 — instantaneous frequency** from the CWT phase:

<div class="math-display">
\[
\omega_s(a,b)=-i\,\big[W_s(a,b)\big]^{-1}\frac{\partial}{\partial b}W_s(a,b)
\]
</div>

**Step 3 — synchrosqueezing** (coefficients reassigned into frequency bins \\(\omega_\ell\\)):

<div class="math-display">
\[
T_s(\omega_\ell,b)=(\Delta\omega)^{-1}\!\!\sum_{a_k:\,|\omega_s(a_k,b)-\omega_\ell|\leq\Delta\omega/2}
W_s(a_k,b)\,a_k^{-3/2}(\Delta a)_k
\]
</div>

We computed WSST with **ssqueezepy**, normalized images to 8-bit, resized to **224×224×3**, and fed them to the classifier. Compared with STFT, CWT, MSST, and SET on the same segments, **WSST gave the highest accuracy** in our study.

<p class="figure-wrap">
  <img src="/assets/images/als-indicon-paper/fig2-emg-wsst-normal-als.png" alt="EMG waveforms and WSST time-frequency plots for healthy vs ALS classes" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">(a–b) Healthy EMG and its WSST image; (c–d) ALS EMG and its WSST image. Energy patterns differ clearly in the time–frequency view.</p>

## How the pipeline works

1. **Segment** each 11 s EMG recording into **1 s windows** (11 segments per recording; thousands of segments across subjects).
2. **WSST** each segment → RGB time–frequency image.
3. **Train DRL-XceptionNet** (frozen pretrained backbone + dense layers 32→128→32→sigmoid) with Adam, early stopping, subject-independent train/val/test splits.
4. **Deploy** the best checkpoint on a **cloud Streamlit app**: upload EMG → segment → WSST → predict **healthy vs ALS**, with timing breakdown (~0.38 s WSST, ~0.25 s inference per segment on average).

We also benchmarked ResNet50V2, VGG16, EfficientNet, MobileNet, Inception, attention variants, and compact Vision Transformers; **DRL-XceptionNet on WSST** led on held-out test segments.

## Where this can help

- **Faster screening support** in clinics that lack 24/7 EMG specialists (decision aid, not a replacement for physicians).
- **Remote / IoT monitoring** — wearable EMG streamed to the cloud for periodic checks.
- **Research cohorts** — consistent, automated labeling of large EMG archives.
- **Extension** to other neuromuscular conditions (the paper discusses multiclass disease classification as future work).

## How well it worked

On **subject-independent hold-out** test segments, **TFDDRL with WSST + DRL-XceptionNet** reached **96.85% accuracy**, with precision/recall/F1 around **96.8%** and Cohen’s κ ≈ **0.94**. That edged out prior EMG-based ALS methods on the same database (MFCC+KNN, EMD+LSSVM, STFT-CNN, multi-TFD CNN, etc.) in the paper’s comparison table.

| TFD method (same DRL head) | Accuracy |
|----------------------------|----------|
| **WSST**                   | **96.85%** |
| CWT                        | 95.48%   |
| STFT                       | 92.03%   |
| MSST                       | 67.51%   |
| SET                        | 64.36%   |

**Web deployment:** ~**0.725 s** per 1 s EMG segment end-to-end (segmentation + WSST + classifier).

## Publication

**An IoT-enabled Time Frequency Domain Deep Representation Learning Method for Detection of ALS using EMG Sensor Data** — *IEEE INDICON 2026* (23rd IEEE India Council International Conference).  
Casheekar, Mohapatra, Panda, and Tripathy.

Full author manuscript and conference proceedings link can be added when IEEE publishes the session; dataset background: [EMGLAB](http://www.emglab.net).

## References

<ol class="references">
  <li id="ref-1">A. Casheekar, A. D. Mohapatra, A. K. Panda, and R. K. Tripathy, “An IoT-enabled Time Frequency Domain Deep Representation Learning Method for Detection of ALS using EMG Sensor Data,” in <em>Proc. 23rd IEEE India Council Int. Conf. (INDICON)</em>, 2026.</li>
  <li id="ref-2">EMGLAB: EMG database for ALS vs healthy classification. <a href="http://www.emglab.net">http://www.emglab.net</a> (see also laboratory publications listed on the site for dataset attribution)</li>
  <li id="ref-3">I. Daubechies, J. Lu, and H.-T. Wu, “Synchrosqueezed wavelet transforms: an empirical mode decomposition-like tool,” <em>Appl. Comput. Harmon. Anal.</em>, vol. 30, no. 2, pp. 243–261, 2011.</li>
  <li id="ref-4">A. D. Mohapatra, A. Aggarwal, and R. K. Tripathy, “Automated Recognition of Hand Gestures From Multichannel EMG Sensor Data Using Time-Frequency Domain Deep Learning for IoT Applications,” <em>IEEE Sensors Letters</em>, 2024. (related prior EMG time–frequency work) <a href="https://www.researchgate.net/publication/380465829_Automated_Recognition_of_Hand_Gestures_From_Multichannel_EMG_Sensor_Data_Using_Time-Frequency_Domain_Deep_Learning_for_IoT_Applications">ResearchGate</a></li>
</ol>