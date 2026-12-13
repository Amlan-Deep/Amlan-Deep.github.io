---
title: "EMG hand-gesture recognition (IEEE Sensors Letters)"
description: Time–frequency deep learning on multichannel EMG for automated IoT gesture recognition (NinaPro DB4 & Mendeley).
status: completed
tech: EMG, CWT, Deep learning, XceptionNet, IoT
paper: https://www.researchgate.net/publication/380465829_Automated_Recognition_of_Hand_Gestures_From_Multichannel_EMG_Sensor_Data_Using_Time-Frequency_Domain_Deep_Learning_for_IoT_Applications
order: 10
---

## Overview

Peer-reviewed letter on **automated hand-gesture recognition from multichannel electromyogram (MEMG)** signals for human–machine interaction, prosthetics, rehabilitation, and IoT. We proposed a **time–frequency domain deep neural network (TFDDNN)** pipeline that converts MEMG into time–frequency images and classifies gestures with a deep representation learning network (DRLN), evaluated on **NinaPro DB4** (56 classes) and the **Mendeley** dataset (10 classes).

**Authors:** Amlan Deep Mohapatra, Amol Aggarwal, Rajesh Kumar Tripathy (BITS Pilani).  
**Venue:** *IEEE Sensors Letters* (2024).

## Methodology

The TFDDNN pipeline has four main stages:

1. **Frame-based segmentation** — Continuous MEMG recordings are split into overlapping frames.
2. **Channel averaging** — For each frame, the mean across EMG channels yields a single representative 1D signal.
3. **Time–frequency analysis (CWT)** — The continuous wavelet transform (CWT) builds a joint time–frequency representation (TFR); each frame becomes a **TFR-based image** suitable for computer vision models.
4. **Deep representation learning (DRLN)** — A frozen **XceptionNet** backbone extracts features from 128×128×3 TFR images, followed by flatten, dropout (0.1), a dense layer, and **softmax** over gesture classes.

![Block diagram of the proposed TFDDNN approach](/assets/images/emg-gesture-paper/fig1-pipeline.png)

*Fig. 1 — TFDDNN pipeline: segmentation → channel mean → CWT → deep learning → gesture classes.*

![Mean EMG waveforms and corresponding TFR (CWT) plots for example gestures](/assets/images/emg-gesture-paper/fig2-memg-tfr.png)

*Fig. 2 — Example mean EMG frames and their TFR-domain plots (gesture classes from the datasets).*

![Deep representation learning model architecture](/assets/images/emg-gesture-paper/fig3-drl-model.png)

*Fig. 3 — DRL model: XceptionNet (frozen) → flatten → dropout → dense → softmax output.*

## Results

**Subject-dependent hold-out validation** (Table 1 in the paper):

| Database   | Accuracy | Precision | Recall | F1-score |
|------------|----------|-----------|--------|----------|
| Mendeley   | 97.43%   | 97.67%    | 94.00% | 94.67%   |
| NinaPro DB4| 84.93%   | 88.33%    | 90.47% | 87.88%   |

**Subject-dependent 10-fold cross-validation** (Table 2):

| Database   | Accuracy (mean ± std) |
|------------|------------------------|
| Mendeley   | 95.71% ± 0.30          |
| NinaPro DB4| 86.56% ± 0.24          |

t-SNE visualizations of features before the output layer show **discriminative clusters** across gesture classes on train and test frames (Mendeley database):

![t-SNE plots of learned features for training and test MEMG frames](/assets/images/emg-gesture-paper/fig4-tsne.png)

*Fig. 4 — t-SNE of dense-layer features: (a) test, (b) training cases.*

The TFDDNN approach compared favorably to other deep-learning methods reported in the literature for MEMG-based gesture recognition, with strong performance on the 10-class Mendeley task and competitive results on the harder 56-class NinaPro DB4 setting.

## Publication

Read the full paper on ResearchGate:

**[Automated Recognition of Hand Gestures From Multichannel EMG Sensor Data Using Time-Frequency Domain Deep Learning for IoT Applications](https://www.researchgate.net/publication/380465829_Automated_Recognition_of_Hand_Gestures_From_Multichannel_EMG_Sensor_Data_Using_Time-Frequency_Domain_Deep_Learning_for_IoT_Applications)**