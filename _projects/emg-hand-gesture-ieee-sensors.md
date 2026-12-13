---
title: "EMG hand-gesture recognition (IEEE Sensors Letters)"
description: Time–frequency deep learning on multichannel EMG for automated IoT gesture recognition (NinaPro DB4 & Mendeley).
status: completed
tech: EMG, CWT, Deep learning, XceptionNet, IoT
paper: https://www.researchgate.net/publication/380465829_Automated_Recognition_of_Hand_Gestures_From_Multichannel_EMG_Sensor_Data_Using_Time-Frequency_Domain_Deep_Learning_for_IoT_Applications
order: 10
---

## What this is

When you move your hand, your muscles produce tiny electrical signals. **EMG (electromyography)** is the recording of that activity—often from several sensors at once, which we call **multichannel EMG**. If a system can read those signals and guess *which* gesture you intended, you can control a device without pressing buttons or wearing markers.

This project, published in *IEEE Sensors Letters* (2024) with Amol Aggarwal and Rajesh Kumar Tripathy at BITS Pilani, asks a practical question: **can we recognize hand gestures automatically from multichannel EMG using deep learning on time–frequency images?** We tested that on two public datasets—Mendeley (10 gesture types) and NinaPro DB4 (56 gestures).

## What EMG actually measures

Think of EMG as a microphone for muscle electricity. When you flex a finger or grip something, motor units fire and the electrodes pick up changes in voltage. Multichannel setups place several sensors on the forearm so different muscle groups contribute different channels at once.

Raw EMG looks like a fast, noisy wiggle on a plot. The *pattern* of that wiggle—not a single number—carries information about which gesture you are doing. That is why we do not only look at the time axis; we also look at **which frequencies** are active and **when**, using a time–frequency picture (like a heatmap) built with the **continuous wavelet transform (CWT)**.

<p class="figure-wrap">
  <img src="/assets/images/emg-gesture-paper/fig2-memg-tfr.png" alt="Example mean EMG waveforms and time-frequency plots for two hand gestures" class="img-compact" loading="lazy">
</p>

<p class="figure-caption">Top row: mean EMG for two different gestures. Bottom row: the same segments as time–frequency images—these are what the neural network “sees.”</p>

## How finger and hand gesture prediction works (in our pipeline)

Here is the flow in plain language:

1. **Record** multichannel EMG while the user performs labeled gestures (pinch, extension, grasp, and so on).
2. **Chop** the long recording into short, overlapping windows (“frames”).
3. **Average** across channels per frame to get one representative signal per window (simplifies the data without throwing away the gesture timing).
4. **Convert** each frame to a **time–frequency image** with CWT—similar in spirit to a spectrogram for audio.
5. **Classify** the image with a deep network (we used a frozen **XceptionNet** backbone plus a small classifier head) that outputs gesture labels such as G0, G1, … Gk.

The model never sees video or skeleton data—only these EMG-derived images. Different gestures tend to produce different textures in the time–frequency plot, and the network learns to separate them.

## Where this kind of work can be used

- **Prosthetics and assistive devices** — control a hand or grip pattern from muscle intent.
- **Rehabilitation** — track whether a patient is activating the right muscle groups during exercises.
- **Human–computer interaction** — hands-free shortcuts in AR/VR, gaming, or smart-home controls.
- **IoT and wearables** — a band on the forearm that sends gesture commands to phones, robots, or clinical tools.

The same idea extends to other biosignals, but EMG is attractive because it is tied directly to *movement intent* and can be measured non-invasively on the skin.

## How well it worked

On **subject-dependent** tests (train and test on the same person), our TFDDNN approach reached about **97%** accuracy on Mendeley (10 classes) and about **85%** on NinaPro DB4 (56 classes)—a harder problem with many similar grasps. Ten-fold cross-validation gave similar averages (roughly **96%** and **87%**). Those numbers beat or matched several prior deep-learning baselines reported for the same kind of task.

| Dataset      | Hold-out accuracy | 10-fold accuracy (mean) |
|--------------|-------------------|-------------------------|
| Mendeley     | 97.43%            | 95.71% ± 0.30           |
| NinaPro DB4  | 84.93%            | 86.56% ± 0.24           |

Real-world deployment still needs calibration per user, robust hardware, and handling of sweat, motion artifact, and electrode shift—but the letter shows that **time–frequency images + deep learning** is a strong recipe for MEMG gesture recognition.

## Read the paper

Full methodology, architecture details, and comparisons:

**[Automated Recognition of Hand Gestures From Multichannel EMG Sensor Data Using Time-Frequency Domain Deep Learning for IoT Applications](https://www.researchgate.net/publication/380465829_Automated_Recognition_of_Hand_Gestures_From_Multichannel_EMG_Sensor_Data_Using_Time-Frequency_Domain_Deep_Learning_for_IoT_Applications)** (ResearchGate)