# 01 — Overview & Dataset

## Problem

Parkinson's disease (PD) is a progressive neurological disorder that affects motor control. Voice is among the earliest motor functions to degrade, with patients exhibiting reduced loudness, increased breathiness, vocal tremor, and unstable pitch — particularly visible in **sustained vowel** phonation.

This project implements a voice-based PD screening system based on the CustNetGC architecture: sustained vowel /a/ recordings are converted into spectral-slope images, fed through a CustomNet convolutional network, and ensembled with a CatBoost gradient booster trained on the CNN's penultimate features.

## Why Sustained Vowel /a/

A sustained /a/ — held for 3+ seconds at constant pitch — strips away phoneme variability and exposes pure phonatory characteristics. This makes it ideal for measuring PD-relevant voice biomarkers like jitter, shimmer, harmonic-to-noise ratio, and spectral tilt.

## Dataset

The model was trained on a **Figshare Parkinson's voice dataset** containing sustained vowel /a/ recordings from PD patients and healthy controls. The notebook ([`notebook/CustNetGC_Research.ipynb`](../notebook/CustNetGC_Research.ipynb)) downloads and validates this dataset before processing. See the notebook's first preprocessing cells for the exact source URL and validation steps.

## Reference

The architecture and methodology in this project are based on:

> *A Novel CustNetGC Boosted Model with Spectral Features for Parkinson's Disease Prediction.*
> See [`docs/paper/REFERENCE.md`](paper/REFERENCE.md) for the full citation.

## Components in This Repository

| Component | Implementation |
|---|---|
| Preprocessing | [`pipeline/preprocessing.py`](../pipeline/preprocessing.py) |
| L-mHP feature extraction | [`pipeline/spectrogram.py`](../pipeline/spectrogram.py) |
| Spectral slope analysis | [`pipeline/spectral_analysis.py`](../pipeline/spectral_analysis.py) |
| CustomNet CNN | [`pipeline/custnetgc.py`](../pipeline/custnetgc.py) |
| Grad-CAM | [`pipeline/gradcam.py`](../pipeline/gradcam.py) |
| CatBoost ensemble | [`pipeline/ensemble.py`](../pipeline/ensemble.py) |
| Pipeline orchestration | [`pipeline/__init__.py`](../pipeline/__init__.py) |
| Research notebook | [`notebook/CustNetGC_Research.ipynb`](../notebook/CustNetGC_Research.ipynb) |
| App | [`ParkinsonVoiceDetector.py`](../ParkinsonVoiceDetector.py) |
