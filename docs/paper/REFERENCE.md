# Paper Reference

The architecture, algorithms, and evaluation methodology in this project are based on the following published work:

> **A Novel CustNetGC Boosted Model with Spectral Features for Parkinson's Disease Prediction.**

This document is a citation pointer only — the full paper PDF is not redistributed in this repository (consult the original publisher for access).

## Where to Find the Paper

- Search the title above on **Google Scholar**, **Semantic Scholar**, or the publisher's website.
- The paper covers: audio preprocessing pipeline (Section III-B, Algorithm 1), L-mHP feature extraction (Eq. 8–16), spectral slope analysis (Section III-B), CustomNet CNN architecture (Section III-D, Algorithm 3), Grad-CAM visualization (Algorithm 2, Eq. 17–23), and CatBoost ensemble fusion.

## What This Repository Implements From the Paper

| Paper concept | Implementation in this repo |
|---|---|
| Algorithm 1 — Audio preprocessing | [`pipeline/preprocessing.py`](../../pipeline/preprocessing.py) |
| Section III-B — L-mHP feature extraction | [`pipeline/spectrogram.py`](../../pipeline/spectrogram.py) |
| Section III-B — Spectral slope rendering | [`pipeline/spectral_analysis.py`](../../pipeline/spectral_analysis.py) |
| Section III-D, Algorithm 3 — CustomNet CNN | [`pipeline/custnetgc.py`](../../pipeline/custnetgc.py) |
| Algorithm 2 — Grad-CAM | [`pipeline/gradcam.py`](../../pipeline/gradcam.py) |
| Section III-D — CatBoost ensemble | [`pipeline/ensemble.py`](../../pipeline/ensemble.py) |
| End-to-end orchestration | [`pipeline/__init__.py`](../../pipeline/__init__.py) |
| Training & evaluation walkthrough | [`notebook/CustNetGC_Research.ipynb`](../../notebook/CustNetGC_Research.ipynb) |
