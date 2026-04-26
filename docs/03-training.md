# 03 — Training Procedure

The full training pipeline lives in [`notebook/CustNetGC_Research.ipynb`](../notebook/CustNetGC_Research.ipynb). This page summarizes what the notebook does and the order of operations.

## 1. Dataset Acquisition & Validation

The notebook downloads the Figshare PD voice dataset, separates PD and HC recordings, and validates each file (sample rate, channel count, duration, integrity). Failures are reported and excluded.

## 2. Preprocessing (per recording)

Identical pipeline to inference (see [02-architecture.md](02-architecture.md)). Outputs a clean 3 s, 1 kHz, bandpass-filtered audio buffer per recording.

## 3. L-mHP & Spectral Slope Generation

Each preprocessed audio buffer is converted to a 244 × 244 RGB spectral-slope image. PD and HC images are saved into separate folders ready for CNN training.

![PD vs HC spectral slopes side-by-side](../figures/Picture12.png)
*Side-by-side spectral slopes — PD (left) vs HC (right).*

## 4. CustomNet CNN Training

| Hyperparameter | Value |
|---|---|
| Input shape | 244 × 244 × 3 |
| Optimizer | Adam |
| Learning rate | 1e-3 |
| Batch size | 4 |
| Epochs | 100 |
| Augmentation | Horizontal flip, slight brightness / contrast jitter |
| Loss | Categorical cross-entropy |

The notebook plots training and validation accuracy / loss curves at the end of training.

![Training curves](../figures/Picture15.png)
*CustomNet training and validation curves.*

## 5. CNN Feature Extraction

After CNN training converges, every spectral-slope image is passed through the CNN and the GAP layer's activation vector is captured as a fixed-length feature vector.

```python
cnn_features = extract_cnn_features(model, images, layer_name='gap')
```

## 6. CatBoost Training

CatBoost is trained on the GAP feature matrix.

| Hyperparameter | Value |
|---|---|
| Iterations | 1000 |
| Depth | 6 |
| Learning rate | 0.1 |
| Loss | Logloss |

## 7. Ensemble Combination

```
P_final = 0.6 × P_CNN + 0.4 × P_CatBoost
```

This weighted average is the formula used both during evaluation in the notebook and at inference time in the deployed app.

## 8. Persisting Trained Artifacts

The final notebook cells save:

```python
model.save('../models/custnetgc_cnn.keras')
catboost_model.save_model('../models/catboost.cbm')
```

These two files are then loaded by `pipeline.run_full_pipeline` when the Gradio app starts.
