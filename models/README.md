# Trained Model Artifacts

This folder is the destination for the trained CustNetGC ensemble weights:

- `custnetgc_cnn.keras` — CustomNet CNN trained on 244×244 spectral-slope images
- `catboost.cbm` — CatBoost classifier trained on the CNN's GAP-layer feature vectors

These artifacts are **not committed** to the repository (see [`.gitignore`](../.gitignore)). To regenerate them:

1. Open [`notebook/CustNetGC_Research.ipynb`](../notebook/CustNetGC_Research.ipynb) in Jupyter.
2. Run all cells. The final cells save the two artifacts into this folder.
3. Once both files are present, `python ParkinsonVoiceDetector.py` will load and use them via `pipeline.run_full_pipeline`.

Without these weights, the app raises a `FileNotFoundError` pointing back to the notebook.
