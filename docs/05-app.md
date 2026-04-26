# 05 — App Walkthrough

The Gradio app ([`ParkinsonVoiceDetector.py`](../ParkinsonVoiceDetector.py)) provides three tabs: **Analyze Voice**, **Model Performance**, and **About**. Each prediction triggers an animated 36-step pipeline display that narrates the actual stages run by `pipeline.run_full_pipeline`.

## Main Interface

![Main interface](../screenshots/Screenshot%202026-04-26%20200303.png)
*Landing tab — upload, record, or pick a sample.*

## Sample Audio Buttons

![Sample selection](../screenshots/Screenshot%202026-04-26%20200350.png)
*Six preloaded samples: three PD, three HC. Useful for verifying the pipeline end-to-end.*

## Waveform Analysis Panel

![Waveform analysis](../screenshots/Screenshot%202026-04-26%20200414.png)
*The app extracts and displays duration, sample rate, peak dB, and RMS dB of the input.*

## Pipeline Animation

![Pipeline animation](../screenshots/Screenshot%202026-04-26%20200425.png)
*36-step animated pipeline display — preprocessing, L-mHP, spectral slopes, Grad-CAM, CustomNet forward pass, CatBoost ensemble.*

## PD Detection

![PD detected](../screenshots/Screenshot%202026-04-26%20200431.png)
*Final result for a PD sample, with ensemble confidence and Grad-CAM overlay.*

## HC (Healthy) Detection

![Voice appears normal](../screenshots/Screenshot%202026-04-26%20200437.png)
*Final result for a healthy control sample.*

## Sustained-Vowel Warning Banner

![Warning banner](../screenshots/Screenshot%202026-04-26%20200452.png)
*If the input is not a sustained vowel /a/ — based on pitch CV, energy CV, voicing ratio, and ZCR — a yellow warning is displayed alongside the prediction.*

## Prediction History

![Prediction history](../screenshots/Screenshot%202026-04-26%20200620.png)
*Session-level table of past predictions: filename, result, confidence, timestamp.*

## Model Performance & About Tabs

![Model performance / About](../screenshots/Screenshot%202026-04-26%20200814.png)
*The other two tabs surface model details and app information.*

---

## Running the App Locally

```bash
python ParkinsonVoiceDetector.py
```

If the trained model artifacts (`models/custnetgc_cnn.keras` and `models/catboost.cbm`) are missing, the first prediction call raises a clear `FileNotFoundError` pointing to [`notebook/CustNetGC_Research.ipynb`](../notebook/CustNetGC_Research.ipynb).
