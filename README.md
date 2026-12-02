# Diabetic Retinopathy Prediction API

A small Flask API that classifies a retinal fundus image into one of five diabetic retinopathy (DR) severity levels using a Keras model. It is the model backend for [RetinAI](https://github.com/OmerKilic0/RetinAI).

## How it works

1. On startup, the API loads the model file `8095_balanced.keras`. If the file isn't next to `model_api.py`, it is downloaded from Google Drive with `gdown`.
2. An uploaded image is converted to RGB, resized to 224×224 and scaled to 0–1.
3. The model returns a probability for each class:

| Class | Severity |
| --- | --- |
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

## Getting started

### Prerequisites

- Python 3.11 (see `.python-version`)

### Install and run

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python model_api.py
```

The server listens on the port in the `PORT` environment variable, or `10000` if it isn't set.

## API

### `POST /predict`

Send the image as multipart form data in a field named `images`.

```bash
curl -X POST http://localhost:10000/predict -F "images=@fundus.png"
```

Example response (values are illustrative):

```json
{
  "result": "DR",
  "result_confidence": "87.42%",
  "severity": "The patient has Moderate DR with 61.30% probability.",
  "probabilities": [0.1258, 0.0911, 0.6130, 0.1102, 0.0599]
}
```

| Field | Meaning |
| --- | --- |
| `result` | `DR` or `No DR` |
| `result_confidence` | For `DR`, the combined probability of classes 1–4; for `No DR`, the probability of class 0 |
| `severity` | A sentence with the most likely class and its probability |
| `probabilities` | Raw probabilities for the five classes, in the order above |

If no image is sent, the API returns `400` with `{"error": "No image uploaded"}`.

## Tech stack

Flask 3.1, TensorFlow 2.18 with Keras 3.8 (the version the model was saved with), OpenCV, NumPy, gdown.
